//! The attention layer's prefill chunk joined into fewer launches (innergate, worker task).
//!
//! A 128-row chunk today spends eight launches with ~9 us of idle chip before each. These kernels
//! merge the small neighbours so the chip stays busy: [`index_prep_direct`] reads the packed
//! projection straight (dropping `split_index_chunk`), [`gate_inject`] fuses the output gate with
//! the inject, [`prologue_commit`] fuses the RoPE prologue with the KV commit, and
//! [`attn_chunk_joined`] runs the whole chunk in one launch. Every value is computed by the same
//! operations in the same order as the kernels they replace; the `for` passes of the index prep,
//! the prologue and the gate are written out with `macro_rules!` over literals so nothing loops on
//! the chip (a loop blocks every load beside it).

use super::qwen4_indexer::{
    norm_rotate_views, pool4, to_f32, AngleRows, BlockAngles, Block, Blocks, Chip, ChunkPages,
    Cl, Full, HeadsS, Hd, Ih, Kh, NormRows, PageBlocks, PageOffsets, ProjectedRows, Qk,
    QueryChunk, RawBlocks, Rot, RowPass, Rows,
};
use super::qwen4_prefill::{inject_quarters_flat, load_back, load_gate_rows, load_quarters, project_back_with, BackWeight, CDm, Chunk, G64, QLine, StreamRows};
use super::qwen4_hc::Streams;
use super::qwen4_project::{Dense, Half, Hidden};
use super::qwen4_attn::{Cache, CacheChunk, ChunkRows, D, G, Kv};
use super::qwen4_chunk_attn::{attn_chunk_v2_body, ChunkAttended, EARLY, ChunkBias, Queries};
use super::qwen4_rope as rope;
use super::qwen4_rope::{Hd as Rh, Qg, Qh, Rot as Rrot, Rows as RRows};
use super::qwen4_kvcommit::{commit_chunk_body, gather_window_body, PageOffsets as CommitPageOffsets, WindowOffsets};
use super::qwen4_tail::{
    AttnDim, AttnHeads, ChunkHeadRows, ChunkQRows, GateHalf, RowCl, RowHeads, RowSl,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

/// One block-key page's payload: four adjacent block keys.
type PagePayload = m![PageBlocks, Hd];

/// [`super::qwen4_indexer::index_prep_chunk`] reading its query rows and raw keys straight from the
/// packed projection, so `split_index_chunk` is no longer needed. The four query heads are Qk 0..4
/// and the raw key is the tile at `Ih`; the same four 32-row passes, the same pool4 and scatter.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn index_prep_direct(
    device: &mut Device,
    projected: &ProjectedRows,
    q_norm: &NormRows<Ih>,
    k_norm: &NormRows<Kh>,
    q_cos: &AngleRows,
    q_sin: &AngleRows,
    k_cos: &BlockAngles,
    k_sin: &BlockAngles,
    page_offsets: &PageOffsets,
    query: &mut QueryChunk,
    block_key_pool: &mut HbmBuffer,
) {
    index_prep_body(
        device,
        projected,
        q_norm,
        k_norm,
        q_cos,
        q_sin,
        k_cos,
        k_sin,
        page_offsets,
        query,
        block_key_pool,
    );
}

/// The body of [`index_prep_direct`], also run from [`attn_chunk_joined`].
pub(crate) fn index_prep_body(
    device: &mut Device,
    projected: &ProjectedRows,
    q_norm: &NormRows<Ih>,
    k_norm: &NormRows<Kh>,
    q_cos: &AngleRows,
    q_sin: &AngleRows,
    k_cos: &BlockAngles,
    k_sin: &BlockAngles,
    page_offsets: &PageOffsets,
    query: &mut QueryChunk,
    block_key_pool: &mut HbmBuffer,
) {
    let qw: HeadsS<f32, Full<m![RowPass, Ih]>> = q_norm.to_dm(&mut device.tdma);
    // The four 32-row query passes, written out (a `for` would loop and block the loads beside it).
    macro_rules! ipass {
        ($p:literal) => {{
            let first = $p * RowPass::SIZE;
            let qx: DmTensor<bf16, Chip, Cl, Full<m![Rows = 32, Qk = 4]>, m![Hd]> = projected
                .view()
                .tile::<m![Rows], 32, m![Rows = 32 # Rows, Qk, Hd]>(first)
                .tile::<m![Qk], 4, m![Rows = 32 # Rows, Qk = 4 # Qk, Hd]>(0)
                .to_dm(&mut device.tdma);
            // SAFETY: RowPass names the 32 selected rows without changing their order.
            let qx: DmTensor<bf16, Chip, Cl, Full<m![RowPass, Ih]>, m![Hd]> =
                unsafe { qx.reshape() };
            let qc: DmTensor<f32, Chip, Cl, Full<m![Rows = 32, Ih]>, m![Rot]> = q_cos
                .view()
                .tile::<m![Rows], 32, m![Rows = 32 # Rows, Ih, Rot]>(first)
                .to_dm(&mut device.tdma);
            let qs: DmTensor<f32, Chip, Cl, Full<m![Rows = 32, Ih]>, m![Rot]> = q_sin
                .view()
                .tile::<m![Rows], 32, m![Rows = 32 # Rows, Ih, Rot]>(first)
                .to_dm(&mut device.tdma);
            // SAFETY: as above.
            let qc: DmTensor<f32, Chip, Cl, Full<m![RowPass, Ih]>, m![Rot]> =
                unsafe { qc.reshape() };
            let qs: DmTensor<f32, Chip, Cl, Full<m![RowPass, Ih]>, m![Rot]> =
                unsafe { qs.reshape() };
            let qh = norm_rotate_views(device, qx.view(), &qw, qc.view(), qs.view());
            let out = to_f32(device, &qh);
            // SAFETY: the pass's 32 rows retain their order in each of the four head slices.
            let out: DmTensor<f32, Chip, Cl, Full<m![Rows = 32, Ih]>, m![Hd]> =
                unsafe { out.reshape() };
            out.view().to_hbm_view(
                &mut device.tdma,
                query
                    .view_mut()
                    .tile::<m![Rows], 32, m![Rows = 32 #{!} Rows, Ih, Hd]>(first),
            );
        }};
    }
    ipass!(0);
    ipass!(1);
    ipass!(2);
    ipass!(3);

    // The raw key is the tile at `Ih`; read it block-major so pool4 sees 32 blocks of four.
    // SAFETY: 128 rows are 32 blocks of four rows in the same order.
    let packed: HbmTensorView<'_, bf16, Chip, m![Blocks, Block, Qk, Hd]> =
        unsafe { projected.view().reshape() };
    let raw_tile = packed.tile::<m![Qk], 1, m![Blocks, Block, Qk = 1 # Qk, Hd]>(Ih::SIZE);
    let raw: DmTensor<bf16, Chip, Cl, Full<m![Blocks]>, m![Block, Qk = 1, Hd]> =
        raw_tile.to_dm(&mut device.tdma);
    // SAFETY: the size-1 Qk axis contributes nothing; the wire order is unchanged.
    let blocks: RawBlocks<Blocks> = unsafe { raw.reshape() };
    let pooled = pool4(device, &blocks);
    let kw: HeadsS<f32, Full<m![Blocks]>> = k_norm.to_dm(&mut device.tdma);
    let kc: DmTensor<f32, Chip, Cl, Full<m![Blocks]>, m![Rot]> = k_cos.to_dm(&mut device.tdma);
    let ks: DmTensor<f32, Chip, Cl, Full<m![Blocks]>, m![Rot]> = k_sin.to_dm(&mut device.tdma);
    let keys = norm_rotate_views(device, pooled.view(), &kw, kc.view(), ks.view());
    // SAFETY: the 32 block slices are eight groups of four adjacent block keys.
    let keys: DmTensor<bf16, Chip, Cl, Full<m![ChunkPages, PageBlocks]>, m![Hd]> =
        unsafe { keys.reshape() };
    let mut pages: DmTensor<bf16, Chip, Cl, Full<m![ChunkPages]>, PagePayload> = DmTensor::new();
    keys.view().to_dm_view(&mut device.tdma, pages.view_mut());
    HbmTensorViewMut::<bf16, Chip, PagePayload>::scatter_buffer(block_key_pool)
        .by_byte_offsets(page_offsets.view())
        .from_dm(&mut device.tdma, pages);
}
/// [`super::qwen4_tail::gate_out_rows2`] then [`super::qwen4_prefill::out_inject_rows`] in one
/// launch: the gate writes `core` and the output projection reads it back through the same
/// argument, so the compiler orders the reads after the writes. The gate's sixteen head passes are
/// written out with a macro (a `for` would loop on the chip and block the loads beside it).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gate_inject(
    device: &mut Device,
    attended: &ChunkHeadRows,
    q: &ChunkQRows,
    core: &mut super::qwen4_prefill::Rows<Half>,
    out: &Dense<Half, Hidden>,
    gates: &super::qwen4_prefill::Rows<super::qwen4_hc::Gates>,
    h: &mut StreamRows,
) {
    gate_inject_body(device, attended.view(), q.view(), core, None, out, gates, h);
}

/// The body of [`gate_inject`], also run from [`attn_chunk_joined`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn gate_inject_body(
    device: &mut Device,
    attended: HbmTensorView<'_, bf16, Chip, m![Chunk, AttnHeads, AttnDim]>,
    q: HbmTensorView<'_, bf16, Chip, m![Chunk, AttnHeads, GateHalf, AttnDim]>,
    core: &mut super::qwen4_prefill::Rows<Half>,
    early: Option<(BackWeight, QLine, CDm<m![G64, Streams]>)>,
    out: &Dense<Half, Hidden>,
    gates: &super::qwen4_prefill::Rows<super::qwen4_hc::Gates>,
    h: &mut StreamRows,
) {
    let gate: RowHeads<bf16> = q
        .tile::<m![GateHalf], 1, m![Chunk, AttnHeads, AttnDim # 512]>(1)
        .to_dm(&mut device.tdma);
    let att: RowHeads<bf16> = attended.to_dm(&mut device.tdma);
    let mut gated: RowHeads<bf16> = DmTensor::new();
    // The sixteen head passes, written out.
    macro_rules! gpass {
        ($h:literal) => {{
            let a: VrfTensor<f32, Chip, RowCl, RowSl, m![AttnDim]> = device
                .sub
                .begin(att.view().tile::<m![AttnHeads], 1, m![1 # 16, AttnDim]>($h))
                .fetch::<m![AttnDim / 8], m![AttnDim % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![AttnDim / 8], m![AttnDim % 8]>()
                .to_vrf();
            device
                .main
                .begin(gate.view().tile::<m![AttnHeads], 1, m![1 # 16, AttnDim]>($h))
                .fetch::<m![AttnDim / 8], m![AttnDim % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![AttnDim / 8], m![AttnDim % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![AttnDim / 8, AttnDim % 8 / 4], m![AttnDim % 4]>()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &a)
                .vector_widen_concat::<m![AttnDim / 8], m![AttnDim % 8]>()
                .vector_final()
                .cast::<bf16, m![AttnDim % 8 # 16]>()
                .commit_trim::<m![AttnDim % 8]>()
                .commit_view(
                    gated
                        .view_mut()
                        .tile::<m![AttnHeads], 1, m![1 #{!} 16, AttnDim]>($h),
                );
        }};
    }
    gpass!(0);
    gpass!(1);
    gpass!(2);
    gpass!(3);
    gpass!(4);
    gpass!(5);
    gpass!(6);
    gpass!(7);
    gpass!(8);
    gpass!(9);
    gpass!(10);
    gpass!(11);
    gpass!(12);
    gpass!(13);
    gpass!(14);
    gpass!(15);
    // SAFETY: the 16 heads of 256 values are the 4096 values of a row in order.
    let gated_rows: DmTensor<bf16, Chip, RowCl, RowSl, m![Half]> = unsafe { gated.reshape() };
    gated_rows.view().to_hbm_view(&mut device.tdma, core.view_mut());
    // The output projection and the inject read `core` back through the same argument.
    let (w, hs, gate_rows) = match early {
        Some(early) => early,
        None => (load_back(device, out), load_quarters(device, h), load_gate_rows(device, gates)),
    };
    let y = project_back_with(device, &w, &*core);
    let y: CDm = y.to_dm(&mut device.tdma);
    inject_quarters_flat(device, h, &hs, &y, &gate_rows);
}

/// [`super::qwen4_rope::prologue_rows2`] then [`super::qwen4_kvcommit::commit_chunk_body`] in one
/// launch. The prologue writes `key` and `value`; the commit reads them back through the same
/// arguments, so the compiler orders the reads after the writes. The prologue's eight 16-row query
/// passes are written out with a macro (a `for` would loop on the chip and block the loads beside
/// it). `key` is stored as the cache row's `[ChunkRows, Kv, D]` (the key heads' `[Rows, Kh, Hd]`
/// relabelled, the same values in the same order).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn prologue_commit(
    device: &mut Device,
    q: &rope::QChunk,
    k: &rope::KChunk,
    v: &CacheChunk,
    q_norm: &rope::NormRows<Qh>,
    k_norm: &rope::NormRows<super::qwen4_rope::Kh>,
    (q_cos, q_sin): (&rope::AngleRows<Qh>, &rope::AngleRows<Qh>),
    (k_cos, k_sin): (&rope::AngleRows<super::qwen4_rope::Kh>, &rope::AngleRows<super::qwen4_rope::Kh>),
    query: &mut Queries,
    key: &mut CacheChunk,
    value: &mut CacheChunk,
    page_offsets: &CommitPageOffsets,
    key_pool: &mut HbmBuffer,
    value_pool: &mut HbmBuffer,
) {
    prologue_commit_body(
        device,
        q,
        k,
        v,
        q_norm,
        k_norm,
        (q_cos, q_sin),
        (k_cos, k_sin),
        query,
        key,
        value,
        page_offsets,
        key_pool,
        value_pool,
    );
}

/// The body of [`prologue_commit`], also run from [`attn_chunk_joined`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn prologue_commit_body(
    device: &mut Device,
    q: &rope::QChunk,
    k: &rope::KChunk,
    v: &CacheChunk,
    q_norm: &rope::NormRows<Qh>,
    k_norm: &rope::NormRows<super::qwen4_rope::Kh>,
    (q_cos, q_sin): (&rope::AngleRows<Qh>, &rope::AngleRows<Qh>),
    (k_cos, k_sin): (&rope::AngleRows<super::qwen4_rope::Kh>, &rope::AngleRows<super::qwen4_rope::Kh>),
    query: &mut Queries,
    key: &mut CacheChunk,
    value: &mut CacheChunk,
    page_offsets: &CommitPageOffsets,
    key_pool: &mut HbmBuffer,
    value_pool: &mut HbmBuffer,
) {
    v.view().to_hbm_view(&mut device.tdma, value.view_mut());
    // Keys: all rows in one pass.
    let kx: rope::HeadsS<bf16, rope::KS> = k.to_dm(&mut device.tdma);
    let kw: rope::HeadsS<f32, rope::KS> = k_norm.to_dm(&mut device.tdma);
    let kc: DmTensor<f32, Chip, Cl, rope::KS, m![Rrot]> = k_cos.to_dm(&mut device.tdma);
    let ks: DmTensor<f32, Chip, Cl, rope::KS, m![Rrot]> = k_sin.to_dm(&mut device.tdma);
    let kh = rope::norm_rotate_views(device, kx.view(), &kw, kc.view(), ks.view());
    // SAFETY: the key heads' [Rows, Kh, Hd] is the cache row's [ChunkRows, Kv, D] in order.
    let kh: DmTensor<bf16, Chip, Cl, m![ChunkRows, Kv], m![D]> = unsafe { kh.reshape() };
    kh.view().to_hbm_view(&mut device.tdma, key.view_mut());
    // Queries: 16 rows a pass, written out.
    let qw: rope::HeadsS<f32, rope::QS> = q_norm.to_dm(&mut device.tdma);
    macro_rules! qpass {
        ($p:literal) => {{
            let first = $p * 16;
            let qx: DmTensor<bf16, Chip, Cl, m![RRows = 16, Qh], m![Rh]> = q
                .view()
                .tile::<m![RRows], 16, m![RRows = 16 # RRows, Qh, Qg, Rh]>(first)
                .tile::<m![Qg], 1, m![RRows = 16 # RRows, Qh, Rh # 512]>(0)
                .to_dm(&mut device.tdma);
            // SAFETY: the pass's 16 rows in order, as QPass.
            let qx: rope::HeadsS<bf16, rope::QS> = unsafe { qx.reshape() };
            let qc: DmTensor<f32, Chip, Cl, m![RRows = 16, Qh], m![Rrot]> = q_cos
                .view()
                .tile::<m![RRows], 16, m![RRows = 16 # RRows, Qh, Rrot]>(first)
                .to_dm(&mut device.tdma);
            let qs: DmTensor<f32, Chip, Cl, m![RRows = 16, Qh], m![Rrot]> = q_sin
                .view()
                .tile::<m![RRows], 16, m![RRows = 16 # RRows, Qh, Rrot]>(first)
                .to_dm(&mut device.tdma);
            // SAFETY: as above.
            let qc: DmTensor<f32, Chip, Cl, rope::QS, m![Rrot]> = unsafe { qc.reshape() };
            let qs: DmTensor<f32, Chip, Cl, rope::QS, m![Rrot]> = unsafe { qs.reshape() };
            let qh = rope::norm_rotate_views(device, qx.view(), &qw, qc.view(), qs.view());
            let scaled: rope::HeadsS<f32, rope::QS> = device
                .main
                .begin(qh.view())
                .fetch::<m![Rh / 8], m![Rh % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Rh / 8], m![Rh % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Rh / 4], m![Rh % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0625)
                .vector_widen_concat::<m![Rh / 8], m![Rh % 8]>()
                .vector_final()
                .commit_trim::<m![Rh % 8]>()
                .commit();
            // SAFETY: as above.
            let scaled: DmTensor<f32, Chip, Cl, m![Chunk = 16, Kv, G], m![D]> =
                unsafe { scaled.reshape() };
            scaled.view().to_hbm_view(
                &mut device.tdma,
                query
                    .view_mut()
                    .tile::<m![Chunk], 16, m![Chunk = 16 #{!} Chunk, Kv, G, D]>(first),
            );
        }};
    }
    qpass!(0);
    qpass!(1);
    qpass!(2);
    qpass!(3);
    qpass!(4);
    qpass!(5);
    qpass!(6);
    qpass!(7);
    // The commit reads `key` and `value` back through the same arguments.
    commit_chunk_body(device, &*key, &*value, page_offsets, key_pool, value_pool);
}

/// The body of both joined kernels: they differ only in where the output weight's load stands.
macro_rules! joined_kernel {
    ($(#[$doc:meta])* $name:ident, $early:literal) => {
        $(#[$doc])*
        #[device(chip = 1)]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
    device: &mut Device,
    projected: &ProjectedRows,
    (iq_norm, ik_norm): (&NormRows<Ih>, &NormRows<Kh>),
    (iq_cos, iq_sin): (&AngleRows, &AngleRows),
    (ik_cos, ik_sin): (&BlockAngles, &BlockAngles),
    (index_query, block_key_pool): (&mut QueryChunk, &mut HbmBuffer),
    (q, k, v): (&rope::QChunk, &rope::KChunk, &CacheChunk),
    (q_norm, k_norm): (&rope::NormRows<Qh>, &rope::NormRows<rope::Kh>),
    (q_cos, q_sin): (&rope::AngleRows<Qh>, &rope::AngleRows<Qh>),
    (k_cos, k_sin): (&rope::AngleRows<rope::Kh>, &rope::AngleRows<rope::Kh>),
    (query, key, value): (&mut Queries, &mut CacheChunk, &mut CacheChunk),
    (block_offsets, page_offsets, window_offsets): (&PageOffsets, &CommitPageOffsets, &WindowOffsets),
    (key_pool, value_pool): (&mut HbmBuffer, &mut HbmBuffer),
    (keys, values): (&mut Cache, &mut Cache),
    bias: &ChunkBias,
    (attended, core): (&mut ChunkAttended, &mut super::qwen4_prefill::Rows<Half>),
    (out, gates): (&Dense<Half, Hidden>, &super::qwen4_prefill::Rows<super::qwen4_hc::Gates>),
    h: &mut StreamRows,
) {
    let weight_early = $early;
    index_prep_body(
        device, projected, iq_norm, ik_norm, iq_cos, iq_sin, ik_cos, ik_sin, block_offsets, index_query, block_key_pool,
    );
    prologue_commit_body(
        device, q, k, v, q_norm, k_norm, (q_cos, q_sin), (k_cos, k_sin), query, key, value, page_offsets, key_pool,
        value_pool,
    );
    gather_window_body(device, &*key_pool, &*value_pool, window_offsets, keys, values);
    // The inject's loads and the output projection's weight, the longest of the chunk, under the attention's passes.
    let (mut w, mut small) = (None, None);
    attn_chunk_v2_body(device, &*keys, &*values, &*query, bias, attended, |d, step| match step {
        // The inject's two small loads after the masked scores, and the weight there too or at the first product.
        EARLY => {
            if weight_early {
                w = Some(load_back(d, out));
            }
            small = Some((load_quarters(d, h), load_gate_rows(d, gates)));
        }
        0 if !weight_early => w = Some(load_back(d, out)),
        _ => {}
    });
    let early = w.zip(small).map(|(w, (hs, gate_rows))| (w, hs, gate_rows));
    // SAFETY: two KV heads of eight groups are the 16 heads in order; the q rows are the gate's rows.
    let att = unsafe { attended.view().reshape() };
    let gate_rows = unsafe { q.view().reshape() };
    gate_inject_body(device, att, gate_rows, core, early, out, gates, h);
}
    };
}

joined_kernel!(
    /// A whole 128-row attention chunk of a prompt whose window is dense (up to 2,048 positions) in one launch: the
    /// index preparation, the prologue, the commit of its keys and values, the gather of the window they belong to, the
    /// attention, the gate and the inject. The pools are one argument each, written by the commit and then read by the
    /// gather. The output weight loads under the attention's products: 313,626 cycles, the plan ends at 359,532.
    attn_chunk_joined, false
);
joined_kernel!(
    /// [`attn_chunk_joined`] with the output weight's load before the reductions: 300,695 cycles, but the plan ends at
    /// 381,706. The chip decides (attn_joined_check times both).
    attn_chunk_joined_early, true
);
