//! NemoChonk (Mistral 5)'s projections of a prompt's 256 rows (innergate, 2026-12-30): eight outputs' weights wait in a
//! slice's registers, a lane each, and one broadcast streams every row past all slices of a cluster.
//!
//! The other way round, eight rows in the registers and the weights streamed, computes as fast but loads the registers 32
//! times for 256 rows and needs the rows copied to every 64 slices first (50k cycles).

use super::mistral5_gdp_prompt::{Blk, Half, In, PromptRows, Quad, Sub, Tok, Two};
use furiosa_opt_std::prelude::*;

axes![Lane = 8];

type Chip = m![1];
/// A slice of either cluster; both clusters take all rows.
pub(super) type Dm<D, E> = DmTensor<D, Chip, m![Half], m![Quad, Sub], E>;
/// The rows once in each cluster, in pieces of 96 bytes. A pass may keep 8 sums open (4 tokens, two halves of the
/// lanes), so 4 tokens lie side by side and the other two halves of 8 follow each other.
pub(super) type Once = DmTensor<bf16, Chip, m![Half], m![Tok / 2, In / 48], m![Two, Blk, Tok % 2, In % 48]>;
pub(super) type Lanes = TrfTensor<bf16, Chip, m![Half], m![Quad, Sub], m![Lane], m![In]>;

pub(super) fn once(device: &mut Device, rows: &PromptRows) -> Once {
    rows.to_dm(&mut device.tdma)
}

/// Eight rows of weights into the registers.
pub(super) fn lanes(
    device: &mut Device,
    weights: DmTensorView<'_, bf16, Chip, m![Half], m![Quad, Sub], m![Lane, In]>,
) -> Lanes {
    device
        .sub
        .begin(weights)
        .fetch::<m![Lane, In / 16], m![In % 16]>()
        .collect::<m![Lane, In / 16], m![In % 16]>()
        .to_trf()
}

/// A pass of all rows past the lanes: every row's eight sums, times `$scale`, in FP32 or rounded once at `$end`.
macro_rules! streamed {
    ($name:ident, $out:ty, |$pipe:ident| $end:expr) => {
        pub(super) fn $name(device: &mut Device, rows: &Once, lanes: &Lanes, scale: f32) -> $out {
            let $pipe = device
                .main
                .begin(rows.view())
                .fetch::<m![Two, Blk, Tok % 2, In % 48 / 16], m![In % 16]>()
                .switch::<m![Quad, Sub], m![Two, Blk, Tok % 2, In % 48 / 16, Tok / 2, In / 48]>(
                    SwitchConfig::Broadcast01 { slice1: 256, slice0: 1, time0: 1 },
                )
                .collect::<m![Two, Blk, Tok % 2, In % 48 / 16, Tok / 2, In / 48], m![In % 16]>()
                .contract_outer::<m![Two, Blk, Tok % 2, In % 48 / 16, Tok / 2, In / 48], m![In % 16], _, _, _>(lanes)
                .contract_packet::<m![1]>()
                .contract_time::<m![Two, Blk, Tok % 2, In % 48 / 16, Tok / 2]>()
                .contract_lane::<m![Two, Blk, Tok % 2, In % 48 / 16, Tok / 2], m![Lane]>(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Two, Blk, Tok % 2, In % 48 / 16, Tok / 2, Lane / 4], m![Lane % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_intra_slice_reduce::<In, m![Two, Blk, Tok % 2, Tok / 2, Lane / 4], m![Lane % 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![Two, Blk, Tok % 2, Tok / 2], m![Lane]>()
                .vector_final();
            $end
        }
    };
}
streamed!(sums, Dm<f32, m![Two, Blk, Tok, Lane]>, |pipe| pipe.commit_trim::<m![Lane]>().commit());
streamed!(rounded, Dm<bf16, m![Two, Blk, Tok, Lane]>, |pipe| {
    pipe.cast::<bf16, m![Lane # 16]>().commit_trim::<m![Lane]>().commit()
});
