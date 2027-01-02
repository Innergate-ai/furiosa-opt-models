//! NemoChonk (Mistral 5)'s attention's turn for 16 users in one launch (innergate, 2027-01-02): the back of the
//! attention over what the heads gathered, the streams written with its result, and the written streams read and
//! normed, one after the other. What the back and the write store in HBM and the read loads again stays on the chip.
//! It takes the place of the three launches `mistral5_attn_ends::attn_back16`, `mistral5_wide::wide_write_rows16`
//! and `mistral5_wide::wide_read_rows16`, in their order and in the same bits.

use super::mistral5_attn_ends::{Attended, BackW, Grp, Heads, Out, Row, RowsOut, attn_back16, back_rows};
use super::mistral5_gdp_block::{sixty_fourths, upload};
use super::mistral5_layer::read;
use super::mistral5_wide::{
    self as wide, Hidden, Rows, RowsHidden, RowsWide, Written, Wide, wide_read_rows16, wide_write_rows16,
};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;

type Chip = m![1];

/// The attention's turn for 16 users: the back of the attention, the write of its result into the streams and the
/// read of the written streams, as the three launches above run them, in one launch.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_turn16(
    device: &mut Device,
    attended: &Attended,
    weights: &BackW,
    keep: &RowsWide,
    put: &RowsWide,
    coef: &RowsWide,
    norm: &RowsHidden,
    streams: &RowsWide,
    result: &mut Written,
    rows: &mut RowsHidden,
) {
    let whole = back_rows(device, attended, weights);
    let whole: HbmTensor<bf16, Chip, m![Grp, Row, Out]> = whole.to_hbm(&mut device.tdma);
    // SAFETY: row 8 Grp + Row, the same order.
    let y: RowsHidden = unsafe { whole.reshape() };
    let u: wide::Line = y.to_dm(&mut device.tdma);
    let from = wide::lines_of(device, streams);
    let keep = wide::lines_of(device, keep);
    let put = wide::lines_of(device, put);
    let coef = wide::lines_of(device, coef);
    let out = wide::write_lines(device, &keep, &put, &from, &u);
    let read = wide::read_lines(device, &coef, &out, norm, |device, at| {
        if at == 0 {
            out.view().to_hbm_view(&mut device.tdma, result.view_mut());
        }
    });
    read.view().to_hbm_view(&mut device.tdma, rows.view_mut());
}

/// [`attn_turn16`] against the three launches it took the place of, over random values: the written streams and the
/// next rows byte for byte, and the median microseconds of ten runs of each way.
pub async fn check(device: &mut Device) -> std::io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| std::io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rand = move |lo: f32, hi: f32| -> bf16 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        bf16::from_f32(lo + (hi - lo) * ((seed >> 40) as f32 / (1u64 << 24) as f32))
    };
    let bytes = |values: &[bf16]| values.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<u8>>();
    // The attended rows, other values in every one of them, so that a row in another's place shows; and the rows the
    // streams take their values from, as `mistral5_gdp_block::check_block` takes them from the case's rows.
    let attended_v: Vec<bf16> = (0..Grp::SIZE * Row::SIZE * Heads::SIZE).map(|_| rand(-2.0, 2.0)).collect();
    let base: Vec<bf16> = (0..Rows::SIZE * Hidden::SIZE).map(|_| rand(-2.0, 2.0)).collect();
    // `wo`: random BF16 values of about 0.02 as FP8 codes of 64 times them, as the checkpoint's weights are.
    let wo_v: Vec<bf16> = (0..Out::SIZE * Heads::SIZE).map(|_| rand(0.01, 0.03)).collect();
    // The streams, the coefficients and the norm, as `check_block` makes them.
    let made = |f: &dyn Fn(usize, usize, usize) -> f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(Rows::SIZE * 3 * Hidden::SIZE * 2);
        for (user, stream) in (0..Rows::SIZE).flat_map(|user| (0..3).map(move |stream| (user, stream))) {
            out.extend((0..Hidden::SIZE).flat_map(|at| bf16::from_f32(f(user, stream, at)).to_bits().to_le_bytes()));
        }
        out
    };
    let streams_v = made(&|user, stream, at| {
        base[(user + 5 * stream) % Rows::SIZE * Hidden::SIZE + (at + 7 * stream) % Hidden::SIZE].to_f32()
            * (1.0 + stream as f32)
    });
    let factors = |by: f32| made(&move |_, stream, _| by * (0.4 + 0.3 * stream as f32));
    let coef_v = factors(0.9);
    let keep_v = factors(1.1);
    let put_v = factors(0.3);
    let norm_row: Vec<u8> = (0..Hidden::SIZE)
        .flat_map(|at| bf16::from_f32(0.8 + (at % 97) as f32 / 97.0).to_bits().to_le_bytes())
        .collect();
    let norm_v = norm_row.repeat(Rows::SIZE);
    let (attended, wo) =
        (upload(device, bytes(&attended_v)).await?, upload(device, sixty_fourths(&bytes(&wo_v))?).await?);
    let (streams, keep, put, coef, norm) = (
        upload(device, streams_v).await?,
        upload(device, keep_v).await?,
        upload(device, put_v).await?,
        upload(device, coef_v).await?,
        upload(device, norm_v).await?,
    );
    let (wide_bytes, size) = (Rows::SIZE * Wide::SIZE * 2, Rows::SIZE * Hidden::SIZE * 2);
    let (old_streams, old_rows) = (upload(device, vec![0; wide_bytes]).await?, upload(device, vec![0; size]).await?);
    let (new_streams, new_rows) = (upload(device, vec![0; wide_bytes]).await?, upload(device, vec![0; size]).await?);
    let whole = upload(device, vec![0; size]).await?;
    let (attended, wo): (Attended, BackW) = (tensor(&attended)?, tensor(&wo)?);
    let (keep, put, coef): (RowsWide, RowsWide, RowsWide) = (tensor(&keep)?, tensor(&put)?, tensor(&coef)?);
    let (norm, from): (RowsHidden, RowsWide) = (tensor(&norm)?, tensor(&streams)?);
    let mut whole_out: RowsOut = tensor(&whole)?;
    let whole_u: RowsHidden = tensor(&whole)?;
    let mut old_out: Written = tensor(&old_streams)?;
    let old_held: RowsWide = tensor(&old_streams)?;
    let mut old_next: RowsHidden = tensor(&old_rows)?;
    let mut new_out: Written = tensor(&new_streams)?;
    let new_held: RowsWide = tensor(&new_streams)?;
    let mut new_next: RowsHidden = tensor(&new_rows)?;
    let (mut old_us, mut new_us) = (Vec::new(), Vec::new());
    for _ in 0..10 {
        let t = Instant::now();
        launch(attn_back16, (&mut *device, &attended, &wo, &mut whole_out)).await.map_err(other)?;
        launch(wide_write_rows16, (&mut *device, &keep, &put, &from, &whole_u, &mut old_out))
            .await
            .map_err(other)?;
        launch(wide_read_rows16, (&mut *device, &coef, &norm, &old_held, &mut old_next))
            .await
            .map_err(other)?;
        old_us.push(t.elapsed().as_secs_f64() * 1e6);
        let t = Instant::now();
        launch(
            attn_turn16,
            (&mut *device, &attended, &wo, &keep, &put, &coef, &norm, &from, &mut new_out, &mut new_next),
        )
        .await
        .map_err(other)?;
        new_us.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let (old_streams, old_rows) = (read(device, &old_streams).await?, read(device, &old_rows).await?);
    let (new_streams, new_rows) = (read(device, &new_streams).await?, read(device, &new_rows).await?);
    let differ = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a != b).count() as f64;
    let not0 = |b: &[u8]| b.iter().filter(|&&b| b != 0).count() as f64;
    old_us.sort_by(f64::total_cmp);
    new_us.sort_by(f64::total_cmp);
    Ok(vec![
        ("us, three launches".to_string(), old_us[old_us.len() / 2]),
        ("us, one launch".to_string(), new_us[new_us.len() / 2]),
        ("streams: bytes that differ".to_string(), differ(&old_streams, &new_streams)),
        ("streams: bytes that are not 0".to_string(), not0(&new_streams)),
        ("next rows: bytes that differ".to_string(), differ(&old_rows, &new_rows)),
        ("next rows: bytes that are not 0".to_string(), not0(&new_rows)),
    ])
}