//! Block-FP8 dense weights for Qwen4 prefill row projections (innergate, 2026-12-18).
//!
//! Weights are stored in the same block-FP8 format as `qwen4_gemv8`: 128x128 blocks of
//! E4M3 codes, one FP32 scale per block (largest magnitude / 448).  The prefill path
//! dequantizes a whole-slice weight to BF16 on the device, then reuses the existing BF16
//! chunk contraction.

use super::qwen4_gemv8;
use super::qwen4_prefill::{front_tile, FK, FN, FP};
use super::qwen4_project::{Hidden, Wide};
use furiosa_opt_std::prelude::*;

type Chip = m![1];

/// Block-FP8 weight codes for a dense `[O, I]` projection, row-major.
pub type Dense8<I, O> = HbmTensor<f8e4m3, Chip, m![O, I]>;

/// One shared set of FP8 codes for a layer's qkv/q projection, plus the two scale layouts
/// needed by prefill and decode.
pub struct Dense8Layer {
    pub codes: Dense8<Hidden, Wide>,
    pub prefill_scales: Dense8Scales<Hidden, Wide>,
    pub decode_scales: qwen4_gemv8::WIDE8Scales,
}

impl Dense8Layer {
    /// The codes as decode's `WIDE8Codes`: an alias of the same buffer.
    pub fn decode_codes(&self) -> qwen4_gemv8::WIDE8Codes {
        use qwen4_gemv8::{B16, G};
        // SAFETY: row-major [Wide, Hidden] codes are [Wide, B16, G] with Hidden = B16 x G, the same
        // bytes in the same order; the alias lives no longer than the launch that reads it, and
        // `self` (in the engine's dense8 map) outlives both.
        unsafe { self.codes.view().reshape::<Chip, m![Wide, B16, G]>().alias() }
    }
}
/// The prefill front's tile-consumption order for `Dense8` scales: the DM slice grid
/// `[O % FP / FN, I / FK]` outermost (the same axes as the front's weight DM layout), then each
/// tile's `[half, row, block]` element. Stored this way, the kernel's scale DMA reads one
/// contiguous run per DM tile instead of 8-byte gathers down a 64-byte-strided row.
pub type ScalesLayout<I, O> = m![
    O % ({ FP<I, O> }) / ({ FN<I, O> }),
    I / ({ FK<I, O> }),
    O % ({ FN<I, O> }) / 128,
    O % 128,
    I % ({ FK<I, O> }) / 128,
];

/// FP32 scales for `Dense8`, one per output row and per 128-input block, stored in
/// [`ScalesLayout`] order: repack host-side row-major scales with [`front_tile_scales`].
pub type Dense8Scales<I, O> = HbmTensor<f32, Chip, ScalesLayout<I, O>>;

/// Reorder row-major `[rows, cols / 128]` scales into [`ScalesLayout`]'s order — the order the
/// prefill kernel's scale DMA consumes them. The numbers are identical; only the memory order
/// changes. `front_tile(cols, rows)` is the same tile the kernel's front projection is compiled
/// with, so the two can only disagree if the tiling changes.
pub fn front_tile_scales(scales: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let nb = cols / 128;
    assert!(rows % 128 == 0, "rows must be a multiple of 128");
    assert!(cols % 128 == 0, "cols must be a multiple of 128");
    assert_eq!(scales.len(), rows * nb, "scale count mismatch");
    let (parts, outputs, _passes) = front_tile(cols, rows);
    let chunk = cols / parts; // inputs per chunk, the front's FK
    let slice = parts / 8 * outputs; // outputs per slice, the front's FN
    assert!(rows % slice == 0 && cols % chunk == 0, "front tile does not divide this shape");
    assert!(slice % 128 == 0 && chunk % 128 == 0, "front tile blocks must be whole 128-blocks");
    let halves = slice / 128;
    let blocks = chunk / 128;
    let tile = halves * 128 * blocks;
    let chunks = cols / chunk;
    let mut out = vec![0.0f32; rows * nb];
    for s_o in 0..rows / slice {
        for s_i in 0..chunks {
            for half in 0..halves {
                for row in 0..128 {
                    let r = s_o * slice + half * 128 + row;
                    for blk in 0..blocks {
                        let c = s_i * chunk + blk * 128;
                        out[(s_o * chunks + s_i) * tile + half * 128 * blocks + row * blocks + blk] =
                            scales[r * nb + c / 128];
                    }
                }
            }
        }
    }
    out
}

/// Expand per-128-row-block scales `[rows / 128, cols / 128]` into `[rows, cols / 128]`
/// by repeating each block row's scales for its 128 rows.
pub fn row_block_scales(block: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let nb = cols / 128;
    assert!(rows % 128 == 0, "rows must be a multiple of 128");
    assert!(cols % 128 == 0, "cols must be a multiple of 128");
    assert_eq!(block.len(), rows / 128 * nb, "block scale count mismatch");
    let mut out = vec![0.0f32; rows * nb];
    for rb in 0..rows / 128 {
        for cb in 0..nb {
            let scale = block[rb * nb + cb];
            for r in 0..128 {
                out[(rb * 128 + r) * nb + cb] = scale;
            }
        }
    }
    out
}

/// Expand per-128-row-block scales `[rows / 128, cols / 128]` into `[rows / 16, cols / 128]`
/// by repeating each block row's scales for its eight 16-row groups, as the decode GEMV
/// path expects.
pub fn decode_block_scales(block: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let nb = cols / 128;
    assert!(rows % 128 == 0, "rows must be a multiple of 128");
    assert!(cols % 128 == 0, "cols must be a multiple of 128");
    assert_eq!(block.len(), rows / 128 * nb, "block scale count mismatch");
    let mut out = vec![0.0f32; rows / 16 * nb];
    for rb in 0..rows / 128 {
        for cb in 0..nb {
            let scale = block[rb * nb + cb];
            for g in 0..8 {
                out[(rb * 8 + g) * nb + cb] = scale;
            }
        }
    }
    out
}

/// Quantize a row-major BF16 `[rows, cols]` weight into block-FP8 codes and the
/// per-output-row, per-128-input-block scales used by the prefill dequantizer.
pub fn quantize_host(w_bf16_bytes: &[u8], rows: usize, cols: usize) -> (Vec<f8e4m3>, Vec<f32>) {
    assert_eq!(w_bf16_bytes.len(), rows * cols * 2, "weight byte size mismatch");
    let (codes, block_scales) = qwen4_gemv8::quantize_host(w_bf16_bytes, cols, 128);
    let scales = row_block_scales(&block_scales, rows, cols);
    (codes, scales)
}

/// Quantize a row-major BF16 `[rows, cols]` weight into block-FP8 codes and both scale
/// layouts needed by prefill and decode, sharing one codes buffer.
pub fn quantize_host_dual(
    w_bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> (Vec<f8e4m3>, Vec<f32>, Vec<f32>) {
    assert_eq!(w_bf16_bytes.len(), rows * cols * 2, "weight byte size mismatch");
    let (codes, block_scales) = qwen4_gemv8::quantize_host(w_bf16_bytes, cols, 128);
    let prefill_scales = row_block_scales(&block_scales, rows, cols);
    let decode_scales = decode_block_scales(&block_scales, rows, cols);
    (codes, prefill_scales, decode_scales)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(value: f32) -> [u8; 2] {
        bf16::from_f32(value).to_bits().to_le_bytes()
    }

    #[test]
    fn quantize_256x256_including_zero_block() {
        let rows = 256;
        let cols = 256;
        let mut w = vec![0u8; rows * cols * 2];
        for r in 0..rows {
            for c in 0..cols {
                // Make block (0, 0) all zeros, others a deterministic pseudo-random pattern.
                let v = if r < 128 && c < 128 {
                    0.0f32
                } else {
                    let x = ((r * 17 + c * 31) % 100) as f32 / 50.0 - 1.0;
                    // Add some larger values to exercise saturation.
                    if (r + c) % 7 == 0 {
                        x * 8.0
                    } else {
                        x
                    }
                };
                let at = (r * cols + c) * 2;
                let bytes = bf16_bytes(v);
                w[at] = bytes[0];
                w[at + 1] = bytes[1];
            }
        }

        let (codes, scales) = quantize_host(&w, rows, cols);
        assert_eq!(codes.len(), rows * cols);
        assert_eq!(scales.len(), rows * (cols / 128));

        // Check expanded scales: every row in a 128-row block shares the block's scales.
        for rb in 0..rows / 128 {
            for cb in 0..cols / 128 {
                let expected = scales[rb * 128 * (cols / 128) + cb];
                for r in 0..128 {
                    assert_eq!(scales[(rb * 128 + r) * (cols / 128) + cb], expected);
                }
            }
        }

        // Check reconstruction error per 128x128 block.
        for rb in 0..rows / 128 {
            for cb in 0..cols / 128 {
                let mut block_max = 0.0f32;
                for r in rb * 128..(rb + 1) * 128 {
                    for c in cb * 128..(cb + 1) * 128 {
                        let at = (r * cols + c) * 2;
                        let v = bf16::from_bits(u16::from_le_bytes([w[at], w[at + 1]])).to_f32();
                        block_max = block_max.max(v.abs());
                    }
                }
                let tol = block_max / 16.0;
                for r in rb * 128..(rb + 1) * 128 {
                    for c in cb * 128..(cb + 1) * 128 {
                        let at = (r * cols + c) * 2;
                        let expected = bf16::from_bits(u16::from_le_bytes([w[at], w[at + 1]])).to_f32();
                        let scale = scales[r * (cols / 128) + cb];
                        let got = codes[r * cols + c].to_f32() * scale;
                        let err = (got - expected).abs();
                        assert!(
                            err <= tol || (expected == 0.0 && got == 0.0),
                            "reconstruction error {} exceeds tolerance {} at ({}, {})",
                            err,
                            tol,
                            r,
                            c
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn front_tile_scales_permutes_row_major_into_tile_order() {
        // The production prefill shape: front_tile(2048, 8192) = (8, 256, 1), so chunks of 256
        // inputs, slices of 256 outputs, 2 halves x 128 rows x 2 blocks per tile.
        let rows = 8192;
        let cols = 2048;
        let nb = cols / 128;
        let scales: Vec<f32> = (0..rows * nb).map(|i| i as f32).collect();
        let out = front_tile_scales(&scales, rows, cols);
        assert_eq!(out.len(), rows * nb);
        // Every input scale appears exactly once: the repack is a permutation.
        let mut sorted = out.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut expect = scales.clone();
        expect.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(sorted, expect);
        // Tile (0, 0), half 1, row 5, block 1 holds row 133, input block 1.
        assert_eq!(out[1 * 256 + 5 * 2 + 1], scales[133 * nb + 1]);
        // Tile (1, 2), half 0, row 0, block 0 holds row 256, input block 2*2+0 = 4.
        assert_eq!(out[(1 * 8 + 2) * 512], scales[256 * nb + 4]);
    }

    #[test]
    fn decode_scales_match_gemv8_quantize() {
        // The decode path must see exactly the bytes and scales it saw before QWEN4_FP8_DENSE
        // shared one codes buffer with prefill: same codes as `qwen4_gemv8::quantize_host`,
        // and decode scales equal to that function's own `r = 16` scale layout.
        let rows = 256;
        let cols = 256;
        let mut w = vec![0u8; rows * cols * 2];
        for r in 0..rows {
            for c in 0..cols {
                let v = ((r * 17 + c * 31) % 100) as f32 / 50.0 - 1.0;
                let at = (r * cols + c) * 2;
                let bytes = bf16_bytes(if (r + c) % 7 == 0 { v * 8.0 } else { v });
                w[at] = bytes[0];
                w[at + 1] = bytes[1];
            }
        }

        let (codes, _, decode_scales) = quantize_host_dual(&w, rows, cols);
        let (gemv_codes, gemv_scales) = qwen4_gemv8::quantize_host(&w, cols, 16);
        assert_eq!(codes, gemv_codes, "codes must be byte-identical to the decode path's");
        assert_eq!(decode_scales, gemv_scales, "decode scales must match quantize_host r=16");

        // And the prefill scales expand the same block scales per row.
        let (block_codes, block_scales) = qwen4_gemv8::quantize_host(&w, cols, 128);
        assert_eq!(codes, block_codes, "codes must not depend on the scale grouping");
        let (_, prefill_scales, _) = quantize_host_dual(&w, rows, cols);
        assert_eq!(prefill_scales, row_block_scales(&block_scales, rows, cols));
    }
}
