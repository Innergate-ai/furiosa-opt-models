//! The MXFP4 expert weights and their exact conversion into the NVFP4 form fom serves.
//!
//! MXFP4 stores each expert matrix `[Out, In]` as packed E2M1 codes — one nibble per element,
//! two per byte, the low nibble first — beside one E8M0 block scale per 32 consecutive inputs of
//! a row (`[Out, In / 32]`, the block value being `2^(byte - 127)`). fom serves NVFP4: the same
//! E2M1 codes under one E4M3 scale per 16 inputs, and one FP32 tensor scale multiplied into the
//! FP32 sums once (the [`Late`](super::nvfp4::Late) contract).
//!
//! The conversion is exact. With `G = 2^(Rmax - 8)`, `Rmax` the largest block exponent over the
//! blocks holding a nonzero code, each 32-block becomes two 16-blocks whose E4M3 scale is
//! `2^(k_b - Rmax + 8)`, and the codes stay. Every power of two from `2^-9` to `2^8` is an exact
//! E4M3 value, so every block at most 17 binades under the largest gets its exact scale. The
//! tensor scale `G` returns the sums to the stored units, so [`dequant_nvfp4`] equals
//! [`dequant_mxfp4`] wherever nothing flushed. The top of E4M3 is used and not `2^0`: with 9
//! binades instead of 17, layer 5 of NemoChonk Nano loses values up to 1.8e-4; with 17 only
//! values under 1e-6, and no logit of 32 real texts changes a bit (CPU reference, 2026-12-29).
//!
//! Flushing happens where `k_b - Rmax < -17`: the scale falls below E4M3's smallest power of
//! two, `2^-9`, and cannot be held, so the block's scales flush to zero and it is counted in
//! [`Converted::flushed_blocks`]. Its codes stay but its entries then contribute nothing. A block
//! counts toward `Rmax` only when it holds a code whose value is nonzero; codes `0` and `8` both
//! decode to zero, so neither counts.

use furiosa_opt_std::prelude::*;

/// The E2M1 magnitudes of codes `0..=7`; codes `8..=15` are the same negated.
const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The exponent of E4M3's largest power of two, `2^8`, which the largest block's scale takes.
const TOP: i32 = 8;

/// An MXFP4 matrix converted to the NVFP4 form: the codes unchanged, one E4M3 scale per 16
/// inputs, the global scale the FP32 sums multiply by, and the flushed 32-block count.
#[derive(Clone, Debug)]
pub struct Converted {
    /// The E2M1 codes, one per element, in `[Out, In]` order.
    pub codes: Vec<f4e2m1>,
    /// The E4M3 block scales, one per 16 inputs, in `[Out, In / 16]` order.
    pub scales: Vec<f8e4m3>,
    /// The global scale `2^(Rmax - 8)`: the tensor scale the NVFP4 sums multiply by.
    pub global: f32,
    /// The 32-blocks whose scale fell below E4M3's `2^-9` and flushed to zero.
    pub flushed_blocks: usize,
}

/// One E2M1 code's value, exact in `f64`: codes `8..=15` are `0..=7` negated.
fn e2m1(code: u8) -> f64 {
    let magnitude = E2M1[(code & 7) as usize];
    if code & 8 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// `2^k`, exact in `f64` for every E8M0 exponent (`-127..=128`): the biased exponent stays in the
/// normal range, so no power of two rounds.
fn power_of_two(k: i32) -> f64 {
    f64::from_bits(((1023 + k) as u64) << 52)
}

/// Element `at`'s E2M1 nibble: byte `at / 2`, the low nibble for an even element, the high for an
/// odd one.
fn nibble(codes: &[u8], at: usize) -> u8 {
    let byte = codes[at / 2];
    if at % 2 == 0 {
        byte & 0x0f
    } else {
        byte >> 4
    }
}

/// Converts an MXFP4 matrix of `out` rows of `inp` inputs to the NVFP4 form. `codes` is the packed
/// E2M1 codes (`out * inp / 2` bytes), `scales` the E8M0 block scales (`out * inp / 32` bytes).
pub fn to_nvfp4(codes: &[u8], scales: &[u8], out: usize, inp: usize) -> Converted {
    assert_eq!(codes.len(), out * inp / 2, "two E2M1 codes a byte");
    assert_eq!(scales.len(), out * inp / 32, "one E8M0 scale per 32 inputs");
    assert!(inp.is_multiple_of(32), "inputs are a multiple of 32");
    let blocks = out * inp / 32;
    // Rmax: the largest block exponent over the blocks holding a nonzero-valued code.
    let mut rmax = i32::MIN;
    for b in 0..blocks {
        let first = b * 32;
        let mut nonzero = false;
        for j in 0..32 {
            let n = nibble(codes, first + j);
            if n != 0 && n != 8 {
                nonzero = true;
                break;
            }
        }
        if nonzero {
            rmax = rmax.max(scales[b] as i32 - 127);
        }
    }
    // An all-zero matrix has no block to take an exponent from; `G = 1` keeps it exact.
    let rmax = if rmax == i32::MIN { 0 } else { rmax };
    let mut converted = Converted {
        codes: vec![f4e2m1::from_bits(0); out * inp],
        scales: vec![f8e4m3::from_f32(0.0); out * inp / 16],
        global: power_of_two(rmax - TOP) as f32,
        flushed_blocks: 0,
    };
    for b in 0..blocks {
        let (first, k) = (b * 32, scales[b] as i32 - 127);
        for j in 0..32 {
            converted.codes[first + j] = f4e2m1::from_bits(nibble(codes, first + j));
        }
        // The block's two 16-block scales are `2^(k_b - Rmax + 8)`, exact in E4M3 down to `2^-9`;
        // below that the scales flush to zero and the block is counted. A block above `Rmax` holds
        // only zeros, whose scale does not matter.
        let k = k.min(rmax);
        if k - rmax + TOP < -9 {
            converted.flushed_blocks += 1;
        } else {
            let scale = f8e4m3::from_f32(power_of_two(k - rmax + TOP) as f32);
            let at = first / 16;
            converted.scales[at] = scale;
            converted.scales[at + 1] = scale;
        }
    }
    converted
}

/// The MXFP4 matrix's values in `f64`, `[Out, In]` order: each code times its 32-block's
/// `2^(byte - 127)`. The reference the conversion is checked against.
pub fn dequant_mxfp4(codes: &[u8], scales: &[u8], out: usize, inp: usize) -> Vec<f64> {
    assert_eq!(codes.len(), out * inp / 2, "two E2M1 codes a byte");
    assert_eq!(scales.len(), out * inp / 32, "one E8M0 scale per 32 inputs");
    (0..out * inp)
        .map(|at| e2m1(nibble(codes, at)) * power_of_two(scales[at / 32] as i32 - 127))
        .collect()
}

/// The converted matrix's values in `f64`, `[Out, In]` order: each code times its 16-block's E4M3
/// scale times the global scale. Equals [`dequant_mxfp4`] wherever no block flushed.
pub fn dequant_nvfp4(converted: &Converted, out: usize, inp: usize) -> Vec<f64> {
    assert_eq!(converted.codes.len(), out * inp, "one code an element");
    assert_eq!(converted.scales.len(), out * inp / 16, "one scale 16 inputs");
    let global = f64::from(converted.global);
    (0..out * inp)
        .map(|at| {
            f64::from(converted.codes[at].to_f32())
                * f64::from(converted.scales[at / 16].to_f32())
                * global
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The next value of a xorshift state, the generator the crate's device-test noise uses.
    fn next(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// A hand-made `1 x 64` matrix: byte `0x21` gives elements 0, 1 the codes 1, 2 (`0.5`, `1.0`)
    /// and byte `0xF8` elements 2, 3 the codes 8, 15 (`-0`, `-6`), under block scales `2^0` and
    /// `2^-2`. The first block holds the nonzero codes, so `Rmax = 0`, `G = 2^-8` and the conversion is exact.
    #[test]
    fn mxfp4_hand_made_matrix() {
        let (out, inp) = (1, 64);
        let mut codes = vec![0u8; out * inp / 2];
        codes[0] = 0x21;
        codes[1] = 0xF8;
        let scales = [127u8, 125];
        let mut expected = vec![0.0; out * inp];
        expected[0] = 0.5;
        expected[1] = 1.0;
        expected[2] = 0.0; // code 8 decodes to -0, equal to 0
        expected[3] = -6.0;
        let dequant = dequant_mxfp4(&codes, &scales, out, inp);
        assert_eq!(dequant, expected);
        let converted = to_nvfp4(&codes, &scales, out, inp);
        assert_eq!(converted.global, 1.0 / 256.0);
        assert_eq!(converted.flushed_blocks, 0);
        assert_eq!(dequant_nvfp4(&converted, out, inp), dequant);
    }

    /// Random codes whose block exponents span eighteen binades: every scale is an E4M3 power of two,
    /// nothing flushes, and the converted matrix dequantizes to the stored one exactly.
    #[test]
    fn mxfp4_random_spanning_eighteen_binades_is_exact() {
        let (out, inp) = (2, 576);
        let mut state = 0x2545_f491_4f6c_dd1d;
        let codes: Vec<u8> = (0..out * inp / 2).map(|_| (next(&mut state) >> 32) as u8).collect();
        // Block exponents `k_b = b % 18` span eighteen binades, the smallest exactly at the `2^-9`
        // boundary once `Rmax` is the largest.
        let scales: Vec<u8> = (0..out * inp / 32).map(|b| (b % 18) as u8 + 127).collect();
        let dequant = dequant_mxfp4(&codes, &scales, out, inp);
        let converted = to_nvfp4(&codes, &scales, out, inp);
        assert_eq!(converted.flushed_blocks, 0);
        assert_eq!(dequant_nvfp4(&converted, out, inp), dequant);
    }

    /// Block exponents spread over thirty binades: every block below `Rmax - 17` flushes, and the
    /// converted matrix differs from the stored one exactly at the flushed blocks' nonzero
    /// entries.
    #[test]
    fn mxfp4_spread_thirty_flushes_exactly_its_small_blocks() {
        let (out, inp) = (1, 32 * 30);
        let mut state = 0x9e37_79b9_7f4a_7c15;
        let mut codes: Vec<u8> = (0..out * inp / 2).map(|_| (next(&mut state) >> 32) as u8).collect();
        // Block exponents `k_b = b` spread over thirty binades; the largest block holds a nonzero
        // code, so `Rmax = 29` and the blocks with `k_b < 12` flush.
        let scales: Vec<u8> = (0..out * inp / 32).map(|b| b as u8 + 127).collect();
        codes[29 * 16] = (codes[29 * 16] & 0xf0) | 0x02;
        let dequant = dequant_mxfp4(&codes, &scales, out, inp);
        let converted = to_nvfp4(&codes, &scales, out, inp);
        let nvfp4 = dequant_nvfp4(&converted, out, inp);
        assert_eq!(converted.flushed_blocks, 12);
        let mut differs = 0;
        for at in 0..out * inp {
            let flushed = converted.scales[at / 16].to_f32() == 0.0;
            assert_eq!(nvfp4[at] != dequant[at], flushed && dequant[at] != 0.0, "element {at}");
            differs += usize::from(nvfp4[at] != dequant[at]);
        }
        assert!(differs > 0, "some flushed entry differs");
    }

    /// The raw cache's directory.
    const RAW: &str = "/mnt/data/models/nemochonk-cache/raw";

    /// One expert matrix's codes and scales, `None` where the cache lacks the files.
    fn expert(layer: u32, expert: u32, matrix: &str) -> Option<(Vec<u8>, Vec<u8>)> {
        let codes = std::fs::read(format!("{RAW}/layers.{layer}.experts.{expert}.{matrix}.weight.bin")).ok()?;
        let scales = std::fs::read(format!("{RAW}/layers.{layer}.experts.{expert}.{matrix}.weight_scale.bin")).ok()?;
        Some((codes, scales))
    }

    /// The two real experts. Layer 36 expert 326 converts exactly with nothing flushed; layer 5
    /// expert 138 flushes some blocks, whose counts and largest flushed entries are printed.
    #[test]
    fn mxfp4_real_experts() {
        for (matrix, out, inp) in [("w1", 4096usize, 768usize), ("w2", 768, 4096)] {
            let Some((codes, scales)) = expert(36, 326, matrix) else {
                println!("skipping layer 36 expert 326 {matrix}: the raw files are missing under {RAW}");
                continue;
            };
            let dequant = dequant_mxfp4(&codes, &scales, out, inp);
            let converted = to_nvfp4(&codes, &scales, out, inp);
            assert_eq!(converted.flushed_blocks, 0, "layer 36 expert 326 {matrix}");
            assert_eq!(dequant_nvfp4(&converted, out, inp), dequant, "layer 36 expert 326 {matrix}");
            println!(
                "layer 36 expert 326 {matrix}: exact, 0 flushed, global {}",
                converted.global
            );
        }
        for (matrix, out, inp) in [("w1", 4096usize, 768usize), ("w2", 768, 4096)] {
            let Some((codes, scales)) = expert(5, 138, matrix) else {
                println!("skipping layer 5 expert 138 {matrix}: the raw files are missing under {RAW}");
                continue;
            };
            let dequant = dequant_mxfp4(&codes, &scales, out, inp);
            let converted = to_nvfp4(&codes, &scales, out, inp);
            let mut largest = 0.0f64;
            for at in 0..out * inp {
                if converted.scales[at / 16].to_f32() == 0.0 {
                    largest = largest.max(dequant[at].abs());
                }
            }
            println!(
                "layer 5 expert 138 {matrix}: {} flushed blocks, largest flushed entry {largest:e}",
                converted.flushed_blocks
            );
            assert!(largest < 1e-6, "layer 5 expert 138 {matrix}: {largest:e}");
        }
    }
}
