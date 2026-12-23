//! Host layouts and the exact FP32 reference for Qwen4 paged decode attention.
//!
//! Run this file's tests without the engine's dependencies:
//! `rustc --edition 2024 --test qwen4_kvattn_decode/host.rs -o host_tests && ./host_tests`.

use std::io;

/// Blocks picked before the tail block.
pub const PICKED: usize = 512;
/// Picked blocks followed by the tail block.
pub const ENTRIES: usize = PICKED + 1;
/// Attention slices in the kernel.
pub const SLICES: usize = 256;
/// Table entries gathered into one slice.
pub const ENTRIES_PER_SLICE: usize = 4;
/// Tokens in one table entry.
pub const BLOCK_TOKENS: usize = 4;
/// Positions in one kernel slice, including its hidden filler block.
pub const POSITIONS_PER_SLICE: usize = ENTRIES_PER_SLICE * BLOCK_TOKENS;
/// Bytes of one FP8 block, four tokens of two 256-wide KV heads.
pub const BLOCK_BYTES: usize = BLOCK_TOKENS * 2 * 256;
/// KV heads, query groups per KV head, and head width.
pub const KV_HEADS: usize = 2;
pub const GROUPS: usize = 8;
pub const HEAD: usize = 256;
const HIDDEN: f32 = -1e30;

/// Lays out a 513-entry table as `[256, 4]` I32 byte offsets.
///
/// Slice `s` reads entries `2s` and `2s + 1`; its third entry is the tail in slice 0. The other
/// places are filler under a hidden bias and repeat the slice's own entries. They must not all name
/// one block: 512 reads of one block make a gather several times slower (378 -> 184 us a row).
pub fn decode_table(entries: &[i32; ENTRIES]) -> Vec<i32> {
    let mut table = vec![0; SLICES * ENTRIES_PER_SLICE];
    for slice in 0..SLICES {
        table[slice * ENTRIES_PER_SLICE] = entries[2 * slice];
        table[slice * ENTRIES_PER_SLICE + 1] = entries[2 * slice + 1];
        table[slice * ENTRIES_PER_SLICE + 2] = entries[if slice == 0 { PICKED } else { 2 * slice }];
        table[slice * ENTRIES_PER_SLICE + 3] = entries[2 * slice + 1];
    }
    table
}

/// Lays out a 513 x 4 bias as `[256, 16]` FP32 positions, with hidden filler in every third slot
/// except slice 0's tail and a hidden fourth block per slice.
pub fn decode_bias(bias_513x4: &[f32]) -> Vec<f32> {
    assert_eq!(bias_513x4.len(), ENTRIES * BLOCK_TOKENS);
    let mut bias = vec![HIDDEN; SLICES * POSITIONS_PER_SLICE];
    for slice in 0..SLICES {
        for entry in 0..2 {
            let source = (2 * slice + entry) * BLOCK_TOKENS;
            let target = slice * POSITIONS_PER_SLICE + entry * BLOCK_TOKENS;
            bias[target..target + BLOCK_TOKENS]
                .copy_from_slice(&bias_513x4[source..source + BLOCK_TOKENS]);
        }
        if slice == 0 {
            bias[2 * BLOCK_TOKENS..3 * BLOCK_TOKENS]
                .copy_from_slice(&bias_513x4[PICKED * BLOCK_TOKENS..ENTRIES * BLOCK_TOKENS]);
        }
    }
    bias
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// Decodes one FP8 E4M3FN byte exactly into FP32.
fn fp8_e4m3(byte: u8) -> f32 {
    let sign = if byte & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = (byte >> 3) & 0xf;
    let mantissa = byte & 7;
    if exponent == 0xf && mantissa == 7 {
        f32::NAN
    } else if exponent == 0 {
        sign * mantissa as f32 * 2f32.powi(-9)
    } else {
        sign * (1.0 + mantissa as f32 / 8.0) * 2f32.powi(exponent as i32 - 7)
    }
}

/// Exact host reference: E4M3 keys and values decode to FP32, then each query head performs an
/// FP32 dot product, stable softmax, and weighted value sum. The result is `[Kv, G, D]` head order.
pub fn reference(
    keys: &[u8],
    values: &[u8],
    query: &[f32],
    entries: &[i32; ENTRIES],
    bias_513x4: &[f32],
) -> io::Result<Vec<f32>> {
    if query.len() != KV_HEADS * GROUPS * HEAD {
        return Err(invalid("query must hold [2, 8, 256] FP32 values"));
    }
    if bias_513x4.len() != ENTRIES * BLOCK_TOKENS {
        return Err(invalid("bias must hold [513, 4] FP32 values"));
    }
    for &offset in entries {
        let at = usize::try_from(offset).map_err(|_| invalid("negative pool offset"))?;
        if at % BLOCK_BYTES != 0
            || at
                .checked_add(BLOCK_BYTES)
                .is_none_or(|end| end > keys.len())
        {
            return Err(invalid("key pool offset is not a readable aligned block"));
        }
        if at
            .checked_add(BLOCK_BYTES)
            .is_none_or(|end| end > values.len())
        {
            return Err(invalid("value pool offset is not a readable block"));
        }
    }
    let mut output = vec![0.0; KV_HEADS * GROUPS * HEAD];
    for kv in 0..KV_HEADS {
        for group in 0..GROUPS {
            let head = kv * GROUPS + group;
            let q = &query[head * HEAD..(head + 1) * HEAD];
            let mut scores = vec![0.0; ENTRIES * BLOCK_TOKENS];
            for entry in 0..ENTRIES {
                let base = entries[entry] as usize;
                for token in 0..BLOCK_TOKENS {
                    let at = entry * BLOCK_TOKENS + token;
                    let key = base + (token * KV_HEADS + kv) * HEAD;
                    let mut score = bias_513x4[at];
                    for d in 0..HEAD {
                        score += q[d] * fp8_e4m3(keys[key + d]);
                    }
                    scores[at] = score;
                }
            }
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut mass = 0.0;
            for score in &mut scores {
                *score = (*score - peak).exp();
                mass += *score;
            }
            for entry in 0..ENTRIES {
                let base = entries[entry] as usize;
                for token in 0..BLOCK_TOKENS {
                    let weight = scores[entry * BLOCK_TOKENS + token] / mass;
                    let value = base + (token * KV_HEADS + kv) * HEAD;
                    for d in 0..HEAD {
                        output[head * HEAD + d] += weight * fp8_e4m3(values[value + d]);
                    }
                }
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_places_every_pick_and_one_tail() {
        let entries = std::array::from_fn(|at| (at * BLOCK_BYTES) as i32);
        let table = decode_table(&entries);
        assert_eq!(table.len(), SLICES * ENTRIES_PER_SLICE);
        for slice in 0..SLICES {
            let at = slice * ENTRIES_PER_SLICE;
            assert_eq!(table[at], entries[2 * slice]);
            assert_eq!(table[at + 1], entries[2 * slice + 1]);
            assert_eq!(table[at + 2], entries[if slice == 0 { PICKED } else { 2 * slice }]);
            assert_eq!(table[at + 3], entries[2 * slice + 1]);
        }
    }

    #[test]
    fn bias_places_every_pick_and_hides_filler() {
        let source = (0..ENTRIES * BLOCK_TOKENS)
            .map(|at| at as f32)
            .collect::<Vec<_>>();
        let bias = decode_bias(&source);
        assert_eq!(bias.len(), SLICES * POSITIONS_PER_SLICE);
        for slice in 0..SLICES {
            for entry in 0..2 {
                let at = slice * POSITIONS_PER_SLICE + entry * BLOCK_TOKENS;
                let from = (2 * slice + entry) * BLOCK_TOKENS;
                assert_eq!(&bias[at..at + 4], &source[from..from + 4]);
            }
            let third = slice * POSITIONS_PER_SLICE + 2 * BLOCK_TOKENS;
            if slice == 0 {
                assert_eq!(&bias[third..third + 4], &source[PICKED * 4..PICKED * 4 + 4]);
            } else {
                assert!(bias[third..third + 4].iter().all(|&x| x == HIDDEN));
            }
            let filler = slice * POSITIONS_PER_SLICE + 3 * BLOCK_TOKENS;
            assert!(bias[filler..filler + 4].iter().all(|&x| x == HIDDEN));
        }
    }

    #[test]
    fn reference_softmax_selects_visible_values() {
        let entries = [0; ENTRIES];
        let mut bias = vec![HIDDEN; ENTRIES * BLOCK_TOKENS];
        bias[0] = 0.0;
        let keys = vec![0x38; BLOCK_BYTES];
        let values = vec![0x38; BLOCK_BYTES];
        let query = vec![0.0; KV_HEADS * GROUPS * HEAD];
        let output = reference(&keys, &values, &query, &entries, &bias).unwrap();
        assert!(output.iter().all(|&x| x == 1.0));
    }

    #[test]
    fn decodes_e4m3_exactly() {
        assert_eq!(fp8_e4m3(0x00), 0.0);
        assert_eq!(fp8_e4m3(0x38), 1.0);
        assert_eq!(fp8_e4m3(0xc0), -2.0);
        assert_eq!(fp8_e4m3(0x7e), 448.0);
        assert_eq!(fp8_e4m3(0x01), 2f32.powi(-9));
        assert_eq!(fp8_e4m3(0x07), 7.0 * 2f32.powi(-9));
        assert!(fp8_e4m3(0x7f).is_nan());
    }
}
