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
/// Table entries gathered into one slice by the three-block kernel.
pub const ENTRIES_PER_SLICE3: usize = 3;
/// Positions in one slice of the three-block kernel.
pub const POSITIONS_PER_SLICE3: usize = ENTRIES_PER_SLICE3 * BLOCK_TOKENS;
/// Table entries gathered into one slice by the two-block kernel.
pub const ENTRIES_PER_SLICE2: usize = 2;
/// Positions in one slice of the two-block kernel.
pub const POSITIONS_PER_SLICE2: usize = ENTRIES_PER_SLICE2 * BLOCK_TOKENS;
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

/// Lays out a 513-entry table as `[256, 3]` I32 byte offsets: [`decode_table`]'s layout without
/// the fourth block. Slice `s` reads entries `2s` and `2s + 1`; its third entry is the tail in
/// slice 0 and, elsewhere, filler repeating entry `2s` under a hidden bias. The visible positions
/// are the same places as [`decode_table`]'s, so the kernel's output bits match.
pub fn decode_table3(entries: &[i32; ENTRIES]) -> Vec<i32> {
    let mut table = vec![0; SLICES * ENTRIES_PER_SLICE3];
    for slice in 0..SLICES {
        table[slice * ENTRIES_PER_SLICE3] = entries[2 * slice];
        table[slice * ENTRIES_PER_SLICE3 + 1] = entries[2 * slice + 1];
        table[slice * ENTRIES_PER_SLICE3 + 2] =
            entries[if slice == 0 { PICKED } else { 2 * slice }];
    }
    table
}

/// Lays out a 513 x 4 bias as `[256, 12]` FP32 positions: [`decode_bias`]'s layout without the
/// fourth block, the tail in slice 0's third block and hidden filler elsewhere.
pub fn decode_bias3(bias_513x4: &[f32]) -> Vec<f32> {
    assert_eq!(bias_513x4.len(), ENTRIES * BLOCK_TOKENS);
    let mut bias = vec![HIDDEN; SLICES * POSITIONS_PER_SLICE3];
    for slice in 0..SLICES {
        for entry in 0..2 {
            let source = (2 * slice + entry) * BLOCK_TOKENS;
            let target = slice * POSITIONS_PER_SLICE3 + entry * BLOCK_TOKENS;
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

/// Lays out a 513-entry table as `[256, 2]` I32 byte offsets for a row whose blocks all fit in
/// 512 places (at most 511 complete blocks): entries `0..511` fill the places in order and the
/// tail, entry `512`, takes the last place, which a row of at most 511 complete blocks leaves
/// free. The hidden places repeat the row's blocks as the 513-entry form cycles them, never one
/// single block while the row holds more. The tail is summed in another slice than [`decode_table`]'s,
/// so the last bits may differ.
pub fn decode_table2(entries: &[i32; ENTRIES]) -> Vec<i32> {
    let last = SLICES * ENTRIES_PER_SLICE2 - 1;
    let mut table = vec![0; SLICES * ENTRIES_PER_SLICE2];
    for place in 0..last {
        table[place] = entries[place];
    }
    table[last] = entries[PICKED];
    table
}

/// Lays out a 513 x 4 bias as `[256, 8]` FP32 positions for the two-block kernel: places
/// `0..511` take the 513-entry form's biases in order and the tail's bias the last place.
pub fn decode_bias2(bias_513x4: &[f32]) -> Vec<f32> {
    assert_eq!(bias_513x4.len(), ENTRIES * BLOCK_TOKENS);
    let last = SLICES * ENTRIES_PER_SLICE2 - 1;
    let mut bias = vec![HIDDEN; SLICES * POSITIONS_PER_SLICE2];
    for place in 0..last {
        let source = place * BLOCK_TOKENS;
        bias[source..source + BLOCK_TOKENS]
            .copy_from_slice(&bias_513x4[source..source + BLOCK_TOKENS]);
    }
    let source = PICKED * BLOCK_TOKENS;
    let target = last * BLOCK_TOKENS;
    bias[target..target + BLOCK_TOKENS]
        .copy_from_slice(&bias_513x4[source..source + BLOCK_TOKENS]);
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

    /// The dense 513-entry form of a row at `position` as `qwen4_kvpool` builds it: the row's
    /// blocks cycling over the entries, the tail last, and the biases of both.
    fn dense_form(position: usize) -> ([i32; ENTRIES], [f32; ENTRIES * BLOCK_TOKENS]) {
        let complete = (position + 1) / BLOCK_TOKENS;
        let tail = position / BLOCK_TOKENS;
        let mut bias = [HIDDEN; ENTRIES * BLOCK_TOKENS];
        bias[..complete * BLOCK_TOKENS].fill(0.0);
        if (position + 1) % BLOCK_TOKENS != 0 {
            let own = position % BLOCK_TOKENS;
            bias[PICKED * BLOCK_TOKENS..PICKED * BLOCK_TOKENS + own + 1].fill(0.0);
        }
        let mut entries = std::array::from_fn(|at| ((at % complete.max(1)) * BLOCK_BYTES) as i32);
        entries[PICKED] = (tail * BLOCK_BYTES) as i32;
        (entries, bias)
    }

    /// The sparse 513-entry form of a row at `position` with `picked` scattered complete blocks.
    fn sparse_form(
        position: usize,
        picked: &[usize; PICKED],
    ) -> ([i32; ENTRIES], [f32; ENTRIES * BLOCK_TOKENS]) {
        let mut bias = [0.0; ENTRIES * BLOCK_TOKENS];
        if (position + 1) % BLOCK_TOKENS != 0 {
            let own = position % BLOCK_TOKENS;
            bias[PICKED * BLOCK_TOKENS + own + 1..].fill(HIDDEN);
        }
        let entries = std::array::from_fn(|at| {
            if at == PICKED {
                ((position / BLOCK_TOKENS) * BLOCK_BYTES) as i32
            } else {
                (picked[at] * BLOCK_BYTES) as i32
            }
        });
        (entries, bias)
    }

    /// Every visible (block, position) of the 513-entry form appears exactly once and visible in
    /// the laid-out form, every other place hidden, and every table entry a readable block offset.
    fn check_layout(
        name: &str,
        entries: &[i32; ENTRIES],
        bias513: &[f32],
        table: &[i32],
        bias: &[f32],
    ) {
        let mut want: Vec<(i32, usize)> = Vec::new();
        for entry in 0..ENTRIES {
            for token in 0..BLOCK_TOKENS {
                if bias513[entry * BLOCK_TOKENS + token] != HIDDEN {
                    want.push((entries[entry], token));
                }
            }
        }
        want.sort_unstable();
        let mut got: Vec<(i32, usize)> = Vec::new();
        for (place, &block) in table.iter().enumerate() {
            assert_eq!(block % BLOCK_BYTES as i32, 0, "{name}: place {place} is no block offset");
            let tokens = &bias[place * BLOCK_TOKENS..(place + 1) * BLOCK_TOKENS];
            for (token, &value) in tokens.iter().enumerate() {
                if value == HIDDEN {
                    continue;
                }
                assert_eq!(value, 0.0, "{name}: place {place} token {token} is neither visible nor hidden");
                got.push((block, token));
            }
        }
        got.sort_unstable();
        assert_eq!(want, got, "{name}: the visible (block, position) multiset");
    }

    /// The hidden places repeat the row's blocks in turn: with at least two hidden filler places
    /// and a row of at least two blocks, they never name one single block.
    fn check_filler_varies(name: &str, table: &[i32], entries: &[i32; ENTRIES], complete: usize) {
        let last = table.len() - 1;
        let mut filler: Vec<i32> = Vec::new();
        for place in 0..last {
            if place >= complete {
                filler.push(table[place]);
            }
        }
        if filler.len() >= 2 && complete >= 2 {
            let mut distinct: Vec<i32> = filler.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert!(
                distinct.len() >= 2,
                "{name}: {} hidden places all read one block",
                filler.len()
            );
            for &block in &filler {
                assert!(
                    entries[..complete.max(1)].contains(&block),
                    "{name}: filler block {block} is not one of the row's blocks"
                );
            }
        }
    }

    #[test]
    fn three_block_layouts_keep_every_visible_position() {
        for position in [0, 1, 3, 4, 100, 2042, 2043] {
            let (entries, bias) = dense_form(position);
            let table = decode_table3(&entries);
            let bias3 = decode_bias3(&bias);
            assert_eq!(table.len(), SLICES * ENTRIES_PER_SLICE3);
            assert_eq!(bias3.len(), SLICES * POSITIONS_PER_SLICE3);
            check_layout(
                &format!("e3 dense {position}"),
                &entries,
                &bias,
                &table,
                &bias3,
            );
        }
    }

    #[test]
    fn two_block_layouts_keep_every_visible_position() {
        for position in [0, 1, 3, 4, 100, 2042, 2043] {
            let (entries, bias) = dense_form(position);
            let table = decode_table2(&entries);
            let bias2 = decode_bias2(&bias);
            assert_eq!(table.len(), SLICES * ENTRIES_PER_SLICE2);
            assert_eq!(bias2.len(), SLICES * POSITIONS_PER_SLICE2);
            check_layout(
                &format!("e2 dense {position}"),
                &entries,
                &bias,
                &table,
                &bias2,
            );
            check_filler_varies(
                &format!("e2 dense {position}"),
                &table,
                &entries,
                (position + 1) / BLOCK_TOKENS,
            );
            // The tail takes the last place, whose bias is the 513-entry form's tail bias.
            let last = SLICES * ENTRIES_PER_SLICE2 - 1;
            assert_eq!(table[last], entries[PICKED]);
            assert_eq!(
                &bias2[last * BLOCK_TOKENS..(last + 1) * BLOCK_TOKENS],
                &bias[PICKED * BLOCK_TOKENS..ENTRIES * BLOCK_TOKENS]
            );
        }
    }

    #[test]
    fn three_block_layout_keeps_a_sparse_rows_positions() {
        let picked = std::array::from_fn(|at| (at * 13 + 5) % PICKED);
        for position in [2052, 2320] {
            let (entries, bias) = sparse_form(position, &picked);
            let table = decode_table3(&entries);
            let bias3 = decode_bias3(&bias);
            check_layout(
                &format!("e3 sparse {position}"),
                &entries,
                &bias,
                &table,
                &bias3,
            );
        }
    }

    #[test]
    fn three_block_layouts_match_the_old_ones_without_the_fourth_block() {
        let entries = std::array::from_fn(|at| (at * BLOCK_BYTES) as i32);
        let source = (0..ENTRIES * BLOCK_TOKENS)
            .map(|at| if at % 7 == 3 { HIDDEN } else { at as f32 * 0.1 })
            .collect::<Vec<_>>();
        let (table4, bias4) = (decode_table(&entries), decode_bias(&source));
        let (table3, bias3) = (decode_table3(&entries), decode_bias3(&source));
        for slice in 0..SLICES {
            for entry in 0..2 {
                assert_eq!(table3[slice * 3 + entry], table4[slice * 4 + entry]);
                assert_eq!(
                    &bias3[slice * 12 + entry * 4..slice * 12 + entry * 4 + 4],
                    &bias4[slice * 16 + entry * 4..slice * 16 + entry * 4 + 4]
                );
            }
            assert_eq!(table3[slice * 3 + 2], table4[slice * 4 + 2]);
            assert_eq!(
                &bias3[slice * 12 + 8..slice * 12 + 12],
                &bias4[slice * 16 + 8..slice * 16 + 12]
            );
        }
    }
}
