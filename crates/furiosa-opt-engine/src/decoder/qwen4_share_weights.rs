//! One MoE layer's weights in the orders of the two-chip expert kernel ([`super::qwen4_share`], innergate), on the host.
//! `furiosa/fom/qwen4/shared_experts/real_layer.py` of the kernels repository builds the same bytes with numpy.

/// The weights as the checkpoint has them, row-major, BF16 as raw bits.
pub struct Raw<'a> {
    /// `[256, 2048]`
    pub router: &'a [u16],
    /// `[512, 2048]`
    pub shared_gate: &'a [u16],
    /// `[512, 2048]`
    pub shared_up: &'a [u16],
    /// `[2048, 512]`
    pub shared_down: &'a [u16],
    /// `[2048]`
    pub shared_expert_gate: &'a [u16],
    /// A scale a 128 x 128 block of each expert: `[256, 4, 16]`
    pub gate_scales: &'a [f32],
    /// `[256, 4, 16]`
    pub up_scales: &'a [f32],
    /// `[256, 16, 4]`
    pub down_scales: &'a [f32],
}

/// The weights as the kernel reads them, chip 0's then chip 1's.
pub struct Ordered {
    pub router: Vec<u16>,
    pub gate_s: Vec<f32>,
    pub up_s: Vec<f32>,
    pub down_s: Vec<f32>,
    pub sg: Vec<u16>,
    pub su: Vec<u16>,
    /// The shared expert's down projection in FP8 codes, and a scale a block.
    pub sd: Vec<u8>,
    pub sd_s: Vec<f32>,
    pub sq: Vec<u16>,
}

/// Lanes that read one scale each.
const COPIES: usize = 8;

/// `[outputs, 2048]` in the order `[outputs / 8, inputs / 128, outputs % 8, inputs % 128]`.
fn lanes(weight: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(weight.len());
    for eight in weight.chunks_exact(8 * 2048) {
        for block in 0..16 {
            for row in eight.chunks_exact(2048) {
                out.extend_from_slice(&row[block * 128..][..128]);
            }
        }
    }
    out
}

/// Each expert's scales, whose index is `at(chip, rest)` within the expert, `rest` below 32.
fn scales(all: &[f32], at: impl Fn(usize, usize) -> usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(all.len() * COPIES);
    for chip in 0..2 {
        for expert in all.chunks_exact(64) {
            for rest in 0..32 {
                out.extend([expert[at(chip, rest)]; COPIES]);
            }
        }
    }
    out
}

/// The value of an E4M3 code below the sign bit.
fn value(code: u8) -> f64 {
    let (exponent, fraction) = (i32::from(code >> 3), f64::from(code & 7) / 8.0);
    if exponent == 0 { fraction * 2f64.powi(-6) } else { (1.0 + fraction) * 2f64.powi(exponent - 7) }
}

/// The nearest E4M3 code to `x`, ties to the even code, at most 448. `values` holds those of codes 0 to 126.
fn encode(x: f32, values: &[f64]) -> u8 {
    let size = f64::from(x.abs()).min(448.0);
    let high = values.partition_point(|&v| v < size).clamp(1, 126);
    let (below, above) = (size - values[high - 1], values[high] - size);
    let low = below < above || below == above && (high - 1) % 2 == 0;
    (high - usize::from(low)) as u8 | u8::from(x.is_sign_negative()) << 7
}

/// `[2048, 512]` BF16 as each chip's half of the 128 x 128 blocks, `[16, 2, 128, 128]` codes and a scale a block.
fn quantized(weight: &[u16]) -> (Vec<u8>, Vec<f32>) {
    let values: Vec<f64> = (0..127).map(value).collect();
    let at = |row: usize, column: usize| f32::from_bits(u32::from(weight[row * 512 + column]) << 16);
    let (mut codes, mut scales) = (Vec::with_capacity(weight.len()), Vec::with_capacity(64 * COPIES));
    for chip in 0..2 {
        for out in 0..16 {
            for half in 0..2 {
                let (top, left) = (out * 128, (chip * 2 + half) * 128);
                let cells = || (0..128 * 128).map(|i| at(top + i / 128, left + i % 128));
                let scale = (cells().fold(0f32, |most, v| most.max(v.abs())) / 448.0).max(1e-30);
                codes.extend(cells().map(|v| encode(v / scale, &values)));
                scales.extend([scale; COPIES]);
            }
        }
    }
    (codes, scales)
}

/// `raw` in the kernel's orders; an error names a weight of the wrong size.
pub fn order(raw: &Raw<'_>) -> Result<Ordered, String> {
    let sizes = [
        ("router", raw.router.len(), 256 * 2048),
        ("shared gate", raw.shared_gate.len(), 512 * 2048),
        ("shared up", raw.shared_up.len(), 512 * 2048),
        ("shared down", raw.shared_down.len(), 2048 * 512),
        ("shared expert gate", raw.shared_expert_gate.len(), 2048),
        ("gate scales", raw.gate_scales.len(), 256 * 64),
        ("up scales", raw.up_scales.len(), 256 * 64),
        ("down scales", raw.down_scales.len(), 256 * 64),
    ];
    if let Some((name, len, expected)) = sizes.into_iter().find(|(_, len, expected)| len != expected) {
        return Err(format!("the {name} has {len} values, expected {expected}"));
    }
    // Gate and up cut their 4 x 16 blocks by outputs, down its 16 x 4 by inputs.
    let by_output = |chip: usize, rest: usize| chip * 32 + rest;
    let by_input = |chip: usize, rest: usize| rest / 2 * 4 + chip * 2 + rest % 2;
    let router = lanes(raw.router);
    // Eight equal lanes a block of 128.
    let gate: Vec<u16> = raw.shared_expert_gate.chunks_exact(128).flat_map(|block| block.repeat(8)).collect();
    let (sd, sd_s) = quantized(raw.shared_down);
    Ok(Ordered {
        router: router.repeat(2),
        gate_s: scales(raw.gate_scales, by_output),
        up_s: scales(raw.up_scales, by_output),
        down_s: scales(raw.down_scales, by_input),
        // The first 256 outputs are chip 0's.
        sg: lanes(raw.shared_gate),
        su: lanes(raw.shared_up),
        sd,
        sd_s,
        sq: gate.repeat(2),
    })
}
