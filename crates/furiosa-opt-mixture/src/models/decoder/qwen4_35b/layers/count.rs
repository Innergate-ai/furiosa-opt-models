//! Device functions to count and time parts of a step on their own (innergate, test only).

use super::experts::{Tables, blocks};
pub use super::experts::blocks::{BankCodes, ExpertBank, Parts, STRIDE};
use crate::tensor::map::ConstMapping;
use super::*;

/// The five tables a mixture reads.
#[derive(DeviceSend)]
pub struct Numbers {
    pub exp_tgt: ExpTgtHbm,
    pub zeros_tgt: ExpTgtHbm,
    pub blocks: BlockIdsHbm,
    pub run_starts: RunStartsHbm,
    pub unrouted: UnroutedHbm,
}

/// One wave of `R` rows; `W` has one place.
pub type WaveHbm<W, R> = HbmTensor<bf16, C2, Pair<Symbol<W>, m![R, Hidden]>>;

/// The body of every mixture; the `#[device]` functions stand in the program that launches them: in a library they are
/// compiled for the host too, where the branches a size does not take fail their checks.
#[inline]
pub fn mixture<W: AxisName, R: AxisName, Fan: ConstMapping, const B: usize>(
    device: &mut Device,
    rows: WaveHbm<W, R>,
    mlp: &SparseExperts,
    numbers: &Numbers,
    bank: ExpertBank<'_>,
) -> WaveHbm<W, R> {
    let tables = Tables::land_numbers(
        device,
        (&numbers.exp_tgt, &numbers.zeros_tgt, &numbers.blocks, &numbers.run_starts, &numbers.unrouted),
    );
    let landed = (blocks::Heads::<R>::land(device, mlp), blocks::Down::<Fan>::land(device, mlp));
    blocks::mix::<W, W, R, _, _, B>(device, rows, 1, mlp, landed, &tables, bank)
}
