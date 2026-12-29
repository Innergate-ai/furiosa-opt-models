//! The mixture behind every mixer: the eight of 256 experts that a router picks for each row, and
//! one expert that every row uses, whose output a gate of its own scales.
//!
//! [`row`] runs one row with its eight experts side by side. [`blocks`] sorts more rows into blocks,
//! each of rows that chose the same expert.

use furiosa_opt_std::prelude::*;

use super::{mapping::*, *};
use crate::Module;
pub(super) use mapping::*;

pub mod blocks;
mod combine;
pub(super) use combine::exchange;

pub(super) mod mapping {
    use super::*;

    axes![
        Two = 2,
        Slot8 = 8,
        R8 = 8,
        R16 = 16,
        R32 = 32,
        R64 = 64,
        R128 = 128,
        R256 = 256,
        R512 = 512,
        Blk256 = 256,
    ];

    /// Waves `W` of `R` rows.
    pub(in super::super) type RowsHbm<W, R> = PassHbm<W, m![R, Hidden]>;
    pub(super) type OnSlices<D, E> = DmTensor<D, C2, m![2], m![Blk256], E>;
    pub(super) type OnExperts<D, E> = DmTensor<D, C2, m![2], m![Expert], E>;
    /// What one slice of each cluster holds.
    pub(super) type Lone<D, E> = DmTensor<D, C2, m![2], m![1 # 256], E>;
    pub(super) type LoneVrf<D, E> = VrfTensor<D, C2, m![2], m![1 # 256], E>;
    pub(super) type ExpertCell = OnExperts<i32, m![1 # 8]>;
    /// A block number a group of blocks and PE.
    pub(super) type Runs = Lone<i32, Pair<Symbol<Grp16>, m![Pe]>>;
}

/// Routing tables on every slice, held for a whole step.
pub(super) struct Tables {
    blocks: OnExperts<i32, m![Blk512]>,
    /// The experts' numbers, by the names of routing rows and of experts.
    by_slice: OnSlices<i32, m![Expert]>,
    by_expert: OnExperts<i32, m![Expert]>,
    expert: ExpertCell,
    zeros: ExpertCell,
    run_starts: Runs,
    unrouted: UnroutedHbm,
}

impl Tables {
    #[inline]
    pub(super) fn land_numbers(
        device: &mut Device,
        (exp_tgt, zeros_tgt, block_numbers, starts, unrouted): (
            &ExpTgtHbm, &ExpTgtHbm, &BlockIdsHbm, &RunStartsHbm, &UnroutedHbm,
        ),
    ) -> Self {
        // The first half of the block numbers numbers the experts.
        type Halves = OnSlices<i32, m![Two, Expert]>;
        let each = Move::<OnExperts<i32, m![Copies]>>::new();
        let expert = each.forward(device, exp_tgt);
        let zeros = each.forward(device, zeros_tgt);
        let run_starts = Move::<Runs>::new().forward(device, starts);
        let blocks = Move::<OnExperts<i32, m![Blk512]>>::new().forward(device, block_numbers);
        let blocks: Halves = relabel(blocks);
        let half = Load::<OnSlices<i32, m![Expert]>>::new();
        let by_slice = half.forward(device, (&blocks, 0));
        let by_expert = half.forward(device, (&blocks, 0));
        Self {
            blocks: relabel(blocks),
            by_slice,
            by_expert: relabel(by_expert),
            expert: relabel(expert),
            zeros: relabel(zeros),
            run_starts,
            unrouted: relabel_table(unrouted),
        }
    }
}
