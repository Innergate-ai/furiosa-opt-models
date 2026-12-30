//! Which rows go where, computed on the device: the picks of a row ([`TopK`]), how many rows each
//! target gets ([`Histogram`], [`MaskActive`]) and each row's place among them ([`Rank`]), the blocks
//! those rows fill ([`BlockCount`], [`Bases`], [`Slots`], [`Owners`], [`RunLengths`]), the rows a
//! mask keeps ([`Filter`], [`OrderKey`], [`ThresholdKey`]) and a loop's bound ([`Extent`]).

pub use count::Histogram;
pub use extent::Extent;
pub use offset::{Bases, BlockCount, RunLengths};
pub use owners::Owners;
pub use rank::{Blocks, In32, Out32, Rank};
pub use slots::Slots;
pub use topk::TopK;

mod block;
mod count;
mod extent;
mod offset;
mod owners;
mod rank;
mod slots;
mod topk;
mod word;
