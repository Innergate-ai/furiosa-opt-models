//! The axes and layouts of the checkpoint tree, of what a launch takes, and of the banks it keeps.

use furiosa_opt_std::prelude::*;

axes![
    TwoChips = 2,
    Rows = 1024,
    Hidden = 2048,
    Local = 256,
    Vocabulary = 248320,
    Convolved = 4096,
    Values = 2048,
    KHead = 8,
    VHead = 16,
    Rep = 2,
    Dk = 128,
    Dv = 128,
    Tap = 4,
    Side = 2,
    Part = 2,
    ConvHalf = 2,
    Expert = 256,
    TopK = 8,
    Copies = 8,
    Lane8 = 8,
    GdnOne = 1,
    Hist3 = 3,
    W16 = 16,
    WyRow = 32,
    WyCol = 32,
    Mask10 = 10,
    Lots16 = 16,
    Pe = 4,
    Blk512 = 512,
    Grp16 = 16,
    Stream = 4,
    StreamRank = 256,
    Low = 288,
    StreamR16 = 16,
    StreamR64 = 64,
    Lot = 16,
    Feature = 2048,
    Output = 2048,
    LotUnit = 16,
    LotUnit8 = 8,
    Tile4 = 4,
    QHead = 8,
    Head = 256,
    IxDim = 128,
    Rotated = 64,
    Token = 1024,
    AttnHalves = 2,
    Block = 256,
    Quad = 4,
    IxLane = 8,
    LookupStream = 4,
    LookupPast = 16,
    LookupTap = 4,
];

/// Requests an attention or lookup bank holds.
pub const CAP: usize = 128;

pub type C2 = m![TwoChips];

// # Weights
/// 128 x 128 FP8 blocks in output-major order (`Out / 128 x In / 128`), one scale a block.
pub type Blocks<Out, In> = m![Out / 128, In / 128, Out % 128, In % 128];

pub type BlockScales<Out, In> = m![Out / 128, In / 128, Copies];

/// Router BF16 weight (`256 x 2048`) in 512-slice TRF-ready order.
pub type RouterCodes = m![
    Expert / 128,
    Expert % 128 / 8,
    Hidden / 128,
    Expert % 8,
    Hidden % 128
];

/// Routed expert FP8 gate and up codes, row-major: neighbouring slices take turns every 256 bytes.
pub type ExpGuCodes = Pair<Symbol<Expert>, m![Local, Hidden]>;

pub type ExpGuScales = Pair<Symbol<Expert>, m![Local / 128, Hidden / 128, Copies]>;

/// Routed expert FP8 down codes: a cluster's slices take turns every 256 bytes.
pub type ExpDnCodes = Pair<
    Symbol<Expert>,
    m![
        Hidden / 1024,
        Hidden % 256 / 2,
        Hidden % 1024 / 256,
        Local / 128,
        Hidden % 2,
        Local % 128
    ],
>;

pub type ExpDnScales = Pair<Symbol<Expert>, m![Hidden / 128, Local / 128, Copies]>;

/// Shared expert FP8 down (`2048 x 256`) in 128 x 128 block order.
pub type SharedDnCodes = Blocks<Hidden, Local>;

pub type SharedDnScales = BlockScales<Hidden, Local>;

/// Shared expert BF16 gate or up (`256 x 2048`), in the router's order.
pub type SharedGuCodes = m![
    Local / 128,
    Local % 128 / 8,
    Hidden / 128,
    Local % 8,
    Hidden % 128
];

/// Shared expert's output gate, a copy a lane.
pub type SharedGateCodes = m![Hidden / 128, Copies, Hidden % 128];

// # Rows, banks and tables
pub type ExpTgtHbm = HbmTensor<i32, C2, m![Expert, Copies]>;
/// Block numbers.
pub type BlockIdsHbm = HbmTensor<i32, C2, m![Blk512]>;
/// An index past every expert, the choice of a row no wave routes.
pub type UnroutedHbm = HbmTensor<i32, C2, m![TopK]>;
/// The first block of each group on each PE.
pub type RunStartsHbm = HbmTensor<i32, C2, Pair<Symbol<Grp16>, m![Pe]>>;
pub type LotHbm<D, E> = HbmTensor<D, C2, E>;
pub type Bank<E, const LA: usize, const CAP: usize> =
    LotHbm<bf16, Pair<Symbol<LotSlots<LA, CAP>>, Pair<Symbol<Token>, E>>>;

#[derive(Clone, Debug)]
pub struct LayerSlots<const LG: usize, const CAP: usize>;
impl<const LG: usize, const CAP: usize> AxisName for LayerSlots<LG, CAP> {
    const NAME: Ident = Ident::new("LayerSlots");
    const SIZE: usize = LG * CAP;
}

#[derive(Clone, Debug)]
pub struct LotSlots<const LG: usize, const CAP: usize>;
impl<const LG: usize, const CAP: usize> AxisName for LotSlots<LG, CAP> {
    const NAME: Ident = Ident::new("LotSlots");
    const SIZE: usize = LG * CAP;
}
