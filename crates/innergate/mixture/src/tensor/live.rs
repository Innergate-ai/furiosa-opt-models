//! The live rows of a launch: an envelope of rows compiled once, and the rows each call fills.
//!
//! - A leaf derives every loop count from the live rows, so a row past them costs no iteration and
//!   takes no effect: 9 live rows of a 64-row envelope are two tiles of 8 rows, one whole.

use core::fmt;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// `value` and its live rows: `rows` rows from row `start` of an envelope of `R` rows, never past
/// it. A leaf computes those rows of `value`; a row outside them is padding nothing reads.
pub struct Live<X, R> {
    value: X,
    rows: usize,
    start: usize,
    envelope: PhantomData<R>,
}

/// A zero-based prefix made of whole `B`-row blocks within capacity `R`.
/// Its private count is bounded and aligned by construction. It describes computed work,
/// including initialized padding; it does not identify semantically valid model tokens.
pub struct BlockPrefix<X, R, B> {
    value: X,
    blocks: usize,
    shape: PhantomData<(R, B)>,
}

impl<X, R: AxisName, B: AxisName> BlockPrefix<X, R, B> {
    pub fn value(&self) -> &X {
        &self.value
    }

    pub fn blocks(&self) -> usize {
        self.blocks
    }

    pub fn rows(&self) -> usize {
        self.blocks * B::SIZE
    }

    /// The same initialized work as an ordinary live interval, always starting at zero.
    pub fn interval(&self) -> Live<(), R> {
        Live::first(self.rows())
    }

    pub fn with<Y>(&self, value: Y) -> BlockPrefix<Y, R, B> {
        BlockPrefix {
            value,
            blocks: self.blocks,
            shape: PhantomData,
        }
    }

    pub fn into_value(self) -> X {
        self.value
    }
}

impl<X: Clone, R, B> Clone for BlockPrefix<X, R, B> {
    fn clone(&self) -> Self {
        Self {
            value: self.value.clone(),
            blocks: self.blocks,
            shape: PhantomData,
        }
    }
}

impl<X: Copy, R, B> Copy for BlockPrefix<X, R, B> {}

impl<X: fmt::Debug, R, B> fmt::Debug for BlockPrefix<X, R, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockPrefix")
            .field("value", &self.value)
            .field("blocks", &self.blocks)
            .finish()
    }
}
/// Written out, as a derive would ask the envelope to be `Clone` too.
impl<X: Clone, R> Clone for Live<X, R> {
    fn clone(&self) -> Self {
        Self {
            value: self.value.clone(),
            rows: self.rows,
            start: self.start,
            envelope: PhantomData,
        }
    }
}

impl<X: Copy, R> Copy for Live<X, R> {}

impl<X: fmt::Debug, R> fmt::Debug for Live<X, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Live")
            .field("value", &self.value)
            .field("rows", &self.rows)
            .field("start", &self.start)
            .finish()
    }
}

impl<R: AxisName> Live<(), R> {
    /// The first `rows` rows, `rows` at most `R`.
    fn first(rows: usize) -> Self {
        Self {
            value: (),
            rows,
            start: 0,
            envelope: PhantomData,
        }
    }
}

impl<X, R: AxisName> Live<X, R> {
    /// These live rows, holding `value`.
    pub fn with<Y>(&self, value: Y) -> Live<Y, R> {
        Live {
            value,
            rows: self.rows,
            start: self.start,
            envelope: PhantomData,
        }
    }

}
