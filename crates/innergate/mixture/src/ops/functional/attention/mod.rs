//! Scaled dot-product attention: each query's softmax-weighted values over the keys it sees.

pub mod address;

mod softmax {
    pub(super) mod weight;
}
pub use softmax::weight::ShiftExp;

pub mod recurrent;
