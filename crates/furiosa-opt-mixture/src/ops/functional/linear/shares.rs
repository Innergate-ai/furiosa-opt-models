//! Weighted sums inside a slice: by a mask or weights a row, and by a row's choices plus a term.

use furiosa_opt_std::prelude::*;

use super::weighted::WeightedSum;
use crate::Module;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Along, Columns, Dense, Down, Fold, Folded, Monoid, Packets};

/// `sum_u x[u] * mask[row, u]`.
impl<Lead: M, Row: M, U: AxisName, X: M, C: M, S: M>
    Module<(
        &DmTensor<f32, X, C, S, m![{ Lead }, U]>,
        &VrfTensor<f32, X, C, S, m![{ Row }, U]>,
    )> for WeightedSum<U, DmTensor<f32, X, C, S, m![{ Lead }, { Row }]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![{ Lead }, { Row }]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, mask): (
            &DmTensor<f32, X, C, S, m![{ Lead }, U]>,
            &VrfTensor<f32, X, C, S, m![{ Row }, U]>,
        ),
    ) -> Self::Output {
        type ByRow<Lead, Row, U> = Along<
            U,
            Packets<m![{ Lead }, { Row }, U / 8], m![U % 8]>,
            m![{ Lead }, { Row }],
            Dense,
        >;
        Fold::<{ Monoid::Sum }, Self::Output, ByRow<Lead, Row, U>>::on(
            Main,
            |x| x.narrow().mul(mask),
            |sum| sum.pad(),
        )
        .forward(device, x.view())
    }
}

/// `sum(shares[k] * weights[k]) + term` over the choices `K`, in one command.
impl<K: AxisName, X: M, C: M, S: M, E: M>
    Module<(
        &DmTensor<bf16, X, C, S, Pair<Symbol<K>, E>>,
        &VrfTensor<f32, X, C, S, m![K, 1 # 8]>,
        &VrfTensor<f32, X, C, S, E>,
    )> for WeightedSum<K, DmTensor<bf16, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<bf16, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (shares, weights, term): (
            &DmTensor<bf16, X, C, S, Pair<Symbol<K>, E>>,
            &VrfTensor<f32, X, C, S, m![K, 1 # 8]>,
            &VrfTensor<f32, X, C, S, E>,
        ),
    ) -> Self::Output {
        const { assert!(E::SIZE.is_multiple_of(16)) };
        type OverChoices<K, E> = Down<
            K,
            Packets<
                m![{ E } / 16, K, { E } % 16 / 8],
                m![{ E } % 8],
                m![{ E } % 8],
                m![{ E } / 16, K],
                m![{ E } % 16],
            >,
            m![{ E } / 16, { E } % 16 / 8],
            m![{ E } % 8],
        >;
        Fold::<{ Monoid::Sum }, Self::Output, OverChoices<K, E>>::on(
            Main,
            |x| x.narrow().mul(weights),
            |sum| sum.widen().plus(term),
        )
        .forward(device, shares.view())
    }
}

/// Rows of four values; the sums of a value together.
impl<D: MaterializableScalar + FetchCast<f32>, X: M, C: M, S: M, U: AxisName, H: M, Rows: M>
    Module<(
        &DmTensor<D, X, C, S, m![U, { H }]>,
        &VrfTensor<f32, X, C, S, m![{ Rows }, U]>,
    )> for WeightedSum<U, DmTensor<f32, X, C, S, m![{ H }, { Rows }]>, Direct<Main>, H>
{
    type Output = DmTensor<f32, X, C, S, m![{ H }, { Rows }]>;

    fn forward(
        &self,
        device: &mut Device,
        (values, weights): (
            &DmTensor<D, X, C, S, m![U, { H }]>,
            &VrfTensor<f32, X, C, S, m![{ Rows }, U]>,
        ),
    ) -> Self::Output {
        const {
            assert!(H::SIZE == 4);
            assert!(U::SIZE.is_multiple_of(2) && Rows::SIZE.is_multiple_of(2));
        }
        type ByValue<U, H, Rows> = Folded<
            U,
            Packets<m![{ Rows }, U / 2], m![U % 2, { H }]>,
            Rows,
            m![({ H } # 8) % 4],
            Rows,
            m![{ H } # 8],
            Columns<m![{ Rows } / 2, { H }], m![{ Rows } % 2]>,
            (),
        >;
        Fold::<{ Monoid::Sum }, Self::Output, ByValue<U, H, Rows>>::on(
            Main,
            |x| x.narrow().mul(weights),
            |sum| sum.pad(),
        )
        .forward(device, values.view())
    }
}
