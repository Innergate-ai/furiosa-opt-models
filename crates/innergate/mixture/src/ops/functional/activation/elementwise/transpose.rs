//! Pure-Main intra-slice 2D transpose leaf (`Transpose2d`, `[A, B] -> [B, A]`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Columns, Contramap, Ordered, Packets};

/// Pure-Main intra-slice 2D transpose `[A, B] -> [B, A]` over arbitrary DM layouts.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Transpose2d<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Transpose2d<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Debug)]
struct InnerFlat<B>(PhantomData<B>);

impl<B: M + 'static> AxisName for InnerFlat<B> {
    const NAME: Ident = Ident::new("InnerFlat");
    const SIZE: usize = B::SIZE;
}

#[derive(Clone, Debug)]
struct OuterFlat<A>(PhantomData<A>);

impl<A: M + 'static> AxisName for OuterFlat<A> {
    const NAME: Ident = Ident::new("OuterFlat");
    const SIZE: usize = A::SIZE;
}

impl<'a, D: MaterializableScalar, X: M, C: M, S: M, A: M + 'static, B: M + 'static>
    Module<&'a DmTensor<D, X, C, S, Pair<A, B>>>
    for Transpose2d<DmTensor<D, X, C, S, Pair<B, A>>, Direct<Main>>
{
    type Output = DmTensor<D, X, C, S, Pair<B, A>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<D, X, C, S, Pair<A, B>>,
    ) -> Self::Output {
        const { assert!(D::BITS == 16 || D::BITS == 32) };
        type FA<A> = m![{ Symbol<OuterFlat<A>> }];
        type FB<B> = m![{ Symbol<InnerFlat<B>> }];
        type Mid16<D, X, C, S, A, B> =
            DmTensor<D, X, C, S, m![{ FB<B> } / 16, { FA<A> } / 4, { FB<B> } % 16, { FA<A> } % 4]>;
        type Out16<D, X, C, S, A, B> =
            DmTensor<D, X, C, S, m![{ FB<B> } / 16, { FB<B> } % 16, { FA<A> } / 4, { FA<A> } % 4]>;
        type Mid32<D, X, C, S, A, B> =
            DmTensor<D, X, C, S, m![{ FB<B> } / 8, { FA<A> } / 2, { FB<B> } % 8, { FA<A> } % 2]>;
        type Out32<D, X, C, S, A, B> =
            DmTensor<D, X, C, S, m![{ FB<B> } / 8, { FB<B> } % 8, { FA<A> } / 2, { FA<A> } % 2]>;
        // SAFETY: flattening outer and inner halves preserves `[A, B]` row-major order.
        let src: DmTensorView<'_, D, X, C, S, m![{ FA<A> }, { FB<B> }]> =
            unsafe { input.view().reshape() };
        if const { D::BITS == 16 } {
            const {
                assert!(
                    A::SIZE >= 4 && A::SIZE.is_multiple_of(4),
                    "Transpose2d<bf16> requires outer dimension A to be a positive multiple of 4"
                );
                assert!(
                    B::SIZE >= 16 && B::SIZE.is_multiple_of(16),
                    "Transpose2d<bf16> requires inner dimension B to be a positive multiple of 16"
                );
            }
            type Turn<A, B> = Packets<
                m![{ FB<B> } / 16, { FA<A> } / 4, { FA<A> } % 4],
                m![{ FB<B> } % 16],
                Columns<m![{ FB<B> } / 16, { FA<A> } / 4, { FB<B> } % 16], m![{ FA<A> } % 4]>,
            >;
            type Gather<A, B> = Packets<
                m![{ FB<B> } / 16, { FB<B> } % 16, { FA<A> } / 4],
                m![{ FA<A> } % 4 # 16],
                m![{ FA<A> } % 4],
                m![{ FB<B> } / 16, { FB<B> } % 16, { FA<A> } / 4],
                m![{ FA<A> } % 4],
            >;
            let mid = Contramap::<Mid16<D, X, C, S, A, B>, Ordered<Turn<A, B>>>::new()
                .forward(device, src);
            let out = Contramap::<Out16<D, X, C, S, A, B>, Ordered<Gather<A, B>>>::new()
                .forward(device, mid.view());
            // SAFETY: `(FB / 16, FB % 16, FA / 4, FA % 4)` has the same extent and order as `Pair<B, A>`.
            unsafe { out.reshape() }
        } else {
            const {
                assert!(
                    A::SIZE >= 2 && A::SIZE.is_multiple_of(2),
                    "Transpose2d requires outer dimension A to be a positive multiple of 2"
                );
                assert!(
                    B::SIZE >= 8 && B::SIZE.is_multiple_of(8),
                    "Transpose2d requires inner dimension B to be a positive multiple of 8"
                );
            }
            type Turn<A, B> = Packets<
                m![{ FB<B> } / 8, { FA<A> } / 2, { FA<A> } % 2],
                m![{ FB<B> } % 8],
                Columns<m![{ FB<B> } / 8, { FA<A> } / 2, { FB<B> } % 8], m![{ FA<A> } % 2]>,
            >;
            type Gather<A, B> = Packets<
                m![{ FB<B> } / 8, { FB<B> } % 8, { FA<A> } / 2],
                m![{ FA<A> } % 2 # 8],
                m![{ FA<A> } % 2],
                m![{ FB<B> } / 8, { FB<B> } % 8, { FA<A> } / 2],
                m![{ FA<A> } % 2],
            >;
            let mid = Contramap::<Mid32<D, X, C, S, A, B>, Ordered<Turn<A, B>>>::new()
                .forward(device, src);
            let out = Contramap::<Out32<D, X, C, S, A, B>, Ordered<Gather<A, B>>>::new()
                .forward(device, mid.view());
            // SAFETY: `(FB / 8, FB % 8, FA / 2, FA % 2)` has the same extent and order as `Pair<B, A>`.
            unsafe { out.reshape() }
        }
    }
}

impl<'a, D: VeScalar, X: M, C: M, S: M, Rows: M + 'static>
    Module<&'a DmTensor<D, X, C, S, Pair<Rows, m![1 # 8]>>>
    for Transpose2d<DmTensor<D, X, C, S, Rows>, Direct<Main>>
{
    type Output = DmTensor<D, X, C, S, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<D, X, C, S, Pair<Rows, m![1 # 8]>>,
    ) -> Self::Output {
        const {
            assert!(
                Rows::SIZE >= 2 && Rows::SIZE.is_multiple_of(2),
                "Transpose2d compact requires Rows to be a positive multiple of 2"
            );
        }
        type Pairs<R> = Packets<R, m![1 # 8], Columns<m![{ R } / 2], m![{ R } % 2]>>;
        Contramap::<Self::Output, Ordered<Pairs<Rows>>>::new().forward(device, input.view())
    }
}

impl<'a, D: VeScalar, X: M, C: M, S: M, Rows: M + 'static> Module<&'a DmTensor<D, X, C, S, Rows>>
    for Transpose2d<DmTensor<D, X, C, S, Pair<Rows, m![1 # 2]>>, Direct<Main>>
{
    type Output = DmTensor<D, X, C, S, Pair<Rows, m![1 # 2]>>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<D, X, C, S, Rows>) -> Self::Output {
        const {
            assert!(
                Rows::SIZE >= 2 && Rows::SIZE.is_multiple_of(2),
                "Transpose2d expand requires Rows to be a positive multiple of 2"
            );
        }
        apart(device, input)
    }
}

impl<'a, D: VeScalar, X: M, C: M, S: M, Rows: M + 'static> Module<&'a DmTensor<D, X, C, S, Rows>>
    for Transpose2d<DmTensor<D, X, C, S, Pair<Rows, m![1 # 8]>>, Direct<Main>>
{
    type Output = DmTensor<D, X, C, S, Pair<Rows, m![1 # 8]>>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<D, X, C, S, Rows>) -> Self::Output {
        const {
            assert!(
                Rows::SIZE >= 2 && Rows::SIZE.is_multiple_of(2),
                "Transpose2d expand requires Rows to be a positive multiple of 2"
            );
        }
        apart(device, input)
    }
}

/// `Rows` values from data memory, one to a packet of `Kept`.
fn apart<D: VeScalar, X: M, C: M, S: M, Rows: M, Kept: M>(
    device: &mut Device,
    input: &DmTensor<D, X, C, S, Rows>,
) -> DmTensor<D, X, C, S, Pair<Rows, Kept>> {
    type Eights<R, K> = Packets<m![{ R } / 8], m![{ R } % 8], Columns<R, K>>;
    type Twos<R, K> =
        Packets<m![{ R } / 2], m![{ R } % 2 # 8], Columns<R, K>, m![{ R } / 2], m![{ R } % 2]>;
    if const { Rows::SIZE.is_multiple_of(8) } {
        Contramap::<_, Ordered<Eights<Rows, Kept>>>::new().forward(device, input.view())
    } else {
        Contramap::<_, Ordered<Twos<Rows, Kept>>>::new().forward(device, input.view())
    }
}
