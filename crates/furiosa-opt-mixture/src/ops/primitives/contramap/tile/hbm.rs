//! A tile of HBM's rows to or from HBM, as many rows as the other tensor holds.

use furiosa_opt_std::prelude::*;

use super::super::Contramap;
use super::axis::HbmRows;
use crate::Module;
use crate::ops::primitives::method::Tdma;
use crate::tensor::map::ConstMapping;

/// Writes rows of HBM from HBM.
impl<'a, D, Chips, Cap, Inner, SrcElem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a HbmTensor<D, Chips, SrcElem>,
    )> for Contramap<HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    SrcElem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a HbmTensor<D, Chips, SrcElem>,
        ),
    ) -> Self::Output {
        type TileRows<Cap, E, I> = Symbol<HbmRows<Cap, E, I>>;
        const {
            let rows = HbmRows::<Cap, SrcElem, Inner>::SIZE;
            assert!(
                Inner::SIZE > 0
                    && SrcElem::SIZE.is_multiple_of(Inner::SIZE)
                    && rows > 0
                    && Cap::SIZE.is_multiple_of(rows),
                "HBM->HBM tile write requires source size to be a divisor-aligned multiple of Inner"
            );
        }
        if const { SrcElem::SIZE == Inner::SIZE } {
            let slot = dst
                .view_mut()
                .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { Inner }]>(index % Cap::SIZE);
            src.view().to_hbm_view(&mut device.tdma, slot);
        } else {
            let total = const { Cap::SIZE / HbmRows::<Cap, SrcElem, Inner>::SIZE };
            // SAFETY: Cap divides by TileRows; preserves exact element count and row-major order.
            let slot = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    Cap / ({ TileRows<Cap, SrcElem, Inner> }),
                    Cap % ({ TileRows<Cap, SrcElem, Inner> }),
                    { Inner }
                ]>()
            }
            .tile::<m![Cap / ({ TileRows<Cap, SrcElem, Inner> })], 1, m![
                Cap / ({ TileRows<Cap, SrcElem, Inner> })
                    = 1 #{!} (Cap / ({ TileRows<Cap, SrcElem, Inner> })),
                Cap % ({ TileRows<Cap, SrcElem, Inner> }),
                { Inner }
            ]>(index % total);
            src.view().to_hbm_view(&mut device.tdma, slot);
        }
        dst
    }
}

/// Reads rows of HBM into HBM.
impl<'a, D, Chips, Cap, Inner, DstElem>
    Module<(&'a HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, usize)>
    for Contramap<HbmTensor<D, Chips, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, Chips, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, usize),
    ) -> Self::Output {
        type TileRows<Cap, E, I> = Symbol<HbmRows<Cap, E, I>>;
        const {
            let rows = HbmRows::<Cap, DstElem, Inner>::SIZE;
            assert!(
                Inner::SIZE > 0
                    && DstElem::SIZE.is_multiple_of(Inner::SIZE)
                    && rows > 0
                    && Cap::SIZE.is_multiple_of(rows),
                "HBM->HBM tile read requires destination size to be a divisor-aligned multiple of Inner"
            );
        }
        let mut out = Self::Output::new();
        if const { DstElem::SIZE == Inner::SIZE } {
            src.view()
                .tile::<m![Cap], 1, m![Cap = 1 # Cap, { Inner }]>(index % Cap::SIZE)
                .to_hbm_view(&mut device.tdma, out.view_mut());
        } else {
            let total = const { Cap::SIZE / HbmRows::<Cap, DstElem, Inner>::SIZE };
            // SAFETY: Cap divides by TileRows; preserves exact element count and row-major order.
            unsafe {
                src.view().reshape::<Chips, m![
                    Cap / ({ TileRows<Cap, DstElem, Inner> }),
                    Cap % ({ TileRows<Cap, DstElem, Inner> }),
                    { Inner }
                ]>()
            }
            .tile::<m![Cap / ({ TileRows<Cap, DstElem, Inner> })], 1, m![
                Cap / ({ TileRows<Cap, DstElem, Inner> })
                    = 1 # (Cap / ({ TileRows<Cap, DstElem, Inner> })),
                Cap % ({ TileRows<Cap, DstElem, Inner> }),
                { Inner }
            ]>(index % total)
            .to_hbm_view(&mut device.tdma, out.view_mut());
        }
        out
    }
}
