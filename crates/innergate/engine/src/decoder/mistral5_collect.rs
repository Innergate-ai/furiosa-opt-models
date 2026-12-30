//! Entries from anywhere in the attentions' pools side by side (innergate, 2026-12-30): what a prompt's rows chose from a
//! long text, as the kernels over windows of 2,048 want them. Two users of 8,192 entries a launch.

use super::mistral5_index_prompt_mask::{Dim, Eight, Slc, User};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

axes![Win = 4, Wide = 256];

type Chip = m![1];

/// Where in the pool every entry starts, in bytes.
pub type Tables = HbmTensor<i32, Chip, m![User, Slc, Win, Eight]>;
/// Keys or values.
pub type Entries = HbmTensor<f8e4m3, Chip, m![User, Win, Slc, Eight, Wide]>;
/// The indexer's keys.
pub type Keys = HbmTensor<f8e4m3, Chip, m![User, Win, Slc, Eight, Dim]>;

#[device(chip = 1)]
pub fn collect_entries(device: &mut Device, pool: &HbmBuffer, tables: &Tables, out: &mut Entries) {
    let entries: DmTensor<f8e4m3, Chip, m![User], m![Slc], m![Win, Eight, Wide]> =
        HbmTensorView::<f8e4m3, Chip, m![Wide]>::gather_buffer(pool).by_byte_offsets(tables).to_dm(&mut device.tdma);
    entries.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

#[device(chip = 1)]
pub fn collect_keys(device: &mut Device, pool: &HbmBuffer, tables: &Tables, out: &mut Keys) {
    let entries: DmTensor<f8e4m3, Chip, m![User], m![Slc], m![Win, Eight, Dim]> =
        HbmTensorView::<f8e4m3, Chip, m![Dim]>::gather_buffer(pool).by_byte_offsets(tables).to_dm(&mut device.tdma);
    entries.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
