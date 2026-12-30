// STUB until nemochonk-i1e3 is merged.
use super::mistral5_attn_prompt::{Gathered, PromptQueries};
use super::mistral5_gdp_prompt::{Blk, Tok};
use super::qwen4_attn::{D, P8, Ps};
use furiosa_opt_std::prelude::*;
axes![Win = 4];
type Chip = m![1];
pub type Entries4 = HbmTensor<f8e4m3, Chip, m![Win, Ps, P8, D]>;
pub type Mask4 = HbmTensor<f32, Chip, m![Ps, Blk, Tok, Win, P8]>;
#[device(chip = 1)]
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn attn_prompt_heads4(
    device: &mut Device, queries: &PromptQueries, key0: &Entries4, value0: &Entries4, key1: &Entries4, value1: &Entries4,
    mask0: &Mask4, mask1: &Mask4, out0: &mut Gathered, out1: &mut Gathered,
) {
}
