//! NemoChonk's (Mistral 5) kernel checks on the chip; the model's class joins them once it loads
//! (innergate).

use super::super::tensor::Device;
use super::super::{Context, Error};
use super::Constructor;
use furiosa_opt_engine as engine;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::io;
use std::sync::PoisonError;

/// Adds the checks to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(pyo3::wrap_pyfunction!(check, module)?)?;
    Ok(())
}

/// No decoder yet.
pub(super) const CLASSES: &[(&str, Constructor)] = &[];

/// One kernel's check by name: (what, value) pairs, a second launch's microseconds among them.
#[pyo3::pyfunction]
fn check(py: Python<'_>, device: &Device, kernel: &str) -> Result<Vec<(String, f64)>, Error> {
    use engine::decoder::{
        mistral5_attend, mistral5_attn_block, mistral5_dense, mistral5_engine, mistral5_expert, mistral5_experts, mistral5_experts_prompt, mistral5_experts_sum, mistral5_front,
        mistral5_gdp, mistral5_gdp16, mistral5_gdp_block, mistral5_gdp_blocks, mistral5_gdp_flat, mistral5_gdp_prompt,
        mistral5_gdp_prompt_back, mistral5_gdp_prompt_prep, mistral5_gdp_read, mistral5_prompt_dense, mistral5_prompt_rows, mistral5_attn_prompt, mistral5_head, mistral5_join,
        mistral5_layer, mistral5_loads, mistral5_route, mistral5_shared,
        mistral5_wide,
    };
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(async {
            match kernel {
                "attend" => mistral5_attend::check(device).await,
                "dense" => mistral5_dense::check(device).await,
                "attnblock" => mistral5_attn_block::check(device).await,
                "expert" => mistral5_expert::check(device).await,
                "experts" => mistral5_experts::check(device).await,
                "front" => mistral5_front::check(device).await,
                "loads" => mistral5_loads::check(device).await,
                "wide" => mistral5_wide::check(device).await,
                "gdp" => mistral5_gdp::check(device).await,
                "gdpflat" => mistral5_gdp_flat::check(device).await,
                "gdpblock" => mistral5_gdp_block::check(device).await,
                "gdpblocks" => mistral5_gdp_blocks::check(device).await,
                "gdp16" => mistral5_gdp16::check(device).await,
                "head" => mistral5_head::check(device).await,
                "route" => mistral5_route::check(device).await,
                "gdpprompt" => mistral5_gdp_prompt::check(device).await,
                "gdpprep" => mistral5_gdp_prompt_prep::check(device).await,
                "gdpback" => mistral5_gdp_prompt_back::check(device).await,
                "gdpread" => mistral5_gdp_read::check(device).await,
                "textread" => mistral5_engine::check_read(device).await,
                "expertsprompt" => mistral5_experts_prompt::check(device).await,
                "expertssum" => mistral5_experts_sum::check(device).await,
                "promptrows" => mistral5_prompt_rows::check(device).await,
                "attnprompt" => mistral5_attn_prompt::check(device).await,
                "promptdense" => mistral5_prompt_dense::check(device).await,
                "text" => mistral5_engine::check(device).await,
                "shared" => mistral5_shared::check(device).await,
                "join" => mistral5_join::check(device).await,
                "layer" => mistral5_layer::check(device).await,
                other => Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("no check named {other}"),
                )),
            }
        })
    })?)
}
