//! NemoChonk's (Mistral 5) class, a `Decoder`, and its kernel checks on the chip (innergate).

use super::super::tensor::Device;
use super::super::{Context, Error};
use super::{Constructor, Decoder};
use furiosa_opt_engine as engine;
use furiosa_opt_engine::decoder::mistral5_guide::Guide;
use furiosa_opt_engine::decoder::mistral5_sample::Sampling;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::derive::gen_stub_pyclass;
use std::io;
use std::sync::PoisonError;

/// Adds the checks to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ForCausalLM>()?;
    module.add_function(pyo3::wrap_pyfunction!(check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(ready, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(introduce, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(numbers, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(guessed, module)?)?;
    Ok(())
}

/// The classes by name, each as the constructor of its objects.
pub(super) const CLASSES: &[(&str, Constructor)] = &[("ForCausalLM", Decoder::object::<ForCausalLM>)];

/// NemoChonk Nano's text model on two chips, then its greedy vocabulary head.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Decoder, module = "engine.mistral5")]
#[derive(Default)]
pub(super) struct ForCausalLM;

/// Whether each user of `keys` (the first block of its first recurrent group) can be in a call that waits for nothing.
/// With none ready, waits up to `seconds` for the first. `last`: the users of whose prompt one token is missing.
#[pyo3::pyfunction]
fn ready(py: Python<'_>, keys: Vec<u32>, last: Vec<bool>, seconds: f64) -> PyResult<Vec<bool>> {
    if last.len() != keys.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("`last` must have an entry a key"));
    }
    let patience = std::time::Duration::from_secs_f64(seconds.clamp(0.0, 1.0));
    Ok(py.detach(|| engine::decoder::mistral5_server::ready(&keys, &last, patience)))
}

/// A Python object that knows what may come next.
struct Asked(Py<PyAny>);

impl Asked {
    fn ask(&self, call: impl FnOnce(Python<'_>, &Py<PyAny>) -> PyResult<Py<PyAny>>) -> io::Result<Option<Vec<u8>>> {
        let mask = Python::attach(|py| -> PyResult<Option<pyo3::pybacked::PyBackedBytes>> { Ok(call(py, &self.0)?.extract(py)?) });
        Ok(mask.map_err(|error| io::Error::other(error.to_string()))?.map(|mask| mask.to_vec()))
    }
}

impl Guide for Asked {
    fn first(&mut self) -> io::Result<Option<Vec<u8>>> {
        self.ask(|py, guide| guide.call_method0(py, "first"))
    }

    fn after(&mut self, token: usize) -> io::Result<Option<Vec<u8>>> {
        self.ask(|py, guide| guide.call_method1(py, "after", (token,)))
    }
}

/// Tells of a new user, or one that starts anew, whose first call brings only what follows `prompt`: the scheduler has
/// found that much in its cache. The engine reads again what it does not have. `sampling`: temperature, top-p, top-k (0 for
/// all), min-p and seed of a user that does not take the best token. `guide`: an object whose `first()` and `after(token)`
/// give what may come next, a bit a token, or None for anything; called from a thread of the engine's.
/// `owner`: what the chips keep of its texts serves only users of the same number; 0: all without one.
#[pyo3::pyfunction]
#[pyo3(signature = (key, prompt, sampling=None, guide=None, owner=0))]
fn introduce(py: Python<'_>, key: u32, prompt: Vec<usize>, sampling: Option<(f32, f32, usize, f32, u64)>, guide: Option<Py<PyAny>>, owner: u64) -> PyResult<()> {
    let how = sampling.map(|(temperature, top_p, top_k, min_p, seed)| Sampling { temperature, top_p, top_k, min_p, seed });
    if how.is_some_and(|how| !(how.temperature > 0.0 && how.temperature.is_finite() && how.top_p > 0.0 && (0.0..=1.0).contains(&how.min_p))) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!("no way to draw tokens: {how:?}")));
    }
    py.detach(|| engine::decoder::mistral5_server::introduce(key, prompt, how, guide.map(|guide| Box::new(Asked(guide)) as Box<dyn Guide>), owner));
    Ok(())
}

/// The scheduler's block numbers for a user's whole pages and for the states after them, 0 for none, before the call that
/// ends its prompt. The state after every `every` pages is kept too, for texts that will part from this one; 0: none.
#[pyo3::pyfunction]
fn numbers(py: Python<'_>, key: u32, pages: Vec<u32>, states: Vec<u32>, every: usize) {
    py.detach(|| engine::decoder::mistral5_server::numbers(key, &pages, &states, every));
}

/// What came of guessed tokens since the last call: users' steps with guesses, the guesses, and how many held, by their place.
#[pyo3::pyfunction]
fn guessed(py: Python<'_>) -> (usize, usize, Vec<usize>) {
    let guessed = py.detach(engine::decoder::mistral5_server::guessed);
    (guessed.steps, guessed.guesses, guessed.held.to_vec())
}

/// One kernel's check by name: (what, value) pairs, a second launch's microseconds among them.
#[pyo3::pyfunction]
fn check(py: Python<'_>, device: &Device, kernel: &str) -> Result<Vec<(String, f64)>, Error> {
    use engine::decoder::{
        mistral5_attend, mistral5_attend_loads, mistral5_attn_block, mistral5_attn_turn, mistral5_dense, mistral5_engine, mistral5_exchange, mistral5_meet, mistral5_meet_prompt, mistral5_layer_pair, mistral5_gdp_half, mistral5_expert, mistral5_experts, mistral5_experts_half, mistral5_experts_half_prompt, mistral5_experts_prompt, mistral5_experts_sum, mistral5_front, mistral5_index_front, mistral5_index_prompt_front, mistral5_attn_prompt_wide, mistral5_index_prompt_mask, mistral5_index_scan,
        mistral5_gdp, mistral5_gdp16, mistral5_gdp_block, mistral5_gdp_blocks, mistral5_gdp_flat, mistral5_gdp_front4, mistral5_gdp_prompt, mistral5_gdp_prompt_back, mistral5_gdp_prompt_prep, mistral5_gdp_read, mistral5_index_scores, mistral5_prompt_dense, mistral5_prompt_rows, mistral5_attn_prompt, mistral5_head, mistral5_join, mistral5_draft_enter, mistral5_gdp_move, mistral5_gdp_one4,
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
                "attendloads" => mistral5_attend_loads::check(device).await,
                "dense" => mistral5_dense::check(device).await,
                "attnblock" => mistral5_attn_block::check(device).await,
                "attnturn" => mistral5_attn_turn::check(device).await,
                "indexscores" => mistral5_index_scores::check(device).await,
                "gdpfour" => mistral5_gdp_flat::check4x4(device).await,
                "draftenter" => mistral5_draft_enter::check(device).await,
                "gdpmove" => mistral5_gdp_move::check(device).await,
                "gdpone4" => mistral5_gdp_one4::check(device).await,
                "expert" => mistral5_expert::check(device).await,
                "experts" => mistral5_experts::check(device).await,
                "front" => mistral5_front::check(device).await,
                "indexfront" => mistral5_index_front::check(device).await,
                "indexfront256" => mistral5_index_prompt_front::check(device).await,
                "indexmask" => mistral5_index_prompt_mask::check(device).await,
                "indexscan" => mistral5_index_scan::check(device).await,
                "exchange" => mistral5_exchange::check(device).await,
                "meet" => mistral5_meet::check(device).await,
                "meetprompt" => mistral5_meet_prompt::check(device).await,
                "layerpair" => mistral5_layer_pair::check(device).await,
                "gdphalf" => mistral5_gdp_half::check(device).await,
                "expertshalf" => mistral5_experts_half::check(device).await,
                "expertshalfprompt" => mistral5_experts_half_prompt::check(device).await,
                "attnwide" => mistral5_attn_prompt_wide::check(device).await,
                "loads" => mistral5_loads::check(device).await,
                "wide" => mistral5_wide::check(device).await,
                "gdp" => mistral5_gdp::check(device).await,
                "gdpflat" => mistral5_gdp_flat::check(device).await,
                "gdpblock" => mistral5_gdp_block::check(device).await,
                "gdpone" => mistral5_gdp_block::check_block(device).await,
                "gdpblocks" => mistral5_gdp_blocks::check(device).await,
                "gdp16" => mistral5_gdp16::check(device).await,
                "gdpfront4" => mistral5_gdp_front4::check(device).await,
                "head" => mistral5_head::check(device).await,
                "route" => mistral5_route::check(device).await,
                "gdpprompt" => mistral5_gdp_prompt::check(device).await,
                "gdpprep" => mistral5_gdp_prompt_prep::check(device).await,
                "gdpback" => mistral5_gdp_prompt_back::check(device).await,
                "gdpread" => mistral5_gdp_read::check(device).await,
                "gdpends" => mistral5_gdp_read::check_ends(device).await,
                "gdplone" => mistral5_gdp_read::check_lone(device).await,
                "textread" => mistral5_engine::check_read(device).await,
                "long" => mistral5_engine::check_long(device).await,
                "longread" => mistral5_engine::check_long_read(device).await,
                "beside" => mistral5_engine::check_beside(device).await,
                "expertsprompt" => mistral5_experts_prompt::check(device).await,
                "expertssum" => mistral5_experts_sum::check(device).await,
                "promptrows" => mistral5_prompt_rows::check(device).await,
                "attnprompt" => mistral5_attn_prompt::check(device).await,
                "promptdense" => mistral5_prompt_dense::check(device).await,
                "text" => mistral5_engine::check(device).await,
                "textpair" => mistral5_engine::pair::check(device).await,
                "leap" => mistral5_engine::draft::check_leap(device).await,
                "leaprows" => mistral5_engine::draft::check_leap_rows(device).await,
                "leapblocks" => mistral5_engine::draft::check_leap_blocks(device).await,
                "neighbours" => mistral5_engine::draft::check_neighbours(device).await,
                "parting" => mistral5_engine::draft::check_parting(device).await,
                "guess" => mistral5_engine::draft::check_guess(device).await,
                "readpair" => mistral5_engine::pair::check_read(device).await,
                "readlone" => mistral5_engine::pair::check_lone(device).await,
                "resume" => mistral5_engine::pair::check_resume(device).await,
                "readstep" => mistral5_engine::pair::check_between(device).await,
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
