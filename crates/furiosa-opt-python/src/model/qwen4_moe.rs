//! The Qwen4 MoE class a load of a Qwen4 MoE checkpoint returns, a `Decoder`:
//! `ForConditionalGeneration`, whose calls return the greedy token of each kept row (text only).

use super::super::tensor::Device;
use super::super::{Context, Error, Shared};
use super::{Checkpoint, Constructor, Decoder};
use furiosa_opt_engine as engine;
use furiosa_opt_std::prelude::Device as EngineDevice;
use furiosa_opt_std::prelude::bf16;
use furiosa_opt_std::runtime::HbmBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::PoisonError;

/// Adds the Qwen4 MoE class to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ForConditionalGeneration>()?;
    module.add_class::<Projections>()?;
    module.add_class::<HyperConnections>()?;
    module.add_class::<GatedDelta>()?;
    module.add_class::<FullAttention>()?;
    module.add_class::<KvPool>()?;
    module.add_class::<IndexScores>()?;
    module.add_class::<IndexerPrep>()?;
    module.add_class::<KvAttention>()?;
    module.add_class::<KvDecodeAttention>()?;
    module.add_function(pyo3::wrap_pyfunction!(bench_transfers, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(ready, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(trace_start, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(tail_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(gemv_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(dense8_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(rows16_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(wide_loads_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(router_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(front16_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(gdn_mx_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(back16_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(bank8_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(bank8h_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(combine_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(attn_joined_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(half_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(prep8_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(join_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(tokens4p_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(tokens16p_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(tokens16j_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(tokens16s_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(tokens16r_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(gdn_layer16_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(moe_layer16_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(ring_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(quant4_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(hoist_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(early_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(index4_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(index16_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(xfer_probe, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(front_dm_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(pair_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(ple16_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(gdn_backs_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(chunk_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(scores16_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(attn_fronts_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(one_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(rings_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(attend_g8_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(attn23_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(attend_users_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(scores_users_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(final_mix_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(mix_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(route_check, module)?)?;
    module.add_function(pyo3::wrap_pyfunction!(trace_stop, module)?)?;
    Ok(())
}

/// The Qwen4 MoE classes by name, each as the constructor of its objects.
pub(super) const CLASSES: &[(&str, Constructor)] = &[(
    "ForConditionalGeneration",
    Decoder::object::<ForConditionalGeneration>,
)];

/// HF `Qwen4MoeForConditionalGeneration`'s text model, loaded on a device: the hybrid decoder, then
/// its greedy vocabulary head.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Decoder, module = "engine.qwen4_moe")]
#[derive(Default)]
pub(super) struct ForConditionalGeneration;

/// Qwen4 MoE's weight-heavy projections in the HBM of one device, one BF16 row a call: a host
/// program runs the rest of the model and calls these (innergate's stepping stone to the full
/// decoder). Names are checkpoint names without `.weight`, as `names` lists them.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen4_moe")]
pub(super) struct Projections {
    inner: engine::decoder::qwen4_project::Projections,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl Projections {
    /// Every served projection of `checkpoint`, read into the HBM of `device`.
    #[new]
    fn new(py: Python<'_>, checkpoint: &Checkpoint, device: &Device) -> Result<Self, Error> {
        let context = device.0.clone();
        let inner = py.detach(|| {
            let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
            engine::decoder::qwen4_project::Projections::load(
                &mut shared.device,
                &checkpoint.0,
                |layer| eprintln!("qwen4 projections: layer {layer} loaded"),
            )
        })?;
        Ok(Self { inner, context })
    }

    /// The served names.
    fn names(&self) -> Vec<String> {
        self.inner.names().map(str::to_owned).collect()
    }

    /// The input and output widths of `name`, or None.
    fn shape(&self, name: &str) -> Option<(usize, usize)> {
        self.inner.shape(name)
    }

    /// Projection `name` of one row, `row` its BF16 inputs as little-endian bytes; returns the BF16
    /// outputs as bytes.
    fn project<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        row: &Bound<'py, PyBytes>,
    ) -> Result<Bound<'py, PyBytes>, Error> {
        let row = row.as_bytes();
        if row.len() % 2 != 0 {
            return Err(PyValueError::new_err("a BF16 row has an even byte count").into());
        }
        let input: Vec<bf16> = (row.chunks_exact(2))
            .map(|pair| bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])))
            .collect();
        let output = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(self.inner.project(device, name, input))
        })?;
        let bytes: Vec<u8> = (output.iter())
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect();
        Ok(PyBytes::new(py, &bytes))
    }
}

/// BF16 values from little-endian bytes.
fn values(bytes: &[u8]) -> Result<Vec<bf16>, Error> {
    if bytes.len() % 2 != 0 {
        return Err(PyValueError::new_err("BF16 values have an even byte count").into());
    }
    Ok((bytes.chunks_exact(2))
        .map(|pair| bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])))
        .collect())
}

/// Little-endian bytes of BF16 values.
fn bytes<'py>(py: Python<'py>, values: &[bf16]) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = (values.iter())
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect();
    PyBytes::new(py, &bytes)
}

/// Qwen4 MoE's hyper-connection mixers in the HBM of one device, one BF16 row (4 x 2048) a call;
/// the host supplies each mixer's weights (innergate's stepping stone to the full decoder).
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen4_moe")]
pub(super) struct HyperConnections {
    inner: std::sync::Mutex<engine::decoder::qwen4_hc::HyperConnections>,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl HyperConnections {
    /// No mixers yet, on `device`; `epsilon` is the norms' epsilon.
    #[new]
    fn new(py: Python<'_>, device: &Device, epsilon: f32) -> Result<Self, Error> {
        let context = device.0.clone();
        let inner = py.detach(|| {
            let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(engine::decoder::qwen4_hc::HyperConnections::new(
                device, epsilon,
            ))
        })?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
            context,
        })
    }

    /// Adds mixer `name`: `offset` its norm weight (8192), `down` [256, 8192] divided by 4, `up`
    /// [8192, 256], `inject` [256, 8192] divided by 4 and zero-padded, or None; BF16 bytes.
    #[pyo3(signature = (name, offset, down, up, inject=None))]
    fn add(
        &self,
        py: Python<'_>,
        name: String,
        offset: &Bound<'_, PyBytes>,
        down: &Bound<'_, PyBytes>,
        up: &Bound<'_, PyBytes>,
        inject: Option<&Bound<'_, PyBytes>>,
    ) -> Result<(), Error> {
        let offset = values(offset.as_bytes())?;
        let down = values(down.as_bytes())?;
        let up = values(up.as_bytes())?;
        let inject = inject.map(|inject| values(inject.as_bytes())).transpose()?;
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.add(device, name, offset, down, up, inject))
        })?;
        Ok(())
    }

    /// Mixer `name` of one row (BF16 bytes): the mixed row's bytes and, but for the final mixer,
    /// the bytes of its 256 gates (the first 4 defined).
    fn forward<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        row: &Bound<'py, PyBytes>,
    ) -> Result<(Bound<'py, PyBytes>, Option<Bound<'py, PyBytes>>), Error> {
        let input = values(row.as_bytes())?;
        let (mixed, gates) = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.forward(device, name, input))
        })?;
        Ok((bytes(py, &mixed), gates.map(|gates| bytes(py, &gates))))
    }

    /// The normalized streams of mixer `name` for one row, as BF16 bytes.
    fn normed<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        row: &Bound<'py, PyBytes>,
    ) -> Result<Bound<'py, PyBytes>, Error> {
        let input = values(row.as_bytes())?;
        let normed = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.normed(device, name, input))
        })?;
        Ok(bytes(py, &normed))
    }
}

/// F32 values from little-endian bytes.
fn floats(bytes: &[u8]) -> Result<Vec<f32>, Error> {
    if bytes.len() % 4 != 0 {
        return Err(PyValueError::new_err("F32 values take 4 bytes each").into());
    }
    Ok((bytes.chunks_exact(4))
        .map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]]))
        .collect())
}

fn float_bytes<'py>(py: Python<'py>, values: &[f32]) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = (values.iter())
        .flat_map(|value| value.to_le_bytes())
        .collect();
    PyBytes::new(py, &bytes)
}

/// I32 values from little-endian bytes.
fn integers(bytes: &[u8]) -> Result<Vec<i32>, Error> {
    if bytes.len() % 4 != 0 {
        return Err(PyValueError::new_err("I32 values take 4 bytes each").into());
    }
    Ok((bytes.chunks_exact(4))
        .map(|four| i32::from_le_bytes([four[0], four[1], four[2], four[3]]))
        .collect())
}

/// One Qwen4 MoE gated delta-net layer on a device, from its projected rows to o (before the gated
/// norm), with one sequence's state (innergate's stepping stone). Weights are F32 bytes and rows BF16
/// bytes, in the kernel's layouts.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen4_moe")]
pub(super) struct GatedDelta {
    inner: std::sync::Mutex<(
        engine::decoder::qwen4_gdn::GdnWeights,
        engine::decoder::qwen4_gdn::GdnSequence,
    )>,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl GatedDelta {
    /// The layer: conv taps of q, k ([16, 8, 4, 16]) and v ([16, 2, 16, 4, 8]), gate constants
    /// ([16, 2, 8]: shift, sign, factor); a fresh sequence.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        device: &Device,
        q_taps: &Bound<'_, PyBytes>,
        k_taps: &Bound<'_, PyBytes>,
        v_taps: &Bound<'_, PyBytes>,
        shift: &Bound<'_, PyBytes>,
        sign: &Bound<'_, PyBytes>,
        factor: &Bound<'_, PyBytes>,
    ) -> Result<Self, Error> {
        let context = device.0.clone();
        let args = [q_taps, k_taps, v_taps, shift, sign, factor].map(|b| floats(b.as_bytes()));
        let [q_taps, k_taps, v_taps, shift, sign, factor] = args;
        let (q_taps, k_taps, v_taps, shift, sign, factor) =
            (q_taps?, k_taps?, v_taps?, shift?, sign?, factor?);
        let inner = py.detach(|| {
            let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(async {
                let weights = engine::decoder::qwen4_gdn::GdnWeights::new(
                    device, q_taps, k_taps, v_taps, shift, sign, factor,
                )
                .await?;
                let sequence = engine::decoder::qwen4_gdn::GdnSequence::new(device).await?;
                std::io::Result::Ok((weights, sequence))
            })
        })?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
            context,
        })
    }

    /// Starts a fresh sequence.
    fn reset(&self, py: Python<'_>) -> Result<(), Error> {
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            inner.1 = runtime.block_on(engine::decoder::qwen4_gdn::GdnSequence::new(device))?;
            std::io::Result::Ok(())
        })?;
        Ok(())
    }

    /// The recurrent state ([2, 16, 16, 128, 8] F32 bytes).
    fn state<'py>(&self, py: Python<'py>) -> Result<Bound<'py, PyBytes>, Error> {
        let values = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.1.state(device))
        })?;
        Ok(float_bytes(py, &values))
    }

    /// One token from its projected rows (BF16 bytes: q, k [16, 128], v [16, 2, 16, 8], a/b
    /// [16, 2, 8]); returns o (BF16 bytes, v's order).
    fn token<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'py, PyBytes>,
        k: &Bound<'py, PyBytes>,
        v: &Bound<'py, PyBytes>,
        ab: &Bound<'py, PyBytes>,
    ) -> Result<Bound<'py, PyBytes>, Error> {
        let (q, k, v, ab) = (
            values(q.as_bytes())?,
            values(k.as_bytes())?,
            values(v.as_bytes())?,
            values(ab.as_bytes())?,
        );
        let o = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            let (weights, sequence) = &mut *inner;
            runtime.block_on(sequence.token(device, weights, q, k, v, ab))
        })?;
        Ok(bytes(py, &o))
    }
}

/// Qwen4 MoE's full attention layers on a device for one sequence of up to 2048 positions: each
/// call writes a position's key and value, then attends its query row (innergate's stepping stone).
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen4_moe")]
pub(super) struct FullAttention {
    inner: std::sync::Mutex<engine::decoder::qwen4_attn::AttnSequence>,
    layers: usize,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl FullAttention {
    /// `layers` attention layers' zeroed caches.
    #[new]
    fn new(py: Python<'_>, device: &Device, layers: usize) -> Result<Self, Error> {
        let context = device.0.clone();
        let inner = py.detach(|| {
            let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(engine::decoder::qwen4_attn::AttnSequence::new(
                device, layers,
            ))
        })?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
            layers,
            context,
        })
    }

    /// Starts a fresh sequence (zeroed caches).
    fn reset(&self, py: Python<'_>) -> Result<(), Error> {
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            *inner = runtime.block_on(engine::decoder::qwen4_attn::AttnSequence::new(
                device,
                self.layers,
            ))?;
            std::io::Result::Ok(())
        })?;
        Ok(())
    }

    /// Layer `layer` at `position`: `q` F32 bytes [2 KV heads, 8 groups, 256], normed, rotated and
    /// scaled by 1/16; `k`, `v` BF16 bytes [2, 256]. Returns F32 bytes [8 groups, 2, 256].
    #[allow(clippy::too_many_arguments)]
    fn token<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        position: usize,
        q: &Bound<'py, PyBytes>,
        k: &Bound<'py, PyBytes>,
        v: &Bound<'py, PyBytes>,
    ) -> Result<Bound<'py, PyBytes>, Error> {
        let (q, k, v) = (
            floats(q.as_bytes())?,
            values(k.as_bytes())?,
            values(v.as_bytes())?,
        );
        let out = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.token(device, layer, position, q, k, v))
        })?;
        Ok(float_bytes(py, &out))
    }
}

/// Qwen4 MoE's ten-layer shared paged FP8 cache, with host page tables for checking its commits.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen4_moe")]
pub(super) struct KvPool {
    inner: std::sync::Mutex<engine::decoder::qwen4_kvcommit::KvPool>,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl KvPool {
    /// A pool of `pages` physical pages and `slots` sequence page tables on `device`.
    #[new]
    fn new(py: Python<'_>, device: &Device, pages: usize, slots: usize) -> Result<Self, Error> {
        let context = device.0.clone();
        let inner = py.detach(|| {
            let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(engine::decoder::qwen4_kvcommit::KvPool::new(
                device, pages, slots,
            ))
        })?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
            context,
        })
    }

    /// Takes pages until `slot` holds positions `0..positions`.
    fn reserve(&self, py: Python<'_>, slot: usize, positions: usize) -> Result<(), Error> {
        py.detach(|| {
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            inner.reserve(slot, positions)
        })?;
        Ok(())
    }

    /// Returns every page `slot` holds to the free list.
    fn release(&self, py: Python<'_>, slot: usize) -> Result<(), Error> {
        py.detach(|| {
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            inner.release(slot)
        })?;
        Ok(())
    }

    /// Commits BF16 `keys` and `values` [128, 2, 256] at 16-row-aligned `start` of `slot` in `layer`.
    fn commit_chunk(
        &self,
        py: Python<'_>,
        layer: usize,
        slot: usize,
        start: usize,
        keys: &Bound<'_, PyBytes>,
        values: &Bound<'_, PyBytes>,
    ) -> Result<(), Error> {
        let (keys, values) = (
            self::values(keys.as_bytes())?,
            self::values(values.as_bytes())?,
        );
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.commit_chunk(device, layer, slot, start, keys, values))
        })?;
        Ok(())
    }

    /// Commits BF16 rows [R, 2, 256], R at most 64; `rows` holds each row's `(slot, position)`.
    fn commit_rows(
        &self,
        py: Python<'_>,
        layer: usize,
        rows: Vec<(usize, usize)>,
        keys: &Bound<'_, PyBytes>,
        values: &Bound<'_, PyBytes>,
    ) -> Result<(), Error> {
        let (keys, values) = (
            self::values(keys.as_bytes())?,
            self::values(values.as_bytes())?,
        );
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.commit_rows(device, layer, &rows, keys, values))
        })?;
        Ok(())
    }

    /// Reads `slot`'s keys and values at `from..to` of `layer`, as F32 bytes [to - from, 2, 256].
    fn read_back<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        slot: usize,
        from: usize,
        to: usize,
    ) -> Result<(Bound<'py, PyBytes>, Bound<'py, PyBytes>), Error> {
        let (keys, values) = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.read_back(device, layer, slot, from, to))
        })?;
        Ok((float_bytes(py, &keys), float_bytes(py, &values)))
    }
}

/// Qwen4 QSA indexer scores over 1,024-block tiles of one layer's BF16 block-key pool.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen4_moe")]
pub(super) struct IndexScores {
    inner: std::sync::Mutex<engine::decoder::qwen4_index_score::IndexScores>,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl IndexScores {
    /// Allocates a block-key pool of `pages` 1 KiB pages on `device`.
    #[new]
    fn new(py: Python<'_>, device: &Device, pages: usize) -> Result<Self, Error> {
        let context = device.0.clone();
        let inner = py.detach(|| {
            let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(engine::decoder::qwen4_index_score::IndexScores::new(
                device, pages,
            ))
        })?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
            context,
        })
    }

    /// Replaces the complete raw BF16 pool in `[pages, 4, 128]` order.
    fn upload(&self, py: Python<'_>, block_keys: &Bound<'_, PyBytes>) -> Result<(), Error> {
        let block_keys = block_keys.as_bytes().to_vec();
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.upload(device, &block_keys))
        })?;
        Ok(())
    }

    /// Scores one tile for `q` FP32 bytes `[R, 4, 128]`, R 1 or 128, at 256 I32 page byte offsets;
    /// returns FP32 `[R, 1024]` bytes.
    fn run<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'_, PyBytes>,
        page_offsets: Vec<i32>,
    ) -> Result<Bound<'py, PyBytes>, Error> {
        let q = floats(q.as_bytes())?;
        let out = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.run(device, q, page_offsets))
        })?;
        Ok(float_bytes(py, &out))
    }
}

async fn upload_pool(device: &mut EngineDevice, bytes: &[u8]) -> std::io::Result<HbmBuffer> {
    let buffer = HbmBuffer::alloc(device, bytes.len()).map_err(std::io::Error::other)?;
    let mut alias = buffer.alias(..).map_err(std::io::Error::other)?;
    let pairs = vec![(
        bytes,
        alias.slice_mut(0, ..).map_err(std::io::Error::other)?,
    )];
    device
        .pdma
        .to_hbm(pairs)
        .await
        .map_err(std::io::Error::other)?;
    Ok(buffer)
}

async fn download_pool(device: &mut EngineDevice, buffer: &HbmBuffer) -> std::io::Result<Vec<u8>> {
    let bytes = buffer
        .alias(..)
        .map_err(std::io::Error::other)?
        .to_host(&mut device.pdma)
        .await
        .map_err(std::io::Error::other)?;
    Ok(bytes.to_vec())
}

fn query_angles(values: &[f32]) -> Vec<f32> {
    (0..4).flat_map(|_| values.iter().copied()).collect()
}

/// Qwen4 QSA indexer query and block-key preparation for one sequence slot on a device.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen4_moe")]
pub(super) struct IndexerPrep {
    inner: std::sync::Mutex<engine::decoder::qwen4_indexer::IndexerPrep>,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl IndexerPrep {
    /// Constructs the prep from the checkpoint's two BF16 `[128]` norm weight vectors.
    #[new]
    fn new(
        py: Python<'_>,
        device: &Device,
        q_norm: &Bound<'_, PyBytes>,
        k_norm: &Bound<'_, PyBytes>,
    ) -> Result<Self, Error> {
        let context = device.0.clone();
        let (q_norm, k_norm) = (values(q_norm.as_bytes())?, values(k_norm.as_bytes())?);
        let inner = py.detach(|| {
            let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(engine::decoder::qwen4_indexer::IndexerPrep::new(
                device, q_norm, k_norm,
            ))
        })?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
            context,
        })
    }

    /// Prepares BF16 `q` `[128, 4, 128]` and `raw_k` `[128, 128]`. `cos` and `sin` are FP32
    /// `[128, 32]` BF16-valued angle rows. `pool` is the raw BF16 block-key pool and `page_offsets`
    /// its eight I32 page offsets. Returns FP32 `[128, 4, 128]` query bytes and updated pool bytes.
    fn chunk<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'_, PyBytes>,
        raw_k: &Bound<'_, PyBytes>,
        cos: &Bound<'_, PyBytes>,
        sin: &Bound<'_, PyBytes>,
        pool: &Bound<'_, PyBytes>,
        page_offsets: Vec<i32>,
    ) -> Result<(Bound<'py, PyBytes>, Bound<'py, PyBytes>), Error> {
        let (q, raw_k, cos, sin) = (
            values(q.as_bytes())?,
            values(raw_k.as_bytes())?,
            floats(cos.as_bytes())?,
            floats(sin.as_bytes())?,
        );
        let pool = pool.as_bytes().to_vec();
        let (query, pool) = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(async {
                let mut device_pool = upload_pool(device, &pool).await?;
                let query = inner
                    .chunk(device, q, raw_k, cos, sin, page_offsets, &mut device_pool)
                    .await?;
                let pool = download_pool(device, &device_pool).await?;
                std::io::Result::Ok((query, pool))
            })
        })?;
        Ok((float_bytes(py, &query), PyBytes::new(py, &pool)))
    }

    /// Prepares one row at `position` from BF16 `q` `[4, 128]` and `raw_k` `[128]`. Query and
    /// block-start angles are FP32 `[32]` BF16 values. `block_key_offset` names the completed
    /// key's pool byte offset, or the sink for an incomplete block. Returns FP32 `[4, 128]` query
    /// bytes and the updated pool bytes; calls in position order retain the four-raw-key ring.
    #[allow(clippy::too_many_arguments)]
    fn row<'py>(
        &self,
        py: Python<'py>,
        position: usize,
        q: &Bound<'_, PyBytes>,
        raw_k: &Bound<'_, PyBytes>,
        q_cos: &Bound<'_, PyBytes>,
        q_sin: &Bound<'_, PyBytes>,
        k_cos: &Bound<'_, PyBytes>,
        k_sin: &Bound<'_, PyBytes>,
        pool: &Bound<'_, PyBytes>,
        block_key_offset: i32,
    ) -> Result<(Bound<'py, PyBytes>, Bound<'py, PyBytes>), Error> {
        let (q, raw_k, q_cos, q_sin, k_cos, k_sin) = (
            values(q.as_bytes())?,
            values(raw_k.as_bytes())?,
            floats(q_cos.as_bytes())?,
            floats(q_sin.as_bytes())?,
            floats(k_cos.as_bytes())?,
            floats(k_sin.as_bytes())?,
        );
        let pool = pool.as_bytes().to_vec();
        let (query, pool) = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(async {
                let mut device_pool = upload_pool(device, &pool).await?;
                let query = inner
                    .row(
                        device,
                        position,
                        q,
                        raw_k,
                        query_angles(&q_cos),
                        query_angles(&q_sin),
                        k_cos,
                        k_sin,
                        block_key_offset,
                        &mut device_pool,
                    )
                    .await?;
                let pool = download_pool(device, &device_pool).await?;
                std::io::Result::Ok((query, pool))
            })
        })?;
        Ok((float_bytes(py, &query), PyBytes::new(py, &pool)))
    }
}

/// Qwen4 attention over per-row tables of one layer's FP8 key and value pools.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen4_moe")]
pub(super) struct KvAttention {
    inner: std::sync::Mutex<engine::decoder::qwen4_kvattn::KvAttention>,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl KvAttention {
    /// Allocates key and value pools of `pages` 16-token pages each.
    #[new]
    fn new(py: Python<'_>, device: &Device, pages: usize) -> Result<Self, Error> {
        let context = device.0.clone();
        let inner = py.detach(|| {
            let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
            engine::decoder::qwen4_kvattn::KvAttention::new(&mut shared.device, pages)
        })?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
            context,
        })
    }

    /// Replaces the layer's pools with raw FP8 bytes in `[pages, 16, 2, 256]` order.
    fn upload(
        &self,
        py: Python<'_>,
        keys: &Bound<'_, PyBytes>,
        values: &Bound<'_, PyBytes>,
    ) -> Result<(), Error> {
        let (keys, values) = (keys.as_bytes().to_vec(), values.as_bytes().to_vec());
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.upload(device, keys, values))
        })?;
        Ok(())
    }

    /// Attends 1, 16 or 128 rows: `q` FP32 `[R, 2, 8, 256]`, `table` I32 `[R, 513]` block byte
    /// offsets, and `bias` FP32 `[R, 513, 4]`; returns FP32 `[R, 8, 2, 256]` bytes.
    fn attend<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'_, PyBytes>,
        table: &Bound<'_, PyBytes>,
        bias: &Bound<'_, PyBytes>,
    ) -> Result<Bound<'py, PyBytes>, Error> {
        let (q, table, bias) = (
            floats(q.as_bytes())?,
            integers(table.as_bytes())?,
            floats(bias.as_bytes())?,
        );
        let out = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.attend(device, q, table, bias))
        })?;
        Ok(float_bytes(py, &out))
    }
}

/// One decode row's attention over raw paged FP8 key and value pools.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen4_moe")]
pub(super) struct KvDecodeAttention {
    inner: std::sync::Mutex<engine::decoder::qwen4_kvattn_decode::KvDecodeAttention>,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl KvDecodeAttention {
    /// Allocates every attention layer's key and value pools with `pages` physical pages.
    #[new]
    fn new(py: Python<'_>, device: &Device, pages: usize) -> Result<Self, Error> {
        let context = device.0.clone();
        let inner = py.detach(|| {
            let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
            engine::decoder::qwen4_kvattn_decode::KvDecodeAttention::new(&mut shared.device, pages)
        })?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
            context,
        })
    }

    /// Uploads a layer's complete raw E4M3 key and value pool byte arrays.
    fn upload(
        &self,
        py: Python<'_>,
        layer: usize,
        keys: &Bound<'_, PyBytes>,
        values: &Bound<'_, PyBytes>,
    ) -> Result<(), Error> {
        let (keys, values) = (keys.as_bytes().to_vec(), values.as_bytes().to_vec());
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.upload(device, layer, &keys, &values))
        })?;
        Ok(())
    }

    /// Attends `q` (FP32 bytes [2, 8, 256], normed, rotated and scaled by 1/16) over the 513 I32
    /// block byte offsets and FP32 [513, 4] bias. Returns BF16 bytes [2, 8, 256] in head order.
    fn run<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        q: &Bound<'_, PyBytes>,
        entries: Vec<i32>,
        bias: &Bound<'_, PyBytes>,
    ) -> Result<Bound<'py, PyBytes>, Error> {
        let (q, bias) = (floats(q.as_bytes())?, floats(bias.as_bytes())?);
        let entries: [i32; engine::decoder::qwen4_kvpool::ENTRIES] =
            entries.try_into().map_err(|entries: Vec<i32>| {
                PyValueError::new_err(format!("expected 513 table entries, not {}", entries.len()))
            })?;
        let out = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.run(device, layer, q, &entries, bias))
        })?;
        Ok(bytes(py, &out))
    }

    /// Attends 128 rows in one launch. `q` is FP32 `[128, 2, 8, 256]`, `entries` is flattened I32
    /// `[128, 513]`, and `bias` is FP32 `[128, 513, 4]`. Returns BF16 `[128, 2, 8, 256]` bytes.
    fn run_many<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        q: &Bound<'_, PyBytes>,
        entries: Vec<i32>,
        bias: &Bound<'_, PyBytes>,
    ) -> Result<Bound<'py, PyBytes>, Error> {
        let (q, bias) = (floats(q.as_bytes())?, floats(bias.as_bytes())?);
        let out = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.run_many(device, layer, q, entries, bias))
        })?;
        Ok(bytes(py, &out))
    }

    /// Attends the same rows through 512-block union windows. `offsets` is `[W, 512]` I32 block
    /// byte offsets, sink-padded in the last window; `union` is the number of valid offsets.
    fn run_union<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        q: &Bound<'_, PyBytes>,
        entries: Vec<i32>,
        bias: &Bound<'_, PyBytes>,
        offsets: Vec<i32>,
        union: usize,
    ) -> Result<Bound<'py, PyBytes>, Error> {
        let (q, bias) = (floats(q.as_bytes())?, floats(bias.as_bytes())?);
        let out = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            runtime.block_on(inner.run_union(device, layer, q, entries, bias, offsets, union))
        })?;
        Ok(bytes(py, &out))
    }
}

/// Host-transfer and launch micro-benchmarks: (name, mean microseconds) over `n` runs (innergate).
#[pyo3::pyfunction]
fn bench_transfers(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_bench::transfers(device, n))
    })?)
}

/// The tail kernels against their host formulas: (name, share equal, count off) (innergate).
#[pyo3::pyfunction]
fn tail_check(py: Python<'_>, device: &Device) -> Result<Vec<(String, f64, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_tail::check(device))
    })?)
}

/// The whole-row GEMV against fom's dense: agreement and microseconds a launch (innergate).
#[pyo3::pyfunction]
fn gemv_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_gemv::check(device, n))
    })?)
}

/// The block-FP8 prefill row projection against FP32 host and the BF16 projection (innergate).
#[pyo3::pyfunction]
fn dense8_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_prefill::dense8_check(device, n))
    })?)
}

/// 16 rows' routed experts in one launch against two launches a row (innergate).
#[pyo3::pyfunction]
fn rows16_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(async {
            let mut report = engine::decoder::qwen4_rows16::check(device, n).await?;
            report.extend(engine::decoder::qwen4_bank::rows16_check(device, n).await?);
            report.extend(engine::decoder::qwen4_head16::check(device, n).await?);
            Ok::<_, std::io::Error>(report)
        })
    })?)
}

/// The prefill experts' kernel weight loads in three layouts: cost a launch and agreement with
/// the image (innergate).
#[pyo3::pyfunction]
fn wide_loads_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_experts_wide::loads_check(device, n))
    })?)
}

/// The router front with its rows written once against the old one (innergate).
#[pyo3::pyfunction]
fn router_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_prefill::router_check(device, n))
    })?)
}

/// A decode step's fronts over 16 rows against the 128-row ones (innergate).
#[pyo3::pyfunction]
fn front16_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_front16::front16_check(device, n))
    })?)
}

/// The GDN block recurrence with the products on the contraction engine against the vector
/// engine's (innergate).
#[pyo3::pyfunction]
fn gdn_mx_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_gdn_mx::mx_check(device, n))
    })?)
}

/// A decode step's backs over 16 rows against the 128-row ones (innergate).
#[pyo3::pyfunction]
fn back16_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_back16::back16_check(device, n))
    })?)
}

/// The routed experts with a user's eight experts in one group against two groups of four
/// (innergate).
#[pyo3::pyfunction]
fn bank8_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_bank8::bank8_check(device, n))
    })?)
}

/// The routed experts with all scales gathered once a launch against a transfer each (innergate).
#[pyo3::pyfunction]
fn bank8h_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_bank8h::bank8h_check(device, n))
    })?)
}

/// The prefill's sums of the experts' terms with one gather against eight (innergate).
#[pyo3::pyfunction]
fn combine_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_prefill::combine_check(device, n))
    })?)
}

/// Halves of experts read by two chips from the one-chip bank, on a device of two chips (innergate).
#[pyo3::pyfunction]
fn half_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_half_check::half_check(device, n))
    })?)
}

/// The joined attention chunk kernels against the eight launches they replace, on their own copies
/// of everything, three chunks in a row compared in bits (innergate).
#[pyo3::pyfunction]
fn attn_joined_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_attn_joined_check::attn_joined_check(device, n))
    })?)
}

/// The four-chunk fronts with their intermediate rows in DM against the ones through HBM (innergate).
#[pyo3::pyfunction]
fn front_dm_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_front_dm::front_dm_check(device, n))
    })?)
}

/// The GDN prep with the eight 16-row batches side by side in the key slices against the old
/// per-batch one (innergate).
#[pyo3::pyfunction]
fn prep8_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_prep8::prep8_check(device, n))
    })?)
}

/// The recurrent prefill's five launches joined into two against the five, on their own copies of
/// everything, three chunks in a row, compared in bits after each chunk (innergate).
#[pyo3::pyfunction]
fn join_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_gdn_join::join_check(device, n))
    })?)
}

/// The decode GDN's overlapped-load kernel [`engine::decoder::qwen4_gdn::gdn_tokens4_p`] against
/// [`engine::decoder::qwen4_gdn::gdn_tokens4`], on their own copies of everything, five tokens in
/// a row, compared in bits (innergate).
#[pyo3::pyfunction]
fn tokens4p_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_gdn::tokens4_check(device, n))
    })?)
}

/// The decode GDN's wide kernels ([`engine::decoder::qwen4_gdn::gdn_tokens16_p`], with the
/// [`engine::decoder::qwen4_gdn::gdn_tokens8_p`] and [`engine::decoder::qwen4_gdn::gdn_tokens4_p`]
/// it mixes for smaller batches) against [`engine::decoder::qwen4_gdn::gdn_tokens4_p`], on their
/// own copies of everything, five tokens in a row, compared in bits (innergate).
#[pyo3::pyfunction]
fn tokens16p_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_gdn::tokens16_check(device, n))
    })?)
}

/// The decode GDN's per-user window kernel
/// [`engine::decoder::qwen4_gdn_tok::gdn_tokens16_j`] against the wide kernels
/// ([`engine::decoder::qwen4_gdn::gdn_tokens16_p`]), on their own copies of everything, five
/// tokens in a row, compared in bits (innergate).
#[pyo3::pyfunction]
fn tokens16j_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_gdn::tokens16j_check(device, n))
    })?)
}

/// The decode GDN's step kernel
/// [`engine::decoder::qwen4_gdn_tok::gdn_tokens16_s`] against
/// [`engine::decoder::qwen4_gdn_tok::gdn_tokens16_j`], on their own copies of everything, five
/// tokens in a row, compared in bits (innergate).
#[pyo3::pyfunction]
fn tokens16s_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_gdn::tokens16s_check(device, n))
    })?)
}

/// The decode GDN's step-buffer kernel
/// [`engine::decoder::qwen4_gdn_tok::gdn_tokens16_r`], whose history comes from the four step
/// buffers, against [`engine::decoder::qwen4_gdn_tok::gdn_tokens16_s`], on their own copies of
/// everything, six tokens in a row, compared in bits (innergate).
#[pyo3::pyfunction]
fn tokens16r_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_gdn_tok::tokens16r_check(device, n))
    })?)
}

/// The four launches of one decode recurrence layer in one launch,
/// [`engine::decoder::qwen4_gdn_layer16::gdn_layer16`], against the four launches it joins, on
/// two full sets of buffers with the same contents, six tokens in a row compared in bits, a
/// control that exchanges two users' newest rows, and `n` rounds of each timed, twice alternating
/// (innergate).
#[pyo3::pyfunction]
fn gdn_layer16_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_gdn_layer16::gdn_layer16_check(device, n))
    })?)
}

/// The four launches of one decode step's MoE half in one launch, or in two,
/// [`engine::decoder::qwen4_moe_layer16::moe_layer16`] and
/// [`engine::decoder::qwen4_moe_layer16::moe_pick16`]/[`engine::decoder::qwen4_moe_layer16::moe_bank16`],
/// against the four launches they join, on three full sets of buffers with the same contents, six
/// steps in a row compared in bits, a control that exchanges two users' streams, and `n` rounds of
/// each timed, twice alternating (innergate).
#[pyo3::pyfunction]
fn moe_layer16_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_moe_layer16::moe_layer16_check(device, n))
    })?)
}

/// The batch's step buffers against every user's own ring over batches that change (innergate).
#[pyo3::pyfunction]
fn ring_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_gdn_ring::ring_check(device, n))
    })?)
}

/// Four 128-row chunks quantized in one launch against four `quantize_rows` on the same bytes
/// (innergate).
#[pyo3::pyfunction]
fn quant4_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_quant4::quant4_check(device, n))
    })?)
}

/// The prefill experts with the scales of all eight items gathered once, against `experts_rings`
/// (innergate).
#[pyo3::pyfunction]
fn hoist_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_experts_hoist::hoist_check(device, n))
    })?)
}

/// The prefill experts with `h` quantized before the broadcast, against `experts_rings_h`
/// (innergate).
#[pyo3::pyfunction]
fn early_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_experts_hoist::early_check(device, n))
    })?)
}

/// The indexer and commit kernels of four users in one launch against the old per-user kernels
/// (innergate).
#[pyo3::pyfunction]
fn index4_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_index4::index4_check(device, n))
    })?)
}

/// The indexer and commit kernels of sixteen users in one launch against the four launches of
/// four users (innergate).
#[pyo3::pyfunction]
fn index16_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_index16::index16_check(device, n))
    })?)
}

/// The small host transfers of a decode step in several shapes, in microseconds (innergate).
#[pyo3::pyfunction]
fn xfer_probe(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_xfer_probe::xfer_probe(device, n))
    })?)
}

/// The bank's codes permuted to pairs of rows on the chip against `pair_image` of the same bytes,
/// then microseconds a bank (innergate).
#[pyo3::pyfunction]
fn pair_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_pair::pair_check(device, n))
    })?)
}

/// The PLE projections, gated streams and convolution over 16 rows against the 128-row ones
/// (innergate).
#[pyo3::pyfunction]
fn ple16_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_ple16::ple16_check(device, n))
    })?)
}

/// The dense chunk attention kernels against the host (innergate).
#[pyo3::pyfunction]
fn chunk_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_chunk_attn::chunk_check(device, n))
    })?)
}

/// The 16-bit indexer score kernel against the FP32 one on the same operands (innergate).
#[pyo3::pyfunction]
fn scores16_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_index_score::scores16_check(device, n))
    })?)
}

/// The recurrent layers' back of four chunks a launch against four of one (innergate).
#[pyo3::pyfunction]
fn gdn_backs_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_prefill::gdn_backs_check(device, n))
    })?)
}

/// The attention front of four chunks a launch against four of one (innergate).
#[pyo3::pyfunction]
fn attn_fronts_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_prefill::attn_fronts_check(device, n))
    })?)
}

/// The prefill experts with one copy of an expert against four (innergate).
#[pyo3::pyfunction]
fn one_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_experts_one::one_check(device, n))
    })?)
}

/// The prefill experts, four different ones an item, against `experts_wide` (innergate).
#[pyo3::pyfunction]
fn rings_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_experts_one::rings_check(device, n))
    })?)
}

/// Decode attention with its query groups together against one by one (innergate).
#[pyo3::pyfunction]
fn attend_g8_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_kvattn_decode::g8_check(device, n))
    })?)
}

/// The two- and three-block decode attention kernels against the four-block one (innergate).
#[pyo3::pyfunction]
fn attn23_check(py: Python<'_>, device: &Device, n: usize) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_kvattn_decode::attn23_check(device, n))
    })?)
}

/// Four users' two-block decode attention in one launch against four one-user launches
/// (innergate).
#[pyo3::pyfunction]
fn attend_users_check(
    py: Python<'_>,
    device: &Device,
    n: usize,
) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_attend_users::attend_users_check(device, n))
    })?)
}

/// Four users' one-row decode indexer scores in one launch against four one-user launches
/// (innergate).
#[pyo3::pyfunction]
fn scores_users_check(
    py: Python<'_>,
    device: &Device,
    n: usize,
) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_scores_users::scores_users_check(device, n))
    })?)
}

/// The final mixer's 16-row kernel against `hc_norm` + `qwen4_mix::mix` a row at a time
/// (innergate).
#[pyo3::pyfunction]
fn final_mix_check(
    py: Python<'_>,
    device: &Device,
    n: usize,
) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_final_mix::final_mix_check(device, n))
    })?)
}

/// The fused hyper-connection mix against fom's op chain (innergate).
#[pyo3::pyfunction]
fn mix_check(
    py: Python<'_>,
    device: &Device,
    rows: usize,
    n: usize,
) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_mix::check(device, rows, n))
    })?)
}

/// A projection whose weight is read at runtime byte offsets, against fom's (innergate).
#[pyo3::pyfunction]
fn route_check(py: Python<'_>, device: &Device) -> Result<Vec<(String, f64)>, Error> {
    let context = device.0.clone();
    Ok(py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(engine::decoder::qwen4_route::check(device))
    })?)
}

static TRACE: std::sync::Mutex<Option<tracing_chrometrace::Trace<std::fs::File>>> =
    std::sync::Mutex::new(None);

/// Whether each user of `keys` (the first block of its first delta-net group) can be in a call that waits for nothing, on
/// a server whose chips step ahead of the calls (`QWEN4_SHARE=1`). With none ready, waits up to `seconds` for the first.
/// `last`: the users of whose prompt one token is missing.
#[pyo3::pyfunction]
fn ready(py: Python<'_>, keys: Vec<u32>, last: Vec<bool>, seconds: f64) -> PyResult<Vec<bool>> {
    if last.len() != keys.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("`last` must have an entry a key"));
    }
    let patience = std::time::Duration::from_secs_f64(seconds.clamp(0.0, 1.0));
    Ok(py.detach(|| furiosa_opt_engine::decoder::qwen4_server::ready(&keys, &last, patience)))
}

/// Records device spans (with `FURIOSA_OPT_PROFILE=info`) as a Chrome trace in `path` until
/// `trace_stop`; call before the first launch of any function (innergate profiling).
#[pyo3::pyfunction]
fn trace_start(path: &str) -> Result<(), Error> {
    use tracing_subscriber::prelude::*;
    let file = std::fs::File::create(path)?;
    let (layer, trace) = tracing_chrometrace::ChromeLayer::with_writer(file);
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(layer))
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    *TRACE.lock().unwrap_or_else(PoisonError::into_inner) = Some(trace);
    Ok(())
}

/// Flushes and closes the trace `trace_start` opened.
#[pyo3::pyfunction]
fn trace_stop() {
    TRACE.lock().unwrap_or_else(PoisonError::into_inner).take();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexer_position_zero_packing_matches_host_reference() {
        let unique: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let packed = query_angles(&unique);
        assert_eq!(packed.len(), 4 * 32);
        for head in 0..4 {
            assert_eq!(&packed[head * 32..][..32], unique.as_slice());
        }

        let q: Vec<bf16> = (0..4 * 128)
            .map(|i| bf16::from_f32((i % 101) as f32 / 32.0 - 1.5))
            .collect();
        let raw_k = vec![bf16::from_f32(0.25); 128];
        let norm: Vec<bf16> = (0..128)
            .map(|i| bf16::from_f32(i as f32 / 1024.0 - 0.0625))
            .collect();
        let zero_cos = query_angles(&vec![1.0; 32]);
        let zero_sin = query_angles(&vec![0.0; 32]);
        let mut ring = vec![bf16::from_f32(0.0); 4 * 128];
        let (prepared, key) = engine::decoder::qwen4_indexer::reference_row(
            0,
            &q,
            &raw_k,
            &norm,
            &norm,
            &zero_cos[..32],
            &zero_sin[..32],
            &zero_cos[..32],
            &zero_sin[..32],
            &mut ring,
        )
        .unwrap();
        assert!(key.is_none());
        for head in 0..4 {
            let x = &q[head * 128..][..128];
            let mean = x
                .iter()
                .map(|v| {
                    let v = v.to_f32();
                    v * v
                })
                .sum::<f32>()
                / 128.0;
            let root = (mean + 1e-6).sqrt();
            for d in 0..128 {
                let expected = bf16::from_f32(x[d].to_f32() / root * (1.0 + norm[d].to_f32()));
                assert_eq!(
                    bf16::from_f32(prepared[head * 128 + d]).to_bits(),
                    expected.to_bits(),
                    "head {head}, dimension {d}"
                );
            }
        }
    }
}
