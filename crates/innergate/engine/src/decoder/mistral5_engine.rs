//! NemoChonk (Mistral 5) Nano on two chips, decoding (innergate, 2026-12-29): the first 20 of its 40 blocks on one, the
//! others and the head on the second; 16 users a step, a token each.
//!
//! A step's streams go from the first chip to the second over the host. Every launch is awaited: this is the version
//! that must be right; overlapping comes after it.

#[allow(unused_imports)] // `timed!` in the modules below names it so
use super::qwen4_arena;
use super::mistral5_guide::Guided;
use super::mistral5_sample::{Allowed, Sampling, choose};
use super::mistral5_attn_block::{self as attn, Attention};
use super::mistral5_attn_prompt as attn_prompt;
use super::mistral5_dense::{self as dense, dense16};
use super::mistral5_gdp_read as gdp_read;
use super::mistral5_gdp_block::{self as gdp, Gdp, Read, Times, alloc, timed, upload};
use super::mistral5_head::{self as head, head32};
use super::mistral5_layer::{self as layer, Bank, Moe, floats, halves, other, read};
use super::mistral5_gdp_prompt::PromptRows;
use super::mistral5_layer::{WIDE, WIDE_BYTES};
use super::mistral5_prompt_dense::{self as dense_prompt, dense_end256, dense256};
use super::mistral5_prompt_rows::{self as many, wide_read256, wide_write256};
use super::mistral5_wide::{RowsHidden, RowsWide, Written, wide_read_rows16, wide_write_rows16};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use super::mistral5_pages::Pages;
use super::qwen4_hugebuf::HugeBuf;
use furiosa_opt_std::runtime::HbmBuffer;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[path = "mistral5_engine_draft.rs"]
pub mod draft;
#[path = "mistral5_engine_pair.rs"]
pub mod pair;

/// Users a step.
pub const USERS: usize = 16;
/// Groups of users: while one chip runs a group, the other runs the other.
pub const GROUPS: usize = 2;
/// The group that never steps: prompts wait in its places until their users get one in a group that does.
pub const WAITING: usize = GROUPS;
/// All places: the groups' and the waiting prompts'.
const PLACES: usize = (WAITING + 1) * USERS;
/// Pages for the checks: two a place, and the filling's.
const CHECK_PAGES: usize = 2 * PLACES + 1;
const HIDDEN: usize = 3072;
const STREAMS: usize = 3;
const VOCAB: usize = 262_144;
/// An expert's parts, and the values of its two matrices' rows a scale of the checkpoint covers.
const PARTS: usize = 32;
const SCALED: usize = 32;

/// The checkpoint's tensors, read where they lie.
pub struct Checkpoint {
    files: Vec<File>,
    /// The file, the format, the first byte and the size of every tensor.
    tensors: HashMap<String, (usize, String, u64, usize)>,
    /// The blocks' letters, and the largest share of a stream a write forgets.
    pattern: Vec<u8>,
    forget: f32,
}

impl Checkpoint {
    pub fn open(folder: &Path) -> io::Result<Self> {
        let json = |name: &str| -> io::Result<serde_json::Value> {
            serde_json::from_slice(&std::fs::read(folder.join(name))?).map_err(io::Error::other)
        };
        let missing = |what: &str| io::Error::other(format!("the checkpoint has no {what}"));
        // A folder made for vLLM has no `params.json`, by which it would take the folder for one of Mistral's formats that it
        // knows: its `config.json` holds what is read here.
        let params = json(if folder.join("params.json").exists() { "params.json" } else { "config.json" })?;
        let find = |name: &str| find(&params, name).ok_or_else(|| missing(name));
        let pattern = find("hybrid_layer_pattern")?.as_str().ok_or_else(|| missing("pattern"))?.as_bytes().to_vec();
        let forget = find("max_forget")?.as_f64().ok_or_else(|| missing("max_forget"))? as f32;
        let index = json("consolidated.safetensors.index.json")?;
        let mut names: Vec<&str> = (index["weight_map"].as_object().ok_or_else(|| missing("weight_map"))?.values())
            .filter_map(|file| file.as_str())
            .collect();
        names.sort_unstable();
        names.dedup();
        let (mut files, mut tensors) = (Vec::new(), HashMap::new());
        for name in names {
            let file = File::open(folder.join(name))?;
            let mut size = [0; 8];
            file.read_exact_at(&mut size, 0)?;
            let size = u64::from_le_bytes(size);
            let mut header = vec![0; size as usize];
            file.read_exact_at(&mut header, 8)?;
            let header: serde_json::Value = serde_json::from_slice(&header).map_err(io::Error::other)?;
            for (tensor, about) in header.as_object().ok_or_else(|| missing("header"))? {
                let at = |i: usize| about["data_offsets"][i].as_u64();
                if let (Some(dtype), Some(from), Some(to)) = (about["dtype"].as_str(), at(0), at(1)) {
                    let place = (files.len(), dtype.to_string(), 8 + size + from, (to - from) as usize);
                    tensors.insert(tensor.clone(), place);
                }
            }
            files.push(file);
        }
        Ok(Self { files, tensors, pattern, forget })
    }

    /// The model's blocks.
    pub(super) fn blocks(&self) -> io::Result<usize> {
        Ok(shapes(&self.pattern)?.len())
    }

    /// The bytes of `name`, which must be stored as `dtype`.
    fn get(&self, name: &str, dtype: &str) -> io::Result<Vec<u8>> {
        let (file, stored, at, size) =
            self.tensors.get(name).ok_or_else(|| io::Error::other(format!("the checkpoint has no {name}")))?;
        if stored != dtype {
            return Err(io::Error::other(format!("{name} is {stored}, not {dtype}")));
        }
        let mut bytes = vec![0; *size];
        self.files[*file].read_exact_at(&mut bytes, *at)?;
        Ok(bytes)
    }

    fn bf16(&self, name: &str) -> io::Result<Vec<u8>> {
        self.get(name, "BF16")
    }

    /// The values of a BF16 tensor.
    fn values(&self, name: &str) -> io::Result<Vec<f32>> {
        Ok(halves(&self.bf16(name)?).into_iter().map(bf16::to_f32).collect())
    }
}

/// The value of `name` anywhere in `json`.
fn find<'a>(json: &'a serde_json::Value, name: &str) -> Option<&'a serde_json::Value> {
    let object = json.as_object()?;
    (object.get(name)).or_else(|| object.values().find_map(|inside| find(inside, name)))
}

/// An expert's matrix in the checkpoint's format, [`rows`, ...] codes of two a byte and a power of two for 32 values,
/// as the chip's: the codes, an E4M3 scale for each, and the gain. The largest power becomes E4M3's 2^7.
fn chip_matrix(codes: Vec<u8>, powers: &[u8]) -> (Vec<u8>, Vec<u8>, f32) {
    // A block of zeros has no say, whatever its power.
    let live = |block: &[u8]| block.iter().any(|b| b & 0x77 != 0);
    let blocks = || codes.chunks_exact(SCALED / 2).zip(powers);
    let top = blocks().filter(|(block, _)| live(block)).map(|(_, &p)| i32::from(p) - 127).max().unwrap_or(0) - 7;
    let scales = blocks()
        .map(|(block, &p)| {
            let e = i32::from(p) - 127 - top;
            match e {
                _ if !live(block) => 0,
                -6..=7 => ((e + 7) << 3) as u8,
                -9..=-7 => 1 << (e + 9),
                _ => 0,
            }
        })
        .collect();
    (codes, scales, 2f32.powi(top))
}

/// `values` of [out, `row` bytes] as [part, out, bytes of the part].
fn by_part(values: &[u8], row: usize) -> Vec<u8> {
    let piece = row / PARTS;
    let mut out = Vec::with_capacity(values.len());
    for part in 0..PARTS {
        values.chunks_exact(row).for_each(|row| out.extend_from_slice(&row[part * piece..][..piece]));
    }
    out
}

/// A reader and a writer of the three streams.
struct Reader {
    coef: HbmBuffer,
    norm: HbmBuffer,
    /// The coefficients once a stream, for prompts.
    by: HbmBuffer,
}
struct Writer {
    keep: HbmBuffer,
    put: HbmBuffer,
    by: HbmBuffer,
}

/// `values` as the steps have them, in BF16, each in eight places.
fn once(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(|v| bf16::from_f32(v).to_f32().to_le_bytes().repeat(8)).collect()
}

/// A value a stream, for every value of every user's streams.
fn spread(values: [f32; STREAMS]) -> Vec<u8> {
    let user = values.iter().flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes().repeat(HIDDEN)).collect::<Vec<u8>>();
    user.repeat(USERS)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn three(values: Vec<f32>) -> io::Result<[f32; STREAMS]> {
    values.try_into().map_err(|_| io::Error::other("a stream's factor is missing"))
}

impl Reader {
    async fn load(device: &mut Device, checkpoint: &Checkpoint, logit: &str, norm: &str) -> io::Result<Self> {
        Self::of(device, three(checkpoint.values(logit)?)?.map(sigmoid), checkpoint.bf16(norm)?).await
    }

    /// Reads the streams' sum by `factors`, normed by `norm`.
    async fn of(device: &mut Device, factors: [f32; 3], norm: Vec<u8>) -> io::Result<Self> {
        let coef = upload(device, spread(factors)).await?;
        let norm = upload(device, norm.repeat(USERS)).await?;
        Ok(Self { coef, norm, by: upload(device, once(factors)).await? })
    }

    /// `rows` rows of prompts.
    async fn read(&self, device: &mut Device, streams: &HbmBuffer, out: &HbmBuffer, rows: usize, times: &mut Times) -> io::Result<()> {
        let (by, norm): (many::ReadBy, many::Norm) =
            (tensor(&self.by)?, tensor(&self.norm.alias(..HIDDEN * 2).map_err(other)?)?);
        for at in 0..rows / WIDE {
            let streams: many::Wide = tensor(&part(streams, at, STREAMS * WIDE_BYTES)?)?;
            let mut out: PromptRows = tensor(&part(out, at, WIDE_BYTES)?)?;
            timed!(times, "read streams", wide_read256, (&mut *device, &by, &norm, &streams, &mut out));
        }
        Ok(())
    }

    async fn run(&self, device: &mut Device, streams: &HbmBuffer, out: &HbmBuffer, times: &mut Times) -> io::Result<()> {
        let (coef, norm): (RowsWide, RowsHidden) = (tensor(&self.coef)?, tensor(&self.norm)?);
        let (streams, mut out): (RowsWide, RowsHidden) = (tensor(streams)?, tensor(out)?);
        timed!(times, "read streams", wide_read_rows16, (&mut *device, &coef, &norm, &streams, &mut out));
        Ok(())
    }
}

impl Writer {
    async fn load(device: &mut Device, checkpoint: &Checkpoint, prefix: &str) -> io::Result<Self> {
        let forget = three(checkpoint.values(&format!("{prefix}.writer.discount.retention_logit"))?)?;
        let put = three(checkpoint.values(&format!("{prefix}.writer.write_logit"))?)?;
        let (keep, put) = (forget.map(|x| 1.0 - checkpoint.forget * sigmoid(-x)), put.map(|x| 2.0 * sigmoid(x)));
        Self::of(device, keep, put).await
    }

    /// Every stream becomes `keep` of itself and `put` of what is written.
    async fn of(device: &mut Device, keep: [f32; 3], put: [f32; 3]) -> io::Result<Self> {
        let by = upload(device, once(keep.into_iter().zip(put).flat_map(|(keep, put)| [keep, put]))).await?;
        Ok(Self { keep: upload(device, spread(keep)).await?, put: upload(device, spread(put)).await?, by })
    }

    /// [`Writer::run`] for `rows` rows of prompts.
    async fn read(
        &self,
        device: &mut Device,
        streams: &mut (HbmBuffer, HbmBuffer),
        u: &HbmBuffer,
        rows: usize,
        times: &mut Times,
    ) -> io::Result<()> {
        let by: many::WriteBy = tensor(&self.by)?;
        for at in 0..rows / WIDE {
            let size = STREAMS * WIDE_BYTES;
            let (from, u): (many::Wide, PromptRows) = (tensor(&part(&streams.0, at, size)?)?, tensor(&part(u, at, WIDE_BYTES)?)?);
            let mut to: many::Wide = tensor(&part(&streams.1, at, size)?)?;
            timed!(times, "write streams", wide_write256, (&mut *device, &by, &from, &u, &mut to));
        }
        std::mem::swap(&mut streams.0, &mut streams.1);
        Ok(())
    }

    /// `streams.0` with `u` written, into `streams.1`; the two change places.
    async fn run(
        &self,
        device: &mut Device,
        streams: &mut (HbmBuffer, HbmBuffer),
        u: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<()> {
        let (keep, put): (RowsWide, RowsWide) = (tensor(&self.keep)?, tensor(&self.put)?);
        let (from, u): (RowsWide, RowsHidden) = (tensor(&streams.0)?, tensor(u)?);
        let mut to: Written = tensor(&streams.1)?;
        timed!(times, "write streams", wide_write_rows16, (&mut *device, &keep, &put, &from, &u, &mut to));
        std::mem::swap(&mut streams.0, &mut streams.1);
        Ok(())
    }
}

/// A mixer's weights, and what it remembers of every group's users.
enum Mixer {
    Gdp(Gdp, Vec<gdp::Memory>),
    /// Its users' entries lie as [`Stage::pages`] says.
    Attention(Attention, attn::Cache),
}

enum Forward {
    None,
    Dense([HbmBuffer; 2], Reader, Writer),
    /// The router reads the streams before the mixer writes.
    Moe(Box<Moe>, Reader, Reader, Writer),
}

struct Block {
    reader: Reader,
    mixer: Mixer,
    writer: Writer,
    forward: Forward,
}

/// The letters of a block and its numbers among the checkpoint's layers: the mixer's, and a dense layer's.
struct Shape {
    /// The layer that guesses tokens, `mtp_layers.0`: an attention with experts and plain residuals instead of streams.
    draft: bool,
    attention: bool,
    mixer: usize,
    dense: Option<usize>,
    moe: bool,
}

/// A mixer and what follows it directly, `-` or `E`, are a block.
fn shapes(pattern: &[u8]) -> io::Result<Vec<Shape>> {
    let (mut shapes, mut at) = (Vec::new(), 0);
    while at < pattern.len() {
        if !matches!(pattern[at], b'M' | b'*') {
            return Err(io::Error::other(format!("the layer pattern has no mixer at {at}")));
        }
        let next = pattern.get(at + 1);
        shapes.push(Shape {
            draft: false,
            attention: pattern[at] == b'*',
            mixer: at,
            dense: (next == Some(&b'-')).then_some(at + 1),
            moe: next == Some(&b'E'),
        });
        at += if matches!(next, Some(b'-' | b'E')) { 2 } else { 1 };
    }
    Ok(shapes)
}

impl Block {
    async fn load(
        device: &mut Device,
        checkpoint: &Checkpoint,
        shape: &Shape,
        pages: usize,
        parts: std::ops::Range<usize>,
    ) -> io::Result<Self> {
        let p = if shape.draft { "mtp_layers.0".to_string() } else { format!("layers.{}", shape.mixer) };
        let weight = |name: &str| checkpoint.bf16(&format!("{p}.{name}.weight"));
        let floats = |name: &str| -> io::Result<Vec<u8>> {
            Ok(checkpoint.values(&format!("{p}.attention.{name}"))?.into_iter().flat_map(f32::to_le_bytes).collect())
        };
        let norm = format!("{p}.attention_norm.weight");
        // Without streams the residual is the first, and the second keeps what went into the layer, for the router.
        let (reader, writer) = if shape.draft {
            (Reader::of(device, [1.0, 0.0, 0.0], checkpoint.bf16(&norm)?).await?, Writer::of(device, [1.0; 3], [1.0, 0.0, 0.0]).await?)
        } else {
            let connection = format!("{p}.attention_connection");
            let reader = format!("{connection}.reader.read_logit");
            (Reader::load(device, checkpoint, &reader, &norm).await?, Writer::load(device, checkpoint, &connection).await?)
        };
        // The names of `gdp_case.py`, `attn_case.py` and `layer_case.py`.
        let mixer = if shape.attention {
            let read: Read<'_> = &|name| match name.strip_suffix(".bf16") {
                Some(name) => weight(&format!("attention.{name}")),
                None => checkpoint.bf16(&format!("{p}.attention.{name}")),
            };
            // The draft layer sees no more than a page: nothing to choose.
            let indexer = if shape.draft { None } else { Some(attn::Indexer::load(device, read).await?) };
            let weights = Attention::load(device, read, indexer).await?;
            Mixer::Attention(weights, attn::Cache::empty(device, pages).await?)
        } else {
            let read: Read<'_> = &|name| match name {
                "taps.f32" => {
                    let mut taps = floats("q_conv1d.weight")?;
                    taps.extend(floats("k_conv1d.weight")?);
                    taps.extend(floats("v_conv1d.weight")?);
                    Ok(taps)
                }
                "bias.f32" => floats("decay.dt_bias"),
                "rate.f32" => {
                    let rates = checkpoint.values(&format!("{p}.attention.decay.A_log"))?;
                    Ok(rates.into_iter().flat_map(|a| (-a.exp()).to_le_bytes()).collect())
                }
                // No token came before the first.
                "tail.bf16" => Ok(vec![0; USERS * 3 * (3072 + 9216 + 4608) * 2]),
                "norm.bf16" => weight("attention.o_norm"),
                name => weight(&format!("attention.{}", name.trim_end_matches(".bf16"))),
            };
            let weights = Gdp::load(device, read).await?.0;
            let mut memories = Vec::new();
            for _ in 0..=WAITING {
                memories.push(gdp::Memory::empty(device).await?);
            }
            Mixer::Gdp(weights, memories)
        };
        let forward = if let Some(layer) = shape.dense {
            let q = format!("layers.{layer}");
            let connection = format!("{q}.ffn_connection");
            let w1 = checkpoint.bf16(&format!("{q}.ffn.ffn.w1.weight"))?;
            // [out, mid] in the file, [mid / 24, out, mid % 24] on the chip.
            let file = checkpoint.bf16(&format!("{q}.ffn.ffn.w2.weight"))?;
            let mut w2 = Vec::with_capacity(file.len());
            for at in (0..12288 * 2).step_by(48) {
                file.chunks_exact(12288 * 2).for_each(|out| w2.extend_from_slice(&out[at..at + 48]));
            }
            let reader = format!("{connection}.reader.read_logit");
            Forward::Dense(
                [upload(device, gdp::sixty_fourths(&w1)?).await?, upload(device, gdp::sixty_fourths(&w2)?).await?],
                Reader::load(device, checkpoint, &reader, &format!("{q}.ffn_norm.weight")).await?,
                Writer::load(device, checkpoint, &connection).await?,
            )
        } else if shape.moe {
            let read: Read<'_> = &|name| match name {
                "gate.bf16" => weight("gate"),
                "down.bf16" => weight("routed_expert_down_proj"),
                "up.bf16" => weight("routed_expert_up_proj"),
                "norm.bf16" => weight("routed_expert_norm"),
                "w1.bf16" => weight("shared_experts.w1"),
                "w2.bf16" => weight("shared_experts.w2"),
                "bias.f32" => checkpoint.get(&format!("{p}.router_biases"), "F32"),
                name => Err(io::Error::other(format!("no {name} in an expert layer"))),
            };
            let bank = Bank::share(parts, |e, m| {
                let name = format!("{p}.experts.{e}.w{}.weight", m + 1);
                let codes = checkpoint.get(&name, "U8")?;
                let powers = checkpoint.get(&format!("{name}_scale"), "U8")?;
                let (codes, scales, gain) = chip_matrix(codes, &powers);
                // The first matrix's parts are its rows' runs already.
                Ok(Some(if m == 0 { (codes, scales, gain) } else { (by_part(&codes, 2048), by_part(&scales, 128), gain) }))
            })?;
            let moe = Box::new(Moe::load(device, read, bank).await?);
            let norms = [format!("{p}.shortcut_moe_pre_norm.weight"), format!("{p}.ffn_norm.weight")];
            if shape.draft {
                Forward::Moe(
                    moe,
                    Reader::of(device, [0.0, 1.0, 0.0], checkpoint.bf16(&norms[0])?).await?,
                    Reader::of(device, [1.0, 0.0, 0.0], checkpoint.bf16(&norms[1])?).await?,
                    Writer::of(device, [1.0; 3], [1.0, 0.0, 0.0]).await?,
                )
            } else {
                let connection = format!("{p}.ffn_connection");
                let (shortcut, reader) = (format!("{p}.shortcut_moe_reader.read_logit"), format!("{connection}.reader.read_logit"));
                Forward::Moe(
                    moe,
                    Reader::load(device, checkpoint, &shortcut, &norms[0]).await?,
                    Reader::load(device, checkpoint, &reader, &norms[1]).await?,
                    Writer::load(device, checkpoint, &connection).await?,
                )
            }
        } else {
            Forward::None
        };
        Ok(Self { reader, mixer, writer, forward })
    }

    /// A step's block up to its experts: the mixer, and a dense layer, are done and written; of experts the router's
    /// choice is, unless it was `chosen` already, and their rows are in the room's `rows`. With `starts` the rows are four
    /// tokens of each of four users.
    async fn mix(
        &mut self,
        device: &mut Device,
        room: &mut Room,
        group: usize,
        positions: &attn::Positions,
        starts: Option<&gdp::Starts>,
        chosen: bool,
        times: &mut Times,
    ) -> io::Result<()> {
        let Room { streams: held, rows, routed, result, scratch, attention, moe } = room;
        if let (Forward::Moe(weights, shortcut, ..), false) = (&self.forward, chosen) {
            shortcut.run(device, &held.0, routed, times).await?;
            weights.route(device, moe, routed, times).await?;
        }
        let next = match &self.forward {
            Forward::None => None,
            Forward::Dense(_, reader, _) | Forward::Moe(_, _, reader, _) => Some(reader),
        };
        match &mut self.mixer {
            Mixer::Gdp(weights, memories) => {
                let ends = gdp::Ends {
                    coef: &self.reader.coef,
                    norm: &self.reader.norm,
                    keep: &self.writer.keep,
                    put: &self.writer.put,
                    next: next.map(|reader| (&reader.coef, &reader.norm)),
                };
                match starts {
                    Some(starts) => weights.block4(device, &ends, starts, &held.0, &held.1, rows, times).await?,
                    None => weights.block(device, &ends, &memories[group], &held.0, &held.1, rows, times).await?,
                }
                std::mem::swap(&mut held.0, &mut held.1);
            }
            Mixer::Attention(weights, cache) => {
                self.reader.run(device, &held.0, rows, times).await?;
                if let Some(reader) = next {
                    weights.heads(device, attention, cache, positions, rows, times).await?;
                    let ends = gdp::Ends {
                        coef: &self.reader.coef,
                        norm: &self.reader.norm,
                        keep: &self.writer.keep,
                        put: &self.writer.put,
                        next: Some((&reader.coef, &reader.norm)),
                    };
                    weights.turn(device, attention, &ends, (&held.0, &held.1), rows, times).await?;
                    std::mem::swap(&mut held.0, &mut held.1);
                } else {
                    weights.run(device, attention, cache, positions, rows, result, times).await?;
                    self.writer.run(device, held, result, times).await?;
                }
            }
        }
        match &self.forward {
            Forward::None => (),
            Forward::Dense([w1, w2], _, writer) => {
                let (w1, w2): (dense::W1, dense::W2) = (tensor(w1)?, tensor(w2)?);
                let (f, mut half, mut u): (dense::RowsIn, dense::Scratch, dense::RowsOut) =
                    (tensor(rows)?, tensor(scratch)?, tensor(result)?);
                timed!(times, "dense", dense16, (&mut *device, &w1, &w2, &f, &mut half, &mut u));
                writer.run(device, held, result, times).await?;
            }
            Forward::Moe(..) => (),
        }
        Ok(())
    }

    /// [`Block::mix`] of a chunk's rows; of experts the router's choice is made too.
    #[allow(clippy::too_many_arguments)]
    async fn mix_rows(
        &mut self,
        device: &mut Device,
        prompt: &mut PromptRoom,
        reading: &Reading,
        tails: &mut std::slice::Iter<'_, HbmBuffer>,
        chunk: &mut Chunk,
        pages: &Pages,
        times: &mut Times,
    ) -> io::Result<()> {
        let PromptRoom { streams: held, rows, routed, result, gdp, attention, moe } = prompt;
        let (groups, count) = (chunk.groups, chunk.count());
        let from = chunk.uploaded.as_ref().unwrap_or(&held.0);
        self.reader.read(device, from, rows, count, times).await?;
        if let Forward::Moe(weights, shortcut, ..) = &self.forward {
            shortcut.read(device, from, routed, count, times).await?;
            weights.route_rows(device, moe, routed, count, times).await?;
        }
        match &mut self.mixer {
            Mixer::Gdp(weights, memories) => {
                let number = reading.tails.len() - tails.len();
                let tail = tails.next().ok_or_else(|| io::Error::other("a recurrence without a tail"))?;
                let memory = &memories[reading.group];
                // A lone prompt's tail from where it ends: the filling's launches would leave theirs.
                let mut own = None;
                // A lone prompt's rows go 256 at once where they are all its own and no state within them is wanted. Else one
                // 128 after the other through the first place: what the second place makes of the 128 after them is
                // overwritten by the next launch, or lies behind the chunk's rows.
                let (launches, step) = if reading.lone { (2 * groups, WIDE_BYTES / 2) } else { (groups, WIDE_BYTES) };
                let mut next = 0;
                while next < launches {
                    let at = next;
                    next += 1;
                    let of = |rows: &HbmBuffer| rows.alias(at * step..at * step + WIDE_BYTES).map_err(other);
                    let first = [reading.done_of(0) + at * gdp_read::TOKENS, reading.done_of(1) + at * gdp_read::TOKENS];
                    let mut ends = std::array::from_fn(|which| reading.ends[which].saturating_sub(first[which]).min(gdp_read::TOKENS));
                    if reading.lone {
                        ends[1] = gdp_read::TOKENS;
                    }
                    // What a chunk begins with is there before it.
                    let places = if reading.lone { 1 } else { 2 };
                    for &(which, rows) in reading.marks.iter().filter(|&&(which, rows)| at > 0 && which < places && first[which] == rows) {
                        let from = (2 * reading.pair + which) * gdp_read::STATE;
                        let mut found = vec![0; gdp_read::STATE + gdp_read::TAIL];
                        fetch(device, vec![(&memory.state, from..from + gdp_read::STATE), (tail, 0..gdp_read::TAIL)], &mut found).await?;
                        let (state, both) = found.split_at(gdp_read::STATE);
                        let mut marked = reading.marked.borrow_mut();
                        if number == 0 {
                            marked.retain(|found| found.0 != (which, rows));
                            marked.push(((which, rows), Default::default()));
                        }
                        let Some((_, [states, tails])) = marked.iter_mut().find(|found| found.0 == (which, rows)) else {
                            return Err(io::Error::other("a state without those before it"));
                        };
                        states.extend_from_slice(state);
                        tails.extend(gdp_read::one_tail(both, which));
                    }
                    let behind = first[0] + 2 * gdp_read::TOKENS;
                    let middle = (0, first[0] + gdp_read::TOKENS);
                    if reading.lone && at % 2 == 0 && behind <= reading.ends[0] && !reading.marks.contains(&middle) {
                        next += 1;
                        weights.read_lone(device, gdp, memory, reading.pair, tail, &of(rows)?, &of(result)?, times).await?;
                        if behind == reading.ends[0] {
                            own = Some(read(device, tail).await?);
                        }
                        continue;
                    }
                    let left = weights.read_until(device, gdp, memory, reading.pair, tail, &of(rows)?, &of(result)?, ends, times).await?;
                    for which in 0..if reading.lone { 1 } else { 2 } {
                        if ends[which] == 0 || first[which] + ends[which] != reading.ends[which] {
                            continue;
                        }
                        let bytes = match &left {
                            Some(left) if ends[which] < gdp_read::TOKENS => left.clone(),
                            _ => read(device, tail).await?,
                        };
                        if reading.lone {
                            own = Some(bytes);
                        } else {
                            reading.ended.borrow_mut()[number][which] = Some(bytes);
                        }
                    }
                }
                if let Some(own) = own {
                    gdp_read::put(device, tail, &[(0, &own[..])]).await?;
                }
            }
            Mixer::Attention(weights, cache) => {
                let own = reading.group * USERS + 2 * reading.pair;
                let lists = [pages.of(own), pages.of(if reading.lone { own } else { own + 1 })];
                for at in 0..groups {
                    let (rows, result) = (part(rows, at, WIDE_BYTES)?, part(result, at, WIDE_BYTES)?);
                    let masks = (&chunk.masks[at], reading.ends);
                    weights.read(device, attention, cache, lists, reading.firsts(at), masks, &rows, &result, times).await?;
                }
            }
        }
        if let Some(uploaded) = chunk.uploaded.take() {
            // The writers' turns are between the room's two; only the first block reads the upload.
            let mut turn = (uploaded, held.1.alias(..).map_err(other)?);
            self.writer.read(device, &mut turn, result, count, times).await?;
            std::mem::swap(&mut held.0, &mut held.1);
        } else {
            self.writer.read(device, held, result, count, times).await?;
        }
        match &self.forward {
            Forward::None => (),
            Forward::Dense([w1, w2], reader, writer) => {
                reader.read(device, &held.0, rows, count, times).await?;
                let (w1, w2): (dense_prompt::W1, dense_prompt::W2) = (tensor(w1)?, tensor(w2)?);
                for at in 0..groups {
                    let (f, mut sums): (PromptRows, many::Halves) = (tensor(&part(rows, at, WIDE_BYTES)?)?, tensor(&moe.halves)?);
                    timed!(times, "dense", dense256, (&mut *device, &w1, &w2, &f, &mut sums));
                    let (sums, mut u): (many::Halves, many::Joined) = (tensor(&moe.halves)?, tensor(&part(result, at, WIDE_BYTES)?)?);
                    timed!(times, "end of the dense layer", dense_end256, (&mut *device, &sums, &mut u));
                }
                writer.read(device, held, result, count, times).await?;
            }
            Forward::Moe(_, _, reader, _) => reader.read(device, &held.0, rows, count, times).await?,
        }
        Ok(())
    }

    /// [`Block::add`] of a chunk's rows.
    async fn add_rows(&self, device: &mut Device, prompt: &mut PromptRoom, count: usize, times: &mut Times) -> io::Result<()> {
        if let Forward::Moe(.., writer) = &self.forward {
            writer.read(device, &mut prompt.streams, &prompt.result, count, times).await?;
        }
        Ok(())
    }

    /// The experts' result, in the room's `result`, to the streams.
    async fn add(&self, device: &mut Device, room: &mut Room, times: &mut Times) -> io::Result<()> {
        if let Forward::Moe(.., writer) = &self.forward {
            writer.run(device, &mut room.streams, &room.result, times).await?;
        }
        Ok(())
    }
}

/// What the blocks of a chip share.
struct Room {
    streams: (HbmBuffer, HbmBuffer),
    /// The mixer's or feed-forward's input, the router's input, and either's result.
    rows: HbmBuffer,
    routed: HbmBuffer,
    result: HbmBuffer,
    scratch: HbmBuffer,
    attention: attn::Room,
    moe: layer::Room,
}

struct Head {
    reader: Reader,
    weights: HbmBuffer,
    rows: HbmBuffer,
    logits: HbmBuffer,
    largest: HbmBuffer,
}

/// A chip's blocks, and the head on the last chip.
pub struct Stage {
    blocks: Vec<Block>,
    room: Room,
    head: Option<Head>,
    /// What guesses tokens, if it was asked for.
    draft: Option<draft::Draft>,
    /// Made by the first prompt.
    prompt: Option<PromptRoom>,
    /// How far every user's last best token led the second.
    leads: [f32; USERS],
    /// What a user's move takes over the host.
    moved: Option<HugeBuf>,
    /// Which pages of every attention's pool a user has.
    pub(super) pages: Pages,
    /// The users of the next step whose places are somebody's; nobody looks at what the others' rows come to.
    pub(super) live: [bool; USERS],
    /// How each user of the group that steps draws its tokens; without, it takes the best.
    pub(super) how: [Option<Sampling>; USERS],
    /// What lets only some tokens come for it.
    pub(super) guides: [Option<Arc<Guided>>; USERS],
    /// The logits of a step's users, for those who draw.
    logits: Option<HugeBuf>,
}

impl Stage {
    /// Blocks `range` of the model, its attentions with room for `pages` pages of 2,048
    /// tokens for all users together; the last stage takes the head too.
    pub async fn load(
        device: &mut Device,
        checkpoint: &Checkpoint,
        range: std::ops::Range<usize>,
        pages: usize,
    ) -> io::Result<Self> {
        Self::load_parts(device, checkpoint, range, pages, 0..PARTS).await
    }

    /// As [`Stage::load`], but only the experts' `parts`, of [`PARTS`].
    async fn load_parts(
        device: &mut Device,
        checkpoint: &Checkpoint,
        range: std::ops::Range<usize>,
        pages: usize,
        parts: std::ops::Range<usize>,
    ) -> io::Result<Self> {
        let shapes = shapes(&checkpoint.pattern)?;
        let wide = USERS * STREAMS * HIDDEN * 2;
        let room = Room {
            streams: (alloc(device, wide)?, alloc(device, wide)?),
            rows: alloc(device, USERS * HIDDEN * 2)?,
            routed: alloc(device, USERS * HIDDEN * 2)?,
            result: alloc(device, USERS * HIDDEN * 2)?,
            scratch: alloc(device, 2 * USERS * HIDDEN * 4)?,
            attention: attn::Room::new(device, pages).await?,
            moe: layer::Room::new(device).await?,
        };
        let last = range.end == shapes.len();
        let mut blocks = Vec::new();
        for i in range {
            let started = Instant::now();
            blocks.push(Block::load(device, checkpoint, &shapes[i], pages, parts.clone()).await?);
            eprintln!("nemochonk: block {i} loaded in {:.1} s", started.elapsed().as_secs_f64());
        }
        let head = if last {
            // [out, in] in the file, [out / 16 % 32, out / 512, out % 16, in] on the chip.
            let file = checkpoint.bf16("output.weight")?;
            let run = 16 * HIDDEN * 2;
            let mut weights = vec![0; file.len()];
            weights.par_chunks_exact_mut(run).enumerate().for_each(|(at, to)| {
                to.copy_from_slice(&file[(at % 512 * 32 + at / 512) * run..][..run]);
            });
            Some(Head {
                reader: Reader::load(device, checkpoint, "wide_residual_readout.read_logit", "norm.weight").await?,
                weights: upload(device, weights).await?,
                rows: upload(device, vec![0; 2 * USERS * HIDDEN * 2]).await?,
                logits: alloc(device, 2 * USERS * VOCAB * 4)?,
                largest: alloc(device, 2 * USERS * 512 * 8)?,
            })
        } else {
            None
        };
        Ok(Self { blocks, room, head, draft: None, prompt: None, leads: [0.0; USERS], moved: None, pages: Pages::new(pages, PLACES), live: [true; USERS], how: [None; USERS], guides: Default::default(), logits: None })
    }

    /// Forgets every user.
    pub async fn reset(&mut self, device: &mut Device) -> io::Result<()> {
        (0..PLACES).for_each(|place| self.pages.release(place));
        if let Some(draft) = &mut self.draft {
            draft.forget();
        }
        for block in &mut self.blocks {
            match &mut block.mixer {
                Mixer::Gdp(weights, memories) => {
                    for memory in memories.iter_mut() {
                        *memory = gdp::Memory::empty(device).await?;
                    }
                    if let Some(pools) = &mut weights.pools {
                        *pools = gdp::Pools::new(device, &mut memories[0]).await?;
                    }
                }
                Mixer::Attention(..) => (),
            }
        }
        Ok(())
    }

    /// One token of each user of `group`, its `at[u]`th: the streams `[user, stream, value]` in BF16 through the stage's blocks.
    /// `seen` takes the streams after every block.
    pub async fn run(
        &mut self,
        device: &mut Device,
        group: usize,
        streams: Vec<u8>,
        at: &[usize; USERS],
        times: &mut Times,
        mut seen: Option<&mut Vec<Vec<u8>>>,
    ) -> io::Result<Vec<u8>> {
        let positions = self.enter(device, group, streams, at, times).await?;
        let Self { blocks, room, .. } = self;
        for block in blocks {
            block.mix(device, room, group, &positions, None, false, times).await?;
            if let Forward::Moe(weights, ..) = &block.forward {
                weights.run(device, &room.moe, &room.rows, &room.result, times).await?;
                block.add(device, room, times).await?;
            }
            if let Some(seen) = seen.as_deref_mut() {
                seen.push(read(device, &room.streams.0).await?);
            }
        }
        let started = Instant::now();
        let streams = read(device, &room.streams.0).await?;
        times.finish().await?;
        times.push(("streams to the host", started.elapsed().as_secs_f64() * 1e6));
        Ok(streams)
    }

    /// A step's streams to the chip, and what its attentions need to know of the users' places.
    async fn enter(
        &mut self,
        device: &mut Device,
        group: usize,
        streams: Vec<u8>,
        at: &[usize; USERS],
        times: &mut Times,
    ) -> io::Result<attn::Positions> {
        let started = Instant::now();
        self.room.streams.0 = upload(device, streams).await?;
        times.push(("streams to the chip", started.elapsed().as_secs_f64() * 1e6));
        let started = Instant::now();
        let mut lists = Vec::new();
        for (user, at) in at.iter().enumerate() {
            self.pages.ensure(group * USERS + user, usize::MAX, at + 1)?;
            lists.push(self.pages.of(group * USERS + user).to_vec());
        }
        let positions = attn::Positions::new(device, at, &[0; USERS], lists, group).await?;
        self.room.attention.only(device, &self.live).await?;
        times.push(("positions to the chip", started.elapsed().as_secs_f64() * 1e6));
        Ok(positions)
    }

    /// The next token of each user after the last [`Stage::run`]: the best, the lowest of equals, or as `how` and `guides`
    /// say. `positions`: of these tokens' users, for the draw.
    pub(super) async fn next(&mut self, device: &mut Device, positions: &[usize; USERS], times: &mut Times) -> io::Result<[usize; USERS]> {
        let mut tokens = self.best(device, times).await?;
        let started = Instant::now();
        let mut allowed: [Option<Arc<Allowed>>; USERS] = Default::default();
        for (allowed, guide) in allowed.iter_mut().zip(&self.guides) {
            *allowed = guide.as_ref().map_or(Ok(None), |guide| guide.allowed())?;
        }
        let waited = started.elapsed();
        let own = |user: usize| self.how[user].is_some() || allowed[user].is_some();
        let Some(head) = self.head.as_ref().filter(|_| (0..USERS).any(own)) else { return Ok(tokens) };
        // [token / 512, row, token % 512]: the first 16 of 32 rows are the users'.
        const RUN: usize = USERS * 512 * 4;
        // Into ordinary memory these 16 MB took longer than all else a draw needs.
        let buffer = self.logits.get_or_insert_with(|| HugeBuf::new(512 * RUN));
        let parts = (0..512).map(|high| (&head.logits, 2 * high * RUN..(2 * high + 1) * RUN)).collect();
        fetch(device, parts, buffer).await?;
        let (logits, how, fetched): (&[u8], _, _) = (buffer, &self.how, started.elapsed());
        tokens.par_iter_mut().enumerate().filter(|&(user, _)| how[user].is_some() || allowed[user].is_some()).for_each(|(user, token)| {
            let run = |high: usize| &logits[high * RUN + user * 512 * 4..][..512 * 4];
            *token = choose(run, 512, how[user].as_ref(), allowed[user].as_deref(), positions[user]);
        });
        times.push(("waiting for grammars", waited.as_secs_f64() * 1e6));
        times.push(("the logits' way to the host", (fetched - waited).as_secs_f64() * 1e6));
        times.push(("host's draws", (started.elapsed() - fetched).as_secs_f64() * 1e6));
        Ok(tokens)
    }

    /// The best next token of each user, the lowest of equals, after the last [`Stage::run`].
    pub async fn best(&mut self, device: &mut Device, times: &mut Times) -> io::Result<[usize; USERS]> {
        let head = self.head.as_ref().ok_or_else(|| io::Error::other("this stage has no head"))?;
        let first = head.rows.alias(..USERS * HIDDEN * 2).map_err(other)?;
        head.reader.run(device, &self.room.streams.0, &first, times).await?;
        self.top(device, times).await
    }

    /// The best token by the head of each of the rows that it has.
    async fn top(&mut self, device: &mut Device, times: &mut Times) -> io::Result<[usize; USERS]> {
        let head = self.head.as_ref().ok_or_else(|| io::Error::other("this stage has no head"))?;
        let (weights, rows): (head::Weights, head::HeadRows) = (tensor(&head.weights)?, tensor(&head.rows)?);
        let (mut out, mut largest): (head::HeadLogits, head::HeadBest) = (tensor(&head.logits)?, tensor(&head.largest)?);
        timed!(times, "head", head32, (&mut *device, &weights, &rows, &mut out, &mut largest));
        let started = Instant::now();
        // [token / 512, row], one value in two
        let all = floats(&read(device, &head.largest).await?);
        times.finish().await?;
        times.push(("waiting for the head", started.elapsed().as_secs_f64() * 1e6));
        let started = Instant::now();
        const RUN: usize = 512 * 4;
        let slices: [Vec<f32>; USERS] = std::array::from_fn(|user| (0..512).map(|high| all[(high * 2 * USERS + user) * 2]).collect());
        // One transfer: a read for each user took longer than the head.
        let parts = slices.iter().enumerate().map(|(user, slices)| (best(slices) * 2 * USERS + user) * RUN);
        let parts = parts.map(|at| (&head.logits, at..at + RUN)).collect();
        let mut runs = vec![0; USERS * RUN];
        fetch(device, parts, &mut runs).await?;
        let mut tokens = [0; USERS];
        for (user, (token, run)) in tokens.iter_mut().zip(runs.chunks_exact(RUN)).enumerate() {
            let (slices, run) = (&slices[user], floats(run));
            let (high, low) = (best(slices), best(&run));
            *token = high * 512 + low;
            let but = |values: &[f32], at: usize| {
                values.iter().enumerate().filter(|&(i, _)| i != at).fold(f32::MIN, |largest, (_, &v)| largest.max(v))
            };
            self.leads[user] = run[low] - but(&run, low).max(but(slices, high));
        }
        times.push(("host's best tokens", started.elapsed().as_secs_f64() * 1e6));
        Ok(tokens)
    }
}

/// The tokens of a chunk at most, both prompts' together.
pub const CHUNK: usize = super::mistral5_prompt_blocks::TOKENS;

/// What the blocks of a chip share while they read prompts: rows in groups of [`WIDE`], a user's 128 tokens and then the
/// other's.
struct PromptRoom {
    streams: (HbmBuffer, HbmBuffer),
    rows: HbmBuffer,
    routed: HbmBuffer,
    result: HbmBuffer,
    gdp: gdp_read::Room,
    attention: attn_prompt::PromptRoom,
    moe: layer::PromptRoom,
}

impl PromptRoom {
    async fn new(device: &mut Device) -> io::Result<Self> {
        let size = CHUNK * HIDDEN * 2;
        Ok(Self {
            streams: (alloc(device, STREAMS * size)?, alloc(device, STREAMS * size)?),
            // Behind the rows, what a lone prompt's last launch of a recurrence reads and writes for nobody.
            rows: alloc(device, size + WIDE_BYTES / 2)?,
            routed: alloc(device, size)?,
            result: alloc(device, size + WIDE_BYTES / 2)?,
            gdp: gdp_read::Room::new(device).await?,
            attention: attn_prompt::PromptRoom::new(device).await?,
            moe: layer::PromptRoom::new(device).await?,
        })
    }
}

/// The bytes of 16 rows.
const ROWS16: usize = USERS * HIDDEN * 2;

/// The `at`th `size` bytes of `buffer`.
fn part(buffer: &HbmBuffer, at: usize, size: usize) -> io::Result<HbmBuffer> {
    buffer.alias(at * size..(at + 1) * size).map_err(other)
}

/// A chunk on its way through a stage's blocks.
struct Chunk {
    /// Its streams, until the first block read them.
    uploaded: Option<HbmBuffer>,
    /// Groups of [`WIDE`] rows.
    groups: usize,
    /// Which rows are filling.
    fill: Vec<bool>,
    masks: Vec<Option<[HbmBuffer; 2]>>,
}

impl Chunk {
    fn count(&self) -> usize {
        self.fill.len()
    }
}

/// Two users' prompts on their way through a stage.
pub struct Reading {
    group: usize,
    /// The users are `2 pair` and `2 pair + 1`.
    pair: usize,
    /// The rows each prompt had before this reading, from a kept state.
    pub(super) starts: [usize; 2],
    /// The rows read here of either, the same of both, without the starts.
    pub(super) done: usize,
    /// Whether the first prompt is alone and has the second's rows too: of 256 rows its first 128, then its next. The
    /// recurrences, which must go in order, take them one 128 after the other; all else takes them at once.
    lone: bool,
    /// The tokens of either prompt, a lone one's twice. The chip reads groups of 128 rows; what a prompt lacks stands behind
    /// it, so equal texts lie at equal places. A recurrence stands still there ([`gdp_read::Gdp::read_until`]), and the
    /// attention looks back only.
    ends: [usize; 2],
    /// The convolutions' tails of the stage's recurrences.
    tails: Vec<HbmBuffer>,
    /// The same of prompts of two that have ended, by recurrence and prompt: the other may go on.
    ended: std::cell::RefCell<Vec<[Option<Vec<u8>>; 2]>>,
    /// Rows `(prompt, rows)` after which the states are wanted in the middle of a chunk, whole groups of 128.
    pub(super) marks: Vec<(usize, usize)>,
    /// What was found there: every recurrence's state, and its tail.
    marked: std::cell::RefCell<Vec<((usize, usize), [Vec<u8>; 2])>>,
}

impl Reading {
    /// The rows of a prompt that `groups` groups hold.
    fn rows(&self, groups: usize) -> usize {
        groups * if self.lone { WIDE } else { gdp_read::TOKENS }
    }

    /// The rows of a prompt: what it had before this reading, and what was read here.
    pub(super) fn done_of(&self, which: usize) -> usize {
        self.starts[which] + self.done
    }

    /// The state after one of the [`Reading::marks`], as [`Stage::save`] gives it, if a chunk has come by.
    pub(super) fn marked(&self, which: usize, rows: usize) -> Option<Vec<u8>> {
        let mut marked = self.marked.borrow_mut();
        let at = marked.iter().position(|found| found.0 == (which, rows))?;
        let [mut states, tails] = marked.swap_remove(at).1;
        states.extend(tails);
        Some(states)
    }

    /// As if `rows` had been read before, whatever they were.
    pub(super) fn skip(&mut self, rows: usize) {
        self.starts = self.starts.map(|start| start + rows);
        self.ends = self.ends.map(|end| end + rows);
    }

    /// The first row of each place of a chunk's group `at`.
    fn firsts(&self, at: usize) -> [usize; 2] {
        let first = [self.done_of(0) + self.rows(at), self.done_of(1) + self.rows(at)];
        [first[0], if self.lone { first[0] + gdp_read::TOKENS } else { first[1] }]
    }
}

/// How two prompts, or a lone one, lie in the rows of their chunks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Filling {
    /// The tokens of either, a lone one's twice: the rows behind are filling.
    pub(super) ends: [usize; 2],
    /// The rows of either place with the filling.
    pub(super) rows: usize,
    pub(super) lone: bool,
}

impl Default for Filling {
    /// None: two prompts of whole groups.
    fn default() -> Self {
        Self { ends: [usize::MAX; 2], rows: usize::MAX, lone: false }
    }
}

impl Stage {
    /// Begins the prompts of users `2 pair` and `2 pair + 1` of `group`, of whom the stage must know nothing yet.
    pub async fn begin(&mut self, device: &mut Device, group: usize, pair: usize, fill: Filling) -> io::Result<Reading> {
        (0..2).for_each(|which| self.pages.release(group * USERS + 2 * pair + which));
        let mut tails = Vec::new();
        for _ in self.blocks.iter().filter(|block| matches!(block.mixer, Mixer::Gdp(..))) {
            tails.push(gdp_read::empty_tail(device).await?);
        }
        // A prompt of nothing has the tail before a text.
        let none = fill.ends.map(|end| (end == 0).then(|| vec![0; gdp_read::TAIL]));
        let ended = std::cell::RefCell::new(vec![none; tails.len()]);
        Ok(Reading { group, pair, starts: [0; 2], done: 0, lone: fill.lone, ends: fill.ends, tails, ended, marks: Vec::new(), marked: Default::default() })
    }

    /// The next tokens of both prompts, up to [`CHUNK`]: groups of 128 of the one and 128 of the other, their streams
    /// `[group, prompt, token, stream, value]` in BF16 through the stage's blocks. The recurrence and attention take a
    /// group after the other, in order.
    pub async fn read(
        &mut self,
        device: &mut Device,
        reading: &mut Reading,
        streams: Vec<u8>,
        times: &mut Times,
    ) -> io::Result<Vec<u8>> {
        if self.prompt.is_none() {
            self.prompt = Some(PromptRoom::new(device).await?);
        }
        let size = streams.len();
        let mut chunk = self.enter_chunk(device, reading, streams).await?;
        let Self { blocks, prompt, pages, .. } = self;
        let Some(prompt) = prompt else { unreachable!() };
        let mut tails = reading.tails.iter();
        for block in blocks {
            block.mix_rows(device, prompt, reading, &mut tails, &mut chunk, pages, times).await?;
            if let Forward::Moe(weights, ..) = &block.forward {
                let PromptRoom { rows, result, moe, .. } = &*prompt;
                weights.read(device, moe, (rows, result), &chunk.fill, times).await?;
                block.add_rows(device, prompt, chunk.count(), times).await?;
            }
        }
        reading.done += reading.rows(chunk.groups);
        let out = read(device, &prompt.streams.0.alias(..size).map_err(other)?).await?;
        times.finish().await?;
        Ok(out)
    }

    /// A chunk's streams to the chip, room for its entries, and what its attentions must not see.
    async fn enter_chunk(&mut self, device: &mut Device, reading: &Reading, streams: Vec<u8>) -> io::Result<Chunk> {
        let Self { blocks, prompt, pages, .. } = self;
        let Some(prompt) = prompt else { unreachable!() };
        let size = streams.len();
        let groups = size / (STREAMS * WIDE_BYTES);
        let count = groups * WIDE;
        assert!(size == groups * STREAMS * WIDE_BYTES && (1..=CHUNK).contains(&count), "{size} bytes of streams");
        let uploaded = upload(device, streams).await?;
        let place = |row: usize| {
            let which = row / gdp_read::TOKENS % 2;
            (which, reading.firsts(row / WIDE)[which] + row % gdp_read::TOKENS)
        };
        let fill: Vec<bool> = (0..count).map(place).map(|(prompt, at)| at >= reading.ends[prompt]).collect();
        let own = reading.group * USERS + 2 * reading.pair;
        for which in 0..if reading.lone { 1 } else { 2 } {
            pages.ensure(own + which, reading.ends[which], reading.done_of(which) + reading.rows(groups))?;
        }
        let mut masks = Vec::new();
        if blocks.iter().any(|block| matches!(block.mixer, Mixer::Attention(..))) {
            for at in 0..groups {
                masks.push(prompt.attention.masks(reading.firsts(at))?);
            }
        }
        Ok(Chunk { uploaded: Some(uploaded), groups, fill, masks })
    }

    /// Gives back the attentions' memory of a place of `group` whose user has left; [`WAITING`]'s are the pairs' places.
    pub fn free(&mut self, group: usize, user: usize) {
        self.pages.release(group * USERS + user);
        self.part(group, user);
    }

    /// Whether it can step with guesses.
    pub(super) fn drafts(&self) -> bool {
        self.draft.is_some()
    }

    /// The draft layer forgets who had the place.
    fn part(&mut self, group: usize, user: usize) {
        if let Some(draft) = self.draft.as_mut().filter(|_| group == 0) {
            draft.leave(user);
        }
    }

    /// Ends the prompts: the decode step goes on from here.
    pub async fn end(&mut self, device: &mut Device, reading: Reading) -> io::Result<()> {
        (0..2).for_each(|which| self.pages.end(reading.group * USERS + 2 * reading.pair + which));
        let mut tails = reading.tails.iter().zip(reading.ended.take());
        for block in &mut self.blocks {
            if let Mixer::Gdp(_, memories) = &mut block.mixer {
                let (tail, ended) = tails.next().ok_or_else(|| io::Error::other("a recurrence without a tail"))?;
                let memory = &mut memories[reading.group];
                let mut decode = read(device, &memory.tail).await?;
                let tail = read(device, tail).await?;
                (0..2).for_each(|which| gdp_read::decode_tail(Some((ended[which].as_ref().unwrap_or(&tail), which)), &mut decode, 2 * reading.pair + which));
                memory.tail = upload(device, decode).await?;
            }
        }
        Ok(())
    }
}

/// The bytes of `parts` in one transfer, end to end in `into`.
pub(super) async fn fetch(device: &mut Device, parts: Vec<(&HbmBuffer, std::ops::Range<usize>)>, mut into: &mut [u8]) -> io::Result<()> {
    let mut pairs = Vec::with_capacity(parts.len());
    for (buffer, range) in parts {
        let (bytes, rest) = into.split_at_mut(range.len());
        pairs.push((buffer.slice(0, range).map_err(other)?, bytes));
        into = rest;
    }
    device.pdma.to_host(pairs).await.map_err(other)
}

/// The server's side of prompts: they are read into the group [`WAITING`], and a user's state moves to its place in a
/// group that steps when its first step is due. So a prompt disturbs nobody who steps, and nobody who steps disturbs it.
impl Stage {
    /// Begins two prompts as [`Stage::begin`], over whatever the pair of [`WAITING`] held.
    pub async fn begin_waiting(&mut self, device: &mut Device, pair: usize, fill: Filling) -> io::Result<Reading> {
        let zeros = vec![0u8; 2 * gdp_read::STATE];
        let mut pairs = Vec::new();
        for block in &mut self.blocks {
            if let Mixer::Gdp(_, memories) = &mut block.mixer {
                let at = pair * zeros.len();
                pairs.push((&zeros[..], memories[WAITING].state.slice_mut(0, at..at + zeros.len()).map_err(other)?));
            }
        }
        device.pdma.to_hbm(pairs).await.map_err(other)?;
        self.begin(device, WAITING, pair, fill).await
    }

    /// The state of every recurrence after the rows read so far, none of which is behind the end of prompt `which`: 36 MB.
    /// With the prompt's pages it is all that [`Stage::resume`] needs.
    pub async fn save(&self, device: &mut Device, reading: &Reading, which: usize) -> io::Result<Vec<u8>> {
        if reading.done_of(which) > reading.ends[which] {
            return Err(io::Error::other(format!("a state after {} rows of a prompt of {}", reading.done_of(which), reading.ends[which])));
        }
        let first = (2 * reading.pair + which) * gdp_read::STATE;
        let (mut states, mut tails) = (Vec::new(), Vec::new());
        for block in &self.blocks {
            if let Mixer::Gdp(_, memories) = &block.mixer {
                states.push((&memories[reading.group].state, first..first + gdp_read::STATE));
            }
        }
        let count = states.len();
        tails.extend(reading.tails.iter().map(|tail| (tail, 0..gdp_read::TAIL)));
        states.append(&mut tails);
        let mut bytes = vec![0; count * (gdp_read::STATE + gdp_read::TAIL)];
        fetch(device, states, &mut bytes).await?;
        let (states, tails) = bytes.split_at(count * gdp_read::STATE);
        let mut saved = states.to_vec();
        tails.chunks_exact(gdp_read::TAIL).for_each(|tails| saved.extend(gdp_read::one_tail(tails, which)));
        Ok(saved)
    }

    /// Goes on with the prompt `which` of a reading that has just begun as if its first `rows` had been read: `saved` by
    /// [`Stage::save`] after them, on any chip, and `blocks` the kept pages of these rows, all of them found on this one.
    /// The last block may be one that these rows do not fill: the prompt goes on in a copy. A lone one's two starts both
    /// become `rows`; the tails' buffers keep what the other place had.
    pub async fn resume(&mut self, device: &mut Device, reading: &mut Reading, which: usize, rows: usize, saved: &[u8], blocks: &[u32]) -> io::Result<()> {
        let count = reading.tails.len();
        const PAGE: usize = super::mistral5_pages::PAGE;
        let whole = rows > 0 && rows % WIDE == 0 && blocks.len() == rows.div_ceil(PAGE) && rows < reading.ends[which];
        if reading.done != 0 || !whole || saved.len() != count * (gdp_read::STATE + gdp_read::ONE) {
            return Err(io::Error::other(format!("a prompt does not go on after {rows} rows of {} pages", blocks.len())));
        }
        let (states, tails) = saved.split_at(count * gdp_read::STATE);
        let first = (2 * reading.pair + which) * gdp_read::STATE;
        let (mut pairs, mut states) = (Vec::new(), states.chunks_exact(gdp_read::STATE));
        for block in &mut self.blocks {
            if let Mixer::Gdp(_, memories) = &mut block.mixer {
                let state = states.next().ok_or_else(|| io::Error::other("a recurrence without a state"))?;
                pairs.push((state, memories[reading.group].state.slice_mut(0, first..first + gdp_read::STATE).map_err(other)?));
            }
        }
        device.pdma.to_hbm(pairs).await.map_err(other)?;
        // The buffers hold both prompts' tails: this prompt's goes in, the other's stays.
        let mut both = vec![0; count * gdp_read::TAIL];
        fetch(device, reading.tails.iter().map(|tail| (tail, 0..gdp_read::TAIL)).collect(), &mut both).await?;
        let mut pairs = Vec::new();
        for ((buffer, both), tail) in reading.tails.iter_mut().zip(both.chunks_exact_mut(gdp_read::TAIL)).zip(tails.chunks_exact(gdp_read::ONE)) {
            gdp_read::put_tail(both, tail, which);
            pairs.push((&*both, buffer.slice_mut(0, ..).map_err(other)?));
        }
        device.pdma.to_hbm(pairs).await.map_err(other)?;
        let place = reading.group * USERS + 2 * reading.pair + which;
        self.pages.share(place, &blocks[..rows / PAGE]);
        if rows % PAGE != 0 {
            let (from, to) = self.pages.part(place, blocks[rows / PAGE])?;
            self.copy_entries(device, [from, to].map(|page| page as usize * PAGE), rows % PAGE).await?;
        }
        reading.starts[which] = rows;
        if reading.lone {
            reading.starts[1] = rows;
        }
        Ok(())
    }

    /// Copies `count` entries of every attention, by where they lie in the pools.
    async fn copy_entries(&mut self, device: &mut Device, [from, to]: [usize; 2], count: usize) -> io::Result<()> {
        use super::mistral5_attn_block::{ENTRY, KEY};
        const SIZES: [usize; 3] = [ENTRY, ENTRY, KEY];
        let caches = || self.blocks.iter().filter_map(|block| if let Mixer::Attention(_, cache) = &block.mixer { Some(cache) } else { None });
        let parts: Vec<_> = caches().flat_map(|cache| [&cache.keys, &cache.values, &cache.index].into_iter().zip(SIZES)).map(|(pool, size)| (pool, from * size..(from + count) * size)).collect();
        let mut bytes = vec![0; parts.iter().map(|part| part.1.len()).sum()];
        fetch(device, parts, &mut bytes).await?;
        let (mut left, mut pairs) = (&bytes[..], Vec::new());
        for block in &mut self.blocks {
            if let Mixer::Attention(_, cache) = &mut block.mixer {
                for (pool, size) in [&mut cache.keys, &mut cache.values, &mut cache.index].into_iter().zip(SIZES) {
                    let (own, rest) = left.split_at(count * size);
                    pairs.push((own, pool.slice_mut(0, to * size..(to + count) * size).map_err(other)?));
                    left = rest;
                }
            }
        }
        device.pdma.to_hbm(pairs).await.map_err(other)
    }

    /// Gives place `user` of `group` to the prompt `which` of `reading`, once, or to a user of no token yet. The entries stay
    /// where they are: their pages change hands.
    pub async fn admit(
        &mut self,
        device: &mut Device,
        reading: Option<(&Reading, usize)>,
        group: usize,
        user: usize,
    ) -> io::Result<()> {
        self.part(group, user);
        // What the place gets: the state of every recurrence, the entries of every attention. Then the prompts' tails and
        // the group's, of every recurrence.
        let (mut from, mut tails) = (Vec::new(), Vec::new());
        // Tails that the host has.
        let ended = reading.map(|(reading, which)| (reading.ended.borrow(), which));
        let held = |at: usize| ended.as_ref().and_then(|(ended, which)| ended.get(at)?[*which].as_deref());
        if let Some((reading, which)) = reading {
            let source = 2 * reading.pair + which;
            let mut own = reading.tails.iter().enumerate();
            for block in &self.blocks {
                match &block.mixer {
                    Mixer::Gdp(_, memories) => {
                        from.push((&memories[WAITING].state, source * gdp_read::STATE..(source + 1) * gdp_read::STATE));
                        let (at, tail) = own.next().ok_or_else(|| io::Error::other("a recurrence without a tail"))?;
                        if held(at).is_none() {
                            tails.push((tail, 0..tail.size()));
                        }
                    }
                    // Its pages change hands below.
                    Mixer::Attention(..) => (),
                }
            }
        }
        let mut windows = Vec::new();
        for block in &self.blocks {
            if let Mixer::Gdp(_, memories) = &block.mixer {
                windows.push((&memories[group].tail, 0..memories[group].tail.size()));
            }
        }
        let sum = |parts: &[(&HbmBuffer, std::ops::Range<usize>)]| parts.iter().map(|(_, range)| range.len()).sum::<usize>();
        let (states, prompts, all) = (sum(&from), sum(&tails), sum(&windows));
        let window = windows.first().map_or(1, |(_, range)| range.len());
        let tail = tails.first().map_or(1, |(_, range)| range.len());
        from.extend(tails);
        from.extend(windows);
        // A buffer of its own for every move cost more than the move.
        let bytes = states + prompts + all;
        if self.moved.as_ref().is_none_or(|moved| moved.len() < bytes) {
            self.moved = Some(HugeBuf::new(bytes));
        }
        let moved = &mut self.moved.as_mut().expect("made above")[..bytes];
        fetch(device, from, moved).await?;
        let (mut states, rest) = moved.split_at_mut(states);
        let (prompts, windows) = rest.split_at_mut(prompts);
        let prompts: &[u8] = prompts;
        // The host has all of a prompt's tails or none.
        let own: Vec<Option<&[u8]>> = (0..windows.len() / window).map(held).collect();
        let place = reading.map(|(_, which)| which);
        windows.par_chunks_exact_mut(window).enumerate().for_each(|(at, window)| {
            let of = |which: usize| (own[at].unwrap_or_else(|| &prompts[at * tail..][..tail]), which);
            gdp_read::decode_tail(place.map(of), window, user);
        });
        let zeros = vec![0u8; if reading.is_none() { gdp_read::STATE } else { 0 }];
        let mut next = |size: usize| -> &[u8] {
            let (bytes, rest) = std::mem::take(&mut states).split_at_mut(size);
            states = rest;
            bytes
        };
        let mut windows = windows.chunks_exact(window);
        let mut pairs = Vec::new();
        for block in &mut self.blocks {
            match &mut block.mixer {
                Mixer::Gdp(_, memories) => {
                    let gdp::Memory { state, tail } = &mut memories[group];
                    let state = state.slice_mut(0, user * gdp_read::STATE..(user + 1) * gdp_read::STATE).map_err(other)?;
                    pairs.push((if reading.is_some() { next(gdp_read::STATE) } else { &zeros[..] }, state));
                    pairs.push((windows.next().expect("one a recurrence"), tail.slice_mut(0, ..).map_err(other)?));
                }
                Mixer::Attention(..) => (),
            }
        }
        device.pdma.to_hbm(pairs).await.map_err(other)?;
        let place = group * USERS + user;
        match reading {
            Some((reading, which)) => self.pages.hand(WAITING * USERS + 2 * reading.pair + which, place),
            None => self.pages.release(place),
        }
        Ok(())
    }
}

/// Runs `future` on this thread. Not `futures_executor`'s: the SDK runs that one inside some uploads, and it refuses to
/// run inside itself.
pub(super) fn block_on<T>(future: impl Future<Output = T>) -> T {
    struct Bell(std::thread::Thread, AtomicBool);
    impl std::task::Wake for Bell {
        fn wake(self: Arc<Self>) {
            self.1.store(true, Ordering::Release);
            self.0.unpark();
        }
    }
    let bell = Arc::new(Bell(std::thread::current(), AtomicBool::new(false)));
    let waker = bell.clone().into();
    let mut context = std::task::Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        if let std::task::Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        // The flag, not the parking, says that it rang: whatever ran inside may have taken the wake-up.
        while !bell.1.swap(false, Ordering::Acquire) {
            std::thread::park();
        }
    }
}

/// Every token's row of the embedding in all three streams.
pub(super) fn embed(checkpoint: &Checkpoint, tokens: &[usize]) -> io::Result<Vec<u8>> {
    let (file, dtype, at, _) = &checkpoint.tensors["tok_embeddings.weight"];
    assert_eq!(dtype, "BF16");
    let mut streams = Vec::with_capacity(tokens.len() * STREAMS * HIDDEN * 2);
    for &token in tokens {
        let mut row = vec![0; HIDDEN * 2];
        checkpoint.files[*file].read_exact_at(&mut row, at + (token * HIDDEN * 2) as u64)?;
        (0..STREAMS).for_each(|_| streams.extend_from_slice(&row));
    }
    Ok(streams)
}

/// The place of the largest value, the first of equals.
fn best(logits: &[f32]) -> usize {
    (0..logits.len()).fold(0, |best, at| if logits[at] > logits[best] { at } else { best })
}

/// The prompt that `user` of `group` has in [`pipeline`].
fn place(group: usize, user: usize) -> usize {
    (user + 5 * group) % USERS
}

/// Every group's texts, greedy, both chips at work: the first runs a group's step while the second runs the other's.
/// Also the seconds and the number of the steps a group took between the first and the last.
#[allow(clippy::type_complexity)]
fn pipeline(
    device: &mut Device,
    first: &mut Stage,
    device2: &mut Device,
    second: &mut Stage,
    checkpoint: &Checkpoint,
    prompts: &[Vec<usize>],
    new: usize,
) -> io::Result<(Vec<Vec<Vec<usize>>>, f64, f64)> {
    let steps = prompts.iter().map(Vec::len).max().unwrap_or(0) + new - 1;
    let (to_second, streams) = std::sync::mpsc::channel::<(usize, [usize; USERS], Vec<u8>)>();
    let (to_first, tokens) = std::sync::mpsc::channel::<io::Result<(usize, [usize; USERS])>>();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            for (group, at, streams) in streams {
                let step = block_on(async {
                    let mut times = Times::queued();
                    second.run(device2, group, streams, &at, &mut times, None).await?;
                    Ok((group, second.best(device2, &mut times).await?))
                });
                let failed = step.is_err();
                if to_first.send(step).is_err() || failed {
                    return;
                }
            }
        });
        let mut own = vec![vec![Vec::new(); USERS]; GROUPS];
        let mut done = [0; GROUPS];
        let mut started = Instant::now();
        let mut ended = started;
        let mut ready: std::collections::VecDeque<usize> = (0..GROUPS).collect();
        while done.iter().any(|&done| done < steps) {
            let Some(group) = ready.pop_front() else {
                let (group, best) = tokens.recv().map_err(io::Error::other)??;
                for (user, token) in best.into_iter().enumerate() {
                    let read = prompts[place(group, user)].len();
                    if (read..read + new).contains(&(done[group] + 1)) {
                        own[group][user].push(token);
                    }
                }
                done[group] += 1;
                if done[group] < steps {
                    ready.push_back(group);
                }
                if group == 0 {
                    ended = Instant::now();
                    if done[0] == 1 {
                        started = ended;
                    }
                }
                continue;
            };
            // A user done with its tokens repeats the last at its place, which nobody reads.
            let prompt = |user: usize| &prompts[place(group, user)];
            let at: [usize; USERS] = std::array::from_fn(|user| done[group].min(prompt(user).len() + new - 2));
            let said: [usize; USERS] = std::array::from_fn(|user| {
                let prompt = prompt(user);
                prompt.get(at[user]).copied().unwrap_or_else(|| own[group][user][at[user] - prompt.len()])
            });
            let streams = embed(checkpoint, &said)?;
            let mut times = Times::queued();
            let streams = block_on(first.run(device, group, streams, &at, &mut times, None))?;
            // A second chip that failed has said why.
            if to_second.send((group, at, streams)).is_err() {
                tokens.recv().map_err(io::Error::other)??;
            }
        }
        drop(to_second);
        Ok((own, (ended - started).as_secs_f64(), (steps - 1) as f64))
    })
}

/// The checkpoint in NEMO_MODEL, the case's folder NEMO_TEXT, and the model's halves on this device and on chip
/// NEMO_SECOND_CHIP.
async fn both(device: &mut Device) -> io::Result<(Checkpoint, PathBuf, Stage, Device, Stage)> {
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let (model, case) = (need("NEMO_MODEL")?, need("NEMO_TEXT")?);
    let chip: u8 = need("NEMO_SECOND_CHIP")?.parse().map_err(io::Error::other)?;
    let opened = Checkpoint::open(Path::new(&model))?;
    let checkpoint = &opened;
    let count = shapes(&checkpoint.pattern)?.len();
    let (first, second) = std::thread::scope(|scope| {
        let second = scope.spawn(move || -> io::Result<(Device, Stage)> {
            let placement = furiosa_opt_std::Placement { chips: vec![chip], pes: 0..8 };
            let mut device = Device::new(placement).map_err(|e| io::Error::other(e.to_string()))?;
            let stage = block_on(Stage::load(&mut device, checkpoint, count / 2..count, CHECK_PAGES))?;
            Ok((device, stage))
        });
        let first = block_on(Stage::load(device, checkpoint, 0..count / 2, CHECK_PAGES));
        (first, second.join().expect("the second chip's load"))
    });
    let (device2, second) = second?;
    Ok((opened, PathBuf::from(case), first?, device2, second))
}

/// The lists of tokens `name` of the case in `folder`.
fn lists(folder: &Path, name: &str) -> io::Result<Vec<Vec<usize>>> {
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join("case.json"))?).map_err(io::Error::other)?;
    let bad = || io::Error::other(format!("case.json has no lists {name}"));
    let list = |list: &serde_json::Value| -> Option<Vec<usize>> {
        list.as_array()?.iter().map(|token| token.as_u64().map(|token| token as usize)).collect()
    };
    json[name].as_array().ok_or_else(bad)?.iter().map(|l| list(l).ok_or_else(bad)).collect()
}

/// The tokens of a real text of 4,096 or more, for the speeds: the file NEMO_SPEED names, a JSON object with `tokens`.
/// Short texts over and over choose the same experts more often than real ones.
fn speed_tokens() -> io::Result<Option<Vec<usize>>> {
    let Ok(file) = std::env::var("NEMO_SPEED") else { return Ok(None) };
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(file)?).map_err(io::Error::other)?;
    let tokens: Vec<usize> = json["tokens"].as_array().into_iter().flatten().filter_map(|t| t.as_u64()).map(|t| t as usize).collect();
    if tokens.len() < 2 * CHUNK {
        return Err(io::Error::other(format!("NEMO_SPEED has {} tokens, not {}", tokens.len(), 2 * CHUNK)));
    }
    Ok(Some(tokens))
}

/// The whole model on this device and chip NEMO_SECOND_CHIP, with the checkpoint in NEMO_MODEL and the case that
/// `furiosa/nemochonk/tools/text_case.py` of our kernels repository made in NEMO_TEXT: the streams after every block at
/// one step, the reference's next tokens with its own tokens fed back, and then the model's own text, written to
/// NEMO_TEXT/own.json.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let started = Instant::now();
    let (checkpoint, case, mut first, mut device2, mut second) = both(device).await?;
    let (checkpoint, case) = (&checkpoint, case.as_path());
    let mut report = vec![("text s, load".to_string(), started.elapsed().as_secs_f64())];

    let (prompts, wanted) = (lists(case, "prompts")?, lists(case, "next")?);
    assert_eq!((prompts.len(), wanted.len()), (USERS, USERS));
    let new = wanted[0].len();
    let longest = prompts.iter().map(Vec::len).max().unwrap_or(0);
    // The step whose streams the case holds: the last at which every user still reads its prompt.
    let shown = prompts.iter().map(Vec::len).min().unwrap_or(1) - 1;

    let mut own = vec![Vec::new(); USERS];
    let mut steps = (0.0, Vec::new());
    // The third pass queues its launches and must say what the second said.
    for (free, queue) in [(false, false), (true, false), (true, true)] {
        let mut passed = Vec::new();
        first.reset(device).await?;
        second.reset(&mut device2).await?;
        let (mut same, mut compared) = (0, 0);
        own.iter_mut().for_each(Vec::clear);
        // How far each of its own tokens led.
        let mut led = vec![Vec::new(); USERS];
        for step in 0..longest + new - 1 {
            // A user done with its tokens repeats the last at its place, which nobody reads.
            let at: [usize; USERS] = std::array::from_fn(|u| step.min(prompts[u].len() + new - 2));
            let tokens: [usize; USERS] = std::array::from_fn(|u| {
                let said = if free { &own[u] } else { &wanted[u] };
                (prompts[u].get(at[u])).copied().unwrap_or_else(|| said[at[u] - prompts[u].len()])
            });
            let started = Instant::now();
            let mut times = if queue { Times::queued() } else { Times::new() };
            let mut seen = (!free && step == shown).then(Vec::new);
            let embedding = Instant::now();
            let streams = embed(checkpoint, &tokens)?;
            times.push(("embedding on the host", embedding.elapsed().as_secs_f64() * 1e6));
            let streams = first.run(device, 0, streams, &at, &mut times, seen.as_mut()).await?;
            second.run(&mut device2, 0, streams, &at, &mut times, seen.as_mut()).await?;
            let tokens = second.best(&mut device2, &mut times).await?;
            passed.push((started.elapsed().as_secs_f64() * 1e6, times.spans));
            for (user, &token) in tokens.iter().enumerate() {
                let at = (step + 1).checked_sub(prompts[user].len()).filter(|&at| at < new);
                if let Some(at) = at {
                    own[user].push(token);
                    led[user].push(second.leads[user]);
                    compared += 1;
                    same += usize::from(token == wanted[user][at]);
                }
            }
            if let Some(seen) = seen {
                let want = floats(&std::fs::read(case.join("streams.f32"))?);
                let size = USERS * STREAMS * HIDDEN;
                for (block, (got, want)) in seen.iter().zip(want.chunks_exact(size)).enumerate() {
                    let got: Vec<f32> = halves(got).into_iter().map(bf16::to_f32).collect();
                    let worst = (got.chunks_exact(size / USERS).zip(want.chunks_exact(size / USERS)))
                        .map(|(got, want)| {
                            let error: f64 = got.iter().zip(want).map(|(g, w)| f64::from(g - w).powi(2)).sum();
                            let error = (error / want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>()).sqrt();
                            if error.is_nan() { f64::INFINITY } else { error }
                        })
                        .fold(0f64, f64::max);
                    report.push((format!("text streams after block {block}: worst user's rms error over rms"), worst));
                }
            }
        }
        let what = if free { "its own tokens" } else { "the reference's tokens" };
        report.push((format!("text next tokens as the reference's, of {compared}, after {what}"), same as f64));
        passed.sort_by(|a, b| a.0.total_cmp(&b.0));
        let median = passed.swap_remove(passed.len() / 2);
        if queue {
            let file: Vec<Vec<usize>> =
                serde_json::from_slice(&std::fs::read(case.join("own.json"))?).map_err(io::Error::other)?;
            let unlike = own.iter().flatten().zip(file.iter().flatten()).filter(|(a, b)| a != b).count();
            report.push(("text tokens queued that differ from awaited".into(), unlike as f64));
            report.push(("text us, the median step queued".into(), median.0));
            for (name, time) in median.1 {
                report.push((format!("text us, queued: {name}"), time));
            }
        } else {
            std::fs::write(case.join("leads.json"), serde_json::to_vec(&led).map_err(io::Error::other)?)?;
            std::fs::write(case.join("own.json"), serde_json::to_vec(&own).map_err(io::Error::other)?)?;
            steps = median;
        }
    }

    first.reset(device).await?;
    second.reset(&mut device2).await?;
    let (own2, seconds, rounds) = pipeline(device, &mut first, &mut device2, &mut second, checkpoint, &prompts, new)?;
    // Group 1 has the prompts in another order.
    let unlike = (own2.iter().enumerate())
        .flat_map(|(group, texts)| texts.iter().enumerate().map(move |(user, text)| (group, user, text)))
        .flat_map(|(group, user, text)| text.iter().zip(&own[place(group, user)]))
        .filter(|(a, b)| a != b)
        .count();
    report.push((format!("text tokens of {} users that differ from the 16 users'", GROUPS * USERS), unlike as f64));
    report.push((format!("text tokens/s, {} users, both chips at work", GROUPS * USERS), (GROUPS * USERS) as f64 * rounds / seconds));

    if let Some(tokens) = speed_tokens()? {
        // Every user of a group is fed its own part of a real text; a group shares its experts with nobody.
        const FED: usize = 80;
        let texts: Vec<Vec<usize>> = (0..USERS).map(|u| tokens[u * (tokens.len() / USERS)..][..FED].to_vec()).collect();
        for _ in 0..2 {
            first.reset(device).await?;
            second.reset(&mut device2).await?;
            let (_, seconds, rounds) = pipeline(device, &mut first, &mut device2, &mut second, checkpoint, &texts, 1)?;
            let name = format!("text tokens/s, real text, {} users, both chips at work", GROUPS * USERS);
            report.push((name, (GROUPS * USERS) as f64 * rounds / seconds));
        }
    }

    let (whole, times) = &steps;
    report.push(("text us, the median step".into(), *whole));
    let mut kinds: Vec<(&str, f64, usize)> = Vec::new();
    for &(name, time) in times {
        match kinds.iter_mut().find(|kind| kind.0 == name) {
            Some(kind) => (kind.1, kind.2) = (kind.1 + time, kind.2 + 1),
            None => kinds.push((name, time, 1)),
        }
    }
    report.extend(kinds.into_iter().map(|(name, time, count)| (format!("text us, {count} x {name}"), time)));
    Ok(report)
}

/// A text longer than the attention sees, read one token at a time by 16 users at once, against the reference's reading:
/// NEMO_TEXT holds `tokens.json` and `streams.npy` of `furiosa/nemochonk/tools/long_case.py` of our kernels repository.
pub async fn check_long(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let (checkpoint, case, mut first, mut device2, mut second) = both(device).await?;
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(case.join("tokens.json"))?).map_err(io::Error::other)?;
    let list = |name: &str| -> io::Result<Vec<f64>> {
        let list = json[name].as_array().and_then(|list| list.iter().map(|x| x.as_f64()).collect::<Option<Vec<f64>>>());
        list.ok_or_else(|| io::Error::other(format!("tokens.json has no list {name}")))
    };
    let (text, next, ahead) = (list("tokens")?, list("next")?, list("ahead")?);
    let file = std::fs::read(case.join("streams.npy"))?;
    // A NumPy file of version 1: ten bytes, the header's length the last two of them, the header, the values.
    let start = 10 + usize::from(u16::from_le_bytes([file[8], file[9]]));
    let size = STREAMS * HIDDEN;
    let blocks = shapes(&checkpoint.pattern)?.len();
    let want = floats(&file[start..]);
    let shown = want.len() / size / blocks;
    if next.len() != text.len() || shown == 0 || want.len() != blocks * shown * size {
        return Err(io::Error::other("tokens.json and streams.npy do not belong together"));
    }

    // A kernel's first launch in a process can miscompute: every kernel of a long step once before what counts.
    for _ in 0..2 {
        let (at, mut times) = ([attn::SEEN; USERS], Times::queued());
        let streams = embed(&checkpoint, &[text[0] as usize; USERS])?;
        let streams = first.run(device, 0, streams, &at, &mut times, None).await?;
        second.run(&mut device2, 0, streams, &at, &mut times, None).await?;
        second.best(&mut device2, &mut times).await?;
    }
    first.reset(device).await?;
    second.reset(&mut device2).await?;

    // The reference's choice of every attention block for its last tokens, [token, entry] a byte each.
    let attention = shapes(&checkpoint.pattern)?.iter().enumerate().filter(|(_, s)| s.attention).map(|(i, _)| i).collect::<Vec<_>>();
    let mut keep = Vec::new();
    for block in &attention {
        let file = File::open(case.join(format!("b{block}.attn.keep.npy")))?;
        let mut rows = vec![0u8; shown * text.len()];
        let from = file.metadata()?.len().checked_sub(rows.len() as u64).ok_or_else(|| io::Error::other("a short keep file"))?;
        file.read_exact_at(&mut rows, from)?;
        keep.push(rows);
    }
    let mut chosen = vec![(0usize, 0usize); attention.len()];

    let part = text.len().div_ceil(4);
    let (mut same, mut lost) = (vec![0usize; 4], vec![0f64; 4]);
    let (mut worst, mut squares) = (vec![0f64; blocks], vec![0f64; blocks]);
    let mut unlike = [0usize; 2];
    let mut steps: [Vec<(f64, Vec<(&str, f64)>)>; 2] = Default::default();
    for (at, &token) in text.iter().enumerate() {
        let started = Instant::now();
        let last = (at + shown).checked_sub(text.len());
        let mut times = Times::queued();
        let mut seen = last.map(|_| Vec::new());
        let at16 = [at; USERS];
        for stage in [&mut first, &mut second] {
            stage.room.attention.index.chosen = last.filter(|_| at >= attn::SEEN).map(|_| Vec::new());
        }
        let streams = embed(&checkpoint, &[token as usize; USERS])?;
        let streams = first.run(device, 0, streams, &at16, &mut times, seen.as_mut()).await?;
        second.run(&mut device2, 0, streams, &at16, &mut times, seen.as_mut()).await?;
        let said = second.best(&mut device2, &mut times).await?;
        let took = started.elapsed().as_secs_f64() * 1e6;
        let of = [&mut first, &mut second].into_iter().filter_map(|stage| stage.room.attention.index.chosen.take());
        for ((places, keep), (same, all)) in of.flatten().zip(&keep).zip(&mut chosen) {
            let keep = &keep[last.expect("chosen at the last tokens only") * text.len()..];
            *same += places.iter().filter(|&&place| keep[place as usize] != 0).count();
            *all += places.len();
        }
        steps[usize::from(at >= attn::SEEN)].push((took, times.spans));
        unlike[0] += said.iter().filter(|&&token| token != said[0]).count();
        let right = said[0] == next[at] as usize;
        same[at / part] += usize::from(right);
        if !right {
            lost[at / part] = lost[at / part].max(ahead[at]);
        }
        for (block, got) in seen.iter().flatten().enumerate() {
            let row = last.expect("streams are read at the last tokens only");
            let want = &want[(block * shown + row) * size..][..size];
            let (one, others) = got.split_at(size * 2);
            unlike[1] += others.chunks_exact(size * 2).filter(|other| *other != one).count();
            let got = halves(one).into_iter().map(bf16::to_f32);
            let error: f64 = got.zip(want).map(|(g, w)| f64::from(g - w).powi(2)).sum();
            let error = (error / want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>()).sqrt();
            let error = if error.is_nan() { f64::INFINITY } else { error };
            worst[block] = worst[block].max(error);
            squares[block] += error * error;
        }
    }

    let mut report = Vec::new();
    for (i, (same, lost)) in same.into_iter().zip(lost).enumerate() {
        let of = part.min(text.len() - i * part);
        report.push((format!("long next tokens as the reference's, tokens {} to {}, of {of}", i * part, i * part + of), same as f64));
        report.push(("long, the reference's largest lead where they differ".into(), lost));
    }
    report.push(("long next tokens of users that differ from the first's".into(), unlike[0] as f64));
    report.push(("long streams of users that differ from the first's".into(), unlike[1] as f64));
    for (block, (worst, squares)) in worst.into_iter().zip(squares).enumerate() {
        let mean = (squares / shown as f64).sqrt();
        report.push((format!("long streams after block {block}: rms error over rms of the last {shown} tokens"), mean));
        report.push((format!("long streams after block {block}: worst token"), worst));
    }
    for (block, (same, all)) in attention.iter().zip(chosen) {
        report.push((format!("long entries chosen by block {block} as the reference's, of {all}: share"), same as f64 / all as f64));
    }
    for (what, mut steps) in ["up to 2048 tokens", "past 2048"].into_iter().zip(steps) {
        if steps.is_empty() {
            continue;
        }
        steps.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (whole, spans) = steps.swap_remove(steps.len() / 2);
        report.push((format!("long us, the median step {what}"), whole));
        let mut kinds: Vec<(&str, f64)> = Vec::new();
        for (name, time) in spans {
            match kinds.iter_mut().find(|kind| kind.0 == name) {
                Some(kind) => kind.1 += time,
                None => kinds.push((name, time)),
            }
        }
        report.extend(kinds.into_iter().map(|(name, time)| (format!("long us, {what}: {name}"), time)));
    }
    Ok(report)
}

/// The long text of [`check_long`] read in chunks as two users' prompts, the second before 57 rows of filling, and its last
/// tokens by the decode step.
pub async fn check_long_read(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const FILL: usize = 57;
    const STEPS: usize = 128;
    let (checkpoint, case, mut first, mut device2, mut second) = both(device).await?;
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(case.join("tokens.json"))?).map_err(io::Error::other)?;
    let list = |name: &str| -> io::Result<Vec<usize>> {
        let list = json[name].as_array().and_then(|l| l.iter().map(|x| x.as_u64().map(|x| x as usize)).collect::<Option<_>>());
        list.ok_or_else(|| io::Error::other(format!("tokens.json has no list {name}")))
    };
    let (text, next) = (list("tokens")?, list("next")?);
    let (row, size) = (STREAMS * HIDDEN * 2, STREAMS * HIDDEN);
    let file = std::fs::read(case.join("streams.npy"))?;
    let start = 10 + usize::from(u16::from_le_bytes([file[8], file[9]]));
    let want = floats(&file[start..]);
    let shown = want.len() / size / shapes(&checkpoint.pattern)?.len();
    let want = &want[want.len() - shown * size..];

    let mut report = Vec::new();
    // All of it, then all but the last tokens: the decode step goes on from there.
    for (round, count) in [text.len(), text.len(), text.len() - STEPS].into_iter().enumerate() {
        first.reset(device).await?;
        second.reset(&mut device2).await?;
        let fills = [0, FILL];
        let tokens = |user: usize| &text[..count - fills[user]];
        let (chunks, fill) = embed_prompts(&checkpoint, [tokens(0), tokens(1)], CHUNK / WIDE)?;
        let mut reading = (first.begin(device, 0, 0, fill).await?, second.begin(&mut device2, 0, 0, fill).await?);
        let mut fast = [Vec::new(), Vec::new()];
        let started = Instant::now();
        let mut spans = Vec::new();
        for chunk in chunks {
            // Every launch awaited and timed once.
            let mut times = if round == 0 { Times::new() } else { Times::queued() };
            let streams = first.read(device, &mut reading.0, chunk, &mut times).await?;
            let streams = second.read(&mut device2, &mut reading.1, streams, &mut times).await?;
            for (at, rows) in streams.chunks_exact(gdp_read::TOKENS * row).enumerate() {
                fast[at % 2].extend_from_slice(rows);
            }
            spans = times.spans;
        }
        let seconds = started.elapsed().as_secs_f64();
        first.end(device, reading.0).await?;
        second.end(&mut device2, reading.1).await?;
        if round == 0 {
            let mut kinds: Vec<(&str, f64, usize)> = Vec::new();
            for (name, time) in spans {
                match kinds.iter_mut().find(|kind| kind.0 == name) {
                    Some(kind) => (kind.1, kind.2) = (kind.1 + time, kind.2 + 1),
                    None => kinds.push((name, time, 1)),
                }
            }
            report.extend(kinds.into_iter().map(|(name, time, n)| (format!("long read us, the last chunk, {n} x {name}"), time)));
            continue;
        }
        let of = |user: usize, at: usize| &fast[user][at * row..][..row];
        if round == 1 {
            report.push(("long read tokens/s, one chip at a time".into(), 2.0 * count as f64 / seconds));
            for (chip, stage) in [&first, &second].into_iter().enumerate() {
                if let Some(room) = &stage.prompt {
                    let choice = &room.attention.long.choice;
                    report.push((format!("long read, chip {chip}: entries that user 0's last 128 rows chose together"), choice.listed[0] as f64));
                    report.push((format!("long read, chip {chip}: counts of the whole text for a choice"), choice.rounds.0 as f64 / choice.rounds.1 as f64));
                }
            }
            let mut same = [[0usize; 4]; 2];
            let part = count.div_ceil(4);
            for user in 0..2 {
                for from in (0..count - fills[user]).step_by(USERS) {
                    let mut rows = vec![0u8; USERS * row];
                    let here = USERS.min(count - fills[user] - from);
                    (0..here).for_each(|i| rows[i * row..][..row].copy_from_slice(of(user, from + i)));
                    second.room.streams.0 = upload(&mut device2, rows).await?;
                    let said = second.best(&mut device2, &mut Times::queued()).await?;
                    (0..here).for_each(|i| same[user][(from + i) / part] += usize::from(said[i] == next[from + i]));
                }
                for (i, same) in same[user].iter().enumerate() {
                    report.push((format!("long read, user {user}: next tokens as the reference's, from {} on, of {part} at most", i * part), *same as f64));
                }
            }
            let wide = |bytes: &[u8]| halves(bytes).into_iter().map(bf16::to_f32).collect::<Vec<f32>>();
            let off = |got: &[f32], want: &[f32]| -> f64 {
                let error: f64 = got.iter().zip(want).map(|(g, w)| f64::from(g - w).powi(2)).sum();
                let error = (error / want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>()).sqrt();
                if error.is_nan() { f64::INFINITY } else { error }
            };
            let mut errors: Vec<f64> = (0..shown).map(|i| off(&wide(of(0, count - shown + i)), &want[i * size..][..size])).collect();
            errors.sort_by(f64::total_cmp);
            report.push((format!("long read: streams of the last {shown} tokens against the reference, the median's rms error over rms"), errors[shown / 2]));
            report.push(("long read: the worst token's".into(), errors[shown - 1]));
            let mut errors: Vec<f64> = (attn::SEEN..count - FILL).map(|at| off(&wide(of(1, at)), &wide(of(0, at)))).collect();
            errors.sort_by(f64::total_cmp);
            report.push(("long read: before filling against without, past 2048, the median token".into(), errors[errors.len() / 2]));
            continue;
        }
        let mut same = [0usize; 2];
        for step in 0..STEPS {
            let at: [usize; USERS] = std::array::from_fn(|user| if user < 2 { count - fills[user] + step } else { 0 });
            let said: [usize; USERS] = std::array::from_fn(|user| text[at[user]]);
            let mut times = Times::queued();
            let streams = first.run(device, 0, embed(&checkpoint, &said)?, &at, &mut times, None).await?;
            second.run(&mut device2, 0, streams, &at, &mut times, None).await?;
            let best = second.best(&mut device2, &mut times).await?;
            (0..2).for_each(|user| same[user] += usize::from(best[user] == next[at[user]]));
        }
        for (user, same) in same.into_iter().enumerate() {
            report.push((format!("long read, user {user}: next tokens of the decode step after it, of {STEPS}"), same as f64));
        }
    }
    // What the chips have left beside the weights and the caches of this check.
    for (chip, device) in [device, &mut device2].into_iter().enumerate() {
        const PIECE: usize = 256 << 20;
        let mut taken = Vec::new();
        while let Ok(buffer) = HbmBuffer::alloc(device, PIECE) {
            taken.push(buffer);
        }
        report.push((format!("long read, chip {chip}: GiB of memory left"), taken.len() as f64 / 4.0));
    }
    Ok(report)
}

/// The prompts of `group`'s users, `prompts[pair]` a chunk of tokens as [`Stage::read`] takes them: a chip reads the next
/// pair's while the other has the last one's. Every pair's streams after both chips.
fn read_pipeline(
    device: &mut Device,
    first: &mut Stage,
    device2: &mut Device,
    second: &mut Stage,
    checkpoint: &Checkpoint,
    group: usize,
    prompts: &[Vec<usize>],
) -> io::Result<Vec<Vec<u8>>> {
    // One chunk waits at most: a chunk's streams are 38 MB.
    let (to_second, streams) = std::sync::mpsc::sync_channel::<(usize, Vec<u8>)>(1);
    std::thread::scope(|scope| {
        let reader = scope.spawn(move || -> io::Result<Vec<Vec<u8>>> {
            let mut out = Vec::new();
            for (pair, streams) in streams {
                out.push(block_on(async {
                    let mut reading = second.begin(device2, group, pair, Filling::default()).await?;
                    let streams = second.read(device2, &mut reading, streams, &mut Times::queued()).await?;
                    second.end(device2, reading).await?;
                    io::Result::Ok(streams)
                })?);
            }
            Ok(out)
        });
        for (pair, tokens) in prompts.iter().enumerate() {
            let streams = embed(checkpoint, tokens)?;
            let streams = block_on(async {
                let mut reading = first.begin(device, group, pair, Filling::default()).await?;
                let streams = first.read(device, &mut reading, streams, &mut Times::queued()).await?;
                first.end(device, reading).await?;
                io::Result::Ok(streams)
            })?;
            // A second chip that failed says why when it is joined.
            if to_second.send((pair, streams)).is_err() {
                break;
            }
        }
        drop(to_second);
        reader.join().map_err(|_| io::Error::other("the second chip's thread panicked"))?
    })
}

/// The streams of both prompts in chunks of `groups` groups at most, each `[group, prompt, token, stream, value]`, and the
/// rows of filling before either.
pub(super) fn embed_prompts(checkpoint: &Checkpoint, prompts: [&[usize]; 2], groups: usize) -> io::Result<(Vec<Vec<u8>>, Filling)> {
    let fill = filling(prompts.map(<[usize]>::len));
    let chunks = (0..fill.rows).step_by(groups * if fill.lone { WIDE } else { gdp_read::TOKENS }).map(|first| embed_chunk(checkpoint, prompts, first, groups));
    Ok((chunks.collect::<io::Result<_>>()?, fill))
}

/// What two prompts of these lengths need behind them for whole groups of 128, both as many; one without a second has
/// both places, if it needs them.
pub(super) fn filling(lengths: [usize; 2]) -> Filling {
    let lone = super::mistral5_board::lone(lengths);
    let rows = lengths[0].max(lengths[1]).next_multiple_of(if lone { WIDE } else { gdp_read::TOKENS });
    Filling { ends: if lone { [lengths[0]; 2] } else { lengths }, rows, lone }
}

/// The chunk from row `first` on of [`embed_prompts`]: a long prompt's are made one by one, 18 KB a token.
pub(super) fn embed_chunk(checkpoint: &Checkpoint, prompts: [&[usize]; 2], first: usize, groups: usize) -> io::Result<Vec<u8>> {
    const TOKENS: usize = gdp_read::TOKENS;
    let fill = filling(prompts.map(<[usize]>::len));
    let mut chunk = Vec::new();
    // A lone prompt's groups of 128 follow each other.
    let (groups, places) = if fill.lone { (2 * groups, 1) } else { (groups, 2) };
    for group in (first..fill.rows.min(first + groups * TOKENS)).step_by(TOKENS) {
        for prompt in prompts.iter().take(places) {
            let own = &prompt[group.min(prompt.len())..(group + TOKENS).min(prompt.len())];
            if !own.is_empty() {
                chunk.extend(embed(checkpoint, own)?);
            }
            chunk.resize(chunk.len() + (TOKENS - own.len()) * STREAMS * HIDDEN * 2, 0);
        }
    }
    Ok(chunk)
}

/// The error of `got`'s BF16 values over `want`'s, both root mean squares.
fn error(got: &[u8], want: &[u8]) -> f64 {
    let (mut off, mut all) = (0f64, 0f64);
    for (g, w) in halves(got).into_iter().zip(halves(want)) {
        let (g, w) = (f64::from(g.to_f32()), f64::from(w.to_f32()));
        (off, all) = (off + (g - w) * (g - w), all + w * w);
    }
    let error = (off / all).sqrt();
    if error.is_nan() { f64::INFINITY } else { error }
}

/// Sixteen texts of 24 tokens from their start through both chips, in other places, beside other users, and in places that
/// were given to them after steps or after a prompt of nothing but filling: the values of every block's streams against
/// the first case's, to the last bit. Reported: the texts that differ, and of them the first token and block.
/// A few may differ, by rounding: a user's ten experts are added in the order of their blocks on the chip, and which
/// blocks those are depends on everybody's experts (2026-12-30: one text in 16 over 24 tokens, first in an expert layer or
/// the block after it). The first case again must be equal.
pub async fn check_beside(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const STEPS: usize = 24;
    /// The text that a prompt of filling and a move once changed.
    const ONE: usize = 8;
    let (checkpoint, case, first, device2, second) = &mut both(device).await?;
    let (prompts, wanted) = (lists(case, "prompts")?, lists(case, "next")?);
    let all: Vec<usize> = prompts.iter().zip(&wanted).flat_map(|(prompt, next)| prompt.iter().chain(next)).copied().collect();
    let row = STREAMS * HIDDEN * 2;
    let mut report = Vec::new();
    // [text][token][block]
    let mut firsts: Vec<Vec<Vec<Vec<u8>>>> = vec![Vec::new(); USERS];
    #[derive(PartialEq)]
    enum Others {
        /// No others: every place has a text.
        None,
        /// They say this and go on.
        Say(usize),
        /// They say this at entry 0 for ever.
        Stay(usize),
    }
    let one = |u: usize| (u == 14).then_some(ONE);
    let cases: [(&str, &dyn Fn(usize) -> Option<usize>, Others, Option<usize>); 11] = [
        ("every text in its place", &|u| Some(u), Others::None, None),
        ("again", &|u| Some(u), Others::None, None),
        ("backwards", &|u| Some(15 - u), Others::None, None),
        ("shuffled", &|u| Some((u * 5 + 3) % 16), Others::None, None),
        ("two texts eight times", &|u| Some(u % 2 * ONE), Others::None, None),
        ("eight texts beside token 7", &|u| (u % 2 == 1).then_some(u / 2 + 4), Others::Say(7), None),
        ("eight texts beside token 0 at entry 0", &|u| (u % 2 == 0).then_some(u / 2 + 4), Others::Stay(0), None),
        ("one text beside token 7", &one, Others::Say(7), None),
        ("one text beside token 0 at entry 0", &one, Others::Stay(0), None),
        ("one text after filling beside 7 tokens, token 0 at entry 0", &one, Others::Stay(0), Some(7)),
        ("one text after filling beside 7 tokens, token 7", &one, Others::Say(7), Some(7)),
    ];
    for (name, who, others, filled) in cases {
        first.reset(device).await?;
        second.reset(device2).await?;
        if let Some(beside) = filled {
            let (chunks, fill) = embed_prompts(checkpoint, [&all[..beside], &[]], CHUNK / WIDE)?;
            let mut reading = (first.begin_waiting(device, 3, fill).await?, second.begin_waiting(device2, 3, fill).await?);
            for chunk in chunks {
                let streams = first.read(device, &mut reading.0, chunk, &mut Times::queued()).await?;
                second.read(device2, &mut reading.1, streams, &mut Times::queued()).await?;
            }
            let streams = first.run(device, 1, embed(checkpoint, &[7; USERS])?, &[0; USERS], &mut Times::queued(), None).await?;
            second.run(device2, 1, streams, &[0; USERS], &mut Times::queued(), None).await?;
            first.admit(device, Some((&reading.0, 1)), 1, 14).await?;
            second.admit(device2, Some((&reading.1, 1)), 1, 14).await?;
        }
        let mut found: Vec<Option<(usize, usize)>> = vec![None; USERS];
        let mut largest = 0f64;
        for step in 0..STEPS {
            let tokens: [usize; USERS] = std::array::from_fn(|u| match (who(u), &others) {
                (Some(text), _) => all[text * 32 + step],
                (None, Others::Say(token) | Others::Stay(token)) => *token,
                (None, Others::None) => 0,
            });
            let at = std::array::from_fn(|u| if who(u).is_none() && matches!(others, Others::Stay(_)) { 0 } else { step });
            let mut seen = Vec::new();
            let streams = first.run(device, 1, embed(checkpoint, &tokens)?, &at, &mut Times::queued(), Some(&mut seen)).await?;
            second.run(device2, 1, streams, &at, &mut Times::queued(), Some(&mut seen)).await?;
            for (place, text) in (0..USERS).filter_map(|u| Some((u, who(u)?))) {
                let own: Vec<Vec<u8>> = seen.iter().map(|streams| streams[place * row..][..row].to_vec()).collect();
                if firsts[text].len() == step {
                    firsts[text].push(own);
                    continue;
                }
                for (block, (got, want)) in own.iter().zip(&firsts[text][step]).enumerate() {
                    if got != want {
                        found[place].get_or_insert((step, block));
                        largest = largest.max(error(got, want));
                    }
                }
            }
        }
        report.push((format!("beside, {name}: texts that differ"), found.iter().flatten().count() as f64));
        for (place, (step, block)) in found.iter().enumerate().filter_map(|(place, found)| Some((place, (*found)?))) {
            report.push((format!("beside, {name}: place {place}, text {}, first at token {step}, block", who(place).unwrap_or(0)), block as f64));
        }
        if largest > 0.0 {
            report.push((format!("beside, {name}: the largest error"), largest));
        }
    }
    Ok(report)
}

/// Two prompts of 256 tokens, the case's texts end to end, read in one chunk and by the decode step a token at a
/// time: the streams of every token after both chips, and the 24 tokens that follow by the decode step.
pub async fn check_read(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const LENGTH: usize = 2 * gdp_read::TOKENS;
    const NEW: usize = 24;
    let (checkpoint, case, first, device2, second) = &mut both(device).await?;
    let (prompts, wanted) = (lists(case, "prompts")?, lists(case, "next")?);
    let all: Vec<usize> = prompts.iter().zip(&wanted).flat_map(|(prompt, next)| prompt.iter().chain(next)).copied().collect();
    if all.len() < 2 * LENGTH {
        return Err(io::Error::other(format!("the case has {} tokens, two prompts need {}", all.len(), 2 * LENGTH)));
    }
    let texts = [&all[..LENGTH], &all[LENGTH..2 * LENGTH]];
    let row = STREAMS * HIDDEN * 2;
    let mut report = Vec::new();

    // Every user has one of the two prompts; users 0 and 1 count. The others' embeddings have their last bits changed at
    // random: how far that moves a token tells what rounding alone can do.
    let mut slow: Vec<Vec<u8>> = vec![Vec::new(); USERS];
    let mut others: Vec<[usize; USERS]> = Vec::new();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut said: [Vec<[usize; 2]>; 2] = Default::default();
    // How far the step's own tokens led.
    let mut leads: Vec<[f32; 2]> = Vec::new();
    first.reset(device).await?;
    second.reset(device2).await?;
    let mut next = [0; USERS];
    for step in 0..LENGTH + NEW - 1 {
        let tokens: [usize; USERS] = std::array::from_fn(|u| texts[u % 2].get(step).copied().unwrap_or(next[u]));
        let mut times = Times::queued();
        let mut embedded = embed(checkpoint, &tokens)?;
        for value in embedded[2 * row..].chunks_exact_mut(2) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            value[0] ^= (state >> 40) as u8 & 1;
        }
        let streams = first.run(device, 0, embedded, &[step; USERS], &mut times, None).await?;
        let streams = second.run(device2, 0, streams, &[step; USERS], &mut times, None).await?;
        if step < LENGTH {
            slow.iter_mut().zip(streams.chunks_exact(row)).for_each(|(slow, row)| slow.extend_from_slice(row));
        }
        if step + 1 >= LENGTH {
            next = second.best(device2, &mut times).await?;
            said[0].push([next[0], next[1]]);
            others.push(next);
            leads.push([second.leads[0], second.leads[1]]);
        }
    }

    let chunk = |length: usize| -> Vec<usize> {
        (0..length / gdp_read::TOKENS)
            .flat_map(|group| (0..2 * gdp_read::TOKENS).map(move |at| (group, at / gdp_read::TOKENS, at % gdp_read::TOKENS)))
            .map(|(group, prompt, at)| texts[prompt][(group * gdp_read::TOKENS + at) % LENGTH])
            .collect()
    };
    let mut fast = [Vec::new(), Vec::new()];
    let mut spans = Vec::new();
    // 2 x 1,024 tokens for the speed, the texts over and over: awaited with every launch timed, then queued. The prompts
    // themselves last: decoding goes on from them.
    let mut seconds = [0f64; 3];
    for (round, (length, queue)) in [(CHUNK / 2, false), (CHUNK / 2, true), (LENGTH, true)].into_iter().enumerate() {
        first.reset(device).await?;
        second.reset(device2).await?;
        let mut reading = (first.begin(device, 0, 0, Filling::default()).await?, second.begin(device2, 0, 0, Filling::default()).await?);
        let started = Instant::now();
        let tokens = chunk(length);
        let mut times = if queue { Times::queued() } else { Times::new() };
        let streams = first.read(device, &mut reading.0, embed(checkpoint, &tokens)?, &mut times).await?;
        let streams = second.read(device2, &mut reading.1, streams, &mut times).await?;
        seconds[round] = started.elapsed().as_secs_f64();
        if !queue {
            spans = times.spans;
        }
        if length == LENGTH {
            for (at, rows) in streams.chunks_exact(gdp_read::TOKENS * row).enumerate() {
                fast[at % 2].extend_from_slice(rows);
            }
        }
        first.end(device, reading.0).await?;
        second.end(device2, reading.1).await?;
    }
    // The last token's rows to the head, as users 0 and 1.
    let mut last = vec![0u8; USERS * row];
    fast.iter().zip(last.chunks_exact_mut(row)).for_each(|(fast, last)| last.copy_from_slice(&fast[(LENGTH - 1) * row..]));
    second.room.streams.0 = upload(device2, last).await?;
    let mut next = second.best(device2, &mut Times::new()).await?;
    said[1].push([next[0], next[1]]);
    for step in LENGTH..LENGTH + NEW - 1 {
        // The other users know nothing and follow user 0 at the same place, which nobody reads.
        let tokens: [usize; USERS] = std::array::from_fn(|u| next[u % 2]);
        let mut times = Times::queued();
        let streams = first.run(device, 0, embed(checkpoint, &tokens)?, &[step; USERS], &mut times, None).await?;
        second.run(device2, 0, streams, &[step; USERS], &mut times, None).await?;
        next = second.best(device2, &mut times).await?;
        said[1].push([next[0], next[1]]);
    }

    for p in 0..2 {
        let mut errors: Vec<f64> = fast[p].chunks_exact(row).zip(slow[p].chunks_exact(row)).map(|(g, w)| error(g, w)).collect();
        let mut worst: Vec<usize> = (0..LENGTH).collect();
        worst.sort_by(|&a, &b| errors[b].total_cmp(&errors[a]));
        for at in worst.into_iter().take(5) {
            report.push((format!("read text {p}: a worst token, number {at}, id {}: its error", texts[p][at]), errors[at]));
            let part = |user: usize| &slow[user][at * row..][..row];
            let mut moved: Vec<f64> = (p + 2..USERS).step_by(2).map(|user| error(part(user), part(p))).collect();
            moved.sort_by(f64::total_cmp);
            let name = format!("read text {p}: number {at}, the step's error with last bits changed");
            report.extend([(format!("{name}, least of 7"), moved[0]), (format!("{name}, middle"), moved[3]), (format!("{name}, most"), moved[6])]);
        }
        let tail = errors[LENGTH - 16..].iter().copied().fold(0f64, f64::max);
        errors.sort_by(f64::total_cmp);
        report.push((format!("read text {p}: streams after both chips, the median token's rms error over rms"), errors[LENGTH / 2]));
        report.push((format!("read text {p}: the worst token's"), errors[LENGTH - 1]));
        report.push((format!("read text {p}: the worst of the last 16 tokens'"), tail));
        report.push((format!("read text {p}: control, the other text (must be large)"), error(&fast[p], &slow[1 - p])));
        let same = said[0].iter().zip(&said[1]).take_while(|(a, b)| a[p] == b[p]).count();
        report.push((format!("read text {p}: equal new tokens until the first other, of {NEW}"), same as f64));
        for user in (p + 2..USERS).step_by(2) {
            let same = said[0].iter().zip(&others).take_while(|(a, b)| a[p] == b[user]).count();
            let name = format!("read text {p}: with last bits changed, user {user}");
            report.push((format!("{name}: equal new tokens until the first other"), same as f64));
            let mut errors: Vec<f64> = slow[user].chunks_exact(row).zip(slow[p].chunks_exact(row)).map(|(g, w)| error(g, w)).collect();
            errors.sort_by(f64::total_cmp);
            report.push((format!("{name}: the median token's error"), errors[LENGTH / 2]));
        }
        if let Some(lead) = leads.get(same) {
            report.push((format!("read text {p}: the lead of the step's token there, logits"), f64::from(lead[p])));
        }
        let mut leads: Vec<f32> = leads.iter().map(|lead| lead[p]).collect();
        leads.sort_by(f32::total_cmp);
        report.push((format!("read text {p}: the median lead"), f64::from(leads[NEW / 2])));
    }
    // Prompts of other lengths, in chunks of one group or in one: their streams, and the streams
    // of the tokens after them by the decode step, all against the step's from before.
    for (lengths, groups) in [([200, 77], 1), ([131, 0], 8), ([128, 80], 8), ([203, 77], 8), ([130, 82], 8), ([199, 101], 8), ([6, 13], 8), ([19, 9], 8), ([7, 0], 8)] {
        const AFTER: usize = 24;
        let what = format!("read {} and {} tokens, {groups} groups a chunk", lengths[0], lengths[1]);
        first.reset(device).await?;
        second.reset(device2).await?;
        let (chunks, fill) = embed_prompts(checkpoint, [&texts[0][..lengths[0]], &texts[1][..lengths[1]]], groups)?;
        let mut reading = (first.begin(device, 0, 0, fill).await?, second.begin(device2, 0, 0, fill).await?);
        let mut got = [Vec::new(), Vec::new()];
        for chunk in chunks {
            let streams = first.read(device, &mut reading.0, chunk, &mut Times::queued()).await?;
            let streams = second.read(device2, &mut reading.1, streams, &mut Times::queued()).await?;
            let place = |at: usize| if fill.lone { 0 } else { at % 2 };
            streams.chunks_exact(gdp_read::TOKENS * row).enumerate().for_each(|(at, rows)| got[place(at)].extend_from_slice(rows));
        }
        first.end(device, reading.0).await?;
        second.end(device2, reading.1).await?;
        let mut after = [Vec::new(), Vec::new()];
        for step in 0..AFTER {
            let at: [usize; USERS] = std::array::from_fn(|u| lengths[u % 2] + step);
            let tokens: [usize; USERS] = std::array::from_fn(|u| texts[u % 2][at[u]]);
            let streams = first.run(device, 0, embed(checkpoint, &tokens)?, &at, &mut Times::queued(), None).await?;
            let streams = second.run(device2, 0, streams, &at, &mut Times::queued(), None).await?;
            after.iter_mut().zip(streams.chunks_exact(row)).for_each(|(after, row)| after.extend_from_slice(row));
        }
        // The same as the server does it: read into the places of nobody while the other group steps, then moved.
        const PLACES: [usize; 2] = [5, 14];
        let (chunks, fill) = embed_prompts(checkpoint, [&texts[0][..lengths[0]], &texts[1][..lengths[1]]], groups)?;
        let mut reading = (first.begin_waiting(device, 3, fill).await?, second.begin_waiting(device2, 3, fill).await?);
        let mut moved = [Vec::new(), Vec::new()];
        for (at, chunk) in chunks.into_iter().enumerate() {
            let streams = first.read(device, &mut reading.0, chunk, &mut Times::queued()).await?;
            second.read(device2, &mut reading.1, streams, &mut Times::queued()).await?;
            let streams = first.run(device, 1, embed(checkpoint, &[7; USERS])?, &[at; USERS], &mut Times::queued(), None).await?;
            second.run(device2, 1, streams, &[at; USERS], &mut Times::queued(), None).await?;
        }
        for (which, &place) in PLACES.iter().enumerate() {
            let started = Instant::now();
            first.admit(device, Some((&reading.0, which)), 1, place).await?;
            report.push((format!("{what}, text {which}: us to move it on a chip"), started.elapsed().as_secs_f64() * 1e6));
            second.admit(device2, Some((&reading.1, which)), 1, place).await?;
        }
        for step in 0..AFTER {
            let which = |u: usize| PLACES.iter().position(|&place| place == u);
            let at: [usize; USERS] = std::array::from_fn(|u| which(u).map_or(0, |which| lengths[which] + step));
            let tokens: [usize; USERS] = std::array::from_fn(|u| which(u).map_or(0, |which| texts[which][at[u]]));
            let streams = first.run(device, 1, embed(checkpoint, &tokens)?, &at, &mut Times::queued(), None).await?;
            let streams = second.run(device2, 1, streams, &at, &mut Times::queued(), None).await?;
            for (moved, &place) in moved.iter_mut().zip(&PLACES) {
                moved.extend_from_slice(&streams[place * row..][..row]);
            }
        }
        // A lone prompt has the second's place too: there is no second.
        let prompts = if fill.lone { 1 } else { 2 };
        for p in 0..prompts {
            let mut errors: Vec<f64> =
                moved[p].chunks_exact(row).zip(after[p].chunks_exact(row)).map(|(g, w)| error(g, w)).collect();
            let same = errors.iter().take_while(|&&error| error == 0.0).count();
            report.push((format!("{what}, text {p}: moved, equal steps until the first other, of {AFTER}"), same as f64));
            report.push((format!("{what}, text {p}: moved, the first step's error against the unmoved"), errors[0]));
            errors.sort_by(f64::total_cmp);
            report.push((format!("{what}, text {p}: moved, the median step's"), errors[AFTER / 2]));
            report.push((format!("{what}, text {p}: moved, the worst step's"), errors[AFTER - 1]));
        }
        for p in 0..prompts {
            let prompt = &got[p][..lengths[p] * row];
            for (part, from, got) in [("prompt", 0, prompt), ("after it", lengths[p], &after[p][..])] {
                let want = &slow[p][from * row..][..got.len()];
                let mut errors: Vec<f64> = got.chunks_exact(row).zip(want.chunks_exact(row)).map(|(g, w)| error(g, w)).collect();
                // The worst tokens beside what changed last bits do to them in the step.
                let mut worst: Vec<usize> = (0..errors.len()).collect();
                worst.sort_by(|&a, &b| errors[b].total_cmp(&errors[a]));
                for at in worst.into_iter().take(3) {
                    let place = |user: usize| &slow[user][(from + at) * row..][..row];
                    let mut moved: Vec<f64> = (p + 2..USERS).step_by(2).map(|user| error(place(user), place(p))).collect();
                    moved.sort_by(f64::total_cmp);
                    let name = format!("{what}, text {p}, {part}: number {}", from + at);
                    report.push((format!("{name}: its error"), errors[at]));
                    report.push((format!("{name}: last bits changed, middle of 7"), moved[3]));
                    report.push((format!("{name}: last bits changed, most"), moved[6]));
                }
                errors.sort_by(f64::total_cmp);
                if let Some(worst) = errors.last() {
                    report.push((format!("{what}, text {p}, {part}: the median token's error"), errors[errors.len() / 2]));
                    report.push((format!("{what}, text {p}, {part}: the worst token's"), *worst));
                }
            }
        }
    }
    // Sixteen users' prompts, both chips at work; every pair has the same two, so every pair's streams must be the same.
    first.reset(device).await?;
    second.reset(device2).await?;
    let prompts = vec![chunk(CHUNK / 2); USERS / 2];
    let started = Instant::now();
    let pairs = read_pipeline(device, first, device2, second, checkpoint, 0, &prompts)?;
    let took = started.elapsed().as_secs_f64();
    let others = pairs[1..].iter().filter(|streams| **streams != pairs[0]).count();
    report.push((format!("read pipeline: pairs whose streams differ from the first's, of {}", pairs.len() - 1), others as f64));
    report.push((format!("read tokens/s, {USERS} x {} tokens, both chips at work", CHUNK / 2), (USERS * CHUNK / 2) as f64 / took));
    if let Some(tokens) = speed_tokens()? {
        // Each prompt its own part of the text while it lasts: 128 tokens of the one, 128 of the other.
        let prompts: Vec<Vec<usize>> = (0..USERS / 2)
            .map(|pair| {
                let two = &tokens[pair % (tokens.len() / CHUNK) * CHUNK..][..CHUNK];
                let (one, two) = two.split_at(CHUNK / 2);
                one.chunks(gdp_read::TOKENS).zip(two.chunks(gdp_read::TOKENS)).flat_map(|(one, two)| [one, two].concat()).collect()
            })
            .collect();
        for _ in 0..2 {
            first.reset(device).await?;
            second.reset(device2).await?;
            let started = Instant::now();
            read_pipeline(device, first, device2, second, checkpoint, 0, &prompts)?;
            let took = started.elapsed().as_secs_f64();
            report.push((format!("read tokens/s, real text, {USERS} x {} tokens, both chips at work", CHUNK / 2), (USERS * CHUNK / 2) as f64 / took));
        }
    }
    let lengths = [("awaited", CHUNK / 2), ("queued", CHUNK / 2), ("queued", LENGTH)];
    for ((what, length), seconds) in lengths.into_iter().zip(seconds) {
        let name = format!("read tokens/s, 2 x {length} tokens in one chunk, one chip after the other, {what}");
        report.push((name, 2.0 * length as f64 / seconds));
    }
    let mut kinds: Vec<(&str, f64, usize)> = Vec::new();
    for (name, time) in spans {
        match kinds.iter_mut().find(|kind| kind.0 == name) {
            Some(kind) => (kind.1, kind.2) = (kind.1 + time, kind.2 + 1),
            None => kinds.push((name, time, 1)),
        }
    }
    report.extend(kinds.into_iter().map(|(name, time, count)| (format!("read us, 2 x 1024 tokens: {count} x {name}"), time)));
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral5_waits_around_another_executor() {
        let (send, receive) = futures_channel_like();
        let thread = std::thread::spawn(send);
        let value = block_on(async {
            futures_executor::block_on(std::future::ready(()));
            receive.await
        });
        thread.join().unwrap();
        assert_eq!(value, 7);
    }

    /// A future that another thread completes with 7 after 20 ms.
    fn futures_channel_like() -> (impl FnOnce() + Send, impl Future<Output = u32>) {
        let state = Arc::new(std::sync::Mutex::new((None, None::<std::task::Waker>)));
        let other = state.clone();
        let send = move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            let mut state = other.lock().unwrap();
            state.0 = Some(7);
            state.1.take().map(std::task::Waker::wake);
        };
        let receive = std::future::poll_fn(move |context| {
            let mut state = state.lock().unwrap();
            state.1 = Some(context.waker().clone());
            state.0.map_or(std::task::Poll::Pending, std::task::Poll::Ready)
        });
        (send, receive)
    }

    #[test]
    fn mistral5_blocks_of_the_pattern() {
        let shapes = shapes(b"M-M*EMEM").unwrap();
        let told: Vec<_> = shapes.iter().map(|s| (s.attention, s.mixer, s.dense, s.moe)).collect();
        assert_eq!(
            told,
            [
                (false, 0, Some(1), false),
                (false, 2, None, false),
                (true, 3, None, true),
                (false, 5, None, true),
                (false, 7, None, false),
            ]
        );
    }

    /// Powers 2^k of live blocks become E4M3 scales times one gain; a block of zeros and one 17 binades down become 0.
    #[test]
    fn mistral5_scales_of_a_matrix() {
        let mut codes = vec![0x11; 16 * 5];
        codes[16..32].fill(0x80);
        let (_, scales, gain) = chip_matrix(codes, &[127, 140, 121, 113, 110]);
        assert_eq!(gain, 2f32.powi(-7));
        // 2^7, 0, 2^1, 2^-7 (4 x 2^-9), 0
        assert_eq!(scales, [112, 0, 64, 4, 0]);
    }
}
