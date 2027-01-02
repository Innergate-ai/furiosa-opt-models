//! NemoChonk (Mistral 5) Nano on two chips side by side (innergate, 2026-12-31): each chip has every block and 16 users of
//! its own, their recurrent states and their keys and values, and of every expert the chips have half each
//! (`mistral5_layer_pair`). Between the experts neither needs the other. `FURIOSA_PAIR` names the chips.

use super::super::mistral5_layer_pair::{self as shared, PairPromptRoom, PairRoom};
use super::super::mistral5_pair::{Both, Pair, Seat};
use super::super::mistral5_attn_block::{ENTRY, KEY};
use super::super::mistral5_pages::{self as pages, PAGE};
use std::sync::Mutex;
use super::*;

/// The users of both chips.
pub const ALL: usize = 2 * USERS;

/// What a chip does between two blocks of a chunk, both chips the same at the same blocks: a step of the users who decode,
/// whose memory is apart from the prompts', or nothing.
pub(in crate::decoder) type Between<'a> = &'a mut dyn FnMut(&mut Half, &Common) -> io::Result<()>;

/// One chip's part of the model, for its thread.
pub(in crate::decoder) struct Half {
    pub(in crate::decoder) seat: Seat,
    pub(in crate::decoder) stage: Stage,
}

/// What the chips' launches share.
pub(in crate::decoder) struct Common {
    pub(super) between: PairRoom,
    prompts: PairPromptRoom,
    /// Every block's norm of the experts' sums, if it has experts.
    norms: Vec<Option<Both>>,
    /// The same for [`Half::wave`]: by the chip ahead, then by the beat, either chip's own block's.
    waves: [Vec<Option<Both>>; 2],
    /// What a block's state goes through from chip to chip, `[block][from]`.
    mail: Vec<[Mutex<HugeBuf>; 2]>,
}

/// How many blocks the second chip is behind the first when both read one text. Most of the model's attentions are five
/// blocks apart, and the chips wait for each other at the experts: so the longest mixers run at once.
const LAG: usize = 5;

/// The most that a block's state takes: a recurrence's and its tail, or a chunk's entries.
const LETTER: usize = {
    let (recurrence, entries) = (gdp_read::STATE + gdp_read::TAIL, CHUNK * (2 * ENTRY + KEY));
    if recurrence > entries { recurrence } else { entries }
};

/// The block that chip `side` is at in `beat`, if `ahead` leads.
fn at_beat(blocks: usize, ahead: usize, side: usize, beat: usize) -> Option<usize> {
    beat.checked_sub(if side == ahead { 0 } else { LAG }).filter(|&block| block < blocks)
}

/// Where the state of a lone prompt lies in a block after its `rows`, or, of an attention, these rows' entries: a
/// multiple of a page, so that they lie in one piece.
fn letter(block: &Block, reading: &Reading, pages: &Pages, rows: &std::ops::Range<usize>) -> io::Result<Vec<std::ops::Range<usize>>> {
    match &block.mixer {
        Mixer::Gdp(..) => {
            let first = 2 * reading.pair * gdp_read::STATE;
            Ok(vec![first..first + gdp_read::STATE, 0..gdp_read::TAIL])
        }
        Mixer::Attention(..) => {
            if rows.start % PAGE != 0 || rows.len() > PAGE {
                return Err(io::Error::other(format!("rows {rows:?} do not lie in one page")));
            }
            let first = pages::entry(pages.of(reading.group * USERS + 2 * reading.pair), rows.start);
            let of = |size: usize| first * size..(first + rows.len()) * size;
            Ok(vec![of(ENTRY), of(ENTRY), of(KEY)])
        }
    }
}

/// The bytes of `parts`.
fn size(parts: &[std::ops::Range<usize>]) -> usize {
    parts.iter().map(std::ops::Range::len).sum()
}

/// The state of `block`, the `recurrence`th of its kind if it is one, after `rows` to `mail`.
async fn send(
    device: &mut Device,
    block: &Block,
    recurrence: usize,
    reading: &Reading,
    pages: &Pages,
    rows: &std::ops::Range<usize>,
    mail: &Mutex<HugeBuf>,
) -> io::Result<()> {
    let parts = letter(block, reading, pages, rows)?;
    let buffers = match &block.mixer {
        Mixer::Gdp(_, memories) => vec![&memories[reading.group].state, &reading.tails[recurrence]],
        Mixer::Attention(_, cache) => vec![&cache.keys, &cache.values, &cache.index],
    };
    let mut mail = mail.lock().map_err(|_| io::Error::other("the other chip's thread panicked"))?;
    let size = size(&parts);
    fetch(device, buffers.into_iter().zip(parts).collect(), &mut mail[..size]).await
}

/// What [`send`] of the other chip left in `mail`, to this chip's `block`.
async fn receive(
    device: &mut Device,
    block: &mut Block,
    recurrence: usize,
    reading: &mut Reading,
    pages: &Pages,
    rows: &std::ops::Range<usize>,
    mail: &Mutex<HugeBuf>,
) -> io::Result<()> {
    let parts = letter(block, reading, pages, rows)?;
    let buffers = match &mut block.mixer {
        Mixer::Gdp(_, memories) => vec![&mut memories[reading.group].state, &mut reading.tails[recurrence]],
        Mixer::Attention(_, cache) => vec![&mut cache.keys, &mut cache.values, &mut cache.index],
    };
    let mail = mail.lock().map_err(|_| io::Error::other("the other chip's thread panicked"))?;
    let (mut bytes, mut pairs) = (&mail[..size(&parts)], Vec::new());
    for (buffer, part) in buffers.into_iter().zip(parts) {
        let (own, rest) = bytes.split_at(part.len());
        pairs.push((own, buffer.slice_mut(0, part).map_err(other)?));
        bytes = rest;
    }
    device.pdma.to_hbm(pairs).await.map_err(other)
}

/// The model on both chips.
pub struct Twins {
    halves: [Half; 2],
    common: Common,
}

/// What both threads bring back, or why one did not; the other's error only says that its partner ended.
fn joined<T>(first: io::Result<T>, second: std::thread::Result<io::Result<T>>) -> io::Result<[T; 2]> {
    match (first, second.unwrap_or_else(|_| Err(io::Error::other("the second chip's thread panicked")))) {
        (Ok(first), Ok(second)) => Ok([first, second]),
        (Err(error), Ok(_)) | (Ok(_), Err(error)) => Err(error),
        (Err(first), Err(second)) => Err(io::Error::other(format!("{first}; {second}"))),
    }
}

impl Half {
    /// One token of each user of this chip's `group`, as [`Stage::run`], and the best token after it. The other half must
    /// step too.
    pub(in crate::decoder) async fn step(
        &mut self,
        common: &Common,
        group: usize,
        streams: Vec<u8>,
        at: &[usize; USERS],
        times: &mut Times,
        seen: Option<&mut Vec<Vec<u8>>>,
    ) -> io::Result<[usize; USERS]> {
        let positions = self.stage.enter(&mut self.seat.chip, group, streams, at, times).await?;
        self.through(common, group, &positions, None, times, seen).await?;
        self.stage.next(&mut self.seat.chip, at, times).await
    }

    /// The streams that entered, through all blocks: a token of each user of `group`, or with `starts` four tokens of four.
    pub(super) async fn through(
        &mut self,
        common: &Common,
        group: usize,
        positions: &attn::Positions,
        starts: Option<&gdp::Starts>,
        times: &mut Times,
        mut seen: Option<&mut Vec<Vec<u8>>>,
    ) -> io::Result<()> {
        let Self { seat, stage } = self;
        let Stage { blocks, room, .. } = &mut *stage;
        let mut chosen = false;
        for at in 0..blocks.len() {
            let (block, after) = (&mut blocks[at..]).split_first_mut().expect("a block");
            block.mix(&mut seat.chip, room, group, positions, starts, chosen, times).await?;
            chosen = false;
            if let Forward::Moe(moe, _, _, writer) = &block.forward {
                shared::gather(seat, &common.between, times).await?;
                shared::run(seat, moe, &room.moe, &common.between, &room.rows, &room.attention.live, times).await?;
                // The next layer's choice goes with this one's end: the host sorts it while the next mixer runs.
                if let Some(Forward::Moe(next, shortcut, ..)) = after.first().map(|block| &block.forward) {
                    let turn =
                        shared::Turn { keep: &writer.keep, put: &writer.put, next, coef: &shortcut.coef, norm: &shortcut.norm };
                    let (from, to) = (&room.streams.0, &room.streams.1);
                    shared::turn(seat, moe, &room.moe, &common.between, &turn, from, to, times).await?;
                    std::mem::swap(&mut room.streams.0, &mut room.streams.1);
                    chosen = true;
                } else {
                    shared::end(seat, moe, &room.moe, &common.between, &room.result, times).await?;
                    block.add(&mut seat.chip, room, times).await?;
                }
            }
            if let Some(seen) = seen.as_deref_mut() {
                times.finish().await?;
                seen.push(read(&mut seat.chip, &room.streams.0).await?);
            }
        }
        Ok(())
    }

    /// A chunk of this chip's two prompts, as [`Stage::read`], through all blocks; without one it only lends its half of
    /// the experts. The other half must read too, perhaps a chunk of another length. The streams after the blocks, if `wanted`.
    pub(in crate::decoder) async fn read(
        &mut self,
        common: &Common,
        chunk: Option<(&mut Reading, Vec<u8>)>,
        wanted: bool,
        between: Between<'_>,
        times: &mut Times,
    ) -> io::Result<Vec<u8>> {
        let Self { seat, stage } = self;
        let mut own = None;
        if let Some((reading, streams)) = chunk {
            let size = streams.len();
            own = Some((stage.enter_chunk(&mut seat.chip, reading, streams).await?, reading, size));
        }
        let mut at = 0;
        for (number, norm) in common.norms.iter().enumerate() {
            if number > 0 {
                between(self, common)?;
            }
            let Self { seat, stage } = self;
            let Stage { blocks, prompt: Some(prompt), pages, .. } = stage else { unreachable!("made at the load") };
            let block = &mut blocks[number];
            if let Some((chunk, reading, _)) = &mut own {
                // A recurrence takes the next of the prompts' tails.
                let mut tails = reading.tails[at..].iter();
                block.mix_rows(&mut seat.chip, prompt, reading, &mut tails, chunk, pages, times).await?;
                at = reading.tails.len() - tails.len();
            }
            if let (Some(norm), Forward::Moe(moe, ..)) = (norm, &block.forward) {
                let fill = own.as_ref().map_or(&[][..], |own| &own.0.fill[..]);
                let rows = (&prompt.rows, &prompt.result);
                shared::read_rows(seat, [moe, moe], &prompt.moe, &common.prompts, norm, rows, fill, times).await?;
                if !fill.is_empty() {
                    block.add_rows(&mut seat.chip, prompt, fill.len(), times).await?;
                }
            }
        }
        let mut out = Vec::new();
        if let Some((chunk, reading, size)) = own {
            reading.done += reading.rows(chunk.groups);
            if let (true, Some(prompt)) = (wanted, &self.stage.prompt) {
                out = read(&mut self.seat.chip, &prompt.streams.0.alias(..size).map_err(other)?).await?;
            }
        }
        times.finish().await?;
        Ok(out)
    }
}

impl Half {
    /// Two chunks of one lone prompt, one a chip: `ahead` reads the next, the other the one after it, [`LAG`] blocks behind,
    /// from the state that the first leaves in every block. `streams` are this chip's; `counts`: the rows of either chunk,
    /// the first a whole one. Afterwards both chips have all of the prompt's state so far, each in its own `reading`.
    pub(in crate::decoder) async fn wave(
        &mut self,
        common: &Common,
        reading: &mut Reading,
        streams: Vec<u8>,
        ahead: usize,
        counts: [usize; 2],
        wanted: bool,
        between: Between<'_>,
        times: &mut Times,
    ) -> io::Result<Vec<u8>> {
        let Self { seat, stage } = self;
        let (side, size, done) = (seat.side, streams.len(), reading.done_of(0));
        if !reading.lone || counts[0] != CHUNK || size != counts[usize::from(side != ahead)] * STREAMS * HIDDEN * 2 {
            return Err(io::Error::other(format!("{size} bytes of streams for chunks of {counts:?} rows")));
        }
        let parts = [done..done + counts[0], done + counts[0]..done + counts[0] + counts[1]];
        let (own, theirs) = if side == ahead { (&parts[0], &parts[1]) } else { (&parts[1], &parts[0]) };
        reading.done = own.start - reading.starts[0];
        let mut chunk = stage.enter_chunk(&mut seat.chip, reading, streams).await?;
        // Of the other's rows too: a chip gets their entries.
        stage.pages.ensure(reading.group * USERS + 2 * reading.pair, reading.ends[0], parts[1].end)?;
        let blocks = &stage.blocks;
        let count = blocks.len();
        // Every block's number among the recurrences.
        let mut recurrences = Vec::new();
        for block in blocks.iter() {
            let before = recurrences.last().map_or(0, |&(at, is)| at + usize::from(is));
            recurrences.push((before, matches!(block.mixer, Mixer::Gdp(..))));
        }
        for beat in 0..count + LAG {
            if beat > 0 {
                between(self, common)?;
            }
            let Self { seat, stage } = self;
            let Stage { blocks, prompt: Some(prompt), pages, .. } = stage else { unreachable!("made at the load") };
            let at = [0, 1].map(|side| at_beat(count, ahead, side, beat));
            if let Some(at) = at[side] {
                let (block, recurrence) = (&mut blocks[at], recurrences[at].0);
                if side != ahead {
                    seat.arrives(at)?;
                    receive(&mut seat.chip, block, recurrence, reading, pages, theirs, &common.mail[at][ahead]).await?;
                }
                let mut tails = reading.tails[recurrence..].iter();
                block.mix_rows(&mut seat.chip, prompt, reading, &mut tails, &mut chunk, pages, times).await?;
                times.finish().await?;
                let started = Instant::now();
                send(&mut seat.chip, block, recurrence, reading, pages, own, &common.mail[at][side]).await?;
                seat.post(at)?;
                times.push(("state to the other chip", started.elapsed().as_secs_f64() * 1e6));
            }
            let moe = |at: Option<usize>| match at.map(|at| &blocks[at].forward) {
                Some(Forward::Moe(moe, ..)) => Some(&**moe),
                _ => None,
            };
            let both = [moe(at[0]), moe(at[1])];
            let (Some(norm), Some(any)) = (&common.waves[ahead][beat], both[0].or(both[1])) else { continue };
            let fill = if both[side].is_some() { &chunk.fill[..] } else { &[] };
            let (moes, rows) = (both.map(|moe| moe.unwrap_or(any)), (&prompt.rows, &prompt.result));
            shared::read_rows(seat, moes, &prompt.moe, &common.prompts, norm, rows, fill, times).await?;
            if let Some(at) = at[side].filter(|_| !fill.is_empty()) {
                blocks[at].add_rows(&mut seat.chip, prompt, fill.len(), times).await?;
            }
        }
        let Self { seat, stage } = self;
        let Stage { blocks, prompt: Some(prompt), pages, .. } = stage else { unreachable!("made at the load") };
        let mut out = Vec::new();
        if wanted {
            out = read(&mut seat.chip, &prompt.streams.0.alias(..size).map_err(other)?).await?;
        }
        times.finish().await?;
        if side == ahead {
            for (at, block) in blocks.iter_mut().enumerate() {
                seat.arrives(at)?;
                receive(&mut seat.chip, block, recurrences[at].0, reading, pages, theirs, &common.mail[at][1 - ahead]).await?;
            }
        }
        reading.done = parts[1].end - reading.starts[0];
        Ok(out)
    }
}

/// The recurrences' states that chip `sender` left for the other in its last chunk of a wave, as [`Stage::save`] gives them:
/// they are on the host already.
pub(in crate::decoder) fn mailed(half: &Half, common: &Common, sender: usize) -> io::Result<Vec<u8>> {
    let (mut states, mut tails) = (Vec::new(), Vec::new());
    for (at, block) in half.stage.blocks.iter().enumerate() {
        if let Mixer::Gdp(..) = block.mixer {
            let mail = common.mail[at][sender].lock().map_err(|_| io::Error::other("the other chip's thread panicked"))?;
            let (state, tail) = mail[..gdp_read::STATE + gdp_read::TAIL].split_at(gdp_read::STATE);
            states.extend_from_slice(state);
            tails.extend(gdp_read::one_tail(tail, 0));
        }
    }
    states.append(&mut tails);
    Ok(states)
}

impl Twins {
    /// The model on the two chips of `device`, with room for `pages` pages of keys and values a chip.
    pub fn load(device: &Device, checkpoint: &Checkpoint, pages: usize) -> io::Result<Self> {
        Self::load_on(Pair::open(device)?, checkpoint, pages)
    }

    /// [`Twins::load`] on chips that are open.
    pub(in crate::decoder) fn load_on(mut pair: Pair, checkpoint: &Checkpoint, pages: usize) -> io::Result<Self> {
        let blocks = shapes(&checkpoint.pattern)?.len();
        let half = |chip: &mut Device, side: usize| {
            let parts = side * PARTS / 2..(side + 1) * PARTS / 2;
            block_on(async {
                let mut stage = Stage::load_parts(chip, checkpoint, 0..blocks, pages, parts).await?;
                stage.prompt = Some(PromptRoom::new(chip).await?);
                Ok(stage)
            })
        };
        let [one, two] = &mut pair.chips;
        let (first, second) = std::thread::scope(|scope| {
            let second = scope.spawn(|| half(two, 1));
            (half(one, 0), second.join())
        });
        let mut stages = joined(first, second)?;
        let [one, two] = &mut stages;
        let between = block_on(PairRoom::new(&mut pair, [&mut one.room.moe, &mut two.room.moe]))?;
        let [Some(one), Some(two)] = stages.each_mut().map(|stage| stage.prompt.as_mut()) else { unreachable!() };
        let prompts = PairPromptRoom::new(&mut pair, [&mut one.moe, &mut two.moe])?;
        let mut norms = Vec::new();
        for (one, two) in stages[0].blocks.iter().zip(&stages[1].blocks) {
            norms.push(match (&one.forward, &two.forward) {
                (Forward::Moe(one, ..), Forward::Moe(two, ..)) => Some(block_on(shared::shared_norm(&mut pair, [one, two]))?),
                _ => None,
            });
        }
        let mut waves = [Vec::new(), Vec::new()];
        for (ahead, waves) in waves.iter_mut().enumerate() {
            for beat in 0..blocks + LAG {
                let moe = |side: usize| match at_beat(blocks, ahead, side, beat).map(|at| &stages[side].blocks[at].forward) {
                    Some(Forward::Moe(moe, ..)) => Some(&**moe),
                    _ => None,
                };
                // A chip without rows there norms nothing that anybody reads: any block's.
                let spare = |side: usize| stages[side].blocks.iter().find_map(|block| match &block.forward {
                    Forward::Moe(moe, ..) => Some(&**moe),
                    _ => None,
                });
                waves.push(match [moe(0), moe(1)] {
                    [None, None] => None,
                    moes => {
                        let of = |side: usize| moes[side].or(spare(side)).ok_or_else(|| io::Error::other("no experts"));
                        Some(block_on(shared::shared_norm(&mut pair, [of(0)?, of(1)?]))?)
                    }
                });
            }
        }
        let mail = (0..blocks).map(|_| std::array::from_fn(|_| Mutex::new(HugeBuf::new(LETTER)))).collect();
        let ([seat1, seat2], [stage1, stage2]) = (pair.seats(), stages);
        let halves = [Half { seat: seat1, stage: stage1 }, Half { seat: seat2, stage: stage2 }];
        Ok(Self { halves, common: Common { between, prompts, norms, waves, mail } })
    }

    /// The draft layer too, on both chips, for `count` guesses a step.
    pub(in crate::decoder) fn load_draft(&mut self, checkpoint: &Checkpoint, count: usize) -> io::Result<()> {
        let load = |half: &mut Half| {
            let parts = half.seat.side * PARTS / 2..(half.seat.side + 1) * PARTS / 2;
            let chip = &mut half.seat.chip;
            let mut draft = block_on(draft::Draft::load(chip, checkpoint, parts))?;
            draft.count = count;
            half.stage.draft = Some(draft);
            for block in &mut half.stage.blocks {
                if let Mixer::Gdp(weights, memories) = &mut block.mixer {
                    weights.pools = Some(block_on(gdp::Pools::new(chip, &mut memories[0]))?);
                }
            }
            Ok(())
        };
        let [one, two] = &mut self.halves;
        std::thread::scope(|scope| {
            let second = scope.spawn(|| load(two));
            joined(load(one), second.join())
        })?;
        Ok(())
    }

    /// [`Half::guess`] of both, a thread each, for the tokens of every row.
    pub(super) fn guess(
        &mut self,
        checkpoint: &Checkpoint,
        tokens: [[usize; USERS]; 2],
        at: [&[usize; USERS]; 2],
        page: [&[u32; USERS]; 2],
        times: &mut [Times; 2],
    ) -> io::Result<[[usize; USERS]; 2]> {
        // Of the three streams' rows the first.
        let rows = |tokens: &[usize]| -> io::Result<Vec<u8>> {
            Ok(embed(checkpoint, tokens)?.chunks_exact(HIDDEN * 2).step_by(STREAMS).flatten().copied().collect())
        };
        let (rows1, rows2) = (rows(&tokens[0])?, rows(&tokens[1])?);
        let ([one, two], common, [times1, times2]) = (&mut self.halves, &self.common, times);
        std::thread::scope(|scope| {
            let second = scope.spawn(|| block_on(two.guess(common, &rows2, at[1], page[1], times2)));
            joined(block_on(one.guess(common, &rows1, at[0], page[0], times1)), second.join())
        })
    }

    /// [`Half::leap`] of both, a thread each.
    pub(super) fn leap(&mut self, embed: draft::Embed<'_>, fed: [&[draft::Fed]; 2], times: &mut [Times; 2]) -> io::Result<[Vec<draft::Gained>; 2]> {
        let ([one, two], common, [times1, times2]) = (&mut self.halves, &self.common, times);
        std::thread::scope(|scope| {
            let second = scope.spawn(|| block_on(two.leap(common, embed, fed[1], |_| false, times2)));
            joined(block_on(one.leap(common, embed, fed[0], |_| false, times1)), second.join())
        })
    }

    /// The rows that the head read last, 16 a chip.
    pub(super) fn head_rows(&mut self) -> io::Result<[Vec<u8>; 2]> {
        let mut out = [Vec::new(), Vec::new()];
        for (half, out) in self.halves.iter_mut().zip(&mut out) {
            let head = half.stage.head.as_ref().ok_or_else(|| io::Error::other("no head"))?;
            *out = block_on(read(&mut half.seat.chip, &head.rows.alias(..ROWS16).map_err(other)?))?;
        }
        Ok(out)
    }

    /// The rows and the best tokens of the last step with guesses, if it was to keep them.
    pub(super) fn seen_rows(&mut self) -> io::Result<[(Vec<u8>, [usize; USERS]); 2]> {
        let of = |half: &Half| half.stage.draft.as_ref().and_then(|draft| draft.seen.clone()).ok_or_else(|| io::Error::other("nothing seen"));
        Ok([of(&self.halves[0])?, of(&self.halves[1])?])
    }

    /// Lets every step with guesses keep its rows for [`Twins::seen_rows`].
    pub(super) fn keep_rows(&mut self) {
        self.halves.iter_mut().filter_map(|half| half.stage.draft.as_mut()).for_each(|draft| draft.seen = Some(Default::default()));
    }

    /// Whether steps with guesses make no new ones.
    pub(super) fn keep_quiet(&mut self, quiet: bool) {
        self.halves.iter_mut().filter_map(|half| half.stage.draft.as_mut()).for_each(|draft| draft.quiet = quiet);
    }

    /// Lets steps with guesses keep the streams after every block, and gives those of the last.
    pub(super) fn keep_blocks(&mut self) {
        self.halves.iter_mut().filter_map(|half| half.stage.draft.as_mut()).for_each(|draft| draft.blocks = Some(Vec::new()));
    }

    pub(super) fn seen_blocks(&mut self) -> io::Result<[Vec<Vec<u8>>; 2]> {
        let of = |half: &mut Half| half.stage.draft.as_mut().and_then(|draft| draft.blocks.take()).ok_or_else(|| io::Error::other("nothing seen"));
        let [one, two] = &mut self.halves;
        Ok([of(one)?, of(two)?])
    }

    /// [`Half::rise`] of both.
    pub(super) fn rise(&mut self, times: &mut [Times; 2]) -> io::Result<()> {
        self.halves.iter_mut().zip(times).try_for_each(|(half, times)| block_on(half.rise(times)))
    }

    /// Each chip's part, for its own thread.
    pub(in crate::decoder) fn split(self) -> ([Half; 2], Common) {
        (self.halves, self.common)
    }

    /// Forgets every user.
    pub async fn reset(&mut self) -> io::Result<()> {
        for Half { seat, stage } in &mut self.halves {
            stage.reset(&mut seat.chip).await?;
        }
        Ok(())
    }

    /// [`Half::step`] of both, a thread each.
    pub(super) fn step(
        &mut self,
        group: usize,
        streams: [Vec<u8>; 2],
        at: [&[usize; USERS]; 2],
        times: &mut [Times; 2],
        seen: Option<&mut [Vec<Vec<u8>>; 2]>,
    ) -> io::Result<[[usize; USERS]; 2]> {
        let ([one, two], common, [streams1, streams2], [times1, times2]) = (&mut self.halves, &self.common, streams, times);
        let [seen1, seen2] = seen.map_or([None, None], |seen| seen.each_mut().map(Some));
        std::thread::scope(|scope| {
            let second = scope.spawn(|| block_on(two.step(common, group, streams2, at[1], times2, seen2)));
            joined(block_on(one.step(common, group, streams1, at[0], times1, seen1)), second.join())
        })
    }

    /// [`Half::read`] of both, a thread each.
    pub(super) fn read(
        &mut self,
        chunks: [Option<(&mut Reading, Vec<u8>)>; 2],
        between: [&mut Stepping; 2],
        times: &mut [Times; 2],
    ) -> io::Result<[Vec<u8>; 2]> {
        let [between1, between2] = between;
        let ([one, two], common, [chunk1, chunk2], [times1, times2]) = (&mut self.halves, &self.common, chunks, times);
        std::thread::scope(|scope| {
            let second = scope.spawn(|| block_on(two.read(common, chunk2, true, &mut |half, common| between2.between(half, common), times2)));
            joined(block_on(one.read(common, chunk1, true, &mut |half, common| between1.between(half, common), times1)), second.join())
        })
    }

    /// [`Half::wave`] of both, a thread each: the streams of the first chunk, for the chip `ahead`, and of the second.
    pub(super) fn wave(
        &mut self,
        readings: &mut [Reading; 2],
        chunks: [Vec<u8>; 2],
        ahead: usize,
        between: [&mut Stepping; 2],
        times: &mut [Times; 2],
    ) -> io::Result<[Vec<u8>; 2]> {
        let counts = chunks.each_ref().map(|chunk| chunk.len() / (STREAMS * HIDDEN * 2));
        let ([one, two], common, [mut chunk1, mut chunk2]) = (&mut self.halves, &self.common, chunks);
        let ([reading1, reading2], [times1, times2], [between1, between2]) = (readings, times, between);
        if ahead == 1 {
            std::mem::swap(&mut chunk1, &mut chunk2);
        }
        std::thread::scope(|scope| {
            let second = scope.spawn(|| block_on(two.wave(common, reading2, chunk2, ahead, counts, true, &mut |half, common| between2.between(half, common), times2)));
            joined(block_on(one.wave(common, reading1, chunk1, ahead, counts, true, &mut |half, common| between1.between(half, common), times1)), second.join())
        })
    }

    /// Begins the prompts of users `2 pair` and `2 pair + 1` of the chip `side`'s `group`, as [`Stage::begin`].
    async fn begin(&mut self, side: usize, group: usize, pair: usize, fill: Filling) -> io::Result<Reading> {
        let Half { seat, stage } = &mut self.halves[side];
        stage.begin(&mut seat.chip, group, pair, fill).await
    }

    async fn end(&mut self, side: usize, reading: Reading) -> io::Result<()> {
        let Half { seat, stage } = &mut self.halves[side];
        stage.end(&mut seat.chip, reading).await
    }
}

/// For a check: the steps of a chip's 16 users that run in the middle of chunks, one every so many blocks.
#[derive(Default)]
pub(super) struct Stepping {
    /// The steps' streams; none, no steps.
    streams: Vec<Vec<u8>>,
    /// Blocks so far, and what the steps said.
    blocks: usize,
    said: Vec<[usize; USERS]>,
}

impl Stepping {
    const EVERY: usize = 4;

    fn step(&mut self, half: &mut Half, common: &Common) -> io::Result<()> {
        let at = self.said.len();
        let Some(streams) = self.streams.get(at) else { return Ok(()) };
        self.said.push(block_on(half.step(common, 0, streams.clone(), &[at; USERS], &mut Times::queued(), None))?);
        Ok(())
    }

    fn between(&mut self, half: &mut Half, common: &Common) -> io::Result<()> {
        self.blocks += 1;
        if self.blocks % Self::EVERY == 0 { self.step(half, common) } else { Ok(()) }
    }
}

fn timers(queue: bool) -> [Times; 2] {
    std::array::from_fn(|_| if queue { Times::queued() } else { Times::new() })
}

/// What the two threads' spans add up to, by kind.
pub(super) fn kinds(report: &mut Vec<(String, f64)>, what: &str, times: [Times; 2]) {
    for (side, times) in times.into_iter().enumerate() {
        let (count, us) = times.submitted;
        report.push((format!("{what} us, chip {side}: {count} launches' submissions"), us));
        let mut kinds: Vec<(&str, f64, usize)> = Vec::new();
        for (name, time) in times.spans {
            match kinds.iter_mut().find(|kind| kind.0 == name) {
                Some(kind) => (kind.1, kind.2) = (kind.1 + time, kind.2 + 1),
                None => kinds.push((name, time, 1)),
            }
        }
        report.extend(kinds.into_iter().map(|(name, time, count)| (format!("{what} us, chip {side}: {count} x {name}"), time)));
    }
}

/// Two prompts a chip of 256 tokens, the case's texts end to end, the second chip's the other way round: read in one chunk
/// against the decode step a token at a time, then by one chip alone, which must say the same bits, then in chunks of
/// different lengths; and what 2 x 2,048 rows take.
pub async fn check_read(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const LENGTH: usize = 2 * gdp_read::TOKENS;
    const NEW: usize = 24;
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let (checkpoint, case) = (Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?, PathBuf::from(need("NEMO_TEXT")?));
    let mut twins = Twins::load(device, &checkpoint, CHECK_PAGES)?;
    let (prompts, wanted) = (lists(&case, "prompts")?, lists(&case, "next")?);
    let all: Vec<usize> = prompts.iter().zip(&wanted).flat_map(|(prompt, next)| prompt.iter().chain(next)).copied().collect();
    let texts = [&all[..LENGTH], &all[LENGTH..2 * LENGTH]];
    let row = STREAMS * HIDDEN * 2;
    let mut report = Vec::new();

    // The step's: user `u` of chip `side` has text `(u + side) % 2`; the first two count.
    let mut slow = [Vec::new(), Vec::new()];
    let mut said = [Vec::new(), Vec::new()];
    let mut next = [[0; USERS]; 2];
    for step in 0..LENGTH + NEW - 1 {
        let mut streams = [Vec::new(), Vec::new()];
        for (side, streams) in streams.iter_mut().enumerate() {
            let tokens: [usize; USERS] = std::array::from_fn(|u| texts[(u + side) % 2].get(step).copied().unwrap_or(next[side][u]));
            *streams = embed(&checkpoint, &tokens)?;
        }
        next = twins.step(0, streams, [&[step; USERS]; 2], &mut timers(true), None)?;
        if step < LENGTH {
            let streams = read(&mut twins.halves[0].seat.chip, &twins.halves[0].stage.room.streams.0).await?;
            slow.iter_mut().zip(streams.chunks_exact(row)).for_each(|(slow, row)| slow.extend_from_slice(row));
        }
        if step + 1 >= LENGTH {
            (0..2).for_each(|text| said[text].push(next[0][text]));
        }
    }

    // `rows` rows of a chip's two prompts, their texts over and over; for the speed all the case's tokens, from another
    // place a prompt.
    let real = speed_tokens()?;
    let chunk = |side: usize, rows: usize, speed: bool| -> io::Result<Vec<u8>> {
        let tokens: Vec<usize> = (0..rows)
            .map(|at| {
                let (prompt, at) = (at / gdp_read::TOKENS % 2, at / WIDE * gdp_read::TOKENS + at % gdp_read::TOKENS);
                if let (true, Some(real)) = (speed, &real) {
                    real[(side * 2 + prompt) * (CHUNK / 2) + at]
                } else if speed {
                    all[((side * 2 + prompt) * all.len() / 4 + at) % all.len()]
                } else {
                    texts[(prompt + side) % 2][at % LENGTH]
                }
            })
            .collect();
        embed(&checkpoint, &tokens)
    };
    let mut first = Vec::new();
    // Which chips read, how many rows, and whether the launches are queued.
    let rounds = [([CHUNK, CHUNK], false), ([CHUNK, CHUNK], true), ([CHUNK, CHUNK], true), ([512, 512], true), ([512, 0], true), ([0, 512], true), ([512, 1280], true)];
    for (round, (rows, queue)) in rounds.into_iter().enumerate() {
        twins.reset().await?;
        let mut readings = [twins.begin(0, 0, 0, Filling::default()).await?, twins.begin(1, 0, 0, Filling::default()).await?];
        let mut times = timers(queue);
        let speed = rows == [CHUNK; 2];
        let [one, two] = &mut readings;
        let first_chunk = if rows[0] > 0 { Some((one, chunk(0, rows[0], speed)?)) } else { None };
        let second_chunk = if rows[1] > 0 { Some((two, chunk(1, rows[1], speed)?)) } else { None };
        let started = Instant::now();
        let streams = twins.read([first_chunk, second_chunk], [&mut Stepping::default(), &mut Stepping::default()], &mut times)?;
        let seconds = started.elapsed().as_secs_f64();
        for (side, reading) in readings.into_iter().enumerate() {
            twins.end(side, reading).await?;
        }
        if rows == [CHUNK; 2] {
            report.push((format!("readpair {} rows, queued {queue}: ms", 2 * CHUNK), seconds * 1e3));
            report.push((format!("readpair {} rows, queued {queue}: tokens/s", 2 * CHUNK), (2 * CHUNK) as f64 / seconds));
            kinds(&mut report, &format!("readpair queued {queue},"), times);
            continue;
        }
        // [group, prompt, token, row]: a text's rows.
        let text = |side: usize, text: usize| -> Vec<u8> {
            let groups = streams[side].chunks_exact(gdp_read::TOKENS * row).enumerate();
            groups.filter(|(at, _)| (at + side) % 2 == text).flat_map(|(_, rows)| rows).copied().take(LENGTH * row).collect()
        };
        if first.is_empty() {
            for side in 0..2 {
                for which in 0..2 {
                    let fast = text(side, which);
                    let mut errors: Vec<f64> = fast.chunks_exact(row).zip(slow[which].chunks_exact(row)).map(|(g, w)| error(g, w)).collect();
                    let tail = errors[LENGTH - 16..].iter().copied().fold(0f64, f64::max);
                    errors.sort_by(f64::total_cmp);
                    report.push((format!("readpair chip {side}, text {which}: the median token's rms error over rms"), errors[LENGTH / 2]));
                    report.push((format!("readpair chip {side}, text {which}: the worst of the last 16"), tail));
                    report.push((format!("readpair chip {side}, text {which}: control, the other text"), error(&fast, &slow[1 - which])));
                }
            }
            first = vec![text(0, 0), text(0, 1), text(1, 0), text(1, 1)];
            // Decoding goes on from the prompts: the last token's rows to the heads.
            let mut next = [[0; USERS]; 2];
            for side in 0..2 {
                let mut last = vec![0u8; USERS * row];
                for (user, last) in last.chunks_exact_mut(row).enumerate() {
                    last.copy_from_slice(&first[side * 2 + (user + side) % 2][(LENGTH - 1) * row..]);
                }
                let Half { seat, stage } = &mut twins.halves[side];
                stage.room.streams.0 = upload(&mut seat.chip, last).await?;
                next[side] = stage.best(&mut seat.chip, &mut Times::new()).await?;
            }
            let mut new = vec![next];
            for step in LENGTH..LENGTH + NEW - 1 {
                // The other users know nothing and follow the first two, which nobody reads.
                let streams = [0, 1].map(|side: usize| embed(&checkpoint, &std::array::from_fn::<_, USERS, _>(|u| next[side][u % 2])));
                let [one, two] = streams;
                next = twins.step(0, [one?, two?], [&[step; USERS]; 2], &mut timers(true), None)?;
                new.push(next);
            }
            for side in 0..2 {
                for user in 0..2 {
                    let which = (user + side) % 2;
                    let same = new.iter().zip(&said[which]).take_while(|(new, said)| new[side][user] == **said).count();
                    report.push((format!("readpair chip {side}, text {which}: equal new tokens until the first other, of {NEW}"), same as f64));
                }
            }
            continue;
        }
        for side in (0..2).filter(|&side| rows[side] > 0) {
            for which in 0..2 {
                let differ = text(side, which).chunks_exact(2).zip(first[side * 2 + which].chunks_exact(2)).filter(|(a, b)| a != b).count();
                report.push((format!("readpair round {round}, rows {rows:?}, chip {side}, text {which}: values other than with both, of {}", LENGTH * row / 2), differ as f64));
            }
        }
    }
    Ok(report)
}

/// The tokens of a check's text: not a whole number of groups, `NEMO_CHECK_PAGES` pages or 4. From 5 pages on
/// attention chooses its entries, and beyond 16 the search for the cut-offs starts where that of the rows before ended.
fn check_length() -> io::Result<usize> {
    let pages: usize = std::env::var("NEMO_CHECK_PAGES").map_or(Ok(4), |pages| pages.parse()).map_err(io::Error::other)?;
    Ok(pages * PAGE - 700)
}

/// A real text of more than 2,048 tokens as a lone prompt, which has both places of its chunks, against the same text in
/// both places as two prompts, and read by both chips in turns: every token's streams, what the decode step says after
/// either, and what a chunk takes.
pub async fn check_lone(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    /// Not a whole number of groups.
    let length = check_length()?;
    const NEW: usize = 32;
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let checkpoint = Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?;
    let all = speed_tokens()?.ok_or_else(|| io::Error::other("NEMO_SPEED is not set"))?;
    let all: Vec<usize> = all.iter().cycle().take(length + 1).copied().collect();
    let (text, last) = (&all[..length], all[length]);
    let mut twins = Twins::load(device, &checkpoint, CHECK_PAGES)?;
    let row = STREAMS * HIDDEN * 2;
    let mut report = Vec::new();
    // The rows, and the new tokens, of each: who leads if both chips read, on which chip it goes on, the second prompt.
    let mut made: Vec<(Vec<u8>, Vec<usize>)> = Vec::new();
    let cases = [
        ("two on chip 0", None, 0, text),
        ("lone on chip 0", None, 0, &[][..]),
        ("lone on chip 1", None, 1, &[][..]),
        ("both, chip 0 ahead", Some(0), 0, &[][..]),
        ("both, chip 1 ahead", Some(1), 0, &[][..]),
        ("both, chip 0 ahead, then chip 1", Some(0), 1, &[][..]),
    ];
    for (name, ahead, side, second) in cases {
        twins.reset().await?;
        let (chunks, fill) = embed_prompts(&checkpoint, [text, second], CHUNK / WIDE)?;
        let mut readings = [twins.begin(0, 0, 0, fill).await?, twins.begin(1, 0, 0, fill).await?];
        let mut rows = Vec::new();
        // Of two, the first: 128 of every 256 rows.
        let step = if fill.lone { 1 } else { 2 };
        let mut keep = |streams: &[u8]| streams.chunks_exact(gdp_read::TOKENS * row).step_by(step).for_each(|part| rows.extend_from_slice(part));
        let mut chunks = chunks.into_iter().enumerate();
        while let Some((at, chunk)) = chunks.next() {
            let mut count = chunk.len() / row / step;
            let mut times = timers(true);
            let started = Instant::now();
            if let Some(ahead) = ahead {
                let (_, after) = chunks.next().ok_or_else(|| io::Error::other("an odd chunk"))?;
                count += after.len() / row;
                let streams = twins.wave(&mut readings, [chunk, after], ahead, [&mut Stepping::default(), &mut Stepping::default()], &mut times)?;
                keep(&streams[ahead]);
                keep(&streams[1 - ahead]);
            } else {
                let mut own = [None, None];
                own[side] = Some((&mut readings[side], chunk));
                keep(&twins.read(own, [&mut Stepping::default(), &mut Stepping::default()], &mut times)?[side]);
            }
            let took = started.elapsed();
            report.push((format!("lone: {name}, from chunk {at}: ms"), took.as_secs_f64() * 1e3));
            report.push((format!("lone: {name}, from chunk {at}: tokens/s of the text"), count as f64 / took.as_secs_f64()));
            if at == 2 {
                kinds(&mut report, &format!("lone: {name}, from chunk 2,"), times);
            }
        }
        for (side, reading) in readings.into_iter().enumerate() {
            twins.end(side, reading).await?;
        }
        rows.truncate(length * row);
        let (mut said, mut token) = (Vec::new(), last);
        for step in 0..NEW {
            let own = |of: usize, user: usize, value: usize| if (of, user) == (side, 0) { value } else { 0 };
            let streams = [0, 1].map(|of| embed(&checkpoint, &std::array::from_fn::<_, USERS, _>(|user| own(of, user, token))));
            let at: [[usize; USERS]; 2] = std::array::from_fn(|of| std::array::from_fn(|user| own(of, user, length + step)));
            let [one, two] = streams;
            token = twins.step(0, [one?, two?], [&at[0], &at[1]], &mut timers(true), None)?[side][0];
            said.push(token);
        }
        made.push((rows, said));
    }
    for (name, one, two) in [("lone against two", 1, 0), ("chip 1 against chip 0", 2, 1), ("both against one", 3, 1), ("chip 1 ahead against chip 0", 4, 3), ("going on on chip 1", 5, 3)] {
        let ((got, new), (want, own)) = (&made[one], &made[two]);
        let mut errors: Vec<f64> = got.chunks_exact(row).zip(want.chunks_exact(row)).map(|(g, w)| error(g, w)).collect();
        let first = errors.iter().position(|&error| error > 0.0).unwrap_or(length);
        report.push((format!("lone: {name}: tokens with the same bits before the first other, of {length}"), first as f64));
        let tail = errors[length - 16..].iter().copied().fold(0f64, f64::max);
        errors.sort_by(f64::total_cmp);
        report.push((format!("lone: {name}: the median token's rms error over rms"), errors[length / 2]));
        report.push((format!("lone: {name}: the 99th of 100"), errors[length * 99 / 100]));
        report.push((format!("lone: {name}: the worst of the last 16"), tail));
        report.push((format!("lone: {name}: control, the token after"), error(&got[row..], &want[..want.len() - row])));
        let same = new.iter().zip(own).take_while(|(a, b)| a == b).count();
        report.push((format!("lone: {name}: equal new tokens until the first other, of {NEW}"), same as f64));
    }
    Ok(report)
}

/// A text read from its start, its state saved and its pages kept after every page, against the same text from each of
/// these on, by a user in another place: the bits of every row, and what the decode step says. Also from what a prompt
/// of two leaves, and the time that saving and going on take. And the text with another behind its end, where its filling
/// is otherwise: nothing may see it, neither the text nor the steps after it.
pub async fn check_resume(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let length = check_length()?;
    const NEW: usize = 32;
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let checkpoint = Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?;
    let all = speed_tokens()?.ok_or_else(|| io::Error::other("NEMO_SPEED is not set"))?;
    let all: Vec<usize> = all.iter().cycle().take(length + 1).copied().collect();
    let (text, last) = (&all[..length], all[length]);
    let backwards: Vec<usize> = text.iter().rev().copied().collect();
    let hashes = pages::texts(text);
    let mut twins = Twins::load(device, &checkpoint, CHECK_PAGES)?;
    let row = STREAMS * HIDDEN * 2;
    let mut report = Vec::new();
    // By the page after which it was saved: of the lone text, then of the second of two.
    let mut saved: [std::collections::HashMap<usize, Vec<u8>>; 2] = Default::default();
    // In the middle of a chunk and of a page; where the text ends, to 256 tokens.
    const MARK: usize = 2 * PAGE + 3 * WIDE;
    let ending = (length - 1) / WIDE * WIDE;
    let block = |of: usize, rows: usize| (if rows % PAGE == 0 { rows / PAGE - 1 } else { 1000 + rows / WIDE } + 10_000 * of) as u32;
    let mut made: Vec<(Vec<u8>, Vec<usize>)> = Vec::new();
    // Name; the place of the prompt among two; the pair of places; whose state it goes on from, after how many rows.
    let cases = [
        ("whole", 0, 0, None),
        ("second of two", 1, 0, None),
        ("after 1 page", 0, 1, Some((0, PAGE))),
        ("after 3 pages", 0, 2, Some((0, 3 * PAGE))),
        ("after 2 pages of the second of two", 0, 1, Some((1, 2 * PAGE))),
        ("after all whole pages", 0, 1, Some((0, length / PAGE * PAGE))),
        ("in the middle of a page", 0, 2, Some((0, MARK))),
        ("in a page of the second of two", 0, 1, Some((1, MARK))),
        ("where the text ended", 0, 3, Some((0, ending))),
        ("whole, a text behind it", 0, 0, None),
        ("second of two, a text behind it", 1, 0, None),
    ];
    // The text, and the other one, with tokens behind that are not theirs.
    let longer = |text: &[usize]| -> Vec<usize> { text.iter().chain(&all[1000..1000 + 2 * WIDE]).copied().collect() };
    let (text_on, backwards_on) = (longer(text), longer(&backwards));
    for (name, which, pair, from) in cases {
        twins.reset().await?;
        let prompts = if which == 0 { [text, &[][..]] } else { [&backwards[..], text] };
        let fill = filling(prompts.map(<[usize]>::len));
        let mut reading = twins.begin(0, 0, pair, fill).await?;
        let place = 2 * pair + which;
        // Going on, the state after a page that ends in the middle of a chunk: the same as before.
        reading.marks = if from.is_none() { vec![(which, MARK), (which, ending)] } else { vec![(which, 3 * PAGE)] };
        if let Some((of, rows)) = from {
            let mut blocks: Vec<u32> = (1..=rows / PAGE).map(|count| block(of, count * PAGE)).collect();
            let mut hashes = hashes[..blocks.len()].to_vec();
            if rows % PAGE != 0 {
                blocks.push(block(of, rows));
                hashes.push(rows as u64);
            }
            let count = blocks.len();
            let Half { seat, stage } = &mut twins.halves[0];
            report.push((format!("resume: {name}: pages found, of {count}"), stage.pages.found(&blocks, &hashes) as f64));
            let started = Instant::now();
            stage.resume(&mut seat.chip, &mut reading, which, rows, &saved[of][&rows], &blocks).await?;
            report.push((format!("resume: {name}: ms to go on"), started.elapsed().as_secs_f64() * 1e3));
        }
        let mut rows = Vec::new();
        while reading.done_of(which) < fill.rows {
            let behind = if which == 0 { [&text_on[..], &[][..]] } else { [&backwards_on[..], &text_on[..]] };
            let shown = if name.ends_with("behind it") { behind } else { prompts };
            let mut streams = embed_chunk(&checkpoint, shown, reading.done_of(which), CHUNK / WIDE)?;
            streams.truncate((fill.rows - reading.done_of(which)) * if fill.lone { 1 } else { 2 } * row);
            let own = [Some((&mut reading, streams)), None];
            let out = &twins.read(own, [&mut Stepping::default(), &mut Stepping::default()], &mut timers(true))?[0];
            let step = if fill.lone { 1 } else { 2 };
            out.chunks_exact(gdp_read::TOKENS * row).skip(which).step_by(step).for_each(|part| rows.extend_from_slice(part));
            if from.is_none() && reading.done % PAGE == 0 && reading.done <= length {
                let Half { seat, stage } = &mut twins.halves[0];
                let (at, started) = (reading.done / PAGE - 1, Instant::now());
                saved[which].insert(reading.done, stage.save(&mut seat.chip, &reading, which).await?);
                report.push((format!("resume: {name}: ms to save after page {at}"), started.elapsed().as_secs_f64() * 1e3));
                stage.pages.keep(place, at, block(which, reading.done), hashes[at]);
            }
            for rows in [MARK, ending, 3 * PAGE] {
                let Some(state) = reading.marked(which, rows) else { continue };
                if let Some((of, _)) = from {
                    let differ = state.iter().zip(&saved[of][&rows]).filter(|(a, b)| a != b).count();
                    report.push((format!("resume: {name}: bytes of the state after 3 pages other than before, of {}", state.len()), differ as f64));
                } else {
                    saved[which].insert(rows, state);
                    twins.halves[0].stage.pages.keep(place, rows / PAGE, block(which, rows), rows as u64);
                }
            }
        }
        twins.end(0, reading).await?;
        rows.truncate((length - from.map_or(0, |(_, rows)| rows)) * row);
        let (mut said, mut token) = (Vec::new(), last);
        for step in 0..NEW {
            let own = |of: usize, user: usize, value: usize| if (of, user) == (0, place) { value } else { 0 };
            let streams = [0, 1].map(|of| embed(&checkpoint, &std::array::from_fn::<_, USERS, _>(|user| own(of, user, token))));
            let at: [[usize; USERS]; 2] = std::array::from_fn(|of| std::array::from_fn(|user| own(of, user, length + step)));
            let [one, two] = streams;
            token = twins.step(0, [one?, two?], [&at[0], &at[1]], &mut timers(true), None)?[0][place];
            said.push(token);
        }
        made.push((rows, said));
    }
    for (at, (name, _, _, from)) in cases.iter().enumerate().skip(1) {
        // The second of two against the lone text: what other company alone changes.
        let of = if at == 1 { 0 } else { from.map_or(cases[at].1, |(of, _)| of) };
        let (got, new) = &made[at];
        let (want, own) = (&made[of].0[made[of].0.len() - got.len()..], &made[of].1);
        let differ = got.chunks_exact(2).zip(want.chunks_exact(2)).filter(|(a, b)| a != b).count();
        report.push((format!("resume: {name}: values other than without, of {}", got.len() / 2), differ as f64));
        report.push((format!("resume: {name}: rms error over rms"), error(got, want)));
        let mut errors: Vec<f64> = got.chunks_exact(row).zip(want.chunks_exact(row)).map(|(got, want)| error(got, want)).collect();
        report.push((format!("resume: {name}: tokens with the same bits before the first other, of {}", errors.len()), errors.iter().position(|&error| error > 0.0).unwrap_or(errors.len()) as f64));
        errors.sort_by(f64::total_cmp);
        for (part, name_of) in [(50, "median"), (99, "99th of 100")] {
            report.push((format!("resume: {name}: a token's rms error over rms, {name_of}"), errors[errors.len() * part / 100]));
        }
        report.push((format!("resume: {name}: control, a token later"), error(&got[row..], &want[..want.len() - row])));
        let same = new.iter().zip(own).take_while(|(a, b)| a == b).count();
        report.push((format!("resume: {name}: equal new tokens until the first other, of {NEW}"), same as f64));
    }
    Ok(report)
}

/// A prompt in the waiting places, read by one chip and by both, while 32 users decode between its blocks: the prompt's
/// streams against those without the users, and what the users say against their steps without the prompt.
pub async fn check_between(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const LENGTH: usize = 4 * CHUNK - 700;
    const STEPS: usize = 40;
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let checkpoint = Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?;
    let all = speed_tokens()?.ok_or_else(|| io::Error::other("NEMO_SPEED is not set"))?;
    let text: Vec<usize> = all.iter().cycle().take(LENGTH).copied().collect();
    let mut twins = Twins::load(device, &checkpoint, CHECK_PAGES)?;
    let stepping = |steps: usize| -> io::Result<[Stepping; 2]> {
        let mut both = [Stepping::default(), Stepping::default()];
        for (side, own) in both.iter_mut().enumerate() {
            for step in 0..steps {
                let tokens: [usize; USERS] = std::array::from_fn(|user| all[((side * USERS + user) * 97 + step) % all.len()]);
                own.streams.push(embed(&checkpoint, &tokens)?);
            }
        }
        Ok(both)
    };
    let mut report = Vec::new();
    // The steps alone, twice: they must say the same.
    let mut alone: Vec<[Stepping; 2]> = Vec::new();
    for _ in 0..2 {
        twins.reset().await?;
        let mut both = stepping(STEPS)?;
        for _ in 0..STEPS {
            let ([one, two], common, [own1, own2]) = (&mut twins.halves, &twins.common, &mut both);
            std::thread::scope(|scope| {
                let second = scope.spawn(|| own2.step(two, common));
                joined(own1.step(one, common), second.join())
            })?;
        }
        alone.push(both);
    }
    let unlike = |a: &[Stepping; 2], b: &[Stepping; 2]| -> usize {
        a.iter().zip(b).map(|(a, b)| a.said.as_flattened().iter().zip(b.said.as_flattened()).filter(|(a, b)| a != b).count()).sum()
    };
    report.push((format!("between: tokens of {STEPS} steps that differ in a second run, of {}", STEPS * ALL), unlike(&alone[0], &alone[1]) as f64));
    for (name, wave) in [("one chip", false), ("both chips", true)] {
        let mut made: Vec<Vec<u8>> = Vec::new();
        for steps in [0, STEPS] {
            twins.reset().await?;
            let (chunks, fill) = embed_prompts(&checkpoint, [&text, &[]], CHUNK / WIDE)?;
            let mut readings = Vec::new();
            for Half { seat, stage } in &mut twins.halves {
                readings.push(stage.begin_waiting(&mut seat.chip, 3, fill).await?);
            }
            let mut readings: [Reading; 2] = readings.try_into().map_err(|_| io::Error::other("two chips"))?;
            let mut both = stepping(steps)?;
            let mut rows = Vec::new();
            let mut chunks = chunks.into_iter();
            let started = Instant::now();
            while let Some(chunk) = chunks.next() {
                let between = both.each_mut();
                if wave {
                    let after = chunks.next().ok_or_else(|| io::Error::other("an odd chunk"))?;
                    let streams = twins.wave(&mut readings, [chunk, after], 0, between, &mut timers(true))?;
                    streams.iter().for_each(|streams| rows.extend_from_slice(streams));
                } else {
                    let streams = twins.read([Some((&mut readings[0], chunk)), None], between, &mut timers(true))?;
                    rows.extend_from_slice(&streams[0]);
                }
            }
            let what = format!("between: {name}, {} steps within", both[0].said.len());
            report.push((format!("{what}: ms"), started.elapsed().as_secs_f64() * 1e3));
            if steps > 0 {
                let count = both[0].said.len() * ALL;
                report.push((format!("{what}: tokens that differ from the steps alone, of {count}"), unlike(&both, &alone[0]) as f64));
            }
            // What stands behind the prompt is nobody's.
            rows.truncate(LENGTH * STREAMS * HIDDEN * 2);
            made.push(rows);
        }
        let differ = made[0].chunks_exact(2).zip(made[1].chunks_exact(2)).filter(|(a, b)| a != b).count();
        report.push((format!("between: {name}: values of the prompt that differ from those without steps, of {}", made[0].len() / 2), differ as f64));
    }
    Ok(report)
}

/// [`super::check`] with 32 users: the case's 16 on the one chip, and on the other the same in another order. The streams
/// after every block at one step, the reference's next tokens with its own tokens fed back, then the model's own text,
/// queued, against NEMO_TEXT/own.json of the pipeline, and the tokens a second.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let (checkpoint, case) = (Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?, PathBuf::from(need("NEMO_TEXT")?));
    let started = Instant::now();
    let mut twins = Twins::load(device, &checkpoint, CHECK_PAGES)?;
    let mut report = vec![("pair s, load".to_string(), started.elapsed().as_secs_f64())];
    let (prompts, wanted) = (lists(&case, "prompts")?, lists(&case, "next")?);
    let new = wanted[0].len();
    let longest = prompts.iter().map(Vec::len).max().unwrap_or(0);
    let shown = prompts.iter().map(Vec::len).min().unwrap_or(1) - 1;
    let steps = longest + new - 1;
    // The case's user at place `user` of a chip.
    let who = |side: usize, user: usize| place(side, user);

    let mut own = vec![Vec::new(); ALL];
    let mut spans = Vec::new();
    for (free, queue) in [(false, false), (true, true)] {
        twins.reset().await?;
        own.iter_mut().for_each(Vec::clear);
        let (mut same, mut compared, mut passed) = (0, 0, Vec::new());
        for step in 0..steps {
            // A user done with its tokens repeats the last at its place, which nobody reads.
            let at: [[usize; USERS]; 2] =
                std::array::from_fn(|side| std::array::from_fn(|u| step.min(prompts[who(side, u)].len() + new - 2)));
            let started = Instant::now();
            let mut times = timers(queue);
            let mut seen = (!free && step == shown).then(|| [Vec::new(), Vec::new()]);
            let mut streams = [Vec::new(), Vec::new()];
            for (side, streams) in streams.iter_mut().enumerate() {
                let tokens: [usize; USERS] = std::array::from_fn(|u| {
                    let (prompt, at) = (&prompts[who(side, u)], at[side][u]);
                    let said = if free { &own[side * USERS + u] } else { &wanted[who(side, u)] };
                    prompt.get(at).copied().unwrap_or_else(|| said[at - prompt.len()])
                });
                *streams = embed(&checkpoint, &tokens)?;
            }
            let said = twins.step(0, streams, [&at[0], &at[1]], &mut times, seen.as_mut())?;
            passed.push((started.elapsed().as_secs_f64() * 1e6, times));
            for (at, &token) in said.iter().flatten().enumerate() {
                let user = who(at / USERS, at % USERS);
                if let Some(place) = (step + 1).checked_sub(prompts[user].len()).filter(|&place| place < new) {
                    own[at].push(token);
                    compared += 1;
                    same += usize::from(token == wanted[user][place]);
                }
            }
            for (side, seen) in seen.iter().flatten().enumerate() {
                let want = floats(&std::fs::read(case.join("streams.f32"))?);
                let row = STREAMS * HIDDEN;
                for (block, (got, want)) in seen.iter().zip(want.chunks_exact(USERS * row)).enumerate() {
                    let got: Vec<f32> = halves(got).into_iter().map(bf16::to_f32).collect();
                    let worst = got.chunks_exact(row).enumerate().fold(0f64, |worst, (u, got)| {
                        let want = &want[who(side, u) * row..][..row];
                        let error: f64 = got.iter().zip(want).map(|(g, w)| f64::from(g - w).powi(2)).sum();
                        let error = (error / want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>()).sqrt();
                        if error.is_nan() { f64::INFINITY } else { worst.max(error) }
                    });
                    report.push((format!("pair streams of chip {side} after block {block}: worst user's rms error over rms"), worst));
                }
            }
        }
        let what = if free { "its own tokens" } else { "the reference's tokens" };
        report.push((format!("pair next tokens as the reference's, of {compared}, after {what}"), same as f64));
        // The first steps of a process are not what counts.
        let whole: f64 = passed[2..].iter().map(|pass| pass.0).sum();
        let count = passed.len() - 2;
        passed.sort_by(|a, b| a.0.total_cmp(&b.0));
        let median = passed.swap_remove(passed.len() / 2);
        report.push((format!("pair us, the median step, queued: {queue}"), median.0));
        report.push((format!("pair tokens/s, {ALL} users, queued: {queue}"), (count * ALL) as f64 / whole * 1e6));
        spans.push((queue, median.1));
    }
    if let Ok(file) = std::fs::read(case.join("own.json")) {
        let file: Vec<Vec<usize>> = serde_json::from_slice(&file).map_err(io::Error::other)?;
        let pairs = own.iter().enumerate().flat_map(|(at, own)| own.iter().zip(&file[who(at / USERS, at % USERS)]));
        report.push(("pair tokens that differ from the pipeline's".into(), pairs.filter(|(a, b)| a != b).count() as f64));
        // Where a text parts from the pipeline's, and how far the pipeline's token led there.
        let leads: Vec<Vec<f64>> = match std::fs::read(case.join("leads.json")) {
            Ok(leads) => serde_json::from_slice(&leads).map_err(io::Error::other)?,
            Err(_) => Vec::new(),
        };
        for (at, own) in own.iter().enumerate() {
            let user = who(at / USERS, at % USERS);
            if let Some(place) = own.iter().zip(&file[user]).position(|(a, b)| a != b) {
                let right = wanted[user][place];
                let name = format!("pair, chip {}, text {user} parts from the pipeline's at new token {place}", at / USERS);
                let lead = leads.get(user).and_then(|leads| leads.get(place)).copied().unwrap_or(f64::NAN);
                report.push((format!("{name}: the pipeline's lead"), lead));
                report.push((format!("{name}: the pipeline says the reference's (1) or not (0)"), f64::from(file[user][place] == right)));
                report.push((format!("{name}: the pair says the reference's"), f64::from(own[place] == right)));
            }
        }
    }
    // The speed with 32 texts of their own: every user goes through the real text's or all the case's tokens from another
    // place, so that no two are at the same words. Nobody reads what they say.
    twins.reset().await?;
    let all: Vec<usize> = match speed_tokens()? {
        Some(tokens) => tokens,
        None => prompts.iter().zip(&wanted).flat_map(|(prompt, next)| prompt.iter().chain(next)).copied().collect(),
    };
    let mut passed = Vec::new();
    for step in 0..80 {
        let mut streams = [Vec::new(), Vec::new()];
        for (side, streams) in streams.iter_mut().enumerate() {
            *streams = embed(&checkpoint, &std::array::from_fn::<_, USERS, _>(|u| {
                all[((side * USERS + u) * all.len() / ALL + step) % all.len()]
            }))?;
        }
        let (started, mut times) = (Instant::now(), timers(true));
        twins.step(0, streams, [&[step; USERS]; 2], &mut times, None)?;
        passed.push((started.elapsed().as_secs_f64() * 1e6, times));
    }
    let whole: f64 = passed[2..].iter().map(|pass| pass.0).sum();
    report.push(("pair tokens/s, 32 texts of their own, all steps after the first two".into(), ((passed.len() - 2) * ALL) as f64 / whole * 1e6));
    passed.sort_by(|a, b| a.0.total_cmp(&b.0));
    let median = passed.swap_remove(passed.len() / 2);
    report.push(("pair us, the median step, 32 texts of their own".into(), median.0));
    report.push(("pair tokens/s, 32 texts of their own".into(), ALL as f64 / median.0 * 1e6));
    kinds(&mut report, "pair, own texts,", median.1);
    for (queue, times) in spans {
        kinds(&mut report, if queue { "pair, queued," } else { "pair, awaited," }, times);
    }
    Ok(report)
}
