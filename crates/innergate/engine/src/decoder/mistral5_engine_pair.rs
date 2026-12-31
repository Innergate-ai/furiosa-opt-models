//! NemoChonk (Mistral 5) Nano on two chips side by side (innergate, 2026-12-31): each chip has every block and 16 users of
//! its own, their recurrent states and their keys and values, and of every expert the chips have half each
//! (`mistral5_layer_pair`). Between the experts neither needs the other. `FURIOSA_PAIR` names the chips.

use super::super::mistral5_layer_pair::{self as shared, PairPromptRoom, PairRoom};
use super::super::mistral5_pair::{Both, Pair};
use super::*;

/// The users of both chips.
pub const ALL: usize = 2 * USERS;

/// The model on both chips.
pub struct Twins {
    pair: Pair,
    stages: [Stage; 2],
    between: PairRoom,
    /// Made by the first prompt.
    reading: Option<PairPromptRoom>,
    /// Every block's norm of the experts' sums, if it has experts.
    norms: Vec<Option<Both>>,
}

impl Twins {
    /// The model on the two chips of `device`, with room for `pages` pages of keys and values a chip.
    pub fn load(device: &Device, checkpoint: &Checkpoint, pages: usize) -> io::Result<Self> {
        let mut pair = Pair::open(device)?;
        let blocks = shapes(&checkpoint.pattern)?.len();
        let half = |chip: &mut Device, side: usize| {
            let parts = side * PARTS / 2..(side + 1) * PARTS / 2;
            block_on(Stage::load_parts(chip, checkpoint, 0..blocks, pages, parts))
        };
        let [one, two] = &mut pair.chips;
        let (first, second) = std::thread::scope(|scope| {
            let second = scope.spawn(|| half(two, 1));
            (half(one, 0), second.join().unwrap_or_else(|_| Err(io::Error::other("the second chip's load panicked"))))
        });
        let mut stages = [first?, second?];
        let [one, two] = &mut stages;
        let between = block_on(PairRoom::new(&mut pair, [&mut one.room.moe, &mut two.room.moe]))?;
        let mut norms = Vec::new();
        for block in &stages[0].blocks {
            norms.push(match &block.forward {
                Forward::Moe(moe, ..) => Some(block_on(shared::shared_norm(&mut pair, moe))?),
                _ => None,
            });
        }
        Ok(Self { pair, stages, between, reading: None, norms })
    }

    /// Forgets every user.
    pub async fn reset(&mut self) -> io::Result<()> {
        for (stage, chip) in self.stages.iter_mut().zip(&mut self.pair.chips) {
            stage.reset(chip).await?;
        }
        Ok(())
    }

    /// One token of each user of either chip's `group`, as [`Stage::run`], and the best token after it.
    pub(super) async fn step(
        &mut self,
        group: usize,
        streams: [Vec<u8>; 2],
        at: [&[usize; USERS]; 2],
        times: &mut Times,
        mut seen: Option<&mut [Vec<Vec<u8>>; 2]>,
    ) -> io::Result<[[usize; USERS]; 2]> {
        let Self { pair, stages, between, .. } = self;
        let mut positions = Vec::new();
        for (side, streams) in streams.into_iter().enumerate() {
            positions.push(stages[side].enter(&mut pair.chips[side], group, streams, at[side], times).await?);
        }
        for i in 0..stages[0].blocks.len() {
            for (side, Stage { blocks, room, .. }) in stages.iter_mut().enumerate() {
                blocks[i].mix(&mut pair.chips[side], room, group, &positions[side], times).await?;
            }
            let [one, two] = &mut *stages;
            if let (Forward::Moe(first, ..), Forward::Moe(second, ..)) = (&one.blocks[i].forward, &two.blocks[i].forward) {
                shared::gather(pair, between, times).await?;
                let rooms = [&one.room.moe, &two.room.moe];
                let (f, out) = ([&one.room.rows, &two.room.rows], [&one.room.result, &two.room.result]);
                shared::run(pair, [first, second], rooms, between, f, out, times).await?;
                one.blocks[i].add(&mut pair.chips[0], &mut one.room, times).await?;
                two.blocks[i].add(&mut pair.chips[1], &mut two.room, times).await?;
            }
            if let Some(seen) = seen.as_deref_mut() {
                times.finish().await?;
                for side in 0..2 {
                    seen[side].push(read(&mut pair.chips[side], &stages[side].room.streams.0).await?);
                }
            }
        }
        let [one, two] = stages;
        let [chip1, chip2] = &mut pair.chips;
        let mut times2 = if times.queues() { Times::queued() } else { Times::new() };
        let best = tokio::try_join!(one.best(chip1, times), two.best(chip2, &mut times2))?;
        times.finish().await?;
        times.spans.append(&mut times2.spans);
        Ok([best.0, best.1])
    }
}

impl Twins {
    /// Begins the prompts of users `2 pair` and `2 pair + 1` of the chip `side`'s `group`, as [`Stage::begin`].
    async fn begin(&mut self, side: usize, group: usize, pair: usize, fill: [usize; 2]) -> io::Result<Reading> {
        self.stages[side].begin(&mut self.pair.chips[side], group, pair, fill).await
    }

    async fn end(&mut self, side: usize, reading: Reading) -> io::Result<()> {
        self.stages[side].end(&mut self.pair.chips[side], reading).await
    }

    /// A chunk of either chip's two prompts, as [`Stage::read`], through all blocks; a chip without one only lends its half
    /// of the experts. The chunks may have different lengths.
    pub(super) async fn read(&mut self, chunks: [Option<(&mut Reading, Vec<u8>)>; 2], times: &mut Times) -> io::Result<[Vec<u8>; 2]> {
        let Self { pair, stages, reading: between, norms, .. } = self;
        if between.is_none() {
            for (stage, chip) in stages.iter_mut().zip(&mut pair.chips) {
                if stage.prompt.is_none() {
                    stage.prompt = Some(PromptRoom::new(chip).await?);
                }
            }
            let [Some(one), Some(two)] = stages.each_mut().map(|stage| stage.prompt.as_mut()) else { unreachable!() };
            *between = Some(PairPromptRoom::new(pair, [&mut one.moe, &mut two.moe])?);
        }
        let Some(between) = between else { unreachable!() };
        let mut own: [Option<(&mut Reading, Chunk, usize)>; 2] = [None, None];
        for (side, chunk) in chunks.into_iter().enumerate() {
            if let Some((reading, streams)) = chunk {
                let size = streams.len();
                let entered = stages[side].enter_chunk(&mut pair.chips[side], reading, streams).await?;
                own[side] = Some((reading, entered, size));
            }
        }
        let mut at = [0, 0];
        for (i, norm) in norms.iter().enumerate() {
            for (side, own) in own.iter_mut().enumerate() {
                let Some((reading, chunk, _)) = own else { continue };
                let Stage { blocks, prompt: Some(prompt), pages, .. } = &mut stages[side] else { unreachable!() };
                // A recurrence takes the next of the prompts' tails.
                let mut tails = reading.tails[at[side]..].iter();
                blocks[i].mix_rows(&mut pair.chips[side], prompt, reading, &mut tails, chunk, pages, times).await?;
                at[side] = reading.tails.len() - tails.len();
            }
            let [one, two] = &mut *stages;
            let (Some(norm), Forward::Moe(first, ..), Forward::Moe(second, ..)) = (norm, &one.blocks[i].forward, &two.blocks[i].forward)
            else {
                continue;
            };
            let [Some(room1), Some(room2)] = [&mut one.prompt, &mut two.prompt] else { unreachable!() };
            let fill = own.each_ref().map(|own| own.as_ref().map_or(&[][..], |own| &own.1.fill[..]));
            let rows = ([&room1.rows, &room2.rows], [&room1.result, &room2.result]);
            shared::read_rows(pair, [first, second], [&room1.moe, &room2.moe], between, norm, rows, fill, times).await?;
            for (side, (stage, room)) in [(&one.blocks[i], room1), (&two.blocks[i], room2)].into_iter().enumerate() {
                if !fill[side].is_empty() {
                    stage.add_rows(&mut pair.chips[side], room, fill[side].len(), times).await?;
                }
            }
        }
        let mut out = [Vec::new(), Vec::new()];
        for (side, own) in own.iter_mut().enumerate() {
            let Some((reading, chunk, size)) = own else { continue };
            reading.done += chunk.groups * gdp_read::TOKENS;
            let Some(prompt) = &stages[side].prompt else { unreachable!() };
            out[side] = read(&mut pair.chips[side], &prompt.streams.0.alias(..*size).map_err(other)?).await?;
        }
        times.finish().await?;
        Ok(out)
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
        next = twins.step(0, streams, [&[step; USERS]; 2], &mut Times::queued(), None).await?;
        if step < LENGTH {
            let streams = read(&mut twins.pair.chips[0], &twins.stages[0].room.streams.0).await?;
            slow.iter_mut().zip(streams.chunks_exact(row)).for_each(|(slow, row)| slow.extend_from_slice(row));
        }
        if step + 1 >= LENGTH {
            (0..2).for_each(|text| said[text].push(next[0][text]));
        }
    }

    // `rows` rows of a chip's two prompts, their texts over and over.
    let chunk = |side: usize, rows: usize| -> io::Result<Vec<u8>> {
        let tokens: Vec<usize> = (0..rows)
            .map(|at| texts[(at / gdp_read::TOKENS + side) % 2][(at / WIDE * gdp_read::TOKENS + at % gdp_read::TOKENS) % LENGTH])
            .collect();
        embed(&checkpoint, &tokens)
    };
    let mut first = Vec::new();
    // Which chips read, how many rows, and whether the launches are queued.
    let rounds = [([CHUNK, CHUNK], false), ([CHUNK, CHUNK], true), ([CHUNK, CHUNK], true), ([512, 512], true), ([512, 0], true), ([0, 512], true), ([512, 1280], true)];
    for (round, (rows, queue)) in rounds.into_iter().enumerate() {
        twins.reset().await?;
        let mut readings = [twins.begin(0, 0, 0, [0; 2]).await?, twins.begin(1, 0, 0, [0; 2]).await?];
        let mut times = if queue { Times::queued() } else { Times::new() };
        let started = Instant::now();
        let [one, two] = &mut readings;
        let first_chunk = if rows[0] > 0 { Some((one, chunk(0, rows[0])?)) } else { None };
        let second_chunk = if rows[1] > 0 { Some((two, chunk(1, rows[1])?)) } else { None };
        let streams = twins.read([first_chunk, second_chunk], &mut times).await?;
        let seconds = started.elapsed().as_secs_f64();
        for (side, reading) in readings.into_iter().enumerate() {
            twins.end(side, reading).await?;
        }
        if rows == [CHUNK; 2] {
            report.push((format!("readpair {} rows, queued {queue}: ms", 2 * CHUNK), seconds * 1e3));
            report.push((format!("readpair {} rows, queued {queue}: tokens/s", 2 * CHUNK), (2 * CHUNK) as f64 / seconds));
            if !queue {
                let mut kinds: Vec<(&str, f64, usize)> = Vec::new();
                for (name, time) in times.spans {
                    match kinds.iter_mut().find(|kind| kind.0 == name) {
                        Some(kind) => (kind.1, kind.2) = (kind.1 + time, kind.2 + 1),
                        None => kinds.push((name, time, 1)),
                    }
                }
                report.extend(kinds.into_iter().map(|(name, time, count)| (format!("readpair us, {count} x {name}"), time)));
            }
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
                twins.stages[side].room.streams.0 = upload(&mut twins.pair.chips[side], last).await?;
                next[side] = twins.stages[side].best(&mut twins.pair.chips[side], &mut Times::new()).await?;
            }
            let mut new = vec![next];
            for step in LENGTH..LENGTH + NEW - 1 {
                // The other users know nothing and follow the first two, which nobody reads.
                let streams = [0, 1].map(|side: usize| embed(&checkpoint, &std::array::from_fn::<_, USERS, _>(|u| next[side][u % 2])));
                let [one, two] = streams;
                next = twins.step(0, [one?, two?], [&[step; USERS]; 2], &mut Times::queued(), None).await?;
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
            let mut times = if queue { Times::queued() } else { Times::new() };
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
            let said = twins.step(0, streams, [&at[0], &at[1]], &mut times, seen.as_mut()).await?;
            passed.push((started.elapsed().as_secs_f64() * 1e6, times.spans));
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
    }
    for (queue, spans) in spans {
        let mut kinds: Vec<(&str, f64, usize)> = Vec::new();
        for (name, time) in spans {
            match kinds.iter_mut().find(|kind| kind.0 == name) {
                Some(kind) => (kind.1, kind.2) = (kind.1 + time, kind.2 + 1),
                None => kinds.push((name, time, 1)),
            }
        }
        let how = if queue { "queued" } else { "awaited" };
        report.extend(kinds.into_iter().map(|(name, time, count)| (format!("pair us, {how}: {count} x {name}"), time)));
    }
    Ok(report)
}
