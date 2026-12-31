//! NemoChonk (Mistral 5) Nano on two chips side by side (innergate, 2026-12-31): each chip has every block and 16 users of
//! its own, their recurrent states and their keys and values, and of every expert the chips have half each
//! (`mistral5_layer_pair`). Between the experts neither needs the other. `FURIOSA_PAIR` names the chips.

use super::super::mistral5_layer_pair::{self as shared, PairRoom};
use super::super::mistral5_pair::Pair;
use super::*;

/// The users of both chips.
pub const ALL: usize = 2 * USERS;

/// The model on both chips.
pub struct Twins {
    pair: Pair,
    stages: [Stage; 2],
    between: PairRoom,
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
        Ok(Self { pair, stages, between })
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
        let Self { pair, stages, between } = self;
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
