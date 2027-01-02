//! NemoChonk (Mistral 5) Nano's draft layer on two chips (innergate, 2027-01-01): it guesses the token after the next from
//! the next token and the row that the head read before it, and the one after from its own row. An attention with experts
//! like the model's ([`Block`]), with plain residuals, and an entry of its own ([`super::super::mistral5_draft_enter`]).
//! Its attention sees a user's latest tokens only ([`attn::RING`]): with 1,024 of them it guessed as well as with all.

use super::super::mistral5_draft_enter::{self as enter, draft_enter16};
use super::super::mistral5_layer_pair as shared;
use super::pair::{Common, Half};
use super::super::mistral5_gdp_move::state_places;
use super::super::mistral5_gdp_flat::places;
use super::super::mistral5_guess::{DEPTH, Home, SEATS, Seats, seen_byte, seen_room, settle};
use super::super::mistral5_pages::FILLING;
use super::*;

/// The page for rows that nobody is to see, behind the users'.
pub(super) const NOBODY: u32 = PLACES as u32;

/// The draft layer on a chip.
pub(super) struct Draft {
    block: Block,
    linear: HbmBuffer,
    /// The norm of the rows that come in, once a row; of the tokens' embeddings, for the host; and of what goes out.
    hidden: HbmBuffer,
    embedding: Vec<f32>,
    out: Reader,
    both: HbmBuffer,
    seats: Seats,
    /// How many of its tokens the layer has had of each place's user. They are its entries' numbers: without an encoding
    /// of positions a text may begin anywhere, and have gaps where the normal step went on.
    had: [usize; PLACES],
    /// For a check: the rows that the head read in the last step with guesses, and the tokens of all of them.
    pub(super) seen: Option<(Vec<u8>, [usize; USERS])>,
    /// The same of the streams after every block.
    pub(super) blocks: Option<Vec<Vec<u8>>>,
    /// For a check: no guesses.
    pub(super) quiet: bool,
    /// How many guesses a step makes for the next, 1 to 3: a run of the layer each.
    pub(super) count: usize,
}

/// What a user brings to a step with guessed tokens.
pub(in crate::decoder) struct Fed {
    /// Its place of the normal step.
    pub(in crate::decoder) place: usize,
    /// How many tokens were before these.
    pub(in crate::decoder) at: usize,
    /// Its next token, and the `guesses` after it; the rest is anything.
    pub(in crate::decoder) tokens: [usize; DEPTH],
    pub(in crate::decoder) guesses: usize,
    /// How many new tokens it may have at most.
    pub(in crate::decoder) most: usize,
}

/// What it has from it: the new tokens, and guesses at those after them, as many as the layer makes ([`Draft::count`]).
pub(in crate::decoder) struct Gained {
    pub(in crate::decoder) tokens: Vec<usize>,
    pub(in crate::decoder) guesses: [usize; DEPTH - 1],
}

fn table(values: impl IntoIterator<Item = i32>) -> Vec<u8> {
    values.into_iter().flat_map(i32::to_le_bytes).collect()
}

/// A token's row of the embedding, in each of the streams.
pub(in crate::decoder) type Embed<'a> = &'a (dyn Fn(&[usize]) -> io::Result<Vec<u8>> + Sync);

/// Of every token's streams the first.
fn once_each(streams: &[u8]) -> Vec<u8> {
    streams.chunks_exact(HIDDEN * 2).step_by(STREAMS).flatten().copied().collect()
}

/// `x / sqrt(mean(x^2) + 1e-5) * w` of every row, in BF16.
fn normed(rows: &[u8], w: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows.chunks_exact(HIDDEN * 2) {
        let x = halves(row);
        let mean = x.iter().map(|x| f64::from(x.to_f32()).powi(2)).sum::<f64>() / HIDDEN as f64;
        let by = (1.0 / (mean + 1e-5).sqrt()) as f32;
        out.extend(x.iter().zip(w).flat_map(|(x, w)| bf16::from_f32(x.to_f32() * by * w).to_bits().to_le_bytes()));
    }
    out
}

impl Draft {
    /// The layer with the experts' `parts`.
    pub(super) async fn load(device: &mut Device, checkpoint: &Checkpoint, parts: std::ops::Range<usize>) -> io::Result<Self> {
        let shape = Shape { draft: true, attention: true, mixer: 0, dense: None, moe: true };
        Ok(Self {
            block: Block::load(device, checkpoint, &shape, NOBODY as usize + 1, parts).await?,
            linear: upload(device, enter::weights(&checkpoint.bf16("mtp_linear.weight")?)).await?,
            hidden: upload(device, checkpoint.bf16("mtp_norm_h.weight")?.repeat(USERS)).await?,
            embedding: checkpoint.values("mtp_norm_e.weight")?,
            out: Reader::of(device, [1.0, 0.0, 0.0], checkpoint.bf16("mtp_norm.weight")?).await?,
            both: alloc(device, 2 * ROWS16)?,
            seats: Seats::new(),
            had: [0; PLACES],
            seen: None,
            blocks: None,
            quiet: false,
            count: DEPTH - 1,
        })
    }

    /// Nobody sits any more, and nobody's state is wanted.
    pub(super) fn forget(&mut self) {
        self.seats = Seats::new();
        self.had = [0; PLACES];
    }

    /// The user in `place` is gone, wherever its state was.
    pub(super) fn leave(&mut self, place: usize) {
        self.seats.leave(place);
        self.had[place] = 0;
    }

    /// Whoever sits and is not among `places` is gone.
    pub(super) fn only(&mut self, places: &[usize]) {
        let gone: Vec<usize> = self.seats.seated().map(|(_, place)| place).filter(|place| !places.contains(place)).collect();
        gone.into_iter().for_each(|place| self.leave(place));
    }
}

impl Half {
    /// A guess a row: of row `r`'s token, whose embedding is the `r`th of `embeddings`, and the row that the head read
    /// last in its place, the best token to follow. The token takes entry `at[r]` of the latest in page `page[r]`. The
    /// rows that the head reads for it are the next call's. The other half must guess too.
    pub(super) async fn guess(
        &mut self,
        common: &Common,
        embeddings: &[u8],
        at: &[usize; USERS],
        page: &[u32; USERS],
        times: &mut Times,
    ) -> io::Result<[usize; USERS]> {
        let Self { seat, stage } = self;
        let Stage { draft: Some(draft), room, head: Some(head), .. } = &mut *stage else {
            return Err(io::Error::other("this stage has no draft layer"));
        };
        let started = Instant::now();
        let chip = &mut seat.chip;
        let bytes = normed(embeddings, &draft.embedding);
        chip.pdma.to_hbm(vec![(&bytes[..], draft.both.slice_mut(0, ..ROWS16).map_err(other)?)]).await.map_err(other)?;
        let positions = attn::Positions::ring(chip, at, page).await?;
        room.attention.only(chip, &page.map(|page| page != NOBODY)).await?;
        times.push(("a guess's tokens to the chip", started.elapsed().as_secs_f64() * 1e6));
        let rows = head.rows.alias(..ROWS16).map_err(other)?;
        let (linear, norm): (enter::Weights, RowsHidden) = (tensor(&draft.linear)?, tensor(&draft.hidden)?);
        let (hidden, mut both) = (tensor(&rows)?, tensor(&draft.both)?);
        let mut streams: enter::Streams = tensor(&room.streams.0)?;
        timed!(times, "draft's entry", draft_enter16, (&mut *chip, &linear, &norm, &hidden, &mut both, &mut streams));
        draft.block.mix(chip, room, 0, &positions, None, false, times).await?;
        let Forward::Moe(moe, ..) = &draft.block.forward else { unreachable!("made so") };
        shared::gather(seat, &common.between, times).await?;
        shared::run(seat, moe, &room.moe, &common.between, &room.rows, &room.attention.live, times).await?;
        shared::end(seat, moe, &room.moe, &common.between, &room.result, times).await?;
        draft.block.add(&mut seat.chip, room, times).await?;
        draft.out.run(&mut seat.chip, &room.streams.0, &rows, times).await?;
        stage.top(&mut seat.chip, times).await
    }

    /// A step for up to four users, each its next token and guesses at those after it, and then new guesses. A user that is
    /// not among them stands still, and [`Half::rise`] comes before its next normal step. An end token is what `last` says.
    /// The other half must step so too.
    pub(in crate::decoder) async fn leap(
        &mut self,
        common: &Common,
        embed: Embed<'_>,
        fed: &[Fed],
        last: impl Fn(usize) -> bool,
        times: &mut Times,
    ) -> io::Result<Vec<Gained>> {
        let Self { seat, stage } = &mut *self;
        let started = Instant::now();
        let chip = &mut seat.chip;
        let Stage { draft: Some(draft), blocks, room, pages, .. } = &mut *stage else {
            return Err(io::Error::other("this stage has no draft layer"));
        };
        if draft.seats.seated().any(|(_, place)| !fed.iter().any(|fed| fed.place == place)) {
            return Err(io::Error::other("a user with guesses left its seat without its state"));
        }
        // The normal step's projections, if anybody comes from there.
        if fed.iter().any(|fed| !draft.seats.seated().any(|(_, place)| place == fed.place)) {
            for block in blocks.iter() {
                if let Mixer::Gdp(Gdp { pools: Some(pools), .. }, memories) = &block.mixer {
                    pools.out(chip, &memories[0], times).await?;
                }
            }
        }
        let mut seats = Vec::new();
        for fed in fed {
            let held = draft.seats.seated().find(|&(_, place)| place == fed.place).map(|(seat, _)| seat);
            let seat = held.or_else(|| draft.seats.sit(fed.place));
            seats.push(seat.ok_or_else(|| io::Error::other("more users with guesses than seats"))?);
        }
        let (mut tokens, mut at, mut held) = ([0; USERS], [0; USERS], vec![vec![FILLING]; USERS]);
        // The rows behind a user's guesses only fill its four: nothing after them in the step looks back at them.
        let mut live = [false; USERS];
        for (fed, &seat) in fed.iter().zip(&seats) {
            pages.ensure(fed.place, usize::MAX, fed.at + DEPTH)?;
            for v in 0..DEPTH {
                let row = SEATS * v + seat;
                (tokens[row], at[row], held[row]) = (fed.tokens[v], fed.at + v, pages.of(fed.place).to_vec());
                live[row] = v <= fed.guesses;
            }
        }
        // Rows of nobody write to different entries of the filling.
        (0..USERS).filter(|&row| held[row] == [FILLING]).for_each(|row| at[row] = row);
        room.streams.0 = upload(chip, embed(&tokens)?).await?;
        let positions = attn::Positions::new(chip, &at, &[0; USERS], held, 0).await?;
        room.attention.only(chip, &live).await?;
        let second = draft.seats.writes_second();
        let olds = draft.seats.old_offsets().into_iter().map(|at| seen_byte(at as usize, second) as i32);
        let starts = gdp::Starts {
            second,
            states: upload(chip, table(places(&draft.seats.starts().map(|room| seen_room(room, second))))).await?,
            olds: upload(chip, table(olds)).await?,
        };
        times.push(("a step with guesses begins", started.elapsed().as_secs_f64() * 1e6));
        let mut blocks = draft.blocks.as_ref().map(|_| Vec::new());
        self.through(common, 0, &positions, Some(&starts), times, blocks.as_mut()).await?;
        if let (Some(blocks), Some(draft)) = (blocks, &mut self.stage.draft) {
            draft.blocks = Some(blocks);
        }

        // The rows draw as their users do, a guess's row as the token at its own place would.
        let stage = &mut self.stage;
        let (mut how, mut guides): ([Option<Sampling>; USERS], [Option<Arc<Guided>>; USERS]) = ([None; USERS], Default::default());
        for (fed, &seat) in fed.iter().zip(&seats) {
            (0..DEPTH).for_each(|v| how[SEATS * v + seat] = stage.how[fed.place]);
            guides[seat] = stage.guides[fed.place].clone();
            if guides[seat].is_some() && fed.guesses > 0 {
                return Err(io::Error::other("a user with a grammar cannot guess"));
            }
        }
        (std::mem::swap(&mut stage.how, &mut how), std::mem::swap(&mut stage.guides, &mut guides));
        let picked = stage.next(&mut self.seat.chip, &at, times).await;
        (std::mem::swap(&mut stage.how, &mut how), std::mem::swap(&mut stage.guides, &mut guides));
        let picked = picked?;
        if let (Some(Draft { seen: Some(seen), .. }), Some(head)) = (&mut stage.draft, &stage.head) {
            *seen = (read(&mut self.seat.chip, &head.rows.alias(..ROWS16).map_err(other)?).await?, picked);
        }

        let mut kept = [0; SEATS];
        let mut gained = Vec::new();
        for (fed, &seat) in fed.iter().zip(&seats) {
            let own = std::array::from_fn(|v| picked[SEATS * v + seat]);
            let (keeps, tokens) = settle(&fed.tokens, &own, fed.guesses, fed.most, &last);
            kept[seat] = keeps;
            gained.push(Gained { tokens, guesses: [0; DEPTH - 1] });
        }
        stage.draft.as_mut().expect("seen above").seats.stepped(&kept);

        if stage.draft.as_ref().is_some_and(|draft| draft.quiet) {
            return Ok(gained);
        }
        // The first guess's launches also bring the draft layer's entries of all kept tokens, each from the model's own row.
        let mut page = [NOBODY; USERS];
        let mut next = picked;
        let (mut had, mut count) = ([0; PLACES], 0);
        if let Some(draft) = &mut stage.draft {
            count = draft.count;
            had = draft.had;
            fed.iter().zip(&seats).for_each(|(fed, &seat)| draft.had[fed.place] += kept[seat] + 1);
        }
        // Rows of nobody write to different entries.
        let mut at: [usize; USERS] = std::array::from_fn(|row| row);
        for (fed, &seat) in fed.iter().zip(&seats) {
            (0..=kept[seat]).for_each(|v| (at[SEATS * v + seat], page[SEATS * v + seat]) = (had[fed.place] + v, fed.place as u32));
        }
        for depth in 0..count {
            next = self.guess(common, &once_each(&embed(&next)?), &at, &page, times).await?;
            page = [NOBODY; USERS];
            for ((fed, &seat), gained) in fed.iter().zip(&seats).zip(&mut gained) {
                let row = SEATS * kept[seat] + seat;
                gained.guesses[depth] = next[row];
                (at[row], page[row]) = (had[fed.place] + kept[seat] + depth + 1, fed.place as u32);
            }
        }
        Ok(gained)
    }

    /// Who steps with guesses and is not in one of `places` is gone.
    pub(in crate::decoder) fn only(&mut self, places: &[usize]) {
        if let Some(draft) = &mut self.stage.draft {
            draft.only(places);
        }
    }

    /// All users' states back to where the normal step has them.
    pub(in crate::decoder) async fn rise(&mut self, times: &mut Times) -> io::Result<()> {
        let Self { seat, stage } = self;
        let Stage { draft: Some(draft), blocks, .. } = &mut *stage else { return Ok(()) };
        if draft.seats.seated().next().is_none() {
            return Ok(());
        }
        let second = draft.seats.writes_second();
        let homes = draft.seats.rise();
        let olds = (0..512).flat_map(|slice| homes.iter().flat_map(move |home| home.olds(slice))).map(|at| seen_byte(at, second) as i32);
        let chip = &mut seat.chip;
        let states = upload(chip, table(state_places(&homes.map(|home| seen_room(home.room(), second))))).await?;
        let straight = upload(chip, table(state_places(&std::array::from_fn(|place| place)))).await?;
        let olds = upload(chip, table(olds)).await?;
        for block in blocks.iter() {
            if let Mixer::Gdp(Gdp { pools: Some(pools), .. }, memories) = &block.mixer {
                pools.home(chip, &memories[0], second, (&states, &straight, &olds), times).await?;
            }
        }
        times.finish().await
    }
}

/// The five texts of `NEMO_GUESSES`, whose answers the model gave a token a step: their prompts in the normal step, then
/// half of the answers in steps with guesses, back to the normal step for 20 tokens, and on with guesses. How many tokens
/// differ from the known answers, tokens a step, and milliseconds a step. A chip has four texts at once; after that one.
pub async fn check_leap(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let checkpoint = Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?;
    let texts = guesses(Path::new(&need("NEMO_GUESSES")?))?;
    let mut twins = pair::Twins::load(device, &checkpoint, CHECK_PAGES)?;
    twins.load_draft(&checkpoint, DEPTH - 1)?;
    let embeds = |tokens: &[usize]| embed(&checkpoint, tokens);
    // Places of the normal step that are not the seats' numbers, and other texts on the second chip.
    const AT: [usize; SEATS] = [3, 0, 14, 9];
    let count = texts.len();
    let mut report = Vec::new();
    for users in [SEATS, 1] {
        // Alone: the second and the third.
        let text = |side: usize, seat: usize| &texts[(seat + side + usize::from(users == 1)) % count];
        twins.reset().await?;
        let mut done = [[0usize; SEATS]; 2];
        let mut said: [[Vec<usize>; SEATS]; 2] = Default::default();
        let (mut slow, mut fast) = ([Times::queued(), Times::queued()], [Times::queued(), Times::queued()]);
        // A step a token: a user's own once its prompt is over. Who has a prompt shorter than `wait` is not there yet, so that
        // all prompts end together.
        let mut normal = |wait: usize, twins: &mut pair::Twins, done: &mut [[usize; SEATS]; 2], said: &mut [[Vec<usize>; SEATS]; 2]| -> io::Result<()> {
            let token = |said: &[[Vec<usize>; SEATS]; 2], side: usize, user: usize, at: usize| {
                let (_, prompt, tokens) = text(side, user);
                if at < *prompt { tokens[at] } else { said[side][user][at - prompt] }
            };
            let (mut tokens, mut at) = ([[1; USERS]; 2], [[0; USERS]; 2]);
            let here: Vec<_> = (0..2).flat_map(|side| (0..users).map(move |user| (side, user))).filter(|&(side, user)| text(side, user).1 >= wait).collect();
            for &(side, user) in &here {
                (tokens[side][AT[user]], at[side][AT[user]]) = (token(said, side, user, done[side][user]), done[side][user]);
            }
            let next = twins.step(0, [embeds(&tokens[0])?, embeds(&tokens[1])?], [&at[0], &at[1]], &mut slow, None)?;
            for &(side, user) in &here {
                done[side][user] += 1;
                if done[side][user] >= text(side, user).1 {
                    said[side][user].push(next[side][AT[user]]);
                }
            }
            Ok(())
        };
        let longest = (0..2).flat_map(|side| (0..users).map(move |user| text(side, user).1)).max().unwrap_or(0);
        for wait in (1..=longest).rev() {
            normal(wait, &mut twins, &mut done, &mut said)?;
        }
        let (mut steps, mut new, mut spent) = (0usize, 0usize, 0.0);
        let left = |done: &[[usize; SEATS]; 2], side: usize, user: usize| text(side, user).2.len().saturating_sub(done[side][user] + DEPTH + 1);
        for turn in 0..2 {
            let mut guessed: [[Option<[usize; DEPTH - 1]>; SEATS]; 2] = Default::default();
            let goal = if turn == 0 { 300 } else { 0 };
            while (0..2).all(|side| (0..users).all(|user| left(&done, side, user) > goal)) {
                let fed = [0, 1].map(|side| -> Vec<Fed> {
                    (0..users).map(|user| {
                        let mut tokens = [*said[side][user].last().expect("the prompt's end said one"); DEPTH];
                        if let Some(guesses) = guessed[side][user] {
                            tokens[1..].copy_from_slice(&guesses);
                        }
                        let guesses = if guessed[side][user].is_some() { DEPTH - 1 } else { 0 };
                        Fed { place: AT[user], at: done[side][user], tokens, guesses, most: usize::MAX }
                    }).collect()
                });
                let started = Instant::now();
                let gained = twins.leap(&embeds, [&fed[0], &fed[1]], &mut fast)?;
                spent += started.elapsed().as_secs_f64();
                steps += 1;
                for (side, gained) in gained.into_iter().enumerate() {
                    for (user, gained) in gained.into_iter().enumerate() {
                        new += gained.tokens.len();
                        done[side][user] += gained.tokens.len();
                        said[side][user].extend(gained.tokens);
                        guessed[side][user] = Some(gained.guesses);
                    }
                }
            }
            twins.rise(&mut fast)?;
            if turn == 0 {
                for _ in 0..20 {
                    normal(0, &mut twins, &mut done, &mut said)?;
                }
            }
        }
        for (side, user) in (0..2).flat_map(|side| (0..users).map(move |user| (side, user))) {
            let (name, prompt, tokens) = text(side, user);
            let (said, known) = (&said[side][user], &tokens[*prompt..]);
            let same = said.iter().zip(known).take_while(|(said, known)| said == known).count();
            report.push((format!("{users} a chip, chip {side}, {name}: tokens"), said.len() as f64));
            report.push((format!("{users} a chip, chip {side}, {name}: the first that differs"), if same == said.len().min(known.len()) { -1.0 } else { same as f64 }));
        }
        report.push((format!("{users} a chip: new tokens a user and step"), new as f64 / (2 * users * steps) as f64));
        report.push((format!("{users} a chip: ms a step with its guesses"), spent * 1e3 / steps as f64));
        pair::kinds(&mut report, &format!("{users} a chip, all steps with guesses"), fast);
    }
    Ok(report)
}

/// The same texts through the normal step and through steps with guesses, every token the text's own, whatever either would
/// say: how far the rows that the head reads are apart, as a share of their size, for each of the four tokens of a user;
/// and how many best tokens differ. The measure is the normal step with the users in other places. Tokens 200 to
/// about 300 go in steps with guesses, the 20 after them in the normal step again.
pub async fn check_leap_rows(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const END: usize = 400;
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let checkpoint = Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?;
    let texts = guesses(Path::new(&need("NEMO_GUESSES")?))?;
    let mut twins = pair::Twins::load(device, &checkpoint, CHECK_PAGES)?;
    twins.load_draft(&checkpoint, DEPTH - 1)?;
    twins.keep_rows();
    let embeds = |tokens: &[usize]| embed(&checkpoint, tokens);
    let text = |side: usize, seat: usize, at: usize| texts[(seat + side) % texts.len()].2[at];
    let all = || (0..2).flat_map(|side| (0..SEATS).map(move |user| (side, user)));
    // Every token's row and best token, by chip, user and place in the text.
    type Rows = Vec<(Vec<f32>, usize)>;
    let mut times = [Times::queued(), Times::queued()];
    let normal = |twins: &mut pair::Twins, places: [usize; SEATS], busy: bool, at: usize, times: &mut [Times; 2]| -> io::Result<[Vec<(Vec<f32>, usize)>; 2]> {
        let mut tokens = [[1; USERS]; 2];
        all().for_each(|(side, user)| tokens[side][places[user]] = text(side, user, at));
        let mut ats = [0; USERS];
        if busy {
            // The other places have texts of their own, from other tokens on.
            for (side, place) in (0..2).flat_map(|side| (0..USERS).map(move |place| (side, place))).filter(|(_, place)| !places.contains(place)) {
                let text = &texts[(side + place) % texts.len()].2;
                (tokens[side][place], ats[place]) = (text[(at + 31 * (place + 1)) % text.len()], at);
            }
        }
        places.iter().for_each(|&place| ats[place] = at);
        let next = twins.step(0, [embeds(&tokens[0])?, embeds(&tokens[1])?], [&ats; 2], times, None)?;
        let rows = twins.head_rows()?;
        Ok(std::array::from_fn(|side| places.iter().map(|&place| (row_of(&rows[side], place), next[side][place])).collect()))
    };
    let mut whole = Vec::new();
    for (places, busy) in [([3, 0, 14, 9], false), ([8, 5, 1, 12], false), ([3, 0, 14, 9], true)] {
        twins.reset().await?;
        let mut kept: [[Rows; SEATS]; 2] = Default::default();
        for at in 0..END {
            for (side, rows) in normal(&mut twins, places, busy, at, &mut times)?.into_iter().enumerate() {
                rows.into_iter().zip(&mut kept[side]).for_each(|(row, kept)| kept.push(row));
            }
        }
        whole.push(kept);
    }
    let apart = |one: &[f32], two: &[f32]| {
        let (d, size) = one.iter().zip(two).fold((0f64, 0f64), |(d, size), (&a, &b)| (d + f64::from(a - b).powi(2), size + f64::from(a).powi(2)));
        (d / size).sqrt()
    };
    // The mean and the largest distance, and how many best tokens differ.
    let mut sums: std::collections::BTreeMap<String, (f64, f64, usize, usize)> = Default::default();
    let mut add = |what: String, one: &(Vec<f32>, usize), two: &(Vec<f32>, usize)| {
        let (sum, d) = (sums.entry(what).or_default(), apart(&one.0, &two.0));
        *sum = (sum.0 + d, sum.1.max(d), sum.2 + usize::from(one.1 != two.1), sum.3 + 1);
    };
    for (side, user) in all() {
        for at in 200..END {
            add("normal step, other places".into(), &whole[0][side][user][at], &whole[1][side][user][at]);
            add("normal step, neighbours".into(), &whole[0][side][user][at], &whole[2][side][user][at]);
        }
    }
    const AT: [usize; SEATS] = [3, 0, 14, 9];
    twins.reset().await?;
    for at in 0..200 {
        normal(&mut twins, AT, false, at, &mut times)?;
    }
    {
        let range = 200..300;
        let mut done = [[range.start; SEATS]; 2];
        while all().all(|(side, user)| done[side][user] < range.end) {
            let fed = [0, 1].map(|side| -> Vec<Fed> {
                (0..SEATS).map(|user| {
                    let at = done[side][user];
                    Fed { place: AT[user], at, tokens: std::array::from_fn(|v| text(side, user, at + v)), guesses: DEPTH - 1, most: DEPTH }
                }).collect()
            });
            let gained = twins.leap(&embeds, [&fed[0], &fed[1]], &mut times)?;
            let seen = twins.seen_rows()?;
            for (side, user) in all() {
                let at = done[side][user];
                for v in (0..DEPTH) {
                    let row = SEATS * v + user;
                    let own = (row_of(&seen[side].0, row), seen[side].1[row]);
                    add(format!("step with guesses, token {v}"), &whole[0][side][user][at + v], &own);
                }
                done[side][user] += gained[side][user].tokens.len();
            }
        }
        twins.rise(&mut times)?;
        for _ in 0..20 {
            let (mut tokens, mut ats) = ([[1; USERS]; 2], [[0; USERS]; 2]);
            for (side, user) in all() {
                (tokens[side][AT[user]], ats[side][AT[user]]) = (text(side, user, done[side][user]), done[side][user]);
            }
            let next = twins.step(0, [embeds(&tokens[0])?, embeds(&tokens[1])?], [&ats[0], &ats[1]], &mut times, None)?;
            let rows = twins.head_rows()?;
            for (side, user) in all() {
                let own = (row_of(&rows[side], AT[user]), next[side][AT[user]]);
                add("normal step after guesses".into(), &whole[0][side][user][done[side][user]], &own);
                done[side][user] += 1;
            }
        }
    }
    let mut report = Vec::new();
    for (what, (sum, most, other, count)) in sums {
        report.push((format!("{what}: mean distance"), sum / count as f64));
        report.push((format!("{what}: largest distance"), most));
        report.push((format!("{what}: other best tokens of {count}"), other as f64));
    }
    Ok(report)
}

/// Steps with guesses one after the other, from token 200 on, against the normal steps of the same tokens: of every step
/// and user the first block whose streams differ in any bit, the distance there, and that after the last block. Users keep
/// 4, 3, 2 and 1 tokens of a step, in turn. Once without guesses between the steps, once with them, and once with a way
/// home and back before every step.
pub async fn check_leap_blocks(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let checkpoint = Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?;
    let texts = guesses(Path::new(&need("NEMO_GUESSES")?))?;
    let letters: Vec<String> = shapes(&checkpoint.pattern)?.iter().map(|shape| {
        format!("{}{}", if shape.attention { "attention" } else { "recurrence" }, if shape.moe { "+experts" } else if shape.dense.is_some() { "+dense" } else { "" })
    }).collect();
    let mut twins = pair::Twins::load(device, &checkpoint, CHECK_PAGES)?;
    twins.load_draft(&checkpoint, DEPTH - 1)?;
    twins.keep_rows();
    let embeds = |tokens: &[usize]| embed(&checkpoint, tokens);
    let text = |side: usize, seat: usize, at: usize| texts[(seat + side) % texts.len()].2[at];
    let all = || (0..2).flat_map(|side| (0..SEATS).map(move |user| (side, user)));
    const AT: [usize; SEATS] = [3, 0, 14, 9];
    let mut times = [Times::queued(), Times::queued()];
    let normal = |twins: &mut pair::Twins, places: [usize; SEATS], at: usize, times: &mut [Times; 2], seen: Option<&mut [Vec<Vec<u8>>; 2]>| -> io::Result<()> {
        let mut tokens = [[1; USERS]; 2];
        all().for_each(|(side, user)| tokens[side][places[user]] = text(side, user, at));
        let mut ats = [0; USERS];
        places.iter().for_each(|&place| ats[place] = at);
        twins.step(0, [embeds(&tokens[0])?, embeds(&tokens[1])?], [&ats; 2], times, seen).map(drop)
    };
    const ROW: usize = STREAMS * HIDDEN * 2;
    let row = |blocks: &[Vec<u8>], block: usize, row: usize| -> Vec<f32> {
        halves(&blocks[block][row * ROW..(row + 1) * ROW]).into_iter().map(bf16::to_f32).collect()
    };
    let apart = |one: &[f32], two: &[f32]| {
        let (d, size) = one.iter().zip(two).fold((0f64, 0f64), |(d, size), (&a, &b)| (d + f64::from(a - b).powi(2), size + f64::from(a).powi(2)));
        (d / size).sqrt()
    };
    const STEPS: usize = 4;
    let mut report = Vec::new();
    twins.reset().await?;
    for at in 0..200 {
        normal(&mut twins, AT, at, &mut times, None)?;
    }
    let mut whole = Vec::new();
    for at in 200..200 + STEPS * DEPTH {
        let mut seen = [Vec::new(), Vec::new()];
        normal(&mut twins, AT, at, &mut times, Some(&mut seen))?;
        whole.push(seen);
    }
    for (what, quiet, home) in [("no guesses", true, false), ("guesses", false, false), ("home between, no guesses", true, true)] {
        twins.reset().await?;
        for at in 0..200 {
            normal(&mut twins, AT, at, &mut times, None)?;
        }
        twins.keep_quiet(quiet);
        let mut done = [[200; SEATS]; 2];
        for step in 0..STEPS {
            twins.keep_blocks();
            let fed = [0, 1].map(|side| -> Vec<Fed> {
                (0..SEATS).map(|user| {
                    let at = done[side][user];
                    Fed { place: AT[user], at, tokens: std::array::from_fn(|v| text(side, user, at + v)), guesses: DEPTH - 1, most: 1 + (user + step) % DEPTH }
                }).collect()
            });
            let gained = twins.leap(&embeds, [&fed[0], &fed[1]], &mut times)?;
            let leapt = twins.seen_blocks()?;
            if home {
                twins.rise(&mut times)?;
            }
            for (side, user) in all() {
                let (mut first, mut last): (Option<(usize, usize, f64)>, f64) = (None, 0.0);
                for v in 0..DEPTH {
                    for block in 0..letters.len() {
                        let d = apart(&row(&whole[done[side][user] - 200 + v][side], block, AT[user]), &row(&leapt[side], block, SEATS * v + user));
                        if d != 0.0 && first.is_none_or(|(at, ..)| block < at) {
                            first = Some((block, v, d));
                        }
                        if block + 1 == letters.len() {
                            last = last.max(d);
                        }
                    }
                }
                done[side][user] += gained[side][user].tokens.len();
                let at = first.map_or("none".to_string(), |(block, v, d)| format!("block {block} {}, token {v}, {d:.1e}", letters[block]));
                report.push((format!("{what}, step {step}, chip {side}, user {user}, keeps {}: first {at}; after the last block", gained[side][user].tokens.len()), last));
            }
        }
    }
    Ok(report)
}

/// What neighbours do to a user in one normal step from the same state: a step with the other 12 places of a chip empty
/// against the same step with other texts there. By block the users whose streams first differ there, how far at the most,
/// and how far these are apart after the last block: a rounding begins near 1e-5, another's data would not.
pub async fn check_neighbours(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let checkpoint = Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?;
    let texts = guesses(Path::new(&need("NEMO_GUESSES")?))?;
    let count = shapes(&checkpoint.pattern)?.len();
    let mut twins = pair::Twins::load(device, &checkpoint, CHECK_PAGES)?;
    const AT: [usize; SEATS] = [3, 0, 14, 9];
    const ROW: usize = STREAMS * HIDDEN * 2;
    let text = |side: usize, seat: usize, at: usize| { let text = &texts[(seat + side) % texts.len()].2; text[at % text.len()] };
    let all = || (0..2).flat_map(|side| (0..SEATS).map(move |user| (side, user)));
    let mut times = [Times::queued(), Times::queued()];
    let normal = |twins: &mut pair::Twins, busy: bool, at: usize, times: &mut [Times; 2], seen: Option<&mut [Vec<Vec<u8>>; 2]>| -> io::Result<[[usize; USERS]; 2]> {
        let (mut tokens, mut ats) = ([[1; USERS]; 2], [0; USERS]);
        if busy {
            (0..2).for_each(|side| (0..USERS).for_each(|place| tokens[side][place] = text(side, place, 31 * (place + 1))));
        }
        for (side, user) in all() {
            (tokens[side][AT[user]], ats[AT[user]]) = (text(side, user, at), at);
        }
        twins.step(0, [embed(&checkpoint, &tokens[0])?, embed(&checkpoint, &tokens[1])?], [&ats; 2], times, seen)
    };
    let row = |blocks: &[Vec<u8>], block: usize, at: usize| -> Vec<f32> {
        halves(&blocks[block][at * ROW..(at + 1) * ROW]).into_iter().map(bf16::to_f32).collect()
    };
    let apart = |one: &[f32], two: &[f32]| {
        let (d, size) = one.iter().zip(two).fold((0f64, 0f64), |(d, size), (&a, &b)| (d + f64::from(a - b).powi(2), size + f64::from(a).powi(2)));
        (d / size).sqrt()
    };
    let (mut first, mut grown, mut steps, mut others) = (vec![Vec::new(); count + 1], vec![(0.0f64, 0.0f64, 0usize); count], 0, 0);
    for start in [0, 5, 20, 40, 60, 90, 120, 160, 200, 250] {
        let mut both = Vec::new();
        for busy in [false, true] {
            twins.reset().await?;
            for at in 0..start {
                normal(&mut twins, false, at, &mut times, None)?;
            }
            let mut seen = [Vec::new(), Vec::new()];
            let next = normal(&mut twins, busy, start, &mut times, Some(&mut seen))?;
            both.push((seen, next));
        }
        for (side, user) in all() {
            let far: Vec<f64> = (0..count).map(|block| apart(&row(&both[0].0[side], block, AT[user]), &row(&both[1].0[side], block, AT[user]))).collect();
            let at = far.iter().position(|&d| d != 0.0).unwrap_or(count);
            first[at].push((far.get(at).copied().unwrap_or(0.0), far[count - 1]));
            for block in at..count {
                let to = &mut grown[block];
                *to = (to.0 + far[block], to.1.max(far[block]), to.2 + 1);
            }
            steps += 1;
            others += usize::from(both[0].1[side][AT[user]] != both[1].1[side][AT[user]]);
        }
    }
    let mut report = vec![(format!("other best tokens of {steps}"), others as f64), ("users without any difference".into(), first[count].len() as f64)];
    for (block, found) in first[..count].iter().enumerate().filter(|(_, found)| !found.is_empty()) {
        let most = |of: fn(&(f64, f64)) -> f64| found.iter().map(of).fold(0.0, f64::max);
        report.push((format!("block {block}: {} users first differ here; the most there {:.1e}, the most at the end", found.len(), most(|f| f.0)), most(|f| f.1)));
    }
    for (block, (sum, most, n)) in grown.into_iter().enumerate().filter(|(_, grown)| grown.2 > 0) {
        report.push((format!("after block {block}: {n} users differ, mean {:.1e}, most", sum / n as f64), most));
    }
    Ok(report)
}

/// Where a user's numbers part from those it has alone, over 300 normal steps: with neighbours who have texts of their own
/// from the start; and, for the measure, alone again but with the last bit of one value of its 50th token's embedding
/// turned. By user the first step and block that differ, in how many values and how far; and for both what becomes of it
/// over the last 200 steps.
pub async fn check_parting(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const END: usize = 300;
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let checkpoint = Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?;
    let texts = guesses(Path::new(&need("NEMO_GUESSES")?))?;
    let count = shapes(&checkpoint.pattern)?.len();
    let mut twins = pair::Twins::load(device, &checkpoint, CHECK_PAGES)?;
    const AT: [usize; SEATS] = [3, 0, 14, 9];
    const ROW: usize = STREAMS * HIDDEN * 2;
    let text = |side: usize, seat: usize, at: usize| { let text = &texts[(seat + side) % texts.len()].2; text[at % text.len()] };
    let all = || (0..2).flat_map(|side| (0..SEATS).map(move |user| (side, user)));
    let mut times = [Times::queued(), Times::queued()];
    let apart = |one: &[u8], two: &[u8]| {
        let (one, two) = (halves(one), halves(two));
        let (d, size) = one.iter().zip(&two).fold((0f64, 0f64), |(d, size), (a, b)| (d + f64::from(a.to_f32() - b.to_f32()).powi(2), size + f64::from(a.to_f32()).powi(2)));
        (d / size).sqrt()
    };
    // Alone: of every step and user all blocks' streams, and the best token.
    let mut alone: Vec<Vec<(Vec<Vec<u8>>, usize)>> = Vec::new();
    let mut report = Vec::new();
    for (run, what) in ["alone", "neighbours", "a bit turned"].into_iter().enumerate() {
        twins.reset().await?;
        let mut first: Vec<Option<String>> = vec![None; 2 * SEATS];
        let (mut sum, mut most, mut others, mut n) = (0.0, 0.0f64, 0, 0);
        for at in 0..END {
            let (mut tokens, mut ats) = ([[1; USERS]; 2], [0; USERS]);
            if run == 1 {
                (0..2).for_each(|side| (0..USERS).for_each(|place| tokens[side][place] = text(side, place, at + 31 * (place + 1))));
                ats = [at; USERS];
            }
            for (side, user) in all() {
                (tokens[side][AT[user]], ats[AT[user]]) = (text(side, user, at), at);
            }
            let mut streams = [embed(&checkpoint, &tokens[0])?, embed(&checkpoint, &tokens[1])?];
            if run == 2 && at == 50 {
                all().for_each(|(side, user)| streams[side][AT[user] * ROW + 200] ^= 1);
            }
            let mut seen = [Vec::new(), Vec::new()];
            let next = twins.step(0, streams, [&ats; 2], &mut times, Some(&mut seen))?;
            let own: Vec<(Vec<Vec<u8>>, usize)> = all().map(|(side, user)| {
                let row = AT[user] * ROW..(AT[user] + 1) * ROW;
                (seen[side].iter().map(|block| block[row.clone()].to_vec()).collect(), next[side][AT[user]])
            }).collect();
            if run == 0 {
                alone.push(own);
                continue;
            }
            for (who, (own, quiet)) in own.iter().zip(&alone[at]).enumerate() {
                if first[who].is_none() && let Some(block) = (0..count).find(|&block| own.0[block] != quiet.0[block]) {
                    let (a, b) = (halves(&own.0[block]), halves(&quiet.0[block]));
                    let values = a.iter().zip(&b).filter(|(a, b)| a != b).count();
                    let steps = a.iter().zip(&b).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap_or(0);
                    let (here, end) = (apart(&quiet.0[block], &own.0[block]), apart(&quiet.0[count - 1], &own.0[count - 1]));
                    first[who] = Some(format!("step {at}, block {block}: {values} of {} values by {steps} last places at most, {here:.1e} apart; after the last block", a.len()));
                    report.push((format!("{what}, user {who}: {}", first[who].as_deref().unwrap_or_default()), end));
                }
                if at >= 100 {
                    let d = apart(&quiet.0[count - 1], &own.0[count - 1]);
                    (sum, most, n) = (sum + d, most.max(d), n + 1);
                    others += usize::from(own.1 != quiet.1);
                }
            }
        }
        if run > 0 {
            report.push((format!("{what}: users that part"), first.iter().flatten().count() as f64));
            report.push((format!("{what}: steps 100 to {END}, mean distance after the last block"), sum / n as f64));
            report.push((format!("{what}: the largest"), most));
            report.push((format!("{what}: other best tokens of {n}"), others as f64));
        }
    }
    Ok(report)
}

/// Row `at` of BF16 rows.
fn row_of(rows: &[u8], at: usize) -> Vec<f32> {
    halves(&rows[at * HIDDEN * 2..(at + 1) * HIDDEN * 2]).into_iter().map(bf16::to_f32).collect()
}

/// The texts of `draft_acceptance.py`: the name, the prompt's length, and the prompt with the answer.
fn guesses(file: &Path) -> io::Result<Vec<(String, usize, Vec<usize>)>> {
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(file)?).map_err(io::Error::other)?;
    let mut texts = Vec::new();
    for (name, text) in json.as_object().ok_or_else(|| io::Error::other("no texts"))? {
        let of = |what: &str| -> Vec<usize> {
            text[what].as_array().into_iter().flatten().filter_map(|token| token.as_u64()).map(|token| token as usize).collect()
        };
        let (prompt, answer) = (of("prompt"), of("answer"));
        texts.push((name.clone(), prompt.len(), [prompt, answer].concat()));
    }
    Ok(texts)
}

/// The draft layer on the greedy answers of `NEMO_GUESSES` (json: name, then `prompt` and `answer`): the model reads a text
/// a token a step, and after every step three guesses, each after the text's own tokens, as `draft_acceptance.py` counts
/// them on the host. How many of the answer's tokens the guesses of each depth hit, and what a guess takes. User `u` of
/// either chip has text `u`, the second chip's the other way round.
pub async fn check_guess(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let checkpoint = Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?;
    let mut texts = guesses(Path::new(&need("NEMO_GUESSES")?))?;
    texts.truncate(USERS);
    let mut twins = pair::Twins::load(device, &checkpoint, CHECK_PAGES)?;
    twins.load_draft(&checkpoint, DEPTH - 1)?;
    let longest = texts.iter().map(|text| text.2.len()).max().unwrap_or(0);
    let who = |side: usize, user: usize| -> Option<usize> {
        let user = if side == 0 { user } else { USERS - 1 - user };
        (user < texts.len()).then_some(user)
    };
    // The token `at` of a user, or any.
    let token = |side: usize, user: usize, at: usize| who(side, user).and_then(|text| texts[text].2.get(at).copied()).unwrap_or(1);
    let mut hits = vec![[[0usize; 2]; 3]; texts.len()];
    let (mut steps, mut guesses) = ([Times::queued(), Times::queued()], [Times::new(), Times::new()]);
    let mut spent = 0.0;
    for step in 0..longest - 1 {
        let row = |ahead: usize| [0, 1].map(|side| std::array::from_fn::<_, USERS, _>(|user| token(side, user, step + ahead)));
        let [one, two] = row(0).map(|tokens| embed(&checkpoint, &tokens));
        twins.step(0, [one?, two?], [&[step; USERS]; 2], &mut steps, None)?;
        for depth in 0..3 {
            let started = Instant::now();
            let said = twins.guess(&checkpoint, row(depth + 1), [&[step + depth; USERS]; 2], [&std::array::from_fn(|user| user as u32); 2], &mut guesses)?;
            spent += started.elapsed().as_secs_f64();
            for (side, user) in (0..2).flat_map(|side| (0..USERS).map(move |user| (side, user))) {
                let Some(text) = who(side, user) else { continue };
                let (_, prompt, tokens) = &texts[text];
                // As the host counts: the steps from the prompt's last token on that have all three tokens behind them.
                if (prompt - 1..tokens.len() - 4).contains(&step) && tokens[step + depth + 2] == said[side][user] {
                    hits[text][depth][side] += 1;
                }
            }
        }
    }
    let mut report = Vec::new();
    for ((name, prompt, tokens), hits) in texts.iter().zip(&hits) {
        let steps = (tokens.len() - 4 - (prompt - 1)) as f64;
        for (depth, hits) in hits.iter().enumerate() {
            for (side, &hits) in hits.iter().enumerate() {
                report.push((format!("{name}: guess {} right, percent, chip {side}", depth + 1), 100.0 * hits as f64 / steps));
            }
        }
    }
    report.push(("ms a guess, one after the other".into(), spent * 1e3 / (3 * (longest - 1)) as f64));
    Ok(report)
}
