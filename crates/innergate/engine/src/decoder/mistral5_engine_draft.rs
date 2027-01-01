//! NemoChonk (Mistral 5) Nano's draft layer on two chips (innergate, 2027-01-01): it guesses the token after the next from
//! the next token and the row that the head read before it, and the one after from its own row. An attention with experts
//! like the model's ([`Block`]), with plain residuals, and an entry of its own ([`super::super::mistral5_draft_enter`]).
//! Its attention sees a user's latest tokens only ([`attn::RING`]): with 1,024 of them it guessed as well as with all.

use super::super::mistral5_draft_enter::{self as enter, draft_enter16};
use super::super::mistral5_layer_pair as shared;
use super::pair::{Common, Half};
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
        })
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
        times.push(("a guess's tokens to the chip", started.elapsed().as_secs_f64() * 1e6));
        let rows = head.rows.alias(..ROWS16).map_err(other)?;
        let (linear, norm): (enter::Weights, RowsHidden) = (tensor(&draft.linear)?, tensor(&draft.hidden)?);
        let (hidden, mut both) = (tensor(&rows)?, tensor(&draft.both)?);
        let mut streams: enter::Streams = tensor(&room.streams.0)?;
        timed!(times, "draft's entry", draft_enter16, (&mut *chip, &linear, &norm, &hidden, &mut both, &mut streams));
        draft.block.mix(chip, room, 0, &positions, false, times).await?;
        let Forward::Moe(moe, ..) = &draft.block.forward else { unreachable!("made so") };
        shared::gather(seat, &common.between, times).await?;
        shared::run(seat, moe, &room.moe, &common.between, &room.rows, times).await?;
        shared::end(seat, moe, &room.moe, &common.between, &room.result, times).await?;
        draft.block.add(&mut seat.chip, room, times).await?;
        draft.out.run(&mut seat.chip, &room.streams.0, &rows, times).await?;
        stage.top(&mut seat.chip, times).await
    }
}

/// The draft layer on the greedy answers of `NEMO_GUESSES` (json: name, then `prompt` and `answer`): the model reads a text
/// a token a step, and after every step three guesses, each after the text's own tokens, as `draft_acceptance.py` counts
/// them on the host. How many of the answer's tokens the guesses of each depth hit, and what a guess takes. User `u` of
/// either chip has text `u`, the second chip's the other way round.
pub async fn check_guess(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let need = |name: &str| std::env::var(name).map_err(|_| io::Error::other(format!("{name} is not set")));
    let checkpoint = Checkpoint::open(Path::new(&need("NEMO_MODEL")?))?;
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(need("NEMO_GUESSES")?)?).map_err(io::Error::other)?;
    let mut texts: Vec<(String, usize, Vec<usize>)> = Vec::new();
    for (name, text) in json.as_object().ok_or_else(|| io::Error::other("no texts"))? {
        let of = |what: &str| -> Vec<usize> {
            text[what].as_array().into_iter().flatten().filter_map(|token| token.as_u64()).map(|token| token as usize).collect()
        };
        let (prompt, answer) = (of("prompt"), of("answer"));
        texts.push((name.clone(), prompt.len(), [prompt, answer].concat()));
    }
    texts.truncate(USERS);
    let mut twins = pair::Twins::load(device, &checkpoint, CHECK_PAGES)?;
    twins.load_draft(&checkpoint)?;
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
