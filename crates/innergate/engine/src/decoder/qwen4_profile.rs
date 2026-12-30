//! Wall-time counters for the Qwen4 engine, on when `QWEN4_PROFILE` is set (innergate profiling):
//! `record(name, start)` adds the time since `start` under `name`; `report` prints and clears them.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static TOTALS: Mutex<BTreeMap<&'static str, (u64, f64)>> = Mutex::new(BTreeMap::new());

/// Whether profiling is on.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("QWEN4_PROFILE").is_some())
}

pub fn record(name: &'static str, start: Instant) {
    if on() {
        let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
        let entry = totals.entry(name).or_default();
        entry.0 += 1;
        entry.1 += start.elapsed().as_secs_f64();
    }
}

/// Prints every counter (count, total ms, mean us) per `tokens` tokens and clears them.
pub fn report(tokens: u64) {
    if !on() || tokens == 0 {
        return;
    }
    let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    let mut lines = vec![format!(
        "qwen4 profile over {tokens} tokens (per token: count, ms; mean us)"
    )];
    for (name, (count, seconds)) in totals.iter() {
        lines.push(format!(
            "  {name:<24} {:>8.1} {:>9.2} ms {:>9.1} us",
            *count as f64 / tokens as f64,
            seconds * 1e3 / tokens as f64,
            seconds * 1e6 / *count as f64
        ));
    }
    eprintln!("{}", lines.join("\n"));
    totals.clear();
    trace_stop();
}

static TRACE: Mutex<Option<tracing_chrometrace::Trace<std::fs::File>>> = Mutex::new(None);

/// With `QWEN4_TRACE=path` (and `FURIOSA_OPT_PROFILE=info`), records device spans as a Chrome trace
/// until the first [`report`]; call before the first launch.
pub fn trace_start() {
    use tracing_subscriber::prelude::*;
    let Some(path) = std::env::var_os("QWEN4_TRACE") else {
        return;
    };
    let Ok(file) = std::fs::File::create(path) else {
        return;
    };
    let (layer, trace) = tracing_chrometrace::ChromeLayer::with_writer(file);
    if tracing::subscriber::set_global_default(tracing_subscriber::registry().with(layer)).is_ok() {
        *TRACE.lock().unwrap_or_else(|e| e.into_inner()) = Some(trace);
    }
}

fn trace_stop() {
    TRACE.lock().unwrap_or_else(|e| e.into_inner()).take();
}

/// One line of detail (innergate prefill), printed when QWEN4_PREFILL_LOG is set.
pub fn note(what: &str, line: String) {
    if std::env::var_os("QWEN4_PREFILL_LOG").is_some() {
        eprintln!("qwen4 {what}: {line}");
    }
}

/// The last hand-over between two decode steps, for [`lap`].
static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);

/// Records the time since the previous call as `name` and starts the next stretch: the parts of the wait between two
/// decode steps, one after the other. A first call, or one more than 20 ms after the last (a step ran), only starts.
pub fn lap(name: &'static str) {
    let mut last = LAST.lock().unwrap();
    if let Some(start) = last.filter(|start| start.elapsed().as_millis() < 20) {
        record(name, start);
    }
    *last = Some(Instant::now());
}
