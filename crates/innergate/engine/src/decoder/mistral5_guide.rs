//! What a grammar lets a user of NemoChonk (Mistral 5) say next (innergate, 2027-01-01), for JSON answers and forced tool
//! calls. The chips step ahead of vLLM, so its own masks come too late: every such user brings a [`Guide`], which a thread
//! of its own asks after every token. A token is the next step's input at once, and what may follow it is needed only
//! when that step ends, so the chips wait for no mask that takes less than a step.

use super::mistral5_sample::Allowed;
use std::io;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// A user's grammar. A mask has a bit a token, as [`Allowed::new`] takes it; none: anything may come.
pub trait Guide: Send {
    /// What may come first.
    fn first(&mut self) -> io::Result<Option<Vec<u8>>>;
    /// What may come after `token`.
    fn after(&mut self, token: usize) -> io::Result<Option<Vec<u8>>>;
}

/// No mask takes this long unless the thread hangs.
const PATIENCE: Duration = Duration::from_secs(60);

enum Next {
    Asked,
    Is(Option<Arc<Allowed>>),
    Failed(String),
}

/// A user's guide and what it said last.
pub(super) struct Guided {
    guide: Mutex<Box<dyn Guide>>,
    next: Mutex<Next>,
    said: Condvar,
}

impl std::fmt::Debug for Guided {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Guided")
    }
}

/// The same user's.
impl PartialEq for Guided {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Guided {
    pub(super) fn new(guide: Box<dyn Guide>) -> Arc<Self> {
        Arc::new(Self { guide: Mutex::new(guide), next: Mutex::new(Next::Asked), said: Condvar::new() })
    }

    fn next(&self) -> MutexGuard<'_, Next> {
        self.next.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the last question has its answer: before the first, a user gets no place, since a grammar may take long to
    /// make and all users step together.
    pub(super) fn ready(&self) -> bool {
        !matches!(*self.next(), Next::Asked)
    }

    /// What may come next, once it is known. A guide that failed lets anything come: vLLM's own grammar refuses the token
    /// and ends this one request, and the others go on.
    pub(super) fn allowed(&self) -> io::Result<Option<Arc<Allowed>>> {
        let (next, late) = (self.said)
            .wait_timeout_while(self.next(), PATIENCE, |next| matches!(next, Next::Asked))
            .unwrap_or_else(PoisonError::into_inner);
        match &*next {
            Next::Asked => Err(io::Error::other(format!("a grammar said nothing for {:?}", late.timed_out().then_some(PATIENCE)))),
            Next::Is(allowed) => Ok(allowed.clone()),
            Next::Failed(_) => Ok(None),
        }
    }

    fn ask(&self, token: Option<usize>, tokens: usize) {
        if matches!(*self.next(), Next::Failed(_)) {
            return;
        }
        let asked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut guide = self.guide.lock().unwrap_or_else(PoisonError::into_inner);
            match token {
                Some(token) => guide.after(token),
                None => guide.first(),
            }
        }));
        let next = match asked.unwrap_or_else(|_| Err(io::Error::other("it panicked"))) {
            Ok(None) => Next::Is(None),
            Ok(Some(mask)) => match Allowed::new(&mask, tokens) {
                Some(allowed) => Next::Is(Some(Arc::new(allowed))),
                None => Next::Failed(format!("a mask of {} bytes for {tokens} tokens", mask.len())),
            },
            Err(error) => Next::Failed(error.to_string()),
        };
        if let Next::Failed(why) = &next {
            eprintln!("nemochonk: a grammar failed: {why}");
        }
        *self.next() = next;
        self.said.notify_all();
    }
}

/// The way to the thread that asks the guides, in order; it ends when every copy of this has gone.
#[derive(Clone)]
pub(super) struct Asker(Sender<(Arc<Guided>, Option<usize>)>);

impl Asker {
    /// `tokens`: of the vocabulary. `told` is called after every answer.
    pub(super) fn start(tokens: usize, told: impl Fn() + Send + 'static) -> io::Result<Self> {
        let (to, from): (_, Receiver<(Arc<Guided>, Option<usize>)>) = channel();
        std::thread::Builder::new().name("nemo-grammars".into()).spawn(move || {
            for (guided, token) in from {
                guided.ask(token, tokens);
                told();
            }
        })?;
        Ok(Self(to))
    }

    /// Asks what may come first, or after `token`, once the last answer is there.
    pub(super) fn ask(&self, guided: &Arc<Guided>, token: Option<usize>) {
        let mut next = guided.next();
        if !matches!(*next, Next::Failed(_)) {
            *next = Next::Asked;
        }
        drop(next);
        let _ = self.0.send((guided.clone(), token));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    /// Lets only the token after the last come; fails after 5, takes its time before.
    struct Counts;

    fn only(token: usize) -> io::Result<Option<Vec<u8>>> {
        let mut mask = vec![0u8; 8];
        mask[token / 8] |= 1 << (token % 8);
        Ok(Some(mask))
    }

    impl Guide for Counts {
        fn first(&mut self) -> io::Result<Option<Vec<u8>>> {
            std::thread::sleep(Duration::from_millis(30));
            only(0)
        }

        fn after(&mut self, token: usize) -> io::Result<Option<Vec<u8>>> {
            std::thread::sleep(Duration::from_millis(2));
            match token {
                5 => Err(io::Error::other("no more")),
                7 => panic!("seven"),
                8 => Ok(Some(vec![0; 3])),
                _ => only(token + 1),
            }
        }
    }

    #[test]
    fn mistral5_guide_answers_in_order_and_fails_alone() {
        let told = Arc::new(AtomicUsize::new(0));
        let count = told.clone();
        let asker = Asker::start(64, move || { count.fetch_add(1, SeqCst); }).unwrap();
        let (one, two) = (Guided::new(Box::new(Counts)), Guided::new(Box::new(Counts)));
        assert!(!one.ready());
        asker.ask(&one, None);
        asker.ask(&two, None);
        for token in 0..5 {
            for user in [&one, &two] {
                let allowed = user.allowed().unwrap().unwrap();
                assert!((0..64).all(|other| allowed.has(other) == (other == token)));
                assert!(user.ready());
                asker.ask(user, Some(token));
            }
        }
        // Nobody asks again before the last answer.
        for user in [&one, &two] {
            assert!(user.allowed().unwrap().unwrap().has(5));
        }
        // The one fails and lets anything come from then on, whatever it is asked; the other goes on.
        asker.ask(&one, Some(5));
        assert_eq!(one.allowed().unwrap(), None);
        asker.ask(&one, Some(1));
        assert_eq!(one.allowed().unwrap(), None);
        asker.ask(&two, Some(9));
        assert!(two.allowed().unwrap().unwrap().has(10));
        for bad in [7, 8] {
            let guided = Guided::new(Box::new(Counts));
            asker.ask(&guided, Some(bad));
            assert_eq!(guided.allowed().unwrap(), None);
        }
        assert!(one != two && told.load(SeqCst) > 12);
    }
}
