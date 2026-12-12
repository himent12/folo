//! One batch's calls ([`ask`]): at most [`MAX_CALLS`] model calls, whatever made the first one fail, and every
//! call's usage counted whatever the outcome.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use folo_api::LabelUsage;

use super::agent::{Agent, AgentError, AgentRequest, CALL_TIMEOUT, Failure, POLL};
use super::faults::{fault_hint, retry_after};

/// Removes a temporary scratch directory when dropped.
pub(crate) struct ScratchDir(pub PathBuf);

impl ScratchDir {
    pub(crate) fn create(path: PathBuf) -> std::io::Result<Self> {
        std::fs::create_dir_all(&path)?;
        Ok(Self(path))
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Shared soft-failure / fatal-abort / cancellation tracker for parallel agent batch runs.
pub(crate) struct BatchState {
    pub cancel: Arc<AtomicBool>,
    soft_failures: AtomicU32,
    fatal: Mutex<Option<(String, Option<String>)>>,
}

impl BatchState {
    pub(crate) fn new(cancel: Arc<AtomicBool>) -> Self {
        Self { cancel, soft_failures: AtomicU32::new(0), fatal: Mutex::new(None) }
    }

    pub(crate) fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub(crate) fn fail(&self, why: String, hint: Option<String>) {
        self.fatal.lock().unwrap().get_or_insert((why, hint));
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub(crate) fn soft_failure(&self, why: &str, hint: Option<String>) {
        let max = super::run::MAX_SOFT_FAILURES;
        if self.soft_failures.fetch_add(1, Ordering::Relaxed) + 1 >= max {
            self.fail(format!("{max} calls in a row failed; the last one: {why}"), hint);
        }
    }

    pub(crate) fn take_fatal(&self) -> Option<(String, Option<String>)> {
        self.fatal.lock().unwrap().take()
    }

    /// Runs [`ask`] and classifies soft vs. fatal failures; returns `None` when cancelled or fatal.
    pub(crate) fn ask_batch<T>(
        &self,
        agent: &dyn Agent,
        (req, backoff): (&AgentRequest<'_>, Duration),
        usage: &mut LabelUsage,
        read: impl FnMut(&str) -> Result<T, String>,
        mut on_again: impl FnMut(&str, Option<Duration>),
        after_ask: impl FnOnce(),
    ) -> Option<Result<T, String>> {
        let on = |ev: Event<'_>| match ev {
            Event::Unreadable(why) => self.soft_failure(why, agent.hint(why)),
            Event::Again { why, wait } => on_again(why, wait),
        };
        let raw = ask(agent, req, backoff, usage, read, on);
        after_ask();
        let (soft, fatal) = match raw {
            Ok(v) => {
                self.soft_failures.store(0, Ordering::Relaxed);
                return Some(Ok(v));
            }
            Err(BatchError::Cancelled) => return None,
            Err(BatchError::Unreadable(why)) => return Some(Err(why)),
            Err(BatchError::Timeout) => {
                let w = format!(
                    "{} did not answer within {} s",
                    agent.id().display_name(),
                    CALL_TIMEOUT.as_secs()
                );
                (Some((w.clone(), agent.hint(&w))), None)
            }
            Err(BatchError::Transient(f)) => (Some((f.shown(), failure_hint(agent, &f))), None),
            Err(BatchError::Failed(f)) => (None, Some((f.shown(), failure_hint(agent, &f)))),
            Err(BatchError::Unavailable(w)) => {
                let h = agent.hint(&w);
                (None, Some((w, h)))
            }
        };
        if let Some((why, hint)) = soft {
            self.soft_failure(&why, hint);
            return Some(Err(why));
        }
        if let Some((why, hint)) = fatal {
            self.fail(why, hint);
        }
        None
    }
}

/// The most model calls one batch may make, all reasons together.
pub const MAX_CALLS: u32 = 2;

/// What [`ask`] tells its caller as it goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event<'a> {
    /// A reply could not be read: why (every such reply, the last one too).
    Unreadable(&'a str),
    /// The batch is asked once more: why, and the wait first (`Some` after a passing fault).
    Again { why: &'a str, wait: Option<Duration> },
}

/// Why a batch got no answer.
#[derive(Clone, Debug, PartialEq)]
pub enum BatchError {
    /// The cancel switch was set (during a call or the wait before the next).
    Cancelled,
    /// A call did not answer within its deadline.
    Timeout,
    /// The CLI could not be started, or said something FOLO does not understand.
    Unavailable(String),
    /// A failure another call would only repeat (not signed in, an unknown model, a limit): the run ends.
    Failed(Failure),
    /// A passing fault on the last call the batch may make.
    Transient(Failure),
    /// The last reply the batch may get could not be read: why.
    Unreadable(String),
}

/// Asks `agent` about one batch, retrying at most once on a passing fault or unreadable reply.
pub fn ask<T>(
    agent: &dyn Agent,
    req: &AgentRequest<'_>,
    backoff: Duration,
    used: &mut LabelUsage,
    mut read: impl FnMut(&str) -> Result<T, String>,
    mut on: impl FnMut(Event<'_>),
) -> Result<T, BatchError> {
    let cancelled = || req.cancel.load(Ordering::Relaxed);
    for call in 1..=MAX_CALLS {
        if cancelled() {
            return Err(BatchError::Cancelled);
        }
        let last = call == MAX_CALLS;
        match agent.label(req) {
            Ok(reply) => {
                used.add(&reply.usage);
                match read(&reply.text) {
                    Ok(answer) => return Ok(answer),
                    Err(why) => {
                        on(Event::Unreadable(&why));
                        if last || cancelled() {
                            return Err(BatchError::Unreadable(why));
                        }
                        on(Event::Again { why: &why, wait: None });
                    }
                }
            }
            Err(AgentError::Failed(failure)) => {
                used.add(&failure.used);
                if !failure.is_transient() {
                    return Err(BatchError::Failed(failure));
                }
                if last {
                    return Err(BatchError::Transient(failure));
                }
                let wait = retry_after(&failure.message).map_or(backoff, |asked| asked.max(backoff));
                on(Event::Again { why: &failure.shown(), wait: Some(wait) });
                let until = Instant::now() + wait;
                while Instant::now() < until {
                    if cancelled() {
                        return Err(BatchError::Cancelled);
                    }
                    #[cfg(test)]
                    IN_WAIT.with(|told| told.borrow().as_ref().map(|tx| tx.send(())));
                    std::thread::sleep(POLL.min(until.saturating_duration_since(Instant::now())));
                }
            }
            Err(AgentError::Timeout(spent)) => {
                used.add(&spent);
                return Err(BatchError::Timeout);
            }
            Err(AgentError::Cancelled(spent)) => {
                used.add(&spent);
                return Err(BatchError::Cancelled);
            }
            Err(AgentError::Unavailable(why)) => return Err(BatchError::Unavailable(why)),
        }
    }
    unreachable!()
}

#[cfg(test)]
thread_local! {
    static IN_WAIT: std::cell::RefCell<Option<std::sync::mpsc::Sender<()>>> = const { std::cell::RefCell::new(None) };
}

/// What to do about `failure`: the hint its own status gives, else the agent's ([`Agent::hint`]).
pub fn failure_hint(agent: &dyn Agent, failure: &Failure) -> Option<String> {
    let message = &failure.message;
    match failure.status {
        Some(status) => fault_hint(message, Some(status))
            .or_else(|| agent.hint(message).filter(|hint| fault_hint(message, None).as_ref() != Some(hint))),
        None => agent.hint(message),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    use folo_api::{LabelAgent, LabelAgentId, LabelEffort};

    use super::*;
    use crate::label::agent::{AgentReply, test_req};
    use crate::label::faults::BUSY;

    #[derive(Clone, Copy)]
    enum Step {
        Fail(&'static str),
        Reply(&'static str),
        Timeout,
    }
    struct Scripted(Mutex<Vec<Step>>, AtomicUsize, fn(&str) -> Option<String>);

    impl Agent for Scripted {
        fn id(&self) -> LabelAgentId {
            LabelAgentId::Claude
        }
        fn info(&self) -> LabelAgent {
            unreachable!()
        }
        fn default_batch(&self) -> usize {
            1
        }
        fn label(&self, _: &AgentRequest<'_>) -> Result<AgentReply, AgentError> {
            self.1.fetch_add(1, Ordering::SeqCst);
            let u = used(1);
            match self.0.lock().unwrap().pop() {
                Some(Step::Fail(w)) => Err(AgentError::Failed(Failure { used: u, ..Failure::new(w) })),
                Some(Step::Timeout) => Err(AgentError::Timeout(u)),
                Some(Step::Reply(t)) => Ok(AgentReply { text: t.into(), usage: u }),
                None => Ok(AgentReply { text: "{}".into(), usage: u }),
            }
        }
        fn hint(&self, m: &str) -> Option<String> {
            (self.2)(m)
        }
    }

    fn used(calls: u64) -> LabelUsage {
        LabelUsage { calls, input_tokens: 100 * calls, ..Default::default() }
    }
    const WAIT: Duration = Duration::from_millis(30);
    const OV: &str = "API Error: 529 Overloaded";

    struct Out {
        res: Result<String, BatchError>,
        n: usize,
        u: LabelUsage,
        ev: Vec<String>,
        waits: Vec<Option<Duration>>,
        took: Duration,
    }

    fn run(steps: &[Step], stop_in_wait: bool) -> Out {
        let rev: Vec<_> = steps.iter().rev().copied().collect();
        let agent = Scripted(Mutex::new(rev), AtomicUsize::new(0), |_| None);
        let (cancel, schema) = (AtomicBool::new(false), serde_json::json!({}));
        let req = test_req(Path::new("."), &[], None, LabelEffort::Low, &schema, &cancel);
        let (mut u, mut ev, mut waits, t0) = (LabelUsage::default(), Vec::new(), Vec::new(), Instant::now());
        let read = |t: &str| if t == "{}" { Ok(t.to_string()) } else { Err(format!("unreadable: {t}")) };
        let on = |e: Event<'_>| {
            if let Event::Again { wait, .. } = e {
                waits.push(wait);
            }
            ev.push(format!("{e:?}"));
        };
        let res = std::thread::scope(|scope| {
            if stop_in_wait {
                let (tx, rx) = std::sync::mpsc::channel();
                IN_WAIT.with(|t| *t.borrow_mut() = Some(tx));
                let c = &cancel;
                scope.spawn(move || {
                    if rx.recv().is_ok() {
                        c.store(true, Ordering::SeqCst);
                    }
                });
            }
            let r = ask(&agent, &req, WAIT, &mut u, read, on);
            IN_WAIT.with(|t| t.borrow_mut().take());
            r
        });
        Out { res, n: agent.1.load(Ordering::SeqCst), u, ev, waits, took: t0.elapsed() }
    }

    #[test]
    fn ask_retries_usage_and_reported_status_hints() {
        let a = run(&[Step::Fail(OV)], false);
        assert!(a.res == Ok("{}".into()) && a.n == 2 && a.u == used(2) && a.took >= WAIT);
        assert!(a.ev.len() == 1 && a.ev[0].contains("Again"));

        let f503 = Failure { used: used(1), ..Failure::new("status 503 again") };
        let f_login = Failure { used: used(1), ..Failure::new("Please run /login") };
        let f_lim = Failure { used: used(1), ..Failure::new("You've hit your session limit") };
        let f_ov = Failure { used: used(1), ..Failure::new(OV) };
        let unr = |s: &str| Err(BatchError::Unreadable(format!("unreadable: {s}")));
        for (steps, want_res, n, ev_n, unr_n) in [
            (
                &[Step::Fail(OV), Step::Fail("status 503 again")][..],
                Err(BatchError::Transient(f503)),
                2,
                1,
                0,
            ),
            (&[Step::Fail(OV), Step::Fail("Please run /login")], Err(BatchError::Failed(f_login)), 2, 1, 0),
            (&[Step::Fail("You've hit your session limit")], Err(BatchError::Failed(f_lim)), 1, 0, 0),
            (&[Step::Fail(OV), Step::Reply("garbage"), Step::Fail(OV)], unr("garbage"), 2, 2, 1),
            (
                &[Step::Reply("garbage"), Step::Fail(OV), Step::Reply("{}")],
                Err(BatchError::Transient(f_ov)),
                2,
                2,
                1,
            ),
            (&[Step::Reply("garbage"), Step::Reply("still garbage")], unr("still garbage"), 2, 3, 2),
            (&[Step::Fail(OV), Step::Timeout], Err(BatchError::Timeout), 2, 1, 0),
        ] {
            let a = run(steps, false);
            let got_unr = a.ev.iter().filter(|e| e.starts_with("Unreadable(")).count();
            assert_eq!((a.res, a.n, a.u, a.ev.len(), got_unr), (want_res, n, used(n as u64), ev_n, unr_n));
        }
        let a = run(&[Step::Fail("Rate limit reached. Please try again in 0.2s.")], false);
        assert!(a.res.is_ok() && a.n == 2 && a.took >= Duration::from_millis(200));
        let a = run(&[Step::Fail("Rate limit reached. Please try again in 30s.")], true);
        assert_eq!((a.res, a.n, a.u), (Err(BatchError::Cancelled), 1, used(1)));
        assert!(a.waits == [Some(Duration::from_secs(30))] && a.took < Duration::from_secs(5));

        let own = Scripted(Mutex::default(), AtomicUsize::new(0), |_| Some("the agent's own".into()));
        let by_text = Scripted(Mutex::default(), AtomicUsize::new(0), |m| {
            fault_hint(m, None).or_else(|| m.contains("model").then(|| "pick another".into()))
        });
        let f = Failure { status: Some(503), ..Failure::new("upstream failed after processing 503 tokens") };
        assert!(f.is_transient() && failure_hint(&own, &f).as_deref() == Some(BUSY));
        let f_none = Failure { status: None, ..f };
        assert!(!f_none.is_transient() && failure_hint(&own, &f_none).as_deref() == Some("the agent's own"));
        let f400 = Failure { status: Some(400), ..Failure::new("API Error: 503 Service Unavailable") };
        assert!(!f400.is_transient() && failure_hint(&by_text, &f400).is_none());
        assert_eq!(failure_hint(&by_text, &Failure { status: None, ..f400 }).as_deref(), Some(BUSY));
        let f404 = Failure { status: Some(404), ..Failure::new("no such model") };
        assert_eq!(failure_hint(&by_text, &f404).as_deref(), Some("pick another"));
        let long = Failure::new(format!("{} API Error: 529 Overloaded", "x".repeat(5000)));
        assert!(
            long.is_transient() && long.shown().chars().count() <= folo_api::codes::MAX_MESSAGE_CHARS + 1
        );
    }
}
