//! One batch's calls ([`ask`]): at most [`MAX_CALLS`] model calls, whatever made the first one fail, and every
//! call's usage counted whatever the outcome.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use folo_api::LabelUsage;

use super::agent::{Agent, AgentError, AgentRequest, Failure, POLL};
use super::faults::{fault_hint, retry_after};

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

        let a = run(&[Step::Fail(OV), Step::Fail("status 503 again")], false);
        let f503 = Failure { used: used(1), ..Failure::new("status 503 again") };
        assert_eq!((a.res, a.n, a.u), (Err(BatchError::Transient(f503)), 2, used(2)));

        let a = run(&[Step::Fail(OV), Step::Fail("Please run /login")], false);
        assert!(matches!(a.res, Err(BatchError::Failed(f)) if f.message == "Please run /login"));
        assert_eq!((a.n, a.u), (2, used(2)));

        let a = run(&[Step::Fail("You've hit your session limit")], false);
        assert!(matches!(a.res, Err(BatchError::Failed(_))) && a.n == 1 && a.ev.is_empty());

        let a = run(&[Step::Fail("Rate limit reached. Please try again in 0.2s.")], false);
        assert!(a.res.is_ok() && a.n == 2 && a.took >= Duration::from_millis(200));

        let a = run(&[Step::Fail(OV), Step::Reply("garbage"), Step::Fail(OV)], false);
        assert_eq!(
            (a.res, a.n, a.u),
            (Err(BatchError::Unreadable("unreadable: garbage".into())), 2, used(2))
        );

        let a = run(&[Step::Reply("garbage"), Step::Fail(OV), Step::Reply("{}")], false);
        assert!(matches!(a.res, Err(BatchError::Transient(_))) && a.n == 2 && a.ev.len() == 2);

        let a = run(&[Step::Reply("garbage"), Step::Reply("still garbage")], false);
        assert!(matches!(a.res, Err(BatchError::Unreadable(_))) && a.n == 2);
        assert_eq!(a.ev.iter().filter(|e| e.starts_with("Unreadable")).count(), 2);

        let a = run(&[Step::Fail(OV), Step::Timeout], false);
        assert_eq!((a.res, a.n, a.u), (Err(BatchError::Timeout), 2, used(2)));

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
