//! A background thread that says when its work ends, so that [`Cloud::shutdown`](super::Cloud::shutdown) can wait for
//! it without asking again and again.

use std::convert::Infallible;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError, channel};
use std::time::Instant;

/// The work of a named thread. It has ended once it returned or panicked and everything it held is dropped.
///
/// The thread is never joined: it may still run destructors of thread-locals, which nobody can wait for with a deadline.
pub(crate) struct Background {
    /// Nothing is ever sent. The thread holds the other side, so this disconnects when the work ends.
    ended: Receiver<Infallible>,
}

impl Background {
    pub fn spawn(name: String, work: impl FnOnce() + Send + 'static) -> std::io::Result<Background> {
        let (running, ended) = channel();
        std::thread::Builder::new().name(name).spawn(move || {
            // Dropped after the work, also when the work panics.
            let _running = running;
            work();
        })?;
        Ok(Background { ended })
    }

    pub fn has_ended(&self) -> bool {
        self.ended.try_recv() == Err(TryRecvError::Disconnected)
    }

    /// Waits for the work and returns true once it has ended. At `deadline` it is left running and this is false.
    pub fn ends_by(&self, deadline: Instant) -> bool {
        let left = deadline.saturating_duration_since(Instant::now());
        self.ended.recv_timeout(left) == Err(RecvTimeoutError::Disconnected)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn spawn(work: impl FnOnce() + Send + 'static) -> Background {
        Background::spawn("folo-test".into(), work).unwrap()
    }

    #[test]
    fn work_is_waited_for_until_it_ends_panics_or_the_deadline_passes() {
        let later = || Instant::now() + Duration::from_secs(30);
        let t0 = Instant::now();
        assert!(spawn(|| {}).ends_by(later()));
        assert!(spawn(|| std::panic::resume_unwind(Box::new("on purpose"))).ends_by(later()));
        assert!(t0.elapsed() < Duration::from_secs(20), "ended work must not use up the deadline");

        let (release, held) = channel::<()>();
        let stuck = spawn(move || {
            let _ = held.recv();
        });
        assert!(!stuck.has_ended() && !stuck.ends_by(Instant::now()));
        drop(release);
        assert!(stuck.ends_by(later()) && stuck.has_ended());
    }

    /// Waits in the thread's own clean-up, after its work, for as long as the test holds the other side.
    struct SlowCleanUp(Receiver<()>);

    impl Drop for SlowCleanUp {
        fn drop(&mut self) {
            let _ = self.0.recv_timeout(Duration::from_secs(20));
        }
    }

    thread_local! {
        static CLEAN_UP: std::cell::RefCell<Option<SlowCleanUp>> = const { std::cell::RefCell::new(None) };
    }

    #[test]
    fn a_thread_that_hangs_after_its_work_is_not_waited_for() {
        let (release, held) = channel();
        let t0 = Instant::now();
        let thread = spawn(move || CLEAN_UP.set(Some(SlowCleanUp(held))));
        assert!(thread.ends_by(Instant::now() + Duration::from_secs(30)));
        assert!(t0.elapsed() < Duration::from_secs(10), "waited for the thread's clean-up");
        drop(release);
    }
}
