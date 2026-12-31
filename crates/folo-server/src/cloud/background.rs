//! A background thread that says when it ends, so that [`Cloud::shutdown`](super::Cloud::shutdown) can wait for it
//! without asking again and again.

use std::convert::Infallible;
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::thread::JoinHandle;
use std::time::Instant;

/// A named thread with an end that can be waited for up to a deadline, which [`JoinHandle`] cannot do.
pub(crate) struct Background {
    handle: JoinHandle<()>,
    /// Nothing is ever sent. The thread holds the other side, so this disconnects when the thread's work ends.
    ended: Receiver<Infallible>,
}

impl Background {
    pub fn spawn(name: String, work: impl FnOnce() + Send + 'static) -> std::io::Result<Background> {
        let (running, ended) = channel();
        let handle = std::thread::Builder::new().name(name).spawn(move || {
            // Dropped after the work, also when the work panics.
            let _running = running;
            work();
        })?;
        Ok(Background { handle, ended })
    }

    pub fn is_finished(&self) -> bool {
        self.handle.is_finished()
    }

    /// Waits for the thread and returns true once it has ended. At `deadline` it is left running and this is false.
    pub fn join_by(self, deadline: Instant) -> bool {
        match self.ended.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Err(RecvTimeoutError::Disconnected) => {
                // Only the end of the thread itself is left to wait for. A panic has already been reported.
                let _ = self.handle.join();
                true
            }
            Err(RecvTimeoutError::Timeout) => false,
            Ok(never) => match never {},
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_thread_is_waited_for_until_it_ends_panics_or_the_deadline_passes() {
        let spawn = |work: Box<dyn FnOnce() + Send>| Background::spawn("folo-test".into(), work).unwrap();
        let later = || Instant::now() + Duration::from_secs(30);
        let t0 = Instant::now();
        assert!(spawn(Box::new(|| {})).join_by(later()));
        assert!(spawn(Box::new(|| std::panic::resume_unwind(Box::new("on purpose")))).join_by(later()));
        assert!(t0.elapsed() < Duration::from_secs(20), "an ended thread must not use up the deadline");

        let (release, held) = channel::<()>();
        let stuck = spawn(Box::new(move || {
            let _ = held.recv();
        }));
        assert!(!stuck.is_finished() && !stuck.join_by(Instant::now()));
        drop(release);
    }
}
