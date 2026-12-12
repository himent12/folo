//! Follower-side rendezvous. One bounded block is live at a time. Reads can be retried,
//! and replaying a PUT after a lost acknowledgement never applies a reduction twice.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use axum::body::Bytes;
use folo_vision::train::swarm::Block;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Key {
    Data(Block),
    End(u32),
}

#[derive(Default)]
struct State {
    pending: Option<(Key, Bytes)>,
    reply: Option<Bytes>,
    acknowledged: Option<Key>,
    closed: bool,
}

#[derive(Default)]
pub(super) struct Mailbox {
    state: Mutex<State>,
    changed: Condvar,
}

fn mismatch() -> Error {
    Error::conflict("run_not_active", "swarm ranks reached different epochs, batches or tensor layouts")
}

impl Mailbox {
    pub(super) fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        state.pending = None;
        state.reply = None;
        self.changed.notify_all();
    }

    pub(super) fn exchange(
        &self,
        key: Key,
        data: Vec<u8>,
        stop: &AtomicBool,
    ) -> folo_vision::Result<Option<Bytes>> {
        let start = Instant::now();
        let mut state = self.state.lock().unwrap();
        state.pending = Some((key, Bytes::from(data)));
        self.changed.notify_all();
        loop {
            if stop.load(Ordering::Relaxed) {
                state.pending = None;
                return Ok(None);
            }
            if let Some(reply) = state.reply.take() {
                return Ok(Some(reply));
            }
            if state.closed || start.elapsed() >= super::TIMEOUT {
                state.pending = None;
                return Err(folo_vision::Error::Failed(
                    "swarm leader did not return the next update in time".into(),
                ));
            }
            state = self.changed.wait_timeout(state, Duration::from_millis(100)).unwrap().0;
        }
    }

    pub(super) fn read(&self, key: Key) -> Result<Bytes> {
        let state = self.state.lock().unwrap();
        let (state, _) = self
            .changed
            .wait_timeout_while(state, Duration::from_secs(2), |s| !s.closed && s.pending.is_none())
            .unwrap();
        match &state.pending {
            Some((k, bytes)) if *k == key => Ok(bytes.clone()),
            Some(_) => Err(mismatch()),
            None if state.closed => Err(Error::conflict("run_not_active", "swarm peer stopped training")),
            None => Ok(Bytes::new()),
        }
    }

    pub(super) fn submit(&self, key: Key, reply: Bytes) -> Result<bool> {
        let mut state = self.state.lock().unwrap();
        if state.acknowledged == Some(key) {
            return Ok(true);
        }
        let Some((k, data)) = &state.pending else {
            if state.closed {
                return Err(Error::conflict("run_not_active", "swarm peer stopped training"));
            }
            return Ok(false);
        };
        if *k != key || (matches!(key, Key::Data(_)) && reply.len() != data.len()) {
            return Err(mismatch());
        }
        state.pending = None;
        state.acknowledged = Some(key);
        state.reply = Some(reply);
        self.changed.notify_all();
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_cannot_replace_an_acknowledged_block_or_unblock_the_next_one() {
        let b = Mailbox::default();
        let key = Key::Data(Block { epoch: 1, batch: 0, part: 0, layout: 8, images: 3 });
        let next = Key::End(1);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let trainer = s.spawn(|| {
                let first = b.exchange(key, vec![0; 4], &stop).unwrap().unwrap();
                let last = b.exchange(next, Vec::new(), &stop).unwrap().unwrap();
                (first, last)
            });
            assert_eq!(b.read(key).unwrap().len(), 4);
            assert!(b.read(next).is_err());
            assert!(b.submit(key, Bytes::from_static(b"bad")).is_err());
            assert!(b.submit(key, Bytes::from_static(b"mean")).unwrap());
            assert!(b.read(next).unwrap().is_empty());
            assert!(b.submit(key, Bytes::from_static(b"oops")).unwrap());
            assert!(b.submit(next, Bytes::from_static(b"done")).unwrap());
            let (one, two) = trainer.join().unwrap();
            assert_eq!(&one[..], b"mean");
            assert_eq!(&two[..], b"done");
        });
        b.close();
        assert!(b.submit(next, Bytes::from_static(b"done")).unwrap());
        assert!(b.read(key).is_err());
    }

    #[test]
    fn cancellation_interrupts_a_pending_exchange() {
        let b = Mailbox::default();
        assert!(b.exchange(Key::End(1), vec![], &AtomicBool::new(true)).unwrap().is_none());
    }
}
