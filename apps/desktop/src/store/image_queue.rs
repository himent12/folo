//! Bounded LIFO image fetch queue: runs up to [`LoadQueue::MAX_IN_FLIGHT`] newest requests first.

use std::collections::{BTreeMap, HashMap};

use super::ImgKey;

pub struct LoadQueue<T> {
    waiting: BTreeMap<u64, (ImgKey, T)>,
    asked: HashMap<ImgKey, u64>,
    seq: u64,
    in_flight: usize,
    #[cfg(test)]
    pub started: Vec<ImgKey>,
}

impl<T> Default for LoadQueue<T> {
    fn default() -> Self {
        Self {
            waiting: BTreeMap::new(),
            asked: HashMap::new(),
            seq: 0,
            in_flight: 0,
            #[cfg(test)]
            started: Vec::new(),
        }
    }
}

impl<T> LoadQueue<T> {
    pub const MAX_IN_FLIGHT: usize = 8;

    /// Queue `job` for `key` as newest, replacing any already waiting job for `key`.
    pub fn push(&mut self, key: ImgKey, job: T) {
        self.seq += 1;
        if let Some(old) = self.asked.insert(key.clone(), self.seq) {
            self.waiting.remove(&old);
        }
        self.waiting.insert(self.seq, (key, job));
    }

    /// Promote a waiting `key` to newest; ignores in-flight or absent keys.
    pub fn touch(&mut self, key: &ImgKey) {
        let Some(at) = self.asked.get_mut(key) else { return };
        if *at == self.seq {
            return;
        }
        let Some(entry) = self.waiting.remove(&*at) else { return };
        self.seq += 1;
        *at = self.seq;
        self.waiting.insert(self.seq, entry);
    }

    /// Pop and start the newest waiting job satisfying `wanted` while under [`Self::MAX_IN_FLIGHT`].
    pub fn start_next(&mut self, mut wanted: impl FnMut(&ImgKey) -> bool) -> Option<(ImgKey, T)> {
        if self.in_flight >= Self::MAX_IN_FLIGHT {
            return None;
        }
        while let Some((_, (key, job))) = self.waiting.pop_last() {
            self.asked.remove(&key);
            if wanted(&key) {
                self.in_flight += 1;
                #[cfg(test)]
                self.started.push(key.clone());
                return Some((key, job));
            }
        }
        None
    }

    pub fn done(&mut self) {
        self.in_flight = self.in_flight.saturating_sub(1);
    }

    pub fn clear(&mut self) {
        self.waiting.clear();
        self.asked.clear();
        self.in_flight = 0;
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight
    }

    #[cfg(test)]
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::ImgKind;

    fn key(i: usize) -> ImgKey {
        ImgKey { dataset: "d".into(), image: i.to_string(), kind: ImgKind::Thumb }
    }

    #[test]
    fn starts_a_few_at_a_time_newest_first_and_skips_the_unwanted() {
        let mut q = LoadQueue::default();
        for i in 0..20 {
            q.push(key(i), i);
        }
        let started: Vec<usize> = std::iter::from_fn(|| q.start_next(|_| true).map(|(_, j)| j)).collect();
        assert_eq!(started, (12..20).rev().collect::<Vec<_>>());
        assert_eq!((q.in_flight(), q.waiting()), (LoadQueue::<usize>::MAX_IN_FLIGHT, 12));
        q.done();
        assert_eq!(q.start_next(|k| k.image.parse::<usize>().unwrap() % 2 == 0).map(|(_, j)| j), Some(10));
        assert_eq!(q.waiting(), 10);
        q.clear();
        assert_eq!((q.in_flight(), q.waiting()), (0, 0));
        assert!(q.start_next(|_| true).is_none());
    }

    #[test]
    fn a_waiting_key_asked_for_again_goes_next_and_is_started_once() {
        let mut q = LoadQueue::default();
        for i in 0..10 {
            q.push(key(i), i);
        }
        assert_eq!(q.start_next(|_| true).map(|(_, j)| j), Some(9));
        q.touch(&key(3));
        q.touch(&key(9));
        q.touch(&key(42));
        q.push(key(5), 50);
        assert_eq!(q.waiting(), 9);
        let rest: Vec<usize> =
            std::iter::from_fn(|| (q.done(), q.start_next(|_| true).map(|(_, j)| j)).1).collect();
        assert_eq!(rest, [50, 3, 8, 7, 6, 4, 2, 1, 0]);
        assert_eq!(q.started.iter().filter(|k| **k == key(9)).count(), 1);
    }
}
