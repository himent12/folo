//! Multi-threaded worker pool, ring-buffer collator thread, and contiguous batch collation.

use super::index::WindowSpec;
use super::window::BuiltWindow;
use super::{SequenceBatch, Shared};
use crate::buffers;
use crate::error::Result;
use crate::par;
use crossbeam_channel::{Receiver, bounded, unbounded};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub(super) struct Gate {
    state: Mutex<(usize, usize)>, // (next, done)
    cv: Condvar,
    stop: AtomicBool,
}

impl Gate {
    fn claim(&self, total: usize, window: usize) -> Option<usize> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if self.stop.load(Ordering::Acquire) || st.0 >= total {
                return None;
            }
            if st.0 < st.1.saturating_add(window) {
                let pos = st.0;
                st.0 += 1;
                return Some(pos);
            }
            st = self.cv.wait(st).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn advance(&self, done: usize) {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).1 = done;
        self.cv.notify_all();
    }

    pub(super) fn shutdown(&self) {
        let _st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        self.stop.store(true, Ordering::Release);
        self.cv.notify_all();
    }
}

pub(super) enum SeqInner {
    Sync {
        shared: Arc<Shared>,
        specs: Arc<Vec<WindowSpec>>,
        epoch: u32,
        next_batch: usize,
        num_batches: usize,
    },
    Threads {
        rx: Option<Receiver<Result<SequenceBatch>>>,
        gate: Arc<Gate>,
        threads: Vec<JoinHandle<()>>,
    },
}

pub(super) fn spawn_seq(
    shared: Arc<Shared>,
    specs: Arc<Vec<WindowSpec>>,
    epoch: u32,
    num_batches: usize,
) -> SeqInner {
    let cfg = &shared.cfg;
    let total = specs.len();
    let workers = cfg.workers.min(total.max(1)).min(1024);
    let prefetch = cfg.prefetch_batches.clamp(1, num_batches.max(1));
    let window = cfg
        .batch_size
        .saturating_mul(prefetch.saturating_add(1))
        .saturating_add(workers)
        .min(total.max(1))
        .max(1);
    let ring_cap = window.next_power_of_two();
    let ring_mask = ring_cap - 1;
    let gate = Arc::new(Gate { state: Mutex::new((0, 0)), cv: Condvar::new(), stop: AtomicBool::new(false) });
    let (sample_tx, sample_rx) = unbounded::<(usize, Result<BuiltWindow>)>();
    let (batch_tx, batch_rx) = bounded::<Result<SequenceBatch>>(prefetch);
    let mut threads = Vec::with_capacity(workers + 1);

    for w in 0..workers {
        let (shared_w, specs_w, gate_w, tx) =
            (shared.clone(), specs.clone(), gate.clone(), sample_tx.clone());
        match std::thread::Builder::new().name(format!("folo-world-{w}")).spawn(move || {
            buffers::pooled(|| {
                par::serial(|| {
                    while let Some(pos) = gate_w.claim(total, window) {
                        let res = shared_w.build_window(specs_w[pos], epoch, pos);
                        if tx.send((pos, res)).is_err() {
                            break;
                        }
                    }
                })
            })
        }) {
            Ok(handle) => threads.push(handle),
            Err(_) => {
                gate.shutdown();
                drop(sample_tx);
                drop(sample_rx);
                drop(batch_tx);
                drop(batch_rx);
                for h in threads {
                    let _ = h.join();
                }
                return SeqInner::Sync { shared, specs, epoch, next_batch: 0, num_batches };
            }
        }
    }
    drop(sample_tx);

    let collator_res = {
        let (shared_c, gate_c) = (shared.clone(), gate.clone());
        std::thread::Builder::new().name("folo-world-collate".into()).spawn(move || {
            let bs = shared_c.cfg.batch_size;
            let mut pending: Vec<Option<Result<BuiltWindow>>> = (0..ring_cap).map(|_| None).collect();
            let mut batch_items: Vec<BuiltWindow> = Vec::with_capacity(bs.min(total));
            for b in 0..num_batches {
                let (lo, hi) = (b * bs, ((b + 1) * bs).min(total));
                let need = hi - lo;
                let mut ready = (lo..hi).filter(|&p| pending[p & ring_mask].is_some()).count();
                while ready < need {
                    let Ok((p, item)) = sample_rx.recv() else { return };
                    let slot = &mut pending[p & ring_mask];
                    debug_assert!(slot.is_none(), "duplicate window position {p}");
                    *slot = Some(item);
                    if p >= lo && p < hi {
                        ready += 1;
                    }
                }
                batch_items.clear();
                let mut first_err = None;
                for p in lo..hi {
                    match pending[p & ring_mask].take().expect("ready slot") {
                        Ok(w) => batch_items.push(w),
                        Err(e) => {
                            first_err.get_or_insert(e);
                        }
                    }
                }
                let batch = match first_err {
                    Some(e) => Err(e),
                    None => Ok(collate_batch(&shared_c, &mut batch_items)),
                };
                gate_c.advance(hi);
                if batch_tx.send(batch).is_err() {
                    return;
                }
            }
        })
    };
    match collator_res {
        Ok(collator) => {
            threads.push(collator);
            SeqInner::Threads { rx: Some(batch_rx), gate, threads }
        }
        Err(_) => {
            gate.shutdown();
            drop(batch_rx);
            for h in threads {
                let _ = h.join();
            }
            SeqInner::Sync { shared, specs, epoch, next_batch: 0, num_batches }
        }
    }
}

pub(super) fn collate_batch(shared: &Shared, items: &mut Vec<BuiltWindow>) -> SequenceBatch {
    let b = items.len();
    let t = shared.total_t();
    let steps = t - 1;
    let [w, h] = shared.cfg.size;
    let (wu, hu) = (w as usize, h as usize);
    let per_win_elems = t * 3 * wu * hu;

    let mut frames = if shared.cfg.u8_frames { Vec::new() } else { Vec::with_capacity(b * per_win_elems) };
    let mut frames_u8 = if shared.cfg.u8_frames { Vec::with_capacity(b * per_win_elems) } else { Vec::new() };
    let mut actions_discrete = if shared.continuous { Vec::new() } else { Vec::with_capacity(b * steps) };
    let mut actions_continuous =
        if shared.continuous { Vec::with_capacity(b * steps * shared.action_dim) } else { Vec::new() };
    let mut rewards = Vec::with_capacity(b * steps);
    let mut dones = Vec::with_capacity(b * steps);
    let mut frame_mask = Vec::with_capacity(b * t);
    let mut step_mask = Vec::with_capacity(b * steps);
    let mut meta = Vec::with_capacity(b);
    let mut frame_boxes = shared.episode_boxes.as_ref().map(|_| Vec::with_capacity(b));

    for item in items.drain(..) {
        frames.extend_from_slice(&item.frames_f32);
        frames_u8.extend_from_slice(&item.frames_u8);
        actions_discrete.extend_from_slice(&item.actions_discrete);
        actions_continuous.extend_from_slice(&item.actions_continuous);
        rewards.extend_from_slice(&item.rewards);
        dones.extend_from_slice(&item.dones);
        frame_mask.extend_from_slice(&item.frame_mask);
        step_mask.extend_from_slice(&item.step_mask);
        meta.push(item.meta);
        if let (Some(dst), Some(win_boxes)) = (frame_boxes.as_mut(), item.frame_boxes) {
            dst.push(win_boxes);
        }
    }

    SequenceBatch {
        frames,
        frames_u8,
        shape: [b, t, 3, hu, wu],
        actions_discrete,
        actions_continuous,
        action_dim: shared.action_dim,
        rewards,
        dones,
        frame_mask,
        step_mask,
        meta,
        frame_boxes,
    }
}
