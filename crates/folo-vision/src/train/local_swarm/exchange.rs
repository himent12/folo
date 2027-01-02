//! Zero-network in-process [`Exchange`] implementation ([`LocalExchange`]).
//!
//! Coordinates `world_size` worker threads in one process via a `Mutex` + `Condvar` state machine.
//! Every reduction accumulates in exact rank order `0..world_size` in `f64` (matching
//! `folo-server`'s remote swarm reducer bit-for-bit), and any error, cross-collective or epoch
//! mismatch, block mismatch, panic, worker drop, or `stop` flag immediately wakes every waiting
//! peer so no thread can deadlock.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use folo_nn::GradScaler;
use rayon::prelude::*;

use super::super::swarm::{Block, Boundary, Exchange};
use crate::error::{Error, Result};

/// Poll interval while waiting on the condvar so external `stop` signals (Ctrl+C / `folo stop`)
/// wake waiting ranks promptly without busy-spinning.
const STOP_POLL: Duration = Duration::from_millis(25);
/// Parallelize rank-ordered `f64` block reduction across rayon chunks above this element count.
pub(in crate::train) const PARALLEL_REDUCE_THRESHOLD: usize = 32_768;
const PARALLEL_REDUCE_CHUNK: usize = 16_384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RankPhase {
    Idle,
    Average(Block),
    PeerScalers(u32),
    Finish(u32),
}

struct ActiveAverage {
    block: Block,
    len: usize,
    inputs: Vec<Option<Vec<f32>>>,
    arrived: usize,
    reducing: bool,
}

struct EpochBoundary {
    /// Follower scalers submitted on `finish` (indexed by rank; slot 0 unused).
    follower_scalers: Vec<Option<Option<String>>>,
    followers_arrived: usize,
    /// Authoritative boundary published by rank 0 on `finish`.
    leader_boundary: Option<Boundary>,
    /// Number of ranks that have completed `finish` for this epoch.
    completed_ranks: usize,
}

impl EpochBoundary {
    fn new(world_size: usize) -> Self {
        Self {
            follower_scalers: vec![None; world_size],
            followers_arrived: 0,
            leader_boundary: None,
            completed_ranks: 0,
        }
    }
}

pub(super) struct State {
    world_size: usize,
    current_round: u64,
    next_round_for_rank: Vec<u64>,
    current: Option<ActiveAverage>,
    prev_result: Option<(u64, Arc<Vec<f32>>)>,
    epochs: BTreeMap<u32, EpochBoundary>,
    phases: Vec<RankPhase>,
    detached: Vec<bool>,
    cancelled: bool,
    aborted: Option<String>,
    pub(super) first_abort_rank: Option<usize>,
}

impl State {
    fn new(world_size: usize) -> Self {
        Self {
            world_size,
            current_round: 0,
            next_round_for_rank: vec![0; world_size],
            current: None,
            prev_result: None,
            epochs: BTreeMap::new(),
            phases: vec![RankPhase::Idle; world_size],
            detached: vec![false; world_size],
            cancelled: false,
            aborted: None,
            first_abort_rank: None,
        }
    }

    fn record_abort(&mut self, rank: Option<usize>, reason: String) {
        if self.aborted.is_none() {
            self.aborted = Some(reason);
            self.first_abort_rank = rank;
        }
        self.phases.fill(RankPhase::Idle);
    }

    /// Returns `(other_epoch, rank)` if any follower is waiting at an unpublished epoch != `epoch`.
    fn mismatched_follower_epoch(&self, epoch: u32) -> Option<(u32, usize)> {
        for (r, &phase) in self.phases.iter().enumerate().skip(1) {
            if let RankPhase::Finish(other) = phase
                && other != epoch
            {
                return Some((other, r));
            }
        }
        self.epochs.iter().find_map(|(&e, entry)| {
            (e != epoch && entry.leader_boundary.is_none()).then(|| {
                (1..self.world_size)
                    .find(|&r| {
                        entry.follower_scalers[r].is_some()
                            && self.epochs.get(&epoch).is_none_or(|cur| cur.follower_scalers[r].is_none())
                    })
                    .map(|r| (e, r))
            })?
        })
    }

    /// Returns an unpublished leader boundary epoch != `epoch` that `rank` has not consumed yet.
    fn mismatched_leader_epoch(&self, rank: usize, epoch: u32) -> Option<u32> {
        self.epochs.iter().find_map(|(&e, entry)| {
            (e != epoch && entry.leader_boundary.is_some() && entry.follower_scalers[rank].is_none())
                .then_some(e)
        })
    }
}

pub(super) struct Shared {
    state: Mutex<State>,
    cv: Condvar,
    aborted_flag: AtomicBool,
}

impl Shared {
    fn new(world_size: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State::new(world_size)),
            cv: Condvar::new(),
            aborted_flag: AtomicBool::new(false),
        })
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait_poll<'a>(&self, guard: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.cv.wait_timeout(guard, STOP_POLL).unwrap_or_else(|e| e.into_inner()).0
    }

    fn fail(&self, state: &mut State, rank: Option<usize>, msg: String) -> Error {
        state.record_abort(rank, msg.clone());
        self.aborted_flag.store(true, Ordering::Release);
        self.cv.notify_all();
        Error::Failed(msg)
    }

    fn check_aborted(state: &State) -> Result<()> {
        state.aborted.as_ref().map_or(Ok(()), |reason| Err(Error::Failed(reason.clone())))
    }

    fn is_stopped(&self, state: &mut State, stop: &AtomicBool) -> Result<bool> {
        Self::check_aborted(state)?;
        if stop.load(Ordering::Relaxed) {
            state.cancelled = true;
            self.cv.notify_all();
            return Ok(true);
        }
        if state.cancelled {
            return Err(Error::Failed("swarm cancelled by peer".into()));
        }
        Ok(false)
    }

    fn complete_epoch(state: &mut State, epoch: u32, world_size: usize) {
        let done = {
            let entry = state.epochs.get_mut(&epoch).expect("present");
            entry.completed_ranks += 1;
            entry.completed_ranks == world_size
        };
        if done {
            state.epochs.remove(&epoch);
        }
    }

    pub(super) fn abort_from(&self, rank: Option<usize>, reason: impl Into<String>) {
        let mut s = self.lock();
        s.record_abort(rank, reason.into());
        self.aborted_flag.store(true, Ordering::Release);
        self.cv.notify_all();
    }

    /// Marks `rank` as gone, so a peer waiting for it in a collective fails instead of hanging.
    pub(super) fn detach(&self, rank: usize) {
        self.lock().detached[rank] = true;
        self.cv.notify_all();
    }

    pub(super) fn notify_cancel(&self) {
        let mut s = self.lock();
        s.cancelled = true;
        self.cv.notify_all();
    }
}

/// Lightweight handle to abort or wake a [`LocalExchange`] group without retaining any rank's
/// `LocalExchange` instance (so rank drops still propagate cleanly).
#[derive(Clone)]
pub(super) struct GroupControl {
    pub(super) shared: Arc<Shared>,
}

/// RAII guard that poisons the exchange if a worker unwinds with a panic.
pub(super) struct PanicAbortGuard<'a> {
    shared: &'a Shared,
    rank: usize,
    armed: bool,
}

impl<'a> PanicAbortGuard<'a> {
    pub(super) fn new(shared: &'a Shared, rank: usize) -> Self {
        Self { shared, rank, armed: true }
    }

    pub(super) fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for PanicAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let msg = if std::thread::panicking() {
                format!("swarm worker {} panicked", self.rank + 1)
            } else {
                format!("swarm worker {} exited unexpectedly", self.rank + 1)
            };
            self.shared.abort_from(Some(self.rank), msg);
        }
    }
}

/// One rank's handle to a zero-network, in-process synchronous local-SGD [`Exchange`].
///
/// Create a synchronized group of `world_size` handles with [`LocalExchange::group`]. Each handle
/// serves one rank inside [`super::super::swarm::Swarm::new`]. If any rank encounters a fatal
/// error, cross-collective or epoch mismatch, block mismatch, panic, or drop before completing an
/// active collective, every waiting peer wakes immediately with an error so no thread can hang.
pub struct LocalExchange {
    rank: usize,
    world_size: usize,
    shared: Arc<Shared>,
}

impl LocalExchange {
    /// Creates `world_size` synchronized in-process exchange handles (`ranks 0..world_size`).
    pub fn group(world_size: usize) -> Result<Vec<Arc<Self>>> {
        let max = folo_api::MAX_SWARM_SIZE as usize;
        config_error_if!(
            !(2..=max).contains(&world_size),
            "local swarm size must be in 2..={max}, got {world_size}"
        );
        let shared = Shared::new(world_size);
        Ok((0..world_size)
            .map(|rank| Arc::new(Self { rank, world_size, shared: Arc::clone(&shared) }))
            .collect())
    }

    /// Zero-based rank of this handle.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Number of workers in this local swarm group.
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Aborts the whole group with `reason` and wakes every waiting peer immediately.
    pub fn abort(&self, reason: impl Into<String>) {
        self.shared.abort_from(Some(self.rank), reason);
    }

    /// Whether the group has been aborted due to a peer error, mismatch, or panic.
    pub fn is_aborted(&self) -> bool {
        self.shared.aborted_flag.load(Ordering::Acquire)
    }

    pub(super) fn control(&self) -> GroupControl {
        GroupControl { shared: Arc::clone(&self.shared) }
    }

    fn fail(&self, s: &mut State, msg: String) -> Error {
        self.shared.fail(s, Some(self.rank), msg)
    }

    fn check_no_avg(&self, s: &mut State, op: &str, epoch: u32, waiting: bool) -> Result<()> {
        if let Some(cur) = &s.current {
            let (verb, rel) = if waiting {
                ("awaiting", "while group entered")
            } else {
                ("entered", "while group is awaiting")
            };
            let msg = if self.rank == 0 {
                format!(
                    "swarm collective mismatch: leader {verb} {op}(epoch {epoch}) {rel} average({:?})",
                    cur.block
                )
            } else {
                format!(
                    "swarm collective mismatch: worker {} {verb} {op}(epoch {epoch}) {rel} average({:?})",
                    self.rank + 1,
                    cur.block
                )
            };
            return Err(self.fail(s, msg));
        }
        Ok(())
    }

    #[cfg(test)]
    fn wait_until(&self, mut ready: impl FnMut(&State) -> bool) {
        let mut s = self.shared.lock();
        while !ready(&s) && s.aborted.is_none() {
            s = self.shared.wait_poll(s);
        }
    }

    #[cfg(test)]
    pub(in crate::train) fn wait_for_average_arrivals(&self, count: usize) {
        self.wait_until(|s| s.current.as_ref().map_or(0, |c| c.arrived) >= count);
    }

    #[cfg(test)]
    pub(in crate::train) fn wait_for_follower_finish(&self, epoch: u32, count: usize) {
        self.wait_until(|s| s.epochs.get(&epoch).map_or(0, |e| e.followers_arrived) >= count);
    }

    #[cfg(test)]
    pub(in crate::train) fn wait_for_leader_peer_scalers(&self, epoch: u32) {
        self.wait_until(|s| s.phases[0] == RankPhase::PeerScalers(epoch));
    }
}

impl Drop for LocalExchange {
    fn drop(&mut self) {
        let mut s = self.shared.lock();
        s.detached[self.rank] = true;
        if std::thread::panicking() {
            s.record_abort(Some(self.rank), format!("swarm worker {} panicked", self.rank + 1));
            self.shared.aborted_flag.store(true, Ordering::Release);
        }
        self.shared.cv.notify_all();
    }
}

impl Exchange for LocalExchange {
    fn is_aborted(&self) -> bool {
        self.shared.aborted_flag.load(Ordering::Acquire)
    }

    fn abort_reason(&self) -> Option<String> {
        self.shared.lock().aborted.clone()
    }

    fn average(&self, block: Block, values: &mut [f32], stop: &AtomicBool) -> Result<()> {
        let w = self.rank + 1;
        if stop.load(Ordering::Relaxed) {
            self.shared.notify_cancel();
            return Ok(());
        }
        if !values.iter().all(|x| x.is_finite()) {
            let msg = format!("non-finite swarm input from worker {w} in epoch {}", block.epoch);
            self.shared.abort_from(Some(self.rank), msg.clone());
            return Err(Error::Failed(msg));
        }

        let (my_round, ready_inputs) = {
            let mut s = self.shared.lock();
            if self.shared.is_stopped(&mut s, stop)? {
                return Ok(());
            }
            for (r, &phase) in s.phases.iter().enumerate() {
                if r == self.rank {
                    continue;
                }
                let peer = match phase {
                    RankPhase::PeerScalers(e) => format!("leader is awaiting peer_scalers(epoch {e})"),
                    RankPhase::Finish(e) => format!("worker {} is awaiting finish(epoch {e})", r + 1),
                    RankPhase::Idle | RankPhase::Average(_) => continue,
                };
                let msg = format!(
                    "swarm collective mismatch: worker {w} entered average(epoch {}) while {peer}",
                    block.epoch
                );
                return Err(self.fail(&mut s, msg));
            }
            if self.rank != 0 {
                if let Some((&e, _)) = s.epochs.iter().find(|(_, entry)| {
                    entry.leader_boundary.is_some() && entry.follower_scalers[self.rank].is_none()
                }) {
                    let msg = format!(
                        "swarm collective mismatch: worker {w} entered average(epoch {}) while leader already finished epoch {e}",
                        block.epoch
                    );
                    return Err(self.fail(&mut s, msg));
                }
            } else if let Some((&e, _)) =
                s.epochs.iter().find(|(e, entry)| entry.leader_boundary.is_some() && block.epoch <= **e)
            {
                let msg = format!(
                    "swarm collective mismatch: leader entered average(epoch {}) after already finishing epoch {e}",
                    block.epoch
                );
                return Err(self.fail(&mut s, msg));
            }
            let my_round = s.next_round_for_rank[self.rank];
            if my_round != s.current_round {
                let msg = format!(
                    "swarm worker {w} out of sync on reduction round (worker at {my_round}, group at {})",
                    s.current_round
                );
                return Err(self.fail(&mut s, msg));
            }
            let world_size = s.world_size;
            let cur = s.current.get_or_insert_with(|| ActiveAverage {
                block,
                len: values.len(),
                inputs: vec![None; world_size],
                arrived: 0,
                reducing: false,
            });
            if cur.block != block || cur.len != values.len() {
                let msg = format!(
                    "swarm block mismatch on worker {w}: expected {:?} ({} elems), got {:?} ({} elems)",
                    cur.block,
                    cur.len,
                    block,
                    values.len()
                );
                return Err(self.fail(&mut s, msg));
            }
            if cur.inputs[self.rank].is_some() {
                return Err(
                    self.fail(&mut s, format!("duplicate swarm arrival from worker {w} for {block:?}"))
                );
            }
            cur.inputs[self.rank] = Some(values.to_vec());
            cur.arrived += 1;
            let finished_arriving = cur.arrived == world_size;
            let gathered = finished_arriving.then(|| {
                cur.reducing = true;
                cur.inputs.iter_mut().map(|slot| slot.take().expect("all ranks arrived")).collect::<Vec<_>>()
            });
            s.phases[self.rank] = RankPhase::Average(block);
            if !finished_arriving {
                #[cfg(test)]
                self.shared.cv.notify_all();
            }
            (my_round, gathered)
        };

        if let Some(inputs) = ready_inputs {
            let guard = PanicAbortGuard::new(&self.shared, self.rank);
            let reduced = reduce_rank_ordered(block, &inputs);
            guard.disarm();

            let mut s = self.shared.lock();
            Shared::check_aborted(&s)?;
            let out = match reduced {
                Ok(out) => out,
                Err(e) => {
                    let _ = self.fail(&mut s, e.to_string());
                    return Err(e);
                }
            };
            if self.shared.is_stopped(&mut s, stop)? {
                s.phases[self.rank] = RankPhase::Idle;
                return Ok(());
            }
            let arc = Arc::new(out);
            s.prev_result = Some((my_round, Arc::clone(&arc)));
            s.current = None;
            s.current_round = my_round + 1;
            s.next_round_for_rank[self.rank] = my_round + 1;
            for phase in &mut s.phases {
                if matches!(phase, RankPhase::Average(_)) {
                    *phase = RankPhase::Idle;
                }
            }
            self.shared.cv.notify_all();
            drop(s);
            values.copy_from_slice(&arc);
            return Ok(());
        }

        let mut s = self.shared.lock();
        loop {
            Shared::check_aborted(&s)?;
            if s.current_round > my_round {
                let res = match &s.prev_result {
                    Some((round, data)) if *round == my_round => Arc::clone(data),
                    _ => {
                        return Err(
                            self.fail(&mut s, format!("swarm reduction result missing for round {my_round}"))
                        );
                    }
                };
                s.next_round_for_rank[self.rank] = my_round + 1;
                s.phases[self.rank] = RankPhase::Idle;
                drop(s);
                values.copy_from_slice(&res);
                return Ok(());
            }
            if self.shared.is_stopped(&mut s, stop)? {
                s.phases[self.rank] = RankPhase::Idle;
                return Ok(());
            }
            if let Some(cur) = &s.current
                && !cur.reducing
                && let Some(dead) = (0..s.world_size).find(|&r| s.detached[r] && cur.inputs[r].is_none())
            {
                let msg = format!("swarm worker {} exited before completing the reduction", dead + 1);
                return Err(self.shared.fail(&mut s, Some(dead), msg));
            }
            s = self.shared.wait_poll(s);
        }
    }

    fn peer_scalers(&self, epoch: u32, stop: &AtomicBool) -> Result<Vec<GradScaler>> {
        if self.rank != 0 {
            return Err(Error::Failed("only swarm rank 0 can collect peer loss scalers".into()));
        }
        let mut s = self.shared.lock();
        let world_size = s.world_size;
        if self.shared.is_stopped(&mut s, stop)? {
            return Ok(Vec::new());
        }
        self.check_no_avg(&mut s, "peer_scalers", epoch, false)?;
        s.phases[0] = RankPhase::PeerScalers(epoch);
        #[cfg(test)]
        self.shared.cv.notify_all();
        loop {
            if self.shared.is_stopped(&mut s, stop)? {
                s.phases[0] = RankPhase::Idle;
                return Ok(Vec::new());
            }
            self.check_no_avg(&mut s, "peer_scalers", epoch, true)?;
            s.epochs.entry(epoch).or_insert_with(|| EpochBoundary::new(world_size));
            if s.epochs[&epoch].followers_arrived == world_size - 1 {
                let raw: Vec<_> = (1..world_size)
                    .map(|r| s.epochs[&epoch].follower_scalers[r].as_ref().expect("arrived").clone())
                    .collect();
                let mut scalers = Vec::with_capacity(world_size - 1);
                for (offset, maybe_json) in raw.into_iter().enumerate() {
                    let Some(sc) = maybe_json.as_deref().and_then(|j| GradScaler::from_json(j).ok()) else {
                        let msg = format!("missing or invalid swarm loss scaler from worker {}", offset + 2);
                        return Err(self.shared.fail(&mut s, Some(offset + 1), msg));
                    };
                    scalers.push(sc);
                }
                s.phases[0] = RankPhase::Idle;
                return Ok(scalers);
            }
            if let Some((other_epoch, r)) = s.mismatched_follower_epoch(epoch) {
                let msg = format!(
                    "swarm epoch boundary mismatch: leader expected epoch {epoch}, worker {} is at epoch {other_epoch}",
                    r + 1
                );
                return Err(self.shared.fail(&mut s, Some(r), msg));
            }
            if let Some(dead) =
                (1..world_size).find(|&r| s.detached[r] && s.epochs[&epoch].follower_scalers[r].is_none())
            {
                let msg = format!(
                    "swarm worker {} exited before reporting loss scaler for epoch {epoch}",
                    dead + 1
                );
                return Err(self.shared.fail(&mut s, Some(dead), msg));
            }
            s = self.shared.wait_poll(s);
        }
    }

    fn finish(&self, boundary: &mut Boundary, stop: &AtomicBool) -> Result<()> {
        let (epoch, w) = (boundary.epoch, self.rank + 1);
        let mut s = self.shared.lock();
        if self.shared.is_stopped(&mut s, stop)? {
            return Ok(());
        }
        let world_size = s.world_size;
        if self.rank == 0 {
            self.check_no_avg(&mut s, "finish", epoch, false)?;
            if let Some((other_epoch, r)) = s.mismatched_follower_epoch(epoch) {
                let msg = format!(
                    "swarm epoch boundary mismatch: leader finished epoch {epoch}, worker {} is waiting at epoch {other_epoch}",
                    r + 1
                );
                return Err(self.shared.fail(&mut s, Some(r), msg));
            }
            let entry = s.epochs.entry(epoch).or_insert_with(|| EpochBoundary::new(world_size));
            if entry.leader_boundary.is_some() {
                return Err(self
                    .fail(&mut s, format!("duplicate swarm boundary finish from leader for epoch {epoch}")));
            }
            entry.leader_boundary = Some(boundary.clone());
            Shared::complete_epoch(&mut s, epoch, world_size);
            for phase in &mut s.phases {
                if *phase == RankPhase::Finish(epoch) {
                    *phase = RankPhase::Idle;
                }
            }
            self.shared.cv.notify_all();
            return Ok(());
        }

        if let RankPhase::PeerScalers(other) = s.phases[0]
            && other != epoch
        {
            return Err(self.fail(
                &mut s,
                format!("swarm epoch boundary mismatch: worker {w} entered finish(epoch {epoch}), leader expects epoch {other}"),
            ));
        }
        if let Some((other, peer)) = s.mismatched_follower_epoch(epoch) {
            return Err(self.fail(
                &mut s,
                format!(
                    "swarm epoch boundary mismatch: worker {w} entered finish(epoch {epoch}), worker {} is waiting at epoch {other}",
                    peer + 1
                ),
            ));
        }
        if let Some(other) = s.mismatched_leader_epoch(self.rank, epoch) {
            return Err(self.fail(
                &mut s,
                format!("swarm epoch boundary mismatch: worker {w} expected epoch {epoch}, leader finished epoch {other}"),
            ));
        }

        // If the leader already published `leader_boundary` for `epoch`, consume it immediately
        // even if the leader has already moved ahead to the next epoch's `average`.
        let published = s.epochs.get(&epoch).and_then(|e| e.leader_boundary.clone());
        if published.is_none() {
            self.check_no_avg(&mut s, "finish", epoch, false)?;
        }
        {
            let entry = s.epochs.entry(epoch).or_insert_with(|| EpochBoundary::new(world_size));
            if entry.follower_scalers[self.rank].is_some() {
                return Err(self.fail(
                    &mut s,
                    format!("duplicate swarm boundary finish from worker {w} for epoch {epoch}"),
                ));
            }
            entry.follower_scalers[self.rank] = Some(boundary.scaler.clone());
            entry.followers_arrived += 1;
        }
        if let Some(reply) = published {
            Shared::complete_epoch(&mut s, epoch, world_size);
            self.shared.cv.notify_all();
            drop(s);
            *boundary = reply;
            return Ok(());
        }
        s.phases[self.rank] = RankPhase::Finish(epoch);
        self.shared.cv.notify_all();

        loop {
            Shared::check_aborted(&s)?;
            if let Some(reply) = s.epochs.get(&epoch).and_then(|e| e.leader_boundary.clone()) {
                Shared::complete_epoch(&mut s, epoch, world_size);
                s.phases[self.rank] = RankPhase::Idle;
                drop(s);
                *boundary = reply;
                return Ok(());
            }
            if self.shared.is_stopped(&mut s, stop)? {
                s.phases[self.rank] = RankPhase::Idle;
                return Ok(());
            }
            self.check_no_avg(&mut s, "finish", epoch, true)?;
            if let Some(other) = s.mismatched_leader_epoch(self.rank, epoch) {
                return Err(self.fail(
                    &mut s,
                    format!("swarm epoch boundary mismatch: worker {w} expected epoch {epoch}, leader finished epoch {other}"),
                ));
            }
            if s.detached[0] {
                return Err(self.shared.fail(
                    &mut s,
                    Some(0),
                    format!("swarm leader exited before finishing epoch {epoch}"),
                ));
            }
            s = self.shared.wait_poll(s);
        }
    }
}

/// Deterministic rank-ordered `f64` weighted mean matching `folo-server`'s remote swarm reducer
/// bit-for-bit (`((r0 * w0 + r1 * w1) + ...) as f32`).
fn reduce_rank_ordered(block: Block, inputs: &[Vec<f32>]) -> Result<Vec<f32>> {
    let size = inputs.len();
    if size == 0 {
        return Err(Error::Failed("empty swarm reduction".into()));
    }
    let len = inputs[0].len();
    if inputs.iter().any(|v| v.len() != len) {
        return Err(Error::Failed("swarm block length mismatch".into()));
    }
    let weights: Vec<f64> = (0..size).map(|r| block.weight(r, size)).collect();
    if !weights.iter().all(|w| w.is_finite()) {
        return Err(Error::Failed(format!(
            "invalid swarm reduction weights for epoch {} (images {})",
            block.epoch, block.images
        )));
    }
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0.0_f32; len];
    if len >= PARALLEL_REDUCE_THRESHOLD {
        out.par_chunks_mut(PARALLEL_REDUCE_CHUNK).enumerate().try_for_each(|(chunk_idx, dst)| {
            reduce_chunk(&weights, inputs, chunk_idx * PARALLEL_REDUCE_CHUNK, dst)
        })?;
    } else {
        reduce_chunk(&weights, inputs, 0, &mut out)?;
    }
    Ok(out)
}

fn reduce_chunk(weights: &[f64], inputs: &[Vec<f32>], start: usize, dst: &mut [f32]) -> Result<()> {
    const TILE: usize = 256;
    let mut acc = [0.0_f64; TILE];
    let mut off = 0;
    while off < dst.len() {
        let n = (dst.len() - off).min(TILE);
        let base = start + off;
        let w0 = weights[0];
        let src0 = &inputs[0][base..base + n];
        for i in 0..n {
            acc[i] = f64::from(src0[i]) * w0;
        }
        for (rank_in, &w) in inputs[1..].iter().zip(&weights[1..]) {
            let src = &rank_in[base..base + n];
            for i in 0..n {
                acc[i] += f64::from(src[i]) * w;
            }
        }
        for i in 0..n {
            let v = acc[i] as f32;
            if !v.is_finite() {
                return Err(Error::Failed("a swarm worker produced a non-finite value".into()));
            }
            dst[off + i] = v;
        }
        off += n;
    }
    Ok(())
}
