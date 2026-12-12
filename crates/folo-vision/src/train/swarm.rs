//! Synchronous local SGD. The engine owns sharding, reduction boundaries and checkpoint
//! semantics. An exchange supplies the transport without introducing networking into the trainer.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use folo_api::{LogLevel, Loss};
use folo_core::{DType, Tensor, no_grad};
use folo_nn::{EmaState, GradScaler, LrSchedule, Module};
use serde::{Deserialize, Serialize};

use super::{TrainConfig, Trainer};
use crate::error::{Error, Result};

/// Bound drift on long epochs without communicating for every mini-batch.
const LOCAL_WINDOWS: usize = 128;
/// Maximum f32 elements in one network block (8 MiB).
pub const BLOCK_ELEMENTS: usize = 2 << 20;

/// Identity of one reduction. A batch of zero denotes the epoch boundary.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Block {
    /// One-based epoch.
    pub epoch: u32,
    /// Number of local batches completed, or zero for the end-of-epoch reduction.
    pub batch: usize,
    /// Zero-based part in this reduction.
    pub part: usize,
    /// Fingerprint of the names and shapes, to catch incompatible peers.
    pub layout: u64,
    /// Original number of training images, before sharding.
    pub images: usize,
}

impl Block {
    /// Weight for a worker's contribution. Intermediate rounds cover equal numbers of
    /// complete batches. The epoch reduction includes the uneven tail.
    pub fn weight(&self, rank: usize, size: usize) -> f64 {
        if self.batch != 0 {
            1.0 / size as f64
        } else {
            shard_len(self.images, rank, size) as f64 / self.images as f64
        }
    }
}

/// The non-tensor state shared by the leader after validation. An uneven last batch
/// or a mixed-precision overflow can give workers different local update counts.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Boundary {
    /// One-based epoch.
    pub epoch: u32,
    /// Whether patience ended training.
    pub early_stop: bool,
    /// Optimizer, schedule and EMA update count.
    pub step: u64,
    /// AdamW per-parameter step overrides.
    pub param_steps: BTreeMap<String, u64>,
    /// Loss scaler contract for mixed precision.
    pub scaler: Option<String>,
    /// Number of consecutive non-finite training batches.
    pub nonfinite_streak: usize,
}

/// The two synchronous operations a transport implements. On cancellation return promptly
/// with the stop flag still set. Errors fail the whole run before a partial model can be published.
pub trait Exchange: Send + Sync {
    /// Replace this block with its finite, rank-ordered weighted mean on every worker.
    fn average(&self, block: Block, values: &mut [f32], stop: &AtomicBool) -> Result<()>;
    /// Broadcast the leader's boundary to the other workers.
    fn finish(&self, boundary: &mut Boundary, stop: &AtomicBool) -> Result<()>;
}

/// One member of a fixed group of trainers. Rank zero validates and owns the checkpoint.
pub struct Swarm {
    rank: usize,
    size: usize,
    exchange: Arc<dyn Exchange>,
}

fn shard_len(n: usize, rank: usize, size: usize) -> usize {
    n / size + usize::from(rank < n % size)
}

impl Swarm {
    /// Validates group membership before starting a data loader or allocating a model.
    pub fn new(rank: usize, size: usize, exchange: Arc<dyn Exchange>) -> Result<Self> {
        if !(2..=folo_api::MAX_SWARM_SIZE as usize).contains(&size) || rank >= size {
            return Err(Error::Config(format!("invalid swarm rank {rank} or size {size}")));
        }
        Ok(Self { rank, size, exchange })
    }

    /// This worker's zero-based rank.
    pub fn rank(&self) -> usize {
        self.rank
    }
    /// Number of workers, including the leader.
    pub fn size(&self) -> usize {
        self.size
    }
    pub(super) fn images(&self, n: usize) -> usize {
        shard_len(n, self.rank, self.size)
    }

    pub(super) fn validate(&self, cfg: &TrainConfig, n: usize) -> Result<()> {
        if n < self.size {
            return Err(Error::Dataset("a swarm needs at least one training image per worker".into()));
        }
        if cfg.auto_batch {
            return Err(Error::Config("use a fixed batch per GPU for swarm training".into()));
        }
        Ok(())
    }
}

/// A continuation must use the same data-parallel width as the saved schedule.
/// A transfer with fresh optimizer state does not have this restriction.
pub fn check_resume(train: &serde_json::Value, size: usize) -> Result<()> {
    let saved = match train.get("swarm_size") {
        Some(v) => v.as_u64().ok_or_else(|| Error::Config("invalid checkpoint swarm_size".into()))?,
        None => 1,
    };
    if saved != size as u64 {
        return Err(Error::Config(format!(
            "this checkpoint needs {saved} worker(s), got {size}. Use the original swarm size or start a new run with its weights"
        )));
    }
    Ok(())
}

impl Trainer {
    pub(super) fn schedule_images(&self) -> usize {
        self.data.train.len().div_ceil(self.swarm.as_ref().map_or(1, Swarm::size))
    }

    pub(super) fn intermediate_sync_due(&self, completed: usize) -> bool {
        let size = self.swarm.as_ref().expect("swarm").size;
        intermediate_due(self.data.train.len(), size, self.cfg.batch, self.accumulate, completed)
    }

    /// Reduce the live model and its BatchNorm buffers between accumulation windows.
    /// At the end of the epoch also reconcile EMA, optimizer slots and reported losses.
    pub(super) fn average_swarm(&mut self, e: u32, batch: usize, loss: Option<&mut Loss>) -> Result<()> {
        let t0 = Instant::now();
        let _guard = no_grad();
        let swarm = self.swarm.as_ref().expect("swarm");
        let mut tensors: Vec<_> = self
            .model
            .named_tensors()
            .into_iter()
            .filter(|nt| nt.tensor.dtype().is_float())
            .map(|nt| (nt.name, nt.tensor))
            .collect();
        let mut stats = None;
        if let Some(l) = &loss {
            if let Some(ema) = &self.ema {
                tensors.extend(ema.ema_tensors().into_iter().map(|(n, t)| (format!("ema.{n}"), t)));
            }
            tensors.extend(self.opt.state_tensors()?.into_iter().map(|(n, t)| (format!("optim.{n}"), t)));
            let t = Tensor::from_vec(
                vec![l.box_, l.cls, l.dfl, self.wiou_iou_mean, self.wiou_iou_mean_o2o],
                [5],
            )?;
            stats = Some(t.clone());
            tensors.push(("swarm.stats".into(), t));
        }
        let images = self.data.train.len();
        let mut block = Block { epoch: e + 1, batch, part: 0, layout: layout_hash(&tensors), images };
        let mut total = 0;
        // Batch device transfers and bound scratch space even on large detectors.
        let mut rest = tensors.as_slice();
        while !rest.is_empty() {
            let mut count = 0;
            let take = rest
                .iter()
                .take_while(|(_, t)| {
                    count += t.numel();
                    count <= BLOCK_ELEMENTS
                })
                .count()
                .max(1);
            let (group, tail) = rest.split_at(take);
            rest = tail;
            let mut host = group.to_vec();
            super::checkpoint::download_all(&mut host)?;
            let n = host.iter().map(|(_, t)| t.numel()).sum::<usize>();
            let mut values = Vec::with_capacity(n);
            for (_, t) in host {
                values.extend(t.to_vec::<f32>()?);
            }
            for part in values.chunks_mut(BLOCK_ELEMENTS) {
                if self.stopping() {
                    return Ok(());
                }
                if !part.iter().all(|x| x.is_finite()) {
                    return Err(Error::Failed(format!("non-finite swarm input in epoch {}", e + 1)));
                }
                swarm.exchange.average(block, part, &self.stop)?;
                if self.stopping() {
                    return Ok(());
                }
                if !part.iter().all(|x| x.is_finite()) {
                    return Err(Error::Failed(format!("non-finite swarm average in epoch {}", e + 1)));
                }
                block.part += 1;
            }
            total += n;
            let result = Tensor::from_vec(values, [n])?;
            let mut offset = 0;
            for (_, t) in group {
                let src = result.narrow(0, offset, t.numel())?.reshape(t.shape().clone())?;
                t.copy_from(&src.to_device(t.device())?)?;
                offset += t.numel();
            }
        }
        if let (Some(l), Some(stats)) = (loss, stats) {
            let v = stats.to_vec::<f32>()?;
            *l = Loss { box_: v[0], cls: v[1], dfl: v[2], total: v[0] + v[1] + v[2] };
            (self.wiou_iou_mean, self.wiou_iou_mean_o2o) = (v[3], v[4]);
        }
        if swarm.rank == 0 {
            self.emitter.log(
                LogLevel::Info,
                format!(
                    "swarm: averaged {} workers in {:.2}s ({:.1} MiB per peer each way)",
                    swarm.size,
                    t0.elapsed().as_secs_f64(),
                    total as f64 / 262144.0
                ),
            );
        }
        Ok(())
    }

    pub(super) fn finish_swarm_epoch(&mut self, early_stop: bool) -> Result<bool> {
        let s = self.swarm.as_ref().expect("swarm");
        let mut state = Boundary {
            epoch: self.epoch,
            early_stop,
            step: self.sched.step(),
            param_steps: self.opt.contract().param_steps,
            scaler: self.scaler.as_ref().map(GradScaler::to_json),
            nonfinite_streak: self.consecutive_bad,
        };
        s.exchange.finish(&mut state, &self.stop)?;
        if self.stopping() || s.rank == 0 {
            return Ok(early_stop);
        }
        if state.epoch != self.epoch
            || state.step > self.sched.total_iters()
            || state.scaler.is_some() != self.scaler.is_some()
        {
            return Err(Error::Failed("incompatible swarm epoch boundary".into()));
        }
        // Restore only when counters differ. In the usual case all slots were updated
        // in place by the reduction, with no optimizer reallocation.
        if state.step != self.sched.step() || state.param_steps != self.opt.contract().param_steps {
            let mut contract = self.opt.contract();
            contract.step = state.step;
            contract.param_steps = state.param_steps;
            let slots = self.opt.state_tensors()?.into_iter().collect();
            self.opt.apply_contract(&contract)?;
            self.opt.load_state(state.step, &slots)?;
            let mut sched = self.sched.contract().clone();
            sched.step = state.step;
            self.sched = LrSchedule::from_contract(sched)?;
            if let Some(ema) = &mut self.ema {
                let tensors = ema.ema_tensors().into_iter().collect();
                ema.restore(&tensors, state.step, ema.contract())?;
            }
        }
        self.scaler = state.scaler.as_deref().map(GradScaler::from_json).transpose()?;
        self.consecutive_bad = state.nonfinite_streak;
        Ok(state.early_stop)
    }
}

fn layout_hash(tensors: &[(String, Tensor)]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    for (name, t) in tensors {
        name.hash(&mut h);
        t.dims().hash(&mut h);
        debug_assert_eq!(t.dtype(), DType::F32);
    }
    h.finish()
}

// Every rank must have another batch, even the shortest shard. If only the leader
// has a tail batch, an extra collective here would leave it waiting for the wrong block.
fn intermediate_due(images: usize, size: usize, batch: usize, accumulate: usize, completed: usize) -> bool {
    let shortest = (images / size).div_ceil(batch);
    completed < shortest && completed.is_multiple_of(LOCAL_WINDOWS * accumulate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intermediate_rounds_require_a_full_window_and_a_batch_left_on_all_workers() {
        let completed = LOCAL_WINDOWS * 2;
        let even = 3 * 8 * completed;
        let due = |images, step| intermediate_due(images, 3, 8, 2, step);
        assert!(!due(even + 3, completed - 1));
        assert!(!due(even, completed));
        assert!(!due(even + 2, completed));
        assert!(due(even + 3, completed));
    }
}
