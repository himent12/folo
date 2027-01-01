//! Zero-network in-process [`Exchange`] and multi-GPU local swarm trainer ([`LocalExchange`],
//! [`LocalSwarmTrainer`], [`train_local_swarm`], [`resume_local_swarm`]).
//!
//! Runs synchronous local SGD ([`super::swarm::Swarm`]) across `world_size` threads in the same
//! process — one thread per local GPU (or per CPU worker in tests). Reductions accumulate in exact
//! rank order `0..world_size` in `f64` for bit-exact determinism matching the remote swarm reducer,
//! and any failure, cross-collective/epoch/block mismatch, panic, or `stop` flag immediately wakes
//! all waiting peers so no thread can deadlock.

mod exchange;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::{LogLevel, RunStatus};
use folo_core::Device;
use folo_data::{CacheMode, RamCache, VfmStore};
use folo_nn::io::{ModelConfig, ModelFile};

pub use self::exchange::LocalExchange;
#[cfg(test)]
pub(super) use self::exchange::PARALLEL_REDUCE_THRESHOLD;
use self::exchange::{GroupControl, PanicAbortGuard};
use super::checksum::{check_teachers, open_start};
use super::device::{can_place, format_device_list};
use super::setup::{build_auto_batch_request, build_model_config, resolve_transfer_config};
use super::swarm::{Exchange, Swarm};
use super::view::{Shared, Source, view};
use super::{AutoBatchPlan, ResumeOverrides, TrainConfig, TrainData, TrainOptions, TrainSummary, Trainer};
use crate::error::{Error, Result};
use crate::loss::DistillConfig;

/// Partitions a run's CPU data-loader worker budget across `world_size` ranks (`0` stays `0`,
/// positive counts give each rank `(total_workers / world_size).max(1)`).
pub(super) fn partition_workers(total_workers: usize, world_size: usize) -> usize {
    if total_workers == 0 { 0 } else { (total_workers / world_size.max(1)).max(1) }
}

fn validate_swarm_devices(devices: &[Device]) -> Result<()> {
    let max = folo_api::MAX_SWARM_SIZE as usize;
    config_error_if!(
        !(2..=max).contains(&devices.len()),
        "local swarm requires between 2 and {max} devices, got {}",
        devices.len()
    );
    let any_cpu = devices.iter().any(|d| d.is_cpu());
    let any_gpu = devices.iter().any(|d| !d.is_cpu());
    config_error_if!(
        any_cpu && any_gpu,
        "local swarm cannot mix CPU and GPU devices ({})",
        format_device_list(devices)
    );
    for (i, &dev) in devices.iter().enumerate() {
        if !dev.is_cpu() && devices[..i].contains(&dev) {
            return Err(Error::Config(format!("duplicate GPU device {dev} in local swarm")));
        }
    }
    for &dev in devices {
        can_place(dev)?;
    }
    Ok(())
}

fn split_rank_options(
    exchanges: &[Arc<LocalExchange>],
    mut opts: TrainOptions,
    share_weights: bool,
) -> Result<Vec<TrainOptions>> {
    let world_size = exchanges.len();
    let shared_weights = if share_weights { opts.weights.take() } else { None };
    let (step_interval, stop, cache) = (opts.step_interval, opts.stop.clone(), opts.cache);
    let cache_dir = opts.cache_dir.clone();
    let mut rank_opts = Vec::with_capacity(world_size);
    let leader_ex = Arc::clone(&exchanges[0]) as Arc<dyn Exchange>;
    rank_opts.push(TrainOptions {
        swarm: Some(Swarm::new(0, world_size, leader_ex)?),
        weights: shared_weights.clone(),
        ..opts
    });
    for ex in &exchanges[1..] {
        let peer_ex = Arc::clone(ex) as Arc<dyn Exchange>;
        rank_opts.push(TrainOptions {
            swarm: Some(Swarm::new(ex.rank(), world_size, peer_ex)?),
            run_dir: None,
            events: None,
            step_interval,
            stop: stop.clone(),
            weights: shared_weights.clone(),
            cache,
            cache_dir: cache_dir.clone(),
            warnings: Vec::new(),
            program: None,
            after_epoch: None,
        });
    }
    Ok(rank_opts)
}

/// Pure core of per-GPU swarm `auto_batch` resolution over explicit device memory budgets.
///
/// Chooses the tightest fitting micro-batch across all participating devices, bounds `val_batch`
/// by `rank0_device`'s own plan (since only rank 0 validates), and compares pre-/post-plan
/// `resolved_wd_mode` on `probe_cfg` (matching single-GPU `apply_auto_batch` in `setup.rs`) so
/// transfer configs (e.g. ViT checkpoints) never spuriously pin `wd_eff`.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_swarm_auto_batch_for_budgets(
    cfg: &mut TrainConfig,
    probe_cfg: &mut TrainConfig,
    mconf: &ModelConfig,
    largest_shard: usize,
    nc: usize,
    vfm_channels: Option<usize>,
    rank0_device: Device,
    budgets: &[(Device, folo_gpu::MemoryBudget)],
) -> Result<Option<(AutoBatchPlan, Vec<Device>)>> {
    if budgets.is_empty() {
        return Ok(None);
    }
    let orig_wd = probe_cfg
        .resolved_wd_mode(probe_cfg.resolve_optimizer(largest_shard, nc).kind, probe_cfg.accumulate())
        .2;
    let req = build_auto_batch_request(probe_cfg, mconf, largest_shard, nc, vfm_channels)?;

    let mut plans = Vec::with_capacity(budgets.len());
    let mut reclaim = Vec::new();
    for (dev, budget) in budgets {
        let plan = super::auto_batch_plan(&req, budget)?;
        if !plan.fits {
            return Err(plan.does_not_fit(*dev, probe_cfg.amp));
        }
        if plan.needs_reclaim {
            reclaim.push(*dev);
        }
        plans.push((*dev, plan));
    }
    let Some((_, tightest)) = plans.iter().min_by_key(|(_, p)| (p.chosen_batch, p.chosen_val_batch)) else {
        return Ok(None);
    };
    let mut chosen = tightest.clone();
    if let Some((_, rank0_plan)) = plans.iter().find(|(dev, _)| *dev == rank0_device) {
        chosen.chosen_val_batch = chosen.chosen_val_batch.min(rank0_plan.chosen_val_batch);
    }
    (probe_cfg.batch, probe_cfg.nbs, probe_cfg.val_batch) =
        (chosen.chosen_batch, chosen.nominal_batch, chosen.chosen_val_batch);
    let post_kind = probe_cfg.resolve_optimizer(largest_shard, nc).kind;
    if probe_cfg.wd_eff.is_none()
        && (probe_cfg.resolved_wd_mode(post_kind, chosen.grad_accum).2 - orig_wd).abs() > 1e-12
    {
        probe_cfg.wd_eff = Some(orig_wd);
    }
    (cfg.batch, cfg.nbs, cfg.val_batch, cfg.wd_eff) =
        (probe_cfg.batch, probe_cfg.nbs, probe_cfg.val_batch, probe_cfg.wd_eff);
    Ok(Some((chosen, reclaim)))
}

/// Resolves a shared per-GPU `auto_batch` plan across every selected device so all ranks run
/// identical batch sizes, gradient accumulation, and optimizer schedules even on heterogeneous GPUs.
fn resolve_swarm_auto_batch(
    cfg: &mut TrainConfig,
    devices: &[Device],
    data: &TrainData,
    weights: Option<&ModelFile>,
    vfm_channels: Option<usize>,
) -> Result<Option<(AutoBatchPlan, String)>> {
    let (n_train, nc) = (data.train.len(), data.classes.len());
    if nc == 0 || n_train == 0 {
        return Ok(None);
    }
    let mut probe_cfg = TrainConfig { transfer: weights.is_some(), ..cfg.clone() };
    let transfer_mc = resolve_transfer_config(&mut probe_cfg, data, weights)?;
    let mconf = build_model_config(&probe_cfg, nc, false, transfer_mc.as_ref())?;
    let largest_shard = n_train.div_ceil(devices.len());
    let budgets: Vec<(Device, folo_gpu::MemoryBudget)> = devices
        .iter()
        .copied()
        .filter_map(|dev| folo_gpu::context_for(dev).map(|ctx| (dev, ctx.memory_budget())))
        .collect();
    let Some((chosen, reclaim)) = resolve_swarm_auto_batch_for_budgets(
        cfg,
        &mut probe_cfg,
        &mconf,
        largest_shard,
        nc,
        vfm_channels,
        devices[0],
        &budgets,
    )?
    else {
        return Ok(None);
    };
    for dev in reclaim {
        if let Some(ctx) = folo_gpu::context_for(dev) {
            ctx.release_memory().map_err(|e| Error::Core(e.into()))?;
        }
    }
    let line = chosen.summary_line();
    Ok(Some((chosen, line)))
}

/// How one rank's thread ended: its run's result, or `Err(())` when it panicked.
pub(super) type RankOutcome = std::result::Result<Result<TrainSummary>, ()>;

/// Takes the root-cause error out of `outcomes`: the first rank that aborted the group (e.g. GPU OOM on
/// rank 1), then any other failing or panicking rank in rank order. `None` when every rank succeeded.
pub(super) fn take_root_error(
    first_abort_rank: Option<usize>,
    outcomes: &mut [RankOutcome],
) -> Option<Error> {
    let rank = first_abort_rank
        .into_iter()
        .chain(0..outcomes.len())
        .find(|&r| outcomes.get(r).is_some_and(|o| !matches!(o, Ok(Ok(_)))))?;
    match std::mem::replace(&mut outcomes[rank], Err(())) {
        Ok(Err(e)) => Some(e),
        _ => Some(Error::Failed(format!("swarm worker {} panicked", rank + 1))),
    }
}

/// Multi-rank in-process trainer coordinating `world_size` [`Trainer`] instances over [`LocalExchange`].
///
/// Rank 0 owns progress events, validation, `config.json`, `metrics.jsonl`, and atomic checkpoints.
/// Every rank trains its own shard concurrently on its assigned [`Device`] and synchronizes weights,
/// BatchNorm statistics, EMA, optimizer slots, and AMP loss scalers in memory without networking.
pub struct LocalSwarmTrainer {
    devices: Vec<Device>,
    pub(super) trainers: Vec<Trainer>,
    control: GroupControl,
    stop: Arc<AtomicBool>,
}

/// One RAM cache for all workers, as each worker's loader would make it.
fn shared_ram(cfg: &TrainConfig, data: &TrainData, cache: CacheMode) -> Result<Option<Arc<RamCache>>> {
    let ds = data.train.as_ref();
    Ok(match cache {
        CacheMode::Ram if cfg.rect_train => Some(Arc::new(RamCache::new_raw(ds, cfg.imgsz)?)),
        CacheMode::Ram => Some(RamCache::for_square_loader(ds, cfg.imgsz, cfg.multi_scale)?),
        // The workers' loaders share the folder.
        CacheMode::Disk | CacheMode::None => None,
    })
}

/// The cached features of a run that learns from them, opened once, so that all workers read the same files.
fn shared_features(distill: Option<&DistillConfig>) -> Result<Option<Arc<VfmStore>>> {
    let spec = distill.filter(|d| d.has_vfm()).and_then(|d| d.vfm_dir.as_deref());
    Ok(spec.map(VfmStore::open_spec).transpose()?.map(Arc::new))
}

impl LocalSwarmTrainer {
    /// Builds a fresh local multi-device swarm across `devices` (`devices.len() >= 2`).
    pub fn new(
        mut cfg: TrainConfig,
        devices: Vec<Device>,
        data: TrainData,
        opts: TrainOptions,
    ) -> Result<Self> {
        validate_swarm_devices(&devices)?;
        config_error_if!(
            opts.swarm.is_some(),
            "LocalSwarmTrainer manages Swarm membership itself; leave TrainOptions::swarm unset"
        );
        let mut check_cfg = cfg.clone();
        check_cfg.device = devices[0].to_string();
        check_cfg.validate()?;
        let data = view(&cfg, data)?;
        if data.train.len() < devices.len() {
            return Err(Error::Dataset("a swarm needs at least one training image per worker".into()));
        }

        // A damaged file is refused here, before the RAM cache is made. Each worker opens and compares it again.
        let start = opts.weights.as_deref().map(|p| open_start(p, cfg.transfer_load_ema)).transpose()?;
        check_teachers(cfg.distill.as_ref())?;
        let features = shared_features(cfg.distill.as_ref())?;
        let requested_auto_batch = cfg.auto_batch;
        let auto_batch_resolved = if cfg.auto_batch {
            let channels = features.as_ref().map(|s| s.channels());
            resolve_swarm_auto_batch(&mut cfg, &devices, &data, start.as_ref(), channels)?
        } else {
            None
        };
        drop(start);
        let total_workers = cfg.workers;
        let shared = Shared { ram: shared_ram(&cfg, &data, opts.cache)?, features };
        let mut per_rank_base = cfg.clone();
        per_rank_base.auto_batch = false;
        per_rank_base.workers = partition_workers(total_workers, devices.len());

        let exchanges = LocalExchange::group(devices.len())?;
        let control = exchanges[0].control();
        let stop = opts.stop.clone();
        let rank_opts = split_rank_options(&exchanges, opts, true)?;
        drop(exchanges);

        let mut trainers = build_ranks_parallel(
            devices
                .iter()
                .copied()
                .zip(rank_opts)
                .map(|(dev, r_opts)| {
                    let mut r_cfg = per_rank_base.clone();
                    r_cfg.device = dev.to_string();
                    let r_data = data.clone();
                    let r_shared = shared.clone();
                    move || Trainer::new_from(r_cfg, Source::View(r_data, r_shared), r_opts)
                })
                .collect(),
        )?;

        finalize_rank0(&mut trainers[0], &devices, total_workers, requested_auto_batch, auto_batch_resolved);
        Ok(Self { devices, trainers, control, stop })
    }

    /// Resumes a swarm checkpoint across `devices` (`devices.len()` must match the checkpoint's `swarm_size`).
    pub fn resume(
        checkpoint: impl AsRef<Path>,
        devices: Vec<Device>,
        data: TrainData,
        opts: TrainOptions,
        overrides: ResumeOverrides,
    ) -> Result<Self> {
        validate_swarm_devices(&devices)?;
        config_error_if!(
            opts.swarm.is_some(),
            "LocalSwarmTrainer manages Swarm membership itself; leave TrainOptions::swarm unset"
        );
        let ckpt = checkpoint.as_ref();
        let shown = folo_api::json::path(ckpt);
        let file = super::open_checkpoint(ckpt)?;
        let c = file
            .checkpoint()
            .ok_or_else(|| Error::Config(format!("{shown} is a weights file, not a training checkpoint")))?;
        super::swarm::check_resume(&c.train, devices.len())?;
        let stored: TrainConfig = serde_json::from_value(c.train.clone())
            .map_err(|e| Error::Config(format!("{shown}: folo.train is not a TrainConfig: {e}")))?;
        let settings = c.train.clone();
        drop(file);
        let data = view(&stored, data)?;

        let total_workers = overrides.workers.unwrap_or(stored.workers);
        let rank_workers = partition_workers(total_workers, devices.len());
        let distill = overrides.distill.as_ref().or(stored.distill.as_ref());
        check_teachers(distill)?;
        let features = shared_features(distill)?;
        let shared = Shared { ram: shared_ram(&stored, &data, opts.cache)?, features };

        // Somebody may have replaced the file by now. All workers share this one, so they start from the same tensors.
        let file = super::open_checkpoint(ckpt)?;
        config_error_if!(
            file.checkpoint().is_none_or(|c| c.train != settings),
            "{shown} changed while the run was prepared; start again"
        );

        let exchanges = LocalExchange::group(devices.len())?;
        let control = exchanges[0].control();
        let stop = opts.stop.clone();
        let rank_opts = split_rank_options(&exchanges, opts, false)?;
        drop(exchanges);

        let mut trainers = build_ranks_parallel(
            devices
                .iter()
                .copied()
                .zip(rank_opts)
                .map(|(dev, r_opts)| {
                    let (r_file, r_data) = (&file, data.clone());
                    let mut r_ov = overrides.clone();
                    r_ov.device = Some(dev.to_string());
                    r_ov.workers = Some(rank_workers);
                    let r_shared = shared.clone();
                    move || Trainer::resume_from(ckpt, r_file, Source::View(r_data, r_shared), r_opts, r_ov)
                })
                .collect(),
        )?;

        let keep_auto = trainers[0].cfg.auto_batch;
        finalize_rank0(&mut trainers[0], &devices, total_workers, keep_auto, None);
        Ok(Self { devices, trainers, control, stop })
    }

    /// Devices participating in this local swarm, in rank order.
    pub fn devices(&self) -> &[Device] {
        &self.devices
    }

    /// Rank 0's resolved training configuration (`folo.train`).
    pub fn config(&self) -> &TrainConfig {
        self.trainers[0].config()
    }

    /// Rank 0's training batches per epoch (`nb`).
    pub fn batches_per_epoch(&self) -> usize {
        self.trainers[0].batches_per_epoch()
    }

    /// Batches per gradient accumulation window.
    pub fn accumulate(&self) -> usize {
        self.trainers[0].accumulate()
    }

    /// Rank 0's `Run.resolved` summary.
    pub fn resolved_train(&self) -> folo_api::ResolvedTrain {
        self.trainers[0].resolved_train()
    }

    /// Shared per-GPU auto-batch plan when `auto_batch` probed GPU VRAM on a fresh run.
    pub fn auto_batch_plan(&self) -> Option<&AutoBatchPlan> {
        self.trainers[0].auto_batch_plan()
    }

    /// All rank trainers (index = rank) for post-run inspection.
    pub fn trainers(&self) -> &[Trainer] {
        &self.trainers
    }

    /// Runs every rank concurrently on its own thread until completion, early stopping, cancellation,
    /// or error, always joining every worker thread before returning.
    ///
    /// Rank 0 reports the end of the run once every rank has joined: a follower's failure keeps its own
    /// error code there, and its resume advice names the checkpoint rank 0 (the only writer) last saved.
    pub fn run(&mut self) -> Result<TrainSummary> {
        for trainer in &self.trainers {
            trainer.check_at_boundary()?;
        }
        // All workers start from the same state and share the dataset, so one record is enough.
        if let Err(e) = self.trainers[0].keep_start_record() {
            return self.trainers[0].report_end(Err(e));
        }
        let control = self.control.clone();
        let stop = self.stop.clone();
        let mut outcomes: Vec<RankOutcome> = std::thread::scope(|scope| {
            let (mut handles, mut not_spawned) = (Vec::with_capacity(self.trainers.len()), None);
            for (rank, trainer) in self.trainers.iter_mut().enumerate() {
                let ctrl = control.clone();
                let rank_stop = stop.clone();
                let spawned = std::thread::Builder::new().name(format!("folo-swarm-{rank}")).spawn_scoped(
                    scope,
                    move || {
                        let guard = PanicAbortGuard::new(&ctrl.shared, rank);
                        let res = trainer.run_unreported();
                        guard.disarm();
                        match &res {
                            Err(e) => ctrl.shared.abort_from(Some(rank), e.summary()),
                            Ok(s) if s.status == RunStatus::Stopped || rank_stop.load(Ordering::Relaxed) => {
                                ctrl.shared.notify_cancel();
                            }
                            Ok(_) => {}
                        }
                        // The trainer outlives this thread, so its exchange is not dropped here.
                        ctrl.shared.detach(rank);
                        res
                    },
                );
                match spawned {
                    Ok(h) => handles.push(h),
                    Err(e) => {
                        let msg = format!("cannot spawn swarm worker thread {rank}: {e}");
                        control.shared.abort_from(Some(rank), msg.clone());
                        not_spawned = Some(Ok(Err(Error::Failed(msg))));
                        break;
                    }
                }
            }
            handles.into_iter().map(|h| h.join().map_err(|_| ())).chain(not_spawned).collect()
        });

        let first_abort_rank = self.control.shared.lock().first_abort_rank;
        let rank0_panicked = matches!(outcomes.first(), Some(Err(())));
        let end = match take_root_error(first_abort_rank, &mut outcomes) {
            Some(e) => Err(e),
            None => match outcomes.into_iter().next() {
                Some(Ok(Ok(summary))) => Ok(summary),
                _ => Err(Error::Failed("local swarm completed without a leader summary".into())),
            },
        };
        // A panicking rank 0 may have left its event sink half-used.
        if rank0_panicked { end } else { self.trainers[0].report_end(end) }
    }
}

fn finalize_rank0(
    rank0: &mut Trainer,
    devices: &[Device],
    total_workers: usize,
    auto_batch_enabled: bool,
    auto_batch_resolved: Option<(AutoBatchPlan, String)>,
) {
    if devices.iter().all(|d| !d.is_cpu()) {
        rank0.cfg.device = format_device_list(devices);
    }
    rank0.cfg.workers = total_workers;
    rank0.cfg.auto_batch = auto_batch_enabled;
    if let Some((plan, line)) = auto_batch_resolved {
        rank0.auto_batch_plan = Some(plan);
        rank0.pending_logs.push((LogLevel::Info, line));
    }
    rank0.pending_logs.push((
        LogLevel::Info,
        format!(
            "local swarm: {} workers ({}), batch {} per device (in-process LocalExchange)",
            devices.len(),
            format_device_list(devices),
            rank0.cfg.batch
        ),
    ));
}

pub(super) fn build_ranks_parallel<F>(builders: Vec<F>) -> Result<Vec<Trainer>>
where
    F: FnOnce() -> Result<Trainer> + Send,
{
    let outcomes: Vec<std::result::Result<Result<Trainer>, ()>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(builders.len());
        for (rank, build) in builders.into_iter().enumerate() {
            let spawned = std::thread::Builder::new()
                .name(format!("folo-swarm-init-{rank}"))
                .spawn_scoped(scope, build);
            match spawned {
                Ok(h) => handles.push(h),
                Err(e) => {
                    for h in handles {
                        let _ = h.join();
                    }
                    return vec![Ok(Err(Error::Failed(format!(
                        "cannot spawn swarm init thread {rank}: {e}"
                    ))))];
                }
            }
        }
        handles.into_iter().map(|h| h.join().map_err(|_| ())).collect()
    });
    let mut trainers = Vec::with_capacity(outcomes.len());
    for (rank, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            Ok(Ok(t)) => trainers.push(t),
            Ok(Err(e)) => return Err(e),
            Err(()) => return Err(Error::Failed(format!("swarm worker {} panicked during setup", rank + 1))),
        }
    }
    config_error_if!(
        trainers.iter().any(|t| !t.same_files(&trainers[0])),
        "the start weights or a teacher changed while the workers loaded them; start again"
    );
    Ok(trainers)
}

/// Trains a detector across `devices` in-process using synchronous local SGD over [`LocalExchange`].
///
/// Rank 0 owns validation, checkpoints, `config.json`, `metrics.jsonl`, and `opts.events`.
pub fn train_local_swarm(
    cfg: TrainConfig,
    devices: Vec<Device>,
    data: TrainData,
    opts: TrainOptions,
) -> Result<TrainSummary> {
    LocalSwarmTrainer::new(cfg, devices, data, opts)?.run()
}

/// Resumes a swarm checkpoint across `devices` in-process using [`LocalExchange`].
pub fn resume_local_swarm(
    checkpoint: impl AsRef<Path>,
    devices: Vec<Device>,
    data: TrainData,
    opts: TrainOptions,
    overrides: ResumeOverrides,
) -> Result<TrainSummary> {
    LocalSwarmTrainer::resume(checkpoint, devices, data, opts, overrides)?.run()
}
