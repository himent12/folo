//! Best-epoch weight materialization, crash-recovery staging resolution, `into_best_model()`,
//! and 128-bit content digest verification for [`super::OmniTrainer`].

use std::path::{Path, PathBuf};

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::{ModelEma, Module};

use super::BEST_STAGING_FILENAME;
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::io::{load_omni_weights_from_bytes, save_omni_weights_with_extra};
use crate::model::FoloOmniModel;
use crate::train::trainer::{BestWeights, OmniTrainer, restore_model_from_cpu_snapshot, snapshot_model_cpu};

impl OmniTrainer {
    /// True if this trainer currently holds verified best-epoch weights (on disk or in a CPU
    /// snapshot) matching `self.best.epoch > 0`.
    pub fn has_best_weights(&self) -> bool {
        self.best.epoch > 0 && !matches!(self.best_weights, BestWeights::None)
    }

    /// Path to `run_dir/weights/best.folo` if and only if verified best-epoch weights have already
    /// been materialized there on disk (never returns a stale, unpromoted staging, or corrupt path).
    pub fn materialized_best_path(&self) -> Option<&Path> {
        let dir = self.run_dir.as_ref()?;
        if self.best.epoch <= 0 {
            return None;
        }
        match &self.best_weights {
            BestWeights::DiskFile { path, is_staging: false } => {
                let expected = dir.join("weights").join("best.folo");
                same_existing_file(path, &expected).then_some(path.as_path())
            }
            _ => None,
        }
    }

    /// Atomically publish any deferred pre-resume best weights (crash-recovery staging promotion,
    /// cross-directory carry-over, or standalone exact-peak CPU snapshot) into
    /// `run_dir/weights/best.folo`.
    ///
    /// Called automatically before checkpoint writes in [`Self::train_epoch`] and by CLI callers
    /// after acquiring a run-directory lock so [`Self::resume`] itself stays strictly read-only.
    pub fn materialize_best_weights(&mut self) -> Result<Option<PathBuf>> {
        let Some(ref dir) = self.run_dir else {
            return Ok(None);
        };
        if self.best.epoch <= 0 {
            return Ok(None);
        }
        let wdir = dir.join("weights");
        let dst_best = wdir.join("best.folo");
        match &self.best_weights {
            BestWeights::None => Ok(None),
            BestWeights::DiskFile { path, is_staging } => {
                if !same_existing_file(path, &dst_best) {
                    std::fs::create_dir_all(&wdir)?;
                    if *is_staging && same_parent_dir(path, &dst_best) {
                        folo_nn::io::rename_over(path, &dst_best)?;
                    } else {
                        atomic_copy_file(path, &dst_best)?;
                    }
                    self.best_weights = BestWeights::DiskFile { path: dst_best.clone(), is_staging: false };
                }
                Ok(Some(dst_best))
            }
            BestWeights::CpuSnapshot { tensors, persist_on_checkpoint } => {
                if !*persist_on_checkpoint {
                    return Ok(None);
                }
                std::fs::create_dir_all(&wdir)?;
                let mut cpu_model = FoloOmniModel::new(self.model.config().clone(), &mut Rng::seed(0))?;
                let target_dt = self.ema_model().unwrap_or(&self.model).weight_dtype();
                if cpu_model.weight_dtype() != target_dt {
                    cpu_model.to_dtype(target_dt)?;
                }
                let snap_clone: Vec<(String, Tensor)> =
                    tensors.iter().map(|(n, t)| (n.clone(), t.clone())).collect();
                restore_model_from_cpu_snapshot(&cpu_model, snap_clone)?;
                let extra = self.latent_vae_extra_meta()?;
                save_omni_weights_with_extra(&dst_best, &cpu_model, &self.meta, None, &extra)?;
                self.best_hash = Some(hash_file_128(&dst_best)?);
                self.best_weights = BestWeights::DiskFile { path: dst_best.clone(), is_staging: false };
                Ok(Some(dst_best))
            }
        }
    }

    /// Consume the trainer and return an eval-mode [`FoloOmniModel`] on the trainer's configured
    /// device carrying the best-epoch weights recorded during training.
    ///
    /// - When at least one epoch recorded a best state (`best.epoch > 0`) and its weights were
    ///   captured (persisted in `run_dir/weights/best.folo` when `run_dir` is set, or snapshotted
    ///   in CPU RAM when `run_dir` is `None`), returns those best-epoch weights rather than the
    ///   final epoch's weights, releasing training buffers before moving to GPU so VRAM does not
    ///   spike.
    /// - If no epoch has recorded a best state yet (for example after [`Self::run_steps`] without
    ///   [`Self::train_epoch`]) or no pre-resume best weights artifact was recoverable, falls back
    ///   to an eval-mode copy of the EMA model (if enabled) or the live model.
    pub fn into_best_model(self) -> Result<FoloOmniModel> {
        let Self { cfg, model, ema, optimizer, acc, best, best_hash, best_weights, .. } = self;

        if best.epoch > 0 {
            match best_weights {
                BestWeights::DiskFile { path, .. } => {
                    let src = ema.as_ref().map_or(&model, ModelEma::module);
                    let target_dtype = src.weight_dtype();
                    let head_mode = src.detect_head.head_mode();
                    let o2o_detach = src.detect_head.o2o_detach;
                    let expected_cfg = model.config().clone();

                    // Read bytes once, verify digest before decoding (zero TOCTOU between hash
                    // check and weight load).
                    let bytes = std::fs::read(&path)?;
                    if let Some(ref want_hash) = best_hash {
                        let got_hash = hash_bytes_128(&bytes);
                        if got_hash != *want_hash {
                            return Err(OmniError::Invalid(format!(
                                "into_best_model: {} digest {got_hash} does not match expected {want_hash}",
                                path.display()
                            )));
                        }
                    }
                    let (mut best_model, meta) = load_omni_weights_from_bytes(bytes)?;
                    if !meta.model.same_architecture(&expected_cfg) {
                        return Err(OmniError::Invalid(format!(
                            "into_best_model: best.folo architecture {:?} does not match trainer model {:?}",
                            meta.model, expected_cfg
                        )));
                    }
                    best_model.detect_head.set_head_mode(head_mode)?;
                    best_model.detect_head.o2o_detach = o2o_detach;
                    best_model.set_grad_checkpoint(expected_cfg.grad_checkpoint);
                    if best_model.weight_dtype() != target_dtype {
                        best_model.to_dtype(target_dtype)?;
                    }
                    // Drop training allocations before uploading the restored checkpoint to GPU so
                    // peak VRAM stays bounded to a single model instance.
                    drop(optimizer);
                    drop(acc);
                    drop(ema);
                    drop(model);
                    if best_model.device() != cfg.device {
                        best_model.to_device(cfg.device)?;
                    }
                    best_model.eval();
                    return Ok(best_model);
                }
                BestWeights::CpuSnapshot { tensors, .. } => {
                    drop(optimizer);
                    drop(acc);
                    drop(ema);
                    let mut best_model = model;
                    if best_model.device() != cfg.device {
                        best_model.to_device(cfg.device)?;
                    }
                    restore_model_from_cpu_snapshot(&best_model, tensors)?;
                    best_model.eval();
                    return Ok(best_model);
                }
                BestWeights::None => {}
            }
        }

        drop(optimizer);
        drop(acc);
        let mut best_model = model;
        if best_model.device() != cfg.device {
            best_model.to_device(cfg.device)?;
        }
        if let Some(ema) = ema {
            let _ng = folo_core::no_grad();
            for (dst, src) in best_model.named_tensors().iter().zip(ema.module().named_tensors()) {
                debug_assert_eq!(dst.name, src.name);
                let src_dev = if src.tensor.device() == dst.tensor.device() {
                    src.tensor
                } else {
                    src.tensor.to_device(dst.tensor.device())?
                };
                dst.tensor.copy_from(&src_dev)?;
            }
            drop(ema);
        }
        best_model.eval();
        Ok(best_model)
    }

    /// Resolve and validate pre-resume best weights for `ckpt_path` strictly READ-ONLY (zero
    /// filesystem writes or renames during trainer construction so callers can safely acquire
    /// output-directory locks before any mutation occurs).
    pub(super) fn restore_resumed_best_weights(&mut self, ckpt_path: &Path) -> Result<()> {
        let expected_cfg = self.model.config().clone();
        let expected_hash = self.best_hash.as_deref();

        // Candidate provenance rules:
        // - `expected_hash.is_some()`: check `ckpt_dir/{best.folo, best.staging.folo}` and (when
        //   different) `run_dir/weights/{best.folo, best.staging.folo}`; every candidate MUST match
        //   the 128-bit digest.
        // - `expected_hash.is_none() && best_step.is_none()` (legacy pre-PR checkpoint): check ONLY
        //   `ckpt_dir/best.folo` (never `best.staging.folo` and never another `run_dir`).
        // - `expected_hash.is_none() && best_step.is_some()` (new checkpoint saved without a disk
        //   `best.folo`): never adopt an unverified sibling file; use exact-peak proof or fallback.
        let mut candidates: Vec<(PathBuf, bool)> = Vec::with_capacity(4);
        let ckpt_dir = ckpt_path.parent();
        if let Some(dir) = ckpt_dir {
            if expected_hash.is_some() {
                candidates.push((dir.join("best.folo"), false));
                candidates.push((dir.join(BEST_STAGING_FILENAME), true));
            } else if self.best_step.is_none() {
                candidates.push((dir.join("best.folo"), false));
            }
        }
        if let Some(ref run_dir) = self.run_dir
            && expected_hash.is_some()
        {
            let wdir = run_dir.join("weights");
            if !ckpt_dir.is_some_and(|cd| same_dir_path(cd, &wdir)) {
                candidates.push((wdir.join("best.folo"), false));
                candidates.push((wdir.join(BEST_STAGING_FILENAME), true));
            }
        }

        let mut matched: Option<(PathBuf, bool, FoloOmniModel, String)> = None;
        for (cand, is_staging) in candidates {
            if let Some((loaded_m, actual_hash)) =
                validate_best_candidate(&cand, &expected_cfg, expected_hash)
            {
                matched = Some((cand, is_staging, loaded_m, actual_hash));
                break;
            }
        }

        if let Some((cand_path, is_staging, loaded_m, actual_hash)) = matched {
            self.best_hash = Some(actual_hash);
            let same_output_dir = self
                .run_dir
                .as_ref()
                .is_some_and(|dir| same_parent_dir(&cand_path, &dir.join("weights").join("best.folo")));
            if same_output_dir {
                self.best_weights = BestWeights::DiskFile { path: cand_path, is_staging };
            } else {
                // Either `run_dir` is `None` or resuming into a DIFFERENT output directory: retain
                // the already-loaded verified CPU tensors directly (zero duplicate allocation and
                // immune to concurrent mutation of the source directory before materialization).
                let tensors = loaded_m.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();
                self.best_weights =
                    BestWeights::CpuSnapshot { tensors, persist_on_checkpoint: self.run_dir.is_some() };
            }
            return Ok(());
        }

        // No valid on-disk best artifact matched. Recover from the resumed checkpoint itself ONLY
        // when we have explicit proof (`best.epoch == start_epoch && best_step == step_count`) that
        // the checkpoint weights have not been mutated past the recorded peak (e.g. by `run_steps`).
        if self.best.epoch == self.start_epoch as i64 && self.best_step == Some(self.optimizer.step_count()) {
            let best_src = self.ema_model().unwrap_or(&self.model);
            self.best_weights = BestWeights::CpuSnapshot {
                tensors: snapshot_model_cpu(best_src)?,
                persist_on_checkpoint: self.run_dir.is_some(),
            };
        } else {
            // Identical documented fallback for both `run_dir = Some` and `run_dir = None`: do not
            // fail resuming an otherwise valid `last.folo`, and fall back to eval-mode EMA/live on
            // `into_best_model()` if no later epoch improves.
            self.best_weights = BestWeights::None;
        }
        Ok(())
    }
}

/// Compute a deterministic 128-bit hex content digest over `bytes`.
pub(crate) fn hash_bytes_128(bytes: &[u8]) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in bytes {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.rotate_left(7) ^ u64::from(b);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    for b in (bytes.len() as u64).to_le_bytes() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.rotate_left(7) ^ u64::from(b);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    format!("{h1:016x}{h2:016x}")
}

/// Compute a deterministic 128-bit hex content digest over `path` by streaming in 64 KiB chunks.
pub(crate) fn hash_file_128(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut len: u64 = 0;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        len = len.wrapping_add(n as u64);
        for &b in &buf[..n] {
            h1 ^= u64::from(b);
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.rotate_left(7) ^ u64::from(b);
            h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    for b in len.to_le_bytes() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.rotate_left(7) ^ u64::from(b);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    Ok(format!("{h1:016x}{h2:016x}"))
}

fn validate_best_candidate(
    path: &Path,
    expected_cfg: &OmniModelConfig,
    expected_hash: Option<&str>,
) -> Option<(FoloOmniModel, String)> {
    if !path.is_file() {
        return None;
    }
    // Read once so digest verification and model deserialization inspect the exact same bytes.
    let bytes = std::fs::read(path).ok()?;
    let actual_hash = hash_bytes_128(&bytes);
    if let Some(want) = expected_hash
        && actual_hash != want
    {
        return None;
    }
    let (model, meta) = load_omni_weights_from_bytes(bytes).ok()?;
    if !meta.model.same_architecture(expected_cfg) {
        return None;
    }
    Some((model, actual_hash))
}

fn same_existing_file(a: &Path, b: &Path) -> bool {
    std::fs::canonicalize(a).ok().zip(std::fs::canonicalize(b).ok()).is_some_and(|(ca, cb)| ca == cb)
}

fn normalize_dir(p: &Path) -> &Path {
    if p.as_os_str().is_empty() { Path::new(".") } else { p }
}

fn same_dir_path(a: &Path, b: &Path) -> bool {
    std::fs::canonicalize(normalize_dir(a))
        .ok()
        .zip(std::fs::canonicalize(normalize_dir(b)).ok())
        .is_some_and(|(ca, cb)| ca == cb)
}

fn same_parent_dir(a: &Path, b: &Path) -> bool {
    a.parent().zip(b.parent()).is_some_and(|(pa, pb)| same_dir_path(pa, pb))
}

fn atomic_copy_file(src: &Path, dst: &Path) -> Result<()> {
    let parent = dst
        .parent()
        .ok_or_else(|| OmniError::Invalid(format!("destination path has no parent: {}", dst.display())))?;
    std::fs::create_dir_all(parent)?;
    let tmp = folo_nn::io::temp_path(parent)?;
    let copy_res = std::fs::copy(src, &tmp).and_then(|_| folo_nn::io::rename_over(&tmp, dst));
    if let Err(err) = copy_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}
