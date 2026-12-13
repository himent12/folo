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
    /// True if this trainer currently holds verified best-epoch weights matching `self.best.epoch > 0`.
    pub fn has_best_weights(&self) -> bool {
        self.best.epoch > 0 && !matches!(self.best_weights, BestWeights::None)
    }

    /// Path to `run_dir/weights/best.folo` iff verified best-epoch weights are materialized there.
    pub fn materialized_best_path(&self) -> Option<&Path> {
        let dir = self.run_dir.as_ref()?;
        if self.best.epoch <= 0 {
            return None;
        }
        match &self.best_weights {
            BestWeights::DiskFile { path, is_staging: false } => {
                same_existing_file(path, &dir.join("weights").join("best.folo")).then_some(path.as_path())
            }
            _ => None,
        }
    }

    /// Atomically publish any deferred pre-resume best weights into `run_dir/weights/best.folo`.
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

    /// Consume the trainer and return an eval-mode [`FoloOmniModel`] carrying the best-epoch weights.
    pub fn into_best_model(self) -> Result<FoloOmniModel> {
        let Self { cfg, model, ema, optimizer, acc, best, best_hash, best_weights, .. } = self;

        if best.epoch > 0 {
            match best_weights {
                BestWeights::DiskFile { path, .. } => {
                    let src = ema.as_ref().map_or(&model, ModelEma::module);
                    let (target_dtype, head_mode, o2o_detach) =
                        (src.weight_dtype(), src.detect_head.head_mode(), src.detect_head.o2o_detach);
                    let expected_cfg = model.config().clone();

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
                    drop((optimizer, acc, ema, model));
                    if best_model.device() != cfg.device {
                        best_model.to_device(cfg.device)?;
                    }
                    best_model.eval();
                    return Ok(best_model);
                }
                BestWeights::CpuSnapshot { tensors, .. } => {
                    drop((optimizer, acc, ema));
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

        drop((optimizer, acc));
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

    pub(super) fn restore_resumed_best_weights(&mut self, ckpt_path: &Path) -> Result<()> {
        let expected_cfg = self.model.config().clone();
        let expected_hash = self.best_hash.as_deref();

        let mut candidates: Vec<(PathBuf, bool)> = Vec::with_capacity(4);
        let ckpt_dir = ckpt_path.parent();
        if let Some(dir) = ckpt_dir {
            if expected_hash.is_some() {
                candidates.extend([(dir.join("best.folo"), false), (dir.join(BEST_STAGING_FILENAME), true)]);
            } else if self.best_step.is_none() {
                candidates.push((dir.join("best.folo"), false));
            }
        }
        if let Some(ref run_dir) = self.run_dir
            && expected_hash.is_some()
        {
            let wdir = run_dir.join("weights");
            if !ckpt_dir.is_some_and(|cd| same_dir_path(cd, &wdir)) {
                candidates
                    .extend([(wdir.join("best.folo"), false), (wdir.join(BEST_STAGING_FILENAME), true)]);
            }
        }

        if let Some((cand_path, is_staging, loaded_m, actual_hash)) =
            candidates.into_iter().find_map(|(cand, is_staging)| {
                validate_best_candidate(&cand, &expected_cfg, expected_hash)
                    .map(|(m, h)| (cand, is_staging, m, h))
            })
        {
            self.best_hash = Some(actual_hash);
            let same_output_dir = self
                .run_dir
                .as_ref()
                .is_some_and(|dir| same_parent_dir(&cand_path, &dir.join("weights").join("best.folo")));
            self.best_weights = if same_output_dir {
                BestWeights::DiskFile { path: cand_path, is_staging }
            } else {
                BestWeights::CpuSnapshot {
                    tensors: loaded_m.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect(),
                    persist_on_checkpoint: self.run_dir.is_some(),
                }
            };
            return Ok(());
        }

        if self.best.epoch == self.start_epoch as i64 && self.best_step == Some(self.optimizer.step_count()) {
            let best_src = self.ema_model().unwrap_or(&self.model);
            self.best_weights = BestWeights::CpuSnapshot {
                tensors: snapshot_model_cpu(best_src)?,
                persist_on_checkpoint: self.run_dir.is_some(),
            };
        } else {
            self.best_weights = BestWeights::None;
        }
        Ok(())
    }
}

struct Hasher128 {
    h1: u64,
    h2: u64,
    len: u64,
}

impl Hasher128 {
    fn new() -> Self {
        Self { h1: 0xcbf2_9ce4_8422_2325, h2: 0x8422_2325_cbf2_9ce4, len: 0 }
    }

    fn mix(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.h1 = (self.h1 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            self.h2 = (self.h2.rotate_left(7) ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        self.len = self.len.wrapping_add(bytes.len() as u64);
        self.mix(bytes);
    }

    fn finish(mut self) -> String {
        let len_bytes = self.len.to_le_bytes();
        self.mix(&len_bytes);
        format!("{:016x}{:016x}", self.h1, self.h2)
    }
}

/// Compute a deterministic 128-bit hex content digest over `bytes`.
pub(crate) fn hash_bytes_128(bytes: &[u8]) -> String {
    let mut h = Hasher128::new();
    h.update(bytes);
    h.finish()
}

/// Compute a deterministic 128-bit hex content digest over `path` by streaming in 64 KiB chunks.
pub(crate) fn hash_file_128(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = Hasher128::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finish())
}

fn validate_best_candidate(
    path: &Path,
    expected_cfg: &OmniModelConfig,
    expected_hash: Option<&str>,
) -> Option<(FoloOmniModel, String)> {
    if !path.is_file() {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    let actual_hash = hash_bytes_128(&bytes);
    if expected_hash.is_some_and(|want| actual_hash != want) {
        return None;
    }
    let (model, meta) = load_omni_weights_from_bytes(bytes).ok()?;
    meta.model.same_architecture(expected_cfg).then_some((model, actual_hash))
}

fn same_existing_file(a: &Path, b: &Path) -> bool {
    std::fs::canonicalize(a).ok().zip(std::fs::canonicalize(b).ok()).is_some_and(|(ca, cb)| ca == cb)
}

fn normalize_dir(p: &Path) -> &Path {
    if p.as_os_str().is_empty() { Path::new(".") } else { p }
}

fn same_dir_path(a: &Path, b: &Path) -> bool {
    same_existing_file(normalize_dir(a), normalize_dir(b))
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
