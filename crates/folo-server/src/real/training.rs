//! Starting local or cloud training runs and reading their validation samples.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::http::StatusCode;
use folo_api::{
    BBox, CloudOffer, CloudPhase, Compute, DatasetFormat, LogLevel, Run, RunCloud, RunSamples, RunStatus,
    Sample, ScoredBox, TrainConfig,
};
use folo_core::Device;
use serde::Deserialize;

use crate::cloud::{self, Job, Mode};
use crate::engine::{self, engine_error};
use crate::error::{Error, Result};
use crate::index::{Index, absolute};
use crate::models::ModelRef;
use crate::runs::{CheckpointSnapshot, Ended, RunEntry};

use super::{RealStore, read_rw};

pub(super) fn check_trainable(idx: &Index) -> Result<()> {
    if idx.classes.is_empty() {
        return Err(Error::new(StatusCode::BAD_REQUEST, "invalid_config", "the dataset has no classes"));
    }
    if idx.splits.train == 0 {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            "the dataset has no training images",
        ));
    }
    Ok(())
}

pub(super) fn check_run_options(
    options: &crate::store::RunOptions,
    is_cloud: bool,
    check_retries: bool,
) -> Result<()> {
    crate::store::check_auto_batch_options(&options.auto_batch)?;
    crate::store::check_arch_override(options.arch.as_deref())?;
    if check_retries {
        crate::store::check_max_preempt_retries(options.max_preempt_retries, is_cloud)?;
    }
    if options.auto_batch.enabled && is_cloud {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            "auto_batch is not supported for cloud runs yet (pass an explicit integer `batch` for cloud compute)",
        )
        .hint("pick an integer `batch` for cloud runs, or omit `compute` to use auto-batch locally"));
    }
    Ok(())
}

impl RealStore {
    pub(super) fn start_run_with_options(
        &self,
        mut config: TrainConfig,
        checkpoint: Option<CheckpointSnapshot<'_>>,
        mut options: crate::store::RunOptions,
    ) -> Result<Run> {
        check_run_options(&options, config.compute.is_some(), true)?;
        let _files = read_rw(&self.files);
        crate::store::check_run_name(&config.name)?;
        let e = self.entry(&config.dataset_id)?;
        let idx = self.fresh_index(&e)?;
        check_trainable(&idx)?;
        let (weights, target) = self.run_settings(&mut config, &mut options.arch)?;
        let weights = weights.map(|m| m.path);
        let ds = self.dataset_ref(&e);
        if config.name.trim().is_empty() {
            config.name = crate::store::default_run_name_for_arch(
                &ds.name,
                crate::store::effective_arch(config.arch, options.arch.as_deref()),
            );
        }
        let val_offset = if idx.splits.val == 0 { 0 } else { idx.splits.train };
        match target {
            RunTarget::Cloud(cloud) => {
                let (compute, connected, offer) = *cloud;
                let device = format!("{} at {}", offer.gpu, connected.provider.info().name);
                let fingerprint = upload_fingerprint(ds.format, &idx);
                let entry = self.runs.create_cloud(
                    config,
                    ds,
                    weights,
                    checkpoint,
                    val_offset,
                    device,
                    run_cloud(&compute, &connected, offer),
                    options.max_preempt_retries,
                )?;
                self.start_cloud(entry, connected, Some(fingerprint))
            }
            RunTarget::Local(device) => self.runs.create_with_options(
                config,
                ds,
                weights,
                checkpoint,
                val_offset,
                engine::describe(device),
                options,
            ),
        }
    }

    pub(super) fn run_settings(
        &self,
        config: &mut TrainConfig,
        arch_override: &mut Option<String>,
    ) -> Result<(Option<ModelRef>, RunTarget)> {
        let weights = match &config.weights {
            Some(w) => {
                let m = self.model(w)?;
                config.arch = m.model.arch;
                *arch_override = m.arch_name.starts_with("folo2-").then(|| m.arch_name.clone());
                Some(m)
            }
            None => {
                if let Some(raw) = arch_override.as_deref() {
                    if let Some(parsed) = crate::store::check_arch_override(Some(raw))? {
                        config.arch = parsed;
                    }
                    if !raw.starts_with("folo2-") {
                        *arch_override = None;
                    }
                }
                None
            }
        };
        let mut check = folo_vision::TrainConfig::from_api_with_arch(config, arch_override.as_deref())
            .map_err(engine_error)?;
        check.device = "cpu".into();
        check.validate().map_err(engine_error)?;
        if let Some(compute) = config.compute.clone() {
            if arch_override.is_some() {
                return Err(Error::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_config",
                    "folo2 architectures are not supported for cloud runs yet (train locally, or use folo-n..folo-x for cloud compute)",
                )
                .hint("omit `compute` to train folo2 locally, or select a folo-n..folo-x architecture for cloud runs"));
            }
            cloud::check_device(config)?;
            let (connected, offer) = self.cloud.target(&compute)?;
            return Ok((weights, RunTarget::Cloud(Box::new((compute, connected, offer)))));
        }
        let device = engine::resolve(&config.device)?;
        if config.amp {
            folo_vision::train::amp_available(device).map_err(engine_error)?;
        }
        Ok((weights, RunTarget::Local(device)))
    }

    pub(super) fn start_cloud(
        &self,
        entry: Arc<RunEntry>,
        connected: cloud::Connected,
        fingerprint: Option<String>,
    ) -> Result<Run> {
        let job = Job { entry: entry.clone(), connected, upload: fingerprint };
        if let Err(e) = self.cloud.start(job, Mode::Start) {
            entry.execute(|| {
                entry.log(LogLevel::Error, e.body.message.clone());
                entry.set_outcome(RunStatus::Failed, Some(e.body.message.clone()), Some(e.body.code.clone()));
                Ended::Finished
            });
            return Err(e);
        }
        self.runs.snapshot(entry.id())
    }

    pub(super) fn samples(&self, id: &str, epoch: Option<u32>) -> Result<RunSamples> {
        let e = self.runs.get(id)?;
        let dir = e.dir().join("samples");
        let available = |n: u32| dir.join(format!("epoch_{n:03}.json")).is_file();
        let n =
            epoch.unwrap_or_else(|| (1..=e.run().epoch.max(1)).rev().find(|&n| available(n)).unwrap_or(0));
        let not_available = || {
            Error::new(
                StatusCode::NOT_FOUND,
                "epoch_not_available",
                format!("run '{id}' has no samples for epoch {n}"),
            )
            .hint("samples exist once an epoch is validated")
        };
        if n == 0 || !available(n) {
            return Err(not_available());
        }
        let text =
            std::fs::read_to_string(dir.join(format!("epoch_{n:03}.json"))).map_err(|_| not_available())?;
        let file: SamplesFile = serde_json::from_str(&text)
            .map_err(|err| Error::internal(format!("samples of epoch {n} of run '{id}': {err}")))?;
        let ds = e.dataset();
        let by_path: std::collections::HashMap<PathBuf, String> =
            match self.entry(&ds.id).and_then(|x| x.current()) {
                Ok(idx) => idx
                    .images
                    .iter()
                    .enumerate()
                    .map(|(i, im)| (absolute(&idx.root.join(&im.file)), i.to_string()))
                    .collect(),
                Err(_) => Default::default(),
            };
        let offset = e.val_offset();
        let name = |c: u32| file.classes.get(c as usize).cloned().unwrap_or_else(|| format!("class{c}"));
        let samples = file
            .samples
            .into_iter()
            .map(|s| Sample {
                image_id: s
                    .file
                    .as_ref()
                    .and_then(|f| by_path.get(&absolute(Path::new(f))).cloned())
                    .unwrap_or_else(|| (offset + s.index as u64).to_string()),
                dataset_id: ds.id.clone(),
                width: s.width,
                height: s.height,
                truth: s
                    .truth
                    .iter()
                    .map(|t| BBox { class: t.class, x1: t.x1, y1: t.y1, x2: t.x2, y2: t.y2 })
                    .collect(),
                pred: s
                    .pred
                    .iter()
                    .map(|p| ScoredBox {
                        class: p.class,
                        name: name(p.class),
                        score: p.score,
                        x1: p.x1,
                        y1: p.y1,
                        x2: p.x2,
                        y2: p.y2,
                    })
                    .collect(),
            })
            .collect();
        Ok(RunSamples { epoch: n, samples })
    }
}

pub(super) enum RunTarget {
    Cloud(Box<(Compute, cloud::Connected, CloudOffer)>),
    Local(Device),
}

#[derive(Deserialize)]
struct SamplesFile {
    classes: Vec<String>,
    samples: Vec<SampleRecord>,
}

#[derive(Deserialize)]
struct SampleRecord {
    index: usize,
    file: Option<String>,
    width: u32,
    height: u32,
    truth: Vec<BoxRecord>,
    pred: Vec<BoxRecord>,
}

#[derive(Deserialize)]
struct BoxRecord {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    class: u32,
    #[serde(default)]
    score: f32,
}

pub(super) fn upload_fingerprint(format: DatasetFormat, idx: &Index) -> String {
    let format =
        serde_json::to_value(format).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
    format!("dataset-{format}-{}", idx.fingerprint.hash)
}

pub(super) fn run_cloud(compute: &Compute, connected: &cloud::Connected, offer: CloudOffer) -> RunCloud {
    let info = connected.provider.info();
    RunCloud {
        connection_id: compute.connection_id.clone(),
        provider: info.id,
        offer,
        instance_id: None,
        phase: if info.provisions { CloudPhase::Provisioning } else { CloudPhase::Booting },
        progress: None,
        max_hours: compute.max_hours,
        deadline: None,
        cost_usd: None,
        synced: None,
        ended_in: None,
        unanswered_since: None,
    }
}
