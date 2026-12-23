//! Interactive in-process Agent Labeling fixtures behind [`MockBench`].

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;
use std::time::Duration;

use crate::api::mock::{DatasetFixture, MOCK_NOW, ensure, thumb_size};
use crate::api::time;
use crate::api::*;
use crate::synth::{Scene, hash};

use super::{BenchCtx, MockBench, MockBenchData, bad, err, find_job, find_job_idx, find_job_mut};

#[derive(Clone)]
pub(super) struct MockLabelImage {
    pub image: LabelImage,
    pub seed: u64,
    pub classes: u32,
}

impl MockLabelImage {
    pub fn scene(&self) -> Scene {
        Scene::generate(self.seed, self.classes.max(1), 8, false)
    }
}

fn new_label_image(id: String, file: String) -> LabelImage {
    LabelImage {
        id,
        file,
        width: 640,
        height: 480,
        status: LabelImageStatus::Pending,
        boxes: Vec::new(),
        source: None,
        error: None,
        reviewed: false,
        provenance: None,
    }
}

fn push_log(logs: &mut HashMap<String, Vec<LogLine>>, id: &str, now: i64, message: String) {
    logs.entry(id.into()).or_default().push(LogLine { t: time::format(now), level: LogLevel::Info, message });
}

fn sync_counts(d: &mut MockBenchData, job_id: &str) {
    if let Some(imgs) = d.label_images.get(job_id) {
        let mut c = LabelCounts { images: imgs.len() as u64, ..Default::default() };
        for m in imgs {
            match m.image.status {
                LabelImageStatus::Pending | LabelImageStatus::Labeling => c.pending += 1,
                LabelImageStatus::Labeled => {
                    c.labeled += 1;
                    c.boxes += m.image.boxes.len() as u64;
                }
                LabelImageStatus::Failed => c.failed += 1,
            }
        }
        if let Some(job) = d.jobs.iter_mut().find(|j| j.id == job_id) {
            job.counts = c;
        }
    }
}

fn no_image(id: &str) -> ApiError {
    err("image_not_found", format!("No image {id}"))
}

fn editable_image_pos(imgs: Option<&[MockLabelImage]>, image_id: &str) -> ApiResult<usize> {
    let imgs = imgs.ok_or_else(|| no_image(image_id))?;
    let pos = imgs.iter().position(|m| m.image.id == image_id).ok_or_else(|| no_image(image_id))?;
    ensure!(
        imgs[pos].image.status != LabelImageStatus::Labeling,
        err("label_job_active", "The agent is labeling this image right now.")
    );
    Ok(pos)
}

pub(super) fn seed_job_images(
    job_id: &str,
    classes: usize,
    labeled: u64,
    pending: u64,
    failed: u64,
) -> (Vec<MockLabelImage>, LabelCounts, Vec<LogLine>) {
    let (seed, total, cls) = (hash(job_id), labeled + pending + failed, classes.max(1) as u32);
    let mut boxes_total = 0u64;
    let out: Vec<MockLabelImage> = (0..total)
        .map(|i| {
            let s = seed ^ i.wrapping_mul(0x9E37);
            let mut image = new_label_image(format!("li_{:04}", i + 1), format!("frame_{:04}.jpg", i + 1));
            if i < labeled {
                image.boxes = Scene::generate(s, cls, 8, false).boxes(640, 480);
                boxes_total += image.boxes.len() as u64;
                (image.status, image.source, image.reviewed) =
                    (LabelImageStatus::Labeled, Some(LabelSource::Agent), i < labeled / 3);
            } else if i >= labeled + pending {
                image.status = LabelImageStatus::Failed;
                image.error = Some("Agent reply dropped: no valid JSON object found.".into());
            }
            MockLabelImage { image, seed: s, classes: cls }
        })
        .collect();
    let counts = LabelCounts { images: total, pending, labeled, failed, boxes: boxes_total };
    let line = |dt, message| LogLine { t: time::format(MOCK_NOW - dt), level: LogLevel::Info, message };
    let logs = vec![
        line(3600, format!("job {job_id}: loaded {total} images ({classes} classes)")),
        line(1800, format!("claude/sonnet: labeled {labeled} images ({boxes_total} boxes)")),
    ];
    (out, counts, logs)
}

fn validate_job(name: &str, classes: &[String]) -> ApiResult<(String, Vec<String>)> {
    let t = name.trim();
    ensure!(!t.is_empty(), bad("Job name is required."));
    ensure!(
        t.chars().count() <= 100 && !t.contains(['\n', '\r']),
        bad("Job name must be one line of at most 100 characters.")
    );
    ensure!((1..=80).contains(&classes.len()), bad("Provide between 1 and 80 classes."));
    let mut seen = HashSet::new();
    let cls: Vec<String> = classes
        .iter()
        .map(|raw| {
            let c = raw.trim();
            ensure!(
                !c.is_empty() && c.chars().count() <= 64 && !c.contains([',', ':', '\n', '\r']),
                bad(format!("Invalid class name `{c}`."))
            );
            ensure!(seen.insert(c.to_lowercase()), bad(format!("Duplicate class `{c}`.")));
            Ok(c.into())
        })
        .collect::<ApiResult<_>>()?;
    Ok((t.into(), cls))
}

impl MockBench {
    pub fn create_label_job(&self, req: &CreateLabelJob, ctx: BenchCtx<'_>) -> ApiResult<LabelJob> {
        let (name, classes) = validate_job(&req.name, &req.classes)?;
        ensure!(
            req.instructions.chars().count() <= 4000,
            bad("Instructions must be at most 4000 characters.")
        );
        ensure!(
            !req.path.as_deref().is_some_and(|p| p.trim().is_empty()),
            bad("Folder path cannot be blank.")
        );
        self.with(ctx, |d, _, now| {
            d.seq += 1;
            let id = format!("lb_{:04x}", (hash(&name) ^ d.seq) & 0xFFFF);
            let (imgs, counts, logs) =
                seed_job_images(&id, classes.len(), 0, if req.path.is_some() { 12 } else { 0 }, 0);
            let job = LabelJob {
                id: id.clone(),
                name,
                classes,
                instructions: req.instructions.trim().into(),
                created: time::format(now),
                status: LabelJobStatus::Idle,
                counts,
                run: None,
                usage: LabelUsage::default(),
                dataset_id: None,
                last_export: None,
            };
            d.label_img_seq.insert(id.clone(), imgs.len() as u64);
            d.label_images.insert(id.clone(), imgs);
            d.label_logs.insert(id, logs);
            d.jobs.insert(0, job.clone());
            Ok(job)
        })
    }

    pub fn update_label_job(&self, id: &str, req: &UpdateLabelJob, ctx: BenchCtx<'_>) -> ApiResult<LabelJob> {
        self.with(ctx, |d, _, _| {
            let has_boxes =
                d.label_images.get(id).is_some_and(|rows| rows.iter().any(|r| !r.image.boxes.is_empty()));
            let job = find_job_mut(&mut d.jobs, id)?;
            ensure!(!job.status.is_active(), err("label_job_active", "Stop the active agent run first."));
            ensure!(
                req.expect.as_ref().is_none_or(|e| e.matches(&job.name, &job.classes, &job.instructions)),
                err(
                    "label_job_changed",
                    "This field changed on the server. Reopen the job to review the latest value."
                )
            );
            let (name, classes) = validate_job(
                req.name.as_deref().unwrap_or(&job.name),
                req.classes.as_deref().unwrap_or(&job.classes),
            )?;
            ensure!(
                !has_boxes || folo_api::label_classes_keep_indices(&job.classes, &classes),
                bad("Existing boxes depend on the class order. Rename classes or add them at the end.")
            );
            if let Some(text) = &req.instructions {
                ensure!(text.chars().count() <= 4000, bad("Instructions must be at most 4000 characters."));
                job.instructions = text.trim().to_owned();
            }
            job.name = name;
            job.classes = classes;
            Ok(job.clone())
        })
    }

    pub fn delete_label_job(&self, id: &str, ctx: BenchCtx<'_>) -> ApiResult<()> {
        self.with(ctx, |d, _, _| {
            let idx = find_job_idx(&d.jobs, id)?;
            ensure!(
                !d.jobs[idx].status.is_active(),
                err("label_job_active", "Stop the active agent run first.")
            );
            d.jobs.remove(idx);
            d.label_images.remove(id);
            d.label_img_seq.remove(id);
            d.label_logs.remove(id);
            Ok(())
        })
    }

    pub fn import_label_images(
        &self,
        id: &str,
        req: &ImportLabelImages,
        ctx: BenchCtx<'_>,
    ) -> ApiResult<LabelImagesAdded> {
        let path = req.path.trim().trim_matches('"').trim_matches('\'');
        ensure!(!path.is_empty(), bad("Folder path is required."));
        self.with(ctx, |d, _, now| {
            let classes = find_job(&d.jobs, id)?.classes.len().max(1) as u32;
            let imgs = d.label_images.entry(id.into()).or_default();
            let seq = d.label_img_seq.entry(id.into()).or_insert_with(|| imgs.len() as u64);
            let added: Vec<LabelImage> = (0..8u64)
                .map(|_| {
                    *seq += 1;
                    let n = *seq;
                    let im = new_label_image(format!("li_{n:04}"), format!("import_{n:04}.jpg"));
                    imgs.push(MockLabelImage {
                        image: im.clone(),
                        seed: hash(&format!("{id}:{path}:{n}")),
                        classes,
                    });
                    im
                })
                .collect();
            sync_counts(d, id);
            let job = find_job(&d.jobs, id)?.clone();
            push_log(&mut d.label_logs, id, now, format!("added {} images from {path}", added.len()));
            Ok(LabelImagesAdded { added, skipped: Vec::new(), job })
        })
    }

    pub fn label_images(
        &self,
        id: &str,
        offset: u32,
        limit: u32,
        ctx: BenchCtx<'_>,
    ) -> ApiResult<LabelImagePage> {
        self.with(ctx, |d, _, _| {
            let _ = find_job(&d.jobs, id)?;
            let imgs = d.label_images.get(id).map(Vec::as_slice).unwrap_or(&[]);
            let lim = if limit == 0 { 100 } else { limit.min(1000) } as usize;
            let images = imgs.iter().skip(offset as usize).take(lim).map(|m| m.image.clone()).collect();
            Ok(LabelImagePage { total: imgs.len() as u64, images })
        })
    }

    pub fn label_image_pixels(
        &self,
        job_id: &str,
        image_id: &str,
        thumb: Option<u32>,
        ctx: BenchCtx<'_>,
    ) -> ApiResult<ImageData> {
        let src = self.with(ctx, |d, _, _| {
            let _ = find_job(&d.jobs, job_id)?;
            d.label_images
                .get(job_id)
                .and_then(|imgs| imgs.iter().find(|m| m.image.id == image_id))
                .cloned()
                .ok_or_else(|| no_image(image_id))
        })?;
        let (w, h, _) = thumb_size(src.image.width, src.image.height, thumb);
        Ok(ImageData::Rgba { width: w, height: h, pixels: src.scene().render(w, h) })
    }

    pub fn update_label_image(
        &self,
        job_id: &str,
        image_id: &str,
        req: &UpdateLabelImage,
        ctx: BenchCtx<'_>,
    ) -> ApiResult<LabelImage> {
        ensure!(req.boxes.is_some() || req.reviewed.is_some(), bad("Provide boxes or reviewed."));
        self.with(ctx, |d, _, _| {
            let num_classes = find_job(&d.jobs, job_id)?.classes.len() as u32;
            let pos = editable_image_pos(d.label_images.get(job_id).map(Vec::as_slice), image_id)?;
            let item = &mut d.label_images.get_mut(job_id).unwrap()[pos];
            ensure!(
                !req.expect.as_ref().is_some_and(|exp| label_box_revision(&item.image.boxes) != *exp),
                err("label_boxes_changed", "This image's boxes changed since you opened it.")
                    .with_hint("Reloaded the latest boxes from the server.")
                    .with_status(409)
            );
            if let Some(boxes) = &req.boxes {
                ensure!(!boxes.iter().any(|b| b.class >= num_classes), bad("Box class out of range."));
                (
                    item.image.boxes,
                    item.image.status,
                    item.image.source,
                    item.image.error,
                    item.image.reviewed,
                ) = (
                    boxes.clone(),
                    LabelImageStatus::Labeled,
                    Some(LabelSource::Manual),
                    None,
                    req.reviewed.unwrap_or(true),
                );
            } else if let Some(rev) = req.reviewed {
                ensure!(
                    item.image.status == LabelImageStatus::Labeled,
                    bad("Only a labeled image can be marked reviewed.")
                );
                item.image.reviewed = rev;
            }
            let updated = item.image.clone();
            sync_counts(d, job_id);
            Ok(updated)
        })
    }

    pub fn delete_label_image(&self, job_id: &str, image_id: &str, ctx: BenchCtx<'_>) -> ApiResult<()> {
        self.with(ctx, |d, _, _| {
            let _ = find_job(&d.jobs, job_id)?;
            let pos = editable_image_pos(d.label_images.get(job_id).map(Vec::as_slice), image_id)?;
            d.label_images.get_mut(job_id).unwrap().remove(pos);
            sync_counts(d, job_id);
            Ok(())
        })
    }

    pub fn start_labeling(&self, id: &str, req: &StartLabeling, ctx: BenchCtx<'_>) -> ApiResult<LabelJob> {
        self.with(ctx, |d, _, now| {
            let agent =
                d.agents.iter().find(|a| a.id == req.agent).cloned().ok_or_else(|| bad("Unknown agent."))?;
            ensure!(agent.available, err("not_supported", format!("{} is not installed.", agent.name)));
            ensure!(
                !find_job(&d.jobs, id)?.status.is_active(),
                err("label_job_active", "An agent run is already active.")
            );
            let imgs = d.label_images.entry(id.into()).or_default();
            let targets: Vec<usize> = imgs
                .iter()
                .enumerate()
                .filter(|(_, m)| match &req.image_ids {
                    Some(ids) => ids.contains(&m.image.id),
                    None => {
                        req.scope == LabelScope::All
                            || matches!(m.image.status, LabelImageStatus::Pending | LabelImageStatus::Failed)
                    }
                })
                .map(|(i, _)| i)
                .collect();
            ensure!(!targets.is_empty(), bad("Nothing to label in this scope."));
            let n = targets.len() as u64;
            for idx in targets {
                let m = &mut imgs[idx];
                m.image.boxes = m.scene().boxes(m.image.width, m.image.height);
                (m.image.status, m.image.source, m.image.error, m.image.reviewed) =
                    (LabelImageStatus::Labeled, Some(LabelSource::Agent), None, false);
            }
            let usage = LabelUsage {
                calls: n.div_ceil(4),
                input_tokens: n * 620,
                cached_input_tokens: 0,
                output_tokens: n * 95,
                cost_usd: (req.agent == LabelAgentId::Claude).then_some(n as f64 * 0.0007),
            };
            let model = req.model.clone().or(agent.default_model);
            let run = LabelRun {
                id: format!("lr_{:04x}", (hash(id) ^ d.seq) & 0xFFFF),
                agent: req.agent,
                model: model.clone(),
                effort: req.effort.unwrap_or(agent.default_effort),
                fast: req.fast,
                started: time::format(now),
                finished: Some(time::format(now)),
                total: n,
                done: n,
                failed: 0,
                outcome: Some(LabelOutcome::Completed),
                error: None,
                hint: None,
                usage,
            };
            d.seq += 1;
            sync_counts(d, id);
            let job = find_job_mut(&mut d.jobs, id)?;
            job.usage.add(&usage);
            (job.run, job.status) = (Some(run), LabelJobStatus::Idle);
            let snap = job.clone();
            push_log(
                &mut d.label_logs,
                id,
                now,
                format!(
                    "{}/{}: labeled {n} images",
                    req.agent.as_str(),
                    model.as_deref().unwrap_or("default")
                ),
            );
            Ok(snap)
        })
    }

    pub fn stop_labeling(&self, id: &str, ctx: BenchCtx<'_>) -> ApiResult<LabelJob> {
        self.with(ctx, |d, _, now| {
            let job = find_job_mut(&mut d.jobs, id)?;
            ensure!(job.status.is_active(), err("label_job_not_active", "No agent run is active."));
            job.status = LabelJobStatus::Idle;
            if let Some(r) = job.run.as_mut() {
                (r.outcome, r.finished) = (Some(LabelOutcome::Stopped), Some(time::format(now)));
            }
            Ok(job.clone())
        })
    }

    pub fn label_logs(&self, id: &str, ctx: BenchCtx<'_>) -> ApiResult<RunLogs> {
        self.with(ctx, |d, _, _| {
            let _ = find_job(&d.jobs, id)?;
            let lines = d.label_logs.get(id).cloned().unwrap_or_default();
            let total = lines.len() as u64;
            Ok(RunLogs { lines, total })
        })
    }

    pub fn label_events(
        this: Arc<Self>,
        id: &str,
        datasets: Vec<DatasetFixture>,
        models: Vec<Model>,
    ) -> ApiResult<LabelSubscription> {
        let initial = this.with((&datasets, &models), |d, _, _| Ok(find_job(&d.jobs, id)?.clone()))?;
        let (tx, rx) = channel();
        let (sub, cancel) = LabelSubscription::new(rx);
        let _ = tx.send(LabelEvent::Job(Box::new(initial.clone())));
        if this.frozen {
            return Ok(sub);
        }
        let jid = id.to_string();
        let mut last_job = initial;
        let mut last_log_len = this
            .with((&datasets, &models), |d, _, _| Ok(d.label_logs.get(&jid).map_or(0, Vec::len)))
            .unwrap_or(0);
        std::thread::spawn(move || {
            while !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let snap = this.with((&datasets, &models), |d, _, _| {
                    Ok((
                        find_job(&d.jobs, &jid)?.clone(),
                        d.label_logs.get(&jid).cloned().unwrap_or_default(),
                    ))
                });
                let Ok((job, logs)) = snap else { break };
                if job != last_job {
                    last_job = job.clone();
                    if tx.send(LabelEvent::Job(Box::new(job))).is_err() {
                        return;
                    }
                }
                if logs.len() > last_log_len {
                    if logs[last_log_len..].iter().any(|l| tx.send(LabelEvent::Log(l.clone())).is_err()) {
                        return;
                    }
                    last_log_len = logs.len();
                }
            }
        });
        Ok(sub)
    }

    pub fn create_label_dataset(
        &self,
        id: &str,
        req: &LabelDatasetRequest,
        ctx: BenchCtx<'_>,
    ) -> ApiResult<Dataset> {
        ensure!(
            (0.0..=0.5).contains(&req.val_fraction) && req.val_fraction.is_finite(),
            bad("val_fraction must be between 0 and 0.5.")
        );
        self.with(ctx, |d, _, now| {
            let job = find_job_mut(&mut d.jobs, id)?;
            ensure!(!job.status.is_active(), err("label_job_active", "Wait for the agent run to finish."));
            ensure!(job.counts.labeled > 0, err("invalid_dataset", "Label at least one image first."));
            let name =
                req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(&job.name).to_string();
            let labeled = job.counts.labeled;
            let val = ((labeled as f32 * req.val_fraction).round() as u64).min(labeled.saturating_sub(1));
            let train = labeled - val;
            d.seq += 1;
            let ds_id = format!("ds_{:04x}", (hash(&name) ^ d.seq) & 0xFFFF);
            job.dataset_id = Some(ds_id.clone());
            let ds = Dataset {
                id: ds_id,
                name: name.clone(),
                path: format!("D:/folo/datasets/{name}"),
                format: DatasetFormat::Yolo,
                classes: job.classes.clone(),
                splits: Splits { train, val, test: 0 },
                created: time::format(now),
                stats: None,
                revision: None,
            };
            push_log(
                &mut d.label_logs,
                id,
                now,
                format!("exported dataset {name} ({train} train, {val} val)"),
            );
            Ok(ds)
        })
    }
}

pub(super) fn seed_default_label_data(
    jobs: &mut [LabelJob],
) -> (HashMap<String, Vec<MockLabelImage>>, HashMap<String, Vec<LogLine>>) {
    let (mut images_map, mut logs_map) = (HashMap::new(), HashMap::new());
    for job in jobs.iter_mut() {
        let labeled = job.counts.labeled;
        let pending = job.counts.pending.saturating_sub(2);
        let (imgs, counts, logs) =
            seed_job_images(&job.id, job.classes.len(), labeled, pending, job.counts.pending - pending);
        job.counts = counts;
        images_map.insert(job.id.clone(), imgs);
        logs_map.insert(job.id.clone(), logs);
    }
    (images_map, logs_map)
}
