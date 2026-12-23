//! The labeling tools: agents, jobs, images, runs, a view of an image with its boxes, box edits, review and the
//! dataset export. The operations are [`crate::label::Labels`]'s (shared with `folo label`); this file adds path
//! handling, `--confine`, the blocking pool, the hints in MCP words and the one-line summaries.

use std::fmt::Write as _;

use base64::Engine as _;
use folo_api::{LabelDatasetRequest, LabelOutcome, StartLabeling};
use rmcp::model::ContentBlock;

use super::arguments::{check_range, ensure};
use super::curate::not_supported;
use super::dispatch::run_blocking;
use super::results::{Output, enum_word, fit_page, out, page_of_window, page_window, short};
use crate::errors::{Error, invalid_arguments};
use crate::label::hints::{self, Front};
use crate::label::{BoxEdit, Labels, looks_absolute};
use crate::server::Inner;
use crate::types::*;

/// Longest text beside a view (the box list is at most [`crate::label::VIEW_BOXES`] lines).
const MAX_VIEW_TEXT: usize = 16_000;
/// Most path entries `create_label_job` accepts per call (matches `CreateLabelJobArgs::paths` schema).
const MAX_LABEL_PATHS: usize = 100;

impl Inner {
    /// Runs labeling calls on the blocking pool (they read files or make HTTP requests); errors get MCP hints.
    async fn labels<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Labels) -> Result<T, Error> + Send + 'static,
    ) -> Result<T, Error> {
        let labels = self.labels.clone();
        run_blocking(move || f(&labels)).await.map_err(|e| hints::decorate(e, Front::Mcp))
    }

    /// Confines job `id` under `--confine` and runs `f(labels, &id)` on the blocking pool.
    async fn labels_job<T: Send + 'static>(
        &self,
        id: String,
        f: impl FnOnce(&Labels, &str) -> Result<T, Error> + Send + 'static,
    ) -> Result<T, Error> {
        if self.opts.confine {
            let (c, cid) = (self.confinement.clone(), id.clone());
            self.labels(move |l| c.label_job(l, &cid)).await?;
        }
        self.labels(move |l| f(l, &id)).await
    }

    /// Input paths of images to add, resolved locally or validated as absolute for a remote server.
    async fn label_paths(&self, paths: Vec<String>) -> Result<Vec<String>, Error> {
        if paths.is_empty() {
            return Ok(paths);
        }
        if self.labels.is_remote() {
            self.confine_reads("adding images")?;
            if let Some(p) = paths.iter().find(|p| !looks_absolute(p)) {
                let what = if p.starts_with('\\') { "has no drive letter" } else { "is relative" };
                return Err(invalid_arguments(format!(
                    "`{}` {what}: through `folo serve`, give the full path of the folder on the server's machine",
                    short(p, 80)
                )));
            }
            return Ok(paths);
        }
        let mut out = Vec::with_capacity(paths.len());
        for p in paths {
            out.push(crate::label::wire_path(&self.resolve(p).await?));
        }
        Ok(out)
    }

    /// With `--confine` through a server: refuses calls that read image files on the remote host.
    fn confine_reads(&self, doing: &str) -> Result<(), Error> {
        if self.opts.confine && self.labels.is_remote() {
            return Err(not_supported(
                format!(
                    "{doing} is not available with --confine through `folo serve` (it reads image files there)"
                ),
                "run `folo mcp --confine` on the data dir itself (no server), or without --confine",
            ));
        }
        Ok(())
    }

    pub(super) async fn list_label_jobs(&self, a: PageArgs) -> Result<Output, Error> {
        let (offset, limit) = page_window(a.cursor.as_deref(), a.limit)?;
        let c = self.confinement.clone();
        let jobs = self
            .labels(move |l| {
                Ok(l.job_list()?.into_iter().filter(|j| c.label_job(l, &j.id).is_ok()).collect())
            })
            .await?;
        let page = page_of_window(jobs, offset, limit);
        let names: Vec<_> = page
            .items
            .iter()
            .take(5)
            .map(|j| {
                format!("{} {} ({}/{} labeled)", j.id, short(&j.name, 40), j.counts.labeled, j.counts.images)
            })
            .collect();
        let summary = match page.total {
            0 => "no labeling jobs; create_label_job makes one".into(),
            n => format!("{n} labeling job(s): {}", names.join(", ")),
        };
        out(&page, summary)
    }

    pub(super) async fn create_label_job(&self, a: CreateLabelJobArgs) -> Result<Output, Error> {
        ensure(
            a.paths.len() <= MAX_LABEL_PATHS,
            format!("paths must have at most {MAX_LABEL_PATHS} entries, got {}", a.paths.len()),
        )?;
        if let Some(id) = a.job_id {
            ensure(
                a.name.is_none() && a.classes.is_none(),
                "name and classes are a new job's: leave them out with job_id",
            )?;
            ensure(!a.paths.is_empty(), "paths must name at least one folder or image file")?;
            let paths = self.label_paths(a.paths).await?;
            let r = self.labels_job(id, move |l, id| l.add_paths(id, &paths)).await?;
            return out(
                &r,
                format!("added {} ({} skipped); {} has {} images", r.added, r.skipped, r.job_id, r.images),
            );
        }
        let (Some(name), Some(classes)) = (a.name, a.classes) else {
            return Err(invalid_arguments("a new job needs name and classes (or give job_id to add images)"));
        };
        let (paths, instructions, labels) =
            (self.label_paths(a.paths).await?, a.instructions, self.labels.clone());
        let r = run_blocking(move || {
            labels
                .create_job(name, classes, instructions, &paths)
                .map_err(|f| hints::create_failed(f, Front::Mcp))
        })
        .await?;
        out(
            &r,
            format!("{}: {} images ({} skipped); start_labeling labels them", r.job_id, r.images, r.skipped),
        )
    }

    pub(super) async fn start_labeling(&self, a: StartLabelingArgs) -> Result<Output, Error> {
        self.confine_reads("labeling")?;
        let StartLabelingArgs { job_id, agent, model, effort, fast, scope, image_ids, note, batch, parallel } =
            a;
        let eff = effort.map_or("default", |e| e.as_str());
        let req = StartLabeling { agent, model, effort, fast, scope, image_ids, note, batch, parallel };
        let r = self.labels_job(job_id, move |l, id| l.start_run(id, req)).await?;
        let summary = format!(
            "{} ({}, {eff} effort) labels {} images of {}; follow it with label_status",
            agent.as_str(),
            r.model.as_deref().unwrap_or("its default model"),
            r.total,
            r.job_id
        );
        out(&r, summary)
    }

    pub(super) async fn stop_labeling(&self, a: JobIdArgs) -> Result<Output, Error> {
        let r = self.labels_job(a.job_id, |l, id| l.stop_run(id)).await?;
        out(
            &r,
            format!("{}: {} (calls in flight are ended; done images stay)", r.job_id, enum_word(r.status)),
        )
    }

    pub(super) async fn label_status(&self, a: LabelStatusArgs) -> Result<Output, Error> {
        check_range("log_lines", a.log_lines, 0, 50)?;
        let lines = a.log_lines as usize;
        let r = self.labels_job(a.job_id, move |l, id| l.status(id, lines)).await?;
        let mut summary = format!(
            "{} {}: {}/{} labeled, {} failed, {} reviewed",
            r.id,
            enum_word(r.status),
            r.counts.labeled,
            r.counts.images,
            r.counts.failed,
            r.reviewed.unwrap_or(0)
        );
        if let Some(run) = &r.run {
            let state = match run.outcome {
                None => "running",
                Some(LabelOutcome::Completed) => "completed",
                Some(LabelOutcome::Stopped) => "stopped",
                Some(LabelOutcome::Failed) => "failed (see log)",
            };
            let _ = write!(
                summary,
                "; run {} {}/{} ({} failed), {state}",
                run.agent.as_str(),
                run.done,
                run.total,
                run.failed
            );
            if let Some(err) = &run.error {
                let _ = write!(summary, ": {err}");
            }
            if let Some(hint) = &run.hint {
                let _ = write!(summary, " (hint: {hint})");
            }
        }
        let _ = write!(summary, "; {} in / {} out tokens", r.usage.input_tokens, r.usage.output_tokens);
        if let Some(cost) = r.usage.cost_usd {
            let _ = write!(summary, ", ${cost:.3}");
        }
        out(&r, summary)
    }

    pub(super) async fn list_label_images(&self, a: ListLabelImagesArgs) -> Result<Output, Error> {
        let (offset, limit) = page_window(a.cursor.as_deref(), a.limit)?;
        let (items, total) = self
            .labels_job(a.job_id, move |l, id| {
                l.image_page(id, a.status, a.reviewed, a.include_boxes, offset, limit)
            })
            .await?;
        let page = fit_page(items, offset, limit, total);
        let summary = if page.items.is_empty() {
            format!("0 of {total} images")
        } else {
            format!("{} of {total} images (from {})", page.items.len(), offset.saturating_add(1))
        };
        out(&page, summary)
    }

    pub(super) async fn view_label_image(&self, a: ViewLabelImageArgs) -> Result<Output, Error> {
        check_range("size", a.size, 256, 1568)?;
        ensure(a.from > 0, "from is a box number, 1 or more")?;
        self.confine_reads("viewing an image")?;
        let (r, jpeg) =
            self.labels_job(a.job_id, move |l, id| l.view(id, a.image_id.as_deref(), a.size, a.from)).await?;
        let mut o = out(&r, "")?;
        o.summary = match &r.image {
            Some(v) => crate::label::view_text(&r.job_id, v, &r.classes, r.to_review, MAX_VIEW_TEXT),
            None => format!("{}: nothing left to review (every labeled image is reviewed)", r.job_id),
        };
        if let Some(jpeg) = jpeg {
            o.links.push(ContentBlock::image(
                base64::engine::general_purpose::STANDARD.encode(&jpeg),
                "image/jpeg",
            ));
        }
        Ok(o)
    }

    pub(super) async fn set_label_boxes(&self, a: SetLabelBoxesArgs) -> Result<Output, Error> {
        let SetLabelBoxesArgs { job_id, image_id, expect, size, boxes, relabel, remove, add } = a;
        let edit = BoxEdit { expect, size, boxes, relabel, remove, add };
        let v = self.labels_job(job_id, move |l, id| l.set_boxes(id, &image_id, &edit)).await?;
        let summary = format!(
            "image {}: {} boxes saved (by hand, reviewed); revision {}",
            v.id, v.num_boxes, v.revision
        );
        out(&v, summary)
    }

    pub(super) async fn review_label_images(&self, a: ReviewLabelImagesArgs) -> Result<Output, Error> {
        let reviewed = a.reviewed;
        let r =
            self.labels_job(a.job_id, move |l, id| l.review(id, &a.image_ids, reviewed, &a.expect)).await?;
        let mut summary =
            format!("marked {} {}", r.updated, if reviewed { "reviewed" } else { "not reviewed" });
        if let Some(f) = r.failed.first() {
            let _ = write!(summary, " ({} failed, e.g. {}: {})", r.failed_total, f.id, f.code);
        }
        if let Some(n) = r.to_review {
            let _ = write!(summary, "; {n} left to review");
        }
        out(&r, summary)
    }

    pub(super) async fn export_label_dataset(&self, a: ExportLabelDatasetArgs) -> Result<Output, Error> {
        self.confine_reads("exporting a dataset")?;
        let req = LabelDatasetRequest {
            name: a.name,
            val_fraction: a.val_fraction,
            seed: a.seed,
            ..Default::default()
        };
        let r = self.labels_job(a.job_id, move |l, id| l.export(id, req)).await?;
        out(
            &r,
            format!(
                "dataset {} '{}': {} train, {} val images; train it with train {{ \"dataset_id\": \"{}\" }}",
                r.dataset_id,
                short(&r.name, 60),
                r.train,
                r.val,
                r.dataset_id
            ),
        )
    }
}
