//! Exporting a job's labeled images as a YOLO dataset, and handing its images to benchmarks.

use axum::http::StatusCode;
use folo_api::{
    Dataset, LabelDatasetRequest, LabelImageStatus, LabelSplitStrategy, LabelSplitSummary, LogLevel,
};

use crate::error::{Error, Result};
use crate::util::{claim_dir, slug};

use super::job::{Exporting, Job};
use super::splits::{
    SplitCandidate, SplitInput, ValidatedClips, plan_dataset_split, validate_dataset_request,
};
use super::validate::check_name;
use super::{JobImage, JobImages, Labeler, WrittenDataset, dataset, io_error};

fn is_reserved_test_record(
    r: &super::job::Record,
    val_set: &std::collections::HashSet<&str>,
    test_set: &std::collections::HashSet<&str>,
) -> bool {
    let Some(p) = r.provenance.as_deref() else { return false };
    let clip = p.clip.trim();
    let in_test_clips = !clip.is_empty() && test_set.contains(clip);
    let hinted_test =
        p.split_hint == Some(folo_api::Split::Test) && (clip.is_empty() || !val_set.contains(clip));
    in_test_clips || hinted_test
}

fn snapshot_split_input(
    job: &Job,
    state: &super::job::State,
    req: &LabelDatasetRequest,
    clips: &ValidatedClips,
) -> (SplitInput, Vec<String>) {
    let total_images = state.file.images.len() as u64;
    let val_set: std::collections::HashSet<&str> = clips.val.iter().map(String::as_str).collect();
    let test_set: std::collections::HashSet<&str> = clips.test.iter().map(String::as_str).collect();
    let (mut excluded_unlabeled, mut excluded_unreviewed) = (0u64, 0u64);
    let mut eligible = Vec::new();
    let mut unreviewed_reserved_test = Vec::new();
    let mut reserved_test_images = Vec::new();
    let check_reserved_test = req.reviewed_only && req.split_strategy == LabelSplitStrategy::TemporalBlocks;
    for r in &state.file.images {
        if r.provenance.as_deref().and_then(|p| p.split_hint) == Some(folo_api::Split::Test) {
            reserved_test_images.push(r.file.clone());
        }
        if r.status != LabelImageStatus::Labeled {
            excluded_unlabeled += 1;
            if check_reserved_test && is_reserved_test_record(r, &val_set, &test_set) {
                unreviewed_reserved_test.push(r.file.clone());
            }
        } else if req.reviewed_only && !r.reviewed {
            excluded_unreviewed += 1;
            if check_reserved_test && is_reserved_test_record(r, &val_set, &test_set) {
                unreviewed_reserved_test.push(r.file.clone());
            }
        } else {
            eligible.push(SplitCandidate {
                item: dataset::Item {
                    source: job.image_path(r),
                    file: r.file.clone(),
                    sha256: r.sha256.clone(),
                    width: r.width,
                    height: r.height,
                    boxes: r.boxes.clone(),
                },
                dhash: r.dhash,
                luma_sig: r.luma_sig.clone(),
                luma_sig_path: Some(job.luma_sig_path(&r.id)),
                provenance: r.provenance.clone(),
            });
        }
    }
    (
        SplitInput {
            total_images,
            excluded_unlabeled,
            excluded_unreviewed,
            eligible,
            unreviewed_reserved_test,
        },
        reserved_test_images,
    )
}

impl Labeler {
    /// `POST /api/label/jobs/{id}/dataset/preview`: previews train/val/test counts, exclusions and
    /// leakage audit without writing files or mutating the job.
    pub fn preview_dataset(&self, id: &str, req: &LabelDatasetRequest) -> Result<LabelSplitSummary> {
        let clips = validate_dataset_request(req)?;
        let job = self.job(id)?;
        let (input, reserved_test_images) = {
            let state = job.live()?;
            snapshot_split_input(&job, &state, req, &clips)
        };
        let mut summary = plan_dataset_split(input, req, false)?.summary;
        if req.split_strategy == LabelSplitStrategy::Random
            && req.refuse_discarding_test_holdout
            && !reserved_test_images.is_empty()
        {
            let sample = reserved_test_images.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
            let extra = if reserved_test_images.len() > 3 {
                format!(" (+{} more)", reserved_test_images.len() - 3)
            } else {
                String::new()
            };
            summary.warnings.push(format!(
                "{} reserved untouched test frame(s) ({sample}{extra}) would be discarded by random split; confirm retiring the holdout or use temporal_blocks.",
                reserved_test_images.len()
            ));
        }
        Ok(summary)
    }

    /// Writes the job's labeled images as a YOLO dataset into a new folder under `<data dir>/datasets`.
    pub fn write_dataset(&self, id: &str, req: &LabelDatasetRequest) -> Result<WrittenDataset> {
        let clips = validate_dataset_request(req)?;
        let export = Exporting::begin(self.job(id)?)?;
        let job = &export.0;
        let (name, classes, input, reserved_test_images) = {
            let state = job.lock();
            let name = match req.name.as_deref().map(str::trim).filter(|n| !n.is_empty()) {
                Some(name) => check_name(name)?,
                None => state.file.name.clone(),
            };
            let (input, reserved_test_images) = snapshot_split_input(job, &state, req, &clips);
            (name, state.file.classes.clone(), input, reserved_test_images)
        };
        if req.split_strategy == LabelSplitStrategy::Random
            && req.refuse_discarding_test_holdout
            && !reserved_test_images.is_empty()
        {
            let sample = reserved_test_images.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
            let extra = if reserved_test_images.len() > 3 {
                format!(" (+{} more)", reserved_test_images.len() - 3)
            } else {
                String::new()
            };
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_dataset",
                format!(
                    "labeling job '{id}' has {} reserved untouched test frame(s) ({sample}{extra}); random split would discard the test holdout",
                    reserved_test_images.len()
                ),
            )
            .hint("use split_strategy \"temporal_blocks\" to protect the untouched test holdout, or explicitly confirm retiring the holdout (refuse_discarding_test_holdout: false)"));
        }
        let eligible_missing: Vec<&dataset::Item> =
            input.eligible.iter().map(|c| &c.item).filter(|i| !i.source.is_file()).collect();
        if let Some(first) = eligible_missing.first() {
            return Err(missing_image_error(eligible_missing.len(), &first.source));
        }

        let plan = plan_dataset_split(input, req, true)?;
        if !plan.unreviewed_reserved_test.is_empty() {
            let sample = plan.unreviewed_reserved_test.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
            let extra = if plan.unreviewed_reserved_test.len() > 3 {
                format!(" (+{} more)", plan.unreviewed_reserved_test.len() - 3)
            } else {
                String::new()
            };
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_dataset",
                format!(
                    "labeling job '{id}' still has {} unreviewed reserved untouched test frame(s) ({sample}{extra})",
                    plan.unreviewed_reserved_test.len()
                ),
            )
            .hint("review or remove reserved test frames before exporting with reviewed_only so cross-split deduplication and guard gaps protect the test holdout"));
        }
        if plan.summary.eligible_images == 0 {
            if req.reviewed_only && plan.summary.excluded_unreviewed > 0 {
                return Err(Error::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_dataset",
                    format!(
                        "labeling job '{id}' has no reviewed images yet ({} labeled images are unreviewed)",
                        plan.summary.excluded_unreviewed
                    ),
                )
                .hint("review images first, or set reviewed_only to false"));
            }
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_dataset",
                format!("labeling job '{id}' has no labeled image yet"),
            )
            .hint("label images first: POST /api/label/jobs/{id}/start, or draw boxes by hand"));
        }
        if !plan.unmatched_val_clips.is_empty() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_dataset",
                format!("requested val_clips had unmatched clip(s): {}", plan.unmatched_val_clips.join(", ")),
            )
            .hint("check the clip names in val_clips or omit unmatched clips"));
        }
        if !plan.unmatched_test_clips.is_empty() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_dataset",
                format!(
                    "requested test_clips had unmatched clip(s): {}",
                    plan.unmatched_test_clips.join(", ")
                ),
            )
            .hint("check the clip names in test_clips or omit unmatched clips"));
        }
        if plan.train.is_empty() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_dataset",
                "no training images remained after applying the requested split, guard gap and deduplication filters",
            )
            .hint("adjust val_clips, test_clips, guard_gap_s or dedup_dhash_distance"));
        }

        let path = claim_dir(&self.datasets, &slug(&name, "labeled"))
            .map_err(|e| io_error("creating a folder in", &self.datasets, e))?;
        let write_manifest = req.split_strategy == LabelSplitStrategy::TemporalBlocks
            || req.reviewed_only
            || req.dedup_dhash_distance.is_some()
            || plan.dedup_ran
            || plan.had_video_provenance
            || !plan.summary.train_clips.is_empty()
            || !plan.summary.val_clips.is_empty()
            || !plan.summary.test_clips.is_empty()
            || plan.summary.test_images > 0;
        let train_refs: Vec<&dataset::Item> = plan.train.iter().collect();
        let val_refs: Vec<&dataset::Item> = plan.val.iter().collect();
        let test_refs: Vec<&dataset::Item> = plan.test.iter().collect();
        if let Err(e) = dataset::write_split(
            &path,
            &classes,
            &train_refs,
            &val_refs,
            &test_refs,
            dataset::PROVENANCE,
            write_manifest.then_some(&plan.summary),
        ) {
            let _ = std::fs::remove_dir_all(&path);
            return Err(e.into_api_error(true, "writing the dataset", &path));
        }
        Ok(WrittenDataset { name, path, summary: plan.summary, export })
    }

    /// Remembers the registered `dataset` on the job `written` was made from, and lets the job go.
    pub fn set_dataset(&self, written: WrittenDataset, dataset: &Dataset) {
        let job = &written.export.0;
        let mut state = job.lock();
        state.file.dataset_id = Some(dataset.id.clone());
        state.file.last_export = Some(written.summary.clone());
        let mut details = Vec::new();
        if dataset.splits.test > 0 {
            details.push(format!("{} untouched test", dataset.splits.test));
        }
        if written.summary.excluded_unreviewed > 0 {
            details.push(format!("{} unreviewed skipped", written.summary.excluded_unreviewed));
        }
        if written.summary.excluded_guard_gap > 0 {
            details.push(format!("{} guard-gap excluded", written.summary.excluded_guard_gap));
        }
        if written.summary.excluded_near_duplicates > 0 {
            details.push(format!("{} near-duplicates excluded", written.summary.excluded_near_duplicates));
        }
        let suffix = if details.is_empty() { String::new() } else { format!(" ({})", details.join(", ")) };
        job.log(
            &mut state,
            LogLevel::Info,
            format!(
                "dataset '{}' made: {} train and {} val images{suffix}",
                dataset.name, dataset.splits.train, dataset.splits.val
            ),
        );
        if let Err(e) = job.save(&state) {
            tracing::warn!(job = %job.id, "{e}");
        }
        job.emit_job(&state);
    }

    /// The images of job `id` with their files and boxes, in the order they were added.
    pub fn job_images(&self, id: &str, labeled_only: bool) -> Result<JobImages> {
        let job = self.job(id)?;
        let state = job.live()?;
        let images = state
            .file
            .images
            .iter()
            .filter(|r| !labeled_only || r.status == LabelImageStatus::Labeled)
            .map(|r| JobImage {
                file: r.file.clone(),
                path: job.image_path(r),
                sha256: r.sha256.clone(),
                width: r.width,
                height: r.height,
                boxes: if r.status == LabelImageStatus::Labeled { r.boxes.clone() } else { Vec::new() },
            })
            .collect();
        Ok(JobImages { name: state.file.name.clone(), classes: state.file.classes.clone(), images })
    }
}

pub(super) fn missing_image_error(count: usize, first: &std::path::Path) -> Error {
    let what = if count == 1 { "1 labeled image is".into() } else { format!("{count} labeled images are") };
    Error::new(
        StatusCode::NOT_FOUND,
        "image_not_found",
        format!("{what} no longer on disk, such as {}", first.display()),
    )
    .hint("put the folder back where it was, or remove those images from the job")
}
