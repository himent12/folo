//! Shared labeling operations for MCP tools and `folo label`, returning [`crate::types::label`] types.
//! Errors carry no front-end hint ([`super::hints::decorate`] supplies one).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use folo_api::{
    BBox, CreateLabelJob, LabelDatasetRequest, LabelImage, LabelImageStatus, LabelJob, ReviewLabelImages,
    StartLabeling, UpdateLabelImage, label_box_revision,
};
use folo_server::label::LabelImageQuery;
use http::StatusCode;

use super::Labels;
use super::compact::{self, frame, from_view, to_view};
use crate::errors::{Error, invalid_arguments};
use crate::types::label::*;

const PAGE: u64 = 1000;
/// Most images one review marks.
pub const MAX_REVIEW: usize = 500;
const MAX_IMAGE_ID: usize = 128;

/// `set_label_boxes`: all the boxes, or edits of the current ones by 1-based number, in view pixels.
#[derive(Clone, Debug, Default)]
pub struct BoxEdit {
    pub expect: Option<String>,
    pub size: Option<[u32; 2]>,
    pub boxes: Option<Vec<PxBox>>,
    pub relabel: Vec<[u32; 2]>,
    pub remove: Vec<u32>,
    pub add: Vec<PxBox>,
}

impl BoxEdit {
    fn edits(&self) -> bool {
        !(self.remove.is_empty() && self.relabel.is_empty() && self.add.is_empty())
    }
    fn coordinates(&self) -> bool {
        !self.add.is_empty() || self.boxes.as_ref().is_some_and(|b| !b.is_empty())
    }
}

/// `create_label_job` failure: the error, plus the job id if an earlier path had already been added.
#[derive(Debug)]
pub struct CreateFailed {
    pub error: Error,
    pub made: Option<String>,
}

/// `409 label_boxes_changed`: the image's boxes are not those of revision `expect`.
pub fn boxes_changed(image_id: &str, expect: &str, now: &str) -> Error {
    Error::new(
        StatusCode::CONFLICT,
        "label_boxes_changed",
        format!("image '{image_id}' has other boxes than revision {expect} (now {now})"),
    )
}

fn check_image_id(id: &str) -> Result<(), Error> {
    if id.is_empty() || id.len() > MAX_IMAGE_ID || id.contains(',') {
        return Err(invalid_arguments(format!("`{}` is not an image id", crate::tools::short(id, 40))));
    }
    Ok(())
}

fn check_frame(f: [u32; 2], width: u32, height: u32) -> Result<(), Error> {
    let [fw, fh] = f;
    if fw == 0 || fh == 0 || fw > 8192 || fh > 8192 || frame(width, height, fw.max(fh)) != f {
        let example = frame(width, height, DEFAULT_VIEW_SIZE);
        return Err(invalid_arguments(format!(
            "size [{fw}, {fh}] does not have the image's shape ({width}x{height}): give the size of the view the \
             boxes were read on, e.g. [{}, {}]",
            example[0], example[1]
        )));
    }
    Ok(())
}

fn run_key(j: &LabelJob) -> Option<(&str, &str)> {
    j.run.as_ref().map(|r| (r.id.as_str(), r.started.as_str()))
}

fn status_result(
    job: LabelJob,
    reviewed: Option<u64>,
    log: Option<&[folo_api::LogLine]>,
) -> LabelStatusResult {
    LabelStatusResult {
        id: job.id,
        name: job.name,
        status: job.status,
        classes: job.classes,
        counts: job.counts,
        reviewed,
        run: job.run.map(Into::into),
        usage: job.usage,
        dataset_id: job.dataset_id,
        log: log.map(|l| l.iter().map(compact::log_line).collect()),
    }
}

fn validate_class(what: &str, c: u32, classes: u32) -> Result<(), Error> {
    (c < classes).then_some(()).ok_or_else(|| {
        invalid_arguments(format!(
            "{what}: class {c} is not one of the job's {classes} classes (0 to {})",
            classes.saturating_sub(1)
        ))
    })
}

fn parse_new_box(what: &str, p: &PxBox, classes: u32, size: (u32, u32), f: [u32; 2]) -> Result<BBox, Error> {
    validate_class(what, p[0], classes)?;
    let [_, x1, y1, x2, y2] = *p;
    if x1 >= x2 || y1 >= y2 || x2 > f[0] || y2 > f[1] {
        return Err(invalid_arguments(format!(
            "{what}: {p:?} is not [class, x1, y1, x2, y2] with x1 < x2 <= {} and y1 < y2 <= {} (pixels of the {}x{} view)",
            f[0], f[1], f[0], f[1]
        )));
    }
    let b = from_view(p, size, f);
    if b.x2 - b.x1 < 1.0 || b.y2 - b.y1 < 1.0 {
        return Err(invalid_arguments(format!("{what}: {p:?} is less than a pixel of the image")));
    }
    Ok(b)
}

impl Labels {
    /// The job with its review count and its last `log_lines` log lines (`label_status`).
    pub fn status(&self, id: &str, log_lines: usize) -> Result<LabelStatusResult, Error> {
        let job = self.job(id)?;
        let reviewed = self.count(id, Some(LabelImageStatus::Labeled), Some(true))?;
        let log = if log_lines == 0 { Vec::new() } else { self.logs(id, log_lines)? };
        Ok(status_result(job, Some(reviewed), Some(&log)))
    }

    /// [`Self::status`] of a job already read, omitting review count/log if a newer run superseded `job`.
    pub fn status_of(&self, job: LabelJob, log_lines: usize) -> LabelStatusResult {
        let mut reviewed = self.count(&job.id, Some(LabelImageStatus::Labeled), Some(true)).ok();
        let mut log = (log_lines > 0).then(|| self.logs(&job.id, log_lines).ok()).flatten();
        if (reviewed.is_some() || log.is_some())
            && self.job(&job.id).ok().is_none_or(|now| run_key(&now) != run_key(&job))
        {
            (reviewed, log) = (None, None);
        }
        status_result(job, reviewed, log.as_deref())
    }

    fn count(
        &self,
        id: &str,
        status: Option<LabelImageStatus>,
        reviewed: Option<bool>,
    ) -> Result<u64, Error> {
        Ok(self.images(id, &LabelImageQuery { status, reviewed, limit: 0, ..Default::default() })?.total)
    }

    /// Labeled images of job `id` that are not reviewed.
    pub fn to_review(&self, id: &str) -> Result<u64, Error> {
        self.count(id, Some(LabelImageStatus::Labeled), Some(false))
    }

    /// Image `image_id` of job `id` (exact id).
    pub fn image_record(&self, id: &str, image_id: &str) -> Result<LabelImage, Error> {
        check_image_id(image_id)?;
        let q = LabelImageQuery {
            ids: Some(HashSet::from([image_id.to_string()])),
            limit: 1,
            ..Default::default()
        };
        self.images(id, &q)?.images.into_iter().find(|i| i.id == image_id).ok_or_else(|| {
            Error::new(
                StatusCode::NOT_FOUND,
                "image_not_found",
                format!("labeling job '{id}' has no image '{image_id}'"),
            )
        })
    }

    /// A page of job `id`'s images as summaries (`list_label_images`).
    pub fn image_page(
        &self,
        id: &str,
        status: Option<LabelImageStatus>,
        reviewed: Option<bool>,
        include_boxes: bool,
        offset: u64,
        limit: u64,
    ) -> Result<(Vec<LabelImageSummary>, u64), Error> {
        let page = self.images(
            id,
            &LabelImageQuery { status, reviewed, offset, limit: limit.min(PAGE), ..Default::default() },
        )?;
        Ok((page.images.iter().map(|i| compact::image_summary(i, include_boxes)).collect(), page.total))
    }

    /// Renders `image_id` (or the next unreviewed labeled image) with numbered boxes and pixel ticks.
    pub fn view(
        &self,
        id: &str,
        image_id: Option<&str>,
        size: u32,
        from: u32,
    ) -> Result<(LabelImageViewResult, Option<Vec<u8>>), Error> {
        let job = self.job(id)?;
        let image = match image_id {
            Some(iid) => Some(self.image_record(id, iid)?),
            None => self
                .images(
                    id,
                    &LabelImageQuery {
                        status: Some(LabelImageStatus::Labeled),
                        reviewed: Some(false),
                        limit: 1,
                        ..Default::default()
                    },
                )?
                .images
                .pop(),
        };
        let to_review = self.to_review(id)?;
        let mut result =
            LabelImageViewResult { job_id: job.id, classes: job.classes, to_review, image: None };
        let Some(image) = image else { return Ok((result, None)) };
        let f = frame(image.width, image.height, size);
        let jpeg = self.image(id, &image.id, size)?;
        let draw: Vec<_> = image
            .boxes
            .iter()
            .map(|b| (b.class, compact::view_corners(b, (image.width, image.height), f)))
            .collect();
        let drawn = super::view::render(&jpeg.bytes, f, &draw)?;
        result.image = Some(compact::image_view(&image, f, from));
        Ok((result, Some(drawn)))
    }

    /// Changes image `image_id`'s boxes (`set_label_boxes`) on expected revision `edit.expect`.
    pub fn set_boxes(&self, id: &str, image_id: &str, edit: &BoxEdit) -> Result<LabelImageView, Error> {
        if edit.boxes.is_some() == edit.edits() {
            return Err(invalid_arguments(
                "give `boxes` (all of them), or edits of the current ones (`relabel`, `remove`, `add`)",
            ));
        }
        let expect = edit.expect.as_deref().ok_or_else(|| {
            invalid_arguments("give `expect`: the `revision` of the boxes the edit was made on, as view_label_image showed it")
        })?;
        if edit.coordinates() && edit.size.is_none() {
            return Err(invalid_arguments(
                "give `size`: the [width, height] of the view the boxes were read on, as view_label_image returned \
                 it (coordinates of another view would be saved at the wrong scale)",
            ));
        }
        let classes = self.job(id)?.classes.len() as u32;
        let image = self.image_record(id, image_id)?;
        let now = label_box_revision(&image.boxes);
        if expect != now {
            return Err(boxes_changed(image_id, expect, &now));
        }
        let size = (image.width, image.height);
        let f = match edit.size {
            Some(f) => {
                check_frame(f, image.width, image.height)?;
                f
            }
            None => frame(image.width, image.height, DEFAULT_VIEW_SIZE),
        };
        let boxes = match &edit.boxes {
            Some(all) => {
                if all.len() > folo_server::label::prompt::MAX_BOXES {
                    return Err(invalid_arguments(format!(
                        "an image takes at most {} boxes",
                        folo_server::label::prompt::MAX_BOXES
                    )));
                }
                let mut shown: HashMap<PxBox, Vec<usize>> = HashMap::new();
                for (k, b) in image.boxes.iter().enumerate().rev() {
                    shown.entry(to_view(b, size, f)).or_default().push(k);
                }
                let mut sent: HashMap<&PxBox, usize> = HashMap::new();
                all.iter().for_each(|p| *sent.entry(p).or_default() += 1);
                for (p, ks) in &shown {
                    let n = sent.get(p).copied().unwrap_or(0);
                    if n > 0 && n < ks.len() && !ks.iter().all(|&k| image.boxes[k] == image.boxes[ks[0]]) {
                        let mut numbers: Vec<usize> = ks.iter().map(|k| k + 1).collect();
                        numbers.sort_unstable();
                        return Err(invalid_arguments(format!(
                            "boxes {numbers:?} all show as {p:?} in this {}x{} view but differ, and {n} of them \
                             were sent: remove the others by number (`remove`), or send boxes of a larger view",
                            f[0], f[1]
                        )));
                    }
                }
                all.iter()
                    .enumerate()
                    .map(|(i, p)| match shown.get_mut(p).and_then(Vec::pop) {
                        Some(k) => Ok(image.boxes[k]),
                        None => parse_new_box(&format!("box {}", i + 1), p, classes, size, f),
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            None => {
                let n = image.boxes.len() as u32;
                let number = |what: &str, k: u32| {
                    k.checked_sub(1).map(|i| i as usize).filter(|&i| i < image.boxes.len()).ok_or_else(|| {
                        invalid_arguments(format!("{what}: image {image_id} has no box {k} (it has {n})"))
                    })
                };
                let mut relabeled = HashMap::new();
                for [k, class] in &edit.relabel {
                    let what = format!("relabel {k}");
                    let i = number(&what, *k)?;
                    validate_class(&what, *class, classes)?;
                    if relabeled.insert(i, *class).is_some() {
                        return Err(invalid_arguments(format!("{what}: box {k} is relabeled twice")));
                    }
                }
                let mut gone = BTreeSet::new();
                for k in &edit.remove {
                    let i = number(&format!("remove {k}"), *k)?;
                    if relabeled.contains_key(&i) {
                        return Err(invalid_arguments(format!("box {k} is both relabeled and removed")));
                    }
                    gone.insert(i);
                }
                let added = edit
                    .add
                    .iter()
                    .enumerate()
                    .map(|(i, p)| parse_new_box(&format!("add {}", i + 1), p, classes, size, f))
                    .collect::<Result<Vec<_>, _>>()?;
                image
                    .boxes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !gone.contains(i))
                    .map(|(i, b)| BBox { class: relabeled.get(&i).copied().unwrap_or(b.class), ..*b })
                    .chain(added)
                    .collect()
            }
        };
        let saved = self.update_image(
            id,
            image_id,
            UpdateLabelImage { boxes: Some(boxes), reviewed: None, expect: Some(now) },
        )?;
        Ok(compact::image_view(&saved, f, 1))
    }

    /// Marks images reviewed (or not), optionally checking each image's expected revision.
    pub fn review(
        &self,
        id: &str,
        image_ids: &[String],
        reviewed: bool,
        expect: &BTreeMap<String, String>,
    ) -> Result<ReviewLabelImagesResult, Error> {
        if image_ids.is_empty() || image_ids.len() > MAX_REVIEW {
            return Err(invalid_arguments(format!("name 1 to {MAX_REVIEW} images")));
        }
        for i in image_ids {
            check_image_id(i)?;
        }
        let named: HashSet<&str> = image_ids.iter().map(String::as_str).collect();
        if let Some(stray) = expect.keys().find(|k| !named.contains(k.as_str())) {
            return Err(invalid_arguments(format!(
                "expect names image '{}', which is not in image_ids",
                crate::tools::short(stray, 40)
            )));
        }
        let req = ReviewLabelImages { image_ids: image_ids.to_vec(), reviewed, expect: expect.clone() };
        if let Some(r) = self.review_batch(id, &req)? {
            return Ok(ReviewLabelImagesResult {
                updated: r.updated,
                failed: r.failed,
                failed_total: r.failed_total,
                to_review: Some(r.to_review),
            });
        }
        self.job(id)?;
        let (mut updated, mut failed, mut failed_total, mut seen) = (0u64, Vec::new(), 0u64, HashSet::new());
        for image_id in image_ids.iter().filter(|i| seen.insert(i.as_str())) {
            let done = (|| {
                if let Some(e) = expect.get(image_id) {
                    let now = label_box_revision(&self.image_record(id, image_id)?.boxes);
                    if *e != now {
                        return Err(boxes_changed(image_id, e, &now));
                    }
                }
                self.update_image(
                    id,
                    image_id,
                    UpdateLabelImage { boxes: None, reviewed: Some(reviewed), expect: None },
                )
            })();
            match done {
                Ok(_) => updated += 1,
                Err(e) => {
                    failed_total += 1;
                    if failed.len() < 20 {
                        failed.push(ReviewFailure {
                            id: image_id.clone(),
                            code: e.body.code,
                            message: crate::tools::short(&e.body.message, 200),
                        });
                    }
                }
            }
        }
        Ok(ReviewLabelImagesResult { updated, failed, failed_total, to_review: self.to_review(id).ok() })
    }

    /// Creates a job and imports images from `paths`, deleting the job if nothing was added before a failure.
    pub fn create_job(
        &self,
        name: String,
        classes: Vec<String>,
        instructions: String,
        paths: &[String],
    ) -> Result<LabelImagesAddedResult, CreateFailed> {
        let job = self
            .create(CreateLabelJob { name, classes, instructions, path: None })
            .map_err(|error| CreateFailed { error, made: None })?;
        let mut adds = Vec::with_capacity(paths.len());
        for p in paths {
            match self.add_path(&job.id, p) {
                Ok(a) => adds.push(a),
                Err(error) if adds.iter().all(|a| a.added.is_empty()) => {
                    let _ = self.delete(&job.id);
                    return Err(CreateFailed { error, made: None });
                }
                Err(error) => return Err(CreateFailed { error, made: Some(job.id) }),
            }
        }
        Ok(compact::added(&job.id, &adds, adds.last().map_or(0, |a| a.job.counts.images)))
    }

    /// Adds the images of `paths` to job `id`.
    pub fn add_paths(&self, id: &str, paths: &[String]) -> Result<LabelImagesAddedResult, Error> {
        let adds = paths.iter().map(|p| self.add_path(id, p)).collect::<Result<Vec<_>, _>>()?;
        let images = match adds.last() {
            Some(a) => a.job.counts.images,
            None => self.job(id)?.counts.images,
        };
        Ok(compact::added(id, &adds, images))
    }

    /// Starts an agent run (`start_labeling`).
    pub fn start_run(&self, id: &str, req: StartLabeling) -> Result<LabelRunStarted, Error> {
        Ok((&self.start(id, req)?).into())
    }

    /// Stops the active run (`stop_labeling`).
    pub fn stop_run(&self, id: &str) -> Result<LabelJobState, Error> {
        let job = self.stop(id)?;
        Ok(LabelJobState { job_id: job.id, status: job.status })
    }

    /// Writes and registers the dataset of the job's labeled images (`export_label_dataset`).
    pub fn export(&self, id: &str, req: LabelDatasetRequest) -> Result<LabelDatasetResult, Error> {
        let d = self.dataset(id, req)?;
        Ok(LabelDatasetResult {
            dataset_id: d.id,
            name: d.name,
            path: d.path,
            train: d.splits.train,
            val: d.splits.val,
        })
    }

    /// The agents as summaries (`folo label agents`).
    pub fn agent_list(&self) -> Result<LabelAgentsResult, Error> {
        Ok(LabelAgentsResult { agents: self.agents()?.into_iter().map(compact::agent).collect() })
    }

    /// The jobs as summaries, newest first (`list_label_jobs`).
    pub fn job_list(&self) -> Result<Vec<LabelJobSummary>, Error> {
        Ok(self.jobs()?.into_iter().map(compact::job).collect())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use folo_api::{BBox, UpdateLabelImage, label_box_revision};
    use folo_server::{RealStore, Store, label::LabelImageQuery};
    use folo_test_support::TestDir;

    use super::{BoxEdit, Labels};

    #[test]
    fn set_boxes_rejects_box_zero_without_panicking() {
        let home = TestDir::new("mcp-label-box-zero");
        let photos = home.join("photos");
        std::fs::create_dir_all(&photos).unwrap();
        image::RgbImage::from_pixel(64, 48, image::Rgb([100, 120, 140])).save(photos.join("a.png")).unwrap();

        let store = Arc::new(RealStore::open(home.to_path_buf()));
        let labels = Labels::Store(store.clone());
        let created = labels
            .create_job(
                "box-zero".into(),
                vec!["car".into(), "bus".into()],
                String::new(),
                &[folo_api::json::path(&photos)],
            )
            .unwrap();
        let img = labels
            .images(&created.job_id, &LabelImageQuery { limit: 1, ..Default::default() })
            .unwrap()
            .images
            .pop()
            .unwrap();
        let saved = labels
            .update_image(
                &created.job_id,
                &img.id,
                UpdateLabelImage {
                    boxes: Some(vec![BBox { class: 0, x1: 16.0, y1: 12.0, x2: 48.0, y2: 36.0 }]),
                    reviewed: None,
                    expect: None,
                },
            )
            .unwrap();
        let rev = label_box_revision(&saved.boxes);

        let remove_err = labels
            .set_boxes(
                &created.job_id,
                &img.id,
                &BoxEdit { expect: Some(rev.clone()), remove: vec![0], ..BoxEdit::default() },
            )
            .unwrap_err();
        assert_eq!(remove_err.body.code, "invalid_arguments", "{remove_err:?}");
        assert!(remove_err.body.message.contains("has no box 0"), "{}", remove_err.body.message);

        let relabel_err = labels
            .set_boxes(
                &created.job_id,
                &img.id,
                &BoxEdit { expect: Some(rev), relabel: vec![[0, 1]], ..BoxEdit::default() },
            )
            .unwrap_err();
        assert_eq!(relabel_err.body.code, "invalid_arguments", "{relabel_err:?}");
        assert!(relabel_err.body.message.contains("has no box 0"), "{}", relabel_err.body.message);

        store.shutdown();
    }
}
