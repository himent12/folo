//! A job's images: adding uploads and folders, listing and serving them, editing their boxes, removing them.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use folo_api::{
    BBox, LabelEvent, LabelImage, LabelImagePage, LabelImageProvenance, LabelImageStatus, LabelImagesAdded,
    LabelReviewFailure, LabelReviewResult, LabelSource, RemovedImage, ReviewLabelImages, SkippedImage,
    UpdateLabelImage, label_box_revision,
};
use rayon::prelude::*;

use crate::error::Result;
use crate::index::{read_image_with, write_atomic};
use crate::store::ImageData;
use crate::util::fnv1a;

use super::job::{Job, Record, State, stem_key, unique_file_name};
use super::splits::{LUMA_GRID_LEN, luma_grid_64x36, write_luma_sig};
use super::validate::{check_boxes, check_provenance};
use super::{Labeler, MAX_IMAGES, Upload, folder_path, invalid, io_error, path_not_found};

const NOT_IMAGE: &str = "not a JPEG, PNG, BMP or WebP file";
const UNREADABLE_IMAGE: &str = "not a readable image";
const ALREADY_HAS_FILE: &str = "the job already has this file";
/// Upper bound on decoded pixel area for metadata-bearing uploads (prevents compressed image bombs).
const MAX_DECODE_PIXELS: u64 = 64_000_000;
/// Maximum metadata-bearing uploads decoded concurrently to bound peak RAM.
const DECODE_BATCH: usize = 4;

fn skip(file: impl Into<String>, reason: impl Into<String>) -> SkippedImage {
    SkippedImage { file: file.into(), reason: reason.into() }
}

impl Labeler {
    /// `POST /api/label/jobs/{id}/images` (multipart): stores the uploads in the job's folder.
    pub fn add_uploads(&self, id: &str, uploads: Vec<Upload>) -> Result<LabelImagesAdded> {
        static N: AtomicU64 = AtomicU64::new(0);
        let job = self.job(id)?;
        let validated: Vec<Upload> = uploads
            .into_iter()
            .map(|mut u| {
                u.provenance = u.provenance.map(check_provenance).transpose()?;
                Ok(u)
            })
            .collect::<Result<_>>()?;
        let dir = job.images_dir();
        std::fs::create_dir_all(&dir).map_err(|e| io_error("creating", &dir, e))?;
        let pid = std::process::id();
        let has_meta = validated.iter().any(|u| u.provenance.is_some() || u.boxes.is_some());
        let process = |u: Upload| {
            if !folo_data::is_image_path(Path::new(&u.name)) {
                return Err(skip(u.name, NOT_IMAGE));
            }
            let tmp = dir.join(format!(".upload-{pid}-{}", N.fetch_add(1, Ordering::Relaxed)));
            let probed = std::fs::write(&tmp, &u.bytes)
                .map_err(|e| format!("could not be stored: {e}"))
                .and_then(|()| folo_data::probe_size(&tmp).map_err(|_| UNREADABLE_IMAGE.to_string()));
            let size = match probed {
                Ok(size) => size,
                Err(reason) => {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(skip(u.name, reason));
                }
            };
            let need_decode = u.provenance.is_some() || u.boxes.is_some();
            let (dhash, luma_sig, mut provenance) = if need_decode {
                if u64::from(size.0) * u64::from(size.1) > MAX_DECODE_PIXELS {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(skip(
                        u.name,
                        format!("image exceeds {MAX_DECODE_PIXELS} pixels ({}x{})", size.0, size.1),
                    ));
                }
                if folo_data::jpeg_truncated(&u.bytes) {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(skip(u.name, UNREADABLE_IMAGE));
                }
                let Ok(decoded) = folo_data::par::serial(|| folo_data::decode(&u.bytes)) else {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(skip(u.name, UNREADABLE_IMAGE));
                };
                if (decoded.width, decoded.height) != size {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(skip(u.name, UNREADABLE_IMAGE));
                }
                let dh = folo_data::dhash_image(&decoded);
                let luma = Arc::new(luma_grid_64x36(&decoded));
                (Some(dh), Some(luma), u.provenance)
            } else {
                (None, None, None)
            };
            if let Some(p) = provenance.as_mut() {
                p.dhash = dhash.map(|h| format!("{h:016x}"));
            }
            Ok(Candidate {
                name: u.name,
                source: Source::Upload { tmp, hash: fnv1a(&u.bytes) },
                sha256: super::dataset::sha256_bytes(&u.bytes),
                dhash,
                luma_sig,
                size,
                boxes: u.boxes,
                provenance,
            })
        };
        let results: Vec<_> = if has_meta {
            // Decode metadata-bearing uploads in bounded chunks to cap peak decoded pixel RAM.
            let mut out = Vec::with_capacity(validated.len());
            let mut iter = validated.into_iter();
            loop {
                let batch: Vec<Upload> = iter.by_ref().take(DECODE_BATCH).collect();
                if batch.is_empty() {
                    break;
                }
                out.extend(batch.into_par_iter().map(&process).collect::<Vec<_>>());
            }
            out
        } else {
            validated.into_par_iter().map(process).collect()
        };
        let (mut staged, mut skipped) = (Vec::new(), Vec::new());
        for res in results {
            match res {
                Ok(c) => staged.push(c),
                Err(s) => skipped.push(s),
            }
        }
        self.insert(&job, staged, skipped)
    }

    /// `POST /api/label/jobs/{id}/images` (JSON): adds the images of a folder on this machine, in place.
    pub fn add_folder(&self, id: &str, path: &str) -> Result<LabelImagesAdded> {
        let job = self.job(id)?;
        let folder = folder_path(path)?.ok_or_else(|| invalid("path must not be blank"))?;
        if !folder.exists() {
            return Err(path_not_found(&folder));
        }
        self.add_folder_to(&job, &folder)
    }

    pub(super) fn add_folder_to(&self, job: &Job, folder: &Path) -> Result<LabelImagesAdded> {
        let (known, room) = {
            let s = job.lock();
            (
                s.file.images.iter().filter_map(|r| r.external.clone()).collect::<HashSet<_>>(),
                MAX_IMAGES.saturating_sub(s.file.images.len()),
            )
        };
        let mut others = BTreeSet::new();
        let walked: Vec<PathBuf> = walkdir::WalkDir::new(folder)
            .sort_by_file_name()
            .into_iter()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_file())
            .filter(|e| {
                let img = folo_data::is_image_path(e.path());
                if !img && others.len() < 4 {
                    others.insert(
                        e.path().extension().map(|x| x.to_string_lossy().to_lowercase()).unwrap_or_default(),
                    );
                }
                img
            })
            .map(|e| e.into_path())
            .collect();
        let found = walked.len();
        let (staged, mut skipped, over) = probe_folder_files(walked, &known, room);
        if over > 0 {
            skipped.push(skip(
                folder.display().to_string(),
                format!("{over} more images were left out: a job holds at most {MAX_IMAGES}"),
            ));
        }
        if found == 0 {
            skipped.push(nothing_found(folder, &others));
        }
        self.insert(job, staged, skipped)
    }

    fn insert(
        &self,
        job: &Job,
        mut staged: Vec<Candidate>,
        mut skipped: Vec<SkippedImage>,
    ) -> Result<LabelImagesAdded> {
        let mut state = job.live().inspect_err(|_| staged.iter().for_each(|c| c.source.discard()))?;
        let num_classes = state.file.classes.len();
        for c in &mut staged {
            if let Some(boxes) = &c.boxes {
                match check_boxes(boxes, num_classes, c.size) {
                    Ok(cleaned) => c.boxes = Some(cleaned),
                    Err(e) => {
                        staged.iter().for_each(|cand| cand.source.discard());
                        return Err(e);
                    }
                }
            }
        }
        let mut taken: HashSet<String> = state.file.images.iter().map(|r| stem_key(&r.file)).collect();
        let mut uploads: HashMap<u64, String> =
            state.file.images.iter().filter_map(|r| Some((r.hash?, r.file.clone()))).collect();
        let mut prov_uploads: HashMap<(String, String, Option<folo_api::Split>, Option<u64>), String> = state
            .file
            .images
            .iter()
            .filter(|r| r.hash.is_some())
            .filter_map(|r| {
                let sha = r.sha256.as_ref()?;
                let p = r.provenance.as_deref()?;
                Some(((sha.clone(), p.clip.clone(), p.split_hint, p.timestamp_ms), r.file.clone()))
            })
            .collect();
        let mut folders: HashSet<PathBuf> =
            state.file.images.iter().filter_map(|r| r.external.clone()).collect();
        let (first_new, next_image) = (state.file.images.len(), state.file.next_image);
        for Candidate { name, source, sha256, dhash, luma_sig, size, boxes, mut provenance } in staged {
            let duplicate = if let Source::Upload { hash, .. } = &source {
                if let Some(p) = provenance.as_ref() {
                    prov_uploads.get(&(sha256.clone(), p.clip.clone(), p.split_hint, p.timestamp_ms))
                } else {
                    uploads.get(hash)
                }
            } else {
                None
            };
            let reason = if let Some(same) = duplicate {
                Some(format!("the job already has this image ({same})"))
            } else if matches!(&source, Source::Folder(path) if folders.contains(path)) {
                Some(ALREADY_HAS_FILE.into())
            } else if state.file.images.len() >= MAX_IMAGES {
                Some(format!("a job holds at most {MAX_IMAGES} images"))
            } else {
                None
            };
            if let Some(reason) = reason {
                source.discard();
                skipped.push(skip(name, reason));
                continue;
            }
            let file = unique_file_name(&name, &mut taken);
            let (external, hash) = match source {
                Source::Folder(path) => {
                    folders.insert(path.clone());
                    (Some(path), None)
                }
                Source::Upload { tmp, hash } => {
                    if let Err(e) = std::fs::rename(&tmp, job.images_dir().join(&file)) {
                        let _ = std::fs::remove_file(&tmp);
                        taken.remove(&stem_key(&file));
                        skipped.push(skip(name, format!("could not be stored: {e}")));
                        continue;
                    }
                    uploads.insert(hash, file.clone());
                    if let Some(p) = provenance.as_ref() {
                        prov_uploads.insert(
                            (sha256.clone(), p.clip.clone(), p.split_hint, p.timestamp_ms),
                            file.clone(),
                        );
                    }
                    (None, Some(hash))
                }
            };
            let id = state.file.next_image.to_string();
            state.file.next_image += 1;
            if let Some(sig) = &luma_sig
                && let Err(e) = write_luma_sig(&job.luma_sig_path(&id), sig)
            {
                tracing::warn!(job = %job.id, image = %id, "writing luma signature: {e}");
            }
            let mut record = Record::pending(id, file, external, hash, Some(sha256), size);
            record.dhash = dhash;
            record.luma_sig = luma_sig;
            if let Some(boxes) = boxes {
                if let Some(p) = provenance.as_mut()
                    && p.proposed_boxes.is_none()
                {
                    p.proposed_boxes = Some(boxes.len() as u32);
                }
                record.boxes = boxes;
                record.status = LabelImageStatus::Labeled;
                record.source = Some(LabelSource::Model);
                record.reviewed = false;
            }
            record.provenance = provenance.map(Box::new);
            state.file.images.push(record);
        }
        let added: Vec<LabelImage> = state.file.images[first_new..].iter().map(|r| state.image(r)).collect();
        if !added.is_empty() {
            if let Err(e) = job.save(&state) {
                for r in state.file.images.drain(first_new..) {
                    if r.external.is_none() {
                        let _ = std::fs::remove_file(job.image_path(&r));
                    }
                    let _ = std::fs::remove_file(job.luma_sig_path(&r.id));
                }
                state.file.next_image = next_image;
                return Err(e);
            }
            job.emit_images(&added);
            job.emit_job(&state);
        }
        Ok(LabelImagesAdded { added, skipped, job: state.job() })
    }

    /// `GET /api/label/jobs/{id}/images` with only a status filter.
    pub fn images(
        &self,
        id: &str,
        status: Option<LabelImageStatus>,
        offset: u64,
        limit: u64,
    ) -> Result<LabelImagePage> {
        self.query(id, &LabelImageQuery { status, offset, limit, ..Default::default() })
    }

    /// `GET /api/label/jobs/{id}/images`: the images that pass every filter of `q`, paged.
    pub fn query(&self, id: &str, q: &LabelImageQuery) -> Result<LabelImagePage> {
        let job = self.job(id)?;
        let at = q.path.as_deref().map(|p| images_at(&job, p)).transpose()?;
        let state = job.live()?;
        if q.status.is_none() && q.reviewed.is_none() && q.ids.is_none() && at.is_none() {
            // Every image passes: a page needs no look at the others.
            let (records, start) = (&state.file.images, usize::try_from(q.offset).unwrap_or(usize::MAX));
            let limit = usize::try_from(q.limit).unwrap_or(usize::MAX);
            let images = records.iter().skip(start).take(limit).map(|r| state.image(r)).collect();
            return Ok(LabelImagePage { total: records.len() as u64, images });
        }
        let (mut total, mut images) = (0u64, Vec::new());
        for r in state.file.images.iter().filter(|r| {
            q.status.is_none_or(|s| s == state.status(r))
                && q.reviewed.is_none_or(|v| v == state.reviewed(r))
                && q.ids.as_ref().is_none_or(|ids| ids.contains(&r.id))
                && at.as_ref().is_none_or(|ids| ids.contains(&r.id))
        }) {
            if total >= q.offset && (images.len() as u64) < q.limit {
                images.push(state.image(r));
            }
            total += 1;
        }
        Ok(LabelImagePage { total, images })
    }

    /// `GET /api/label/jobs/{id}/images/{image_id}`: raw file or cached JPEG thumbnail.
    pub fn image(&self, id: &str, image_id: &str, thumb: Option<u32>) -> Result<ImageData> {
        let job = self.job(id)?;
        let path = {
            let s = job.live()?;
            job.image_path(s.record(image_id)?)
        };
        let cache = thumb.map(|_| self.thumbs.join(id));
        read_image_with(&path, thumb, cache.as_deref(), |file, bytes| {
            if !job.lock().deleted
                && let Err(e) = write_atomic(file, bytes)
            {
                tracing::warn!("caching thumbnail {}: {e}", file.display());
            }
        })
    }

    /// `PUT /api/label/jobs/{id}/images/{image_id}`: boxes drawn by hand, and whether a person checked the labels.
    pub fn update_image(&self, id: &str, image_id: &str, req: UpdateLabelImage) -> Result<LabelImage> {
        let job = self.job(id)?;
        let mut state = job.live()?;
        let (classes, record) = (state.file.classes.len(), state.record(image_id)?);
        let boxes = match &req.boxes {
            Some(boxes) => {
                if let Some(expect) = &req.expect {
                    check_revision(image_id, &record.boxes, expect)?;
                }
                Some(check_boxes(boxes, classes, (record.width, record.height))?)
            }
            None if req.reviewed.is_none() => return Err(invalid("give `boxes`, `reviewed` or both")),
            None => {
                check_reviewable(&state, image_id, req.expect.as_deref(), ": save its boxes instead")?;
                None
            }
        };
        let old = state.record(image_id)?.clone();
        let (waiting, total) = (state.is_waiting(image_id), state.file.run.as_ref().map(|r| r.total));
        state.claim(image_id)?;
        let r = state.record_mut(image_id).expect("record was just read");
        if let Some(boxes) = boxes {
            (r.boxes, r.status, r.source, r.error, r.reviewed) =
                (boxes, LabelImageStatus::Labeled, Some(LabelSource::Manual), None, true);
        }
        if let Some(reviewed) = req.reviewed {
            r.reviewed = reviewed;
        }
        if let Err(e) = job.save(&state) {
            *state.record_mut(image_id).expect("record was just read") = old;
            restore_waiting(&mut state, total, waiting.then_some(image_id));
            return Err(e);
        }
        let image = state.image(state.record(image_id)?);
        job.emit(LabelEvent::Image(image.clone()));
        job.emit_job(&state);
        Ok(image)
    }

    /// `POST /api/label/jobs/{id}/review`: marks images reviewed (or not) with one save of the job.
    pub fn review(&self, id: &str, req: &ReviewLabelImages) -> Result<LabelReviewResult> {
        if req.image_ids.len() > MAX_REVIEW {
            return Err(invalid(format!("review at most {MAX_REVIEW} images at a time")));
        }
        if let Some(stray) = req.expect.keys().find(|k| !req.image_ids.contains(k)) {
            let stray: String = stray.chars().take(40).collect();
            return Err(invalid(format!("expect names image '{stray}', which is not in image_ids")));
        }
        let job = self.job(id)?;
        let mut state = job.live()?;
        let total = state.file.run.as_ref().map(|r| r.total);
        let (mut changed, mut failed, mut failed_total, mut seen) =
            (Vec::new(), Vec::new(), 0u64, HashSet::new());
        for image_id in req.image_ids.iter().filter(|i| seen.insert(i.as_str())) {
            let waiting = state.is_waiting(image_id);
            match check_reviewable(&state, image_id, req.expect.get(image_id).map(String::as_str), "")
                .and_then(|old| state.claim(image_id).map(|()| old))
            {
                Ok(old) => {
                    state.record_mut(image_id).expect("record was just read").reviewed = req.reviewed;
                    changed.push((image_id.clone(), old, waiting));
                }
                Err(e) => {
                    failed_total += 1;
                    if failed.len() < FAILED_FIRST {
                        failed.push(LabelReviewFailure {
                            id: image_id.clone(),
                            code: e.body.code,
                            message: e.body.message.chars().take(200).collect(),
                        });
                    }
                }
            }
        }
        if !changed.is_empty() {
            if let Err(e) = job.save(&state) {
                for (image_id, old, _) in &changed {
                    state.record_mut(image_id).expect("record was just read").reviewed = *old;
                }
                restore_waiting(
                    &mut state,
                    total,
                    changed.iter().filter(|(_, _, w)| *w).map(|(id, _, _)| id.as_str()),
                );
                return Err(e);
            }
            if changed.len() > super::BULK_IMAGES {
                job.emit(LabelEvent::Reload);
            } else {
                let imgs: Vec<_> = changed
                    .iter()
                    .map(|(id, _, _)| Ok(state.image(state.record(id)?)))
                    .collect::<Result<_>>()?;
                job.emit_images(&imgs);
            }
            job.emit_job(&state);
        }
        let to_review = state
            .file
            .images
            .iter()
            .filter(|r| state.status(r) == LabelImageStatus::Labeled && !state.reviewed(r))
            .count() as u64;
        Ok(LabelReviewResult { updated: changed.len() as u64, failed, failed_total, to_review })
    }

    /// `DELETE /api/label/jobs/{id}/images/{image_id}`: removes upload file too, never a folder image.
    pub fn delete_image(&self, id: &str, image_id: &str) -> Result<()> {
        let job = self.job(id)?;
        let mut state = job.live()?;
        let pos = state
            .file
            .images
            .iter()
            .position(|r| r.id == image_id)
            .ok_or_else(|| crate::error::Error::not_found("image", image_id))?;
        let (waiting, total) = (state.is_waiting(image_id), state.file.run.as_ref().map(|r| r.total));
        state.claim(image_id)?;
        let record = state.file.images.remove(pos);
        if let Err(e) = job.save(&state) {
            state.file.images.insert(pos, record);
            restore_waiting(&mut state, total, waiting.then_some(image_id));
            return Err(e);
        }
        if record.external.is_none() {
            let _ = std::fs::remove_file(job.image_path(&record));
        }
        let _ = std::fs::remove_file(job.luma_sig_path(&record.id));
        job.emit(LabelEvent::Removed(RemovedImage { id: record.id }));
        job.emit_job(&state);
        Ok(())
    }
}

/// Most images one `POST /api/label/jobs/{id}/review` marks.
pub const MAX_REVIEW: usize = 1000;
const FAILED_FIRST: usize = 20;

fn check_reviewable(state: &State, image_id: &str, expect: Option<&str>, suffix: &str) -> Result<bool> {
    let r = state.record(image_id)?;
    if let Some(expect) = expect {
        check_revision(image_id, &r.boxes, expect)?;
    }
    state.check_editable(image_id)?;
    if r.status != LabelImageStatus::Labeled {
        return Err(invalid(format!("image '{image_id}' has no labels to mark reviewed{suffix}")));
    }
    Ok(r.reviewed)
}

fn restore_waiting<'a>(state: &mut State, total: Option<u64>, ids: impl IntoIterator<Item = &'a str>) {
    if let (Some(run), Some(total)) = (state.file.run.as_mut(), total) {
        run.total = total;
    }
    if let Some(active) = state.active.as_mut() {
        for id in ids {
            active.waiting.insert(id.to_owned());
        }
    }
}

fn check_revision(image_id: &str, boxes: &[folo_api::BBox], expect: &str) -> Result<()> {
    let now = label_box_revision(boxes);
    if now == expect {
        Ok(())
    } else {
        Err(crate::error::Error::conflict(
            "label_boxes_changed",
            format!("image '{image_id}' has other boxes than revision {expect} (now {now})"),
        ))
    }
}

/// Filter and page of `GET /api/label/jobs/{id}/images` ([`Labeler::query`]).
#[derive(Clone, Debug, Default)]
pub struct LabelImageQuery {
    /// Only images with this status (as shown: `labeling` while in an agent call).
    pub status: Option<LabelImageStatus>,
    /// Only reviewed (`true`) or not reviewed (`false`) images.
    pub reviewed: Option<bool>,
    /// Only these image ids (in the job's order, not this list's).
    pub ids: Option<HashSet<String>>,
    /// Only the image whose file is this absolute path (canonicalized).
    pub path: Option<PathBuf>,
    /// Skip this many matching images.
    pub offset: u64,
    /// Return at most this many.
    pub limit: u64,
}

struct Candidate {
    name: String,
    source: Source,
    sha256: String,
    dhash: Option<u64>,
    luma_sig: Option<Arc<[u8; LUMA_GRID_LEN]>>,
    size: (u32, u32),
    boxes: Option<Vec<BBox>>,
    provenance: Option<LabelImageProvenance>,
}
enum Source {
    Folder(PathBuf),
    Upload { tmp: PathBuf, hash: u64 },
}
impl Source {
    fn discard(&self) {
        if let Source::Upload { tmp, .. } = self {
            let _ = std::fs::remove_file(tmp);
        }
    }
}

fn images_at(job: &Job, path: &Path) -> Result<HashSet<String>> {
    let Some(path) = Some(path).filter(|p| p.is_absolute()).and_then(|p| std::fs::canonicalize(p).ok())
    else {
        return Ok(HashSet::new());
    };
    let files: Vec<_> = job.live()?.file.images.iter().map(|r| (r.id.clone(), job.image_path(r))).collect();
    Ok(files
        .into_iter()
        .filter(|(_, f)| std::fs::canonicalize(f).is_ok_and(|c| c == path))
        .map(|(id, _)| id)
        .collect())
}

fn nothing_found(path: &Path, others: &BTreeSet<String>) -> SkippedImage {
    if path.is_file() {
        return skip(path.file_name().unwrap_or_default().to_string_lossy(), NOT_IMAGE);
    }
    let mut reason = "no JPEG, PNG, BMP or WebP images in this folder or its subfolders".to_string();
    let kinds: Vec<String> = others.iter().filter(|x| !x.is_empty()).map(|x| format!(".{x}")).collect();
    if !kinds.is_empty() {
        reason.push_str(&format!(" (it has {} files)", kinds.join(", ")));
    }
    skip(path.display().to_string(), reason)
}

fn probe_folder_files(
    walked: Vec<PathBuf>,
    known: &HashSet<PathBuf>,
    room: usize,
) -> (Vec<Candidate>, Vec<SkippedImage>, usize) {
    let (mut staged, mut skipped, mut over, mut iter) =
        (Vec::new(), Vec::new(), 0usize, walked.into_iter().peekable());
    while iter.peek().is_some() {
        let need = room.saturating_sub(staged.len());
        if need == 0 {
            for path in iter {
                if known.contains(&path) {
                    skipped
                        .push(skip(path.file_name().unwrap_or_default().to_string_lossy(), ALREADY_HAS_FILE));
                } else {
                    over += 1;
                }
            }
            break;
        }
        let (mut slots, mut to_probe) = (Vec::new(), Vec::with_capacity(need.min(1024)));
        while to_probe.len() < need {
            let Some(path) = iter.next() else { break };
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            if known.contains(&path) {
                slots.push(Some(name));
            } else {
                to_probe.push((path, name));
                slots.push(None);
            }
        }
        let probed: Vec<_> = to_probe
            .par_iter()
            .map(|(p, _)| Some((folo_data::probe_size(p).ok()?, super::dataset::sha256_file(p).ok()?)))
            .collect();
        let mut results = to_probe.into_iter().zip(probed);
        for slot in slots {
            match slot {
                Some(file) => skipped.push(skip(file, ALREADY_HAS_FILE)),
                None => match results.next().expect("slot matches probe") {
                    ((path, name), Some((size, sha256))) => staged.push(Candidate {
                        name,
                        source: Source::Folder(path),
                        sha256,
                        dhash: None,
                        luma_sig: None,
                        size,
                        boxes: None,
                        provenance: None,
                    }),
                    ((_, file), None) => skipped.push(skip(file, UNREADABLE_IMAGE)),
                },
            }
        }
    }
    (staged, skipped, over)
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;

    fn test_jpeg(val: u8) -> Vec<u8> {
        folo_data::encode(
            &folo_data::Image { width: 8, height: 6, data: vec![val; 8 * 6 * 3] },
            folo_data::ImageFormat::Jpeg(85),
        )
        .unwrap()
    }

    #[test]
    fn parallel_folder_probe_and_delete_rollback() {
        let (dir, jpeg) = (TestDir::new("label-probe-order"), test_jpeg(128));
        let names = [
            "01-known.jpg",
            "02-bad.jpg",
            "03-good1.jpg",
            "04-known2.jpg",
            "05-good2.jpg",
            "06-over.jpg",
            "07-known-after-full.jpg",
        ];
        for n in names {
            let bytes = if n.contains("bad") { b"not an image".as_slice() } else { &jpeg };
            std::fs::write(dir.join(n), bytes).unwrap();
        }
        let known = HashSet::from([
            dir.join("01-known.jpg"),
            dir.join("04-known2.jpg"),
            dir.join("07-known-after-full.jpg"),
        ]);
        let (staged, skipped, over) =
            probe_folder_files(names.iter().map(|n| dir.join(n)).collect(), &known, 2);
        assert_eq!(
            staged.iter().map(|c| (c.name.as_str(), c.size)).collect::<Vec<_>>(),
            [("03-good1.jpg", (8, 6)), ("05-good2.jpg", (8, 6))]
        );
        assert_eq!(
            skipped.iter().map(|s| (s.file.as_str(), s.reason.as_str())).collect::<Vec<_>>(),
            [
                ("01-known.jpg", ALREADY_HAS_FILE),
                ("02-bad.jpg", UNREADABLE_IMAGE),
                ("04-known2.jpg", ALREADY_HAS_FILE),
                ("07-known-after-full.jpg", ALREADY_HAS_FILE),
            ]
        );
        assert_eq!(over, 1);

        let dir2 = TestDir::new("label-delete-save-fail");
        let labeler = Labeler::open(dir2.path());
        let job_id = labeler
            .create(folo_api::CreateLabelJob {
                name: "test".into(),
                classes: vec!["cat".into()],
                instructions: String::new(),
                path: None,
            })
            .unwrap()
            .id;
        let uploads = Vec::from([("a.jpg", 128), ("b.jpg", 64)].map(|(n, v)| Upload {
            name: n.into(),
            bytes: test_jpeg(v),
            boxes: None,
            provenance: None,
        }));
        let imgs = labeler.add_uploads(&job_id, uploads).unwrap().added;
        let (id_a, id_b) = (imgs[0].id.clone(), imgs[1].id.clone());
        let jdir = dir2.join("label").join(&job_id);
        let (upload_a, job_json) = (jdir.join("images").join(&imgs[0].file), jdir.join("job.json"));
        std::fs::remove_file(&job_json).unwrap();
        std::fs::create_dir(&job_json).unwrap();

        assert_eq!(labeler.delete_image(&job_id, &id_a).unwrap_err().body.code, "internal");
        assert!(
            labeler.query(&job_id, &LabelImageQuery { limit: 10, ..Default::default() }).unwrap().total == 2
                && upload_a.is_file()
        );

        let job = labeler.job(&job_id).unwrap();
        {
            let mut s = job.lock();
            s.file.run = Some(serde_json::from_str(r#"{"id":"run_test","agent":"claude","effort":"low","fast":false,"started":"2026-01-01T00:00:00Z","total":2,"done":0,"failed":0,"usage":{"calls":0,"input_tokens":0,"cached_input_tokens":0,"output_tokens":0}}"#).unwrap());
            s.active = Some(super::super::job::Active {
                stopping: false,
                cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                waiting: HashSet::from([id_a.clone(), id_b.clone()]),
                in_call: HashSet::new(),
                thread: None,
            });
        }
        assert_eq!(labeler.delete_image(&job_id, &id_a).unwrap_err().body.code, "internal");
        {
            let s = job.lock();
            assert!(
                s.file.images.len() == 2
                    && s.is_waiting(&id_a)
                    && s.file.run.as_ref().unwrap().total == 2
                    && upload_a.is_file()
            );
        }
        std::fs::remove_dir(&job_json).unwrap();
        labeler.delete_image(&job_id, &id_a).unwrap();
        let s = job.lock();
        assert!(
            s.file.images.len() == 1
                && s.file.images[0].id == id_b
                && !s.is_waiting(&id_a)
                && s.is_waiting(&id_b)
        );
        assert!(s.file.run.as_ref().unwrap().total == 1 && !upload_a.exists());
    }
}
