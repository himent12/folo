//! Benchmarks: creating from a dataset split, labeling job, or generated scenes; editing, deleting, and serving images.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use folo_api::{
    Bench, BenchDesign, BenchImage, BenchImagePage, BenchPlan, BenchSource, CreateBench, DesignBench, Split,
    UpdateBench,
};
use folo_bench::{Condition, GeneratedSourceSpec, conditions};
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::label::job::unique_file_name;
use crate::label::{check_name, check_text};
use crate::store::{ImageData, Store};
use crate::util::{fnv1a, unique_id, unix_now};

use super::entries::status_name;
use super::state::{
    BenchFile, ImageRecord, Slot, State, VERSION, image_not_found, lock, next_created, write_json,
};
use super::{
    Benches, DEFAULT_IMAGES, MAX_CLASSES, MAX_DESCRIPTION_CHARS, MAX_IMAGES, MAX_SEED, bad_query, design,
    images, invalid, io_error, sha256, source, state,
};

/// Synthetic `dataset_id` persisted in `BenchSource::Dataset` for generated-scene benchmarks.
pub const GENERATED_SOURCE_ID: &str = "generated";

/// Request to create a benchmark directly from deterministic generated scenes (docs/BENCH.md).
#[derive(Clone, Debug)]
pub struct CreateGeneratedBench {
    pub name: String,
    pub description: String,
    pub source: GeneratedSourceSpec,
    pub plan: Option<BenchPlan>,
}

/// Validates non-source fields of [`CreateBench`].
pub fn check_create(
    name: &str,
    description: &str,
    max_images: Option<u32>,
    seed: u64,
    plan: Option<&BenchPlan>,
) -> Result<(String, String, u32, BenchPlan)> {
    let name = check_name(name)?;
    let description = check_text("description", description, MAX_DESCRIPTION_CHARS)?;
    let max = max_images.unwrap_or(DEFAULT_IMAGES);
    if !(1..=MAX_IMAGES).contains(&max) {
        return Err(invalid(format!("max_images must be in 1..={MAX_IMAGES}")));
    }
    if seed > MAX_SEED {
        return Err(invalid(format!("seed must be at most {MAX_SEED} (2^53 - 1), got {seed}")));
    }
    let plan = plan
        .map(folo_bench::check_plan)
        .transpose()
        .map_err(invalid)?
        .unwrap_or_else(folo_bench::default_plan);
    Ok((name, description, max, plan))
}

struct CreatingDatasetGuard<'a>(&'a Mutex<HashMap<String, usize>>, String);

impl Drop for CreatingDatasetGuard<'_> {
    fn drop(&mut self) {
        let mut g = lock(self.0);
        if let Some(n) = g.get_mut(&self.1) {
            if *n <= 1 {
                g.remove(&self.1);
            } else {
                *n -= 1;
            }
        }
    }
}

fn check_max_classes(what: &str, count: usize) -> Result<()> {
    if count > MAX_CLASSES {
        let msg = format!("{what} has {count} classes; a benchmark takes at most {MAX_CLASSES}");
        return Err(source::empty(msg, "make the benchmark from a source with fewer classes"));
    }
    Ok(())
}

impl Benches {
    pub(crate) fn references_dataset(&self, dataset_id: &str) -> bool {
        lock(&self.creating_datasets).contains_key(dataset_id)
            || self.benches.read().unwrap().iter().any(|s| {
                matches!(&s.lock().file.source, BenchSource::Dataset { dataset_id: id, .. } if id == dataset_id)
            })
    }

    /// `POST /api/bench/benchmarks`: snapshots source images and truth into a new benchmark.
    pub fn create(&self, store: &dyn Store, req: CreateBench) -> Result<Bench> {
        let (name, description, max, plan) =
            check_create(&req.name, &req.description, req.max_images, req.seed, req.plan.as_ref())?;
        let _creating = match &req.source {
            BenchSource::Dataset { dataset_id, .. } => {
                *lock(&self.creating_datasets).entry(dataset_id.clone()).or_insert(0) += 1;
                Some(CreatingDatasetGuard(&self.creating_datasets, dataset_id.clone()))
            }
            BenchSource::LabelJob { .. } => None,
        };
        let src = source::gather(store, &req.source, Split::Val, true)?;
        let what = match &req.source {
            BenchSource::Dataset { .. } => {
                format!("the {} split of dataset '{}'", src.split.map_or("val", |s| s.as_str()), src.name)
            }
            BenchSource::LabelJob { .. } => format!("labeling job '{}'", src.name),
        };
        if src.classes.is_empty() {
            return Err(source::empty(
                format!("{what} has no classes"),
                "a benchmark scores boxes of classes",
            ));
        }
        check_max_classes(&what, src.classes.len())?;
        if src.images.is_empty() {
            let hint = "a benchmark is made of labeled images: pick a split that has images, or label the job's images";
            return Err(source::empty(format!("{what} has no labeled image"), hint));
        }
        let source = match req.source {
            BenchSource::Dataset { dataset_id, .. } => BenchSource::Dataset { dataset_id, split: src.split },
            other => other,
        };
        let order = source::sample_order(src.images.len(), max as usize, req.seed);
        self.create_with(
            (name, description, src.classes.clone(), source, src.name.clone(), req.seed, plan),
            |dir| copy_source_images(dir, &src, &order),
        )
    }

    /// `POST /api/bench/benchmarks` with `source.kind == "generated"`.
    pub fn create_generated(&self, req: CreateGeneratedBench) -> Result<Bench> {
        let (name, description, _, plan) =
            check_create(&req.name, &req.description, None, req.source.seed, req.plan.as_ref())?;
        let gen_src = folo_bench::GeneratedSource::new(&req.source).map_err(invalid)?;
        check_max_classes("generated source", gen_src.classes().len())?;
        let source = BenchSource::Dataset { dataset_id: GENERATED_SOURCE_ID.into(), split: None };
        let classes = gen_src.classes().to_vec();
        self.create_with(
            (name, description, classes, source, req.source.display_name(), req.source.seed, plan),
            |dir| write_generated_images(dir, &gen_src),
        )
    }

    #[allow(clippy::type_complexity)]
    fn create_with(
        &self,
        meta: (String, String, Vec<String>, BenchSource, String, u64, BenchPlan),
        populate: impl FnOnce(&Path) -> Result<Vec<ImageRecord>>,
    ) -> Result<Bench> {
        let (name, description, classes, source, source_name, seed, plan) = meta;
        let (id, dir) = self.claim_bench_dir(&name)?;
        let made = (|| -> Result<BenchFile> {
            let images_dir = dir.join("images");
            std::fs::create_dir_all(&images_dir).map_err(|e| io_error("creating", &images_dir, e))?;
            let images = populate(&images_dir)?;
            let times: Vec<_> =
                self.benches.read().unwrap().iter().map(|b| b.lock().file.created.clone()).collect();
            let file = BenchFile {
                version: VERSION,
                id,
                name,
                description,
                classes,
                created: next_created(times.iter().map(String::as_str)),
                source,
                source_name,
                seed,
                plan,
                images,
            };
            write_json(&dir.join("bench.json"), &file)?;
            Ok(file)
        })();
        let file = made.inspect_err(|_| {
            let _ = std::fs::remove_dir_all(&dir);
        })?;
        let fp = state::fingerprint(&file);
        let st = State { file, fingerprint: fp, entries: Vec::new(), loops: Vec::new(), deleted: false };
        let slot = Arc::new(Slot::new(dir, st));
        let bench = slot.lock().bench();
        self.benches.write().unwrap().push(slot);
        Ok(bench)
    }

    fn claim_bench_dir(&self, name: &str) -> Result<(String, PathBuf)> {
        std::fs::create_dir_all(&self.root).map_err(|e| io_error("creating", &self.root, e))?;
        loop {
            let id = {
                let list = self.benches.read().unwrap();
                let taken = |id: &str| list.iter().any(|b| b.id == id) || self.root.join(id).exists();
                let mut bytes = [0u8; 6];
                match getrandom::fill(&mut bytes).map(|()| format!("bn_{}", state::hex(&bytes))) {
                    Ok(id) if !taken(&id) => id,
                    _ => unique_id("bn", fnv1a(name.as_bytes()) ^ unix_now().to_bits(), taken),
                }
            };
            let dir = self.root.join(&id);
            match std::fs::create_dir(&dir) {
                Ok(()) => return Ok((id, dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io_error("creating", &dir, e)),
            }
        }
    }

    /// `PUT /api/bench/benchmarks/{id}`.
    pub fn update(&self, id: &str, req: UpdateBench) -> Result<Bench> {
        let name = req.name.as_deref().map(check_name).transpose()?;
        let desc = req
            .description
            .as_deref()
            .map(|d| check_text("description", d, MAX_DESCRIPTION_CHARS))
            .transpose()?;
        let plan = req.plan.as_ref().map(folo_bench::check_plan).transpose().map_err(invalid)?;
        let slot = self.slot(id)?;
        let mut state = slot.live()?;
        if plan.is_some() {
            let frozen = state.frozen_by().map(|e| (
                format!("benchmark '{id}' has a {} entry ('{}'): its plan is fixed while it has done or active entries (entries compare only on one plan)", status_name(e.status), e.name),
                "delete its done entries and stop its active ones first, or make a new benchmark with this plan",
            )).or_else(|| state.active_loop().map(|lp| (
                format!("benchmark '{id}' has an active loop ('{}'): its plan is fixed while a loop is running", lp.name),
                "stop the loop first (POST …/loops/{loop_id}/stop), or make a new benchmark with this plan",
            )));
            if let Some((msg, hint)) = frozen {
                return Err(Error::conflict("bench_frozen", msg).hint(hint));
            }
        }
        let mut next = state.file.clone();
        if let Some(n) = name {
            next.name = n;
        }
        if let Some(d) = desc {
            next.description = d;
        }
        let next_fp = plan.map(|p| {
            next.plan = p;
            state::fingerprint(&next)
        });
        slot.save_file(&state, &next)?;
        state.file = next;
        if let Some(fp) = next_fp {
            state.fingerprint = fp;
        }
        slot.emit_bench(&state);
        Ok(state.bench())
    }

    /// `DELETE /api/bench/benchmarks/{id}`.
    pub fn delete(&self, id: &str) -> Result<()> {
        let slot = self.slot(id)?;
        {
            let mut state = slot.live()?;
            if state.busy() {
                let msg = format!("benchmark '{id}' has an entry or a loop that is still active");
                let hint = "stop them first (POST …/entries/{entry_id}/stop, …/loops/{loop_id}/stop)";
                return Err(Error::conflict("bench_active", msg).hint(hint));
            }
            let file = slot.dir.join("bench.json");
            if let Err(e) = std::fs::remove_file(&file)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                return Err(io_error("removing", &file, e));
            }
            state.deleted = true;
        }
        self.benches.write().unwrap().retain(|b| b.id != id);
        self.renders.forget(id);
        let _ = std::fs::remove_dir_all(self.thumbs.join(id));
        if let Err(e) = std::fs::remove_dir_all(&slot.dir) {
            tracing::warn!("removing {}: {e}", slot.dir.display());
        }
        Ok(())
    }

    /// `POST /api/bench/benchmarks/{id}/design`.
    pub fn design(&self, store: &dyn Store, id: &str, req: DesignBench) -> Result<BenchDesign> {
        design::design(store, &*self.slot(id)?, &self.engine.closing, req)
    }

    /// `GET /api/bench/benchmarks/{id}/images`.
    pub fn images(
        &self,
        id: &str,
        offset: u64,
        limit: u64,
        variant: Option<(Condition, u8)>,
    ) -> Result<BenchImagePage> {
        let slot = self.slot(id)?;
        let state = slot.live()?;
        let (skip, take) = (offset.min(usize::MAX as u64) as usize, limit.min(usize::MAX as u64) as usize);
        let images = state
            .file
            .images
            .iter()
            .skip(skip)
            .take(take)
            .map(|im| bench_image(im, variant))
            .collect::<Result<Vec<_>>>()?;
        Ok(BenchImagePage { total: state.file.images.len() as u64, images })
    }

    /// `GET /api/bench/benchmarks/{id}/images/{image_id}`.
    pub fn image(
        &self,
        id: &str,
        image_id: &str,
        variant: Option<(Condition, u8)>,
        thumb: Option<u32>,
    ) -> Result<ImageData> {
        let slot = self.slot(id)?;
        let (im, seed) = {
            let st = slot.live()?;
            (st.file.image(image_id).cloned().ok_or_else(|| image_not_found(id, image_id))?, st.file.seed)
        };
        images::image(&self.renders, &slot, &im, seed, variant, thumb, &self.thumbs.join(id))
    }
}

fn write_generated_images(
    images_dir: &Path,
    generated: &folo_bench::GeneratedSource,
) -> Result<Vec<ImageRecord>> {
    let (n_classes, total, chunk) = (generated.classes().len(), generated.len(), generated.chunk_size());
    let mut images = Vec::with_capacity(total);
    for start in (0..total).step_by(chunk) {
        let batch = generated.render_range(start..(start + chunk).min(total)).map_err(invalid)?;
        let recs: Vec<_> = batch
            .par_iter()
            .enumerate()
            .map(|(off, im)| {
                let to = images_dir.join(&im.file);
                std::fs::write(&to, &im.jpeg).map_err(|e| io_error("writing", &to, e))?;
                let boxes = source::clip_truth(&im.boxes, n_classes, (im.width, im.height));
                Ok(ImageRecord {
                    id: (start + off + 1).to_string(),
                    file: im.file.clone(),
                    width: im.width,
                    height: im.height,
                    bytes: im.jpeg.len() as u64,
                    sha256: sha256(&im.jpeg),
                    boxes,
                })
            })
            .collect::<Result<_>>()?;
        images.extend(recs);
    }
    Ok(images)
}

fn copy_source_image(
    images_dir: &Path,
    k: usize,
    im: &source::SourceImage,
    file: &str,
    classes: usize,
) -> Result<ImageRecord> {
    let disp = im.path.display();
    let bytes = std::fs::read(&im.path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            let msg = format!("image '{}' ({disp}) is no longer on disk", im.file);
            Error::new(StatusCode::NOT_FOUND, "image_not_found", msg)
                .hint("restore the missing image file, or remove it from the source")
        } else {
            io_error("reading", &im.path, e)
        }
    })?;
    let digest = sha256(&bytes);
    let dec_err = |r: String| {
        let msg = format!("image '{}' ({disp}) cannot be decoded: {r}", im.file);
        Error::new(StatusCode::UNPROCESSABLE_ENTITY, "image_decode_failed", msg)
            .hint("restore the original image file, or remove the corrupt image from the source")
    };
    if folo_data::jpeg_truncated(&bytes) {
        return Err(dec_err("truncated JPEG (missing end-of-image marker)".into()));
    }
    let decoded = folo_data::decode(&bytes).map_err(|e| {
        dec_err(match e {
            folo_data::DataError::Image { message, .. } => message,
            o => o.to_string(),
        })
    })?;
    if (decoded.width, decoded.height) != (im.width, im.height) {
        let msg = format!(
            "image '{}' ({disp}) changed size on disk: expected {}x{}, found {}x{}",
            im.file, im.width, im.height, decoded.width, decoded.height
        );
        let hint =
            "restore the original image, or remove it from the source, add the new image and label it again";
        return Err(source::empty(msg, hint));
    }
    if im.sha256.as_deref().is_some_and(|exp| digest != exp) {
        let msg =
            format!("labeled image '{}' ({disp}) changed on disk since it was added to the job", im.file);
        let hint =
            "restore the original image, or remove it from the job, add the new image and label it again";
        return Err(source::empty(msg, hint));
    }
    let to = images_dir.join(file);
    std::fs::write(&to, &bytes).map_err(|e| io_error("writing", &to, e))?;
    Ok(ImageRecord {
        id: (k + 1).to_string(),
        file: file.to_string(),
        width: im.width,
        height: im.height,
        bytes: bytes.len() as u64,
        sha256: digest,
        boxes: source::clip_truth(&im.boxes, classes, (im.width, im.height)),
    })
}

fn copy_source_images(
    images_dir: &Path,
    gathered: &source::Gathered,
    order: &[usize],
) -> Result<Vec<ImageRecord>> {
    let mut taken = HashSet::new();
    let names: Vec<_> =
        order.iter().map(|&i| unique_file_name(&gathered.images[i].file, &mut taken)).collect();
    let classes = gathered.classes.len();
    order
        .par_iter()
        .zip(names.par_iter())
        .enumerate()
        .map(|(k, (&i, file))| copy_source_image(images_dir, k, &gathered.images[i], file, classes))
        .collect()
}

pub(super) fn bench_image(im: &ImageRecord, variant: Option<(Condition, u8)>) -> Result<BenchImage> {
    let boxes = match variant {
        None => im.boxes.clone(),
        Some((c, s)) => conditions::moved_boxes(c, s, im.width, im.height, &im.boxes)
            .map_err(|e| bad_query(e.to_string()))?,
    };
    Ok(BenchImage { id: im.id.clone(), file: im.file.clone(), width: im.width, height: im.height, boxes })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use folo_api::BenchLoop;
    use folo_test_support::TestDir;

    use super::super::state::test_util::{bench_file, plan_cond};
    use super::*;
    use crate::bench::state::LoopState;

    #[test]
    fn update_plan_is_frozen_by_active_loop_even_without_entries() {
        let dir = TestDir::new("bench-update-active-loop");
        let bdir = dir.join("bench").join("bn_loopfreeze");
        std::fs::create_dir_all(&bdir).unwrap();
        let file = BenchFile {
            source: BenchSource::Dataset { dataset_id: "ds_1".into(), split: Some(Split::Val) },
            ..bench_file("bn_loopfreeze", &["circle"], Vec::new())
        };
        write_json(&bdir.join("bench.json"), &file).unwrap();
        let benches = Benches::open(dir.path(), None);
        let lp: BenchLoop = serde_json::from_value(serde_json::json!({
            "id": "bl_1", "bench_id": "bn_loopfreeze", "name": "loop 1", "status": "running",
            "created": "2026-11-26T00:00:00Z", "generations": [],
            "config": { "teacher": "m_1", "pool": { "kind": "dataset", "dataset_id": "ds_1", "split": "train" }, "student": { "epochs": 1 } }
        })).unwrap();
        let ls = LoopState { lp, cancel: Arc::new(AtomicBool::new(false)) };
        benches.slot("bn_loopfreeze").unwrap().lock().loops.push(ls);
        let plan = BenchPlan { conditions: vec![plan_cond("haze", &[1])], ..BenchPlan::default() };
        let req = UpdateBench { name: None, description: None, plan: Some(plan) };
        let err = benches.update("bn_loopfreeze", req).unwrap_err();
        assert!(err.body.code == "bench_frozen" && err.body.message.contains("active loop"));
        benches.shutdown();
    }

    #[test]
    fn create_generated_is_deterministic_persists_and_renders_conditions() {
        let dir = TestDir::new("bench-generated");
        let benches = Benches::open(dir.path(), None);
        let plan = Some(BenchPlan { conditions: vec![plan_cond("haze", &[2])], ..BenchPlan::default() });
        let spec = GeneratedSourceSpec {
            images: 4,
            classes: vec!["circle".into(), "square".into()],
            imgsz: 64,
            seed: 17,
            vary_aspect: false,
        };
        let mk = |n: &str, d: &str, source, plan| CreateGeneratedBench {
            name: n.into(),
            description: d.into(),
            source,
            plan,
        };
        let b1 =
            benches.create_generated(mk("gen-a", "synthetic check", spec.clone(), plan.clone())).unwrap();
        let b2 = benches.create_generated(mk("gen-b", "", spec.clone(), plan.clone())).unwrap();
        assert_eq!((b1.images, b1.fingerprint.as_str()), (4, b2.fingerprint.as_str()));
        assert_eq!(b1.classes, ["circle", "square"]);
        assert_eq!(b1.source, BenchSource::Dataset { dataset_id: GENERATED_SOURCE_ID.into(), split: None });
        assert!(b1.source_name.starts_with("generated (4×64px") && b1.boxes > 0);
        let img = benches.image(&b1.id, "1", Some((Condition::Haze, 2)), None).unwrap();
        assert!(!img.bytes.is_empty() && img.content_type == "image/jpeg");
        let s3 = GeneratedSourceSpec { seed: 18, ..spec.clone() };
        let b3 = benches.create_generated(mk("gen-c", "", s3, plan)).unwrap();
        assert_ne!(b1.fingerprint, b3.fingerprint);
        let s0 = GeneratedSourceSpec { images: 0, ..spec };
        let err = benches.create_generated(mk("gen-zero", "", s0, None)).unwrap_err();
        assert!(
            err.body.code == "invalid_body"
                && err.body.message.contains("images")
                && !err.body.message.contains("max_images")
        );
        benches.shutdown();

        let reopened = Benches::open(dir.path(), None);
        let r = reopened.get(&b1.id).unwrap();
        assert_eq!((r.fingerprint, r.source_name), (b1.fingerprint, b1.source_name));
        reopened.shutdown();
    }
}
