//! Single-flight cached model evaluation (`/api/models/{id}/eval`) and ad-hoc validation (`POST /api/val`).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use folo_api::{InferenceTask, ModelEval, PrCurve, SplitFallback, ValReport, ValTiming};
use folo_core::Device;
use folo_data::{Dataset as _, Split};
use folo_vision::eval::{ImageDiagnostics, diagnose_image, worst_images};
use folo_vision::preset::{MultiViewMode, ResolvedInference, resolve_inference};
use folo_vision::val::{
    ValConfig, val_metrics, validate_detector, validate_rect_detector, validate_refined_edges_detector,
};
use folo_vision::{Detector, Truth, Xyxy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::engine::{self, FileKey, engine_error};
use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::runs::{DatasetRef, data_format};
use crate::store::{
    InferenceSpec, ValDiagConfig, ValDiagnostics, ValDiagnosticsSummary, ValExtended, check_val_diag_config,
    check_val_inference_spec,
};
use crate::util::Flight;

use super::{BoundedCache, ModelRef, Models, file_mtime_nanos, lock_m};

/// Validation batch size for `/eval` and `POST /api/val`.
pub const EVAL_BATCH: usize = 16;
const EVAL_CACHE_VERSION: &str = "v3";

#[derive(Serialize, Deserialize)]
struct CachedEval {
    key: String,
    eval: ModelEval,
}

type EvalFlight = Arc<Flight<Result<ModelEval>>>;

pub(super) struct EvalCache {
    pub(super) done: BoundedCache<String, (String, ModelEval)>,
    pub(super) in_flight: HashMap<(String, String), EvalFlight>,
}

impl EvalCache {
    pub(super) fn new(cap: usize) -> Self {
        Self { done: BoundedCache::new(cap), in_flight: HashMap::new() }
    }

    fn remove_flight(&mut self, key: &(String, String), flight: &EvalFlight) {
        if self.in_flight.get(key).is_some_and(|f| Arc::ptr_eq(f, flight)) {
            self.in_flight.remove(key);
        }
    }
}

impl Models {
    /// Cached `/eval` of `m` on `dataset`'s val split (or train split fallback).
    pub fn eval(
        &self,
        m: &ModelRef,
        dataset: &DatasetRef,
        ds_key: Option<&str>,
        device: Device,
    ) -> Result<ModelEval> {
        self.eval_cached(m, dataset, ds_key, device).map(|e| ModelEval {
            dataset_id: Some(dataset.id.clone()),
            dataset_name: Some(dataset.name.clone()),
            split_fallback: e.split_fallback.as_ref().zip(e.split).map(|(f, used)| {
                SplitFallback::empty_split(f.requested, used, &dataset.name, u64::from(e.images))
            }),
            ..e
        })
    }

    fn eval_cached(
        &self,
        m: &ModelRef,
        dataset: &DatasetRef,
        ds_key: Option<&str>,
        device: Device,
    ) -> Result<ModelEval> {
        let Some(ds_key) = ds_key else { return evaluate(&m.path, dataset, device) };
        let fk = FileKey::of(&m.path).map_err(|e| Error::internal(format!("{}: {e}", m.path.display())))?;
        let key = format!(
            "{EVAL_CACHE_VERSION}|{}|{}|{}|{}|{ds_key}",
            fk.path.display(),
            fk.len,
            file_mtime_nanos(&fk),
            dataset.id
        );
        self.eval_cached_with(&m.model.id, &key, || evaluate(&m.path, dataset, device))
    }

    pub(super) fn eval_cached_with(
        &self,
        model_id: &str,
        key: &str,
        mut run: impl FnMut() -> Result<ModelEval>,
    ) -> Result<ModelEval> {
        let fkey = (model_id.to_string(), key.to_string());
        loop {
            let role = {
                let mut cache = lock_m(&self.evals);
                if let Some((k, e)) = cache.done.get(model_id)
                    && k == key
                {
                    return Ok(e.clone());
                }
                if let Some(existing) = cache.in_flight.get(&fkey).cloned() {
                    Err(existing)
                } else {
                    let created = Flight::new();
                    cache.in_flight.insert(fkey.clone(), created.clone());
                    Ok(created)
                }
            };
            match role {
                Err(existing) => {
                    if let Some(res) = existing.wait() {
                        return res;
                    }
                }
                Ok(mine) => {
                    struct Cleanup<'a> {
                        evals: &'a Mutex<EvalCache>,
                        key: (String, String),
                        flight: EvalFlight,
                        done: bool,
                    }
                    impl Drop for Cleanup<'_> {
                        fn drop(&mut self) {
                            if !self.done {
                                lock_m(self.evals).remove_flight(&self.key, &self.flight);
                                self.flight.abort();
                            }
                        }
                    }
                    let mut guard =
                        Cleanup { evals: &self.evals, key: fkey.clone(), flight: mine.clone(), done: false };
                    let disk = self.data_dir.join("cache").join("eval").join(format!("{model_id}.json"));
                    let outcome = if let Some(c) =
                        std::fs::read(&disk).ok().and_then(|b| serde_json::from_slice::<CachedEval>(&b).ok())
                        && c.key == key
                    {
                        Ok(c.eval)
                    } else {
                        run().inspect(|eval| {
                            let bytes =
                                serde_json::to_vec(&CachedEval { key: key.to_string(), eval: eval.clone() })
                                    .expect("evals serialize");
                            if let Err(e) = write_atomic(&disk, &bytes) {
                                tracing::warn!("caching {}: {e}", disk.display());
                            }
                        })
                    };
                    {
                        let mut cache = lock_m(&self.evals);
                        cache.remove_flight(&fkey, &mine);
                        if let Ok(eval) = &outcome {
                            cache.done.insert(model_id.to_string(), (key.to_string(), eval.clone()));
                        }
                    }
                    mine.finish(outcome.clone());
                    guard.done = true;
                    return outcome;
                }
            }
        }
    }
}

fn open_for(model: &Detector, dataset: &DatasetRef) -> Result<folo_data::LoadedDataset> {
    let opts = folo_data::OpenOptions { format: data_format(dataset.format), verify_images: true };
    let ds = folo_data::open_with(Path::new(&dataset.path), &opts)
        .map_err(|e| crate::index::data_error(e, &dataset.path))?;
    if ds.classes != model.classes() {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_dataset",
            format!(
                "the dataset's classes {:?} are not the model's {:?} (in the same order)",
                ds.classes,
                model.classes()
            ),
        ));
    }
    Ok(ds)
}

fn evaluate(path: &Path, dataset: &DatasetRef, device: Device) -> Result<ModelEval> {
    let model = engine::open_model(path, device, folo_vision::Precision::F32)?;
    let ds = open_for(&model, dataset)?;
    let split = if ds.val.is_empty() { Split::Train } else { Split::Val };
    let part = ds.split(split);
    if part.is_empty() {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_dataset",
            "the dataset has no images to validate on",
        ));
    }
    let cfg = ValConfig { samples: 0, ..ValConfig::new(model.imgsz(), EVAL_BATCH) };
    let r = validate_detector(&model, Arc::new(part.clone()), &cfg).map_err(engine_error)?;
    let used = if split == Split::Val { folo_api::Split::Val } else { folo_api::Split::Train };
    let fallback = (used != folo_api::Split::Val).then(|| {
        let f = SplitFallback::empty_split(folo_api::Split::Val, used, &dataset.name, part.len() as u64);
        tracing::warn!(dataset = %dataset.id, "/eval: {}", f.message);
        f
    });
    Ok(ModelEval {
        dataset_id: Some(dataset.id.clone()),
        dataset_name: Some(dataset.name.clone()),
        split: Some(used),
        split_fallback: fallback,
        ..eval_of(&r.report)
    })
}

/// Validates `POST /api/val` thresholds and `imgsz` (`400 invalid_body`) before opening models or datasets.
pub fn check_val_params(imgsz: Option<u32>, conf: f32, iou: f32) -> Result<()> {
    let bad = |msg: String| Error::new(StatusCode::BAD_REQUEST, "invalid_body", msg);
    if !(0.0..=1.0).contains(&conf) || !(0.0..=1.0).contains(&iou) {
        return Err(bad(format!("conf and iou must be in 0..=1, got conf {conf} iou {iou}")));
    }
    if let Some(s) = imgsz
        && (!s.is_multiple_of(32) || !(32..=4096).contains(&s))
    {
        return Err(bad(format!("imgsz must be a multiple of 32 in 32..=4096, got {s}")));
    }
    Ok(())
}

/// Builds the [`ValConfig`] executed by `POST /api/val`, applying server-side Matrix-NMS candidate caps.
pub(crate) fn val_config_for_api(resolved: &ResolvedInference, keep_detections: bool) -> ValConfig {
    let mut cfg = ValConfig { samples: 0, keep_detections, ..resolved.val_config(EVAL_BATCH) };
    if resolved.nms_kind.is_matrix() {
        cfg.nms.max_candidates = cfg.nms.max_candidates.min(crate::store::MAX_PREDICT_MATRIX_NMS_CANDIDATES);
    }
    cfg
}

/// Runs `POST /api/val` resolving [`InferenceSpec`] centrally against the checkpoint, with optional
/// per-image diagnostics and calibrated F1 thresholds.
#[allow(clippy::too_many_arguments)]
pub fn val_with_spec(
    m: &ModelRef,
    dataset: &DatasetRef,
    split: folo_api::Split,
    imgsz: Option<u32>,
    spec: InferenceSpec,
    device: Device,
    precision: folo_vision::Precision,
    diag: Option<ValDiagConfig>,
) -> Result<ValExtended> {
    check_val_params(
        imgsz,
        spec.conf.unwrap_or(folo_vision::preset::VAL_CONF),
        spec.iou.unwrap_or(folo_vision::preset::FAST_IOU),
    )?;
    check_val_inference_spec(&spec)?;
    if let Some(d) = &diag {
        check_val_diag_config(d)?;
    }
    let t0 = std::time::Instant::now();
    let model = engine::open_model(&m.path, device, precision)?;
    let ds = open_for(&model, dataset)?;
    let part = ds.split(match split {
        folo_api::Split::Train => Split::Train,
        folo_api::Split::Val => Split::Val,
        folo_api::Split::Test => Split::Test,
    });
    if part.is_empty() {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_dataset",
            format!("dataset '{}' has no {} images", dataset.id, split.as_str()),
        ));
    }
    let ov = spec.to_preset_overrides(imgsz, MultiViewMode::SinglePass);
    let resolved =
        resolve_inference(&model.checkpoint_profile(), spec.effective_preset(), InferenceTask::Val, &ov)
            .map_err(engine_error)?;
    let cfg = val_config_for_api(&resolved, diag.is_some());
    let hashed = Arc::new(HashedDataset::new(part.clone(), ds.root.clone()));
    let dataset_arc = Arc::clone(&hashed) as Arc<dyn folo_data::Dataset>;
    let r = if resolved.rect {
        validate_rect_detector(&model, dataset_arc, &cfg, resolved.refine_edges)
    } else if resolved.refine_edges {
        validate_refined_edges_detector(&model, dataset_arc, &cfg)
    } else {
        validate_detector(&model, dataset_arc, &cfg)
    }
    .map_err(engine_error)?;
    let diagnostics = diag.map(|d| compute_diagnostics(part, &ds.root, &r.detections, d));
    let thresholds = Some(r.thresholds().clone());
    let images = r.report.num_images;
    let dataset_revision = hashed.finish(&ds.classes, split, images);
    let total_s = t0.elapsed().as_secs_f64();
    let per_image_ms = if images == 0 { 0.0 } else { r.seconds * 1e3 / images as f64 };
    let report = ValReport {
        model_id: m.model.id.clone(),
        dataset_id: dataset.id.clone(),
        dataset_name: Some(dataset.name.clone()),
        dataset_revision,
        split,
        imgsz: resolved.imgsz,
        images,
        val: val_metrics(&r.report),
        timing: ValTiming {
            total_s: (total_s * 1000.0).round() / 1000.0,
            per_image_ms: (per_image_ms * 100.0).round() / 100.0,
        },
        effective: Some(resolved.to_api()),
    };
    Ok(ValExtended { report, diagnostics, thresholds })
}

#[derive(Clone, Copy)]
enum SampleDigest {
    Unseen,
    Ok([u8; 32]),
    Invalid,
}

/// Wraps [`folo_data::FileDataset`] to hash the exact decoded pixels and ground-truth boxes
/// supplied to `validate_detector`, delegating every file read through `FileDataset::get`
/// (and thus `folo_data::guard` confinement) with zero extra disk I/O or size fallbacks.
struct HashedDataset {
    inner: folo_data::FileDataset,
    root: PathBuf,
    records: Mutex<Vec<SampleDigest>>,
}

impl HashedDataset {
    fn new(inner: folo_data::FileDataset, root: PathBuf) -> Self {
        let len = inner.len();
        Self { inner, root, records: Mutex::new(vec![SampleDigest::Unseen; len]) }
    }

    fn record(&self, index: usize, entry: SampleDigest) {
        let mut guard = lock_m(&self.records);
        let Some(slot) = guard.get_mut(index) else { return };
        *slot = match (*slot, entry) {
            (SampleDigest::Unseen, e) => e,
            (SampleDigest::Ok(prev), SampleDigest::Ok(cur)) if prev == cur => SampleDigest::Ok(prev),
            _ => SampleDigest::Invalid,
        };
    }

    /// Returns a deterministic SHA-256 digest iff every split sample `0..len` decoded cleanly
    /// without substitutions, decode errors, or conflicting repeat reads.
    fn finish(&self, classes: &[String], split: folo_api::Split, evaluated_images: u64) -> Option<String> {
        let len = self.inner.len();
        if len == 0 || evaluated_images as usize != len {
            return None;
        }
        let guard = lock_m(&self.records);
        if guard.len() != len {
            return None;
        }
        let mut hasher = Sha256::new();
        hasher.update(b"folo-eval-split-rev-v2\0");
        hasher.update(split.as_str().as_bytes());
        hasher.update([0u8]);
        hasher.update((classes.len() as u64).to_le_bytes());
        for cls in classes {
            hasher.update((cls.len() as u64).to_le_bytes());
            hasher.update(cls.as_bytes());
        }
        hasher.update((len as u64).to_le_bytes());
        for slot in guard.iter() {
            let SampleDigest::Ok(digest) = slot else {
                return None;
            };
            hasher.update(digest);
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(digest.len() * 2);
        for b in digest {
            let _ = write!(&mut hex, "{b:02x}");
        }
        Some(hex)
    }
}

impl folo_data::Dataset for HashedDataset {
    fn len(&self) -> usize {
        self.inner.len()
    }

    fn get(&self, index: usize) -> folo_data::Result<folo_data::Sample> {
        match self.inner.get(index) {
            Ok(sample) => {
                let mut h = Sha256::new();
                h.update((index as u64).to_le_bytes());
                if let Some(path) = self.inner.image_path(index) {
                    let rel = folo_data::paths::relative_to(path, &self.root);
                    h.update((rel.len() as u64).to_le_bytes());
                    h.update(rel.as_bytes());
                } else {
                    h.update(0u64.to_le_bytes());
                }
                h.update(sample.image.width.to_le_bytes());
                h.update(sample.image.height.to_le_bytes());
                h.update((sample.image.data.len() as u64).to_le_bytes());
                h.update(&sample.image.data);
                h.update((sample.boxes.len() as u64).to_le_bytes());
                for b in &sample.boxes {
                    h.update(b.class.to_le_bytes());
                    h.update((b.cx + 0.0).to_bits().to_le_bytes());
                    h.update((b.cy + 0.0).to_bits().to_le_bytes());
                    h.update((b.w + 0.0).to_bits().to_le_bytes());
                    h.update((b.h + 0.0).to_bits().to_le_bytes());
                }
                let digest: [u8; 32] = h.finalize().into();
                self.record(index, SampleDigest::Ok(digest));
                Ok(sample)
            }
            Err(e) => {
                self.record(index, SampleDigest::Invalid);
                Err(e)
            }
        }
    }

    fn boxes(&self, index: usize) -> &[folo_data::BBox] {
        self.inner.boxes(index)
    }

    fn class_names(&self) -> &[String] {
        self.inner.class_names()
    }

    fn split(&self) -> Split {
        self.inner.split()
    }

    fn image_size(&self, index: usize) -> Option<(u32, u32)> {
        self.inner.image_size(index)
    }

    fn image_path(&self, index: usize) -> Option<&Path> {
        self.inner.image_path(index)
    }
}

fn compute_diagnostics(
    part: &folo_data::FileDataset,
    root: &Path,
    detections: &[(usize, Vec<folo_vision::Detection>)],
    cfg: ValDiagConfig,
) -> ValDiagnostics {
    let entries = part.entries();
    let diags: Vec<ImageDiagnostics> = detections
        .iter()
        .filter_map(|(img_idx, preds)| {
            let entry = entries.get(*img_idx)?;
            let (w, h) = entry.size.or_else(|| folo_data::probe_size(&entry.image).ok()).unwrap_or((1, 1));
            let (fw, fh) = (w as f32, h as f32);
            let truths: Vec<Truth> = entry
                .boxes
                .iter()
                .map(|b| {
                    let (cx, cy, hw, hh) = (b.cx * fw, b.cy * fh, b.w * fw * 0.5, b.h * fh * 0.5);
                    Truth { bbox: Xyxy::new(cx - hw, cy - hh, cx + hw, cy + hh), class: b.class }
                })
                .collect();
            let id = folo_data::paths::relative_to(&entry.image, root);
            Some(diagnose_image(
                *img_idx as u64,
                Some(id),
                preds,
                &truths,
                cfg.conf,
                cfg.tp_iou,
                cfg.bg_iou,
                false,
            ))
        })
        .collect();
    let mut s = ValDiagnosticsSummary {
        num_truths: 0,
        num_preds: 0,
        tp: 0,
        fp: 0,
        fn_count: 0,
        localization_errors: 0,
        class_confusions: 0,
        duplicate_errors: 0,
        background_fp: 0,
        mean_f1: 1.0,
        mean_tp_iou: 0.0,
    };
    let (mut failing_images, mut f1_sum, mut tp_iou_weighted) = (0u64, 0.0f64, 0.0f64);
    for d in &diags {
        s.num_truths += u64::from(d.num_truths);
        s.num_preds += u64::from(d.num_preds);
        s.tp += u64::from(d.tp);
        s.fp += u64::from(d.fp);
        s.fn_count += u64::from(d.fn_count);
        s.localization_errors += u64::from(d.localization_errors);
        s.class_confusions += u64::from(d.class_confusions);
        s.duplicate_errors += u64::from(d.duplicate_errors);
        s.background_fp += u64::from(d.background_fp);
        failing_images += u64::from(d.total_errors() > 0);
        f1_sum += f64::from(d.f1);
        tp_iou_weighted += f64::from(d.mean_tp_iou) * f64::from(d.tp);
    }
    if !diags.is_empty() {
        s.mean_f1 = (f1_sum / diags.len() as f64) as f32;
    }
    if s.tp > 0 {
        s.mean_tp_iou = (tp_iou_weighted / s.tp as f64) as f32;
    }
    ValDiagnostics {
        conf: cfg.conf,
        tp_iou: cfg.tp_iou,
        bg_iou: cfg.bg_iou,
        images_diagnosed: diags.len() as u64,
        failing_images,
        summary: s,
        worst_images: worst_images(&diags, cfg.worst).into_iter().cloned().collect(),
    }
}

/// Converts a `folo_vision::EvalReport` into the `/eval` API response shape.
pub fn eval_of(r: &folo_vision::EvalReport) -> ModelEval {
    let recall = r.curves.recall.clone();
    let pr = r
        .curves
        .per_class
        .iter()
        .filter_map(|c| {
            let class = c.class?;
            let ap50 = if c.pr.is_empty() { 0.0 } else { c.pr.iter().sum::<f32>() / c.pr.len() as f32 };
            Some(PrCurve { class, recall: recall.clone(), precision: c.pr.clone(), ap50 })
        })
        .collect();
    let m = &r.confusion.matrix;
    let n = m.len();
    let confusion = (0..n).map(|t| (0..n).map(|p| m[p][t].min(u32::MAX as u64) as u32).collect()).collect();
    let vm = val_metrics(r);
    ModelEval {
        pr,
        confusion,
        per_class: vm.per_class,
        images: r.num_images.min(u32::MAX as u64) as u32,
        best_f1_conf: vm.best_f1_conf,
        dataset_id: None,
        dataset_name: None,
        split: None,
        split_fallback: None,
        confusion_conf: Some(r.confusion.conf),
        confusion_iou: Some(r.confusion.iou),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Store as _;
    use folo_api::{Split, ValRequest};
    use folo_test_support::TestDir;

    #[test]
    fn real_store_val_validates_params_before_lookup() {
        let dir = TestDir::new("real-val-upfront");
        let store = crate::RealStore::open(dir.to_path_buf()).device("cpu");
        for (imgsz, conf, iou) in [
            (None, -0.1, 0.7),
            (None, f32::NAN, 0.7),
            (None, 0.001, 1.5),
            (Some(33), 0.001, 0.7),
            (Some(0), 0.001, 0.7),
            (Some(4128), 0.001, 0.7),
        ] {
            let err = store
                .val(ValRequest {
                    model_id: "m_missing".into(),
                    dataset_id: "ds_missing".into(),
                    split: Split::Val,
                    imgsz,
                    conf,
                    iou,
                })
                .unwrap_err();
            assert_eq!((err.status, err.body.code.as_str()), (StatusCode::BAD_REQUEST, "invalid_body"));
        }
        store.shutdown();
    }

    #[test]
    fn hashed_dataset_revision_tracks_decoded_pixels_boxes_and_errors() {
        let dir = TestDir::new("eval-split-rev");
        let root = dir.path();
        std::fs::create_dir_all(root.join("images/train")).unwrap();
        std::fs::create_dir_all(root.join("labels/train")).unwrap();
        std::fs::create_dir_all(root.join("images/test")).unwrap();
        std::fs::create_dir_all(root.join("labels/test")).unwrap();
        std::fs::write(root.join("data.yaml"), "train: images/train\ntest: images/test\nnames:\n  0: ball\n")
            .unwrap();
        let img = folo_data::Image::new(16, 16, [42, 42, 42]);
        folo_data::write_image(&img, &root.join("images/train/t0.png"), folo_data::ImageFormat::Png).unwrap();
        std::fs::write(root.join("labels/train/t0.txt"), "0 0.50 0.50 0.20 0.20\n").unwrap();
        let img_path = root.join("images/test/frame0.png");
        folo_data::write_image(&img, &img_path, folo_data::ImageFormat::Png).unwrap();
        let lbl_path = root.join("labels/test/frame0.txt");
        std::fs::write(&lbl_path, "0 0.50 0.50 0.20 0.20\n").unwrap();

        let digest_of = |ds: &folo_data::LoadedDataset| {
            let part = ds.split(folo_data::Split::Test).clone();
            let hashed = HashedDataset::new(part, ds.root.clone());
            // Unfetched samples must not produce a revision.
            assert!(hashed.finish(&ds.classes, Split::Test, hashed.len() as u64).is_none());
            for i in 0..hashed.len() {
                hashed.get(i).unwrap();
            }
            hashed.finish(&ds.classes, Split::Test, hashed.len() as u64)
        };

        let ds1 = folo_data::open(root).unwrap();
        let rev1 = digest_of(&ds1).expect("revision");
        let rev1_repeat = digest_of(&ds1).expect("repeat revision");
        assert_eq!(rev1, rev1_repeat);

        // In-place box move preserving image and box counts must change the revision immediately.
        std::fs::write(&lbl_path, "0 0.60 0.50 0.20 0.20\n").unwrap();
        let ds2 = folo_data::open(root).unwrap();
        let rev2 = digest_of(&ds2).expect("moved-box revision");
        assert_ne!(rev1, rev2);

        // In-place image pixel change must also change the revision directly from decoded samples.
        let img2 = folo_data::Image::new(16, 16, [200, 200, 200]);
        folo_data::write_image(&img2, &img_path, folo_data::ImageFormat::Png).unwrap();
        let ds3 = folo_data::open(root).unwrap();
        let rev3 = digest_of(&ds3).expect("changed-image revision");
        assert_ne!(rev2, rev3);

        // A decode error during evaluation must omit the revision (never certify substituted data).
        let ds4 = folo_data::open(root).unwrap();
        let hashed_err = HashedDataset::new(ds4.split(folo_data::Split::Test).clone(), ds4.root.clone());
        std::fs::write(&img_path, b"not a valid png").unwrap();
        assert!(hashed_err.get(0).is_err());
        assert!(hashed_err.finish(&ds4.classes, Split::Test, 1).is_none());
    }

    #[test]
    fn val_config_for_api_caps_matrix_nms_candidates() {
        let cp = folo_vision::preset::CheckpointProfile {
            arch: "folo-n".into(),
            family: "folo".into(),
            scale: "n".into(),
            default_head: folo_vision::model::HeadMode::O2m,
            has_o2o: false,
            has_iou_head: false,
            reg_max: 16,
            in_channels: 3,
            strides: [8, 16, 32],
            imgsz: 640,
            is_coco_classes: false,
            coco_fit: false,
            is_int8: false,
        };
        let resolve_kind = |nms_kind| {
            let ov = folo_vision::preset::PresetOverrides { nms_kind: Some(nms_kind), ..Default::default() };
            resolve_inference(&cp, None, InferenceTask::Val, &ov).unwrap()
        };
        let std_cfg = val_config_for_api(&resolve_kind(folo_vision::nms::NmsKind::Standard), false);
        assert_eq!(std_cfg.nms.max_candidates, 30_000);
        let lin_cfg = val_config_for_api(&resolve_kind(folo_vision::nms::NmsKind::MatrixLinear), false);
        assert_eq!(lin_cfg.nms.max_candidates, crate::store::MAX_PREDICT_MATRIX_NMS_CANDIDATES);
        let gau_cfg =
            val_config_for_api(&resolve_kind(folo_vision::nms::NmsKind::MatrixGaussian { sigma: 0.4 }), true);
        assert_eq!(gau_cfg.nms.max_candidates, crate::store::MAX_PREDICT_MATRIX_NMS_CANDIDATES);
        assert!(gau_cfg.keep_detections);
    }
}
