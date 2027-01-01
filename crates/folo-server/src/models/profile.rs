//! Inference preset profiling helpers shared by `RealStore` and `MockStore`.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use folo_api::{
    Head, InferencePreset, InferenceProfileReport, InferenceProfileRequest, InferenceTask, Model, ModelSource,
};
use folo_data::Image;
use folo_vision::model::HeadMode;
use folo_vision::preset::{
    CheckpointProfile, DEFAULT_PROBE_SIZE, MultiViewMode, PresetOverrides, PresetTimingSamples,
    ProfileConfig, ProfileMeta, is_coco_classes, recommend_profile, resolve_all_presets,
    synthetic_probe_image,
};
use folo_vision::{PredictConfig, Predictor};

use crate::engine::engine_error;
use crate::error::{Error, Result};
use crate::store::{MAX_API_PROFILE_WALL_SECS, check_profile_request, check_profile_workload};

struct PredictorStateGuard<'a> {
    predictor: &'a mut Predictor,
    saved_cfg: PredictConfig,
    saved_pcc: Option<BTreeMap<u32, f32>>,
    saved_inc: bool,
    saved_multi_label: bool,
    saved_refine_edges: bool,
    saved_max_nms: Option<usize>,
    saved_detailed_timing: bool,
    saved_head: HeadMode,
}

impl<'a> PredictorStateGuard<'a> {
    fn new(predictor: &'a mut Predictor) -> Self {
        let saved_cfg = predictor.config().clone();
        let saved_pcc = predictor.per_class_conf().cloned();
        let saved_inc = predictor.conf_inclusive();
        let saved_multi_label = predictor.multi_label();
        let saved_refine_edges = predictor.refine_edges();
        let saved_max_nms = predictor.max_nms();
        let saved_detailed_timing = predictor.detailed_timing();
        let saved_head = predictor.detector().head_mode();
        Self {
            predictor,
            saved_cfg,
            saved_pcc,
            saved_inc,
            saved_multi_label,
            saved_refine_edges,
            saved_max_nms,
            saved_detailed_timing,
            saved_head,
        }
    }
}

impl Drop for PredictorStateGuard<'_> {
    fn drop(&mut self) {
        let mut head_restore = self.saved_cfg.clone();
        head_restore.head = Some(self.saved_head);
        let _ = self.predictor.set_config(head_restore);
        let _ = self.predictor.set_config(self.saved_cfg.clone());
        let _ = self.predictor.set_per_class_conf(self.saved_pcc.clone());
        self.predictor.set_conf_inclusive(self.saved_inc);
        self.predictor.set_multi_label(self.saved_multi_label);
        let _ = self.predictor.set_refine_edges(self.saved_refine_edges);
        self.predictor.set_max_nms(self.saved_max_nms);
        self.predictor.set_detailed_timing(self.saved_detailed_timing);
    }
}

fn check_deadline(deadline: Instant, max_wall: Duration) -> Result<()> {
    if Instant::now() >= deadline {
        return Err(Error::new(
            StatusCode::REQUEST_TIMEOUT,
            "profile_timeout",
            format!("profiling exceeded the {}s server time limit", max_wall.as_secs()),
        )
        .hint("reduce imgsz, warmup, or repeats, or run profiling on a GPU"));
    }
    Ok(())
}

/// Runs preset profiling for a store model with server-side workload bounds and a wall-clock deadline.
pub fn profile_predictor_for_api(
    predictor: &mut Predictor,
    model_id: &str,
    probe: Option<&Image>,
    req: &InferenceProfileRequest,
) -> Result<InferenceProfileReport> {
    profile_predictor_for_api_with_deadline(
        predictor,
        model_id,
        probe,
        req,
        Duration::from_secs(MAX_API_PROFILE_WALL_SECS),
    )
}

/// Builds [`PresetOverrides`] for a profile request.
pub(crate) fn profile_overrides(req: &InferenceProfileRequest) -> PresetOverrides {
    PresetOverrides {
        imgsz: req.imgsz,
        rect: req.rect,
        conf: req.conf,
        max_det: req.max_det.map(|m| m as usize),
        multi_view: MultiViewMode::SinglePass,
        ..PresetOverrides::default()
    }
}

/// Allocates the three `[Fast, Balanced, Accurate]` timing sample buckets.
pub(crate) fn empty_profile_samples(repeats: usize) -> [PresetTimingSamples; 3] {
    [
        PresetTimingSamples::with_capacity(InferencePreset::Fast, repeats),
        PresetTimingSamples::with_capacity(InferencePreset::Balanced, repeats),
        PresetTimingSamples::with_capacity(InferencePreset::Accurate, repeats),
    ]
}

/// Copies measured timing samples from canonical preset `src` into equivalent preset `dst`.
pub(crate) fn copy_canonical_samples(samples: &mut [PresetTimingSamples; 3], dst: usize, src: usize) {
    samples[dst] = PresetTimingSamples {
        preset: samples[dst].preset,
        total_ms: samples[src].total_ms.clone(),
        preprocess_ms: samples[src].preprocess_ms.clone(),
        inference_ms: samples[src].inference_ms.clone(),
        postprocess_ms: samples[src].postprocess_ms.clone(),
        detections: samples[src].detections.clone(),
    };
}

pub(crate) fn profile_predictor_for_api_with_deadline(
    predictor: &mut Predictor,
    model_id: &str,
    probe: Option<&Image>,
    req: &InferenceProfileRequest,
    max_wall: Duration,
) -> Result<InferenceProfileReport> {
    check_profile_request(req)?;
    let is_gpu = !predictor.device().is_cpu();
    check_profile_workload(predictor.imgsz(), is_gpu, req)?;
    let cfg = ProfileConfig {
        budget_ms: req.budget_ms,
        override_preset: req.override_preset,
        task: req.task.unwrap_or(InferenceTask::Predict),
        overrides: profile_overrides(req),
        warmup: req.warmup.map(|w| w as usize),
        repeats: req.repeats.map(|r| r as usize),
        model_id: Some(model_id.to_string()),
        device_label: None,
    };
    cfg.validate().map_err(engine_error)?;

    let detector = predictor.detector();
    let profile = CheckpointProfile::from_detector(detector);
    let [fast, balanced, accurate] =
        resolve_all_presets(&profile, cfg.task, &cfg.overrides).map_err(engine_error)?;
    let resolved = [
        fast.with_model_tables(detector).map_err(engine_error)?,
        balanced.with_model_tables(detector).map_err(engine_error)?,
        accurate.with_model_tables(detector).map_err(engine_error)?,
    ];
    let (warmup, repeats) = cfg.counts(is_gpu);

    let synthetic;
    let (image, probe_source): (&Image, &'static str) = match probe {
        Some(img) => (img, "image"),
        None => {
            synthetic = synthetic_probe_image(DEFAULT_PROBE_SIZE[0], DEFAULT_PROBE_SIZE[1]);
            (&synthetic, "synthetic")
        }
    };
    let probe_size = [image.width, image.height];
    let deadline = Instant::now() + max_wall;

    let samples = {
        let guard = PredictorStateGuard::new(predictor);
        let predictor = &mut *guard.predictor;
        predictor.set_per_class_conf(None).map_err(engine_error)?;
        predictor.set_conf_inclusive(false);
        predictor.set_max_nms(None);
        predictor.set_detailed_timing(false);

        let mut canonical = [0usize; 3];
        let mut distinct = Vec::with_capacity(3);
        for idx in 0..3 {
            if let Some(prev) = (0..idx).find(|&p| resolved[idx].same_execution_as(&resolved[p])) {
                canonical[idx] = prev;
            } else {
                canonical[idx] = idx;
                distinct.push(idx);
            }
        }

        for &idx in &distinct {
            predictor.apply_resolved(&resolved[idx]).map_err(engine_error)?;
            for _ in 0..warmup {
                check_deadline(deadline, max_wall)?;
                let _ = predictor.predict(image).map_err(engine_error)?;
            }
        }

        let mut samples = empty_profile_samples(repeats);
        let n_distinct = distinct.len();
        for round in 0..repeats {
            for offset in 0..n_distinct {
                check_deadline(deadline, max_wall)?;
                let idx = distinct[(round + offset) % n_distinct];
                predictor.apply_resolved(&resolved[idx]).map_err(engine_error)?;
                let t0 = Instant::now();
                let pred = predictor.predict(image).map_err(engine_error)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                check_deadline(deadline, max_wall)?;
                samples[idx].push(
                    wall_ms,
                    pred.timing.preprocess_ms,
                    pred.timing.inference_ms,
                    pred.timing.postprocess_ms,
                    pred.detections.len(),
                );
            }
        }
        for (idx, &src) in canonical.iter().enumerate() {
            if src != idx {
                copy_canonical_samples(&mut samples, idx, src);
            }
        }
        samples
    };

    let precision =
        if predictor.detector().int8().is_some() { "int8" } else { predictor.precision().as_str() };
    let meta = ProfileMeta {
        model_id: Some(model_id.to_string()),
        arch: predictor.arch(),
        device: predictor.device().to_string(),
        precision: precision.to_string(),
        task: cfg.task,
        probe_size,
        probe_source: probe_source.to_string(),
        warmup,
        repeats,
    };
    recommend_profile(meta, &resolved, &samples, cfg.budget_ms, cfg.override_preset).map_err(engine_error)
}

/// Builds a [`CheckpointProfile`] from a [`Model`] record and exact architecture name (used by `MockStore`).
pub fn checkpoint_profile_for_model(model: &Model, arch_name: &str) -> CheckpointProfile {
    let is_v2 = arch_name.starts_with("folo2-");
    let scale = arch_name.rsplit_once('-').map_or("n", |(_, s)| s);
    let has_o2o = model.head == Head::O2o;
    let is_coco = is_coco_classes(&model.classes);
    CheckpointProfile {
        arch: arch_name.to_string(),
        family: if is_v2 { "folo2" } else { "folo" }.into(),
        scale: scale.to_string(),
        default_head: if has_o2o { HeadMode::O2o } else { HeadMode::O2m },
        has_o2o,
        has_iou_head: is_v2 && model.v2.as_ref().is_some_and(|v| v.iou_head),
        reg_max: 16,
        in_channels: 3,
        strides: [8, 16, 32],
        imgsz: model.imgsz,
        is_coco_classes: is_coco,
        coco_fit: is_coco && model.source == Some(ModelSource::Published),
        is_int8: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_nn::Module;
    use folo_nn::io::ModelConfig;
    use folo_vision::{Detector, FoloModel};

    #[test]
    fn profile_deadline_returns_timeout_and_restores_predictor_state() {
        let mut rng = folo_core::rng::Rng::seed(1);
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut rng).unwrap();
        m.set_classes(["circle", "square", "triangle"].map(String::from).to_vec()).unwrap();
        m.set_imgsz(64);
        m.eval();
        let det = Detector::V1(Box::new(m.fused_eval_clone().unwrap()));
        let mut pred = Predictor::from_detector(
            det,
            PredictConfig { imgsz: 64, conf: 0.42, iou: 0.55, max_det: 77, ..Default::default() },
        )
        .unwrap();
        pred.set_per_class_conf(Some(BTreeMap::from([(0, 0.33)]))).unwrap();
        pred.set_conf_inclusive(true);
        pred.set_multi_label(true);
        pred.set_max_nms(Some(512));
        pred.set_detailed_timing(true);

        let req = InferenceProfileRequest { warmup: Some(1), repeats: Some(2), ..Default::default() };
        let err = profile_predictor_for_api_with_deadline(&mut pred, "m_test", None, &req, Duration::ZERO)
            .unwrap_err();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::REQUEST_TIMEOUT, "profile_timeout"));
        assert_eq!((pred.config().conf, pred.config().iou, pred.config().max_det), (0.42, 0.55, 77));
        assert_eq!(pred.per_class_conf(), Some(&BTreeMap::from([(0, 0.33)])));
        assert!(
            (pred.conf_inclusive(), pred.multi_label(), pred.max_nms(), pred.detailed_timing())
                == (true, true, Some(512), true)
        );
    }

    #[test]
    fn profile_unlocks_embedded_rank_and_edge_tables_on_balanced_and_accurate_only() {
        use folo_nn::io::{Metadata, save_weights};
        use folo_vision::fusion::{BoxFusion, ScoreRule};
        use folo_vision::preset::{FAST_IOU, RANK_IOU};
        use folo_vision::{LoadedEdgeTable, LoadedRankTable, RankTable};

        let dir = folo_test_support::TestDir::new("server-profile-embedded-tables");
        let with_tables = dir.join("embedded.folo");
        let mut rng = folo_core::rng::Rng::seed(7);
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut rng).unwrap();
        m.set_classes(["circle", "square"].map(String::from).to_vec()).unwrap();
        m.set_imgsz(64);
        m.eval();

        let rank = LoadedRankTable::Base(Box::new(RankTable {
            center: [0.0; 25],
            gain: [1.0; 25],
            bias: [0.0; 12],
            output: [0.0; 12],
            linear: [0.0; 25],
            shift: 0.0,
            input: [[0.0; 12]; 25],
        }));
        let edge = LoadedEdgeTable::builtin();
        let mut meta = m.metadata().unwrap();
        meta.extra.insert(Metadata::RANK_TABLE.into(), rank.to_json_string().unwrap());
        meta.extra.insert(Metadata::EDGE_TABLE.into(), edge.to_json_string().unwrap());
        save_weights(&with_tables, &meta, &m).unwrap();

        let det = Detector::open(&with_tables).unwrap();
        let mut pred =
            Predictor::from_detector(det, PredictConfig { imgsz: 64, ..Default::default() }).unwrap();
        let req = InferenceProfileRequest { warmup: Some(0), repeats: Some(1), ..Default::default() };
        let report =
            profile_predictor_for_api_with_deadline(&mut pred, "m_emb", None, &req, Duration::from_secs(30))
                .unwrap();

        let fast = &report.presets[0].effective;
        let balanced = &report.presets[1].effective;
        let accurate = &report.presets[2].effective;
        assert_eq!(
            (fast.score.as_str(), fast.fusion.as_str(), fast.refine_edges),
            (ScoreRule::None.as_str(), BoxFusion::None.as_str(), false)
        );
        assert!((fast.iou - FAST_IOU).abs() < 1e-6);
        for eff in [balanced, accurate] {
            assert_eq!(
                (eff.score.as_str(), eff.fusion.as_str(), eff.refine_edges),
                (ScoreRule::DflRank.as_str(), BoxFusion::Sebf.as_str(), true)
            );
            assert!((eff.iou - RANK_IOU).abs() < 1e-6);
        }
    }
}
