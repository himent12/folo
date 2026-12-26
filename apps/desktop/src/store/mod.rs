//! Client-side state: backend fetches, model ranking, live run data, and decoded images.

mod images;
mod live;

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use crate::api::*;
use crate::arch::ModelArch;

pub(crate) use images::world_frame_image;
pub use images::{
    ImageCache, ImgKey, ImgKind, ImgSlot, LoadQueue, decode_upright, to_render_image, to_render_image_within,
};
pub use live::{Derived, LogHistory, RunData};

/// Queued image fetch run off the UI thread.
pub type ImageJob = Box<dyn FnOnce(&dyn Backend) -> ApiResult<ImageData> + Send>;

/// Value fetched from the backend.
#[derive(Clone, Debug, Default)]
pub enum Load<T> {
    #[default]
    Idle,
    Loading,
    Ready(T),
    Failed(ApiError),
}

impl<T> Load<T> {
    pub fn ready(&self) -> Option<&T> {
        if let Load::Ready(v) = self { Some(v) } else { None }
    }

    pub fn ready_mut(&mut self) -> Option<&mut T> {
        if let Load::Ready(v) = self { Some(v) } else { None }
    }

    pub fn is_loading(&self) -> bool {
        matches!(self, Load::Idle | Load::Loading)
    }

    pub fn error(&self) -> Option<&ApiError> {
        if let Load::Failed(e) = self { Some(e) } else { None }
    }

    pub fn needs_fetch(&self) -> bool {
        matches!(self, Load::Idle)
    }
}

impl<T> From<ApiResult<T>> for Load<T> {
    fn from(r: ApiResult<T>) -> Self {
        match r {
            Ok(v) => Load::Ready(v),
            Err(e) => Load::Failed(e),
        }
    }
}

/// Order `a` before `b` by higher mAP50-95 (unevaluated last), `-best` before `-last`, then earlier `created`.
pub fn better_model(a: &Model, b: &Model) -> Ordering {
    let score = |m: &Model| m.metrics.as_ref().map_or(-1., |x| x.map50_95);
    let rank = |m: &Model| {
        if m.name.ends_with("-best") {
            0
        } else if m.name.ends_with("-last") {
            2
        } else {
            1
        }
    };
    score(b).total_cmp(&score(a)).then_with(|| rank(a).cmp(&rank(b))).then_with(|| a.created.cmp(&b.created))
}

pub struct Store {
    pub api: Arc<dyn Backend>,
    pub health: Load<Health>,
    pub system: Load<SystemInfo>,
    /// Duration of the last successful system request on this connection.
    pub system_latency: Option<std::time::Duration>,
    pub system_check_requested: bool,
    pub diagnostics_copy_status: Option<&'static str>,
    pub reveal_diagnostics: bool,
    pub capabilities: Option<Capabilities>,
    pub features: Vec<String>,
    pub data_dir: Option<String>,
    pub datasets: Load<Vec<Dataset>>,
    pub dataset: HashMap<String, Load<Dataset>>,
    pub images: HashMap<String, Load<Vec<ImageInfo>>>,
    pub previews: HashMap<String, Load<Vec<ImageInfo>>>,
    pub models: Load<Vec<Model>>,
    pub evals: HashMap<String, Load<Arc<ModelEval>>>,
    pub calibrations: HashMap<String, Load<folo_vision::ThresholdCalibration>>,
    pub issues: HashMap<String, Load<IssueCounts>>,
    pub runs: Load<Vec<Run>>,
    pub run_data: HashMap<String, Load<RunData>>,
    pub samples: HashMap<String, Load<RunSamples>>,
    pub samples_stale: HashSet<String>,
    pub samples_refreshing: HashSet<String>,
    pub samples_refresh_error: HashMap<String, ApiError>,
    pub logs: HashMap<String, Load<LogHistory>>,
    /// Bumped on every log change (length stops changing once the cap is hit).
    pub log_rev: u64,
    pending: HashMap<String, Vec<RunEvent>>,
    resumed: HashSet<String>,
    /// Last live-reported `(steps_per_epoch, epochs)` per run so stale snapshots cannot zero them.
    lengths: HashMap<String, (u64, u32)>,
    pub images_px: ImageCache,
    pub image_queue: LoadQueue<ImageJob>,
    pub gpu_util: VecDeque<f32>,
    pub last_gpu_count: Option<usize>,
    pub run_archs: HashMap<String, ModelArch>,
    pub model_archs: HashMap<String, ModelArch>,
    pub probed_model_archs: HashSet<String>,
    pub probed_run_archs: HashSet<String>,
    pub probing_model_archs: HashSet<String>,
    pub probing_run_archs: HashSet<String>,
    /// Bumped on cache clear so pre-retry probe callbacks are ignored.
    pub arch_probe_gen: u64,
}

impl Store {
    pub fn new(api: Arc<dyn Backend>) -> Self {
        let mut store = Self {
            api,
            health: Load::Idle,
            system: Load::Idle,
            system_latency: None,
            system_check_requested: false,
            diagnostics_copy_status: None,
            reveal_diagnostics: false,
            capabilities: None,
            data_dir: None,
            features: Vec::new(),
            datasets: Load::Idle,
            dataset: Default::default(),
            images: Default::default(),
            previews: Default::default(),
            models: Load::Idle,
            evals: Default::default(),
            calibrations: Default::default(),
            issues: Default::default(),
            runs: Load::Idle,
            run_data: Default::default(),
            samples: Default::default(),
            samples_stale: Default::default(),
            samples_refreshing: Default::default(),
            samples_refresh_error: Default::default(),
            logs: Default::default(),
            log_rev: 0,
            pending: Default::default(),
            resumed: Default::default(),
            lengths: Default::default(),
            images_px: Default::default(),
            image_queue: Default::default(),
            gpu_util: Default::default(),
            last_gpu_count: None,
            run_archs: Default::default(),
            model_archs: Default::default(),
            probed_model_archs: Default::default(),
            probed_run_archs: Default::default(),
            probing_model_archs: Default::default(),
            probing_run_archs: Default::default(),
            arch_probe_gen: 0,
        };
        store.sync_known_archs();
        store
    }

    /// Clears cached/probed canonical architectures when swapping backends or retrying all data.
    pub fn clear_arch_caches(&mut self) {
        self.arch_probe_gen = self.arch_probe_gen.wrapping_add(1);
        self.api.clear_arch_cache();
        self.run_archs.clear();
        self.model_archs.clear();
        self.probed_model_archs.clear();
        self.probed_run_archs.clear();
        self.probing_model_archs.clear();
        self.probing_run_archs.clear();
    }

    fn has_feature(&self, name: &str) -> bool {
        self.features.iter().any(|f| f == name)
    }

    pub fn supports_folo2(&self) -> bool {
        self.has_feature(crate::arch::FEATURE_FOLO2_ARCH)
    }

    pub fn supports_run_cli(&self) -> bool {
        self.has_feature("run_cli")
    }

    /// Server accepts tiled inference and test-time augmentation on both prediction endpoints.
    pub fn supports_predict_options(&self) -> bool {
        const KEY: &str = "predict_options";
        // Health usually resolves ahead of the first hardware probe. Once available,
        // /system is authoritative, including if a new server dropped this feature.
        self.has_feature(KEY)
            || (self.system.ready().is_none()
                && self.health.ready().is_some_and(|h| h.features.iter().any(|f| f == KEY)))
    }

    pub fn supports_threshold_calibration(&self) -> bool {
        self.has_feature(FEATURE_THRESHOLD_CALIBRATION)
    }

    /// Server accepts `preset` / `refine_edges` and returns `effective` settings on `/api/predict` & `/api/val`.
    pub fn supports_inference_presets(&self) -> bool {
        self.has_feature(FEATURE_INFERENCE_PRESETS)
            || (self.system.ready().is_none()
                && self
                    .health
                    .ready()
                    .is_some_and(|h| h.features.iter().any(|f| f == FEATURE_INFERENCE_PRESETS)))
    }

    /// Server exposes `POST /api/models/{id}/profile` for latency-budget preset profiling.
    pub fn supports_inference_profile(&self) -> bool {
        self.has_feature(FEATURE_INFERENCE_PROFILE)
            || (self.system.ready().is_none()
                && self
                    .health
                    .ready()
                    .is_some_and(|h| h.features.iter().any(|f| f == FEATURE_INFERENCE_PROFILE)))
    }

    /// Pull canonical `folo2-*` run/model architectures known to the backend into the store cache.
    pub fn sync_known_archs(&mut self) {
        let (runs, models) = self.api.known_archs();
        for (dst, src) in [(&mut self.run_archs, runs), (&mut self.model_archs, models)] {
            dst.extend(src.into_iter().filter_map(|(id, raw)| Some((id, ModelArch::parse(&raw)?))));
        }
    }

    /// Record a run's canonical architecture (and its linked model's, if known).
    pub fn note_run_arch(&mut self, run_id: &str, arch: ModelArch) {
        self.run_archs.insert(run_id.to_string(), arch);
        if let Some(model_id) = self.run(run_id).and_then(|r| r.model_id.clone())
            && !self.probing_model_archs.contains(&model_id)
            && !self.probed_model_archs.contains(&model_id)
            && !self.model_archs.contains_key(&model_id)
        {
            self.model_archs.insert(model_id, arch);
        }
    }

    /// Record a model's canonical architecture (and its source run's, if known).
    pub fn note_model_arch(&mut self, model_id: &str, arch: ModelArch) {
        self.model_archs.insert(model_id.to_string(), arch);
        if let Some(run_id) = self.model(model_id).and_then(|m| m.run_id.clone()) {
            self.run_archs.insert(run_id, arch);
        }
    }

    /// Canonical architecture for a run (`folo-*` or `folo2-*`).
    pub fn run_arch(&self, r: &Run) -> ModelArch {
        self.run_archs
            .get(&r.id)
            .or_else(|| r.model_id.as_deref().and_then(|id| self.model_archs.get(id)))
            .or_else(|| r.config.weights.as_deref().and_then(|id| self.model_archs.get(id)))
            .copied()
            .unwrap_or_else(|| ModelArch::v1(r.config.arch))
    }

    /// Canonical architecture for a model (`folo-*` or `folo2-*`).
    pub fn model_arch(&self, m: &Model) -> ModelArch {
        self.model_archs
            .get(&m.id)
            .or_else(|| {
                (!self.probed_model_archs.contains(&m.id))
                    .then(|| m.run_id.as_deref().and_then(|id| self.run_archs.get(id)))
                    .flatten()
            })
            .copied()
            .unwrap_or_else(|| ModelArch::v1(m.arch))
    }

    pub fn run(&self, id: &str) -> Option<&Run> {
        self.runs.ready()?.iter().find(|r| r.id == id)
    }

    pub(super) fn run_mut(&mut self, id: &str) -> Option<&mut Run> {
        self.runs.ready_mut()?.iter_mut().find(|r| r.id == id)
    }

    pub fn live_run(&self) -> Option<&Run> {
        self.runs.ready()?.iter().find(|r| r.status == RunStatus::Running)
    }

    pub fn model(&self, id: &str) -> Option<&Model> {
        self.models.ready()?.iter().find(|m| m.id == id)
    }

    /// Dataset id a model was trained on (via its source run).
    pub fn model_dataset(&self, m: &Model) -> Option<&str> {
        m.run_id.as_ref().and_then(|r| self.run(r)).map(|r| r.config.dataset_id.as_str())
    }

    /// Best model among those trained on `dataset` if any, else overall.
    pub fn best_model(&self, dataset: Option<&str>) -> Option<&Model> {
        let models = self.models.ready()?;
        models
            .iter()
            .filter(|m| dataset.is_some_and(|d| self.model_dataset(m) == Some(d)))
            .min_by(|a, b| better_model(a, b))
            .or_else(|| models.iter().min_by(|a, b| better_model(a, b)))
    }

    pub fn dataset_summary(&self, id: &str) -> Option<&Dataset> {
        self.datasets.ready()?.iter().find(|d| d.id == id)
    }

    /// Dataset display name for a run (falls back to recorded name + `"(removed)"` once datasets load).
    pub fn run_dataset_name(&self, r: &Run) -> String {
        if let Some(d) = self.dataset_summary(&r.config.dataset_id) {
            return d.name.clone();
        }
        match (&r.dataset, self.datasets.ready().is_some()) {
            (Some(d), true) => format!("{} (removed)", d.name),
            (Some(d), false) => d.name.clone(),
            (None, true) => "removed dataset".into(),
            (None, false) => r.config.dataset_id.clone(),
        }
    }

    /// Dataset display name by id (falls back to any run's recorded name before raw id).
    pub fn dataset_name(&self, id: &str) -> String {
        if let Some(d) = self.dataset_summary(id) {
            return d.name.clone();
        }
        let run = self.runs.ready().and_then(|runs| {
            let on = || runs.iter().filter(|r| r.config.dataset_id == id);
            on().find(|r| r.dataset.is_some()).or_else(|| on().next())
        });
        run.map_or(id.to_string(), |r| self.run_dataset_name(r))
    }

    /// Whether the dataset lives under `<data_dir>/datasets/` (safe to delete files with `?files=true`).
    pub fn written_by_server(&self, d: &Dataset) -> bool {
        written_by_server(&d.path, self.data_dir.as_deref())
    }

    /// A healthy server may still have lost contact with the worker. Only
    /// ongoing runs have live estimates to withhold while either is silent.
    pub fn run_is_stale(&self, run: &Run) -> bool {
        run.status.is_active()
            && (self.health.error().is_some()
                || run.cloud.as_ref().is_some_and(|cloud| cloud.unanswered_since.is_some()))
    }

    pub fn unreachable(&self) -> bool {
        matches!(&self.health, Load::Failed(e) if e.code == "server_unreachable")
    }

    pub fn bad_address(&self) -> bool {
        matches!(&self.health, Load::Failed(e) if e.is_bad_address())
    }

    /// Update `health` from periodic `/system` refresh results (`err = None` triggers re-check after failure).
    pub fn note_reachability(&mut self, err: Option<&ApiError>) {
        match err {
            Some(e) if e.code == "server_unreachable" || e.code == "unauthorized" => {
                self.health = Load::Failed(e.clone())
            }
            None if matches!(self.health, Load::Failed(_)) => self.health = Load::Idle,
            _ => {}
        }
    }
}

/// True when `path` is inside `<data_dir>/datasets/` (normalizes slashes; case-insensitive on Windows drives).
pub fn written_by_server(path: &str, data_dir: Option<&str>) -> bool {
    let norm = |p: &str| {
        let s = p.replace('\\', "/").trim_end_matches('/').to_string();
        let drive = s.as_bytes().get(1) == Some(&b':') && s.as_bytes()[0].is_ascii_alphabetic();
        if drive { s.to_lowercase() } else { s }
    };
    data_dir.is_some_and(|dir| norm(path).starts_with(&format!("{}/datasets/", norm(dir))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::mock::MockBackend;

    fn mock_store() -> (Arc<MockBackend>, Store) {
        let api = Arc::new(MockBackend::new(4200, true));
        (api.clone(), Store::new(api))
    }

    #[test]
    fn reachability_paths_and_removed_dataset_names() {
        let (api, mut store) = mock_store();
        store.health = api.health().into();
        store.note_reachability(Some(&ApiError::new("server_unreachable", "down")));
        assert!(store.unreachable());
        let mut run = api.runs().unwrap().pop().unwrap();
        for status in [RunStatus::Running, RunStatus::Queued, RunStatus::Completed] {
            run.status = status;
            assert_eq!(store.run_is_stale(&run), status != RunStatus::Completed);
        }
        store.note_reachability(None);
        assert!(store.health.needs_fetch() && !store.unreachable());
        store.health = api.health().into();
        run.status = RunStatus::Running;
        assert!(!store.run_is_stale(&run));
        store.note_reachability(None);
        store.note_reachability(Some(&ApiError::new("http_error", "HTTP 500")));
        assert!(store.health.ready().is_some());
        store.note_reachability(Some(&crate::api::http::needs_token()));
        assert!(matches!(&store.health, Load::Failed(e) if e.code == "unauthorized") && !store.unreachable());

        let dir = Some("D:/folo-ux/data2-v-desktop-e2e");
        for (path, root, want) in [
            ("D:\\folo-ux\\data2-v-desktop-e2e\\datasets\\Été 🎉 shapes", dir, true),
            ("d:/FOLO-UX/data2-v-desktop-e2e/datasets/shapes/", dir, true),
            ("D:/folo-data/finetune/BCCD", dir, false),
            ("D:/folo-ux/data2-v-desktop-e2e/datasets", dir, false),
            ("D:/folo-ux/data2-v-desktop-e2e-old/datasets/x", dir, false),
            ("D:/folo-ux/data2-v-desktop-e2e/datasets/x", None, false),
            ("/Srv/data/datasets/x", Some("/srv/data"), false),
        ] {
            assert_eq!(written_by_server(path, root), want, "{path}");
        }

        let datasets = api.datasets().unwrap();
        let mut runs = api.runs().unwrap();
        let id = runs[0].config.dataset_id.clone();
        let name = datasets.iter().find(|d| d.id == id).unwrap().name.clone();
        for r in runs.iter_mut().filter(|r| r.config.dataset_id == id) {
            r.dataset = Some(RunDataset { name: name.clone(), classes: Vec::new() });
        }
        let mut run = runs[0].clone();
        assert_eq!(store.run_dataset_name(&run), name);
        store.runs = Load::Ready(runs);
        store.datasets = Load::Ready(datasets.clone());
        assert_eq!((store.run_dataset_name(&run), store.dataset_name(&id)), (name.clone(), name.clone()));
        store.datasets = Load::Ready(datasets.into_iter().filter(|d| d.id != id).collect());
        let removed = format!("{name} (removed)");
        assert_eq!((store.run_dataset_name(&run), store.dataset_name(&id)), (removed.clone(), removed));
        assert_eq!(store.dataset_name("ds_none"), "ds_none");
        run.dataset = None;
        assert_eq!(store.run_dataset_name(&run), "removed dataset");
    }

    #[test]
    fn the_best_model_is_the_highest_map_then_best_before_last() {
        let (api, mut store) = mock_store();
        let base = api.models().unwrap()[0].clone();
        let model = |id: &str, name: &str, created: &str, map: Option<f32>| Model {
            id: id.into(),
            name: name.into(),
            created: created.into(),
            run_id: None,
            metrics: map.map(|v| ModelMetrics {
                map50: v,
                map50_95: v,
                precision: 0.,
                recall: 0.,
                best_f1_conf: None,
            }),
            ..base.clone()
        };
        let mut list = [
            model("m_new", "bccd-n-last", "2026-11-10T02:00:00Z", Some(0.)),
            model("m_tie", "bccd-n-best", "2026-11-10T02:00:01Z", Some(0.)),
            model("m_raw", "imported", "2026-11-10T03:00:00Z", None),
            model("m_good", "shapes-n-best", "2026-11-09T01:00:00Z", Some(0.254)),
        ];
        list.sort_by(better_model);
        assert_eq!(list.each_ref().map(|m| m.id.as_str()), ["m_good", "m_tie", "m_new", "m_raw"]);

        let runs = api.runs().unwrap();
        let on_ds = &runs[0];
        let other = runs.iter().find(|r| r.config.dataset_id != on_ds.config.dataset_id).unwrap();
        store.runs = Load::Ready(runs.clone());
        store.models = Load::Ready(vec![
            Model { run_id: Some(other.id.clone()), ..list[0].clone() },
            Model { run_id: Some(on_ds.id.clone()), ..list[1].clone() },
        ]);
        for (ds, want) in
            [(Some(on_ds.config.dataset_id.as_str()), "m_tie"), (None, "m_good"), (Some("ds_none"), "m_good")]
        {
            assert_eq!(store.best_model(ds).map(|m| m.id.as_str()), Some(want));
        }
    }
}
