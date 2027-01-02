//! Shared headless driving, input, scene-inspection, `FoloApp` accessors, and fixture helpers.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use folo_ui::{
    AppContext, Bounds, Context, Entity, ExternalPaths, FileDropEvent, Focusable, HeadlessApp,
    HeadlessOptions, KeyDownEvent, Keystroke, MonoSprite, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, Pixels, PlatformInput, Primitive, Quad, Render, ScaledPixels, Scene, ScrollDelta,
    ScrollWheelEvent, SharedString, SpriteKind, TouchPhase, Window, WindowBounds, WindowHandle,
    WindowOptions, point, px, size,
};

use super::{DeleteTarget, FoloApp, Inspector, NewRunForm, Palette, Route, ServerMode};
use crate::api::mock::{Held, MockBackend};
use crate::api::*;
use crate::input::TextInput;
use crate::screens::playground::{BatchItemResult, BatchItemStatus, PlayBatchItem, PlayBatchSource};
use crate::store::{ImgKey, ImgSlot, Load, RunData};
use crate::theme::{Mode, Theme};

/// Deterministic test gate: blocks one backend call until `release` is triggered.
pub(crate) struct CallGate {
    entered: Mutex<Option<mpsc::Sender<()>>>,
    wait: Mutex<mpsc::Receiver<()>>,
}

impl CallGate {
    /// Arm a fresh gate on `slot`, returning `(entered_rx, release_tx)`.
    pub(crate) fn arm(slot: &Mutex<Option<Arc<Self>>>) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (enter_tx, entered) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        *slot.lock().unwrap() =
            Some(Arc::new(Self { entered: Mutex::new(Some(enter_tx)), wait: Mutex::new(wait) }));
        (entered, release)
    }

    /// Start exactly one blocked request. Let the test decide when and how to release it.
    pub(crate) fn hold(
        slot: &Mutex<Option<Arc<Self>>>,
        h: &mut AppHarness,
        request: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>),
    ) -> mpsc::Sender<()> {
        let (entered, release) = Self::arm(slot);
        h.step_cx(1, request);
        entered.recv().expect("gated backend request reached its gate");
        release
    }

    /// Pause the current background request if `slot` holds an armed gate.
    pub(crate) fn pause_slot(slot: &Mutex<Option<Arc<Self>>>) {
        let gate = slot.lock().unwrap().take();
        if let Some(gate) = gate {
            if let Some(tx) = gate.entered.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = gate.wait.lock().unwrap().recv();
        }
    }
}

/// Forward the common backend methods plus optional `@group` bundles and custom overrides.
macro_rules! delegate_backend_core {
    (@f $($fn:ident($($a:ident : $t:ty),*) -> $r:ty;)*) => {
        $(fn $fn(&self $(, $a: $t)*) -> $r { self.inner.$fn($($a),*) })*
    };
    (@g health) => { crate::app::test_helpers::delegate_backend_core!(@f health() -> crate::api::ApiResult<crate::api::Health>;); };
    (@g system) => { crate::app::test_helpers::delegate_backend_core!(@f system() -> crate::api::ApiResult<crate::api::SystemResponse>;); };
    (@g export) => { crate::app::test_helpers::delegate_backend_core!(@f export_model(id: &str, f: &str) -> crate::api::ApiResult<crate::api::ExportResult>;); };
    (@g cloud) => {
        crate::app::test_helpers::delegate_backend_core!(@f
            cloud_providers() -> crate::api::ApiResult<Vec<crate::api::CloudProvider>>;
            cloud_connections() -> crate::api::ApiResult<Vec<crate::api::CloudConnection>>;
            cloud_offers(c: &str, r: bool) -> crate::api::ApiResult<crate::api::CloudOfferList>;
            cloud_instances() -> crate::api::ApiResult<Vec<crate::api::CloudInstance>>;
        );
    };
    (@g bench) => {
        crate::app::test_helpers::delegate_backend_core!(@f
            benches() -> crate::api::ApiResult<Vec<crate::api::Bench>>;
            bench_catalog() -> crate::api::ApiResult<crate::api::BenchCatalog>;
            bench_entries(b: &str) -> crate::api::ApiResult<Vec<crate::api::BenchEntry>>;
            bench_loops(b: &str) -> crate::api::ApiResult<Vec<crate::api::BenchLoop>>;
        );
    };
    (@g rl) => {
        crate::app::test_helpers::delegate_backend_core!(@f
            rl_agents() -> crate::api::ApiResult<Vec<crate::api::LabelAgent>>;
            rl_envs() -> crate::api::ApiResult<Vec<crate::api::RlEnv>>;
            rl_env_preview(id: &str, s: u64) -> crate::api::ApiResult<Vec<u8>>;
            rl_run(id: &str) -> crate::api::ApiResult<crate::api::RlRun>;
            stop_rl_run(id: &str) -> crate::api::ApiResult<crate::api::RlRun>;
            delete_rl_run(id: &str) -> crate::api::ApiResult<()>;
        );
    };
    (@g world) => {
        crate::app::test_helpers::delegate_backend_core!(@f
            world_envs() -> crate::api::ApiResult<crate::api::WorldEnvList>;
            world_datasets() -> crate::api::ApiResult<crate::api::WorldDatasetList>;
            world_create_synthetic_dataset(r: &crate::api::SyntheticWorldDataset) -> crate::api::ApiResult<crate::api::WorldDataset>;
            world_delete_dataset(id: &str) -> crate::api::ApiResult<()>;
            world_episodes(id: &str, s: Option<crate::api::Split>, o: u64, l: u64) -> crate::api::ApiResult<crate::api::WorldEpisodePage>;
            world_episode(id: &str, e: &str) -> crate::api::ApiResult<crate::api::WorldEpisodeDetail>;
            world_stop_run(id: &str) -> crate::api::ApiResult<crate::api::WorldRun>;
            world_delete_run(id: &str) -> crate::api::ApiResult<()>;
            world_eval_model(id: &str, r: &crate::api::WorldEvalRequest) -> crate::api::ApiResult<crate::api::WorldEvalReport>;
            world_export_model(id: &str, r: &crate::api::WorldExportSpec) -> crate::api::ApiResult<crate::api::WorldExportResult>;
            world_step_session(id: &str, r: &crate::api::WorldStepRequest) -> crate::api::ApiResult<crate::api::WorldStepResponse>;
            world_reset_session(id: &str, r: &crate::api::WorldResetRequest) -> crate::api::ApiResult<crate::api::WorldSession>;
        );
    };
    ($(@$grp:ident)* $(fn $extra:ident(&self $(, $arg:ident: $ty:ty)*) -> $ret:ty;)*) => {
        crate::app::test_helpers::delegate_backend_core!(@f
            describe() -> String; now() -> i64;
            datasets() -> crate::api::ApiResult<Vec<crate::api::Dataset>>;
            dataset(id: &str) -> crate::api::ApiResult<crate::api::Dataset>;
            images(id: &str, q: &crate::api::ImageQuery) -> crate::api::ApiResult<crate::api::ImagePage>;
            image(d: &str, i: &str, t: Option<u32>) -> crate::api::ApiResult<crate::api::ImageData>;
            models() -> crate::api::ApiResult<Vec<crate::api::Model>>;
            model_eval(id: &str) -> crate::api::ApiResult<crate::api::ModelEval>;
            runs() -> crate::api::ApiResult<Vec<crate::api::Run>>;
            run(id: &str) -> crate::api::ApiResult<crate::api::Run>;
            create_run(c: crate::api::TrainConfig) -> crate::api::ApiResult<crate::api::Run>;
            stop_run(id: &str) -> crate::api::ApiResult<crate::api::Run>;
            delete_run(id: &str) -> crate::api::ApiResult<()>;
            delete_dataset(id: &str, f: bool) -> crate::api::ApiResult<()>;
            metrics(id: &str) -> crate::api::ApiResult<crate::api::RunMetrics>;
            samples(id: &str, e: Option<u32>) -> crate::api::ApiResult<crate::api::RunSamples>;
            logs(id: &str) -> crate::api::ApiResult<crate::api::RunLogs>;
            events(id: &str) -> crate::api::ApiResult<crate::api::Subscription>;
            predict(req: &crate::api::PredictRequest) -> crate::api::ApiResult<crate::api::PredictResponse>;
            $($extra($($arg: $ty),*) -> $ret;)*
        );
        $(crate::app::test_helpers::delegate_backend_core!(@g $grp);)*
    };
}
pub(crate) use delegate_backend_core;

macro_rules! fwd_fns {
    ($($(#[$m:meta])* fn $name:ident $(<$($lt:lifetime,)? $g:ident $(: $b1:ident $(+ $b2:ident)*)?>)? ($($p:tt)*) $(-> $r:ty)? => $body:expr;)*) => {$(
        $(#[$m])*
        #[track_caller]
        pub(crate) fn $name $(<$($lt,)? $g $(: $b1 $(+ $b2)*)?>)? ($($p)*) $(-> $r)? { $body }
    )*};
}
macro_rules! ready_accessors {
    ($($get:ident, $get_mut:ident => $field:ident : $elem:ty;)*) => {$(
        pub(crate) fn $get(&self) -> &[$elem] { self.store.$field.ready().unwrap() }
        pub(crate) fn $get_mut(&mut self) -> &mut Vec<$elem> { self.store.$field.ready_mut().unwrap() }
    )*};
}
macro_rules! map_accessors {
    ($($get:ident $(, $get_mut:ident)? => $root:ident . $field:ident : $t:ty;)*) => {$(
        pub(crate) fn $get(&self, k: &str) -> &$t { self.$root.$field.get(k).and_then(|l| l.ready()).unwrap() }
        $(pub(crate) fn $get_mut(&mut self, k: &str) -> &mut $t {
            self.$root.$field.get_mut(k).and_then(|l| l.ready_mut()).unwrap()
        })?
    )*};
}

fwd_fns! {
    fn mock() -> Arc<MockBackend> => Arc::new(MockBackend::new(4200, true));
    fn win_opts(sz: folo_ui::Size<Pixels>) -> WindowOptions => WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(Bounds::new(point(px(0.), px(0.)), sz))), ..Default::default()
    };
    fn sec(s: u64) -> Duration => Duration::from_secs(s);
    fn json(s: &str) -> serde_json::Value => serde_json::from_str(s).unwrap();
    fn json_file(path: &Path) -> serde_json::Value => json(&std::fs::read_to_string(path).unwrap());
    fn is_ready<T>(m: &HashMap<String, Load<T>>, k: &str) -> bool => m.get(k).is_some_and(|l| l.ready().is_some());
    fn err_code<T>(l: &Load<T>) -> Option<&str> => l.error().map(|e| e.code.as_str());
    fn map_err<'a, T>(m: &'a HashMap<String, Load<T>>, k: &str) -> Option<&'a str> => m.get(k).and_then(err_code);
    fn span(vals: impl IntoIterator<Item = f32>) -> (f32, f32) =>
        vals.into_iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    fn sp(v: ScaledPixels) -> f32 => f64::from(v) as f32;
    fn rect_of(b: Bounds<ScaledPixels>) -> (f32, f32, f32, f32) => (sp(b.origin.x), sp(b.origin.y), sp(b.right()), sp(b.bottom()));
    fn px_rect(b: Bounds<Pixels>) -> (f32, f32, f32, f32) => (f32::from(b.origin.x), f32::from(b.origin.y), f32::from(b.right()), f32::from(b.bottom()));
    fn sprites_in(s: &Scene, pred: impl Fn(&MonoSprite) -> bool) -> Vec<&MonoSprite> =>
        s.primitives.iter().filter_map(|p| match p { Primitive::MonoSprite(x) if pred(x) => Some(x), _ => None }).collect();
    fn glyphs_in(s: &Scene, pred: impl Fn(&MonoSprite) -> bool) -> Vec<&MonoSprite> =>
        sprites_in(s, |g| g.kind == SpriteKind::Glyph && pred(g));
    fn quads_in(s: &Scene, pred: impl Fn(&Quad) -> bool) -> Vec<&Quad> =>
        s.primitives.iter().filter_map(|p| match p { Primitive::Quad(q) if pred(q) => Some(q), _ => None }).collect();
    fn quad_rects(s: &Scene, pred: impl Fn(&Quad, (f32, f32, f32, f32)) -> bool) -> Vec<(f32, f32, f32, f32)> =>
        s.primitives.iter().filter_map(|p| match p { Primitive::Quad(q) => { let r = rect_of(q.bounds); pred(q, r).then_some(r) }, _ => None }).collect();
    fn sprite_in_rect(s: &Scene, pred: impl Fn(&MonoSprite, (f32, f32, f32, f32)) -> bool) -> Vec<&MonoSprite> =>
        s.primitives.iter().filter_map(|p| match p { Primitive::MonoSprite(x) if pred(x, rect_of(x.bounds)) => Some(x), _ => None }).collect();
    fn assert_ring_unclipped(rings: &[&Quad], exact_all: bool, ctx: &str) -> Bounds<ScaledPixels> => {
        let r = rings.first().unwrap_or_else(|| panic!("missing focus ring: {ctx}")).bounds;
        if exact_all { assert!(rings.iter().all(|q| q.bounds == r), "{ctx}"); }
        assert_eq!(rings.iter().filter(|q| q.bounds == r).fold(rings[0].clip, |u, q| u.union(&q.clip)), r, "{ctx}");
        r
    };
    fn write_png(path: &Path, w: u32, h: u32, rgb: [u8; 3]) =>
        image::RgbaImage::from_pixel(w, h, image::Rgba([rgb[0], rgb[1], rgb[2], 255])).save(path).expect("write test png");
    fn png64(dir: &Path, name: &str, rgb: [u8; 3]) -> PathBuf => { let p = dir.join(name); write_png(&p, 64, 48, rgb); p };
    fn down_err() -> ApiError => ApiError::new("server_unreachable", "Could not reach folo serve at 127.0.0.1:18110");
    fn api_err(code: &str, msg: &str) -> ApiError => ApiError::new(code, msg);
    fn err_load<T>(code: &str, msg: &str) -> Load<T> => Load::Failed(ApiError::new(code, msg));
    fn mk_box(class: u32, x1: f32, y1: f32, x2: f32, y2: f32) -> BBox => BBox { class, x1, y1, x2, y2 };
    fn mk_scored(class: u32, name: &str, score: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> ScoredBox =>
        ScoredBox { class, name: name.into(), score, x1, y1, x2, y2 };
    fn mk_sample(dataset_id: &str, image_id: &str, truth: Vec<BBox>, pred: Vec<ScoredBox>) -> Sample =>
        Sample { dataset_id: dataset_id.into(), image_id: image_id.into(), width: 640, height: 480, truth, pred };
    fn mk_pred(model_id: &str, width: u32, height: u32, boxes: Vec<ScoredBox>) -> PredictResponse => PredictResponse {
        model_id: model_id.into(), image: ImageSize { width, height }, boxes,
        timing: Timing { preprocess_ms: 1.0, inference_ms: 5.0, postprocess_ms: 0.5, total_ms: 6.5 },
        device: "cpu".into(), cold: false, effective: None,
        ..Default::default()
    };
    fn mk_batch_res(
        model_id: &str, width: u32, height: u32, iou: f32, floor: f32, per_class_conf: BTreeMap<u32, f32>,
        boxes: Vec<ScoredBox>,
    ) -> BatchItemResult => BatchItemResult {
        pred: mk_pred(model_id, width, height, boxes), width, height, model_id: model_id.into(),
        iou: crate::screens::playground::PlayIou::new(iou, false), target: None, floor, candidate_cutoff: None, per_class_conf, content_hash: None,
    };
    fn mk_batch_done(
        m: &str, w: u32, h: u32, floor: f32, pcc: BTreeMap<u32, f32>, boxes: Vec<ScoredBox>,
    ) -> BatchItemStatus => BatchItemStatus::Done(Box::new(mk_batch_res(m, w, h, 0.7, floor, pcc, boxes)));
    fn mk_batch_ds(name: &str, ds: &str, img: &str, status: BatchItemStatus) -> PlayBatchItem => PlayBatchItem {
        name: name.to_string().into(), source: PlayBatchSource::Dataset { dataset_id: ds.into(), image_id: img.into() }, status,
    };
}

pub(crate) fn assert_sprites_unclipped<'a>(
    sprites: impl IntoIterator<Item = &'a MonoSprite>,
    max_x: Option<f32>,
    ctx: &str,
) {
    for s in sprites {
        let right = sp(s.bounds.right());
        if let Some(w) = max_x {
            assert!(right <= w + 0.5, "{ctx}: escaped {w} px: {:?}", s.bounds);
        }
        assert!(right <= sp(s.clip.right()) + 1.0, "{ctx}: clipped {:?}/{:?}", s.bounds, s.clip);
    }
}

fn load_fonts(cx: &mut folo_ui::App, fonts: bool) {
    if fonts {
        cx.text_system()
            .add_fonts(crate::FONTS.iter().map(|f| std::borrow::Cow::Borrowed(*f)).collect())
            .unwrap();
    }
}

pub(crate) fn wait_for_held(
    app: &mut HeadlessApp,
    win: WindowHandle<FoloApp>,
    held: &Held,
    draw: bool,
    label: &str,
) {
    let deadline = Instant::now() + sec(10);
    let (mut first, mut drew_idle) = (draw, false);
    while !held.is_held() {
        if draw && (first || app.wants_frame(win.into())) {
            (first, drew_idle) = (false, false);
            app.frame(win.into());
            if held.is_held() {
                return;
            }
        }
        if app.pump_progress(Duration::from_millis(5)) {
            drew_idle = false;
            continue;
        }
        if held.is_held() {
            return;
        }
        if app.dispatcher().is_idle() {
            assert!(draw && !drew_idle, "held request '{label}' was never dispatched (dispatcher is idle)");
            drew_idle = true;
            app.frame(win.into());
        } else {
            assert!(Instant::now() < deadline, "timed out waiting for held request '{label}'");
        }
    }
}

pub(crate) fn open_view_ext<V: Render + 'static>(
    w: f32,
    h: f32,
    scale_factor: f32,
    text: folo_ui::TextBackend,
    bind_input: bool,
    fonts: bool,
    build: impl FnOnce(&mut Window, &mut Context<V>) -> V,
) -> (HeadlessApp, WindowHandle<V>) {
    let sz = size(px(w), px(h));
    let mut app = HeadlessApp::new(HeadlessOptions { size: sz, scale_factor, text });
    let win = app.update(|cx| {
        load_fonts(cx, fonts);
        cx.set_global(Theme::new(Mode::Dark));
        if bind_input {
            crate::input::bind_keys(cx);
        }
        cx.open_window(win_opts(sz), |win, cx| cx.new(|cx| build(win, cx))).expect("open view window")
    });
    (app, win)
}

pub(crate) fn open_view<V: Render + 'static>(
    w: f32,
    h: f32,
    bind_input: bool,
    fonts: bool,
    build: impl FnOnce(&mut Window, &mut Context<V>) -> V,
) -> (HeadlessApp, WindowHandle<V>) {
    open_view_ext(w, h, 1.0, folo_ui::TextBackend::default(), bind_input, fonts, build)
}

impl FoloApp {
    ready_accessors! {
        run_list, run_list_mut => runs: Run;
        model_list, model_list_mut => models: Model;
        ds_list, ds_list_mut => datasets: Dataset;
    }
    map_accessors! {
        ds, ds_mut => store.dataset: Dataset;
        imgs, imgs_mut => store.images: Vec<ImageInfo>;
        run_data_of => store.run_data: RunData;
        samples_of => store.samples: RunSamples;
        label_imgs, label_imgs_mut => label.images: Vec<LabelImage>;
        bench_entries_of, bench_entries_mut => bench.entries: Vec<BenchEntry>;
    }
    fwd_fns! {
        fn insp(&self) -> &Inspector => self.inspector.as_ref().unwrap();
        fn insp_mut(&mut self) -> &mut Inspector => self.inspector.as_mut().unwrap();
        fn insp_id(&self, ds: &str) -> Option<&str> => self.filtered_image(ds, self.insp().index).map(|m| m.id.as_str());
        fn nr(&self) -> &NewRunForm => self.new_run.as_ref().unwrap();
        fn nr_mut(&mut self) -> &mut NewRunForm => self.new_run.as_mut().unwrap();
        fn pal(&self) -> &Palette => self.palette.as_ref().unwrap();
        fn pal_mut(&mut self) -> &mut Palette => self.palette.as_mut().unwrap();
        fn run_of(&self, id: &str) -> &Run => self.store.run(id).unwrap();
        fn has_ds(&self, id: &str) -> bool => self.store.dataset_summary(id).is_some();
        fn has_run(&self, id: &str) -> bool => self.store.run(id).is_some();
        fn has_model(&self, id: &str) -> bool => self.store.model(id).is_some();
        fn model_for_run(&self, id: &str) -> Option<&Model> => self.model_list().iter().find(|m| m.run_id.as_deref() == Some(id));
        fn ds_ready(&self, id: &str) -> bool => is_ready(&self.store.dataset, id);
        fn samples_ready(&self, id: &str) -> bool => is_ready(&self.store.samples, id);
        fn run_data_ready(&self, id: &str) -> bool => is_ready(&self.store.run_data, id);
        fn play_ready(&self) -> bool => self.play_pred.ready().is_some();
        fn play_b_ready(&self) -> bool => self.play_compare.pred_b.ready().is_some();
        fn play_model_is(&self, id: &str) -> bool => self.play_model.as_deref() == Some(id);
        fn page_scroll_y(&self) -> f32 => f32::from(-self.page_scroll.offset().y);
        fn page_max_y(&self) -> f32 => f32::from(self.page_scroll.max_offset().height);
        fn dialog_scroll_y(&self) -> f32 => f32::from(-self.dialog_scroll.offset().y);
        fn label_err(&self) -> Option<&str> => self.label.review_error.as_ref().map(|e| e.code.as_str());
        fn label_sel(&self) -> Option<&str> => self.label.selected_image.as_deref();
        fn bench_done_entry(&self, bid: &str) -> String => self.bench_entries_of(bid).iter().find(|e| e.status == BenchEntryStatus::Done).unwrap().id.clone();
        fn run_item_mut(&mut self, id: &str) -> &mut Run => self.run_list_mut().iter_mut().find(|r| r.id == id).unwrap();
        fn run_id_with(&self, status: RunStatus) -> String => self.run_list().iter().find(|r| r.status == status).unwrap().id.clone();
        fn ds_item_mut(&mut self, id: &str) -> &mut Dataset => self.ds_list_mut().iter_mut().find(|d| d.id == id).unwrap();
        fn model_item_mut(&mut self, id: &str) -> &mut Model => self.model_list_mut().iter_mut().find(|m| m.id == id).unwrap();
        fn label_job_mut(&mut self, id: &str) -> &mut LabelJob => self.label.jobs.ready_mut().unwrap().iter_mut().find(|x| x.id == id).unwrap();
        fn img_len(&self, id: &str) -> Option<u64> => self.store.images.get(id).and_then(|l| l.ready()).map(|v| v.len() as u64);
        fn ds_total(&self, id: &str) -> Option<u64> => self.store.dataset.get(id).and_then(|l| l.ready()).map(|d| d.splits.total());
        fn label_img(&self, job: &str, id: &str) -> &LabelImage => self.label_imgs(job).iter().find(|i| i.id == id).unwrap();
        fn set_text(&self, input: &Entity<TextInput>, text: impl Into<SharedString>, cx: &mut Context<Self>) => {
            let text = text.into(); input.update(cx, |i, cx| i.set_text(text, cx));
        };
        fn text_of(&self, input: &Entity<TextInput>, cx: &Context<Self>) -> String => input.read(cx).text().to_string();
        fn clear_focus(&self) => self.focus.borrow_mut().clear();
        fn has_toast(&self, title: &str) -> bool => self.toasts.iter().any(|x| x.title.as_ref() == title);
        fn toast_count(&self, title: &str) -> usize => self.toasts.iter().filter(|x| x.title.as_ref() == title).count();
        fn set_mock_backend(&mut self, mode: ServerMode, cx: &mut Context<Self>) => self.set_backend(mock(), mode, cx);
        fn add_run_stream(&mut self, id: &str) -> mpsc::Sender<RunEvent> => {
            let (tx, rx) = mpsc::channel(); self.subscriptions.insert(id.into(), Subscription::new(rx).0); tx
        };
        fn slot_state(&self, key: &ImgKey) -> &'static str => match self.store.images_px.get(key) {
            None => "none", Some(ImgSlot::Loading) => "loading", Some(ImgSlot::Ready(_)) => "ready", Some(ImgSlot::Failed) => "failed",
        };
    }
}

pub(crate) struct AppHarness {
    pub app: HeadlessApp,
    pub window: WindowHandle<FoloApp>,
}

impl AppHarness {
    fwd_fns! {
        fn open() -> Self => Self::open_with(mock());
        fn settled() -> Self => { let mut h = Self::open(); h.settle(); h };
        fn settled_at(width: f32, height: f32) -> Self => Self::open_scaled(mock(), width, height, 1.0);
        fn on(route: Route) -> Self => { let mut h = Self::open(); h.nav(route); h };
        fn at_on(w: f32, h: f32, route: Route) -> Self => { let mut s = Self::open_at(w, h); s.nav(route); s };
        fn keys_on(w: f32, h: f32, mode: Mode, route: Route) -> Self => { let mut s = Self::open_keys(w, h, mode); s.nav(route); s };
        fn open_mock() -> (Arc<MockBackend>, Self) => { let api = mock(); (api.clone(), Self::open_with(api)) };
        fn open_big_ds(id: &str, extra_val: usize) -> (Arc<MockBackend>, Self) => {
            let api = Arc::new(MockBackend::new(4200, true).with_more_val_images(id, extra_val));
            (api.clone(), Self::open_with(api))
        };
        fn open_empty() -> Self => Self::open_with(Arc::new(MockBackend::new(4200, true).empty()));
        fn open_at(w: f32, h: f32) -> Self => Self::open_ext(mock(), w, h, 1.0, Mode::Dark, false, false, false);
        fn open_with(api: Arc<MockBackend>) -> Self => Self::open_ext(api, 1280., 800., 1.0, Mode::Dark, false, false, false);
        fn open_scaled(api: Arc<dyn Backend>, w: f32, h: f32, s: f32) -> Self => {
            let mut h = Self::open_ext(api, w, h, s, Mode::Dark, false, false, false); h.settle(); h
        };
        fn open_keys(w: f32, h: f32, mode: Mode) -> Self => Self::open_api_keys(mock(), w, h, mode);
        fn open_api_keys(api: Arc<dyn Backend>, w: f32, h: f32, mode: Mode) -> Self => {
            let mut h = Self::open_ext(api, w, h, 1.0, mode, true, false, false); h.settle(); h
        };
        fn open_icons(api: Arc<MockBackend>, w: f32, h: f32) -> Self => Self::open_ext(api, w, h, 1.0, Mode::Dark, false, true, false);
        fn open_fonts(w: f32, h: f32) -> Self => Self::open_ext(mock(), w, h, 1.0, Mode::Dark, false, false, true);
        fn drive<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R => {
            let r = self.update(f); self.app.run_until_idle(); r
        };
        fn drive_frame<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R => { let r = self.drive(f); self.frame(); r };
        fn drive_settle<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R => { let r = self.drive(f); self.settle(); r };
        fn act<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>) -> R) -> R => self.drive(|t, _, cx| f(t, cx));
        fn act_frame<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>) -> R) -> R => self.drive_frame(|t, _, cx| f(t, cx));
        fn act_settle<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>) -> R) -> R => self.drive_settle(|t, _, cx| f(t, cx));
        fn mutate(&mut self, f: impl FnOnce(&mut FoloApp)) => self.notify(|t, _| f(t));
        fn mutate_frame(&mut self, f: impl FnOnce(&mut FoloApp)) => self.notify_frame(|t, _| f(t));
        fn mutate_settle(&mut self, f: impl FnOnce(&mut FoloApp)) => self.notify_settle(|t, _| f(t));
        fn update<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R =>
            self.app.update(|cx| self.window.update(cx, f).expect("the window is open"));
        fn upd<R>(&mut self, f: impl FnOnce(&mut FoloApp) -> R) -> R => self.update(|t, _, _| f(t));
        fn upd_cx<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>) -> R) -> R => self.update(|t, _, cx| f(t, cx));
        fn step_held<R>(&mut self, held: usize, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R => {
            let r = self.update(f); self.app.run_until_held(held); r
        };
        fn step_read<R>(&mut self, held: usize, f: impl FnOnce(&mut FoloApp) -> R) -> R => self.step_held(held, |t, _, _| f(t));
        fn step_cx<R>(&mut self, held: usize, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>) -> R) -> R => self.step_held(held, |t, _, cx| f(t, cx));
        fn theme<R>(&mut self, f: impl FnOnce(Theme) -> R) -> R => self.drive(|_, _, cx| f(crate::theme::theme(cx)));
        fn hold_step(&mut self, api: &MockBackend, what: &'static str, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>)) -> Held => {
            let held = api.hold(what); self.step_held(1, f); held.wait_held(); held
        };
        fn hold_two(&mut self, api: &MockBackend, what: &'static str, draw: bool, trigger: impl FnOnce(&mut Self), tag: &str) -> Held => {
            let (p0, p1) = (api.hold(what), api.hold(what));
            trigger(self);
            self.wait_for_held(&p0, draw, &format!("{tag} p0"));
            drop(p0);
            self.wait_for_held(&p1, draw, &format!("{tag} p1"));
            p1
        };
        fn read<R>(&mut self, f: impl FnOnce(&FoloApp) -> R) -> R => self.drive(|t, _, _| f(t));
        fn check(&mut self, pred: impl FnOnce(&FoloApp) -> bool) => assert!(self.read(pred));
        fn notify(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>)) => self.drive(|t, _, cx| { f(t, cx); cx.notify(); });
        fn notify_frame(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>)) => { self.notify(f); self.frame(); };
        fn notify_settle(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>)) => { self.notify(f); self.settle(); };
        fn clear_notify_settle(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>)) => self.notify_settle(|t, cx| { t.clear_focus(); f(t, cx); });
        fn set_input(&mut self, which: impl FnOnce(&FoloApp) -> Entity<TextInput>, text: &str) => {
            let text = text.to_string(); self.drive(move |t, _, cx| which(t).update(cx, |i, cx| i.set_text(text, cx)));
        };
        fn text_of(&mut self, which: impl FnOnce(&FoloApp) -> Entity<TextInput>) -> String => self.drive(|t, _, cx| which(t).read(cx).text().to_string());
        fn is_input_focused(&mut self, which: impl FnOnce(&FoloApp) -> Entity<TextInput>) -> bool =>
            self.drive(|t, w, cx| which(t).read(cx).focus_handle(cx).is_focused(w));
        fn delete_run(&mut self, id: &str) => {
            let id = id.to_string(); self.drive(move |t, w, cx| { t.ask_delete(DeleteTarget::Run(id), w, cx); t.delete_confirmed(cx); });
        };
        fn delete_dataset(&mut self, id: &str) => {
            let id = id.to_string(); self.drive(move |t, w, cx| { t.ask_delete(DeleteTarget::Dataset(id), w, cx); t.delete_confirmed(cx); });
        };
        fn open_new_run(&mut self, ds: Option<&str>) => {
            let ds = ds.map(str::to_string); self.drive_frame(move |t, w, cx| t.open_new_run(ds.as_deref(), w, cx));
        };
        fn back(&mut self) => self.drive(|t, w, cx| t.back(w, cx));
        fn dismiss(&mut self) => self.drive(|t, w, cx| t.dismiss(w, cx));
        fn refresh_lists(&mut self) => self.drive(|t, _, cx| t.refresh_lists(cx));
        fn ensure_core(&mut self) => self.drive(|t, _, cx| t.ensure_core(cx));
        fn ensure_ds(&mut self, id: &str) => { let id = id.to_string(); self.act(move |t, cx| t.ensure_dataset(&id, cx)); };
        fn reconnected(&mut self) => self.act(|t, cx| t.reconnected(cx));
        fn retry_all(&mut self) => self.act_settle(|t, cx| t.retry_all(cx));
        fn set_play_compare(&mut self, on: bool) => self.act_settle(move |t, cx| t.set_play_compare(on, cx));
        fn pick_play_model(&mut self, id: &str) => { let id = id.to_string(); self.act_settle(move |t, cx| t.pick_play_model(id, cx)); };
        fn select_batch(&mut self, i: usize) => self.act_settle(move |t, cx| t.select_play_batch_item(i, cx));
        fn load_demo_batch(&mut self) => self.drive_settle(|t, w, cx| t.load_play_demo_batch(w, cx));
        fn qa_filter(&mut self, f: crate::screens::playground::BatchQaFilter) => self.act_settle(move |t, cx| t.set_play_batch_qa_filter(f, cx));
        fn set_ds_tab(&mut self, tab: super::DsTab) => self.mutate_settle(move |t| t.ds_tab = tab);
        fn open_synth(&mut self) => self.drive_frame(|t, w, cx| t.open_synth(w, cx));
        fn submit_new_run(&mut self) => self.drive_settle(|t, w, cx| t.submit_new_run(w, cx));
        fn assert_route(&mut self, r: Route) => self.check_eq(|t| t.route.clone(), r);
        fn assert_menu(&mut self, m: Option<&'static str>) => self.check_eq(|t| t.menu_open, m);
        fn assert_toasts(&mut self, want: &[&str]) => assert_eq!(self.toast_titles(), want);
        fn open_palette(&mut self) => self.drive_settle(|t, w, cx| t.open_palette(w, cx));
        fn close_palette(&mut self) => self.drive(|t, w, cx| t.close_palette(w, cx));
        fn open_inspector(&mut self, ds: &str, idx: usize) => {
            let ds = ds.to_string(); self.drive_settle(move |t, w, cx| t.open_inspector(ds, idx, w, cx));
        };
        fn open_sample(&mut self, ds: &str, img: &str, run: &str) => {
            let (d, i, r) = (ds.to_string(), img.to_string(), run.to_string());
            self.drive_settle(move |t, w, cx| t.open_sample(d, i, r, w, cx));
        };
        fn assert_insp(&mut self, ds: &str, want: &str) => self.read(|t| assert!(t.insp().want.is_none() && t.insp_id(ds) == Some(want)));
        fn close_inspector(&mut self) => self.drive_settle(|t, w, cx| t.close_inspector(w, cx));
        fn scroll_page_to_bottom(&mut self) -> f32 => self.drive_frame(|t, _, cx| {
            let max_y = t.page_scroll.max_offset().height;
            t.page_scroll.set_offset(point(px(0.), -max_y)); cx.notify(); f32::from(-max_y)
        });
        fn first_ds(&mut self) -> String => self.read(|t| t.ds_list()[0].id.clone());
        fn first_run(&mut self) -> String => self.read(|t| t.run_list()[0].id.clone());
        fn first_model(&mut self) -> String => self.read(|t| t.model_list()[0].id.clone());
        fn other_model(&mut self, other: &str) -> String =>
            self.read(|t| t.model_list().iter().find(|m| m.id != other).unwrap().id.clone());
        fn stage_play(&mut self, model: &str, ds: &str, img: &str) => {
            let (m, d, i) = (model.to_string(), ds.to_string(), img.to_string());
            self.drive_settle(move |t, w, cx| { t.navigate(Route::Playground, w, cx); t.play_model = Some(m); t.play_dataset_image(&d, &i, cx); });
        };
        fn stage_play_image(&mut self) -> (String, String) => {
            let ids = self.drive(|t, w, cx| {
                t.navigate(Route::Playground, w, cx);
                t.play_dataset_image("ds_3b91", "img_03417", cx);
                let cur = t.play_model.clone().expect("best model picked");
                let other = t.model_list().iter().find(|m| m.id != cur).unwrap().id.clone();
                (cur, other)
            });
            self.check(|t| t.play_pred.ready().is_some()); ids
        };
        fn open_done_bench_entry(&mut self, bid: &str) -> String => {
            self.nav(Route::Bench(bid.into()));
            self.drive_settle(|t, w, cx| {
                let eid = t.bench_done_entry(bid);
                t.navigate(Route::BenchEntry(bid.into(), eid.clone()), w, cx); eid
            })
        };
        fn answer_prompts(&mut self, paths: Option<Vec<PathBuf>>) => self.app.platform().answer_prompts(paths);
        fn pick_paths(&mut self, paths: Vec<PathBuf>) => {
            self.answer_prompts(Some(paths)); self.drive_settle(|t, w, cx| t.pick_image(w, cx)); self.answer_prompts(None);
        };
        fn pick_folder(&mut self, dir: &Path) => {
            self.answer_prompts(Some(vec![dir.to_path_buf()])); self.drive_settle(|t, w, cx| t.pick_play_folder(w, cx)); self.answer_prompts(None);
        };
        fn save_prompt(&mut self, path: &Path, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>)) => {
            self.answer_prompts(Some(vec![path.to_path_buf()])); self.drive_settle(|t, _, cx| f(t, cx)); self.answer_prompts(None);
        };
        fn drop_files(&mut self, paths: Vec<PathBuf>, x: f32, y: f32) => {
            let at = point(px(x), px(y));
            self.sim(PlatformInput::FileDrop(FileDropEvent::Entered { position: at, paths: ExternalPaths::new(paths) }));
            self.sim(PlatformInput::FileDrop(FileDropEvent::Submit { position: at }));
        };
        fn hover(&mut self, x: f32, y: f32) => { self.mouse_move(x, y, false); self.frame(); };
        fn drag(&mut self, from: (f32, f32), to: (f32, f32)) => {
            self.mouse_down(from.0, from.1, 1); self.frame(); self.mouse_move(to.0, to.1, true); self.frame();
        };
        fn last_toast_pair(&mut self) -> (String, String) => self.read(|t| {
            let x = t.toasts.last().expect("a toast");
            (x.title.to_string(), x.body.as_ref().map(|b| b.to_string()).unwrap_or_default())
        });
        fn frame(&mut self) => { self.app.frame(self.window.into()); };
        fn resize(&mut self, w: f32, h: f32) => { self.app.resize_window(self.window.into(), size(px(w), px(h))); self.frame(); };
        fn release<T>(&mut self, held: T) => { drop(held); self.app.run_until_idle(); };
        fn release_settle<T>(&mut self, held: T) => { self.release(held); self.settle(); };
        fn release_tx(&mut self, tx: mpsc::Sender<()>) => { tx.send(()).expect("gated call still waiting"); self.settle(); };
        fn settle(&mut self) => self.settle_frames(3);
        fn settle_held(&mut self, held: usize) => for _ in 0..3 { self.app.frame(self.window.into()); self.app.run_until_held(held); };
        fn wait_for_held(&mut self, held: &Held, draw: bool, label: &str) => wait_for_held(&mut self.app, self.window, held, draw, label);
        fn nav(&mut self, route: Route) => self.drive_settle(|t, w, cx| t.navigate(route, w, cx));
        fn focus(&mut self, key: &str) => self.drive_frame(|t, w, cx| { t.focus_key(key, w, cx); cx.notify(); });
        fn activate(&mut self, key: &str) => { self.focus(key); self.press("enter"); };
        fn activate_settle(&mut self, key: &str) => { self.activate(key); self.settle(); };
        fn activate_enter(&mut self, key: &str) => { self.focus(key); self.key_down("enter"); };
        fn is_focused(&mut self, key: &str) -> bool => self.drive(|t, w, _| t.focus.borrow().get(key).is_some_and(|fh| fh.is_focused(w)));
        fn assert_focused(&mut self, key: &str) => assert!(self.is_focused(key), "expected focus on {key:?}");
        fn is_mounted(&mut self, key: &str) -> bool => self.drive(|t, w, _| t.focus.borrow().get(key).is_some_and(|fh| w.is_focus_mounted(fh)));
        fn assert_mounted(&mut self, keys: &[&str]) => for k in keys { assert!(self.is_mounted(k), "expected mounted {k:?}"); };
        fn assert_unmounted(&mut self, keys: &[&str]) => for k in keys { assert!(!self.is_mounted(k), "unexpected mounted {k:?}"); };
        fn focus_keys(&mut self) -> Vec<String> => self.read(|t| t.focus.borrow().keys().map(|k| k.to_string()).collect());
        fn keys_with(&mut self, prefix: &str) -> Vec<String> => self.focus_keys().into_iter().filter(|k| k.starts_with(prefix)).collect();
        fn assert_keys(&mut self, expected: &[&str]) => {
            let ks = self.focus_keys(); for k in expected { assert!(ks.iter().any(|x| x == k), "missing {k:?} in {ks:?}"); }
        };
        fn assert_no_keys(&mut self, absent: &[&str]) => {
            let ks = self.focus_keys(); for k in absent { assert!(!ks.iter().any(|x| x == k), "unexpected {k:?} in {ks:?}"); }
        };
        fn clipboard(&mut self) -> String => self.drive(|_, _, cx| cx.read_from_clipboard().and_then(|c| c.text()).unwrap_or_default());
        fn toast_titles(&mut self) -> Vec<String> => self.read(|t| t.toasts.iter().map(|x| x.title.to_string()).collect());
        fn last_toast(&mut self) -> Option<String> => self.read(|t| t.toasts.last().map(|x| x.title.to_string()));
        fn assert_last_toast(&mut self, title: &str) => assert_eq!(self.last_toast().as_deref(), Some(title));
        fn press_settle(&mut self, key: &str) => { self.press(key); self.settle(); };
        fn press_all(&mut self, keys: &[&str]) => keys.iter().for_each(|k| self.press(k));
        fn key_down(&mut self, spec: &str) => {
            self.sim(PlatformInput::KeyDown(KeyDownEvent { keystroke: Keystroke::parse(spec).unwrap(), is_held: false })); self.frame();
        };
        fn repeat_key(&mut self, key: &str) => {
            self.app.simulate_input(self.window.into(), PlatformInput::KeyDown(KeyDownEvent { keystroke: Keystroke::parse(key).unwrap(), is_held: true }));
            self.settle();
        };
        fn key_char(&mut self, key: &str, key_char: Option<&str>) => {
            let ks = Keystroke { key: key.into(), key_char: key_char.map(str::to_string), ..Default::default() };
            self.sim(PlatformInput::KeyDown(KeyDownEvent { keystroke: ks, is_held: false })); self.frame();
        };
        fn mouse_down(&mut self, x: f32, y: f32, click_count: usize) => self.sim(PlatformInput::MouseDown(MouseDownEvent { button: MouseButton::Left, position: point(px(x), px(y)), click_count, ..Default::default() }));
        fn mouse_up(&mut self, x: f32, y: f32, click_count: usize) => self.sim(PlatformInput::MouseUp(MouseUpEvent { button: MouseButton::Left, position: point(px(x), px(y)), click_count, ..Default::default() }));
        fn mouse_move(&mut self, x: f32, y: f32, pressed: bool) => self.sim(PlatformInput::MouseMove(MouseMoveEvent { position: point(px(x), px(y)), pressed_button: pressed.then_some(MouseButton::Left), ..Default::default() }));
        fn tap(&mut self, x: f32, y: f32) => { self.mouse_down(x, y, 1); self.mouse_up(x, y, 1); self.frame(); };
        fn wheel(&mut self, x: f32, y: f32, dy: f32) => {
            self.app.simulate_input(self.window.into(), PlatformInput::ScrollWheel(ScrollWheelEvent {
                position: point(px(x), px(y)), delta: ScrollDelta::Pixels(point(px(0.), px(dy))), touch_phase: TouchPhase::Moved, ..Default::default()
            }));
            self.frame(); self.app.run_until_idle();
        };
        fn wheel_n(&mut self, x: f32, y: f32, dy: f32, n: usize) => for _ in 0..n { self.wheel(x, y, dy); };
        fn wheel_settle(&mut self, x: f32, y: f32, dy: f32) => { self.wheel(x, y, dy); self.settle(); };
        fn check_press<T: PartialEq + Debug>(&mut self, steps: &[(&str, T)], read: impl Fn(&FoloApp) -> T) =>
            for (k, want) in steps { self.press(k); assert_eq!(self.read(&read), *want, "after key {k}"); };
        fn check_keys_noop<T: PartialEq + Debug>(&mut self, keys: &[&str], read: impl Fn(&FoloApp) -> T) => {
            let before = self.read(&read);
            for k in keys { self.key_down(k); self.settle(); }
            assert_eq!(self.read(&read), before);
        };
        fn advance(&mut self, dur: Duration) => self.app.advance_clock(dur);
        fn advance_idle(&mut self, dur: Duration) => { self.app.advance_clock(dur); self.app.run_until_idle(); };
        fn scene(&mut self) -> &Scene => self.app.scene(self.window.into());
        fn assert_unclipped(&mut self, max_x: f32, ctx: &str) => assert_sprites_unclipped(sprites_in(self.scene(), |_| true), Some(max_x), ctx);
        fn assert_no_quad_overflow(&mut self, max_x: f32, ctx: &str) => assert!(quads_in(self.scene(), |_| true).iter().all(|q| sp(q.bounds.right()) <= max_x + 2.0), "{ctx}");
        fn assert_focus_ring_in(&mut self, max_w: f32, max_h: f32, min_w: f32, ctx: &str) -> Bounds<ScaledPixels> => {
            let foc = self.theme(|t| t.focus);
            let rings = quads_in(self.scene(), |q| q.border_color == foc && sp(q.border_widths.top) >= 2. && sp(q.bounds.size.width) > min_w);
            let r = assert_ring_unclipped(&rings, false, ctx);
            assert!(sp(r.right()) <= max_w + 1.0 && sp(r.bottom()) <= max_h + 1.0, "{ctx}: {r:?}");
            r
        };
        fn refresh_with_mock(&mut self, f: impl FnOnce(MockBackend) -> MockBackend) => {
            let api = Arc::new(f(MockBackend::new(4200, true)));
            self.mutate(move |t| t.store.api = api);
            self.refresh_lists();
            self.settle();
        };
        fn check_eq<T: PartialEq + Debug>(&mut self, f: impl FnOnce(&FoloApp) -> T, want: T) => assert_eq!(self.read(f), want);
        /// Run an opt-in live check with bundled icons and text so its screenshots match the app.
        fn open_live(api: Arc<dyn Backend>, w: f32, h: f32, mode: Mode) -> Self => {
            let mut h = Self::open_ext(api, w, h, 1.0, mode, true, true, true);
            h.mutate_settle(|app| app.server_mode = super::ServerMode::Local);
            h
        };
        /// Optional output directory for manual acceptance checks against disposable servers.
        fn capture_live(&mut self, scene: &str) => if let Some(dir) = std::env::var_os("FOLO_DESKTOP_QA_DIR") {
            let frame = self.app.frame(self.window.into());
            folo_ui::raster::debug::write_png(frame, PathBuf::from(dir).join(format!("{scene}.png"))).expect("write live acceptance capture");
        };
        /// Draw each requested frame before draining its queued work.
        fn settle_frames(&mut self, frames: usize) => for _ in 0..frames { self.frame(); self.app.run_until_idle(); };
    }

    pub(super) fn sim(&mut self, ev: PlatformInput) {
        self.app.simulate_input(self.window.into(), ev);
        self.app.run_until_idle();
    }
    #[allow(clippy::too_many_arguments)]
    fn open_ext(
        api: Arc<dyn Backend>,
        w: f32,
        h: f32,
        s: f32,
        mode: Mode,
        keys: bool,
        assets: bool,
        fonts: bool,
    ) -> Self {
        let sz = size(px(w), px(h));
        let opts = HeadlessOptions { size: sz, scale_factor: s, ..Default::default() };
        let mut app =
            if assets { HeadlessApp::new(opts).with_assets(crate::Assets) } else { HeadlessApp::new(opts) };
        let window = app.update(|cx| {
            load_fonts(cx, fonts);
            cx.set_global(Theme::new(mode));
            if keys {
                super::bind_keys(cx);
                crate::input::bind_keys(cx);
            }
            cx.open_window(win_opts(sz), |win, cx| cx.new(|cx| FoloApp::new(api, true, win, cx)))
                .expect("open window")
        });
        let mut harness = Self { app, window };
        harness.ensure_core();
        harness
    }
}
