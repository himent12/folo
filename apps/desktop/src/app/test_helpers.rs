//! Shared headless driving, input, scene-inspection, `FoloApp` accessors, and fixture helpers.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use folo_ui::{
    AppContext, Bounds, Context, Entity, ExternalPaths, FileDropEvent, Focusable, HeadlessApp,
    HeadlessOptions, KeyDownEvent, Keystroke, MonoSprite, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, Pixels, PlatformInput, Primitive, Quad, Render, ScaledPixels, Scene, ScrollDelta,
    ScrollWheelEvent, SharedString, TouchPhase, Window, WindowBounds, WindowHandle, WindowOptions, point, px,
    size,
};

use super::select_driving::{click_n_at, click_option, press};
use super::{DeleteTarget, FoloApp, Route, ServerMode};
use crate::api::mock::{Held, MockBackend};
use crate::api::{
    ApiError, BBox, Backend, BenchEntry, BenchEntryStatus, Dataset, ImageInfo, ImageSize, LabelImage, Model,
    PredictResponse, Run, RunEvent, RunSamples, Sample, ScoredBox, SplitsExt, Subscription, Timing,
};
use crate::input::TextInput;
use crate::screens::playground::{BatchItemResult, BatchItemStatus, PlayBatchItem, PlayBatchSource};
use crate::store::{ImgKey, ImgSlot, Load, RunData};
use crate::theme::{Mode, Theme};

/// Forwards the 19 common [`Backend`] methods to `self.inner` for test stubs.
macro_rules! delegate_backend_core {
    (@f $($fn:ident($($a:ident : $t:ty),*) -> $r:ty;)*) => {
        $(fn $fn(&self $(, $a: $t)*) -> $r { self.inner.$fn($($a),*) })*
    };
    () => {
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
        );
    };
}
pub(crate) use delegate_backend_core;

macro_rules! fwd_fns {
    ($(fn $name:ident $(<$g:ident>)? ($($p:tt)*) $(-> $r:ty)? => $body:expr;)*) => {$(
        pub(crate) fn $name $(<$g>)? ($($p)*) $(-> $r)? { $body }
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
    fn open() -> (HeadlessApp, WindowHandle<FoloApp>) => open_with(mock());
    fn open_with(api: Arc<MockBackend>) -> (HeadlessApp, WindowHandle<FoloApp>) => {
        let h = AppHarness::open_ext(api, 1280., 800., 1.0, Mode::Dark, false, false, false);
        (h.app, h.window)
    };
    fn drive<R>(a: &mut HeadlessApp, w: WindowHandle<FoloApp>, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R => {
        let r = a.update(|cx| w.update(cx, f).expect("the window is open")); a.run_until_idle(); r
    };
    fn win_opts(sz: folo_ui::Size<Pixels>) -> WindowOptions => WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(Bounds::new(point(px(0.), px(0.)), sz))), ..Default::default()
    };
    fn sec(s: u64) -> Duration => Duration::from_secs(s);
    fn json(s: &str) -> serde_json::Value => serde_json::from_str(s).unwrap();
    fn is_ready<T>(m: &HashMap<String, Load<T>>, k: &str) -> bool => m.get(k).is_some_and(|l| l.ready().is_some());
    fn span(vals: impl IntoIterator<Item = f32>) -> (f32, f32) =>
        vals.into_iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    fn sp(v: ScaledPixels) -> f32 => f64::from(v) as f32;
    fn rect_of(b: Bounds<ScaledPixels>) -> (f32, f32, f32, f32) => (sp(b.origin.x), sp(b.origin.y), sp(b.right()), sp(b.bottom()));
    fn sprites_in(s: &Scene, pred: impl Fn(&MonoSprite) -> bool) -> Vec<&MonoSprite> =>
        s.primitives.iter().filter_map(|p| match p { Primitive::MonoSprite(x) if pred(x) => Some(x), _ => None }).collect();
    fn quads_in(s: &Scene, pred: impl Fn(&Quad) -> bool) -> Vec<&Quad> =>
        s.primitives.iter().filter_map(|p| match p { Primitive::Quad(q) if pred(q) => Some(q), _ => None }).collect();
    fn write_png(path: &Path, w: u32, h: u32, rgb: [u8; 3]) =>
        image::RgbaImage::from_pixel(w, h, image::Rgba([rgb[0], rgb[1], rgb[2], 255])).save(path).expect("write test png");
    fn png64(dir: &Path, name: &str, rgb: [u8; 3]) -> PathBuf => { let p = dir.join(name); write_png(&p, 64, 48, rgb); p };
    fn down_err() -> ApiError => ApiError::new("server_unreachable", "Could not reach folo serve at 127.0.0.1:18110");
    fn mk_box(class: u32, x1: f32, y1: f32, x2: f32, y2: f32) -> BBox => BBox { class, x1, y1, x2, y2 };
    fn mk_scored(class: u32, name: &str, score: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> ScoredBox =>
        ScoredBox { class, name: name.into(), score, x1, y1, x2, y2 };
    fn mk_sample(dataset_id: &str, image_id: &str, truth: Vec<BBox>, pred: Vec<ScoredBox>) -> Sample =>
        Sample { dataset_id: dataset_id.into(), image_id: image_id.into(), width: 640, height: 480, truth, pred };
    fn mk_pred(model_id: &str, width: u32, height: u32, boxes: Vec<ScoredBox>) -> PredictResponse => PredictResponse {
        model_id: model_id.into(), image: ImageSize { width, height }, boxes,
        timing: Timing { preprocess_ms: 1.0, inference_ms: 5.0, postprocess_ms: 0.5, total_ms: 6.5 },
        device: "cpu".into(), cold: false,
    };
    fn mk_batch_res(
        model_id: &str, width: u32, height: u32, iou: f32, floor: f32,
        per_class_conf: BTreeMap<u32, f32>, boxes: Vec<ScoredBox>,
    ) -> BatchItemResult => BatchItemResult {
        pred: mk_pred(model_id, width, height, boxes), width, height, model_id: model_id.into(),
        iou_bits: iou.to_bits(), target: None, floor, per_class_conf, content_hash: None,
    };
    fn mk_batch_done(
        model_id: &str, width: u32, height: u32, floor: f32,
        per_class_conf: BTreeMap<u32, f32>, boxes: Vec<ScoredBox>,
    ) -> BatchItemStatus => BatchItemStatus::Done(mk_batch_res(model_id, width, height, 0.7, floor, per_class_conf, boxes));
    fn mk_batch_ds(name: &str, ds: &str, img: &str, status: BatchItemStatus) -> PlayBatchItem => PlayBatchItem {
        name: name.to_string().into(),
        source: PlayBatchSource::Dataset { dataset_id: ds.into(), image_id: img.into() },
        status,
    };
}

pub(crate) fn wait_for_held(
    app: &mut HeadlessApp,
    window: WindowHandle<FoloApp>,
    held: &Held,
    draw: bool,
    label: &str,
) {
    let deadline = Instant::now() + Duration::from_secs(10);
    let (mut first_frame, mut drew_idle) = (draw, false);
    loop {
        if held.is_held() {
            return;
        }
        if draw && (first_frame || app.wants_frame(window.into())) {
            (first_frame, drew_idle) = (false, false);
            app.frame(window.into());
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
            if draw && !drew_idle {
                drew_idle = true;
                app.frame(window.into());
                continue;
            }
            panic!("held request '{label}' was never dispatched (dispatcher is idle)");
        }
        assert!(Instant::now() < deadline, "timed out waiting for held request '{label}'");
    }
}

pub(crate) fn assert_sprites_unclipped<'a>(
    sprites: impl IntoIterator<Item = &'a MonoSprite>,
    max_x: Option<f32>,
    ctx: &str,
) {
    for s in sprites {
        let (_, _, right, _) = rect_of(s.bounds);
        if let Some(w) = max_x {
            assert!(right <= w + 0.5, "{ctx}: escaped {w} px: {:?}", s.bounds);
        }
        assert!(right <= sp(s.clip.right()) + 1.0, "{ctx}: clipped {:?}/{:?}", s.bounds, s.clip);
    }
}

pub(crate) fn open_view<V: Render + 'static>(
    w: f32,
    h: f32,
    bind_input: bool,
    build: impl FnOnce(&mut Window, &mut Context<V>) -> V,
) -> (HeadlessApp, WindowHandle<V>) {
    let sz = size(px(w), px(h));
    let mut app = HeadlessApp::new(HeadlessOptions { size: sz, ..Default::default() });
    let window = app.update(|cx| {
        cx.set_global(Theme::new(Mode::Dark));
        if bind_input {
            crate::input::bind_keys(cx);
        }
        cx.open_window(win_opts(sz), |win, cx| cx.new(|cx| build(win, cx))).expect("open view window")
    });
    (app, window)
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
        fn run_item_mut(&mut self, id: &str) -> &mut Run => self.run_list_mut().iter_mut().find(|r| r.id == id).unwrap();
        fn img_len(&self, id: &str) -> Option<u64> => self.store.images.get(id).and_then(|l| l.ready()).map(|v| v.len() as u64);
        fn ds_total(&self, id: &str) -> Option<u64> => self.store.dataset.get(id).and_then(|l| l.ready()).map(|d| d.splits.total());
        fn label_img(&self, job: &str, id: &str) -> &LabelImage => self.label_imgs(job).iter().find(|i| i.id == id).unwrap();
        fn set_text(&self, input: &Entity<TextInput>, text: impl Into<SharedString>, cx: &mut Context<Self>) => {
            let text = text.into(); input.update(cx, |i, cx| i.set_text(text, cx));
        };
        fn text_of(&self, input: &Entity<TextInput>, cx: &Context<Self>) -> String => input.read(cx).text().to_string();
        fn clear_focus(&self) => self.focus.borrow_mut().clear();
        fn has_toast(&self, title: &str) -> bool => self.toasts.iter().any(|x| x.title.as_ref() == title);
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
        fn open() -> Self => Self::open_ext(mock(), 1280., 800., 1.0, Mode::Dark, false, false, false);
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
        fn drive<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R => drive(&mut self.app, self.window, f);
        fn drive_frame<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R => { let r = self.drive(f); self.frame(); r };
        fn drive_settle<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R => { let r = self.drive(f); self.settle(); r };
        fn update<R>(&mut self, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R =>
            self.app.update(|cx| self.window.update(cx, f).expect("the window is open"));
        fn step_held<R>(&mut self, held: usize, f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R) -> R => {
            let r = self.update(f); self.app.run_until_held(held); r
        };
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
        fn open_palette(&mut self) => self.drive_settle(|t, w, cx| t.open_palette(w, cx));
        fn close_palette(&mut self) => self.drive(|t, w, cx| t.close_palette(w, cx));
        fn open_inspector(&mut self, ds: &str, idx: usize) => {
            let ds = ds.to_string(); self.drive_settle(move |t, w, cx| t.open_inspector(ds, idx, w, cx));
        };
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
                let eid = t.bench_entries_of(bid).iter().find(|e| e.status == BenchEntryStatus::Done).unwrap().id.clone();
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
            let (at, ext) = (point(px(x), px(y)), ExternalPaths::new(paths));
            self.sim(PlatformInput::FileDrop(FileDropEvent::Entered { position: at, paths: ext }));
            self.sim(PlatformInput::FileDrop(FileDropEvent::Submit { position: at }));
        };
        fn hover(&mut self, x: f32, y: f32) => { self.mouse_move(x, y, false); self.frame(); };
        fn drag(&mut self, from: (f32, f32), to: (f32, f32)) => {
            self.mouse_down(from.0, from.1, 1); self.frame(); self.mouse_move(to.0, to.1, true); self.frame();
        };
        fn last_toast_pair(&mut self) -> (String, String) => self.read(|t| {
            let toast = t.toasts.last().expect("a toast");
            (toast.title.to_string(), toast.body.as_ref().map(|b| b.to_string()).unwrap_or_default())
        });
        fn frame(&mut self) => { self.app.frame(self.window.into()); };
        fn resize(&mut self, w: f32, h: f32) => { self.app.resize_window(self.window.into(), size(px(w), px(h))); self.frame(); };
        fn release<T>(&mut self, held: T) => { drop(held); self.app.run_until_idle(); };
        fn release_settle<T>(&mut self, held: T) => { self.release(held); self.settle(); };
        fn settle(&mut self) => for _ in 0..3 { self.app.frame(self.window.into()); self.app.run_until_idle(); };
        fn settle_held(&mut self, held: usize) => for _ in 0..3 { self.app.frame(self.window.into()); self.app.run_until_held(held); };
        fn wait_for_held(&mut self, held: &Held, draw: bool, label: &str) => wait_for_held(&mut self.app, self.window, held, draw, label);
        fn nav(&mut self, route: Route) => self.drive_settle(|t, w, cx| t.navigate(route, w, cx));
        fn focus(&mut self, key: &str) => self.drive_frame(|t, w, cx| { t.focus_key(key, w, cx); cx.notify(); });
        fn activate(&mut self, key: &str) => { self.focus(key); self.press("enter"); };
        fn activate_settle(&mut self, key: &str) => { self.activate(key); self.settle(); };
        fn activate_enter(&mut self, key: &str) => { self.focus(key); self.key_down("enter"); };
        fn is_focused(&mut self, key: &str) -> bool => self.drive(|t, w, _| t.focus.borrow().get(key).is_some_and(|fh| fh.is_focused(w)));
        fn is_mounted(&mut self, key: &str) -> bool => self.drive(|t, w, _| t.focus.borrow().get(key).is_some_and(|fh| w.is_focus_mounted(fh)));
        fn focus_keys(&mut self) -> Vec<String> => self.read(|t| t.focus.borrow().keys().map(|k| k.to_string()).collect());
        fn keys_with(&mut self, prefix: &str) -> Vec<String> => self.focus_keys().into_iter().filter(|k| k.starts_with(prefix)).collect();
        fn assert_keys(&mut self, expected: &[&str]) => {
            let keys = self.focus_keys();
            for k in expected { assert!(keys.iter().any(|x| x == k), "missing focus key {k:?} in {keys:?}"); }
        };
        fn assert_no_keys(&mut self, absent: &[&str]) => {
            let keys = self.focus_keys();
            for k in absent { assert!(!keys.iter().any(|x| x == k), "unexpected focus key {k:?} in {keys:?}"); }
        };
        fn clipboard(&mut self) -> String => self.drive(|_, _, cx| cx.read_from_clipboard().and_then(|c| c.text()).unwrap_or_default());
        fn toast_titles(&mut self) -> Vec<String> => self.read(|t| t.toasts.iter().map(|x| x.title.to_string()).collect());
        fn last_toast(&mut self) -> Option<String> => self.read(|t| t.toasts.last().map(|x| x.title.to_string()));
        fn press(&mut self, key: &str) => press(&mut self.app, self.window, key);
        fn press_settle(&mut self, key: &str) => { self.press(key); self.settle(); };
        fn press_all(&mut self, keys: &[&str]) => keys.iter().for_each(|k| self.press(k));
        fn key_down(&mut self, spec: &str) => {
            self.sim(PlatformInput::KeyDown(KeyDownEvent { keystroke: Keystroke::parse(spec).unwrap(), is_held: false })); self.frame();
        };
        fn key_settle(&mut self, spec: &str) => { self.key_down(spec); self.settle(); };
        fn key_char(&mut self, key: &str, key_char: Option<&str>) => {
            let ks = Keystroke { key: key.into(), key_char: key_char.map(str::to_string), ..Default::default() };
            self.sim(PlatformInput::KeyDown(KeyDownEvent { keystroke: ks, is_held: false })); self.frame();
        };
        fn mouse_down(&mut self, x: f32, y: f32, click_count: usize) => self.sim(PlatformInput::MouseDown(MouseDownEvent {
            button: MouseButton::Left, position: point(px(x), px(y)), click_count, ..Default::default()
        }));
        fn mouse_up(&mut self, x: f32, y: f32, click_count: usize) => self.sim(PlatformInput::MouseUp(MouseUpEvent {
            button: MouseButton::Left, position: point(px(x), px(y)), click_count, ..Default::default()
        }));
        fn mouse_move(&mut self, x: f32, y: f32, pressed: bool) => self.sim(PlatformInput::MouseMove(MouseMoveEvent {
            position: point(px(x), px(y)), pressed_button: pressed.then_some(MouseButton::Left), ..Default::default()
        }));
        fn click_n(&mut self, x: f32, y: f32, click_count: usize) => click_n_at(&mut self.app, self.window, x, y, click_count);
        fn click_option(&mut self, key: &'static str, option: usize) => click_option(&mut self.app, self.window, key, option);
        fn tap(&mut self, x: f32, y: f32) => { self.mouse_down(x, y, 1); self.mouse_up(x, y, 1); self.frame(); };
        fn wheel(&mut self, x: f32, y: f32, dy: f32) => {
            self.app.simulate_input(self.window.into(), PlatformInput::ScrollWheel(ScrollWheelEvent {
                position: point(px(x), px(y)), delta: ScrollDelta::Pixels(point(px(0.), px(dy))),
                touch_phase: TouchPhase::Moved, ..Default::default()
            }));
            self.frame(); self.app.run_until_idle();
        };
        fn advance(&mut self, dur: Duration) => self.app.advance_clock(dur);
        fn advance_idle(&mut self, dur: Duration) => { self.app.advance_clock(dur); self.app.run_until_idle(); };
        fn scene(&mut self) -> &Scene => self.app.scene(self.window.into());
    }
    pub(crate) fn check_eq<T: PartialEq + Debug>(&mut self, f: impl FnOnce(&FoloApp) -> T, want: T) {
        assert_eq!(self.read(f), want);
    }
    fn sim(&mut self, ev: PlatformInput) {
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
            if fonts {
                cx.text_system()
                    .add_fonts(crate::FONTS.iter().map(|f| std::borrow::Cow::Borrowed(*f)).collect())
                    .unwrap();
            }
            cx.set_global(Theme::new(mode));
            if keys {
                super::bind_keys(cx);
                crate::input::bind_keys(cx);
            }
            cx.open_window(win_opts(sz), |win, cx| cx.new(|cx| FoloApp::new(api, true, win, cx)))
                .expect("open window")
        });
        drive(&mut app, window, |this, _, cx| this.ensure_core(cx));
        Self { app, window }
    }
}
