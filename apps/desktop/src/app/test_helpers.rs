//! Shared headless driving, input, scene-inspection, and fixture helpers for `app/*_tests.rs`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use folo_ui::{
    AppContext, Bounds, Context, Entity, ExternalPaths, FileDropEvent, HeadlessApp, HeadlessOptions,
    KeyDownEvent, Keystroke, MonoSprite, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    PlatformInput, Primitive, Quad, Render, ScaledPixels, Scene, ScrollDelta, ScrollWheelEvent, TouchPhase,
    Window, WindowBounds, WindowHandle, WindowOptions, point, px, size,
};

use super::select_driving::{click_n_at, click_option, press};
use super::{DeleteTarget, FoloApp, Route};
use crate::api::mock::{Held, MockBackend};
use crate::api::{
    ApiError, BBox, Backend, BenchEntryStatus, ImageSize, PredictResponse, Sample, ScoredBox, Timing,
};
use crate::input::TextInput;
use crate::screens::playground::{BatchItemResult, BatchItemStatus, PlayBatchItem, PlayBatchSource};
use crate::theme::{Mode, Theme};

/// The app on the demo data (frozen: no live clock), its lists loaded.
pub(crate) fn open() -> (HeadlessApp, WindowHandle<FoloApp>) {
    open_with(Arc::new(MockBackend::new(4200, true)))
}
/// [`open`] on a demo backend the test keeps a hand on.
pub(crate) fn open_with(api: Arc<MockBackend>) -> (HeadlessApp, WindowHandle<FoloApp>) {
    let h = AppHarness::open_ext(api, 1280., 800., 1.0, Mode::Dark, false, false);
    (h.app, h.window)
}
/// Runs `f` on the app, then lets every fetch it started answer.
pub(crate) fn drive<R>(
    app: &mut HeadlessApp,
    window: WindowHandle<FoloApp>,
    f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R,
) -> R {
    let r = app.update(|cx| window.update(cx, f).expect("the window is open"));
    app.run_until_idle();
    r
}
/// Pumps foreground work (and draws frames when `draw` is true) until `held` reaches its hold point.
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

/// Headless `FoloApp` test driver pairing a `HeadlessApp` with its `WindowHandle`.
pub(crate) struct AppHarness {
    pub app: HeadlessApp,
    pub window: WindowHandle<FoloApp>,
}

impl AppHarness {
    /// Opens the frozen demo app at 1280×800 dark mode with core lists loaded.
    pub(crate) fn open() -> Self {
        Self::open_ext(Arc::new(MockBackend::new(4200, true)), 1280., 800., 1.0, Mode::Dark, false, false)
    }
    /// Opens the frozen demo app with an empty server (no datasets, runs, or models).
    pub(crate) fn open_empty() -> Self {
        Self::open_with(Arc::new(MockBackend::new(4200, true).empty()))
    }
    /// Opens the frozen demo app at `(w, h)` dark mode with core lists loaded.
    pub(crate) fn open_at(w: f32, h: f32) -> Self {
        Self::open_ext(Arc::new(MockBackend::new(4200, true)), w, h, 1.0, Mode::Dark, false, false)
    }
    /// Opens the app over a caller-held [`MockBackend`] at 1280×800 dark mode.
    pub(crate) fn open_with(api: Arc<MockBackend>) -> Self {
        Self::open_ext(api, 1280., 800., 1.0, Mode::Dark, false, false)
    }
    /// Opens the app over any [`Backend`] at `(w, h)` and `scale_factor`, settled.
    pub(crate) fn open_scaled(api: Arc<dyn Backend>, w: f32, h: f32, scale_factor: f32) -> Self {
        let mut h = Self::open_ext(api, w, h, scale_factor, Mode::Dark, false, false);
        h.settle();
        h
    }
    /// Opens the frozen demo app at `(w, h)` in `mode` with app & text-input keybindings bound.
    pub(crate) fn open_keys(w: f32, h: f32, mode: Mode) -> Self {
        Self::open_api_keys(Arc::new(MockBackend::new(4200, true)), w, h, mode)
    }
    /// Opens the app over `api` at `(w, h)` in `mode` with keybindings bound, settled.
    pub(crate) fn open_api_keys(api: Arc<dyn Backend>, w: f32, h: f32, mode: Mode) -> Self {
        let mut h = Self::open_ext(api, w, h, 1.0, mode, true, false);
        h.settle();
        h
    }
    /// Opens the app with bundled SVG icons enabled at `(w, h)` dark mode.
    pub(crate) fn open_icons(api: Arc<MockBackend>, w: f32, h: f32) -> Self {
        Self::open_ext(api, w, h, 1.0, Mode::Dark, false, true)
    }
    fn open_ext(
        api: Arc<dyn Backend>,
        w: f32,
        h: f32,
        scale_factor: f32,
        mode: Mode,
        keys: bool,
        assets: bool,
    ) -> Self {
        let sz = size(px(w), px(h));
        let opts = HeadlessOptions { size: sz, scale_factor, ..Default::default() };
        let mut app =
            if assets { HeadlessApp::new(opts).with_assets(crate::Assets) } else { HeadlessApp::new(opts) };
        let window = app.update(|cx| {
            cx.set_global(Theme::new(mode));
            if keys {
                super::bind_keys(cx);
                crate::input::bind_keys(cx);
            }
            let bounds = Bounds::new(point(px(0.), px(0.)), sz);
            let wo =
                WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() };
            cx.open_window(wo, |win, cx| cx.new(|cx| FoloApp::new(api, true, win, cx))).expect("open window")
        });
        drive(&mut app, window, |this, _, cx| this.ensure_core(cx));
        Self { app, window }
    }

    /// Runs `f` on the app and pumps the executor until idle.
    pub(crate) fn drive<R>(
        &mut self,
        f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R,
    ) -> R {
        drive(&mut self.app, self.window, f)
    }
    /// Runs `f` on the app, pumps idle, and draws one frame.
    pub(crate) fn drive_frame<R>(
        &mut self,
        f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R,
    ) -> R {
        let r = self.drive(f);
        self.frame();
        r
    }
    /// Runs `f` on the app, pumps idle, and settles frames/fetches.
    pub(crate) fn drive_settle<R>(
        &mut self,
        f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R,
    ) -> R {
        let r = self.drive(f);
        self.settle();
        r
    }
    /// Runs `f` on the app without pumping background work (safe while requests are held).
    pub(crate) fn update<R>(
        &mut self,
        f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R,
    ) -> R {
        self.app.update(|cx| self.window.update(cx, f).expect("the window is open"))
    }
    /// Runs `f` and pumps background work until at most `held` tasks remain held.
    pub(crate) fn step_held<R>(
        &mut self,
        held: usize,
        f: impl FnOnce(&mut FoloApp, &mut Window, &mut Context<FoloApp>) -> R,
    ) -> R {
        let r = self.update(f);
        self.app.run_until_held(held);
        r
    }
    /// Reads immutable app state after pumping idle.
    pub(crate) fn read<R>(&mut self, f: impl FnOnce(&FoloApp) -> R) -> R {
        self.drive(|this, _, _| f(this))
    }
    /// Mutates app state and marks the root view dirty (`cx.notify()`).
    pub(crate) fn notify(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>)) {
        self.drive(|this, _, cx| {
            f(this, cx);
            cx.notify();
        });
    }
    /// Mutates app state, marks dirty, and draws one frame.
    pub(crate) fn notify_frame(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>)) {
        self.notify(f);
        self.frame();
    }
    /// Mutates app state, marks dirty, and settles frames/fetches.
    pub(crate) fn notify_settle(&mut self, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>)) {
        self.notify(f);
        self.settle();
    }
    /// Sets text on a `TextInput` entity obtained from `which`.
    pub(crate) fn set_input(&mut self, which: impl FnOnce(&FoloApp) -> Entity<TextInput>, text: &str) {
        let text = text.to_string();
        self.drive(move |t, _, cx| which(t).update(cx, |i, cx| i.set_text(text, cx)));
    }
    /// Asks and confirms deletion of run `id`.
    pub(crate) fn delete_run(&mut self, id: &str) {
        let id = id.to_string();
        self.drive(move |t, w, cx| {
            t.ask_delete(DeleteTarget::Run(id), w, cx);
            t.delete_confirmed(cx);
        });
    }
    /// Asks and confirms deletion of dataset `id`.
    pub(crate) fn delete_dataset(&mut self, id: &str) {
        let id = id.to_string();
        self.drive(move |t, w, cx| {
            t.ask_delete(DeleteTarget::Dataset(id), w, cx);
            t.delete_confirmed(cx);
        });
    }
    /// First loaded dataset id.
    pub(crate) fn first_ds(&mut self) -> String {
        self.read(|t| t.store.datasets.ready().unwrap()[0].id.clone())
    }
    /// First loaded run id.
    pub(crate) fn first_run(&mut self) -> String {
        self.read(|t| t.store.runs.ready().unwrap()[0].id.clone())
    }
    /// First loaded model id.
    pub(crate) fn first_model(&mut self) -> String {
        self.read(|t| t.store.models.ready().unwrap()[0].id.clone())
    }
    /// First loaded model id different from `other`.
    pub(crate) fn other_model(&mut self, other: &str) -> String {
        self.read(|t| t.store.models.ready().unwrap().iter().find(|m| m.id != other).unwrap().id.clone())
    }
    /// Stages a demo dataset image on Playground and returns `(current_model, other_model)`.
    pub(crate) fn stage_play_image(&mut self) -> (String, String) {
        let ids = self.drive(|t, w, cx| {
            t.navigate(Route::Playground, w, cx);
            t.play_dataset_image("ds_3b91", "img_03417", cx);
            let cur = t.play_model.clone().expect("best model picked");
            let other = t.store.models.ready().unwrap().iter().find(|m| m.id != cur).unwrap().id.clone();
            (cur, other)
        });
        assert!(self.read(|t| t.play_pred.ready().is_some()), "predicted");
        ids
    }
    /// Navigates to the first completed entry of benchmark `bid` and settles.
    pub(crate) fn open_done_bench_entry(&mut self, bid: &str) -> String {
        self.nav(Route::Bench(bid.into()));
        self.drive_settle(|t, w, cx| {
            let eid = t
                .bench
                .entries
                .get(bid)
                .and_then(|l| l.ready())
                .unwrap()
                .iter()
                .find(|e| e.status == BenchEntryStatus::Done)
                .expect("done bench entry")
                .id
                .clone();
            t.navigate(Route::BenchEntry(bid.into(), eid.clone()), w, cx);
            eid
        })
    }
    /// Pre-programs the headless file prompt response.
    pub(crate) fn answer_prompts(&mut self, paths: Option<Vec<PathBuf>>) {
        self.app.platform().answer_prompts(paths);
    }
    /// Picks image path(s) via Playground's file picker and settles.
    pub(crate) fn pick_paths(&mut self, paths: Vec<PathBuf>) {
        self.answer_prompts(Some(paths));
        self.drive_settle(|t, w, cx| t.pick_image(w, cx));
        self.answer_prompts(None);
    }
    /// Picks a folder via Playground's folder picker and settles.
    pub(crate) fn pick_folder(&mut self, dir: &Path) {
        self.answer_prompts(Some(vec![dir.to_path_buf()]));
        self.drive_settle(|t, w, cx| t.pick_play_folder(w, cx));
        self.answer_prompts(None);
    }
    /// Pre-programs a save-file prompt for `path`, runs `f`, and settles.
    pub(crate) fn save_prompt(&mut self, path: &Path, f: impl FnOnce(&mut FoloApp, &mut Context<FoloApp>)) {
        self.answer_prompts(Some(vec![path.to_path_buf()]));
        self.drive_settle(|t, _, cx| f(t, cx));
        self.answer_prompts(None);
    }
    /// Drops `paths` at `(x, y)` and pumps background work.
    pub(crate) fn drop_files(&mut self, paths: Vec<PathBuf>, x: f32, y: f32) {
        let (at, ext) = (point(px(x), px(y)), ExternalPaths::new(paths));
        self.sim(PlatformInput::FileDrop(FileDropEvent::Entered { position: at, paths: ext }));
        self.sim(PlatformInput::FileDrop(FileDropEvent::Submit { position: at }));
    }
    /// Moves the pointer to `(x, y)` without pressing and draws a frame.
    pub(crate) fn hover(&mut self, x: f32, y: f32) {
        self.mouse_move(x, y, false);
        self.frame();
    }
    /// Title and body of the most recent toast.
    pub(crate) fn last_toast_pair(&mut self) -> (String, String) {
        self.read(|t| {
            let toast = t.toasts.last().expect("a toast");
            (toast.title.to_string(), toast.body.as_ref().map(|b| b.to_string()).unwrap_or_default())
        })
    }
    /// Draws one frame.
    pub(crate) fn frame(&mut self) {
        self.app.frame(self.window.into());
    }
    /// Draws three frames, pumping background work to idle after each.
    pub(crate) fn settle(&mut self) {
        for _ in 0..3 {
            self.app.frame(self.window.into());
            self.app.run_until_idle();
        }
    }
    /// Draws three frames with at most `held` background tasks held back.
    pub(crate) fn settle_held(&mut self, held: usize) {
        for _ in 0..3 {
            self.app.frame(self.window.into());
            self.app.run_until_held(held);
        }
    }
    /// Pumps foreground work (and draws when `draw` is true) until `held` blocks.
    pub(crate) fn wait_for_held(&mut self, held: &Held, draw: bool, label: &str) {
        wait_for_held(&mut self.app, self.window, held, draw, label);
    }
    /// Navigates to `route` and settles frames and fetches.
    pub(crate) fn nav(&mut self, route: Route) {
        self.drive_settle(|this, w, cx| this.navigate(route, w, cx));
    }
    /// Focuses `key` via `FoloApp::focus_key` and draws a frame.
    pub(crate) fn focus(&mut self, key: &str) {
        self.drive_frame(|this, w, cx| {
            this.focus_key(key, w, cx);
            cx.notify();
        });
    }
    /// Focuses `key` and presses Enter (full down+up).
    pub(crate) fn activate(&mut self, key: &str) {
        self.focus(key);
        self.press("enter");
    }
    /// Focuses `key` and sends `KeyDown("enter")`.
    pub(crate) fn activate_enter(&mut self, key: &str) {
        self.focus(key);
        self.key_down("enter");
    }
    /// Whether `key`'s focus handle is currently focused (`false` if unregistered).
    pub(crate) fn is_focused(&mut self, key: &str) -> bool {
        self.drive(|this, w, _| this.focus.borrow().get(key).is_some_and(|fh| fh.is_focused(w)))
    }
    /// Whether `key`'s focus handle is currently mounted in the window's Tab tree.
    pub(crate) fn is_mounted(&mut self, key: &str) -> bool {
        self.drive(|this, w, _| this.focus.borrow().get(key).is_some_and(|fh| w.is_focus_mounted(fh)))
    }
    /// Focus keys currently registered on the app.
    pub(crate) fn focus_keys(&mut self) -> Vec<String> {
        self.read(|this| this.focus.borrow().keys().map(|k| k.to_string()).collect())
    }
    /// Asserts that every key in `expected` is registered on `this.focus`.
    pub(crate) fn assert_keys(&mut self, expected: &[&str]) {
        let keys = self.focus_keys();
        for k in expected {
            assert!(keys.iter().any(|x| x == k), "missing focus key {k:?} in {keys:?}");
        }
    }
    /// Asserts that none of the keys in `absent` are registered on `this.focus`.
    pub(crate) fn assert_no_keys(&mut self, absent: &[&str]) {
        let keys = self.focus_keys();
        for k in absent {
            assert!(!keys.iter().any(|x| x == k), "unexpected focus key {k:?} in {keys:?}");
        }
    }
    /// Current clipboard text, or empty string.
    pub(crate) fn clipboard(&mut self) -> String {
        self.drive(|_, _, cx| cx.read_from_clipboard().and_then(|c| c.text()).unwrap_or_default())
    }
    /// Titles of all active toasts.
    pub(crate) fn toast_titles(&mut self) -> Vec<String> {
        self.read(|this| this.toasts.iter().map(|t| t.title.to_string()).collect())
    }
    /// Title of the most recent toast, if any.
    pub(crate) fn last_toast(&mut self) -> Option<String> {
        self.read(|this| this.toasts.last().map(|t| t.title.to_string()))
    }
    fn sim(&mut self, ev: PlatformInput) {
        self.app.simulate_input(self.window.into(), ev);
        self.app.run_until_idle();
    }
    /// Sends a full key press (down + frame + up + frame).
    pub(crate) fn press(&mut self, key: &str) {
        press(&mut self.app, self.window, key);
    }
    /// Sends a single `KeyDown` parsed from `spec`, pumping idle and drawing a frame.
    pub(crate) fn key_down(&mut self, spec: &str) {
        let keystroke = Keystroke::parse(spec).unwrap();
        self.sim(PlatformInput::KeyDown(KeyDownEvent { keystroke, is_held: false }));
        self.frame();
    }
    /// Sends a single `KeyDown` with explicit `key` and optional `key_char`, pumping and drawing.
    pub(crate) fn key_char(&mut self, key: &str, key_char: Option<&str>) {
        let ks = Keystroke { key: key.into(), key_char: key_char.map(str::to_string), ..Default::default() };
        self.sim(PlatformInput::KeyDown(KeyDownEvent { keystroke: ks, is_held: false }));
        self.frame();
    }
    /// Sends a left `MouseDown` with `click_count` and pumps idle.
    pub(crate) fn mouse_down(&mut self, x: f32, y: f32, click_count: usize) {
        self.sim(PlatformInput::MouseDown(MouseDownEvent {
            button: MouseButton::Left,
            position: point(px(x), px(y)),
            click_count,
            ..Default::default()
        }));
    }
    /// Sends a left `MouseUp` with `click_count` and pumps idle.
    pub(crate) fn mouse_up(&mut self, x: f32, y: f32, click_count: usize) {
        self.sim(PlatformInput::MouseUp(MouseUpEvent {
            button: MouseButton::Left,
            position: point(px(x), px(y)),
            click_count,
            ..Default::default()
        }));
    }
    /// Sends a `MouseMove` with optional left button held and pumps idle.
    pub(crate) fn mouse_move(&mut self, x: f32, y: f32, pressed: bool) {
        self.sim(PlatformInput::MouseMove(MouseMoveEvent {
            position: point(px(x), px(y)),
            pressed_button: pressed.then_some(MouseButton::Left),
            ..Default::default()
        }));
    }
    /// Hover-moves to `(x, y)` then left-clicks with `click_count`.
    pub(crate) fn click_n(&mut self, x: f32, y: f32, click_count: usize) {
        click_n_at(&mut self.app, self.window, x, y, click_count);
    }
    /// Opens select menu `key` and clicks option `option`.
    pub(crate) fn click_option(&mut self, key: &'static str, option: usize) {
        click_option(&mut self.app, self.window, key, option);
    }
    /// Left-clicks at `(x, y)` without a separate pre-hover frame, then draws a frame.
    pub(crate) fn tap(&mut self, x: f32, y: f32) {
        self.mouse_down(x, y, 1);
        self.mouse_up(x, y, 1);
        self.frame();
    }
    /// Sends a pixel scroll-wheel event at `(x, y)` with vertical delta `dy`, draws and pumps.
    pub(crate) fn wheel(&mut self, x: f32, y: f32, dy: f32) {
        self.app.simulate_input(
            self.window.into(),
            PlatformInput::ScrollWheel(ScrollWheelEvent {
                position: point(px(x), px(y)),
                delta: ScrollDelta::Pixels(point(px(0.), px(dy))),
                touch_phase: TouchPhase::Moved,
                ..Default::default()
            }),
        );
        self.frame();
        self.app.run_until_idle();
    }
    /// Advances the fake headless clock by `dur`.
    pub(crate) fn advance(&mut self, dur: Duration) {
        self.app.advance_clock(dur);
    }
    /// The last painted scene for this window.
    pub(crate) fn scene(&mut self) -> &Scene {
        self.app.scene(self.window.into())
    }
}

/// Converts scaled pixels to `f32`.
pub(crate) fn sp(v: ScaledPixels) -> f32 {
    f64::from(v) as f32
}
/// Filters `MonoSprite` primitives from `scene`.
pub(crate) fn sprites_in(scene: &Scene, pred: impl Fn(&MonoSprite) -> bool) -> Vec<&MonoSprite> {
    scene
        .primitives
        .iter()
        .filter_map(|p| match p {
            Primitive::MonoSprite(s) if pred(s) => Some(s),
            _ => None,
        })
        .collect()
}
/// Filters `Quad` primitives from `scene`.
pub(crate) fn quads_in(scene: &Scene, pred: impl Fn(&Quad) -> bool) -> Vec<&Quad> {
    scene
        .primitives
        .iter()
        .filter_map(|p| match p {
            Primitive::Quad(q) if pred(q) => Some(q),
            _ => None,
        })
        .collect()
}
/// Asserts that every sprite stays unclipped by its clip rect (and optionally inside `max_x`).
pub(crate) fn assert_sprites_unclipped<'a>(
    sprites: impl IntoIterator<Item = &'a MonoSprite>,
    max_x: Option<f32>,
    ctx: &str,
) {
    for s in sprites {
        if let Some(w) = max_x {
            assert!(sp(s.bounds.right()) <= w + 0.5, "{ctx}: escaped {w} px: {:?}", s.bounds);
        }
        assert!(
            sp(s.bounds.right()) <= sp(s.clip.right()) + 1.0,
            "{ctx}: clipped {:?}/{:?}",
            s.bounds,
            s.clip
        );
    }
}
/// Writes a solid-colour PNG of `(w, h)` to `path`.
pub(crate) fn write_png(path: &Path, w: u32, h: u32, rgb: [u8; 3]) {
    image::RgbaImage::from_pixel(w, h, image::Rgba([rgb[0], rgb[1], rgb[2], 255]))
        .save(path)
        .expect("write test png");
}
/// Standard `server_unreachable` error fixture.
pub(crate) fn down_err() -> ApiError {
    ApiError::new("server_unreachable", "Could not reach folo serve at 127.0.0.1:18110")
}
/// Builds a ground-truth [`BBox`].
pub(crate) fn mk_box(class: u32, x1: f32, y1: f32, x2: f32, y2: f32) -> BBox {
    BBox { class, x1, y1, x2, y2 }
}
/// Builds a [`ScoredBox`] detection.
pub(crate) fn mk_scored(class: u32, name: &str, score: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> ScoredBox {
    ScoredBox { class, name: name.into(), score, x1, y1, x2, y2 }
}
/// Builds a validation [`Sample`] with fixed 640×480 dimensions.
pub(crate) fn mk_sample(dataset_id: &str, image_id: &str, truth: Vec<BBox>, pred: Vec<ScoredBox>) -> Sample {
    Sample { dataset_id: dataset_id.into(), image_id: image_id.into(), width: 640, height: 480, truth, pred }
}
/// Builds a deterministic [`PredictResponse`].
pub(crate) fn mk_pred(model_id: &str, width: u32, height: u32, boxes: Vec<ScoredBox>) -> PredictResponse {
    let timing = Timing { preprocess_ms: 1.0, inference_ms: 5.0, postprocess_ms: 0.5, total_ms: 6.5 };
    PredictResponse {
        model_id: model_id.into(),
        image: ImageSize { width, height },
        boxes,
        timing,
        device: "cpu".into(),
        cold: false,
    }
}
/// Builds a finished [`BatchItemStatus::Done`] result.
pub(crate) fn mk_batch_done(
    model_id: &str,
    width: u32,
    height: u32,
    floor: f32,
    per_class_conf: BTreeMap<u32, f32>,
    boxes: Vec<ScoredBox>,
) -> BatchItemStatus {
    BatchItemStatus::Done(BatchItemResult {
        pred: mk_pred(model_id, width, height, boxes),
        width,
        height,
        model_id: model_id.into(),
        iou_bits: 0.7_f32.to_bits(),
        target: None,
        floor,
        per_class_conf,
        content_hash: None,
    })
}
/// Builds a dataset-backed [`PlayBatchItem`].
pub(crate) fn mk_batch_ds(name: &str, ds: &str, img: &str, status: BatchItemStatus) -> PlayBatchItem {
    let source = PlayBatchSource::Dataset { dataset_id: ds.into(), image_id: img.into() };
    PlayBatchItem { name: name.to_string().into(), source, status }
}
/// Opens a minimal dark-mode headless window hosting an arbitrary `Render` view.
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
        let bounds = Bounds::new(point(px(0.), px(0.)), sz);
        let wo = WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() };
        cx.open_window(wo, |win, cx| cx.new(|cx| build(win, cx))).expect("open view window")
    });
    (app, window)
}
