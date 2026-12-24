//! Playground enhancement presets shared by A/B, the batch queue and single-image prediction.
//! Keep the choices and JSON metadata in step with `web/src/lib/inference/options.ts`.

use std::collections::BTreeMap;
use std::rc::Rc;

use folo_ui::{
    AccessibleRole, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    Styled, Window, px,
};
use folo_vision::{PredictOptions, TileConfig, TtaConfig};

use super::{between, col, hover_bg, label_med, muted_wrap, row};
use crate::api::ScoredBox;
use crate::app::{FoloApp, act};
use crate::screens::bench::box_iou;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

/// Match Studio's enhanced candidate pool. Fusion uses even the low-confidence boxes.
pub(crate) const CANDIDATES: u32 = 30_000;
const DISPLAY_LIMIT: usize = 300;

/// Apply class thresholds and the display cap after merging tiles or views.
/// Only legacy servers need client-side overlap suppression.
pub(crate) struct EnhancedFilter {
    iou: f32,
    global: f32,
    classes: BTreeMap<u32, f32>,
}

impl EnhancedFilter {
    pub(crate) fn new(iou: f32, global: f32, classes: &BTreeMap<u32, f32>) -> Self {
        Self { iou, global, classes: classes.clone() }
    }

    pub(crate) fn floor(&self) -> f32 {
        let min = self.classes.values().copied().fold(self.global, f32::min);
        if min >= 0.01 { 0.01 } else { (min - 0.0001).max(0.) }
    }

    /// The server and the local engine return boxes in descending confidence order.
    /// Filter on the worker thread and retain only the displayed candidate budget.
    pub(crate) fn apply(&self, boxes: &mut Vec<ScoredBox>) -> Option<f32> {
        let cutoff = (boxes.len() >= CANDIDATES as usize)
            .then(|| boxes.iter().map(|b| b.score).fold(f32::INFINITY, f32::min));
        let coords = |b: &ScoredBox| (b.x1, b.y1, b.x2, b.y2);
        let mut kept: Vec<ScoredBox> = Vec::with_capacity(DISPLAY_LIMIT.min(boxes.len()));
        for b in boxes.drain(..) {
            // With no class overrides, keep lower scores available for instant slider changes.
            if !self.classes.is_empty()
                && b.score < super::effective_conf(self.global, &self.classes, b.class)
            {
                continue;
            }
            if self.iou < 1.
                && kept
                    .iter()
                    .any(|k| k.class == b.class && box_iou(coords(k), coords(&b)) > f64::from(self.iou))
            {
                continue;
            }
            kept.push(b);
            if kept.len() == DISPLAY_LIMIT {
                break;
            }
        }
        *boxes = kept;
        cutoff
    }
}

/// As in Studio, an exhausted candidate pool only affects thresholds at or below its lowest score.
pub(super) fn possibly_truncated(cutoff: Option<f32>, conf: f32, classes: &BTreeMap<u32, f32>) -> bool {
    cutoff.is_some_and(|floor| classes.values().copied().fold(conf, f32::min) <= floor)
}

const SIZES: [u32; 4] = [320, 512, 640, 1024];
const OVERLAPS: [f32; 4] = [0., 0.1, 0.2, 0.3];
const SCALES: &[f32] = &[0.83, 1., 1.17];

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Mode {
    #[default]
    Standard,
    Sahi,
    Tta,
}

/// Remember each mode's tuning when switching back to it. Only active settings go on the wire.
#[derive(Clone, Copy)]
pub(crate) struct PlayInference {
    pub(crate) preset: crate::api::InferencePreset,
    pub(super) expanded: bool,
    resume_on_health: bool,
    mode: Mode,
    size: usize,
    overlap: usize,
    full_image: bool,
    multi: bool,
    flip: bool,
}

impl Default for PlayInference {
    fn default() -> Self {
        Self {
            preset: crate::api::InferencePreset::Balanced,
            expanded: false,
            resume_on_health: false,
            mode: Mode::Standard,
            size: 2,
            overlap: 2,
            full_image: true,
            multi: true,
            flip: true,
        }
    }
}

/// Public prediction metadata, independent of the device that produced the result.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
pub(crate) enum Enhancement {
    Sahi { tile_size: u32, overlap: f32, full_image: bool },
    Tta { hflip: bool, scales: &'static [f32] },
}

impl Enhancement {
    pub(super) fn label(self) -> String {
        match self {
            Self::Sahi { tile_size, .. } => format!("SAHI {tile_size}px"),
            Self::Tta { hflip, scales } => {
                format!("TTA {}×{}", scales.len(), if hflip { " + flip" } else { "" })
            }
        }
    }

    fn options(self, iou: Option<f32>, limit: usize) -> PredictOptions {
        match self {
            Self::Sahi { tile_size, overlap, full_image } => PredictOptions::with_tile(TileConfig {
                overlap_x: overlap,
                overlap_y: overlap,
                full_image,
                max_det: limit,
                ..TileConfig::new(tile_size)
            }),
            Self::Tta { hflip, scales } => PredictOptions::with_tta(TtaConfig {
                hflip,
                scales: scales.to_vec(),
                merge_iou: iou,
                max_det: Some(limit),
                ..Default::default()
            }),
        }
    }
}

impl PlayInference {
    pub(crate) fn active(&self) -> Option<Enhancement> {
        match self.mode {
            Mode::Standard => None,
            Mode::Sahi => Some(Enhancement::Sahi {
                tile_size: SIZES[self.size],
                overlap: OVERLAPS[self.overlap],
                full_image: self.full_image,
            }),
            Mode::Tta => {
                Some(Enhancement::Tta { hflip: self.flip, scales: if self.multi { SCALES } else { &[1.] } })
            }
        }
    }

    pub(crate) fn options(&self, iou: Option<f32>, limit: u32) -> PredictOptions {
        self.active().map(|mode| mode.options(iou, limit as usize)).unwrap_or_default()
    }

    pub(crate) fn standard(&mut self) {
        self.mode = Mode::Standard;
        self.resume_on_health = false;
    }
}

impl FoloApp {
    pub(super) fn simulated_predictions(&self) -> bool {
        !self.store.api.local_inference() || self.store.health.ready().is_some_and(|h| h.mock)
    }

    pub(crate) fn play_inference_unavailable(&self) -> Option<&'static str> {
        if self.simulated_predictions() {
            Some("Demo uses single-pass detections. Connect to a live server for SAHI and TTA.")
        } else if self.play_target.is_some() {
            None
        } else if self.store.health.ready().is_none() {
            Some(if self.store.health.error().is_some() {
                "Cannot confirm server support for SAHI or TTA. Check the connection."
            } else {
                "Checking server support for SAHI and TTA…"
            })
        } else if self.store.supports_predict_options() {
            None
        } else if self.store.system.needs_fetch() || self.store.system.is_loading() {
            Some("Checking server support for SAHI and TTA…")
        } else {
            Some(
                "This server does not advertise SAHI or TTA. Choose Local CPU or GPU, or upgrade folo serve.",
            )
        }
    }

    /// A server at the same address may now be a demo. Wait for the new handshake
    /// before retrying an enhanced request, even if /system still advertises it.
    pub(crate) fn defer_enhanced_prediction(&mut self) -> bool {
        if self.play_target.is_none()
            && self.play_inference.active().is_some()
            && self.store.health.ready().is_none()
        {
            self.play_inference.resume_on_health = true;
            return true;
        }
        false
    }

    /// A reconnect can point to a mock or older server. Discard results from the former method.
    pub(crate) fn reconcile_play_capabilities(&mut self, cx: &mut Context<Self>) {
        if self.simulated_predictions() && self.play_target.take().is_some() {
            self.play_inference.standard();
            self.refresh_play_inference(cx);
            return;
        }
        let mut changed = self.reconcile_play_preset();
        if self.play_inference.active().is_some()
            && (self.simulated_predictions()
                || (self.play_target.is_none()
                    && self.store.system.ready().is_some()
                    && !self.store.supports_predict_options()))
        {
            self.play_inference.standard();
            changed = true;
        }
        if changed {
            self.refresh_play_inference(cx);
        } else if self.play_inference.resume_on_health && self.store.health.ready().is_some() {
            self.play_inference.resume_on_health = false;
            self.run_stage_predict(cx);
        }
    }

    fn change_inference(&mut self, update: impl FnOnce(&mut PlayInference), cx: &mut Context<Self>) {
        let before = self.play_inference.active();
        update(&mut self.play_inference);
        if self.play_inference_unavailable().is_some() {
            self.play_inference.standard();
        }
        if self.play_inference.active() != before {
            self.play_profile.clear();
            self.refresh_play_inference(cx);
        }
        cx.notify();
    }

    pub(super) fn play_inference_controls(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let opts = self.play_inference;
        let summary = opts.active().map(Enhancement::label).unwrap_or_else(|| "Standard".into());
        let header = hover_bg(&t, row(4.).id("play-inference").h(px(28.)).mx(px(-4.)).px(px(4.)))
            .accessible("Inference options", AccessibleRole::Toggle { on: opts.expanded })
            .child(icon(
                if opts.expanded { "icons/chevron-down.svg" } else { "icons/chevron-right.svg" },
                12.,
                t.text_tertiary,
            ))
            .child(label_med(&t, "Inference"))
            .child(folo_ui::div().flex_1())
            .child(
                text(ty::SM, if opts.mode == Mode::Standard { t.text_tertiary } else { t.accent_text })
                    .child(summary),
            );
        let toggle = self.play_ctx(window, cx).bind(header, "play-inference", radius::SM, |app, _, cx| {
            app.play_inference.expanded = !app.play_inference.expanded;
            cx.notify();
        });
        let mut body = col(8.).child(toggle);
        if !opts.expanded {
            return body.into_any_element();
        }

        let reason = self.play_inference_unavailable();
        let why = reason.map(SharedString::from);
        body = body.child(self.segmented_fill_with(
            "play-method",
            &["Standard", "SAHI", "TTA"],
            opts.mode as usize,
            &[None, why.clone(), why],
            window,
            cx,
            Rc::new(|app, i, _, cx| {
                app.change_inference(
                    |cfg| {
                        cfg.mode = match i {
                            1 => Mode::Sahi,
                            2 => Mode::Tta,
                            _ => Mode::Standard,
                        }
                    },
                    cx,
                )
            }),
        ));
        match opts.mode {
            Mode::Standard => body.child(
                muted_wrap(
                    &t,
                    reason.unwrap_or(
                        "One pass per image. Use SAHI for small objects or TTA to combine several views.",
                    ),
                )
                .w_full(),
            ),
            Mode::Sahi => body
                .child(label_med(&t, "Tile size (px)"))
                .child(self.segmented_fill_with(
                    "play-tile-size",
                    &["320", "512", "640", "1024"],
                    opts.size,
                    &[],
                    window,
                    cx,
                    Rc::new(|app, i, _, cx| app.change_inference(|cfg| cfg.size = i, cx)),
                ))
                .child(label_med(&t, "Overlap"))
                .child(self.segmented_fill_with(
                    "play-overlap",
                    &["0%", "10%", "20%", "30%"],
                    opts.overlap,
                    &[],
                    window,
                    cx,
                    Rc::new(|app, i, _, cx| app.change_inference(|cfg| cfg.overlap = i, cx)),
                ))
                .child(between(8.).child(label_med(&t, "Full image pass")).child(self.switch(
                    "play-full",
                    opts.full_image,
                    window,
                    cx,
                    act(|app, _, cx| {
                        app.change_inference(|cfg| cfg.full_image = !cfg.full_image, cx);
                    }),
                )))
                .child(
                    muted_wrap(
                        &t,
                        "Overlapping tiles help find small objects. A full pass also catches larger ones.",
                    )
                    .w_full(),
                ),
            Mode::Tta => body
                .child(label_med(&t, "Scales"))
                .child(self.segmented_fill_with(
                    "play-scales",
                    &["3 scales", "1.0× only"],
                    usize::from(!opts.multi),
                    &[],
                    window,
                    cx,
                    Rc::new(|app, i, _, cx| app.change_inference(|cfg| cfg.multi = i == 0, cx)),
                ))
                .child(between(8.).child(label_med(&t, "Horizontal flip")).child(self.switch(
                    "play-flip",
                    opts.flip,
                    window,
                    cx,
                    act(|app, _, cx| {
                        app.change_inference(|cfg| cfg.flip = !cfg.flip, cx);
                    }),
                )))
                .child(
                    muted_wrap(
                        &t,
                        match (opts.multi, opts.flip) {
                            (true, true) => {
                                "Fuse detections at 0.83×, 1× and 1.17× and their mirrored views."
                            }
                            (true, false) => "Fuse detections at 0.83×, 1× and 1.17×.",
                            (false, true) => "Fuse detections from the original and mirrored image.",
                            (false, false) => "One view. Add a scale or flip to combine detections.",
                        },
                    )
                    .w_full(),
                ),
        }
        .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{Route, test_helpers::AppHarness};

    #[test]
    fn presets_match_studio_and_send_one_method_at_a_time() {
        let mut state = PlayInference::default();
        assert_eq!(state.options(Some(0.6), 200), PredictOptions::default());
        state.mode = Mode::Sahi;
        let options = state.options(Some(0.6), 200);
        assert!(options.tta.is_none());
        let tile = options.tile.unwrap();
        assert_eq!((tile.tile_width, tile.tile_height, tile.max_det), (640, 640, 200));
        assert_eq!((tile.overlap_x, tile.overlap_y, tile.full_image), (0.2, 0.2, true));
        state.mode = Mode::Tta;
        let options = state.options(Some(0.6), 200);
        assert!(options.tile.is_none());
        let tta = options.tta.unwrap();
        assert_eq!((tta.hflip, tta.merge_iou, tta.max_det), (true, Some(0.6), Some(200)));
        assert_eq!(tta.scales, SCALES);
        state.multi = false;
        state.flip = false;
        let single = state.options(None, 300).tta.unwrap();
        assert_eq!((single.scales, single.hflip, single.merge_iou), (vec![1.], false, None));
        let summary = serde_json::to_value(state.active()).unwrap();
        assert_eq!(summary, serde_json::json!({"mode": "tta", "scales": [1.], "hflip": false}));
    }

    #[test]
    fn enhanced_modes_clear_standard_reports_and_block_profiling() {
        use crate::api::http::HttpBackend;
        use crate::store::Load;
        use std::sync::Arc;

        let mut h = AppHarness::on(Route::Playground);
        h.act_settle(|app, cx| {
            app.pick_play_model("m_31aa".into(), cx);
            app.run_play_profile(cx);
        });
        h.upd_cx(|app, cx| {
            let report = app.play_profile.report.ready().unwrap().clone();
            let original = app.store.api.clone();
            app.store.api = Arc::new(HttpBackend::new("http://127.0.0.1:1"));
            let mut health = app.store.health.ready().unwrap().clone();
            health.mock = false;
            app.store.health = Load::Ready(health);
            app.play_target = Some(crate::local::Target::Cpu);
            for mode in [Mode::Sahi, Mode::Tta] {
                app.play_profile.report = Load::Ready(report.clone());
                app.change_inference(|state| state.mode = mode, cx);
                assert!(matches!(app.play_profile.report, Load::Idle));
                assert!(app.play_profile_unavailable().unwrap().contains("Standard"));
                app.run_play_profile(cx);
                assert!(matches!(app.play_profile.report, Load::Idle));
                app.change_inference(|state| state.mode = Mode::Standard, cx);
                assert!(app.play_profile_unavailable().is_none());
                assert!(matches!(app.play_profile.report, Load::Idle));
            }
            app.store.api = original;
        });
    }

    #[test]
    fn enhanced_presets_use_engine_iou_without_a_second_suppression_pass() {
        use crate::api::{InferencePreset, PredictInput};
        use crate::app::test_helpers::mk_scored;
        let mut h = AppHarness::open();
        h.settle();
        h.upd_cx(|app, cx| {
            app.play_target = Some(crate::local::Target::Cpu);
            for mode in [Mode::Sahi, Mode::Tta] {
                app.play_inference.mode = mode;
                app.play_inference.preset = InferencePreset::Accurate;
                for manual in [true, false] {
                    if manual {
                        app.play_iou = 0.55;
                        app.on_play_iou_changed(cx);
                    } else {
                        app.reset_play_iou_override(cx);
                    }
                    let input = PredictInput::Dataset { dataset_id: "ds".into(), image_id: "img".into() };
                    let (req, _, filter) =
                        app.build_predict_request("m_31aa".into(), input, &BTreeMap::new());
                    assert_eq!(req.preset, Some(InferencePreset::Accurate));
                    assert_eq!(req.iou_override, manual);
                    assert_eq!(req.iou, if manual { 0.55 } else { 0.70 });
                    if let Some(tta) = req.options.tta {
                        assert_eq!(tta.merge_iou, manual.then_some(0.55));
                    }
                    let mut boxes = vec![mk_scored(0, "box", 0.9, 2., 2., 18., 18.); 2];
                    filter.unwrap().apply(&mut boxes);
                    assert_eq!(boxes.len(), 2);
                }
            }
        });
    }

    #[test]
    fn enhanced_candidates_use_studio_floors_and_class_aware_suppression_after_fusion() {
        use crate::app::test_helpers::mk_scored;
        let det = |c, score| mk_scored(c, "object", score, 2., 2., 18., 18.);
        let mut boxes = vec![det(0, 0.9), det(0, 0.85), det(1, 0.4), det(2, 0.03)];
        let all = EnhancedFilter::new(0.7, 0.25, &BTreeMap::new());
        assert_eq!(all.floor(), 0.01);
        all.apply(&mut boxes);
        assert_eq!(boxes, [det(0, 0.9), det(1, 0.4), det(2, 0.03)]);
        let class = EnhancedFilter::new(0.7, 0.8, &BTreeMap::from([(2, 0.005)]));
        assert!((class.floor() - 0.0049).abs() < 1e-6);
        class.apply(&mut boxes);
        assert_eq!(boxes, [det(0, 0.9), det(2, 0.03)]);
        let mut dense = vec![det(0, 0.8); 400];
        EnhancedFilter::new(1., 0.25, &BTreeMap::new()).apply(&mut dense);
        assert_eq!(dense.len(), 300);
        let mut raw = vec![det(0, 0.42); CANDIDATES as usize];
        raw.last_mut().unwrap().score = 0.22;
        let cutoff = all.apply(&mut raw);
        assert_eq!(cutoff, Some(0.22));
        assert!(!possibly_truncated(cutoff, 0.25, &BTreeMap::new()));
        assert!(possibly_truncated(cutoff, 0.25, &BTreeMap::from([(1, 0.22)])));
    }

    #[test]
    fn server_health_can_enable_options_early_but_mock_and_capability_changes_clear_results() {
        use crate::api::http::HttpBackend;
        use crate::store::Load;
        use std::sync::Arc;

        let mut h = AppHarness::open();
        h.settle();
        h.upd_cx(|app, cx| {
            // Exercise the HTTP capabilities without starting a server or making predictions.
            let original = app.store.api.clone();
            let mut health = app.store.health.ready().unwrap().clone();
            let system = app.store.system.ready().unwrap().clone();
            app.store.api = Arc::new(HttpBackend::new("http://127.0.0.1:1"));
            app.store.features.clear();
            app.store.health = Load::Loading;
            app.store.system = Load::Loading;
            assert!(app.play_inference_unavailable().unwrap().contains("Checking"));
            health.mock = false;
            health.features = vec!["predict_options".into()];
            app.store.health = Load::Ready(health.clone());
            assert!(app.play_inference_unavailable().is_none());
            app.play_inference.mode = Mode::Tta;
            app.store.system = Load::Ready(system);
            let before = app.play_compare.pred_b_seq;
            app.reconcile_play_capabilities(cx);
            assert!(app.play_inference.active().is_none());
            assert!(app.play_compare.pred_b_seq > before);
            assert!(app.play_inference_unavailable().unwrap().contains("Local CPU"));
            app.play_target = Some(crate::local::Target::Cpu);
            assert!(app.play_inference_unavailable().is_none());
            app.play_inference.mode = Mode::Sahi;
            app.set_play_target(None, cx);
            assert!(app.play_inference.active().is_none());
            app.store.features.push("predict_options".into());
            app.play_inference.mode = Mode::Tta;
            app.store.health = Load::Loading;
            assert!(app.defer_enhanced_prediction());
            app.reconcile_play_capabilities(cx);
            assert!(app.play_inference.resume_on_health);
            app.store.health = Load::Ready(health.clone());
            app.reconcile_play_capabilities(cx);
            assert!(!app.play_inference.resume_on_health);
            assert!(app.play_inference.active().is_some());
            app.store.health = Load::Idle;
            assert!(app.defer_enhanced_prediction());
            health.mock = true;
            app.store.health = Load::Ready(health);
            app.reconcile_play_capabilities(cx);
            assert!(app.play_inference_unavailable().unwrap().contains("Demo"));
            assert!(app.play_inference.active().is_none());
            assert!(!app.play_inference.resume_on_health);
            app.store.api = original;
        });
    }

    #[test]
    fn keyboard_does_not_enable_enhanced_predictions_on_demo_data() {
        let mut h = AppHarness::open();
        h.drive_settle(|app, w, cx| {
            app.navigate(Route::Playground, w, cx);
            app.pick_play_model("m_44c0".into(), cx);
        });
        h.assert_keys(&["play-inference"]);
        h.activate_settle("play-inference");
        h.check(|app| app.play_inference.expanded && app.play_inference_unavailable().is_some());
        h.act_settle(|app, cx| app.change_inference(|state| state.mode = Mode::Tta, cx));
        h.check(|app| app.play_inference.active().is_none());
        h.assert_no_keys(&["play-flip", "play-full"]);
        h.activate_settle("play-inference");
        h.check(|app| !app.play_inference.expanded);
    }

    /// Exercise a real model pair, input decoding, both transport paths and exported settings.
    #[test]
    #[ignore = "requires a disposable folo serve with two checkpoints and a validation set"]
    fn live_playground_methods_follow_the_image_and_batch() {
        use std::sync::Arc;

        use crate::api::{Backend, http::HttpBackend};
        use crate::theme::Mode as ThemeMode;

        let url = std::env::var("FOLO_PLAYGROUND_TEST_SERVER").expect("provide an isolated CPU server");
        let api = Arc::new(HttpBackend::new(&url));
        let models = api.models().unwrap();
        let first = models.first().expect("a trained model");
        let peer = models
            .iter()
            .find(|m| m.id != first.id && m.classes == first.classes)
            .expect("a second checkpoint with the same classes");
        let mut h = AppHarness::open_live(api, 1440., 960., ThemeMode::Dark);
        h.nav(Route::Playground);
        h.pick_play_model(&first.id);
        h.load_demo_batch();
        h.check(|t| t.pred_a_is_fresh() && t.play_batch.items.len() >= 2);
        h.activate_settle("play-inference");
        let report = |t: &FoloApp| -> serde_json::Value {
            assert!(t.pred_a_is_fresh(), "{:?}", t.play_pred.error());
            if t.play_compare.enabled {
                assert!(t.pred_b_is_fresh(), "{:?}", t.play_compare.pred_b.error());
            }
            serde_json::from_str(&t.build_play_export_json().unwrap().unwrap().0).unwrap()
        };
        assert!(h.read(report).get("inference").is_none());
        h.set_play_compare(true);
        h.act_settle(|t, cx| t.pick_play_model_b(peer.id.clone(), cx));
        h.focus("play-method");
        h.press_settle("right");
        h.assert_mounted(&["play-tile-size", "play-overlap", "play-full"]);
        h.focus("play-tile-size");
        h.press_settle("home");
        h.capture_live("play-sahi");
        let sahi = h.read(report);
        assert_eq!(sahi["inference"]["tile_size"], 320);
        assert_eq!(sahi["a"]["model_id"], first.id);
        assert_eq!(sahi["b"]["model_id"], peer.id);
        h.focus("play-method");
        h.press_settle("end");
        h.assert_mounted(&["play-scales", "play-flip"]);
        h.capture_live("play-tta");
        let tta = h.read(report);
        assert_eq!(tta["inference"]["mode"], "tta");
        assert_eq!(tta["inference"]["hflip"], true);
        h.act_settle(|t, cx| t.set_play_target(Some(crate::local::Target::Cpu), cx));
        assert_eq!(h.read(report)["inference"], tta["inference"]);
        h.set_play_compare(false);
        h.act_settle(|t, cx| t.start_play_batch(true, cx));
        h.capture_live("play-batch");
        let batch: serde_json::Value = h.read(|t| {
            let text = t.build_play_batch_export_json().unwrap().unwrap().0;
            serde_json::from_str(&text).unwrap()
        });
        assert_eq!(batch["inference"], tta["inference"]);
        assert_eq!(batch["exported_images"], h.read(|t| t.play_batch.items.len()));
        h.focus("play-method");
        h.press_settle("left");
        assert_eq!(h.read(report)["inference"], sahi["inference"]);
        h.focus("play-method");
        h.press_settle("home");
        assert!(h.read(report).get("inference").is_none());

        // Exercise file uploads and multiple tiles as well as small validation images.
        h.act_settle(|t, cx| t.set_play_target(None, cx));
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../design/fasteners.webp");
        h.pick_paths(vec![fixture]);
        h.check(|t| t.play_image.as_ref().is_some_and(|img| img.width > 320));
        let save = |scene: &str, result: &serde_json::Value| {
            if let Some(dir) = std::env::var_os("FOLO_DESKTOP_QA_DIR") {
                let path = std::path::PathBuf::from(dir).join(format!("{scene}.json"));
                std::fs::write(path, serde_json::to_vec_pretty(result).unwrap()).unwrap();
            }
        };
        let standard = h.read(report);
        assert_eq!(standard["image"], "fasteners.webp");
        save("upload-standard", &standard);
        h.focus("play-method");
        h.press_settle("right");
        let tiled = h.read(report);
        assert_eq!(tiled["inference"], sahi["inference"]);
        save("upload-sahi", &tiled);
        h.capture_live("upload-sahi");
        h.focus("play-method");
        h.press_settle("end");
        let augmented = h.read(report);
        assert_eq!(augmented["inference"], tta["inference"]);
        save("upload-tta", &augmented);
        h.capture_live("upload-tta");
        h.act_settle(|t, cx| t.toggle_theme(cx));
        h.resize(960., 620.);
        h.focus("play-method");
        h.settle();
        h.capture_live("upload-compact");
        h.activate_settle("play-jump-results");
        h.capture_live("upload-compact-results");
        h.activate_settle("play-jump-setup");
        h.assert_mounted(&["play-model", "play-method"]);
    }
}
