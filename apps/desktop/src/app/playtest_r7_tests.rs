//! Regression tests for Sol Playtest Round 7 fixes: Benchmarks `/api/system` error/unsupported/recovery,
//! select & export menu scroll dismissal/reveal, and failed-run `Validation mAP` card fit.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use folo_ui::{Bounds, Pixels, SpriteKind, point, px};

use super::super::test_helpers::{AppHarness, quads_in, sp, sprites_in};
use super::super::{FoloApp, Route};
use crate::api::mock::MockBackend;
use crate::api::{
    ApiError, ApiResult, Backend, Bench, BenchCatalog, BenchEntry, BenchLoop, Dataset, ExportResult, Health,
    ImageData, ImagePage, ImageQuery, Model, ModelEval, PredictRequest, PredictResponse, Run, RunLogs,
    RunMetrics, RunSamples, RunStatus, Subscription, SystemResponse, TrainConfig,
};
use crate::store::{Load, RunData};
use crate::theme::theme;

const SYS_OK: u8 = 0;
const SYS_UNREACHABLE: u8 = 1;
const SYS_UNAUTHORIZED: u8 = 2;
const SYS_NOT_FOLO: u8 = 3;
const SYS_NO_BENCH: u8 = 4;

struct ToggleSystemBackend {
    inner: MockBackend,
    mode: Arc<AtomicU8>,
}

macro_rules! fwd {
    ($(fn $n:ident(&self $(, $a:ident : $t:ty)*) -> $r:ty;)*) => {
        $(fn $n(&self $(, $a : $t)*) -> $r { self.inner.$n($($a),*) })*
    };
}

impl Backend for ToggleSystemBackend {
    fn health(&self) -> ApiResult<Health> {
        match self.mode.load(Ordering::Relaxed) {
            SYS_UNREACHABLE => Err(ApiError::new("server_unreachable", "Could not reach folo serve")),
            SYS_NOT_FOLO => Err(ApiError::new("not_folo", "That address isn't folo serve")),
            _ => self.inner.health(),
        }
    }
    fn system(&self) -> ApiResult<SystemResponse> {
        match self.mode.load(Ordering::Relaxed) {
            SYS_UNREACHABLE => Err(ApiError::new("server_unreachable", "Could not reach folo serve")),
            SYS_UNAUTHORIZED => Err(ApiError::new("unauthorized", "Server requires an API token")),
            SYS_NOT_FOLO => Err(ApiError::new("bad_response", "Unexpected response")),
            SYS_NO_BENCH => {
                let mut r = self.inner.system()?;
                r.features.retain(|f| f != crate::api::FEATURE_VISION_BENCH);
                Ok(r)
            }
            _ => self.inner.system(),
        }
    }
    fwd! {
        fn describe(&self) -> String;
        fn now(&self) -> i64;
        fn datasets(&self) -> ApiResult<Vec<Dataset>>;
        fn dataset(&self, id: &str) -> ApiResult<Dataset>;
        fn images(&self, id: &str, q: &ImageQuery) -> ApiResult<ImagePage>;
        fn image(&self, ds: &str, im: &str, thumb: Option<u32>) -> ApiResult<ImageData>;
        fn models(&self) -> ApiResult<Vec<Model>>;
        fn model_eval(&self, id: &str) -> ApiResult<ModelEval>;
        fn export_model(&self, id: &str, fmt: &str) -> ApiResult<ExportResult>;
        fn runs(&self) -> ApiResult<Vec<Run>>;
        fn run(&self, id: &str) -> ApiResult<Run>;
        fn create_run(&self, cfg: TrainConfig) -> ApiResult<Run>;
        fn stop_run(&self, id: &str) -> ApiResult<Run>;
        fn delete_run(&self, id: &str) -> ApiResult<()>;
        fn delete_dataset(&self, id: &str, files: bool) -> ApiResult<()>;
        fn metrics(&self, id: &str) -> ApiResult<RunMetrics>;
        fn samples(&self, id: &str, epoch: Option<u32>) -> ApiResult<RunSamples>;
        fn logs(&self, id: &str) -> ApiResult<RunLogs>;
        fn events(&self, id: &str) -> ApiResult<Subscription>;
        fn predict(&self, req: &PredictRequest) -> ApiResult<PredictResponse>;
        fn benches(&self) -> ApiResult<Vec<Bench>>;
        fn bench_catalog(&self) -> ApiResult<BenchCatalog>;
        fn bench_entries(&self, b: &str) -> ApiResult<Vec<BenchEntry>>;
        fn bench_loops(&self, b: &str) -> ApiResult<Vec<BenchLoop>>;
    }
}

fn assert_reopen_reveals(
    h: &mut AppHarness,
    is_open: fn(&FoloApp) -> bool,
    clip_of: fn(&FoloApp) -> Bounds<Pixels>,
) {
    h.press("enter");
    h.settle();
    h.read(|t| {
        assert!(is_open(t));
        let (b, clip) = (t.menu_trigger.get().unwrap(), clip_of(t));
        assert!(b.top() >= clip.top() && b.bottom() <= clip.bottom());
    });
}

#[test]
fn benchmarks_unreachable_server_shows_error_panel_and_recovers() {
    let mode = Arc::new(AtomicU8::new(SYS_UNREACHABLE));
    let api: Arc<dyn Backend> =
        Arc::new(ToggleSystemBackend { inner: MockBackend::new(4200, true), mode: mode.clone() });
    let mut h = AppHarness::open_scaled(api, 960., 640., 1.0);
    let retry_benches = |h: &mut AppHarness, m: u8| {
        mode.store(m, Ordering::Relaxed);
        h.drive(|t, w, cx| {
            t.navigate(Route::Benches, w, cx);
            t.retry_all(cx);
        });
        h.settle();
    };

    let routes = [
        (Route::Benches, "benches-retry", "benches-retry-settings"),
        (Route::Bench("bn_3c90".into()), "bench-retry", "bench-retry-settings"),
        (
            Route::BenchEntry("bn_3c90".into(), "be_3c01".into()),
            "bench-entry-retry",
            "bench-entry-retry-settings",
        ),
    ];
    for (route, rk, sk) in &routes {
        h.nav(route.clone());
        assert!(h.read(|t| t.bench_blocked_error().is_some() && !t.bench_discovering()));
        assert!(h.is_mounted(rk) && h.is_mounted(sk));
    }

    for (m, code) in [(SYS_UNAUTHORIZED, "unauthorized"), (SYS_NOT_FOLO, "bad_response")] {
        retry_benches(&mut h, m);
        assert_eq!(h.read(|t| t.bench_blocked_error().map(|e| e.code.clone())), Some(code.into()));
        assert!(h.is_mounted("benches-retry"));
    }

    mode.store(SYS_NO_BENCH, Ordering::Relaxed);
    h.drive(|t, _, cx| t.retry_all(cx));
    h.settle();
    for (route, _, _) in &routes {
        h.nav(route.clone());
        assert!(h.read(|t| t.bench_unsupported() && t.bench_blocked_error().is_none()));
        assert!(h.is_mounted("bench-settings"));
    }

    retry_benches(&mut h, SYS_UNREACHABLE);
    mode.store(SYS_OK, Ordering::Relaxed);
    h.drive(|t, _, cx| t.refresh_system(cx));
    h.settle();
    assert!(h.read(|t| t.bench_on() && t.bench_blocked_error().is_none()));
    assert!(h.read(|t| t.bench.list.ready().is_some_and(|l| !l.is_empty())));

    mode.store(SYS_UNREACHABLE, Ordering::Relaxed);
    h.drive(|t, _, cx| t.refresh_system(cx));
    h.settle();
    assert!(h.read(|t| t.bench.list.ready().is_some() && t.bench_blocked_error().is_none()));
    assert!(!h.is_mounted("benches-retry"));

    h.drive(|t, w, cx| {
        t.hold_loading = true;
        t.retry_all(cx);
        t.navigate(Route::Bench("bn_3c90".into()), w, cx);
    });
    h.settle();
    assert!(
        h.read(|t| t.bench_discovering() && t.bench_blocked_error().is_none())
            && !h.is_mounted("bench-retry")
    );
}

#[test]
fn select_dropdown_dismisses_on_dialog_scroll_scrolls_inside_menu_and_reveals_on_keyboard_reopen() {
    let mut h = AppHarness::open_scaled(Arc::new(MockBackend::new(4200, true)), 960., 640., 1.5);
    h.drive(|t, w, cx| {
        if let Load::Ready(list) = &mut t.store.datasets
            && let Some(tpl) = list.first().cloned()
        {
            for i in 0..14 {
                let mut extra = tpl.clone();
                (extra.id, extra.name) = (format!("ds_extra_{i}"), format!("Extra dataset {i:02}"));
                list.push(extra);
            }
        }
        t.open_new_run(None, w, cx);
    });
    h.settle();

    let dlg = h.drive(|t, w, cx| {
        assert!(t.dialog_scroll.max_offset().height > px(0.));
        w.focus(&t.fh("nr-dataset", cx));
        t.menu_open = Some("nr-dataset");
        t.menu_trigger.set(None);
        t.menu_typeahead.reset_scroll_anchor();
        cx.notify();
        t.dialog_scroll.bounds()
    });
    h.settle();
    let trig = h.read(|t| {
        assert!(t.menu_scroll.max_offset().height > px(0.));
        t.menu_trigger.get().expect("trigger")
    });

    h.wheel(f32::from(trig.left()) + 24., f32::from(trig.bottom()) + 24., -80.);
    assert!(h.read(|t| t.menu_open == Some("nr-dataset") && t.menu_scroll.offset().y < px(0.)));
    assert_eq!(h.read(|t| t.dialog_scroll.offset().y), px(0.));

    for _ in 0..4 {
        h.wheel(f32::from(dlg.left()) + 40., f32::from(dlg.top()) + 40., -120.);
    }
    assert!(h.read(|t| t.dialog_scroll.offset().y < px(-100.)
        && t.menu_open.is_none()
        && t.menu_trigger.get().is_none()));

    assert_reopen_reveals(&mut h, |t| t.menu_open == Some("nr-dataset"), |t| t.dialog_scroll.bounds());

    h.press("down");
    h.notify(|t, _| {
        let max = t.dialog_scroll.max_offset().height;
        t.dialog_scroll.set_offset(point(px(0.), -max));
    });
    h.settle();
    assert_eq!(h.read(|t| t.menu_open), None);
}

#[test]
fn model_export_menu_dismisses_on_page_scroll_scrollbar_click_and_reveals_on_keyboard_reopen() {
    let mut h = AppHarness::open_scaled(Arc::new(MockBackend::new(4200, true)), 960., 640., 1.5);
    let id = h.first_model();
    h.nav(Route::Model(id));

    let page = h.drive(|t, w, cx| {
        assert!(t.page_scroll.max_offset().height > px(0.));
        w.focus(&t.fh("model-export", cx));
        t.export_open = true;
        t.menu_trigger.set(None);
        t.menu_typeahead.reset_scroll_anchor();
        cx.notify();
        t.page_scroll.bounds()
    });
    h.settle();
    assert!(h.read(|t| t.export_open && t.menu_trigger.get().is_some()));

    for _ in 0..3 {
        h.wheel(f32::from(page.left()) + 120., f32::from(page.top()) + 300., -120.);
    }
    assert!(h.read(|t| t.page_scroll.offset().y < px(-100.) && !t.export_open));
    assert_reopen_reveals(&mut h, |t| t.export_open, |t| t.page_scroll.bounds());

    h.mouse_down(f32::from(page.right()) - 4., f32::from(page.bottom()) - 40., 1);
    h.frame();
    h.app.run_until_idle();
    assert!(!h.read(|t| t.export_open));
}

#[test]
fn failed_run_range_switch_stays_inside_map_card_at_narrow_and_hidpi_viewports() {
    for (width, height, s) in [(960., 640., 1.5), (1120., 800., 2.0)] {
        let mut h = AppHarness::open_scaled(Arc::new(MockBackend::new(4200, true)), width, height, s);
        let run_id = h.drive(|t, w, cx| {
            let runs = t.store.runs.ready().unwrap();
            let id = runs.iter().find(|r| r.status == RunStatus::Failed).unwrap_or(&runs[0]).id.clone();
            if let Load::Ready(list) = &mut t.store.runs
                && let Some(r) = list.iter_mut().find(|r| r.id == id)
            {
                (r.status, r.epoch, r.epochs) = (RunStatus::Failed, 4, 100);
            }
            t.navigate(Route::Run(id.clone()), w, cx);
            id
        });
        h.settle();
        h.notify(|t, _| {
            if let Some(Load::Ready(rd)) = t.store.run_data.get(&run_id) {
                let (mut m, spe) = (rd.metrics.clone(), rd.spe);
                m.steps.retain(|st| st.epoch <= 4);
                m.epochs.retain(|ep| ep.epoch <= 4);
                for ep in &mut m.epochs {
                    (ep.val.map50_95, ep.val.map50) = (ep.val.map50_95.min(0.08), ep.val.map50.min(0.15));
                }
                t.store.run_data.insert(run_id.clone(), Load::Ready(RunData::new(m, spe)));
            }
            t.run_x_fit = Some(true);
        });
        h.settle();
        assert!(h.is_mounted("run-x-fit"));

        let (bg_panel, bg_inset, tertiary) =
            h.drive(|_, _, cx| (theme(cx).bg_panel, theme(cx).bg_inset, theme(cx).text_tertiary));
        let scene = h.scene();
        let mut panels: Vec<_> = quads_in(scene, |q| {
            q.background == bg_panel.into()
                && sp(q.bounds.size.width) / s >= 250.
                && sp(q.bounds.size.height) / s >= 150.
        })
        .into_iter()
        .map(|q| {
            (
                sp(q.bounds.origin.x) / s,
                sp(q.bounds.origin.y) / s,
                sp(q.bounds.right()) / s,
                sp(q.bounds.bottom()) / s,
            )
        })
        .collect();
        panels.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0)));
        let (mc, lc) = panels
            .windows(2)
            .find_map(|p| ((p[0].1 - p[1].1).abs() <= 2. && p[0].2 < p[1].0).then_some((p[0], p[1])))
            .expect("side-by-side chart panels");

        let (htop, hbot, ftop) = (mc.1, mc.1 + 44., mc.3 - 28.);
        let segs = quads_in(scene, |q| {
            let (x0, y0, hh) =
                (sp(q.bounds.origin.x) / s, sp(q.bounds.origin.y) / s, sp(q.bounds.size.height) / s);
            q.background == bg_inset.into()
                && (htop..=hbot).contains(&y0)
                && (20. ..=34.).contains(&hh)
                && x0 >= mc.0
                && x0 < lc.0
        });
        assert!(segs.len() == 1 && sp(segs[0].bounds.right()) / s <= mc.2 - 8.);

        let mut footer_glyphs = 0usize;
        for g in sprites_in(scene, |g| g.kind == SpriteKind::Glyph) {
            let (gy, gx0, gx1) =
                (sp(g.bounds.origin.y) / s, sp(g.bounds.origin.x) / s, sp(g.bounds.right()) / s);
            if (htop..=hbot).contains(&gy) {
                assert!(gx1 <= mc.2 || gx0 >= lc.0);
            }
            if g.color == tertiary && (ftop..=mc.3).contains(&gy) && gx0 >= mc.0 && gx1 <= mc.2 {
                footer_glyphs += 1;
            }
        }
        assert!(footer_glyphs >= 10, "footer_glyphs={footer_glyphs}");
    }
}
