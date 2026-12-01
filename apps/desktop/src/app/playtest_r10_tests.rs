//! Regression tests for Sol Playtest Round 10 fixes:
//! Playground stage toolbar, Benchmark Entry KPI strip wrapping, Overview system footer wrapping,
//! and Benchmark Compare single-line headers across narrow and wide viewports.

use super::super::Route;
use super::super::test_helpers::{AppHarness, assert_sprites_unclipped, quads_in, sp, sprites_in};

#[test]
fn playground_toolbar_keeps_zoom_controls_unclipped_at_780x700() {
    let check_bar = |h: &mut AppHarness, width: f32, height: f32, ctx: &str| {
        let b = h.read(|this| this.play_view.get().expect("stage canvas bounds painted"));
        let (left, right) = (f32::from(b.origin.x) - 16., f32::from(b.right()) + 16.);
        let (bar_top, bar_bot) = (f32::from(b.origin.y) - 58., f32::from(b.origin.y) - 16.);
        let sprites = sprites_in(h.scene(), |s| {
            sp(s.bounds.origin.y) >= bar_top
                && sp(s.bounds.bottom()) <= bar_bot + 2.
                && sp(s.bounds.origin.x) >= left - 2.
                && sp(s.bounds.origin.x) <= right + 2.
        });
        assert!(!sprites.is_empty(), "{ctx} sprites at {width}×{height}");
        assert_sprites_unclipped(sprites, Some(right + 1.5), &format!("{ctx} {width}×{height}"));
        (right, bar_top)
    };

    for (width, height) in [(780.0_f32, 700.0_f32), (1120.0, 760.0), (1440.0, 900.0)] {
        let mut h = AppHarness::open_at(width, height);
        h.drive(|this, w, cx| {
            this.navigate(Route::Playground, w, cx);
            this.play_model = Some("m_44c0".into());
            this.play_dataset_image("ds_3b91", "img_03417", cx);
        });
        h.settle();
        assert!(h.is_mounted("play-zoom-out") && h.is_mounted("play-zoom-in"));
        assert!(h.read(|this| this.play_pred.ready().is_some()));

        let (stage_right, bar_top) = check_bar(&mut h, width, height, "playground toolbar");
        h.tap(stage_right - 26., bar_top + 20.);
        assert!(h.read(|this| this.play_zoom > 1.0) && h.is_mounted("play-fit"));
        h.tap(stage_right - 66., bar_top + 20.);
        assert!((h.read(|this| this.play_zoom) - 1.0).abs() < 1e-3);
    }

    // Even while `Detecting…` is loading at 630×700, zoom controls never clip.
    let mut h = AppHarness::open_at(630.0, 700.0);
    h.drive(|this, w, cx| {
        this.navigate(Route::Playground, w, cx);
        this.play_model = Some("m_44c0".into());
        this.play_dataset_image("ds_3b91", "img_03417", cx);
    });
    h.settle();
    h.notify(|this, _| this.play_pred = crate::store::Load::Loading);
    h.frame();
    check_bar(&mut h, 630., 700., "loading playground toolbar");
}

#[test]
fn bench_entry_kpi_strip_wraps_cleanly_without_overflow_at_780x700() {
    for (width, height, two_rows) in
        [(780.0_f32, 700.0_f32, true), (1120.0, 760.0, true), (1440.0, 900.0, false)]
    {
        let mut h = AppHarness::open_at(width, height);
        h.nav(Route::BenchEntry("bn_3c90".into(), "be_3c05".into()));

        let body = sprites_in(h.scene(), |s| (140. ..=420.).contains(&sp(s.bounds.origin.y)));
        assert!(!body.is_empty());
        assert_sprites_unclipped(body, Some(width), &format!("bench entry {width}×{height}"));

        let kpi_h = quads_in(h.scene(), |q| {
            sp(q.bounds.size.width) >= 500.
                && (120. ..=220.).contains(&sp(q.bounds.origin.y))
                && sp(q.bounds.size.height) >= 80.
        })
        .into_iter()
        .min_by(|a, b| sp(a.bounds.origin.y).total_cmp(&sp(b.bounds.origin.y)))
        .map(|q| sp(q.bounds.size.height))
        .expect("KPI strip panel quad");
        assert!(
            if two_rows { kpi_h >= 180. } else { kpi_h <= 140. },
            "KPI height {kpi_h:.1} (two_rows={two_rows}) at {width}×{height}"
        );
    }
}

#[test]
fn overview_system_footer_wraps_without_clipping_at_780x700() {
    for (width, height) in [(780.0_f32, 700.0_f32), (1440.0, 900.0)] {
        let mut h = AppHarness::open_at(width, height);
        h.settle();

        let tracks = quads_in(h.scene(), |q| {
            (sp(q.bounds.size.width) - 48.).abs() <= 1. && (sp(q.bounds.size.height) - 3.).abs() <= 1.
        });
        assert_eq!(tracks.len(), 3, "3 hardware meter tracks at {width}×{height}");
        let min_y = tracks.iter().map(|q| sp(q.bounds.origin.y)).fold(f32::INFINITY, f32::min);
        let max_y = tracks.iter().map(|q| sp(q.bounds.origin.y)).fold(f32::NEG_INFINITY, f32::max);
        assert!(
            if width <= 800. { max_y - min_y >= 14. } else { max_y - min_y <= 1.5 },
            "meter tracks y {min_y:.1}..{max_y:.1} at {width}×{height}"
        );

        let footer = sprites_in(h.scene(), |s| (min_y - 14. ..=max_y + 14.).contains(&sp(s.bounds.origin.y)));
        assert!(!footer.is_empty());
        assert_sprites_unclipped(footer, Some(width), &format!("system footer {width}×{height}"));
    }
}

#[test]
fn bench_compare_headers_stay_single_line_and_unclipped_at_780x700() {
    for (width, height) in [(780.0_f32, 700.0_f32), (1440.0, 900.0)] {
        let mut h = AppHarness::open_at(width, height);
        h.nav(Route::BenchCompare("bn_3c90".into()));

        assert_eq!(
            h.is_mounted("bench-cmp-head-be_3c03"),
            width <= 800.,
            "disclosure stop mount state at {width}×{height}"
        );

        let mut swatches = quads_in(h.scene(), |q| {
            (sp(q.bounds.size.width) - 12.).abs() <= 1.
                && (sp(q.bounds.size.height) - 4.).abs() <= 1.
                && (260. ..=480.).contains(&sp(q.bounds.origin.y))
        });
        swatches.sort_by(|a, b| sp(a.bounds.origin.y).total_cmp(&sp(b.bounds.origin.y)));
        let head: Vec<_> = swatches.into_iter().take(4).collect();
        assert_eq!(head.len(), 4, "4 compare header swatches at {width}×{height}");
        let y0 = sp(head[0].bounds.origin.y);
        assert!(head.iter().all(|sw| (sp(sw.bounds.origin.y) - y0).abs() <= 1.5));

        let names = sprites_in(h.scene(), |s| (y0 - 12. ..=y0 + 18.).contains(&sp(s.bounds.origin.y)));
        assert!(!names.is_empty());
        let min_y = names.iter().map(|s| sp(s.bounds.origin.y)).fold(f32::INFINITY, f32::min);
        let max_b = names.iter().map(|s| sp(s.bounds.bottom())).fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_b - min_y <= 18.,
            "single-line compare headers ({min_y:.1}..{max_b:.1}) at {width}×{height}"
        );
        assert_sprites_unclipped(names, None, &format!("compare headers {width}×{height}"));
    }
}
