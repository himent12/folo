//! The run page's charts and Per class, driven as a person does: the keys' cursor reaches every
//! chart, and Per class beside a short samples panel paints every class whole.

use folo_ui::SpriteKind;

use super::Route;
use super::test_helpers::{AppHarness, sp, sprites_in};
use crate::store::Load;
use crate::theme::Mode;

const RUN: &str = "run_52e8";

fn run_page(w: f32, h: f32) -> AppHarness {
    let mut harness = AppHarness::open_keys(w, h, Mode::Dark);
    harness.nav(Route::Run(RUN.into()));
    harness
}

#[test]
fn the_keys_cursor_reaches_every_chart_with_up_and_down() {
    let mut h = run_page(1280., 2400.);
    h.drive(|t, w, cx| w.focus(&t.fh("run-charts", cx)));
    h.frame();
    let at = |h: &mut AppHarness| h.read(|t| (t.chart_hover, t.chart_hover_on));

    h.press("left");
    let (cursor, on) = at(&mut h);
    assert!(cursor.is_some() && on.is_none());
    for want in ["run-loss", "run-pr", "run-lr", "run-ips", "run-ips"] {
        h.press("down");
        assert_eq!(at(&mut h), (cursor, Some(want)));
    }
    h.press("left");
    let (stepped, on) = at(&mut h);
    assert!(stepped < cursor && on == Some("run-ips"));
    h.press("up");
    assert_eq!(at(&mut h), (stepped, Some("run-lr")));
    h.press("escape");
    assert_eq!(at(&mut h).0, None);
}

#[test]
fn loss_chart_toggles_switch_smoothing_and_log_scale() {
    let mut h = run_page(1280., 2400.);
    h.read(|t| assert!(t.run_chart_opts.loss_smooth && t.run_chart_opts.loss_log_y));

    h.focus("run-loss-smooth");
    h.press("right");
    assert!(!h.read(|t| t.run_chart_opts.loss_smooth));

    h.focus("run-loss-scale");
    h.press("right");
    assert!(!h.read(|t| t.run_chart_opts.loss_log_y));
    h.press("left");
    assert!(h.read(|t| t.run_chart_opts.loss_log_y));
}

#[test]
fn training_loss_header_fits_without_wrapping_at_1120x620() {
    let mut h = run_page(1120., 620.);
    h.focus("run-loss-smooth");
    let clipped: Vec<_> = sprites_in(h.scene(), |s| {
        s.kind == SpriteKind::Glyph
            && sp(s.bounds.origin.y) >= 40.
            && sp(s.bounds.bottom()) <= 300.
            && (sp(s.bounds.origin.y) < sp(s.clip.origin.y) - 0.5
                || sp(s.bounds.bottom()) > sp(s.clip.bottom()) + 0.5)
    })
    .into_iter()
    .map(|s| (s.bounds, s.clip))
    .collect();
    assert!(clipped.is_empty(), "header clipped at 1120x620: {clipped:?}");
    h.press("right");
    assert!(!h.read(|t| t.run_chart_opts.loss_smooth));
}

#[test]
fn per_class_beside_a_short_samples_panel_paints_every_class_whole() {
    let mut h = run_page(1280., 2400.);
    h.notify(|t, _| {
        let Some(Load::Ready(s)) = t.store.samples.get_mut(RUN) else { panic!("samples loaded") };
        s.samples.clear();
    });
    h.settle();
    let (list, rows) = h.read(|t| {
        let Some(Load::Ready(d)) = t.store.run_data.get(RUN) else { panic!("history loaded") };
        (t.per_class_scroll.bounds(), d.metrics.epochs.last().map_or(0, |e| e.val.per_class.len()))
    });
    assert!(rows >= 2);
    let (left, right, top) = (f32::from(list.origin.x), f32::from(list.right()), f32::from(list.origin.y));
    let glyphs: Vec<_> =
        sprites_in(h.scene(), |s| s.kind == SpriteKind::Glyph).into_iter().cloned().collect();
    for i in 0..rows.min(8) {
        let band = top + i as f32 * 32.0..top + (i + 1) as f32 * 32.0;
        let row: Vec<_> = glyphs
            .iter()
            .filter(|g| {
                (left..right).contains(&sp(g.bounds.center().x)) && band.contains(&sp(g.bounds.center().y))
            })
            .collect();
        assert!(!row.is_empty(), "row {i} painted");
        for g in row {
            assert!(
                sp(g.clip.origin.y) <= sp(g.bounds.origin.y) && sp(g.bounds.bottom()) <= sp(g.clip.bottom())
            );
        }
    }
}
