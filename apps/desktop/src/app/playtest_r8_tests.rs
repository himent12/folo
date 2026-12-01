//! Regression tests for Sol Playtest Round 8 fixes:
//! Dataset Statistics `Broken labels` tile, Benchmark Leaderboard & Plan narrow columns + inline
//! confirmation, and Benchmark Entry Images `Show more` footer at narrow viewports.

use folo_ui::{point, px};

use super::super::test_helpers::{AppHarness, assert_sprites_unclipped, quads_in, sp, sprites_in};
use super::super::{DsTab, Route};
use crate::api::{BenchEntryStatus, IssueCounts};
use crate::bench::BenchTab;
use crate::store::Load;

#[test]
fn dataset_statistics_broken_labels_tile_fits_at_1120x620_and_1119x620() {
    for width in [1119.0_f32, 1120.0, 960.0, 780.0] {
        let mut h = AppHarness::open_at(width, 620.0);
        let ds_id = h.first_ds();
        h.nav(Route::Dataset(ds_id.clone()));
        h.notify(|this, _| {
            if let Some(stats) =
                this.store.dataset.get_mut(&ds_id).and_then(|l| l.ready_mut()).and_then(|d| d.stats.as_mut())
            {
                stats.broken_labels = 3;
            }
            this.store.issues.insert(
                ds_id.clone(),
                Load::Ready(IssueCounts { error: 2, warning: 1, ..Default::default() }),
            );
            this.ds_tab = DsTab::Statistics;
        });
        h.settle();
        assert!(h.is_mounted("ds-broken-tile"), "ds-broken-tile mounted at {width}×620");

        let mut dividers = quads_in(h.scene(), |q| {
            sp(q.bounds.size.width) == 1.
                && sp(q.bounds.size.height) >= 60.
                && (100. ..=350.).contains(&sp(q.bounds.origin.y))
        });
        dividers.sort_by(|a, b| sp(a.bounds.origin.x).total_cmp(&sp(b.bounds.origin.x)));
        assert_eq!(dividers.len(), 4, "4 KPI strip dividers at {width}×620");
        let (tile_left, strip_top, strip_bottom) = (
            sp(dividers[3].bounds.origin.x),
            sp(dividers[3].bounds.origin.y),
            sp(dividers[3].bounds.bottom()),
        );

        let tile_sprites = sprites_in(h.scene(), |s| {
            sp(s.bounds.origin.x) >= tile_left
                && sp(s.bounds.origin.y) >= strip_top
                && sp(s.bounds.bottom()) <= strip_bottom
        });
        let lower = tile_sprites.iter().filter(|s| sp(s.bounds.origin.y) >= strip_top + 55.).count();
        assert!(
            lower >= 15,
            "severity + copy sprites inside Broken labels tile at {width}×620 (got {lower})"
        );
        assert_sprites_unclipped(tile_sprites, None, &format!("broken labels tile {width}×620"));
    }
}

#[test]
fn bench_leaderboard_and_plan_tables_fit_all_columns_and_actions_at_780x580() {
    let mut h = AppHarness::open_at(780.0, 580.0);
    let bid = "bn_3c90";
    h.nav(Route::Bench(bid.into()));

    // 1. Leaderboard at 780×580: Localization header and row actions stay inside viewport & clip.
    assert!(h.is_mounted("bench-sort-localization"));
    let done_id = h.read(|this| {
        this.bench
            .entries
            .get(bid)
            .and_then(|l| l.ready())
            .unwrap()
            .iter()
            .find(|e| e.status == BenchEntryStatus::Done)
            .unwrap()
            .id
            .clone()
    });
    assert!(h.is_mounted(&format!("bench-entry-{done_id}-pin")));
    assert!(h.is_mounted(&format!("bench-entry-{done_id}-del")));

    let body = sprites_in(h.scene(), |s| sp(s.bounds.origin.y) >= 200.);
    assert!(body.iter().any(|s| sp(s.bounds.origin.x) >= 650.), "row actions paint on right");
    assert_sprites_unclipped(body, Some(780.), "leaderboard 780×580");

    // 1b. Inline Keep + Delete buttons do not overlap Loc. score cell to their left.
    h.notify(|this, _| this.bench.confirm_delete = Some((bid.into(), Some(done_id.clone()))));
    h.settle();
    assert!(h.is_mounted(&format!("bench-entry-{done_id}-keep")));
    assert!(h.is_mounted(&format!("bench-entry-{done_id}-del-ok")));

    let scene = h.scene();
    let confirm_quads = quads_in(scene, |q| {
        sp(q.bounds.size.height) == 28.
            && (300. ..=450.).contains(&sp(q.bounds.origin.y))
            && sp(q.bounds.origin.x) >= 560.
    });
    assert!(confirm_quads.len() >= 2, "Keep + Delete button quads ({})", confirm_quads.len());
    let row_top = confirm_quads.iter().map(|q| sp(q.bounds.origin.y)).fold(f32::INFINITY, f32::min);
    let row_bottom = confirm_quads.iter().map(|q| sp(q.bounds.bottom())).fold(f32::NEG_INFINITY, f32::max);
    let left_confirm = confirm_quads.iter().map(|q| sp(q.bounds.origin.x)).fold(f32::INFINITY, f32::min);
    let loc_right = sprites_in(scene, |s| {
        sp(s.bounds.origin.y) >= row_top
            && sp(s.bounds.bottom()) <= row_bottom
            && sp(s.bounds.origin.x) < 620.
    })
    .iter()
    .map(|s| sp(s.bounds.right()))
    .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        loc_right.is_finite() && left_confirm > loc_right,
        "Keep/Delete ({left_confirm}) > Loc. ({loc_right})"
    );
    for q in &confirm_quads {
        assert!(sp(q.bounds.right()) <= 780.5, "confirm button escaped 780 px: {:?}", q.bounds);
    }

    // 2. Plan tab at 780×580: Share column stays inside viewport and unclipped.
    h.notify(|this, _| {
        this.bench.confirm_delete = None;
        this.bench.tab = BenchTab::Plan;
    });
    h.settle();
    let plan = sprites_in(h.scene(), |s| sp(s.bounds.origin.y) >= 200.);
    assert!(plan.iter().any(|s| sp(s.bounds.origin.x) >= 680.), "Share percentages visible on right");
    assert_sprites_unclipped(plan, Some(780.), "plan 780×580");
}

#[test]
fn bench_entry_images_show_more_button_fits_at_780x580() {
    let mut h = AppHarness::open_at(780.0, 580.0);
    let bid = "bn_3c90";
    h.nav(Route::Bench(bid.into()));
    let done_id = h.read(|this| {
        this.bench
            .entries
            .get(bid)
            .and_then(|l| l.ready())
            .unwrap()
            .iter()
            .find(|e| e.status == BenchEntryStatus::Done)
            .unwrap()
            .id
            .clone()
    });
    h.nav(Route::BenchEntry(bid.into(), done_id.clone()));

    h.notify(|this, _| {
        if let Some(page) =
            this.bench.entry_images.get_mut(&(bid.into(), done_id.clone())).and_then(|e| e.page.ready_mut())
        {
            page.total = page.images.len() as u64 + 12;
        }
    });
    h.settle();
    h.notify(|this, _| {
        let max_y = this.page_scroll.max_offset().height;
        assert!(max_y > px(0.));
        this.page_scroll.set_offset(point(px(0.), -max_y));
    });
    h.settle();
    assert!(h.is_mounted("entry-img-more"));

    let btn = quads_in(h.scene(), |q| {
        sp(q.bounds.size.height) == 28.
            && sp(q.bounds.size.width) >= 80.
            && sp(q.bounds.origin.y) >= 480.
            && sp(q.bounds.origin.x) >= 580.
    })
    .into_iter()
    .next()
    .expect("Show more button quad")
    .bounds;
    assert!(sp(btn.right()) <= 780. && sp(btn.bottom()) <= 580., "escaped 780×580: {btn:?}");
    let btn_sprites = sprites_in(h.scene(), |s| {
        sp(s.bounds.origin.x) >= sp(btn.origin.x)
            && sp(s.bounds.origin.y) >= sp(btn.origin.y)
            && sp(s.bounds.bottom()) <= sp(btn.bottom())
    });
    assert!(!btn_sprites.is_empty());
    assert_sprites_unclipped(btn_sprites, None, "Show more button");

    let c = btn.center();
    h.tap(sp(c.x), sp(c.y));
    assert!(h.read(|this| {
        let e = this.bench.entry_images.get(&(bid.into(), done_id.clone())).unwrap();
        e.more || e.page.ready().is_some_and(|p| p.images.len() > 24)
    }));
}
