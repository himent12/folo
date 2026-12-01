//! Issue #346 & #382: dataset revision refreshes on window activation, deferred under an open
//! inspector, scroll anchoring across paged reloads/sorts/deletions, list/detail ticket ordering,
//! and deterministic headless live-run rendering.

use std::sync::Arc;
use std::time::Duration;

use folo_ui::{Context, FocusHandle, Focusable, ScrollStrategy, point, px};

use super::data::DatasetScrollAnchor;
use super::lists::List;
use super::test_helpers::AppHarness;
use super::{FoloApp, Route};
use crate::api::mock::{Held, MockBackend};
use crate::api::{ApiError, Dataset, RunEvent, RunStatus, Split};
use crate::screens::datasets::ImageSort;
use crate::store::Load;

const ID: &str = "ds_8f2c";

fn on_its_page(api: Arc<MockBackend>) -> AppHarness {
    let mut h = AppHarness::open_with(api);
    h.nav(Route::Dataset(ID.into()));
    h
}
fn paged_page() -> (Arc<MockBackend>, AppHarness) {
    let api = Arc::new(MockBackend::new(4200, true).with_paged_splits(ID, 10_000, 60));
    let h = on_its_page(api.clone());
    (api, h)
}
fn set_old_rev(t: &mut FoloApp, rev: &str) {
    let mut old = t.store.dataset.get(ID).and_then(|l| l.ready()).cloned().expect("read");
    old.revision = Some(rev.into());
    t.store.dataset.insert(ID.into(), Load::Ready(old));
}
fn held_from_before(t: &mut FoloApp) -> f32 {
    set_old_rev(t, "before");
    let list = t.store.images.get_mut(ID).and_then(|l| l.ready_mut()).expect("listed");
    let b = list.iter_mut().find_map(|im| im.boxes.first_mut()).expect("a box");
    (b.x1, b.x2) = (b.x1 - 5., b.x2 - 5.);
    b.x1 + 5.
}
fn shown(t: &FoloApp) -> (Option<f32>, usize) {
    let list = t.store.images.get(ID).and_then(|l| l.ready()).expect("a list shown");
    (list.iter().find_map(|im| im.boxes.first()).map(|b| b.x1), list.len())
}
fn bounce(h: &mut AppHarness) {
    h.app.platform().set_active(false);
    h.app.platform().set_active(true);
}
fn away_and_back(h: &mut AppHarness) {
    bounce(h);
    h.app.run_until_idle();
}
fn release_settle<T>(h: &mut AppHarness, held: T) {
    drop(held);
    h.app.run_until_idle();
    h.settle();
}
fn reading(h: &mut AppHarness) -> bool {
    h.update(|t, _, _| t.ds_reads.contains_key(ID))
}
fn read_again(t: &FoloApp) -> bool {
    !t.ds_recheck.contains(ID)
        && t.store.dataset.get(ID).and_then(|l| l.ready()).is_some_and(|d| d.revision.is_none())
}
fn grid_item_h(t: &FoloApp) -> f32 {
    f32::from(t.grid_scroll.0.borrow().last_item_height.expect("row height"))
}
fn grid_y(t: &FoloApp) -> f32 {
    f32::from(-t.grid_scroll.0.borrow().base_handle.offset().y)
}
fn set_grid_y(t: &FoloApp, y: f32) {
    t.grid_scroll.0.borrow().base_handle.set_offset(point(px(0.), -px(y)));
}
fn install_list(t: &mut FoloApp, list: Vec<Dataset>, cx: &mut Context<FoloApp>) {
    let ticket = t.list_tickets.ask();
    t.list_tickets.installed(List::Datasets, ticket);
    t.install_datasets(list, ticket, cx);
}
fn mk_anchor(
    file: &str,
    row: usize,
    intra: f32,
    strategy: Option<ScrollStrategy>,
    focus_from: Option<FocusHandle>,
) -> DatasetScrollAnchor {
    DatasetScrollAnchor {
        dataset: ID.into(),
        file: file.into(),
        split: Split::Val,
        fallback_row: row,
        intra_row: intra,
        strategy,
        pending_recheck: false,
        focus_from,
    }
}
fn hold_until_page1(
    h: &mut AppHarness,
    api: &MockBackend,
    trigger: impl FnOnce(&mut AppHarness),
    tag: &str,
) -> Held {
    let (p0, p1) = (api.hold("images"), api.hold("images"));
    trigger(h);
    h.wait_for_held(&p0, true, &format!("{tag} p0"));
    drop(p0);
    h.wait_for_held(&p1, true, &format!("{tag} p1"));
    p1
}
fn open_inspector_mid_read(h: &mut AppHarness, api: &MockBackend) -> Held {
    let read = api.hold("dataset");
    away_and_back(h);
    h.wait_for_held(&read, true, "dataset read before inspector");
    h.update(|t, w, cx| t.open_inspector(ID.into(), 700, w, cx));
    read
}
fn close_triggers_single_read(h: &mut AppHarness, first: Held, second: Held) {
    h.update(|t, w, cx| t.close_inspector(w, cx));
    h.app.run_until_held(1);
    first.wait_held();
    h.settle_held(1);
    assert!(reading(h) && !second.is_held());
    drop((first, second));
    h.app.run_until_idle();
}
fn sample_open_when_back(h: &mut AppHarness) -> (f32, String) {
    let img = h.drive(|t, w, cx| {
        t.navigate(Route::Run("run_52e8".into()), w, cx);
        t.store.images.get(ID).and_then(|l| l.ready()).unwrap()[5].id.clone()
    });
    let again = img.clone();
    h.drive(|t, w, cx| t.open_sample(ID.into(), again, "run_52e8".into(), w, cx));
    h.settle();
    let now = h.drive(|t, _, _| held_from_before(t));
    away_and_back(h);
    h.settle();
    assert!(h.read(|t| t.ds_recheck.contains(ID) && shown(t) == (Some(now - 5.), 1000)));
    (now, img)
}

#[test]
fn window_activation_refreshes_dataset_page_and_overview_datasets_cards() {
    let mut h = on_its_page(Arc::new(MockBackend::new(4200, true)));
    let now = h.drive(|t, _, _| held_from_before(t));
    away_and_back(&mut h);
    h.settle();
    assert_eq!(h.read(shown), (Some(now), 1000));

    for route in [Route::Overview, Route::Datasets] {
        let mut h = AppHarness::open_with(Arc::new(MockBackend::new(4200, true)));
        h.nav(route);
        let now = h.drive(|t, _, _| {
            set_old_rev(t, "before");
            let prev = t.store.previews.get_mut(ID).and_then(|l| l.ready_mut()).unwrap();
            let b = prev.iter_mut().find_map(|im| im.boxes.first_mut()).unwrap();
            (b.x1, b.x2) = (b.x1 - 5., b.x2 - 5.);
            b.x1 + 5.
        });
        away_and_back(&mut h);
        h.settle();
        h.read(|t| {
            let prev = t.store.previews.get(ID).and_then(|l| l.ready()).unwrap();
            assert!(read_again(t) && prev.iter().find_map(|im| im.boxes.first()).map(|b| b.x1) == Some(now));
        });
    }
}

#[test]
fn dataset_inspector_defers_rechecks_in_flight_reads_and_errors_until_close() {
    // 1. Recheck waits while inspector is open, fires once on close.
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = on_its_page(api.clone());
    h.drive(|t, w, cx| t.open_inspector(ID.into(), 700, w, cx));
    let now = h.drive(|t, _, _| held_from_before(t));
    let (first, second) = (api.hold("dataset"), api.hold("dataset"));
    away_and_back(&mut h);
    h.settle_held(1);
    assert!(!reading(&mut h) && !first.is_held());
    assert!(h.read(|t| shown(t) == (Some(now - 5.), 1000)
        && t.inspector.as_ref().map(|i| i.index) == Some(700)
        && t.ds_recheck.contains(ID)));
    close_triggers_single_read(&mut h, first, second);
    h.settle();
    assert_eq!(h.read(shown).0, Some(now));

    // 2. Read already in flight when inspector opens leaves list alone until close.
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = on_its_page(api.clone());
    let now = h.drive(|t, _, _| held_from_before(t));
    let read = open_inspector_mid_read(&mut h, &api);
    release_settle(&mut h, read);
    assert!(
        h.read(|t| shown(t) == (Some(now - 5.), 1000) && t.inspector.as_ref().map(|i| i.index) == Some(700))
    );
    h.drive(|t, w, cx| t.close_inspector(w, cx));
    h.settle();
    assert_eq!(h.read(shown).0, Some(now));

    // 3. Error answer arriving under inspector keeps record and fires once on close.
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = on_its_page(api.clone());
    api.break_dataset(ID, "path_not_found", "moved away");
    let read = open_inspector_mid_read(&mut h, &api);
    drop(read);
    h.app.run_until_idle();
    let (first, second) = (api.hold("dataset"), api.hold("dataset"));
    h.settle_held(1);
    assert!(!reading(&mut h) && !first.is_held());
    assert!(
        h.update(|t, _, _| t.store.dataset.get(ID).is_some_and(|l| l.ready().is_some())
            && t.ds_recheck.contains(ID))
    );
    close_triggers_single_read(&mut h, first, second);
    assert_eq!(
        h.read(|t| t.store.dataset.get(ID).and_then(|l| l.error()).map(|e| e.code.clone())).as_deref(),
        Some("path_not_found")
    );
}

#[test]
fn sample_inspector_defers_read_until_closed_or_replaced_by_close_dialog() {
    // 1. Latched recheck does not drop list under sample inspector; reads once closed.
    let mut h = on_its_page(Arc::new(MockBackend::new(4200, true)));
    let (now, img) = h.drive(|t, w, cx| {
        t.navigate(Route::Run("run_52e8".into()), w, cx);
        t.ds_recheck.insert(ID.into());
        let img = t.store.images.get(ID).and_then(|l| l.ready()).unwrap()[5].id.clone();
        (held_from_before(t), img)
    });
    h.drive(|t, w, cx| {
        t.open_sample(ID.into(), img, "run_52e8".into(), w, cx);
        assert!(t.ds_recheck.contains(ID) && !t.ds_reads.contains_key(ID));
    });
    h.settle();
    h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert_eq!((i.index, i.want.as_deref(), shown(t)), (5, None, (Some(now - 5.), 1000)));
    });
    h.drive(|t, w, cx| t.close_inspector(w, cx));
    h.settle();
    assert!(h.read(read_again));

    // 2. Closing sample inspector on run page reads dataset again so reopen shows new box.
    let mut h = on_its_page(Arc::new(MockBackend::new(4200, true)));
    let (now, img) = sample_open_when_back(&mut h);
    h.drive(|t, w, cx| t.close_inspector(w, cx));
    h.settle();
    assert!(h.read(read_again));
    h.drive(|t, w, cx| t.open_sample(ID.into(), img, "run_52e8".into(), w, cx));
    h.settle();
    h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert_eq!((i.index, i.want.as_deref(), shown(t)), (5, None, (Some(now), 1000)));
    });

    // 3. Close-confirmation dialog replacing sample inspector also reads its dataset again.
    let mut h = on_its_page(Arc::new(MockBackend::new(4200, true)));
    sample_open_when_back(&mut h);
    h.drive(|t, w, cx| t.should_close_with(None, w, cx));
    h.settle();
    assert!(h.read(|t| t.inspector.is_none() && t.confirm_close.is_some() && read_again(t)));
}

#[test]
fn large_dataset_grid_preserves_scroll_position_across_paged_revision_refresh() {
    let (api, mut h) = paged_page();
    h.notify(|t, _| t.ds_split = Some(Split::Val));
    h.settle();

    let (saved_y, expected_file, expected_row) = h.drive(|t, _, cx| {
        let (cols, want_row) = (t.grid_cols(), 6usize);
        let want_y = want_row as f32 * grid_item_h(t) + 37.;
        set_grid_y(t, want_y);
        cx.notify();
        let all = t.store.images.get(ID).and_then(|l| l.ready()).unwrap();
        (want_y, all[t.filtered_indices(ID)[want_row * cols]].file.clone(), want_row)
    });
    h.frame();
    h.drive(|t, _, _| set_old_rev(t, "before"));

    let page1 = hold_until_page1(&mut h, &api, away_and_back, "grid");
    h.frame();
    bounce(&mut h);
    h.app.run_until_held(1);
    h.settle_held(1);
    h.update(|t, _, _| {
        let a = t.ds_scroll_anchor.as_ref().expect("scroll anchor survives");
        assert!(a.file == expected_file && a.split == Split::Val && !a.pending_recheck);
    });
    release_settle(&mut h, page1);
    h.read(|t| {
        let y = grid_y(t);
        assert!(t.ds_scroll_anchor.is_none() && (y / grid_item_h(t)).floor() as usize == expected_row);
        assert!((y - saved_y).abs() <= 2.0);
    });

    let (inspected_file, tile_id) = h.drive(|t, w, cx| {
        t.open_inspector(ID.into(), 37, w, cx);
        set_old_rev(t, "before-inspector");
        let m = t.filtered_image(ID, 37).unwrap();
        (m.file.clone(), m.id.clone())
    });
    away_and_back(&mut h);
    h.settle();
    let (p0, p1) = (api.hold("images"), api.hold("images"));
    h.update(|t, w, cx| t.close_inspector(w, cx));
    h.wait_for_held(&p0, true, "inspector p0");
    h.update(|t, _, _| {
        let a = t.ds_scroll_anchor.as_ref().unwrap();
        assert!(a.file == inspected_file && a.focus_from.is_some());
    });
    drop(p0);
    h.wait_for_held(&p1, true, "inspector p1");
    release_settle(&mut h, p1);
    assert!(h.read(|t| t.ds_scroll_anchor.is_none() && grid_y(t) > 100.));
    assert!(h.is_focused(&format!("tile-{tile_id}")));

    h.drive(|t, w, cx| {
        t.open_inspector(ID.into(), 37, w, cx);
        set_old_rev(t, "before-palette");
    });
    away_and_back(&mut h);
    h.settle();
    let pal_p1 = hold_until_page1(&mut h, &api, |h| h.update(|t, w, cx| t.close_inspector(w, cx)), "palette");
    h.update(|t, w, cx| t.open_palette(w, cx));
    release_settle(&mut h, pal_p1);
    h.drive(|t, w, cx| assert!(t.palette.as_ref().unwrap().input.read(cx).focus_handle(cx).is_focused(w)));
}

#[test]
fn typing_filename_search_during_paged_reload_clears_scroll_anchor() {
    let (api, mut h) = paged_page();
    h.notify(|t, _| t.ds_split = Some(Split::Val));
    h.settle();
    h.notify(|t, _| {
        set_grid_y(t, 6. * grid_item_h(t));
        set_old_rev(t, "before");
    });
    h.frame();

    let page1 = hold_until_page1(&mut h, &api, away_and_back, "search");
    h.frame();
    h.update(|t, _, cx| {
        assert!(t.ds_scroll_anchor.is_some());
        t.ds_img_search.update(cx, |inp, cx| inp.set_text("val/", cx));
    });
    h.app.run_until_held(1);
    assert!(h.update(|t, _, _| t.ds_scroll_anchor.is_none()));
    release_settle(&mut h, page1);
    assert_eq!(h.read(grid_y), 0.);
}

#[test]
fn non_default_sort_and_retryable_later_page_preserve_scroll_anchor() {
    let (api, mut h) = paged_page();
    h.notify(|t, _| (t.ds_img_dataset, t.ds_img_sort) = (Some(ID.into()), ImageSort::NameDesc));
    h.settle();

    let (anchor_file, expected_row) = h.drive(|t, _, cx| {
        let (cols, row) = (t.grid_cols(), 20usize);
        set_grid_y(t, row as f32 * grid_item_h(t));
        cx.notify();
        let all = t.store.images.get(ID).and_then(|l| l.ready()).unwrap();
        let meta = &all[t.filtered_indices(ID)[row * cols]];
        assert_eq!(meta.split, Split::Train);
        (meta.file.clone(), row)
    });
    h.frame();

    api.fail_images_from_with(super::data::IMAGE_PAGE, ApiError::new("permission_denied", "lock"), false);
    h.drive(|t, _, _| set_old_rev(t, "before"));
    away_and_back(&mut h);
    h.settle();
    assert!(h.read(
        |t| t.failed_image_page(ID).is_some() && t.ds_scroll_anchor.as_ref().unwrap().file == anchor_file
    ));

    api.clear_fail_images();
    h.drive(|t, _, cx| t.retry_failed_image_page(ID, cx));
    h.settle();
    h.read(|t| {
        assert!(t.ds_scroll_anchor.is_none());
        let row = (grid_y(t) / grid_item_h(t)).round() as usize;
        let all = t.store.images.get(ID).and_then(|l| l.ready()).unwrap();
        assert_eq!(
            (row, all[t.filtered_indices(ID)[row * t.grid_cols()]].file.as_str()),
            (expected_row, anchor_file.as_str())
        );
    });

    h.drive(|t, _, cx| t.ds_img_search.update(cx, |inp, cx| inp.set_text("no-such-file-xyz", cx)));
    h.settle();
    h.notify(|t, _| {
        assert_eq!(t.filtered_indices(ID).len(), 0);
        t.ds_scroll_anchor = Some(mk_anchor("deleted.jpg", 0, 0., None, None));
    });
    h.settle();
    assert!(h.read(|t| t.ds_scroll_anchor.is_none()));
}

#[test]
fn deleted_anchor_file_falls_back_to_clamped_row_instead_of_row_zero() {
    let (_, mut h) = paged_page();
    h.notify(|t, _| t.ds_split = Some(Split::Val));
    h.settle();

    let item_h = h.drive(|t, _, cx| {
        t.ds_scroll_anchor = Some(mk_anchor("images/val/deleted_externally.jpg", 4, 12., None, None));
        cx.notify();
        grid_item_h(t)
    });
    h.settle();
    h.read(|t| {
        assert!(t.ds_scroll_anchor.is_none());
        let y = grid_y(t);
        let max_y = f32::from(t.grid_scroll.0.borrow().base_handle.max_offset().height);
        assert!(y > 0. && (y - (4. * item_h + 12.).min(max_y)).abs() <= 2.0);
    });

    let rep_id = h.drive(|t, w, cx| {
        let all = t.store.images.get(ID).and_then(|l| l.ready()).unwrap();
        let rep = all[t.filtered_indices(ID)[2 * t.grid_cols()]].id.clone();
        let stale = t.fh("tile-deleted-last", cx);
        w.focus(&stale);
        t.ds_scroll_anchor =
            Some(mk_anchor("images/val/deleted_last.jpg", 2, 0., Some(ScrollStrategy::Center), Some(stale)));
        cx.notify();
        rep
    });
    h.settle();
    assert!(h.is_focused(&format!("tile-{rep_id}")));

    h.drive(|t, w, cx| {
        let stale = t.fh("tile-deleted-other", cx);
        t.focus_key("ds-back", w, cx);
        t.ds_scroll_anchor =
            Some(mk_anchor("images/val/deleted_other.jpg", 2, 0., Some(ScrollStrategy::Center), Some(stale)));
        cx.notify();
    });
    h.settle();
    assert!(h.is_focused("ds-back"));
}

#[test]
fn window_activation_on_datasets_refreshes_list_deduplicated_and_updates_summary() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    h.nav(Route::Datasets);

    let (first, second) = (api.hold("datasets"), api.hold("datasets"));
    bounce(&mut h);
    h.wait_for_held(&first, true, "first datasets refresh");
    bounce(&mut h);
    h.update(|t, _, cx| t.poll_lists(cx));
    h.settle_held(1);
    assert!(!second.is_held());
    release_settle(&mut h, (first, second));

    h.drive(|t, _, cx| {
        let list = t.store.datasets.ready().unwrap().clone();
        let before = t.datasets_subtitle(&list);
        let mut updated = t.store.dataset.get(ID).and_then(|l| l.ready()).cloned().unwrap();
        updated.splits.train += 50;
        t.store.dataset.insert(ID.into(), Load::Ready(updated));
        assert_ne!(before, t.datasets_subtitle(&list));

        let mut stale = t.store.dataset.get(ID).and_then(|l| l.ready()).cloned().unwrap();
        stale.splits.train = 111;
        t.store.dataset.insert(ID.into(), Load::Ready(stale));
        let mut fresh = t.store.datasets.ready().unwrap().clone();
        fresh.iter_mut().find(|d| d.id == ID).unwrap().splits.train = 777;
        install_list(t, fresh, cx);
        let cur = t.store.datasets.ready().unwrap().iter().find(|d| d.id == ID).unwrap();
        assert_eq!(t.effective_dataset(cur).splits.train, 777);
    });
}

#[test]
fn detail_revision_does_not_thrash_on_list_poll_and_reconciles_out_of_order_responses() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = on_its_page(api.clone());

    h.drive(|t, _, cx| {
        let mut d = t.store.dataset.get(ID).and_then(|l| l.ready()).cloned().unwrap();
        d.revision = Some("rev-1".into());
        t.sync_dataset_summary(&d);
        t.store.dataset.insert(ID.into(), Load::Ready(d));
        assert!(t.store.dataset_summary(ID).and_then(|d| d.revision.as_ref()).is_none());
        t.poll_lists(cx);
    });
    h.settle();
    assert!(h.read(|t| t.store.dataset.get(ID).and_then(|l| l.ready()).is_some()));
    assert!(h.read(|t| t.store.images.get(ID).and_then(|l| l.ready()).is_some()));

    let held = api.hold("dataset");
    h.update(|t, _, cx| {
        t.store.dataset.remove(ID);
        t.ensure_dataset_record(ID, cx);
    });
    h.wait_for_held(&held, false, "older detail");
    let expected = h.update(|t, _, cx| {
        let mut newer = t.store.datasets.ready().unwrap().clone();
        newer.iter_mut().find(|d| d.id == ID).unwrap().splits.train += 123;
        install_list(t, newer, cx);
        t.store.dataset_summary(ID).unwrap().splits.train
    });
    drop(held);
    h.app.run_until_idle();
    assert_eq!(h.read(|t| t.effective_dataset(t.store.dataset_summary(ID).unwrap()).splits.train), expected);

    h.drive(|t, _, cx| {
        let older_ticket = t.list_tickets.ask();
        let mut stale = t.store.datasets.ready().unwrap().clone();
        stale.iter_mut().find(|d| d.id == ID).unwrap().splits.train = 5;

        let newer_ticket = t.list_tickets.ask();
        let mut newer = t.store.dataset_summary(ID).unwrap().clone();
        newer.splits.train = 999;
        t.list_tickets.note_detail(ID, newer_ticket);
        t.sync_dataset_summary(&newer);
        t.store.dataset.insert(ID.into(), Load::Ready(newer));

        t.install_datasets(stale, older_ticket, cx);
        assert_eq!(t.store.dataset.get(ID).and_then(|l| l.ready()).map(|d| d.splits.train), Some(999));
        assert_eq!(t.store.dataset_summary(ID).map(|d| d.splits.train), Some(999));
    });
}

#[test]
fn headless_run_live_render_is_byte_identical_across_runs() {
    let _rm = crate::ui::override_reduce_motion_for_test(false);
    let render_once = || {
        let mut h = AppHarness::open_scaled(Arc::new(MockBackend::new(40, true)), 1280., 800., 1.5);
        let rid = h.read(|t| {
            t.store.runs.ready().unwrap().iter().find(|r| r.status == RunStatus::Running).unwrap().id.clone()
        });
        h.nav(Route::Run(rid.clone()));
        let init = h.app.frame(h.window.into()).pixels.clone();

        h.notify(|t, _| {
            assert_eq!(t.store.run(&rid).unwrap().status, RunStatus::Running);
            let hist = t.store.run_data.get(&rid).and_then(|l| l.ready()).unwrap();
            assert!(!hist.metrics.steps.is_empty() && hist.metrics.steps.len() < 512);
            let mut next = *hist.metrics.steps.last().unwrap();
            next.step += 1;
            let l = &mut next.loss;
            (l.box_, l.cls, l.dfl, l.total) = (l.box_ * 0.25, l.cls * 0.25, l.dfl * 0.25, l.total * 0.25);
            t.store.apply(&rid, RunEvent::Step(next));
        });
        h.frame();
        h.advance(Duration::from_millis(80));
        let mid = h.app.frame(h.window.into()).pixels.clone();
        h.advance(Duration::from_millis(300));
        let settled = h.app.frame(h.window.into()).pixels.clone();
        (init, mid, settled)
    };
    let (a, b) = (render_once(), render_once());
    assert!(!a.1.is_empty() && a.1 != a.0 && a.1 != a.2 && a == b);
}
