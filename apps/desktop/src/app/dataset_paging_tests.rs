//! Dataset index format/search filtering, later-page failure recovery (bounded backoff, revision
//! validation, inspector error overlay), inspector toggles, and grid resize.

use std::sync::Arc;
use std::time::Duration;

use folo_ui::{Focusable, px, size};

use super::data::IMAGE_PAGE;
use super::test_helpers::{AppHarness, down_err, quads_in, sp};
use super::{DsTab, FoloApp, Route};
use crate::api::mock::MockBackend;
use crate::api::{ApiError, PredictInput, SplitsExt};
use crate::screens::datasets::{ImageSort, file_name};
use crate::store::Load;

fn big_ds() -> (Arc<MockBackend>, AppHarness) {
    let api = Arc::new(MockBackend::new(4200, true).with_more_val_images("ds_8f2c", 25_000));
    (api.clone(), AppHarness::open_with(api))
}
fn loaded_all(t: &FoloApp) -> bool {
    let total = t.store.dataset.get("ds_8f2c").and_then(|l| l.ready()).map(|d| d.splits.total());
    let got = t.store.images.get("ds_8f2c").and_then(|l| l.ready()).map(|v| v.len() as u64);
    got == total && !t.images_pending("ds_8f2c") && t.failed_image_page("ds_8f2c").is_none()
}

#[test]
fn later_page_errors_backoff_revision_revalidation_and_mid_paging_drop() {
    let (api, mut h) = big_ds();
    api.fail_images_from_with(IMAGE_PAGE, ApiError::new("permission_denied", "Denied"), false);
    h.nav(Route::Dataset("ds_8f2c".into()));
    h.assert_keys(&["ds-page-retry"]);
    let calls = api.image_lists().len();
    h.read(|t| {
        let f = t.failed_image_page("ds_8f2c").unwrap();
        assert!(
            t.store.images.get("ds_8f2c").and_then(|l| l.ready()).map(Vec::len) == Some(IMAGE_PAGE as usize)
                && !t.images_pending("ds_8f2c")
                && f.offset == IMAGE_PAGE
                && f.error.code == "permission_denied"
        );
    });
    h.advance(Duration::from_secs(60));
    assert_eq!(api.image_lists().len(), calls);
    api.clear_fail_images();
    h.drive(|t, _, cx| t.retry_failed_image_page("ds_8f2c", cx));
    assert!(h.read(loaded_all));

    let (api, mut h) = big_ds();
    api.fail_images_from_with(IMAGE_PAGE, down_err(), false);
    h.drive(|t, _, cx| t.ensure_dataset("ds_8f2c", cx));
    assert_eq!(api.image_lists().len(), 2);
    for (wait_s, expect) in [(3u64, 3usize), (6, 4), (12, 5)] {
        h.advance(Duration::from_secs(wait_s - 1));
        h.app.run_until_idle();
        assert_eq!(api.image_lists().len(), expect - 1);
        h.advance(Duration::from_secs(1));
        h.app.run_until_idle();
        assert_eq!(api.image_lists().len(), expect);
    }
    h.read(|t| {
        assert!(!t.images_pending("ds_8f2c") && t.failed_image_page("ds_8f2c").unwrap().offset == IMAGE_PAGE)
    });
    h.advance(Duration::from_secs(60));
    h.app.run_until_idle();
    assert_eq!(api.image_lists().len(), 5);
    api.clear_fail_images();
    h.drive(|t, _, cx| t.reconnected(cx));
    assert!(h.read(loaded_all));

    let (api, mut h) = big_ds();
    api.set_dataset_revision("ds_8f2c", Some("rev-1"));
    api.fail_images_from_with(
        IMAGE_PAGE,
        ApiError::new("service_unavailable", "Busy").with_status(503),
        true,
    );
    h.drive(|t, _, cx| t.ensure_dataset("ds_8f2c", cx));
    h.read(|t| assert!(t.images_pending("ds_8f2c") && t.failed_image_page("ds_8f2c").is_none()));
    let before = api.image_lists().len();
    api.set_dataset_revision("ds_8f2c", Some("rev-2"));
    h.advance(Duration::from_secs(3));
    assert!(h.read(loaded_all) && api.image_lists()[before..].first().map(|(_, q)| q.offset) == Some(0));

    let (api2, mut h2) = big_ds();
    api2.fail_images_from_with(IMAGE_PAGE, ApiError::new("http_error", "HTTP 404").with_status(404), false);
    h2.drive(|t, _, cx| t.ensure_dataset("ds_8f2c", cx));
    h2.advance(Duration::from_secs(30));
    h2.app.run_until_idle();
    assert!(
        api2.image_lists().len() == 2
            && h2.read(|t| t.failed_image_page("ds_8f2c").and_then(|f| f.error.status)) == Some(404)
    );

    for (new_rev, expected_offset) in [(None, IMAGE_PAGE), (Some("rev-2"), 0)] {
        let (api, mut h) = big_ds();
        api.set_dataset_revision("ds_8f2c", Some("rev-1"));
        api.fail_images_from_with(IMAGE_PAGE, ApiError::new("permission_denied", "Denied"), false);
        h.drive(|t, _, cx| t.ensure_dataset("ds_8f2c", cx));
        let before = api.image_lists().len();
        api.clear_fail_images();
        if let Some(rev) = new_rev {
            api.set_dataset_revision("ds_8f2c", Some(rev));
        }
        h.drive(|t, _, cx| t.retry_failed_image_page("ds_8f2c", cx));
        assert_eq!(api.image_lists()[before..].first().map(|(_, q)| q.offset), Some(expected_offset));
    }

    let (api, mut h) = big_ds();
    api.fail_images_from_with(IMAGE_PAGE, ApiError::new("dataset_not_found", "Gone"), false);
    let (first, second) = (api.hold("images"), api.hold("images"));
    h.update(|t, _, cx| t.ensure_dataset("ds_8f2c", cx));
    h.wait_for_held(&first, false, "paging first");
    drop(first);
    h.wait_for_held(&second, false, "paging second");
    h.update(|t, _, _| {
        t.store.images.remove("ds_8f2c");
    });
    drop(second);
    h.app.run_until_idle();
    h.read(|t| assert!(t.failed_image_page("ds_8f2c").is_none() && !t.images_pending("ds_8f2c")));
}

#[test]
fn failed_page_in_inspector_keeps_requested_image_and_recovers_on_retry() {
    let (api, mut h) = big_ds();
    api.fail_images_from_with(IMAGE_PAGE, ApiError::new("permission_denied", "Denied"), false);
    let want = format!("img_{}", IMAGE_PAGE + 50);
    h.drive_settle(|t, w, cx| t.open_sample("ds_8f2c".into(), want.clone(), "run_x".into(), w, cx));
    h.assert_keys(&["insp-page-retry"]);

    let (overlay_bg, accent_bg) =
        h.drive(|_, _, cx| (crate::theme::theme(cx).bg_overlay, crate::theme::theme(cx).accent_fill()));
    let (rx, ry) = {
        let scene = h.scene();
        let card = quads_in(scene, |q| q.background.solid == overlay_bg && sp(q.bounds.size.width) >= 400.)
            [0]
        .bounds;
        assert!(sp(card.origin.y) >= 0. && sp(card.origin.y + card.size.height) <= 800.);
        let retry = quads_in(scene, |q| {
            q.background.solid == accent_bg
                && sp(q.bounds.origin.y) >= sp(card.origin.y)
                && sp(q.bounds.origin.y) <= sp(card.origin.y + card.size.height)
        })
        .last()
        .unwrap()
        .bounds;
        (sp(retry.origin.x) + sp(retry.size.width) / 2., sp(retry.origin.y) + sp(retry.size.height) / 2.)
    };
    assert_eq!(h.read(|t| t.inspector.as_ref().unwrap().want.clone()), Some(want.clone()));
    api.clear_fail_images();
    h.click_n(rx, ry, 1);
    h.settle();
    h.read(|t| {
        let insp = t.inspector.as_ref().unwrap();
        assert!(
            insp.want.is_none()
                && t.filtered_image("ds_8f2c", insp.index).map(|m| m.id.as_str()) == Some(want.as_str())
        );
    });
}

#[test]
fn dataset_filters_search_sort_class_bars_inspector_shortcuts_and_grid_resize() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    h.drive_settle(|t, w, cx| {
        t.ds_search.update(cx, |i, cx| i.set_text("shapes-hard", cx));
        t.navigate(Route::Datasets, w, cx);
    });
    h.assert_keys(&["ds-format-filter", "ds-search-clear"]);
    assert!(
        h.focus_keys().iter().filter(|k| k.starts_with("ds-card-")).count() == 1
            && api
                .image_lists()
                .into_iter()
                .map(|(id, _)| id)
                .collect::<std::collections::HashSet<_>>()
                .len()
                == 1
    );

    h.activate_enter("ds-search-clear");
    h.drive(|t, w, cx| {
        assert!(t.ds_search.read(cx).text().is_empty() && t.ds_search.read(cx).focus_handle(cx).is_focused(w))
    });

    h.notify_settle(|t, cx| {
        t.focus.borrow_mut().clear();
        t.ds_search.update(cx, |i, cx| i.set_text("no-such-dataset-xyz", cx));
    });
    h.assert_keys(&["ds-filter-clear"]);
    assert!(!h.focus_keys().iter().any(|k| k.starts_with("ds-card-")));
    h.activate_enter("ds-filter-clear");
    h.drive(|t, w, cx| {
        assert!(t.ds_search.read(cx).text().is_empty() && t.ds_search.read(cx).focus_handle(cx).is_focused(w))
    });

    let ds_id = "ds_8f2c";
    h.nav(Route::Dataset(ds_id.into()));
    h.assert_keys(&["ds-img-sort"]);
    h.assert_no_keys(&["ds-img-reset"]);
    let query = file_name(&h.read(|t| t.filtered_image(ds_id, 0).unwrap().file.clone())).to_string();
    h.notify_settle(|t, cx| {
        t.ds_img_search.update(cx, |i, cx| i.set_text(query.clone(), cx));
        t.ds_img_sort = ImageSort::MostBoxes;
    });
    h.assert_keys(&["ds-img-reset"]);
    h.read(|t| assert!(t.dataset_image_filters_active(ds_id) && !t.filtered_indices(ds_id).is_empty()));
    h.activate_enter("ds-img-reset");
    h.drive(|t, _, cx| {
        assert!(
            !t.dataset_image_filters_active(ds_id)
                && t.ds_img_search.read(cx).text().is_empty()
                && t.ds_img_sort == ImageSort::Default
        )
    });

    h.notify_settle(|t, _| {
        t.ds_tab = DsTab::Statistics;
        t.focus.borrow_mut().clear();
    });
    let bar0 = format!("ds-class-bar-{ds_id}-0");
    h.assert_keys(&[&bar0]);
    h.activate_enter(&bar0);
    h.drive(|t, w, cx| {
        assert!(
            t.ds_tab == DsTab::Images
                && t.class_filter(ds_id) == Some(0)
                && t.fh("ds-class", cx).is_focused(w)
        )
    });

    let other_ds = "ds_3b91";
    h.drive_frame(|t, _, cx| {
        t.reset_dataset_image_filters(ds_id, cx);
        t.ds_img_search.update(cx, |i, cx| i.set_text(query.clone(), cx));
        t.ds_img_sort = ImageSort::NameAsc;
        t.ensure_dataset(other_ds, cx);
    });
    let other_first = h.read(|t| {
        assert_eq!((t.img_query(other_ds), t.img_sort(other_ds)), ("", ImageSort::Default));
        t.filtered_image(other_ds, 0).unwrap().id.clone()
    });
    h.drive_frame(|t, w, cx| {
        t.open_inspector(other_ds.into(), 0, w, cx);
        if let Some(i) = t.inspector.as_mut() {
            i.want = Some(other_first);
        }
        cx.notify();
    });
    h.drive_frame(|t, w, cx| {
        assert_eq!((t.img_query(ds_id), t.img_sort(ds_id)), (query.as_str(), ImageSort::NameAsc));
        t.close_inspector(w, cx);
        t.ds_img_search.update(cx, |i, cx| i.set_text("", cx));
        t.ds_img_sort = ImageSort::NameAsc;
        t.open_inspector(ds_id.into(), 0, w, cx);
    });
    let shown_before =
        h.read(|t| t.filtered_image(ds_id, t.inspector.as_ref().unwrap().index).unwrap().id.clone());
    h.notify_frame(|t, _| {
        if let Some(Load::Ready(imgs)) = t.store.images.get_mut(ds_id) {
            let mut ahead = imgs[0].clone();
            (ahead.id, ahead.file) = ("img_aaa_new_page".into(), "images/train/000000_aaa_first.jpg".into());
            imgs.push(ahead);
        }
    });
    h.read(|t| {
        let idx = t.inspector.as_ref().unwrap().index;
        assert!(idx > 0 && t.filtered_image(ds_id, idx).unwrap().id == shown_before);
    });

    // Grid resize schedules one follow-up frame; inspector B/L/click-to-zoom/Try in Playground.
    let mut h = AppHarness::open();
    h.nav(Route::Dataset(ds_id.into()));
    let w0 = h.read(|t| f32::from(t.grid_width.get()));
    assert!(w0 > 950.);
    h.app.resize_window(h.window.into(), size(px(960.), px(620.)));
    h.frame();
    assert!(h.read(|t| f32::from(t.grid_width.get())) < w0 - 100. && h.app.wants_frame(h.window.into()));
    h.frame();
    assert!(!h.app.wants_frame(h.window.into()));
    h.app.resize_window(h.window.into(), size(px(1280.), px(800.)));
    h.frame();

    let img_id = h.drive_frame(|t, w, cx| {
        let (idx, meta) = t
            .store
            .images
            .get(ds_id)
            .and_then(|l| l.ready())
            .unwrap()
            .iter()
            .enumerate()
            .find(|(_, m)| !m.boxes.is_empty())
            .unwrap();
        let id = meta.id.clone();
        t.open_inspector(ds_id.into(), idx, w, cx);
        id
    });
    for (key, boxes, labels) in
        [("b", false, true), ("ctrl-b", false, true), ("l", true, true), ("l", true, false)]
    {
        h.key_down(key);
        h.read(|t| {
            let i = t.inspector.as_ref().unwrap();
            assert_eq!((i.boxes, i.labels), (boxes, labels));
        });
    }
    h.activate_enter("insp-box-0");
    h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert!(i.zoom > 1.0 && i.focused_box == Some(0));
    });
    h.key_down("enter");
    h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert!(i.zoom == 1.0 && i.pan == (0., 0.) && i.focused_box.is_none());
    });
    h.activate_enter("insp-playground");
    h.frame();
    h.read(|t| {
        assert!(
            t.inspector.is_none()
                && t.route == Route::Playground
                && matches!(&t.play_image.as_ref().unwrap().input, PredictInput::Dataset { dataset_id, image_id } if dataset_id == ds_id && image_id == &img_id)
        )
    });
}
