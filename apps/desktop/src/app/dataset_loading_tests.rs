//! Dataset loading, large-page paging & backoff recovery, inspector page-error retry,
//! preview cards, warnings, card health badges, and stale read/forget/reconnect guards.

use std::sync::Arc;

use super::data::IMAGE_PAGE;
use super::previews::PREVIEW_PAGE;
use super::test_helpers::{AppHarness, down_err, is_ready, quads_in, rect_of, sec, sp, sprites_in};
use super::{DsTab, FoloApp, Route, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{ApiError, ImageQuery, IssueCounts, Label, Split, SplitsExt};
use crate::store::{ImgKey, ImgKind, Load};
use crate::ui::Tone;

const BIG_ID: &str = "ds_8f2c";

fn loaded_all(t: &FoloApp) -> bool {
    matches!((t.img_len(BIG_ID), t.ds_total(BIG_ID)), (Some(n), Some(total)) if n == total)
        && !t.images_pending(BIG_ID)
        && t.failed_image_page(BIG_ID).is_none()
}
fn fail_p2(api: &MockBackend, code: &'static str, msg: &'static str, transient: bool) {
    api.fail_images_from_with(IMAGE_PAGE, ApiError::new(code, msg), transient);
}

#[test]
fn large_dataset_paging_retries_sample_jump_and_card_previews() {
    let (_, mut h) = AppHarness::open_big_ds(BIG_ID, 100_000);
    h.drive(|t, _, cx| t.ensure_dataset(BIG_ID, cx));
    h.drive(|t, _, _| {
        let ds = t.ds(BIG_ID).clone();
        assert_eq!(t.img_len(BIG_ID), Some(ds.splits.total()));
        t.ds_split = Some(Split::Val);
        assert_eq!(t.filtered_indices(BIG_ID).len() as u64, ds.splits.val);
    });

    let (api, mut h) = AppHarness::open_big_ds(BIG_ID, 25_000);
    let second =
        h.hold_two(&api, "images", false, |h| h.update(|t, _, cx| t.ensure_dataset(BIG_ID, cx)), "img");
    h.update(|t, _, cx| {
        assert!(t.img_len(BIG_ID) == Some(u64::from(IMAGE_PAGE)) && t.images_pending(BIG_ID));
        t.store.images.remove(BIG_ID);
        t.ensure_dataset(BIG_ID, cx);
    });
    h.release(second);
    h.read(|t| {
        assert_eq!(
            t.img_len(BIG_ID).expect("loaded images after releasing held page"),
            t.ds_total(BIG_ID).expect("loaded dataset summary after releasing held page")
        );
        assert!(!t.images_pending(BIG_ID));
    });

    for remove_mid in [false, true] {
        let (api, mut h) = AppHarness::open_big_ds(BIG_ID, 25_000);
        api.fail_images_once_from(IMAGE_PAGE);
        h.drive(|t, _, cx| t.ensure_dataset(BIG_ID, cx));
        h.drive(|t, _, _| {
            assert!(t.img_len(BIG_ID) == Some(u64::from(IMAGE_PAGE)) && t.images_pending(BIG_ID));
            if remove_mid {
                t.store.images.remove(BIG_ID);
            }
        });
        if remove_mid {
            api.fail_images_once_from(IMAGE_PAGE);
        }
        h.advance(sec(5));
        h.read(|t| {
            assert!(!t.images_pending(BIG_ID));
            if remove_mid {
                assert!(!t.store.images.contains_key(BIG_ID));
            } else {
                assert_eq!(
                    t.img_len(BIG_ID).expect("loaded images after transient failure retry"),
                    t.ds_total(BIG_ID).expect("loaded dataset summary after transient failure retry")
                );
            }
        });
    }

    let (api, mut h) = AppHarness::open_big_ds(BIG_ID, 25_000);
    h.drive(|t, _, cx| t.ensure_dataset(BIG_ID, cx));
    let want = format!("img_{}", h.read(|t| t.ds_total(BIG_ID).unwrap()));
    h.drive(|t, _, _| t.store.images.remove(BIG_ID));
    let want_c = want.clone();
    let second = h.hold_two(
        &api,
        "images",
        false,
        |h| h.update(|t, w, cx| t.open_sample(BIG_ID.into(), want_c, "run_x".into(), w, cx)),
        "smp",
    );
    h.frame();
    assert_eq!(h.update(|t, _, _| t.inspector.as_ref().unwrap().want.clone()), Some(want.clone()));
    h.release(second);
    h.frame();
    h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert!(
            i.want.is_none()
                && t.filtered_image(BIG_ID, i.index).map(|m| m.id.as_str()) == Some(want.as_str())
        );
    });

    let (api, mut h) = AppHarness::open_big_ds(BIG_ID, 25_000);
    let asked = || -> Vec<ImageQuery> {
        api.image_lists().into_iter().filter(|(d, _)| d == BIG_ID).map(|(_, q)| q).collect()
    };
    let preview = ImageQuery { limit: PREVIEW_PAGE, ..Default::default() };
    h.nav(Route::Datasets);
    assert_eq!(asked(), vec![preview.clone()]);
    h.check(|t| t.card_images(BIG_ID, 4).len() == 4 && t.img_len(BIG_ID).is_none());
    h.nav(Route::Dataset(BIG_ID.into()));
    let total = h.read(|t| {
        let total = t.store.dataset_summary(BIG_ID).unwrap().splits.total();
        assert!(t.img_len(BIG_ID) == Some(total) && !t.images_pending(BIG_ID));
        total
    });
    let pages = total.div_ceil(u64::from(IMAGE_PAGE)) as usize;
    assert!(asked().len() == 1 + pages && asked()[1].offset == 0);
    h.nav(Route::Datasets);
    assert_eq!(asked().len(), 1 + pages);
    h.check(|t| t.img_len(BIG_ID) == Some(total) && t.card_images(BIG_ID, 4).len() == 4);

    let api = Arc::new(
        MockBackend::new(4200, true)
            .with_background_first("ds_c07a", 30)
            .with_background_first("ds_5e21", 40),
    );
    let mut h = AppHarness::open_with(api.clone());
    h.nav(Route::Datasets);
    let lists = api.image_lists();
    h.read(|t| {
        for d in t.ds_list() {
            let qs: Vec<_> = lists.iter().filter(|(id, _)| id == &d.id).map(|(_, q)| q).collect();
            assert!(qs == vec![&preview] && !t.store.images.contains_key(d.id.as_str()));
        }
        assert!(
            t.store.dataset_summary(BIG_ID).map(|d| d.splits.total()) == Some(1_000)
                && t.card_images(BIG_ID, 4).len() == 4
        );
        let mixed = t.card_images("ds_c07a", 4);
        let boxed = mixed.iter().take_while(|m| !m.boxes.is_empty()).count();
        assert!(
            (1..4).contains(&boxed) && mixed.len() == 4 && mixed[boxed..].iter().all(|m| m.boxes.is_empty())
        );
        let bare = t.card_images("ds_5e21", 4);
        assert!(bare.len() == 4 && bare.iter().all(|m| m.boxes.is_empty()));
    });
}

#[test]
fn later_page_errors_backoff_revision_revalidation_mid_paging_drop_and_inspector_retry() {
    let (api, mut h) = AppHarness::open_big_ds(BIG_ID, 25_000);
    fail_p2(&api, "permission_denied", "Denied", false);
    h.nav(Route::Dataset(BIG_ID.into()));
    h.assert_keys(&["ds-page-retry"]);
    let calls = api.image_lists().len();
    h.read(|t| {
        let f = t.failed_image_page(BIG_ID).unwrap();
        assert!(t.imgs(BIG_ID).len() == IMAGE_PAGE as usize && !t.images_pending(BIG_ID));
        assert_eq!((f.offset, f.error.code.as_str()), (IMAGE_PAGE, "permission_denied"));
    });
    h.advance(sec(60));
    assert_eq!(api.image_lists().len(), calls);
    api.clear_fail_images();
    h.drive(|t, _, cx| t.retry_failed_image_page(BIG_ID, cx));
    h.check(loaded_all);

    let (api, mut h) = AppHarness::open_big_ds(BIG_ID, 25_000);
    api.fail_images_from_with(IMAGE_PAGE, down_err(), false);
    h.drive(|t, _, cx| t.ensure_dataset(BIG_ID, cx));
    assert_eq!(api.image_lists().len(), 2);
    for (wait_s, expect) in [(3u64, 3usize), (6, 4), (12, 5)] {
        h.advance_idle(sec(wait_s - 1));
        assert_eq!(api.image_lists().len(), expect - 1);
        h.advance_idle(sec(1));
        assert_eq!(api.image_lists().len(), expect);
    }
    h.check(|t| !t.images_pending(BIG_ID) && t.failed_image_page(BIG_ID).unwrap().offset == IMAGE_PAGE);
    h.advance_idle(sec(60));
    assert_eq!(api.image_lists().len(), 5);
    api.clear_fail_images();
    h.drive(|t, _, cx| t.reconnected(cx));
    h.check(loaded_all);

    let (api, mut h) = AppHarness::open_big_ds(BIG_ID, 25_000);
    api.set_dataset_revision(BIG_ID, Some("rev-1"));
    api.fail_images_from_with(
        IMAGE_PAGE,
        ApiError::new("service_unavailable", "Busy").with_status(503),
        true,
    );
    h.drive(|t, _, cx| t.ensure_dataset(BIG_ID, cx));
    h.check(|t| t.images_pending(BIG_ID) && t.failed_image_page(BIG_ID).is_none());
    let before = api.image_lists().len();
    api.set_dataset_revision(BIG_ID, Some("rev-2"));
    h.advance(sec(3));
    h.check(loaded_all);
    assert_eq!(api.image_lists()[before..].first().map(|(_, q)| q.offset), Some(0));

    let (api2, mut h2) = AppHarness::open_big_ds(BIG_ID, 25_000);
    api2.fail_images_from_with(IMAGE_PAGE, ApiError::new("http_error", "HTTP 404").with_status(404), false);
    h2.drive(|t, _, cx| t.ensure_dataset(BIG_ID, cx));
    h2.advance_idle(sec(30));
    assert_eq!(api2.image_lists().len(), 2);
    h2.check_eq(|t| t.failed_image_page(BIG_ID).and_then(|f| f.error.status), Some(404));

    for (new_rev, expected_offset) in [(None, IMAGE_PAGE), (Some("rev-2"), 0)] {
        let (api, mut h) = AppHarness::open_big_ds(BIG_ID, 25_000);
        api.set_dataset_revision(BIG_ID, Some("rev-1"));
        fail_p2(&api, "permission_denied", "Denied", false);
        h.drive(|t, _, cx| t.ensure_dataset(BIG_ID, cx));
        let before = api.image_lists().len();
        api.clear_fail_images();
        if let Some(rev) = new_rev {
            api.set_dataset_revision(BIG_ID, Some(rev));
        }
        h.drive(|t, _, cx| t.retry_failed_image_page(BIG_ID, cx));
        assert_eq!(api.image_lists()[before..].first().map(|(_, q)| q.offset), Some(expected_offset));
    }

    let (api, mut h) = AppHarness::open_big_ds(BIG_ID, 25_000);
    fail_p2(&api, "dataset_not_found", "Gone", false);
    let second =
        h.hold_two(&api, "images", false, |h| h.update(|t, _, cx| t.ensure_dataset(BIG_ID, cx)), "paging");
    h.update(|t, _, _| t.store.images.remove(BIG_ID));
    h.release(second);
    h.check(|t| t.failed_image_page(BIG_ID).is_none() && !t.images_pending(BIG_ID));

    // Inspector keeps requested image on failed page and recovers on Retry button click.
    let (api, mut h) = AppHarness::open_big_ds(BIG_ID, 25_000);
    fail_p2(&api, "permission_denied", "Denied", false);
    let want = format!("img_{}", IMAGE_PAGE + 50);
    h.drive_settle(|t, w, cx| t.open_sample(BIG_ID.into(), want.clone(), "run_x".into(), w, cx));
    h.assert_keys(&["insp-page-retry"]);
    let (ov_bg, acc_bg) =
        h.drive(|_, _, cx| (crate::theme::theme(cx).bg_overlay, crate::theme::theme(cx).accent_fill()));
    let (rx, ry) = {
        let sc = h.scene();
        let card = quads_in(sc, |q| q.background.solid == ov_bg && sp(q.bounds.size.width) >= 400.)[0].bounds;
        let (_, cy0, _, cy1) = rect_of(card);
        assert!(cy0 >= 0. && cy1 <= 800.);
        let retry =
            quads_in(sc, |q| q.background.solid == acc_bg && (cy0..=cy1).contains(&sp(q.bounds.origin.y)))
                .last()
                .unwrap()
                .bounds;
        (sp(retry.center().x), sp(retry.center().y))
    };
    h.check_eq(|t| t.inspector.as_ref().unwrap().want.clone(), Some(want.clone()));
    api.clear_fail_images();
    h.click_n(rx, ry, 1);
    h.settle();
    h.read(|t| {
        let insp = t.inspector.as_ref().unwrap();
        assert!(
            insp.want.is_none()
                && t.filtered_image(BIG_ID, insp.index).map(|m| m.id.as_str()) == Some(want.as_str())
        );
    });
}

#[test]
fn dataset_warnings_synth_tabs_card_folder_health_and_last_known_counts() {
    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
        let mut ds = t.ds_list()[0].clone();
        (ds.id, ds.name, ds.splits) = ("ds_0000".into(), "broken".into(), Default::default());
        t.dataset_added(ds, "Added", cx);
        let toast = t.toasts.last().unwrap();
        assert!(
            toast.tone == Tone::Warning
                && toast.action.is_some()
                && toast.title.as_ref() == "broken has no usable images"
        );
    });

    let before = h.read(|t| t.toasts.len());
    h.drive(|t, w, cx| {
        t.server_mode = ServerMode::Local;
        t.open_synth(w, cx);
        t.dismiss(w, cx);
    });
    h.check_eq(|t| t.toasts.len(), before);
    h.drive(|t, w, cx| {
        t.open_synth(w, cx);
        let f = t.synth.as_mut().unwrap();
        (f.submitting, f.sent_name) = (true, "shapes-sent".into());
        let name = f.name.clone();
        t.set_text(&name, "other", cx);
        t.dismiss(w, cx);
        assert!(
            t.synth.is_none()
                && t.toasts.last().unwrap().title.as_ref() == "Generating shapes-sent in the background"
        );
    });
    h.check_eq(|t| t.toasts.len(), before + 1);

    h.nav(Route::Dataset("ds_3b91".into()));
    h.assert_keys(&["ds-tab-0", "ds-tab-1", "ds-split", "ds-class", "ds-boxes", "ds-size", "ds-fit"]);
    assert!(
        !h.focus_keys().iter().any(|k| k == "ds-tile" || k.starts_with("ds-class-") || k == "ds-empty-tile")
    );
    h.notify_settle(|t, _| t.ds_tab = DsTab::Statistics);
    h.assert_keys(&["ds-empty-tile", "ds-health"]);
    h.notify_settle(|t, _| (t.ds_tab, t.ds_empty_of) = (DsTab::Images, Some("ds_3b91".into())));
    h.assert_keys(&["ds-empty-chip"]);

    let clean_id = h.read(|t| t.ds_list().iter().find(|d| d.id != "ds_3b91").unwrap().id.clone());
    h.nav(Route::Dataset(clean_id.clone()));
    h.check(|t| {
        t.ds(&clean_id).stats.as_ref().map(|s| s.broken_labels) == Some(0)
            && t.store.issues.contains_key(&clean_id)
    });

    // Card follows its folder away & back and paints full tooltip.
    let (api, mut h) = AppHarness::open_mock();
    let (id, format) = h.read(|t| (t.ds_list()[0].id.clone(), Label::label(&t.ds_list()[0].format)));
    let card = |h: &mut AppHarness| {
        h.settle();
        h.read(|t| t.dataset_card_badge(t.store.dataset_summary(&id).unwrap()))
    };
    let warning_badges = |h: &mut AppHarness| {
        let fill = h.drive_settle(|t, w, cx| {
            t.navigate(Route::Datasets, w, cx);
            crate::theme::theme(cx).warning_muted
        });
        h.settle();
        quads_in(h.scene(), |q| q.background.solid == fill).len()
    };
    h.nav(Route::Overview);
    assert_eq!(card(&mut h), (format, Tone::Neutral, None));
    let healthy = warning_badges(&mut h);

    api.break_dataset(&id, "path_not_found", "Dataset folder not found: D:/data/shapes");
    h.nav(Route::Datasets);
    h.nav(Route::Overview);
    assert_eq!(
        card(&mut h),
        ("Folder missing", Tone::Warning, Some("Dataset folder not found: D:/data/shapes".into()))
    );
    assert_eq!(warning_badges(&mut h), healthy + 1);

    h.nav(Route::Dataset(id.clone()));
    h.assert_keys(&["ds-problem-retry", "ds-problem-delete"]);
    h.assert_no_keys(&["ds-detail-retry-settings"]);

    api.mend_dataset(&id);
    h.notify_settle(|t, _| {
        t.ds_recheck.insert(id.clone());
    });
    h.check(|t| is_ready(&t.store.dataset, &id));
    h.nav(Route::Overview);
    assert!(card(&mut h) == (format, Tone::Neutral, None) && warning_badges(&mut h) == healthy);

    api.break_dataset(&id, "invalid_dataset", "no images found");
    h.nav(Route::Datasets);
    h.nav(Route::Overview);
    assert_eq!(card(&mut h).0, "Can't read");

    let tip_glyphs = |h: &mut AppHarness, why: &str| -> i64 {
        api.break_dataset(&id, "path_not_found", why);
        h.nav(Route::Overview);
        h.nav(Route::Datasets);
        let count = |h: &mut AppHarness, focused: bool| {
            h.drive_settle(|t, w, cx| {
                t.kb = focused;
                t.focus_key(&format!("ds-card-{id}"), w, cx);
                cx.notify();
            });
            sprites_in(h.scene(), |_| true).len() as i64
        };
        let plain = count(h, false);
        count(h, true) - plain
    };
    let (short, extra) = ("Dataset folder not found: D:/data/shapes", " (moved to the recycle bin)");
    let (ts, tl) = (tip_glyphs(&mut h, short), tip_glyphs(&mut h, &format!("{short}{extra}")));
    assert!(
        ts > short.len() as i64 / 2 && tl - ts == extra.chars().filter(|c| !c.is_whitespace()).count() as i64
    );

    // Fresh app: missing folder counts only as last known.
    let (api, mut h) = AppHarness::open_mock();
    let (id, all, its) = h.read(|t| {
        let l = t.ds_list();
        (l[0].id.clone(), l.iter().map(|d| d.splits.total()).sum::<u64>(), l[0].splits.total())
    });
    h.nav(Route::Datasets);
    let facts = |h: &mut AppHarness| {
        h.read(|t| {
            let l = t.ds_list();
            let d = l.iter().find(|d| d.id == id).unwrap();
            (t.datasets_subtitle(l), crate::screens::overview::card_facts(d, t.dataset_unreadable(&id)))
        })
    };
    let (header, cf) = facts(&mut h);
    assert!(header.ends_with(&crate::ui::counted(all, "image", "images")) && !cf.contains("last known"));
    api.break_dataset(&id, "path_not_found", "Dataset folder not found: D:/data/shapes");
    h.nav(Route::Overview);
    h.nav(Route::Datasets);
    let (header, cf) = facts(&mut h);
    assert!(header.ends_with(&crate::ui::counted(all - its, "image", "images")));
    assert!(cf.starts_with(&format!("{} (last known) · ", crate::ui::counted(its, "image", "images"))));
}

#[test]
fn stale_dataset_reads_relists_issue_checks_pixel_forgets_and_reconnect_rechecks() {
    for first_broken in [true, false] {
        let (api, mut h) = AppHarness::open_mock();
        let id = h.first_ds();
        h.drive_settle(|t, _, cx| t.ensure_dataset(&id, cx));
        let set = |b: bool| {
            if b { api.break_dataset(&id, "path_not_found", "missing") } else { api.mend_dataset(&id) }
        };
        set(first_broken);
        let first = h.hold_step(&api, "dataset", |t, _, cx| {
            t.ds_recheck.insert(id.clone());
            t.ensure_dataset(&id, cx);
        });
        set(!first_broken);
        h.step_held(1, |t, _, cx| {
            t.ds_recheck.insert(id.clone());
            t.ensure_dataset(&id, cx);
        });
        let is_err =
            |h: &mut AppHarness| h.update(|t, _, _| t.store.dataset.get(&id).map(|l| l.error().is_some()));
        assert_eq!(is_err(&mut h), Some(!first_broken));
        h.release(first);
        assert_eq!(is_err(&mut h), Some(!first_broken));
    }

    let mut h = AppHarness::open();
    let id = h.first_ds();
    h.drive(|t, _, cx| t.ensure_dataset(&id, cx));
    let total = h.drive(|t, _, _| {
        let real = t.ds(&id).clone();
        let mut old = real.clone();
        old.splits.train += 1;
        t.store.dataset.insert(id.clone(), Load::Ready(old));
        let list = t.imgs_mut(&id);
        let extra = list.last().cloned().unwrap();
        list.push(extra);
        t.store.issues.insert(id.clone(), Load::Failed(ApiError::new("old", "old")));
        real.splits.total()
    });
    h.nav(Route::Datasets);
    h.check(|t| t.ds_total(&id) == Some(total) && !t.store.images.contains_key(&id));
    h.check(|t| t.store.issues.get(&id).is_none_or(|l| l.error().is_none_or(|e| e.code != "old")));
    h.nav(Route::Dataset(id.clone()));
    h.check_eq(|t| t.img_len(&id), Some(total));

    let (api, mut h) = AppHarness::open_mock();
    let id = "ds_3b91";
    h.settle();
    let old = h.hold_step(&api, "issues", |t, _, cx| {
        t.store.issues.remove(id);
        t.ensure_issues(id, cx);
    });
    h.step_held(1, |t, _, cx| {
        t.forget_dataset_contents(id, cx);
        t.ensure_issues(id, cx);
    });
    assert!(h.update(|t, _, _| is_ready(&t.store.issues, id)));
    h.update(|t, _, _| t.store.issues.insert(id.into(), Load::Ready(IssueCounts::default())));
    h.release(old);
    assert_eq!(h.update(|t, _, _| t.store.issues.get(id).and_then(|l| l.ready()).map(|c| c.error)), Some(0));

    let key = ImgKey { dataset: id.into(), image: "img_1".into(), kind: ImgKind::Thumb };
    let (a, b) = (api.hold("pixels ds_3b91 img_1"), api.hold("pixels ds_3b91 img_1"));
    h.step_held(1, |t, _, cx| {
        t.forget_dataset_contents(id, cx);
        assert!(t.image(id, "img_1", ImgKind::Thumb, cx).is_none());
    });
    a.wait_held();
    h.step_held(2, |t, _, cx| {
        t.forget_dataset_contents(id, cx);
        assert!(t.image(id, "img_1", ImgKind::Thumb, cx).is_none());
    });
    b.wait_held();
    drop(a);
    h.app.run_until_held(1);
    assert_eq!(h.update(|t, _, _| t.slot_state(&key)), "loading");
    h.release(b);
    assert_eq!(h.update(|t, _, _| t.slot_state(&key)), "ready");

    h.drive(|t, _, cx| {
        t.store.dataset.insert(id.into(), Load::Failed(down_err()));
        t.ds_recheck.insert(id.into());
        t.reconnected(cx);
        let before = t.ds_read_seq;
        t.ensure_dataset(id, cx);
        assert!(t.ds_read_seq == before + 1 && !t.ds_recheck.contains(id));
    });
    h.check(|t| is_ready(&t.store.dataset, id));
}
