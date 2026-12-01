//! Datasets as a person meets them: large pages, preview cards, warnings, tabs, card health, and stale reads.

use std::sync::Arc;
use std::time::Duration;

use super::data::IMAGE_PAGE;
use super::previews::PREVIEW_PAGE;
use super::test_helpers::{AppHarness, down_err, quads_in, sprites_in};
use super::{DsTab, FoloApp, Route, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{ApiError, ImageQuery, IssueCounts, Label, Split, SplitsExt};
use crate::store::{ImgKey, ImgKind, ImgSlot, Load};
use crate::ui::Tone;

fn big_ds(extra_val: usize) -> (Arc<MockBackend>, AppHarness) {
    let api = Arc::new(MockBackend::new(4200, true).with_more_val_images("ds_8f2c", extra_val));
    (api.clone(), AppHarness::open_with(api))
}
fn img_len(t: &FoloApp, id: &str) -> Option<u64> {
    t.store.images.get(id).and_then(|l| l.ready()).map(|v| v.len() as u64)
}
fn ds_total(t: &FoloApp, id: &str) -> Option<u64> {
    t.store.dataset.get(id).and_then(|l| l.ready()).map(|d| d.splits.total())
}

#[test]
fn large_dataset_paging_retries_sample_jump_and_card_previews() {
    let (_, mut h) = big_ds(100_000);
    h.drive(|t, _, cx| t.ensure_dataset("ds_8f2c", cx));
    h.drive(|t, _, _| {
        let ds = t.store.dataset.get("ds_8f2c").and_then(|l| l.ready()).cloned().unwrap();
        assert_eq!(img_len(t, "ds_8f2c"), Some(ds.splits.total()));
        t.ds_split = Some(Split::Val);
        assert_eq!(t.filtered_indices("ds_8f2c").len() as u64, ds.splits.val);
    });

    let (api, mut h) = big_ds(25_000);
    let (first, second) = (api.hold("images"), api.hold("images"));
    h.update(|t, _, cx| t.ensure_dataset("ds_8f2c", cx));
    h.wait_for_held(&first, false, "first image page");
    drop(first);
    h.wait_for_held(&second, false, "second image page");
    h.update(|t, _, cx| {
        assert!(img_len(t, "ds_8f2c") == Some(u64::from(IMAGE_PAGE)) && t.images_pending("ds_8f2c"));
        t.store.images.remove("ds_8f2c");
        t.ensure_dataset("ds_8f2c", cx);
    });
    drop(second);
    h.app.run_until_idle();
    h.read(|t| {
        assert_eq!(img_len(t, "ds_8f2c").unwrap(), ds_total(t, "ds_8f2c").unwrap());
        assert!(!t.images_pending("ds_8f2c"));
    });

    for remove_mid in [false, true] {
        let (api, mut h) = big_ds(25_000);
        api.fail_images_once_from(IMAGE_PAGE);
        h.drive(|t, _, cx| t.ensure_dataset("ds_8f2c", cx));
        h.drive(|t, _, _| {
            assert!(img_len(t, "ds_8f2c") == Some(u64::from(IMAGE_PAGE)) && t.images_pending("ds_8f2c"));
            if remove_mid {
                t.store.images.remove("ds_8f2c");
            }
        });
        if remove_mid {
            api.fail_images_once_from(IMAGE_PAGE);
        }
        h.advance(Duration::from_secs(5));
        h.read(|t| {
            assert!(!t.images_pending("ds_8f2c"));
            if remove_mid {
                assert!(!t.store.images.contains_key("ds_8f2c"));
            } else {
                assert_eq!(img_len(t, "ds_8f2c").unwrap(), ds_total(t, "ds_8f2c").unwrap());
            }
        });
    }

    let (api, mut h) = big_ds(25_000);
    h.drive(|t, _, cx| t.ensure_dataset("ds_8f2c", cx));
    let want = format!("img_{}", h.read(|t| ds_total(t, "ds_8f2c").unwrap()));
    h.drive(|t, _, _| t.store.images.remove("ds_8f2c"));
    let (first, second) = (api.hold("images"), api.hold("images"));
    h.update(|t, w, cx| t.open_sample("ds_8f2c".into(), want.clone(), "run_x".into(), w, cx));
    h.wait_for_held(&first, false, "sample first");
    drop(first);
    h.wait_for_held(&second, false, "sample second");
    h.frame();
    h.update(|t, _, _| assert_eq!(t.inspector.as_ref().unwrap().want.as_deref(), Some(want.as_str())));
    drop(second);
    h.app.run_until_idle();
    h.frame();
    h.read(|t| {
        let i = t.inspector.as_ref().unwrap();
        assert!(
            i.want.is_none()
                && t.filtered_image("ds_8f2c", i.index).map(|m| m.id.as_str()) == Some(want.as_str())
        );
    });

    let (api, mut h) = big_ds(25_000);
    let asked = || -> Vec<ImageQuery> {
        api.image_lists().into_iter().filter(|(d, _)| d == "ds_8f2c").map(|(_, q)| q).collect()
    };
    let preview = ImageQuery { limit: PREVIEW_PAGE, ..Default::default() };
    h.nav(Route::Datasets);
    assert_eq!(asked(), vec![preview.clone()]);
    h.read(|t| assert!(t.card_images("ds_8f2c", 4).len() == 4 && img_len(t, "ds_8f2c").is_none()));
    h.nav(Route::Dataset("ds_8f2c".into()));
    let total = h.read(|t| {
        let total = t.store.dataset_summary("ds_8f2c").unwrap().splits.total();
        assert!(img_len(t, "ds_8f2c") == Some(total) && !t.images_pending("ds_8f2c"));
        total
    });
    let pages = total.div_ceil(u64::from(IMAGE_PAGE)) as usize;
    assert!(asked().len() == 1 + pages && asked()[1].offset == 0);
    h.nav(Route::Datasets);
    assert!(
        asked().len() == 1 + pages
            && h.read(|t| img_len(t, "ds_8f2c") == Some(total) && t.card_images("ds_8f2c", 4).len() == 4)
    );

    let api = Arc::new(
        MockBackend::new(4200, true)
            .with_background_first("ds_c07a", 30)
            .with_background_first("ds_5e21", 40),
    );
    let mut h = AppHarness::open_with(api.clone());
    h.nav(Route::Datasets);
    let lists = api.image_lists();
    h.read(|t| {
        for d in t.store.datasets.ready().unwrap() {
            assert!(
                lists.iter().filter(|(id, _)| id == &d.id).map(|(_, q)| q).collect::<Vec<_>>()
                    == vec![&preview]
                    && !t.store.images.contains_key(d.id.as_str())
            );
        }
        assert!(
            t.store.dataset_summary("ds_8f2c").map(|d| d.splits.total()) == Some(1_000)
                && t.card_images("ds_8f2c", 4).len() == 4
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
fn dataset_warnings_background_synth_tabs_and_clean_health_summary() {
    let mut h = AppHarness::open();
    h.drive(|t, _, cx| {
        let mut ds = t.store.datasets.ready().unwrap()[0].clone();
        (ds.id, ds.name, ds.splits) = ("ds_0000".into(), "broken".into(), Default::default());
        t.dataset_added(ds, "Added", cx);
        let toast = t.toasts.last().unwrap();
        assert!(
            toast.tone == Tone::Warning
                && toast.title.as_ref() == "broken has no usable images"
                && toast.action.is_some()
        );
    });

    let before = h.read(|t| t.toasts.len());
    h.drive(|t, w, cx| {
        t.server_mode = ServerMode::Local;
        t.open_synth(w, cx);
        t.dismiss(w, cx);
    });
    assert_eq!(h.read(|t| t.toasts.len()), before);
    h.drive(|t, w, cx| {
        t.open_synth(w, cx);
        let f = t.synth.as_mut().unwrap();
        (f.submitting, f.sent_name) = (true, "shapes-sent".into());
        f.name.update(cx, |i, cx| i.set_text("other", cx));
        t.dismiss(w, cx);
        assert!(
            t.synth.is_none()
                && t.toasts.last().unwrap().title.as_ref() == "Generating shapes-sent in the background"
        );
    });
    assert_eq!(h.read(|t| t.toasts.len()), before + 1);

    h.nav(Route::Dataset("ds_3b91".into()));
    h.assert_keys(&["ds-tab-0", "ds-tab-1", "ds-split", "ds-class", "ds-boxes", "ds-size", "ds-fit"]);
    assert!(
        !h.focus_keys().iter().any(|k| k == "ds-tile" || k.starts_with("ds-class-") || k == "ds-empty-tile")
    );
    h.notify_settle(|t, _| t.ds_tab = DsTab::Statistics);
    h.assert_keys(&["ds-empty-tile", "ds-health"]);
    h.notify_settle(|t, _| (t.ds_tab, t.ds_empty_of) = (DsTab::Images, Some("ds_3b91".into())));
    h.assert_keys(&["ds-empty-chip"]);

    let clean_id =
        h.read(|t| t.store.datasets.ready().unwrap().iter().find(|d| d.id != "ds_3b91").unwrap().id.clone());
    h.nav(Route::Dataset(clean_id.clone()));
    h.read(|t| {
        let broken = t
            .store
            .dataset
            .get(&clean_id)
            .and_then(|l| l.ready())
            .and_then(|d| d.stats.as_ref())
            .map(|s| s.broken_labels);
        assert!(broken == Some(0) && t.store.issues.contains_key(&clean_id));
    });
}

#[test]
fn a_dataset_card_follows_its_folder_away_and_back() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let (id, format) = h.read(|t| {
        let d = &t.store.datasets.ready().unwrap()[0];
        (d.id.clone(), Label::label(&d.format))
    });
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
    assert!(
        card(&mut h)
            == ("Folder missing", Tone::Warning, Some("Dataset folder not found: D:/data/shapes".into()))
            && warning_badges(&mut h) == healthy + 1
    );

    h.nav(Route::Dataset(id.clone()));
    h.assert_keys(&["ds-problem-retry", "ds-problem-delete"]);
    h.assert_no_keys(&["ds-detail-retry-settings"]);

    api.mend_dataset(&id);
    h.notify_settle(|t, _| {
        t.ds_recheck.insert(id.clone());
    });
    assert!(h.read(|t| t.store.dataset.get(&id).is_some_and(|l| l.ready().is_some())));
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
}

#[test]
fn a_dataset_whose_folder_is_gone_counts_only_as_last_known() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let (id, all, its) = h.read(|t| {
        let l = t.store.datasets.ready().unwrap();
        (l[0].id.clone(), l.iter().map(|d| d.splits.total()).sum::<u64>(), l[0].splits.total())
    });
    h.nav(Route::Datasets);
    let facts = |h: &mut AppHarness| {
        h.read(|t| {
            let l = t.store.datasets.ready().unwrap();
            (
                t.datasets_subtitle(l),
                crate::screens::overview::card_facts(
                    l.iter().find(|d| d.id == id).unwrap(),
                    t.dataset_unreadable(&id),
                ),
            )
        })
    };
    let (header, card) = facts(&mut h);
    assert!(header.ends_with(&crate::ui::counted(all, "image", "images")) && !card.contains("last known"));
    api.break_dataset(&id, "path_not_found", "Dataset folder not found: D:/data/shapes");
    h.nav(Route::Overview);
    h.nav(Route::Datasets);
    let (header, card) = facts(&mut h);
    assert!(
        header.ends_with(&crate::ui::counted(all - its, "image", "images"))
            && card.starts_with(&format!("{} (last known) · ", crate::ui::counted(its, "image", "images")))
    );
}

#[test]
fn an_older_dataset_read_answering_last_never_overwrites_a_newer_one() {
    for first_broken in [true, false] {
        let api = Arc::new(MockBackend::new(4200, true));
        let mut h = AppHarness::open_with(api.clone());
        let id = h.first_ds();
        h.drive_settle(|t, _, cx| t.ensure_dataset(&id, cx));
        let set = |b: bool| {
            if b {
                api.break_dataset(&id, "path_not_found", "missing");
            } else {
                api.mend_dataset(&id);
            }
        };
        set(first_broken);
        let first = api.hold("dataset");
        h.step_held(1, |t, _, cx| {
            t.ds_recheck.insert(id.clone());
            t.ensure_dataset(&id, cx);
        });
        first.wait_held();
        set(!first_broken);
        h.step_held(1, |t, _, cx| {
            t.ds_recheck.insert(id.clone());
            t.ensure_dataset(&id, cx);
        });
        let is_err =
            |h: &mut AppHarness| h.update(|t, _, _| t.store.dataset.get(&id).map(|l| l.error().is_some()));
        assert_eq!(is_err(&mut h), Some(!first_broken));
        drop(first);
        h.app.run_until_idle();
        assert_eq!(is_err(&mut h), Some(!first_broken));
    }
}

#[test]
fn a_dataset_read_again_with_other_contents_lists_its_images_again() {
    let mut h = AppHarness::open();
    let id = h.first_ds();
    h.drive(|t, _, cx| t.ensure_dataset(&id, cx));
    let total = h.drive(|t, _, _| {
        let real = t.store.dataset.get(&id).and_then(|l| l.ready()).cloned().unwrap();
        let mut old = real.clone();
        old.splits.train += 1;
        t.store.dataset.insert(id.clone(), Load::Ready(old));
        let list = t.store.images.get_mut(&id).and_then(|l| l.ready_mut()).unwrap();
        let extra = list.last().cloned().unwrap();
        list.push(extra);
        t.store.issues.insert(id.clone(), Load::Failed(ApiError::new("old", "old")));
        real.splits.total()
    });
    h.nav(Route::Datasets);
    h.read(|t| {
        assert!(
            ds_total(t, &id) == Some(total)
                && !t.store.images.contains_key(&id)
                && t.store.issues.get(&id).is_none_or(|l| l.error().is_none_or(|e| e.code != "old"))
        )
    });
    h.nav(Route::Dataset(id.clone()));
    assert_eq!(h.read(|t| img_len(t, &id)), Some(total));
}

#[test]
fn an_issue_check_of_files_since_changed_never_comes_back() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    let id = "ds_3b91";
    h.settle();
    let old = api.hold("issues");
    h.step_held(1, |t, _, cx| {
        t.store.issues.remove(id);
        t.ensure_issues(id, cx);
    });
    old.wait_held();
    h.step_held(1, |t, _, cx| {
        t.forget_dataset_contents(id, cx);
        t.ensure_issues(id, cx);
    });
    assert!(h.update(|t, _, _| t.store.issues.get(id).and_then(|l| l.ready()).is_some()));
    h.update(|t, _, _| {
        t.store.issues.insert(
            id.into(),
            Load::Ready(IssueCounts { error: 0, warning: 0, info: 0, by_kind: Default::default() }),
        );
    });
    drop(old);
    h.app.run_until_idle();
    assert_eq!(h.update(|t, _, _| t.store.issues.get(id).and_then(|l| l.ready()).map(|c| c.error)), Some(0));
}

#[test]
fn a_load_from_before_a_forget_never_fills_the_slot_asked_for_again() {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut h = AppHarness::open_with(api.clone());
    h.settle();
    let id = "ds_3b91";
    let slot = |h: &mut AppHarness| {
        h.update(|t, _, _| {
            match t.store.images_px.get(&ImgKey {
                dataset: id.into(),
                image: "img_1".into(),
                kind: ImgKind::Thumb,
            }) {
                Some(ImgSlot::Ready(_)) => "ready",
                Some(ImgSlot::Failed) => "failed",
                Some(_) => "loading",
                None => "none",
            }
        })
    };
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
    assert_eq!(slot(&mut h), "loading");
    drop(b);
    h.app.run_until_idle();
    assert_eq!(slot(&mut h), "ready");
}

#[test]
fn a_dataset_that_failed_while_away_is_read_once_after_the_reconnect() {
    let mut h = AppHarness::open();
    h.settle();
    let id = "ds_3b91";
    h.drive(|t, _, cx| {
        t.store.dataset.insert(id.into(), Load::Failed(down_err()));
        t.ds_recheck.insert(id.into());
        t.reconnected(cx);
        let before = t.ds_read_seq;
        t.ensure_dataset(id, cx);
        assert!(t.ds_read_seq == before + 1 && !t.ds_recheck.contains(id));
    });
    assert!(h.read(|t| t.store.dataset.get(id).is_some_and(|l| l.ready().is_some())));
}
