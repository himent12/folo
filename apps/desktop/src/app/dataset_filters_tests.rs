//! Dataset search/sort/class/empty filtering, class-balance & curate CLI strip,
//! inspector shortcuts & anchoring under filter changes, and grid resize reflow.

use std::sync::Arc;

use super::test_helpers::AppHarness;
use super::{DsTab, FoloApp, Route, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{PredictInput, Split};
use crate::screens::datasets::{DatasetCliMode, DatasetTargetFormat, ImageSort, file_name};
use crate::store::Load;
use crate::theme::Mode;

const HARD: &str = "ds_3b91";
const SHAPES: &str = "ds_8f2c";

fn shown(h: &mut AppHarness, id: &str) -> (usize, usize) {
    h.read(|t| {
        let all = t.imgs(id).len();
        assert!(all > 0);
        (t.filtered_indices(id).len(), all)
    })
}
fn insp_img(h: &mut AppHarness, id: &str) -> Option<String> {
    h.read(|t| t.filtered_image(id, t.inspector.as_ref().unwrap().index).map(|m| m.id.clone()))
}
fn trunc_classes(t: &mut FoloApp, id: &str, len: usize) {
    t.ds_mut(id).classes.truncate(len);
    t.ds_list_mut().iter_mut().find(|d| d.id == id).unwrap().classes.truncate(len);
}

#[test]
fn class_filter_persists_per_dataset_ignores_foreign_samples_and_clears_on_truncation_or_switch() {
    // 1. Launching straight on Dataset keeps filter through Datasets list and back.
    let mut h = AppHarness::open();
    h.drive_settle(|t, _, _| t.route = Route::Dataset(HARD.into()));
    h.click_option("ds-class", 5);
    let hard = shown(&mut h, HARD);
    assert!(hard.0 < hard.1);
    h.nav(Route::Datasets);
    h.nav(Route::Dataset(HARD.into()));
    assert_eq!(shown(&mut h, HARD), hard);

    // 2. Foreign run samples neither inherit nor clear shapes-hard's class filter; split filter clears cleanly.
    h.drive_settle(|t, _, cx| t.ensure_dataset(SHAPES, cx));
    let with_circle = h.read(|t| {
        let all = t.imgs(SHAPES);
        let has = |m: &&crate::api::ImageInfo| m.boxes.iter().any(|b| b.class == 0);
        assert!(all.iter().any(|m| !has(&m)));
        all.iter().find(has).unwrap().id.clone()
    });
    for opt in [1, 5] {
        h.click_option("ds-class", opt);
        let hf = shown(&mut h, HARD);
        assert!(hf.0 < hf.1);
        let img = with_circle.clone();
        h.drive_settle(move |t, w, cx| t.open_sample(SHAPES.into(), img, "run_x".into(), w, cx));
        let (f, all) = shown(&mut h, SHAPES);
        assert_eq!(f, all);
        h.drive_settle(|t, _, _| {
            let i = t.inspector.as_ref().unwrap();
            assert!(
                i.want.is_none()
                    && t.filtered_image(SHAPES, i.index).map(|m| m.id.as_str()) == Some(with_circle.as_str())
            );
            t.inspector = None;
        });
        assert_eq!(shown(&mut h, HARD), hf);
    }

    let split_img = h.drive(|t, _, _| {
        let (split, id) = {
            let m = &t.imgs(SHAPES)[0];
            (m.split, m.id.clone())
        };
        t.ds_split = Some(if split == Split::Train { Split::Val } else { Split::Train });
        id
    });
    let wanted = split_img.clone();
    h.drive_settle(move |t, w, cx| t.open_sample(SHAPES.into(), wanted, "run_x".into(), w, cx));
    h.drive(|t, _, _| {
        let i = t.inspector.as_ref().unwrap();
        assert!(
            i.want.is_none()
                && t.filtered_image(SHAPES, i.index).map(|m| m.id.as_str()) == Some(split_img.as_str())
        );
        assert!(t.ds_split.is_none() && t.ds_class == Some((HARD.into(), 4)));
        t.inspector = None;
    });

    // 3. Another dataset's All classes & Empty images leave shapes-hard's class filter alone.
    let ids: Vec<_> = h.drive_settle(|t, _, cx| {
        let ids: Vec<_> = t.ds_list().iter().map(|d| d.id.clone()).collect();
        ids.iter().for_each(|id| t.ensure_dataset(id, cx));
        ids
    });
    let other = h.read(|t| {
        ids.iter()
            .find(|id| {
                *id != HARD
                    && t.store
                        .images
                        .get(id.as_str())
                        .and_then(|l| l.ready())
                        .is_some_and(|l| l.iter().any(|m| m.boxes.is_empty()))
            })
            .unwrap()
            .clone()
    });
    h.nav(Route::Dataset(other.clone()));
    h.click_option("ds-class", 0);
    h.notify_settle(|t, _| t.ds_tab = DsTab::Statistics);
    h.activate_settle("ds-empty-tile");
    let (empty, all) = shown(&mut h, &other);
    assert!(0 < empty && empty < all);
    h.nav(Route::Dataset(HARD.into()));
    assert!(shown(&mut h, HARD) == hard && !h.read(|t| t.empty_only(HARD)));

    // 4. Truncating class list below stored class clears filtering.
    h.notify_settle(|t, _| trunc_classes(t, HARD, 3));
    assert_eq!(shown(&mut h, HARD), (hard.1, hard.1));

    // 5. Data-source switch forgets old filters and preserves new picks before and after /system answers.
    let serve = || MockBackend::new(4200, true).with_data_dir("D:/data");
    let mut h = AppHarness::open_with(Arc::new(serve()));
    h.nav(Route::Dataset(HARD.into()));
    h.click_option("ds-class", 5);
    let (f, all) = shown(&mut h, HARD);
    assert!(f < all);
    let switch = |h: &mut AppHarness| {
        h.drive_settle(move |t, _, cx| {
            t.ds_empty_of = Some(SHAPES.into());
            t.set_backend(Arc::new(serve()), ServerMode::Local, cx);
            t.store.system = Load::Loading;
        });
        h.check(|t| t.store.system.ready().is_none() && !t.empty_only(SHAPES));
    };
    let answer = |h: &mut AppHarness| {
        h.drive_settle(|t, _, cx| {
            t.store.system = Load::Idle;
            t.ensure_core(cx);
        });
        h.check(|t| t.store.system.ready().is_some());
    };
    switch(&mut h);
    assert_eq!(shown(&mut h, HARD), (all, all));
    h.click_option("ds-class", 1);
    let circle = shown(&mut h, HARD);
    assert!(circle.0 < all);
    h.click_option("ds-class", 0);
    assert_eq!(shown(&mut h, HARD), (all, all));
    answer(&mut h);
    assert_eq!(shown(&mut h, HARD), (all, all));
    switch(&mut h);
    h.click_option("ds-class", 1);
    assert_eq!(shown(&mut h, HARD), circle);
    answer(&mut h);
    assert_eq!(shown(&mut h, HARD), circle);
}

#[test]
fn inspector_stays_anchored_when_class_or_empty_filters_change_under_it() {
    // 1. Stepping Next right after class filter changes steps from the image on screen.
    let mut h = AppHarness::open();
    h.nav(Route::Dataset(HARD.into()));
    let (at, from, next) = h.read(|t| {
        let all = t.imgs(HARD);
        let hex: Vec<_> = (0..all.len()).filter(|&i| all[i].boxes.iter().any(|b| b.class == 4)).collect();
        let k = (1..hex.len() - 1).find(|&k| hex[k] != k).unwrap();
        (hex[k], all[hex[k]].id.clone(), all[hex[k + 1]].id.clone())
    });
    h.open_inspector(HARD, at);
    h.drive_settle(|t, _, cx| {
        assert_eq!(
            t.filtered_image(HARD, t.inspector.as_ref().unwrap().index).map(|m| m.id.as_str()),
            Some(from.as_str())
        );
        t.ds_class = Some((HARD.into(), 4));
        t.step_inspector(1, cx);
    });
    assert_eq!(insp_img(&mut h, HARD).as_deref(), Some(next.as_str()));

    // 2. Class truncation and clearing empty-images filter keep the shown image anchored.
    for clear_empty in [false, true] {
        let mut h = AppHarness::open();
        h.nav(Route::Dataset(HARD.into()));
        if clear_empty {
            h.notify_settle(|t, _| t.ds_empty_of = Some(HARD.into()));
        } else {
            h.click_option("ds-class", 5);
        }
        let (image, at) = h.read(|t| {
            let all = t.imgs(HARD);
            let (at, &i) = t.filtered_indices(HARD).iter().enumerate().find(|(k, i)| **i != *k).unwrap();
            (all[i].id.clone(), at)
        });
        h.open_inspector(HARD, at);
        assert_eq!(insp_img(&mut h, HARD).as_deref(), Some(image.as_str()));
        h.notify_settle(|t, _| {
            if clear_empty {
                t.ds_empty_of = None;
            } else {
                trunc_classes(t, HARD, 3);
            }
        });
        if !clear_empty {
            let (f, all) = shown(&mut h, HARD);
            assert_eq!(f, all);
        }
        assert_eq!(insp_img(&mut h, HARD).as_deref(), Some(image.as_str()));
    }
}

#[test]
fn dataset_filters_search_sort_class_bars_inspector_shortcuts_and_grid_resize() {
    let (api, mut h) = AppHarness::open_mock();
    h.drive_settle(|t, w, cx| {
        t.set_text(&t.ds_search, "shapes-hard", cx);
        t.navigate(Route::Datasets, w, cx);
    });
    h.assert_keys(&["ds-format-filter", "ds-search-clear"]);
    let uniq: std::collections::HashSet<_> = api.image_lists().into_iter().map(|(id, _)| id).collect();
    assert!(h.keys_with("ds-card-").len() == 1 && uniq.len() == 1);

    h.activate_enter("ds-search-clear");
    assert!(h.text_of(|t| t.ds_search.clone()).is_empty() && h.is_input_focused(|t| t.ds_search.clone()));

    h.clear_notify_settle(|t, cx| t.set_text(&t.ds_search, "no-such-dataset-xyz", cx));
    h.assert_keys(&["ds-filter-clear"]);
    assert!(h.keys_with("ds-card-").is_empty());
    h.activate_enter("ds-filter-clear");
    assert!(h.text_of(|t| t.ds_search.clone()).is_empty() && h.is_input_focused(|t| t.ds_search.clone()));

    h.nav(Route::Dataset(SHAPES.into()));
    h.assert_keys(&["ds-img-sort"]);
    h.assert_no_keys(&["ds-img-reset"]);
    let query = file_name(&h.read(|t| t.filtered_image(SHAPES, 0).unwrap().file.clone())).to_string();
    h.notify_settle(|t, cx| {
        t.set_text(&t.ds_img_search, query.clone(), cx);
        t.ds_img_sort = ImageSort::MostBoxes;
    });
    h.assert_keys(&["ds-img-reset"]);
    h.check(|t| t.dataset_image_filters_active(SHAPES) && !t.filtered_indices(SHAPES).is_empty());
    h.activate_enter("ds-img-reset");
    h.drive(|t, _, cx| {
        assert!(!t.dataset_image_filters_active(SHAPES) && t.text_of(&t.ds_img_search, cx).is_empty());
        assert_eq!(t.ds_img_sort, ImageSort::Default);
    });

    h.clear_notify_settle(|t, _| t.ds_tab = DsTab::Statistics);
    let bar0 = format!("ds-class-bar-{SHAPES}-0");
    h.assert_keys(&[&bar0]);
    h.activate_enter(&bar0);
    h.drive(|t, w, cx| {
        assert!(
            t.ds_tab == DsTab::Images
                && t.class_filter(SHAPES) == Some(0)
                && t.fh("ds-class", cx).is_focused(w)
        );
    });

    h.drive_frame(|t, _, cx| {
        t.reset_dataset_image_filters(SHAPES, cx);
        t.set_text(&t.ds_img_search, query.clone(), cx);
        t.ds_img_sort = ImageSort::NameAsc;
        t.ensure_dataset(HARD, cx);
    });
    let other_first = h.read(|t| {
        assert_eq!((t.img_query(HARD), t.img_sort(HARD)), ("", ImageSort::Default));
        t.filtered_image(HARD, 0).unwrap().id.clone()
    });
    h.drive_frame(|t, w, cx| {
        t.open_inspector(HARD.into(), 0, w, cx);
        t.inspector.as_mut().unwrap().want = Some(other_first);
        cx.notify();
    });
    h.drive_frame(|t, w, cx| {
        assert_eq!((t.img_query(SHAPES), t.img_sort(SHAPES)), (query.as_str(), ImageSort::NameAsc));
        t.close_inspector(w, cx);
        t.set_text(&t.ds_img_search, "", cx);
        t.ds_img_sort = ImageSort::NameAsc;
        t.open_inspector(SHAPES.into(), 0, w, cx);
    });
    let shown_before = insp_img(&mut h, SHAPES).unwrap();
    h.notify_frame(|t, _| {
        let imgs = t.imgs_mut(SHAPES);
        let mut ahead = imgs[0].clone();
        (ahead.id, ahead.file) = ("img_aaa_new_page".into(), "images/train/000000_aaa_first.jpg".into());
        imgs.push(ahead);
    });
    h.check(|t| {
        let idx = t.inspector.as_ref().unwrap().index;
        idx > 0 && t.filtered_image(SHAPES, idx).unwrap().id == shown_before
    });

    // Grid resize schedules one follow-up frame; inspector B/L/click-to-zoom/Try in Playground.
    let mut h = AppHarness::open();
    h.nav(Route::Dataset(SHAPES.into()));
    let w0 = h.read(|t| f32::from(t.grid_width.get()));
    assert!(w0 > 950.);
    h.resize(960., 620.);
    assert!(h.read(|t| f32::from(t.grid_width.get())) < w0 - 100. && h.app.wants_frame(h.window.into()));
    h.frame();
    assert!(!h.app.wants_frame(h.window.into()));
    h.resize(1280., 800.);

    let img_id = h.drive_frame(|t, w, cx| {
        let (idx, meta) = t.imgs(SHAPES).iter().enumerate().find(|(_, m)| !m.boxes.is_empty()).unwrap();
        let id = meta.id.clone();
        t.open_inspector(SHAPES.into(), idx, w, cx);
        id
    });
    for (key, boxes, labels) in
        [("b", false, true), ("ctrl-b", false, true), ("l", true, true), ("l", true, false)]
    {
        h.key_down(key);
        h.check_eq(
            |t| {
                let i = t.inspector.as_ref().unwrap();
                (i.boxes, i.labels)
            },
            (boxes, labels),
        );
    }
    h.activate_enter("insp-box-0");
    h.check(|t| {
        let i = t.inspector.as_ref().unwrap();
        i.zoom > 1.0 && i.focused_box == Some(0)
    });
    h.key_down("enter");
    h.check(|t| {
        let i = t.inspector.as_ref().unwrap();
        i.zoom == 1.0 && i.pan == (0., 0.) && i.focused_box.is_none()
    });
    h.activate_enter("insp-playground");
    h.frame();
    h.check(|t| {
        t.inspector.is_none()
            && t.route == Route::Playground
            && matches!(&t.play_image.as_ref().unwrap().input, PredictInput::Dataset { dataset_id, image_id } if dataset_id == SHAPES && image_id == &img_id)
    });
}

#[test]
fn dataset_balance_strip_empty_tile_focus_and_health_curate_cli_builder() {
    // 1. Balance strip jumps to rarest class & empty images (Sprint 14) + empty tile/chip keyboard focus (Sprint 8).
    let mut h = AppHarness::open();
    let ds = h.first_ds();
    h.nav(Route::Dataset(ds.clone()));
    h.notify_frame(|t, cx| {
        let mut d = t.ds(&ds).clone();
        d.classes = vec!["circle".into(), "square".into(), "triangle".into()];
        let st = d.stats.as_mut().unwrap();
        (st.class_counts, st.boxes, st.empty_images) = (vec![450, 200, 15], 665, 6);
        t.store.dataset.insert(ds.clone(), Load::Ready(d));
        (t.ds_split, t.ds_img_dataset, t.ds_img_query, t.ds_tab) =
            (Some(Split::Val), Some(ds.clone()), "nonexistent-file".into(), DsTab::Statistics);
        t.set_text(&t.ds_img_search, "nonexistent-file", cx);
    });
    h.activate("ds-balance-rarest");
    h.check(|t| {
        (t.ds_tab, t.class_filter(&ds), t.empty_only(&ds), t.ds_split)
            == (DsTab::Images, Some(2), false, None)
            && t.img_query(&ds).is_empty()
    });
    h.notify_frame(|t, _| t.ds_split = Some(Split::Val));
    h.activate("ds-balance-rarest-pill");
    h.check_eq(|t| (t.class_filter(&ds), t.ds_split), (Some(2), None));

    h.notify_frame(|t, cx| {
        (t.ds_split, t.ds_img_query) = (Some(Split::Train), "only-train".into());
        t.set_text(&t.ds_img_search, "only-train", cx);
    });
    h.activate("ds-balance-empty-pill");
    h.check(|t| {
        (t.ds_tab, t.empty_only(&ds), t.class_filter(&ds), t.ds_split) == (DsTab::Images, true, None, None)
            && t.img_query(&ds).is_empty()
    });
    h.notify_frame(|t, _| (t.ds_empty_of, t.ds_tab) = (None, DsTab::Statistics));
    h.activate("ds-balance-empty");
    h.check_eq(|t| (t.ds_tab, t.empty_only(&ds)), (DsTab::Images, true));

    h.notify_settle(|t, _| {
        t.imgs_mut(&ds)[0].boxes.clear();
        *t.ds_filter_cache.borrow_mut() = None;
        (t.ds_empty_of, t.ds_tab, t.kb) = (None, DsTab::Statistics, true);
    });
    h.focus("ds-empty-tile");
    h.settle();
    h.press_settle("enter");
    assert!(h.read(|t| t.ds_tab == DsTab::Images && t.empty_only(&ds)) && h.is_focused("ds-empty-chip"));
    h.press_settle("enter");
    assert!(!h.read(|t| t.empty_only(&ds)) && h.is_focused("ds-class"));

    // 2. Health report export & curate CLI builder (Sprint 16).
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.drive_settle(|t, w, cx| {
        t.navigate(Route::Dataset(HARD.into()), w, cx);
        t.ds_tab = DsTab::Statistics;
    });
    h.assert_keys(&["ds-export-health-csv", "ds-export-health-json", "ds-cli-mode", "ds-cli-copy"]);
    h.notify_settle(|t, _| {
        t.ds_cli.mode = DatasetCliMode::Convert;
        t.ds_cli.convert_to = DatasetTargetFormat::Voc;
    });
    h.activate("ds-cli-copy");
    let cmd = h.clipboard();
    assert!(
        cmd.starts_with("folo dataset convert ")
            && cmd.contains(" --from coco ")
            && cmd.ends_with(" --to voc")
    );
}
