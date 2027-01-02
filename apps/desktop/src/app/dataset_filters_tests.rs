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

crate::impl_fns! {
    fn shown(h: &mut AppHarness, id: &str) -> (usize, usize) => h.read(|t| { let all = t.imgs(id).len(); assert!(all > 0); (t.filtered_indices(id).len(), all) });
    fn trunc_classes(t: &mut FoloApp, id: &str, len: usize) => { t.ds_mut(id).classes.truncate(len); t.ds_item_mut(id).classes.truncate(len); };
}

#[test]
fn class_filter_persists_per_dataset_ignores_foreign_samples_and_clears_on_truncation_or_switch() {
    let mut h = AppHarness::open();
    h.act_settle(|t, _| t.route = Route::Dataset(HARD.into()));
    h.click_option("ds-class", 5);
    let hard = shown(&mut h, HARD);
    assert!(hard.0 < hard.1);
    h.nav(Route::Datasets);
    h.nav(Route::Dataset(HARD.into()));
    assert_eq!(shown(&mut h, HARD), hard);

    h.ensure_ds(SHAPES);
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
        h.open_sample(SHAPES, &with_circle, "run_x");
        let (f, all) = shown(&mut h, SHAPES);
        assert_eq!(f, all);
        h.assert_insp(SHAPES, &with_circle);
        h.act_settle(|t, _| t.inspector = None);
        assert_eq!(shown(&mut h, HARD), hf);
    }

    let split_img = h.act(|t, _| {
        let (split, id) = (t.imgs(SHAPES)[0].split, t.imgs(SHAPES)[0].id.clone());
        t.ds_split = Some(if split == Split::Train { Split::Val } else { Split::Train });
        id
    });
    h.open_sample(SHAPES, &split_img, "run_x");
    h.assert_insp(SHAPES, &split_img);
    h.act(|t, _| {
        assert!(t.ds_split.is_none() && t.ds_class == Some((HARD.into(), 4)));
        t.inspector = None;
    });

    let ids = h.act_settle(|t, cx| {
        let ids: Vec<_> = t.ds_list().iter().map(|d| d.id.clone()).collect();
        ids.iter().for_each(|id| t.ensure_dataset(id, cx));
        ids
    });
    let other = h.read(|t| {
        ids.iter().find(|id| *id != HARD && t.imgs(id).iter().any(|m| m.boxes.is_empty())).unwrap().clone()
    });
    h.nav(Route::Dataset(other.clone()));
    h.click_option("ds-class", 0);
    h.set_ds_tab(DsTab::Statistics);
    h.activate_settle("ds-empty-tile");
    let (empty, all) = shown(&mut h, &other);
    assert!(0 < empty && empty < all);
    h.nav(Route::Dataset(HARD.into()));
    assert!(shown(&mut h, HARD) == hard && !h.read(|t| t.empty_only(HARD)));

    h.mutate_settle(|t| trunc_classes(t, HARD, 3));
    assert_eq!(shown(&mut h, HARD), (hard.1, hard.1));

    let serve = || MockBackend::new(4200, true).with_data_dir("D:/data");
    let mut h = AppHarness::open_with(Arc::new(serve()));
    h.nav(Route::Dataset(HARD.into()));
    h.click_option("ds-class", 5);
    let (f, all) = shown(&mut h, HARD);
    assert!(f < all);
    let switch = |h: &mut AppHarness| {
        h.act_settle(move |t, cx| {
            t.ds_empty_of = Some(SHAPES.into());
            t.set_backend(Arc::new(serve()), ServerMode::Local, cx);
            t.store.system = Load::Loading;
        });
        h.check(|t| t.store.system.ready().is_none() && !t.empty_only(SHAPES));
    };
    let answer = |h: &mut AppHarness| {
        h.act_settle(|t, cx| {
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
    let mut h = AppHarness::on(Route::Dataset(HARD.into()));
    let (at, from, next) = h.read(|t| {
        let all = t.imgs(HARD);
        let hex: Vec<_> = (0..all.len()).filter(|&i| all[i].boxes.iter().any(|b| b.class == 4)).collect();
        let k = (1..hex.len() - 1).find(|&k| hex[k] != k).unwrap();
        (hex[k], all[hex[k]].id.clone(), all[hex[k + 1]].id.clone())
    });
    h.open_inspector(HARD, at);
    h.act_settle(|t, cx| {
        assert_eq!(t.insp_id(HARD), Some(from.as_str()));
        t.ds_class = Some((HARD.into(), 4));
        t.step_inspector(1, cx);
    });
    h.check(|t| t.insp_id(HARD) == Some(next.as_str()));

    for clear_empty in [false, true] {
        let mut h = AppHarness::on(Route::Dataset(HARD.into()));
        if clear_empty {
            h.mutate_settle(|t| t.ds_empty_of = Some(HARD.into()));
        } else {
            h.click_option("ds-class", 5);
        }
        let (image, at) = h.read(|t| {
            let (at, &i) = t.filtered_indices(HARD).iter().enumerate().find(|(k, i)| **i != *k).unwrap();
            (t.imgs(HARD)[i].id.clone(), at)
        });
        h.open_inspector(HARD, at);
        h.check(|t| t.insp_id(HARD) == Some(image.as_str()));
        h.mutate_settle(|t| {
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
        h.check(|t| t.insp_id(HARD) == Some(image.as_str()));
    }
}

#[test]
fn resizing_the_grid_keeps_the_keyboard_tile_visible_and_openable() {
    let mut h = AppHarness::keys_on(1440., 900., Mode::Dark, Route::Dataset(SHAPES.into()));
    let first = h.read(|t| t.filtered_image(SHAPES, 0).unwrap().id.clone());
    let cols_1440 = h.read(|t| t.grid_cols());
    let target = h.read(|t| t.filtered_image(SHAPES, 10 * cols_1440).unwrap().id.clone());
    let key = format!("tile-{target}");
    h.focus(&format!("tile-{first}"));
    for _ in 0..10 {
        h.key_down("down");
    }
    h.assert_focused(&key);
    h.assert_mounted(&[&key]);

    // A 1px resize that keeps the column count must not jump the row to the viewport center.
    let scroll_before = h.read(|t| f32::from(-t.grid_scroll.0.borrow().base_handle.offset().y));
    h.resize(1440., 899.);
    h.frame();
    let scroll_after = h.read(|t| f32::from(-t.grid_scroll.0.borrow().base_handle.offset().y));
    assert_eq!(h.read(|t| t.grid_cols()), cols_1440);
    assert!(
        (scroll_after - scroll_before).abs() <= 4.,
        "expected minimal scroll adjustment on 1px resize: before={scroll_before}, after={scroll_after}"
    );
    h.assert_focused(&key);
    h.assert_mounted(&[&key]);

    h.resize(960., 620.);
    h.frame(); // Apply the new column count measured during resize.
    h.assert_focused(&key);
    h.assert_mounted(&[&key]);
    h.press("enter");
    h.assert_insp(SHAPES, &target);

    // Scrolling away deliberately must still move the focused row out of the virtual list.
    h.press("escape");
    h.assert_focused(&key);
    h.wheel_settle(500., 400., -800.);
    h.assert_unmounted(&[&key]);
    h.resize(1440., 900.);
    h.frame();
    h.assert_unmounted(&[&key]);
}

#[test]
fn resizing_the_grid_after_mouse_closing_inspector_keeps_focused_tile_openable() {
    let mut h = AppHarness::keys_on(1440., 900., Mode::Dark, Route::Dataset(SHAPES.into()));
    let cols_1440 = h.read(|t| t.grid_cols());
    let idx = 10 * cols_1440;
    let target = h.read(|t| t.filtered_image(SHAPES, idx).unwrap().id.clone());
    let key = format!("tile-{target}");

    // Open the inspector partway down the grid, then close it with the mouse Close button.
    // `close_inspector` restores focus to `tile-{target}` while pointer input keeps `kb == false`.
    h.open_inspector(SHAPES, idx);
    h.assert_insp(SHAPES, &target);
    h.click_n(1389., 49., 1);
    h.settle();
    h.check(|t| t.inspector.is_none() && !t.kb);
    h.assert_focused(&key);
    h.assert_mounted(&[&key]);

    // Resizing across a column-count change must keep the focused tile mounted even with `kb == false`.
    h.resize(960., 620.);
    h.frame();
    assert_ne!(h.read(|t| t.grid_cols()), cols_1440);
    h.check(|t| !t.kb);
    h.assert_focused(&key);
    h.assert_mounted(&[&key]);

    h.press("enter");
    h.assert_insp(SHAPES, &target);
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

    for (q, btn, expect_empty) in
        [("", "ds-search-clear", false), ("no-such-dataset-xyz", "ds-filter-clear", true)]
    {
        if !q.is_empty() {
            h.clear_notify_settle(|t, cx| t.set_text(&t.ds_search, q, cx));
            h.assert_keys(&[btn]);
            assert_eq!(h.keys_with("ds-card-").is_empty(), expect_empty);
        }
        h.activate_enter(btn);
        assert!(h.text_of(|t| t.ds_search.clone()).is_empty() && h.is_input_focused(|t| t.ds_search.clone()));
    }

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
    h.act(|t, cx| {
        assert!(!t.dataset_image_filters_active(SHAPES) && t.text_of(&t.ds_img_search, cx).is_empty());
        assert_eq!(t.ds_img_sort, ImageSort::Default);
    });

    h.clear_notify_settle(|t, _| t.ds_tab = DsTab::Statistics);
    let bar0 = format!("ds-class-bar-{SHAPES}-0");
    h.assert_keys(&[&bar0]);
    h.activate_enter(&bar0);
    h.check(|t| t.ds_tab == DsTab::Images && t.class_filter(SHAPES) == Some(0));
    h.assert_focused("ds-class");

    h.act_frame(|t, cx| {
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
        t.insp_mut().want = Some(other_first);
        cx.notify();
    });
    h.drive_frame(|t, w, cx| {
        assert_eq!((t.img_query(SHAPES), t.img_sort(SHAPES)), (query.as_str(), ImageSort::NameAsc));
        t.close_inspector(w, cx);
        t.set_text(&t.ds_img_search, "", cx);
        t.ds_img_sort = ImageSort::NameAsc;
        t.open_inspector(SHAPES.into(), 0, w, cx);
    });
    let shown_before = h.read(|t| t.insp_id(SHAPES).unwrap().to_string());
    h.mutate_frame(|t| {
        let imgs = t.imgs_mut(SHAPES);
        let mut ahead = imgs[0].clone();
        (ahead.id, ahead.file) = ("img_aaa_new_page".into(), "images/train/000000_aaa_first.jpg".into());
        imgs.push(ahead);
    });
    h.check(|t| t.insp().index > 0 && t.insp_id(SHAPES) == Some(shown_before.as_str()));

    let mut h = AppHarness::on(Route::Dataset(SHAPES.into()));
    let w0 = h.read(|t| f32::from(t.grid_width.get()));
    assert!(w0 > 950.);
    h.resize(960., 620.);
    assert!(h.read(|t| f32::from(t.grid_width.get())) < w0 - 100. && h.app.wants_frame(h.window.into()));
    h.frame();
    assert!(!h.app.wants_frame(h.window.into()));
    h.resize(1280., 800.);

    let img_id = h.drive_frame(|t, w, cx| {
        let (idx, m) = t.imgs(SHAPES).iter().enumerate().find(|(_, m)| !m.boxes.is_empty()).unwrap();
        let id = m.id.clone();
        t.open_inspector(SHAPES.into(), idx, w, cx);
        id
    });
    for (key, want) in
        [("b", (false, true)), ("ctrl-b", (false, true)), ("l", (true, true)), ("l", (true, false))]
    {
        h.key_down(key);
        h.check_eq(|t| (t.insp().boxes, t.insp().labels), want);
    }
    h.activate_enter("insp-box-0");
    h.check(|t| t.insp().zoom > 1.0 && t.insp().focused_box == Some(0));
    h.key_down("enter");
    h.check(|t| t.insp().zoom == 1.0 && t.insp().pan == (0., 0.) && t.insp().focused_box.is_none());
    h.activate_enter("insp-playground");
    h.frame();
    h.check(|t| {
        t.inspector.is_none() && t.route == Route::Playground
            && matches!(&t.play_image.as_ref().unwrap().input, PredictInput::Dataset { dataset_id, image_id } if dataset_id == SHAPES && image_id == &img_id)
    });
}

#[test]
fn dataset_balance_strip_empty_tile_focus_and_health_curate_cli_builder() {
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
    for (setup, key, want_cls, want_empty) in [
        (0u8, "ds-balance-rarest", Some(2), false),
        (1, "ds-balance-rarest-pill", Some(2), false),
        (2, "ds-balance-empty-pill", None, true),
        (3, "ds-balance-empty", None, true),
    ] {
        match setup {
            1 => h.mutate_frame(|t| t.ds_split = Some(Split::Val)),
            2 => h.notify_frame(|t, cx| {
                (t.ds_split, t.ds_img_query) = (Some(Split::Train), "only-train".into());
                t.set_text(&t.ds_img_search, "only-train", cx);
            }),
            3 => h.mutate_frame(|t| (t.ds_empty_of, t.ds_tab) = (None, DsTab::Statistics)),
            _ => {}
        }
        h.activate(key);
        h.check(|t| {
            (t.ds_tab, t.class_filter(&ds), t.empty_only(&ds), t.ds_split)
                == (DsTab::Images, want_cls, want_empty, None)
                && t.img_query(&ds).is_empty()
        });
    }

    h.mutate_settle(|t| {
        t.imgs_mut(&ds)[0].boxes.clear();
        *t.ds_filter_cache.borrow_mut() = None;
        (t.ds_empty_of, t.ds_tab, t.kb) = (None, DsTab::Statistics, true);
    });
    h.focus("ds-empty-tile");
    h.settle();
    h.press_settle("enter");
    h.check(|t| t.ds_tab == DsTab::Images && t.empty_only(&ds));
    h.assert_focused("ds-empty-chip");
    h.press_settle("enter");
    h.check(|t| !t.empty_only(&ds));
    h.assert_focused("ds-class");

    let mut h = AppHarness::keys_on(1280., 800., Mode::Dark, Route::Dataset(HARD.into()));
    h.set_ds_tab(DsTab::Statistics);
    h.assert_keys(&["ds-export-health-csv", "ds-export-health-json", "ds-cli-mode", "ds-cli-copy"]);
    h.mutate_settle(|t| {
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

#[test]
fn hidden_test_split_does_not_empty_the_next_dataset() {
    let mut h = AppHarness::keys_on(960., 620., Mode::Dark, Route::Datasets);
    h.activate_settle(&format!("ds-card-{HARD}"));
    h.focus("ds-split");
    h.press_settle("end");
    h.check_eq(|t| t.ds_split, Some(Split::Test));
    h.check(|t| t.filtered_indices(HARD).len() as u64 == t.ds(HARD).splits.test);
    h.press_settle("alt-left");
    h.activate_settle(&format!("ds-card-{SHAPES}"));
    h.assert_route(Route::Dataset(SHAPES.into()));
    let (visible, all) = shown(&mut h, SHAPES);
    assert_eq!(visible, all);
    h.check_eq(|t| t.ds_split, None);
    h.check(|t| !t.dataset_image_filters_active(SHAPES));
    let first = h.read(|t| t.imgs(SHAPES)[0].id.clone());
    h.activate_settle(&format!("tile-{first}"));
    h.assert_insp(SHAPES, &first);
}

crate::impl_fns! {
    fn hard_test_split() -> AppHarness => {
        let mut h = AppHarness::keys_on(960., 620., Mode::Dark, Route::Dataset(HARD.into()));
        h.focus("ds-split"); h.press_settle("end"); h.check_eq(|t| t.ds_split, Some(Split::Test)); h
    };
    fn recheck_without_test(h: &mut AppHarness) => h.mutate_settle(|t| {
        t.store.api = Arc::new(MockBackend::new(4200, true).with_paged_splits(HARD, 3200, 800));
        t.ds_recheck.insert(HARD.into());
    });
}

#[test]
fn losing_test_split_on_refresh_returns_the_same_dataset_to_the_top() {
    let mut h = hard_test_split();
    h.focus("ds-size");
    h.mutate_settle(|t| t.grid_scroll.scroll_to_item(10, folo_ui::ScrollStrategy::Top));
    let scroll_y = |t: &FoloApp| f32::from(-t.grid_scroll.0.borrow().base_handle.offset().y);
    assert!(h.read(scroll_y) > 0.);

    // Recheck in place so the grid captures its old Test row as a scroll anchor.
    recheck_without_test(&mut h);
    h.assert_route(Route::Dataset(HARD.into()));
    h.check_eq(|t| t.ds(HARD).splits.test, 0);
    h.check_eq(|t| t.ds_split, None);
    assert_eq!(shown(&mut h, HARD), (4000, 4000));
    h.check_eq(scroll_y, 0.);
    h.assert_focused("ds-size");
}

#[test]
fn losing_test_split_on_refresh_releases_a_directly_focused_tile() {
    let mut h = hard_test_split();
    let tile = h.read(|t| format!("tile-{}", t.filtered_image(HARD, 0).unwrap().id));
    h.focus(&tile);
    h.assert_focused(&tile);
    recheck_without_test(&mut h);
    h.assert_unmounted(&[&tile]);
    assert!(!h.is_focused(&tile), "focus is stranded on the removed Test tile");
    h.assert_focused("ds-split");
}

#[test]
fn losing_test_split_on_refresh_after_inspection_releases_the_removed_tile() {
    let mut h = hard_test_split();
    let tile = h.read(|t| format!("tile-{}", t.filtered_image(HARD, 0).unwrap().id));
    h.activate_settle(&tile);
    h.check(|t| t.inspector.is_some());
    recheck_without_test(&mut h);
    h.check_eq(|t| t.ds_split, Some(Split::Test));
    h.press_settle("escape");
    h.check_eq(|t| t.ds_split, None);
    h.assert_unmounted(&[&tile]);
    assert!(!h.is_focused(&tile), "focus is stranded on the removed Test tile");
    h.assert_focused("ds-split");
    h.press_settle("right");
    h.check_eq(|t| t.ds_split, Some(Split::Train));
}

#[test]
fn test_split_stays_selected_while_its_images_are_on_a_later_page() {
    let mut h = hard_test_split();
    let remaining = h.act_settle(|t, cx| {
        let first_test = t.imgs(HARD).iter().position(|m| m.split == Split::Test).unwrap();
        t.images_more.insert(HARD.into(), t.images_seq);
        cx.notify();
        t.imgs_mut(HARD).split_off(first_test)
    });
    h.check_eq(|t| t.ds_split, Some(Split::Test));
    h.check(|t| t.filtered_indices(HARD).is_empty());
    h.mutate_settle(|t| {
        t.images_more.remove(HARD);
        t.imgs_mut(HARD).extend(remaining);
    });
    h.check_eq(|t| t.ds_split, Some(Split::Test));
    h.check(|t| t.filtered_indices(HARD).len() as u64 == t.ds(HARD).splits.test);
}
