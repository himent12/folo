//! Datasets › class filter (issue #301): belongs to its dataset, survives navigation & foreign
//! samples, clears on class truncation or backend switch, and keeps the open inspector anchored.

use std::sync::Arc;

use super::test_helpers::AppHarness;
use super::{DsTab, Route, ServerMode};
use crate::api::Split;
use crate::api::mock::MockBackend;
use crate::store::Load;

const HARD: &str = "ds_3b91";
const SHAPES: &str = "ds_8f2c";

fn shown(h: &mut AppHarness, id: &str) -> (usize, usize) {
    h.read(|t| {
        let all = t.store.images.get(id).and_then(|l| l.ready()).map_or(0, Vec::len);
        assert!(all > 0);
        (t.filtered_indices(id).len(), all)
    })
}

fn insp_img(h: &mut AppHarness, id: &str) -> Option<String> {
    h.read(|t| t.filtered_image(id, t.inspector.as_ref().unwrap().index).map(|m| m.id.clone()))
}

#[test]
fn class_filter_persists_per_dataset_ignores_foreign_samples_and_clears_on_truncation_or_switch() {
    // 1. Launching straight on Dataset keeps filter through Datasets list and back.
    let mut h = AppHarness::open();
    h.drive(|t, _, _| t.route = Route::Dataset(HARD.into()));
    h.settle();
    h.click_option("ds-class", 5);
    let hard = shown(&mut h, HARD);
    assert!(hard.0 < hard.1);
    h.nav(Route::Datasets);
    h.nav(Route::Dataset(HARD.into()));
    assert_eq!(shown(&mut h, HARD), hard);

    // 2. Foreign run samples neither inherit nor clear shapes-hard's class filter; split filter clears without touching foreign class.
    h.drive(|t, _, cx| t.ensure_dataset(SHAPES, cx));
    h.settle();
    let with_circle = h.read(|t| {
        let all = t.store.images.get(SHAPES).and_then(|l| l.ready()).unwrap();
        let has = |m: &&crate::api::ImageInfo| m.boxes.iter().any(|b| b.class == 0);
        assert!(all.iter().any(|m| !has(&m)));
        all.iter().find(has).unwrap().id.clone()
    });
    for opt in [1, 5] {
        h.click_option("ds-class", opt);
        let hf = shown(&mut h, HARD);
        assert!(hf.0 < hf.1);
        let img = with_circle.clone();
        h.drive(move |t, w, cx| t.open_sample(SHAPES.into(), img, "run_x".into(), w, cx));
        h.settle();
        let (f, all) = shown(&mut h, SHAPES);
        assert_eq!(f, all);
        h.drive(|t, _, _| {
            let i = t.inspector.as_ref().unwrap();
            assert!(
                i.want.is_none()
                    && t.filtered_image(SHAPES, i.index).map(|m| m.id.as_str()) == Some(with_circle.as_str())
            );
            t.inspector = None;
        });
        h.settle();
        assert_eq!(shown(&mut h, HARD), hf);
    }

    let split_img = h.drive(|t, _, _| {
        let m = &t.store.images.get(SHAPES).and_then(|l| l.ready()).unwrap()[0];
        t.ds_split = Some(if m.split == Split::Train { Split::Val } else { Split::Train });
        m.id.clone()
    });
    let wanted = split_img.clone();
    h.drive(move |t, w, cx| t.open_sample(SHAPES.into(), wanted, "run_x".into(), w, cx));
    h.settle();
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
    let ids: Vec<_> = h.drive(|t, _, cx| {
        let ids: Vec<_> = t.store.datasets.ready().unwrap().iter().map(|d| d.id.clone()).collect();
        ids.iter().for_each(|id| t.ensure_dataset(id, cx));
        ids
    });
    h.settle();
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
    h.activate("ds-empty-tile");
    h.settle();
    let (empty, all) = shown(&mut h, &other);
    assert!(0 < empty && empty < all);
    h.nav(Route::Dataset(HARD.into()));
    assert!(shown(&mut h, HARD) == hard && !h.read(|t| t.empty_only(HARD)));

    // 4. Truncating class list below stored class clears filtering.
    h.notify_settle(|t, _| {
        t.store.dataset.get_mut(HARD).and_then(|l| l.ready_mut()).unwrap().classes.truncate(3);
        t.store.datasets.ready_mut().unwrap().iter_mut().find(|d| d.id == HARD).unwrap().classes.truncate(3);
    });
    assert_eq!(shown(&mut h, HARD), (hard.1, hard.1));

    // 5. Data-source switch forgets old filters and preserves new picks before and after /system answers.
    let serve = || MockBackend::new(4200, true).with_data_dir("D:/data");
    let mut h = AppHarness::open_with(Arc::new(serve()));
    h.nav(Route::Dataset(HARD.into()));
    h.click_option("ds-class", 5);
    let (f, all) = shown(&mut h, HARD);
    assert!(f < all);
    let switch = |h: &mut AppHarness| {
        h.drive(move |t, _, cx| {
            t.ds_empty_of = Some(SHAPES.into());
            t.set_backend(Arc::new(serve()), ServerMode::Local, cx);
            t.store.system = Load::Loading;
        });
        h.settle();
        h.read(|t| assert!(t.store.system.ready().is_none() && !t.empty_only(SHAPES)));
    };
    let answer = |h: &mut AppHarness| {
        h.drive(|t, _, cx| {
            t.store.system = Load::Idle;
            t.ensure_core(cx);
        });
        h.settle();
        assert!(h.read(|t| t.store.system.ready().is_some()));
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
        let all = t.store.images.get(HARD).and_then(|l| l.ready()).unwrap();
        let hex: Vec<_> = (0..all.len()).filter(|&i| all[i].boxes.iter().any(|b| b.class == 4)).collect();
        let k = (1..hex.len() - 1).find(|&k| hex[k] != k).unwrap();
        (hex[k], all[hex[k]].id.clone(), all[hex[k + 1]].id.clone())
    });
    h.drive(move |t, w, cx| t.open_inspector(HARD.into(), at, w, cx));
    h.settle();
    h.drive(|t, _, cx| {
        assert_eq!(
            t.filtered_image(HARD, t.inspector.as_ref().unwrap().index).map(|m| m.id.as_str()),
            Some(from.as_str())
        );
        t.ds_class = Some((HARD.into(), 4));
        t.step_inspector(1, cx);
    });
    h.settle();
    assert_eq!(insp_img(&mut h, HARD).as_deref(), Some(next.as_str()));

    // 2. Class list truncation under open inspector keeps the shown image.
    let mut h = AppHarness::open();
    h.nav(Route::Dataset(HARD.into()));
    h.click_option("ds-class", 5);
    let (image, at) = h.read(|t| {
        let all = t.store.images.get(HARD).and_then(|l| l.ready()).unwrap();
        let (at, &i) = t.filtered_indices(HARD).iter().enumerate().find(|(k, i)| **i != *k).unwrap();
        (all[i].id.clone(), at)
    });
    h.drive(move |t, w, cx| t.open_inspector(HARD.into(), at, w, cx));
    h.settle();
    assert_eq!(insp_img(&mut h, HARD).as_deref(), Some(image.as_str()));
    h.notify_settle(|t, _| {
        t.store.dataset.get_mut(HARD).and_then(|l| l.ready_mut()).unwrap().classes.truncate(3);
        t.store.datasets.ready_mut().unwrap().iter_mut().find(|d| d.id == HARD).unwrap().classes.truncate(3);
    });
    let (f, all) = shown(&mut h, HARD);
    assert!(f == all && insp_img(&mut h, HARD).as_deref() == Some(image.as_str()));

    // 3. Clearing empty-images filter under open inspector keeps the shown image.
    let mut h = AppHarness::open();
    h.nav(Route::Dataset(HARD.into()));
    h.notify_settle(|t, _| t.ds_empty_of = Some(HARD.into()));
    let (image, at) = h.read(|t| {
        let all = t.store.images.get(HARD).and_then(|l| l.ready()).unwrap();
        let (at, &i) = t.filtered_indices(HARD).iter().enumerate().find(|(k, i)| **i != *k).unwrap();
        (all[i].id.clone(), at)
    });
    h.drive(move |t, w, cx| t.open_inspector(HARD.into(), at, w, cx));
    h.settle();
    assert_eq!(insp_img(&mut h, HARD).as_deref(), Some(image.as_str()));
    h.notify_settle(|t, _| t.ds_empty_of = None);
    assert_eq!(insp_img(&mut h, HARD).as_deref(), Some(image.as_str()));
}
