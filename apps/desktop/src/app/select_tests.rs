//! Selects whose chosen option matters (review r5): clicks on the chosen option call back,
//! unset selects allow picking option 0 by pointer and keys, and long selects scroll into view.

use super::Route;
use super::test_helpers::AppHarness;
use crate::bench::BenchTab;

#[test]
fn select_repick_unset_option0_and_long_menu_first_frame_scroll() {
    // 1. Re-picking New run's dataset re-checks server counts and lifts block.
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| t.open_new_run(Some("ds_8f2c"), w, cx));
    h.frame();
    let at = h.drive(|t, _, _| {
        t.store.datasets.ready_mut().unwrap().iter_mut().find(|d| d.id == "ds_8f2c").unwrap().splits.train =
            0;
        assert!(t.dataset_blocked().is_some());
        t.store.datasets.ready().unwrap().iter().position(|d| d.id == "ds_8f2c").unwrap()
    });
    h.frame();
    h.click_option("nr-dataset", at);
    h.read(|t| assert!(t.new_run.as_ref().unwrap().dataset == "ds_8f2c" && t.dataset_blocked().is_none()));

    // 2. Unset New loop teacher lets option 0 be picked by pointer and by keys.
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        t.navigate(Route::Bench("bn_5e12".into()), w, cx);
        t.ensure_bench("bn_5e12", cx);
        t.ensure_agents(cx);
    });
    h.frame();
    let first = h.drive(|t, _, cx| {
        t.bench.tab = BenchTab::Loops;
        t.open_new_loop(cx);
        let b = t.bench.list.ready().unwrap().iter().find(|b| b.id == "bn_5e12").unwrap().clone();
        t.bench_teachers(&b).first().unwrap().id.clone()
    });
    h.frame();
    h.notify_frame(|t, _| t.bench.new_loop.as_mut().unwrap().teacher = None);
    h.click_option("bench-loop-teacher", 0);
    assert_eq!(h.read(|t| t.bench.new_loop.as_ref().unwrap().teacher.clone()), Some(first.clone()));
    h.notify_frame(|t, _| t.bench.new_loop.as_mut().unwrap().teacher = None);
    h.drive(|t, w, cx| w.focus(&t.fh("bench-loop-teacher", cx)));
    for k in ["enter", "home", "enter"] {
        h.press(k);
    }
    assert_eq!(h.read(|t| t.bench.new_loop.as_ref().unwrap().teacher.clone()), Some(first));

    // 3. Class filter stays per dataset, clears out-of-range class by pointer/keys, and long select scrolls option into view.
    let mut h = AppHarness::open();
    let (hard, shapes) = (Route::Dataset("ds_3b91".into()), Route::Dataset("ds_8f2c".into()));
    let filter = |h: &mut AppHarness| {
        h.read(|t| match &t.route {
            Route::Dataset(open) => t.ds_class.as_ref().filter(|(of, _)| of == open).map(|(_, c)| *c),
            _ => None,
        })
    };
    h.nav(hard);
    h.click_option("ds-class", 5);
    assert_eq!(filter(&mut h), Some(4));
    h.nav(shapes.clone());
    assert_eq!(filter(&mut h), None);
    h.read(|t| {
        let all = t.store.images.get("ds_8f2c").and_then(|l| l.ready()).map_or(0, Vec::len);
        assert!(all > 0 && t.filtered_indices("ds_8f2c").len() == all);
    });
    h.click_option("ds-class", 2);
    assert_eq!(filter(&mut h), Some(1));
    h.nav(Route::Datasets);
    h.nav(shapes);
    assert_eq!(filter(&mut h), Some(1));

    h.notify_frame(|t, _| t.ds_class = Some(("ds_8f2c".into(), 4)));
    h.click_option("ds-class", 0);
    assert_eq!(filter(&mut h), None);
    h.notify_frame(|t, _| t.ds_class = Some(("ds_8f2c".into(), 4)));
    h.drive(|t, w, cx| w.focus(&t.fh("ds-class", cx)));
    for k in ["enter", "home", "enter"] {
        h.press(k);
    }
    assert_eq!(filter(&mut h), None);

    h.drive(|t, w, cx| {
        t.store.dataset.get_mut("ds_8f2c").and_then(|l| l.ready_mut()).unwrap().classes =
            (0..25).map(|i| format!("cls_{i:02}")).collect();
        t.ds_class = Some(("ds_8f2c".into(), 20));
        w.focus(&t.fh("ds-class", cx));
        cx.notify();
    });
    h.frame();
    h.press("enter");
    h.read(|t| {
        assert!(
            t.menu_open == Some("ds-class") && t.menu_hl == 21 && f32::from(t.menu_scroll.offset().y) < 0.
        )
    });
}
