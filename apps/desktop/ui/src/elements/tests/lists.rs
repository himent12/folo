//! `uniform_list`, scroll containers, scroll handles, and hover tooltips.

use std::{
    cell::{Cell, RefCell},
    ops::Range,
    path::PathBuf,
    rc::Rc,
};

use super::{Win, box_div, draw_one, open, quads, sb};
use crate::{
    AppContext, Div, ExternalPaths, FileDropEvent, InteractiveElement, IntoElement, MouseButton,
    MouseMoveEvent, ParentElement, PlatformInput, Render, ScrollHandle, ScrollStrategy, Stateful,
    StatefulInteractiveElement, Styled, UniformListScrollHandle, anchored, canvas, div, point, px, rgb,
    uniform_list,
};

fn row_divs(range: Range<usize>, h: f32) -> Vec<Div> {
    range.map(|ix| div().h(px(h)).w_full().bg(rgb(ix as u32 + 1))).collect()
}

fn scroll_box(id: &'static str, w: Option<f32>, h: f32, handle: &ScrollHandle) -> Stateful<Div> {
    let d = div().id(id).h(px(h)).overflow_y_scroll().track_scroll(handle);
    match w {
        Some(w) => d.w(px(w)),
        None => d.w_full(),
    }
}

fn list_app(handle: UniformListScrollHandle) -> (Win, Rc<RefCell<Vec<Range<usize>>>>) {
    let ranges: Rc<RefCell<Vec<Range<usize>>>> = Rc::default();
    let r2 = ranges.clone();
    let win = open(move |_, _| {
        let r2 = r2.clone();
        box_div(50., 100.).child(
            uniform_list("rows", 100, move |r, _, _| {
                r2.borrow_mut().push(r.clone());
                row_divs(r, 20.)
            })
            .h_full()
            .track_scroll(handle.clone()),
        )
    });
    (win, ranges)
}

fn painted_rows(scene: &crate::Scene) -> Vec<(u32, f32)> {
    quads(scene)
        .iter()
        .map(|q| {
            let c: crate::Rgba = q.background.solid.into();
            (
                ((c.r * 255.).round() as u32) << 16
                    | ((c.g * 255.).round() as u32) << 8
                    | (c.b * 255.).round() as u32,
                q.bounds.origin.y.0,
            )
        })
        .collect()
}

#[test]
fn uniform_list_rows_scrolling_reuse_pool_padding_and_clamping() {
    let handle = UniformListScrollHandle::new();
    let (mut win, ranges) = list_app(handle.clone());
    let scene = win.draw();
    assert_eq!(*ranges.borrow(), vec![0..1, 0..5]);
    let rows = painted_rows(scene);
    assert_eq!((rows.len(), rows[0], rows[4]), (5, (1, 0.), (5, 80.)));
    assert_eq!(
        (quads(scene)[0].bounds, handle.0.borrow().last_item_height),
        (sb(0., 0., 50., 20.), Some(px(20.)))
    );

    handle.scroll_to_item(50, ScrollStrategy::Top);
    let scene = win.refresh_draw();
    assert_eq!((ranges.borrow().last().cloned(), painted_rows(scene)[0]), (Some(50..55), (51, 0.)));
    assert_eq!(*handle.0.borrow().base_handle.0.borrow().offset.borrow(), point(px(0.), px(-1000.)));

    handle.scroll_to_item(52, ScrollStrategy::Bottom);
    assert_eq!(painted_rows(win.refresh_draw())[0], (51, 0.));
    handle.scroll_to_item(10, ScrollStrategy::Bottom);
    let scene = win.refresh_draw();
    assert_eq!(
        (ranges.borrow().last().cloned(), painted_rows(scene).last().copied()),
        (Some(6..11), Some((11, 80.)))
    );

    let pool_info = |win: &Win| {
        win.read(|w| (w.element_scratch_pool.len(), w.element_scratch_pool.first().map(Vec::capacity)))
    };
    assert!(pool_info(&win).0 == 1 && pool_info(&win).1.unwrap_or(0) >= 5);
    handle.scroll_to_item(0, ScrollStrategy::Top);
    win.refresh_draw();
    win.wheel(25., 50., 40.);
    assert!(!win.is_dirty());
    win.wheel(25., 50., -5000.);
    assert!(win.is_dirty());
    win.frame();
    assert_eq!(*handle.0.borrow().base_handle.0.borrow().offset.borrow(), point(px(0.), px(-1900.)));
    win.wheel(25., 50., -40.);
    assert!(!win.is_dirty() && pool_info(&win).0 == 1);

    let geom = crate::elements::uniform_list::ListGeometry {
        item_height: px(20.),
        padding: Default::default(),
        list_height: px(100.),
        content_height: px(2000.),
    };
    for (ix, strat, y, want) in [
        (50, ScrollStrategy::Center, 0., -960.),
        (99, ScrollStrategy::Top, 0., -1900.),
        (0, ScrollStrategy::Bottom, -500., 0.),
        (2, ScrollStrategy::Top, 0., 0.),
    ] {
        assert_eq!(geom.scroll_to_item(ix, strat, px(y)), px(want));
    }

    // Steady reuse and updates when count/height/width change.
    let handle = UniformListScrollHandle::new();
    let (count, row_h, row_w) =
        (Rc::new(Cell::new(100usize)), Rc::new(Cell::new(20.0f32)), Rc::new(Cell::new(50.0f32)));
    let (c2, h2, w2, hr) = (count.clone(), row_h.clone(), row_w.clone(), handle.clone());
    let mut win = open(move |_, _| {
        let (n, h, rw) = (c2.get(), h2.get(), w2.get());
        div().flex().flex_row().items_start().child(
            uniform_list("rows", n, move |r, _, _| {
                r.map(|ix| div().h(px(h)).w(px(rw)).bg(rgb(ix as u32 + 1))).collect::<Vec<_>>()
            })
            .max_h(px(100.))
            .track_scroll(hr.clone()),
        )
    });
    let list_size = || handle.0.borrow().base_handle.0.borrow().bounds.size;
    win.frame();
    assert_eq!(list_size(), crate::size(px(50.), px(100.)));
    win.refresh_draw();
    let (ans, comp) = win.layout_stats();
    assert!(ans > 0 && comp == 0);
    count.set(2);
    assert_eq!(
        (painted_rows(win.refresh_draw()), list_size()),
        (vec![(1, 0.), (2, 20.)], crate::size(px(50.), px(40.)))
    );
    row_h.set(30.);
    let s = win.refresh_draw();
    assert_eq!(
        (list_size(), painted_rows(s), quads(s)[0].bounds),
        (crate::size(px(50.), px(60.)), vec![(1, 0.), (2, 30.)], sb(0., 0., 50., 30.))
    );
    row_w.set(80.);
    let s = win.refresh_draw();
    assert_eq!((list_size(), quads(s)[0].bounds), (crate::size(px(80.), px(60.)), sb(0., 0., 80., 30.)));
    count.set(0);
    assert!(painted_rows(win.refresh_draw()).is_empty() && list_size() == crate::size(px(0.), px(0.)));

    // Excess items truncated, vertical padding/border alignment, and collapsed 0px viewport clamping.
    let excess = draw_one(|| {
        box_div(50., 40.).child(uniform_list("excess", 10, |r, _, _| row_divs(0..r.len() + 3, 20.)).h_full())
    });
    assert_eq!(painted_rows(&excess).len(), 2);

    let handle = UniformListScrollHandle::new();
    let h2 = handle.clone();
    let mut win = open(move |_, _| {
        box_div(80., 100.).child(
            uniform_list("padded", 10, |r, _, _| row_divs(r, 20.))
                .h_full()
                .p(px(10.))
                .border_2()
                .track_scroll(h2.clone()),
        )
    });
    let scene = win.draw();
    let base = handle.0.borrow().base_handle.clone();
    let rows =
        |s: &crate::Scene| painted_rows(s).into_iter().filter(|&(c, _)| c > 0 && c <= 10).collect::<Vec<_>>();
    assert_eq!((base.max_offset().height, &rows(scene)[..2]), (px(124.), &[(1, 12.), (2, 32.)][..]));
    base.set_offset(point(px(0.), px(-200.)));
    assert_eq!((rows(win.refresh_draw()).last().copied(), base.offset().y), (Some((10, 68.)), px(-124.)));

    let handle = UniformListScrollHandle::new();
    let (count, height) = (Rc::new(Cell::new(5usize)), Rc::new(Cell::new(0.0f32)));
    let (h2, c2, ht2) = (handle.clone(), count.clone(), height.clone());
    let mut win = open(move |_, _| {
        let n = c2.get();
        box_div(80., ht2.get()).child(
            uniform_list("edge", n, move |r, _, _| {
                assert!(r.start <= r.end && r.end <= n);
                row_divs(r, 20.)
            })
            .h_full()
            .pb(px(24.))
            .track_scroll(h2.clone()),
        )
    });
    let base = handle.0.borrow().base_handle.clone();
    base.set_offset(point(px(0.), px(-124.)));
    win.frame();
    height.set(100.);
    count.set(1);
    handle.scroll_to_item(5, ScrollStrategy::Top);
    win.refresh_draw();
    assert_eq!(base.offset().y, px(0.));
}

#[test]
fn div_scroll_handle_nested_chaining_empty_padded_negative_bounds_and_tooltip_suppression() {
    let handle = ScrollHandle::new();
    let (count, top_margin) = (Rc::new(Cell::new(10usize)), Rc::new(Cell::new(0.0f32)));
    handle.scroll_to_item(8);
    let (h2, c2, tm2) = (handle.clone(), count.clone(), top_margin.clone());
    let mut win = open(move |_, _| {
        div().size_full().child(
            scroll_box("scroller", Some(100.), 60., &h2)
                .mt(px(tm2.get()))
                .children(row_divs(0..c2.get(), 20.)),
        )
    });
    win.frame();
    assert_eq!((handle.children_count(), handle.offset().y), (10, px(-120.)));
    top_margin.set(50.);
    handle.scroll_to_item(0);
    win.refresh_draw();
    assert_eq!(handle.offset().y, px(0.));
    count.set(0);
    win.refresh_draw();
    assert!(
        handle.children_count() == 0 && handle.bounds_for_item(0).is_none() && handle.offset().y == px(0.)
    );

    // Nested scroll containers prevent outer scroll until inner hits boundary.
    let (outer, inner, hits) = (ScrollHandle::new(), ScrollHandle::new(), Rc::new(Cell::new(0usize)));
    let (o2, i2, hits2) = (outer.clone(), inner.clone(), hits.clone());
    let mut win = open(move |_, _| {
        let h = hits2.clone();
        scroll_box("outer", Some(200.), 120., &o2).child(
            div()
                .flex()
                .flex_col()
                .child(
                    scroll_box("inner", None, 60., &i2)
                        .on_scroll_wheel(move |_, _, _| h.set(h.get() + 1))
                        .child(div().h(px(120.)).w_full()),
                )
                .child(div().h(px(200.)).w_full()),
        )
    });
    win.frame();
    assert_eq!((inner.max_offset().height, outer.max_offset().height), (px(60.), px(140.)));
    for (dy, want_in, want_out) in [(-30., -30., 0.), (-50., -60., 0.), (-40., -60., -40.)] {
        win.wheel(20., 20., dy);
        win.frame();
        assert_eq!((inner.offset().y, outer.offset().y), (px(want_in), px(want_out)));
    }
    assert_eq!(hits.get(), 3);

    // Empty padded scroll div, bordered scroll max_offset, and non-finite wheel deltas.
    let (outer, empty_in, bordered) = (ScrollHandle::new(), ScrollHandle::new(), ScrollHandle::new());
    let (o2, e2, b2) = (outer.clone(), empty_in.clone(), bordered.clone());
    let mut win = open(move |_, _| {
        div()
            .flex()
            .flex_row()
            .child(
                scroll_box("outer-empty", Some(100.), 100., &o2).child(
                    div()
                        .flex()
                        .flex_col()
                        .child(scroll_box("empty-padded", None, 60., &e2).p(px(16.)))
                        .child(div().h(px(200.)).w_full()),
                ),
            )
            .child(
                scroll_box("bordered-scroll", Some(100.), 100., &b2)
                    .border_4()
                    .border_color(rgb(0x444444))
                    .child(div().h(px(200.)).w_full().bg(rgb(0x11aa22))),
            )
    });
    win.frame();
    assert_eq!((empty_in.max_offset().height, bordered.max_offset().height), (px(0.), px(108.)));
    win.wheel(20., 20., -30.);
    win.frame();
    assert_eq!((empty_in.offset().y, outer.offset().y), (px(0.), px(-30.)));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        win.wheel(150., 50., bad);
        win.frame();
        assert_eq!(bordered.offset().y, px(0.));
    }

    // Negative scrolled child bounds do not inflate inner scroll or anchored size.
    let (outer, inner, ab) = (ScrollHandle::new(), ScrollHandle::new(), Rc::new(RefCell::new(None)));
    let (o2, i2, ab2) = (outer.clone(), inner.clone(), ab.clone());
    let mut win = open(move |_, _| {
        let ab = ab2.clone();
        scroll_box("outer-neg", Some(200.), 100., &o2).child(
            div()
                .flex()
                .flex_col()
                .child(scroll_box("inner-neg", None, 100., &i2).child(div().h(px(150.)).w_full()))
                .child(
                    div().relative().h(px(40.)).w_full().child(
                        anchored()
                            .position(point(px(10.), px(10.)))
                            .snap_to_window_with_margin(px(0.))
                            .child(
                                canvas(move |b, _, _| *ab.borrow_mut() = Some(b), |_, _, _, _| {})
                                    .w(px(60.))
                                    .h(px(30.)),
                            ),
                    ),
                )
                .child(div().h(px(400.)).w_full()),
        )
    });
    win.frame();
    assert_eq!(inner.max_offset().height, px(50.));
    outer.set_offset(point(px(0.), px(-300.)));
    win.refresh_draw();
    assert_eq!((inner.max_offset().height, ab.borrow().unwrap().origin), (px(50.), point(px(10.), px(10.))));

    // Tooltip stays suppressed while mouse button held or file drag active.
    struct TipView;
    impl Render for TipView {
        fn render(&mut self, _: &mut crate::Window, _: &mut crate::Context<Self>) -> impl IntoElement {
            box_div(40., 16.).bg(rgb(0xabcdef))
        }
    }
    let built = Rc::new(Cell::new(0usize));
    let b2 = built.clone();
    let mut win = open(move |_, _| {
        let b = b2.clone();
        div().size_full().child(div().id("tip").w(px(80.)).h(px(40.)).bg(rgb(0x222222)).tooltip(
            move |_, cx| {
                b.set(b.get() + 1);
                cx.new(|_| TipView).into()
            },
        ))
    });
    win.frame();
    win.down(150., 150.);
    win.input(PlatformInput::MouseMove(MouseMoveEvent {
        position: point(px(20.), px(20.)),
        pressed_button: Some(MouseButton::Left),
        ..Default::default()
    }));
    win.advance_ms(700);
    win.frame();
    win.up(150., 150.);
    win.frame();
    win.file_drop(FileDropEvent::Entered {
        position: point(px(20.), px(20.)),
        paths: ExternalPaths::new(vec![PathBuf::from("test.png")]),
    });
    win.frame();
    win.advance_ms(700);
    win.frame();
    assert_eq!(built.get(), 0);
}
