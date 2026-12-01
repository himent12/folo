//! `uniform_list`, scroll containers, scroll handles, and hover tooltips.

use std::{
    cell::{Cell, RefCell},
    ops::Range,
    path::PathBuf,
    rc::Rc,
    time::Duration,
};

use super::{draw, draw_one, open, quads, refresh_draw, sb, wheel};
use crate::{
    AppContext, Div, ExternalPaths, FileDropEvent, InteractiveElement, IntoElement, Modifiers, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, PlatformInput, Render, ScrollHandle,
    ScrollStrategy, Stateful, StatefulInteractiveElement, Styled, UniformListScrollHandle, anchored, canvas,
    div, point, px, rgb, uniform_list,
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

fn list_app(
    handle: UniformListScrollHandle,
) -> (crate::HeadlessApp, crate::AnyWindowHandle, Rc<RefCell<Vec<Range<usize>>>>) {
    let ranges = Rc::new(RefCell::new(Vec::new()));
    let r2 = ranges.clone();
    let (app, window) = open(move |_, _| {
        let ranges = r2.clone();
        div()
            .h(px(100.))
            .w(px(50.))
            .child(
                uniform_list("rows", 100, move |r, _, _| {
                    ranges.borrow_mut().push(r.clone());
                    row_divs(r, 20.)
                })
                .h_full()
                .track_scroll(handle.clone()),
            )
            .into_any_element()
    });
    (app, window, ranges)
}

fn painted_rows(scene: &crate::Scene) -> Vec<(u32, f32)> {
    quads(scene)
        .iter()
        .map(|q| {
            let rgba: crate::Rgba = q.background.solid.into();
            (
                ((rgba.r * 255.).round() as u32) << 16
                    | ((rgba.g * 255.).round() as u32) << 8
                    | (rgba.b * 255.).round() as u32,
                q.bounds.origin.y.0,
            )
        })
        .collect()
}

#[test]
fn visible_rows_scroll_to_item_and_geometry_clamping() {
    let handle = UniformListScrollHandle::new();
    let (mut app, window, ranges) = list_app(handle.clone());
    let scene = draw(&mut app, window);
    assert_eq!(*ranges.borrow(), vec![0..1, 0..5]);
    let rows = painted_rows(&scene);
    assert_eq!((rows.len(), rows[0], rows[4]), (5, (1, 0.), (5, 80.)));
    assert_eq!(
        (quads(&scene)[0].bounds, handle.0.borrow().last_item_height),
        (sb(0., 0., 50., 20.), Some(px(20.)))
    );

    handle.scroll_to_item(50, ScrollStrategy::Top);
    let scene = refresh_draw(&mut app, window);
    assert_eq!((ranges.borrow().last().cloned(), painted_rows(&scene)[0]), (Some(50..55), (51, 0.)));
    assert_eq!(*handle.0.borrow().base_handle.0.borrow().offset.borrow(), point(px(0.), px(-1000.)));

    handle.scroll_to_item(52, ScrollStrategy::Bottom);
    assert_eq!(painted_rows(&refresh_draw(&mut app, window))[0], (51, 0.));

    handle.scroll_to_item(10, ScrollStrategy::Bottom);
    let scene = refresh_draw(&mut app, window);
    assert_eq!(
        (ranges.borrow().last().cloned(), painted_rows(&scene).last().copied()),
        (Some(6..11), Some((11, 80.)))
    );

    use crate::elements::uniform_list::ListGeometry;
    let geom = ListGeometry {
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
}

#[test]
fn steady_frame_reuses_layout_and_updates_when_items_or_height_change() {
    let handle = UniformListScrollHandle::new();
    let (count, row_h, row_w) =
        (Rc::new(Cell::new(100usize)), Rc::new(Cell::new(20.0f32)), Rc::new(Cell::new(50.0f32)));
    let (c2, h2, w2, hr) = (count.clone(), row_h.clone(), row_w.clone(), handle.clone());
    let (mut app, window) = open(move |_, _| {
        let (n, h, w) = (c2.get(), h2.get(), w2.get());
        div()
            .flex()
            .flex_row()
            .items_start()
            .child(
                uniform_list("rows", n, move |r, _, _| {
                    r.map(|ix| div().h(px(h)).w(px(w)).bg(rgb(ix as u32 + 1))).collect::<Vec<_>>()
                })
                .max_h(px(100.))
                .track_scroll(hr.clone()),
            )
            .into_any_element()
    });
    let list_size = || handle.0.borrow().base_handle.0.borrow().bounds.size;

    draw(&mut app, window);
    assert_eq!(list_size(), crate::size(px(50.), px(100.)));

    refresh_draw(&mut app, window);
    let (answered, computed) = app.read(|cx| {
        cx.windows.get(&window.id).and_then(|w| w.as_ref()).map_or((0, 0), |w| {
            let tree = &w.layout_engine.as_ref().expect("engine").tree;
            (tree.answered_last, tree.computed_last)
        })
    });
    assert!(answered > 0 && computed == 0, "expected full reuse, got {answered} / {computed}");

    count.set(2);
    let scene = refresh_draw(&mut app, window);
    assert_eq!((list_size(), painted_rows(&scene)), (crate::size(px(50.), px(40.)), vec![(1, 0.), (2, 20.)]));

    row_h.set(30.);
    let scene = refresh_draw(&mut app, window);
    assert_eq!(
        (list_size(), painted_rows(&scene), quads(&scene)[0].bounds),
        (crate::size(px(50.), px(60.)), vec![(1, 0.), (2, 30.)], sb(0., 0., 50., 30.))
    );

    row_w.set(80.);
    let scene = refresh_draw(&mut app, window);
    assert_eq!((list_size(), quads(&scene)[0].bounds), (crate::size(px(80.), px(60.)), sb(0., 0., 80., 30.)));

    count.set(0);
    let scene = refresh_draw(&mut app, window);
    assert!(list_size() == crate::size(px(0.), px(0.)) && painted_rows(&scene).is_empty());
}

#[test]
fn uniform_list_scratch_pool_wheel_padding_and_edge_clamping() {
    let handle = UniformListScrollHandle::new();
    let (mut app, window, _) = list_app(handle.clone());
    draw(&mut app, window);
    let pool_info = |app: &crate::HeadlessApp| {
        app.read(|cx| {
            cx.windows.get(&window.id).and_then(|w| w.as_ref()).map_or((0, None), |w| {
                (w.element_scratch_pool.len(), w.element_scratch_pool.first().map(Vec::capacity))
            })
        })
    };
    assert!(pool_info(&app).0 == 1 && pool_info(&app).1.unwrap_or(0) >= 5);

    wheel(&mut app, window, 25., 50., 40.);
    assert!(!app.is_dirty(window));
    wheel(&mut app, window, 25., 50., -5000.);
    assert!(app.is_dirty(window));
    draw(&mut app, window);
    assert_eq!(*handle.0.borrow().base_handle.0.borrow().offset.borrow(), point(px(0.), px(-1900.)));
    wheel(&mut app, window, 25., 50., -40.);
    assert!(!app.is_dirty(window) && pool_info(&app).0 == 1);

    // Excess items truncated without panicking.
    let excess = draw_one(|_, _| {
        div()
            .h(px(40.))
            .w(px(50.))
            .child(uniform_list("excess", 10, |r, _, _| row_divs(0..r.len() + 3, 20.)).h_full())
            .into_any_element()
    });
    assert_eq!(painted_rows(&excess).len(), 2);

    // Vertical padding + border align rows and scroll max.
    let handle = UniformListScrollHandle::new();
    let h2 = handle.clone();
    let (mut app, window) = open(move |_, _| {
        div()
            .h(px(100.))
            .w(px(80.))
            .child(
                uniform_list("padded", 10, |r, _, _| row_divs(r, 20.))
                    .h_full()
                    .p(px(10.))
                    .border_2()
                    .track_scroll(h2.clone()),
            )
            .into_any_element()
    });
    let scene = draw(&mut app, window);
    let base = handle.0.borrow().base_handle.clone();
    let rows =
        |s: &crate::Scene| painted_rows(s).into_iter().filter(|&(c, _)| c > 0 && c <= 10).collect::<Vec<_>>();
    assert_eq!((base.max_offset().height, &rows(&scene)[..2]), (px(124.), &[(1, 12.), (2, 32.)][..]));
    base.set_offset(point(px(0.), px(-200.)));
    let scene = refresh_draw(&mut app, window);
    assert_eq!((base.offset().y, rows(&scene).last().copied()), (px(-124.), Some((10, 68.))));

    // Collapsed 0px viewport and out-of-bounds deferred scroll index never invert range or escape 0.
    let handle = UniformListScrollHandle::new();
    let (count, height) = (Rc::new(Cell::new(5usize)), Rc::new(Cell::new(0.0f32)));
    let (h2, c2, ht2) = (handle.clone(), count.clone(), height.clone());
    let (mut app, window) = open(move |_, _| {
        let n = c2.get();
        div()
            .h(px(ht2.get()))
            .w(px(80.))
            .child(
                uniform_list("edge", n, move |r, _, _| {
                    assert!(r.start <= r.end && r.end <= n);
                    row_divs(r, 20.)
                })
                .h_full()
                .pb(px(24.))
                .track_scroll(h2.clone()),
            )
            .into_any_element()
    });
    let base = handle.0.borrow().base_handle.clone();
    base.set_offset(point(px(0.), px(-124.)));
    draw(&mut app, window);
    height.set(100.);
    count.set(1);
    handle.scroll_to_item(5, ScrollStrategy::Top);
    refresh_draw(&mut app, window);
    assert_eq!(base.offset().y, px(0.));
}

#[test]
fn div_scroll_handle_nested_chaining_empty_padded_and_negative_bounds() {
    // 1. Scroll-to-item on first frame, container shift, and emptying children.
    let handle = ScrollHandle::new();
    let (count, top_margin) = (Rc::new(Cell::new(10usize)), Rc::new(Cell::new(0.0f32)));
    handle.scroll_to_item(8);
    let (h2, c2, tm2) = (handle.clone(), count.clone(), top_margin.clone());
    let (mut app, window) = open(move |_, _| {
        div()
            .size_full()
            .child(
                scroll_box("scroller", Some(100.), 60., &h2)
                    .mt(px(tm2.get()))
                    .children(row_divs(0..c2.get(), 20.)),
            )
            .into_any_element()
    });
    draw(&mut app, window);
    assert_eq!((handle.children_count(), handle.offset().y), (10, px(-120.)));
    top_margin.set(50.);
    handle.scroll_to_item(0);
    refresh_draw(&mut app, window);
    assert_eq!(handle.offset().y, px(0.));
    count.set(0);
    refresh_draw(&mut app, window);
    assert!(
        handle.children_count() == 0 && handle.bounds_for_item(0).is_none() && handle.offset().y == px(0.)
    );

    // 2. Nested scroll containers prevent outer scroll until inner reaches boundary.
    let (outer, inner, hits) = (ScrollHandle::new(), ScrollHandle::new(), Rc::new(Cell::new(0usize)));
    let (o2, i2, hits2) = (outer.clone(), inner.clone(), hits.clone());
    let (mut app, window) = open(move |_, _| {
        let h = hits2.clone();
        scroll_box("outer", Some(200.), 120., &o2)
            .child(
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
            .into_any_element()
    });
    draw(&mut app, window);
    assert_eq!((inner.max_offset().height, outer.max_offset().height), (px(60.), px(140.)));
    for (dy, want_in, want_out) in [(-30., -30., 0.), (-50., -60., 0.), (-40., -60., -40.)] {
        wheel(&mut app, window, 20., 20., dy);
        draw(&mut app, window);
        assert_eq!((inner.offset().y, outer.offset().y), (px(want_in), px(want_out)));
    }
    assert_eq!(hits.get(), 3);

    // 3. Empty padded scroll div, bordered scroll max_offset, and non-finite wheel deltas.
    let (outer, empty_in, bordered) = (ScrollHandle::new(), ScrollHandle::new(), ScrollHandle::new());
    let (o2, e2, b2) = (outer.clone(), empty_in.clone(), bordered.clone());
    let (mut app, window) = open(move |_, _| {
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
            .into_any_element()
    });
    draw(&mut app, window);
    assert_eq!((empty_in.max_offset().height, bordered.max_offset().height), (px(0.), px(108.)));
    wheel(&mut app, window, 20., 20., -30.);
    draw(&mut app, window);
    assert_eq!((empty_in.offset().y, outer.offset().y), (px(0.), px(-30.)));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        wheel(&mut app, window, 150., 50., bad);
        draw(&mut app, window);
        assert_eq!(bordered.offset().y, px(0.));
    }

    // 4. Negative scrolled child bounds do not inflate inner scroll or anchored size.
    let (outer, inner, ab) = (ScrollHandle::new(), ScrollHandle::new(), Rc::new(RefCell::new(None)));
    let (o2, i2, ab2) = (outer.clone(), inner.clone(), ab.clone());
    let (mut app, window) = open(move |_, _| {
        let ab = ab2.clone();
        scroll_box("outer-neg", Some(200.), 100., &o2)
            .child(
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
            .into_any_element()
    });
    draw(&mut app, window);
    assert_eq!(inner.max_offset().height, px(50.));
    outer.set_offset(point(px(0.), px(-300.)));
    refresh_draw(&mut app, window);
    assert_eq!((inner.max_offset().height, ab.borrow().unwrap().origin), (px(50.), point(px(10.), px(10.))));
}

#[test]
fn tooltip_does_not_appear_while_mouse_button_held_or_file_drag_active() {
    struct TipView;
    impl Render for TipView {
        fn render(&mut self, _: &mut crate::Window, _: &mut crate::Context<Self>) -> impl IntoElement {
            div().w(px(40.)).h(px(16.)).bg(rgb(0xabcdef))
        }
    }

    let built = Rc::new(Cell::new(0usize));
    let b2 = built.clone();
    let (mut app, window) = open(move |_, _| {
        let b = b2.clone();
        div()
            .size_full()
            .child(div().id("tip-target").w(px(80.)).h(px(40.)).bg(rgb(0x222222)).tooltip(move |_, cx| {
                b.set(b.get() + 1);
                cx.new(|_| TipView).into()
            }))
            .into_any_element()
    });
    draw(&mut app, window);

    for ev in [
        PlatformInput::MouseDown(MouseDownEvent {
            button: MouseButton::Left,
            position: point(px(150.), px(150.)),
            modifiers: Modifiers::none(),
            click_count: 1,
            first_mouse: false,
        }),
        PlatformInput::MouseMove(MouseMoveEvent {
            position: point(px(20.), px(20.)),
            pressed_button: Some(MouseButton::Left),
            modifiers: Modifiers::none(),
        }),
    ] {
        app.simulate_input(window, ev);
    }
    app.advance_clock(Duration::from_millis(700));
    draw(&mut app, window);
    assert_eq!(built.get(), 0);

    for ev in [
        PlatformInput::MouseUp(MouseUpEvent {
            button: MouseButton::Left,
            position: point(px(150.), px(150.)),
            modifiers: Modifiers::none(),
            click_count: 1,
        }),
        PlatformInput::FileDrop(FileDropEvent::Entered {
            position: point(px(20.), px(20.)),
            paths: ExternalPaths::new(vec![PathBuf::from("test.png")]),
        }),
    ] {
        app.simulate_input(window, ev);
        draw(&mut app, window);
    }
    app.advance_clock(Duration::from_millis(700));
    draw(&mut app, window);
    assert_eq!(built.get(), 0);
}
