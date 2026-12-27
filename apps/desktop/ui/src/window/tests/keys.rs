//! Keyboard and focus: GPUI 0.2.2 dispatch order, context bindings, mouse focus, Tab order.

use super::*;
use crate::{
    FocusHandle, InputHandler, InteractiveElement, KeyBinding, ParentElement, Styled, UTF16Selection, div,
};

crate::actions!(window_tests, [Alpha, Beta]);
type R = std::ops::Range<usize>;

struct Probe(Log);
#[rustfmt::skip]
impl InputHandler for Probe {
    fn selected_text_range(&mut self, _: bool, _: &mut Window, _: &mut App) -> Option<UTF16Selection> { None }
    fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<R> { None }
    fn text_for_range(&mut self, _: R, _: &mut Option<R>, _: &mut Window, _: &mut App) -> Option<String> { None }
    fn replace_text_in_range(&mut self, _: Option<R>, t: &str, _: &mut Window, _: &mut App) { self.0.borrow_mut().push(format!("text {t}")); }
    fn replace_and_mark_text_in_range(&mut self, _: Option<R>, _: &str, _: Option<R>, _: &mut Window, _: &mut App) {}
    fn unmark_text(&mut self, _: &mut Window, _: &mut App) {}
    fn bounds_for_range(&mut self, _: R, _: &mut Window, _: &mut App) -> Option<Bounds<Pixels>> { None }
    fn character_index_for_point(&mut self, _: Point<Pixels>, _: &mut Window, _: &mut App) -> Option<usize> { None }
}

#[test]
fn bindings_then_key_listeners_then_text_input_in_gpui_order() {
    let events = log();
    let ev = events.clone();
    let (mut w, (outer, inner)) = Win::open_with(
        200.,
        100.,
        |cx| {
            cx.bind_keys([KeyBinding::new("a", Alpha, Some("Inner")), KeyBinding::new("b", Beta, None)]);
            (cx.focus_handle(), cx.focus_handle())
        },
        move |(outer, inner): &(FocusHandle, FocusHandle)| {
            let (pf, pl) = (inner.clone(), ev.clone());
            div()
                .key_context("Root")
                .track_focus(outer)
                .size_full()
                .capture_key_down(record(&ev, "root capture"))
                .on_key_down(record(&ev, "root key"))
                .on_action(record::<Beta>(&ev, "root beta"))
                .child(
                    box_div(50., 20.)
                        .key_context("Inner")
                        .track_focus(inner)
                        .on_key_down(record(&ev, "child key"))
                        .on_action(record::<Alpha>(&ev, "child alpha"))
                        .child(paint_hook(move |w, cx| w.handle_input(&pf, Probe(pl.clone()), cx))),
                )
        },
    );
    w.with(|win, _| win.focus(&inner));
    w.frame();
    for (src, ch, want) in [
        ("a", Some("a"), &["child alpha"][..]),
        ("b", Some("b"), &["root beta"][..]),
        ("x", Some("x"), &["root capture", "child key", "root key", "text x"][..]),
        ("ctrl-x", Some("x"), &["root capture", "child key", "root key"][..]),
    ] {
        w.key(src, ch);
        assert_eq!(take_log(&events), want, "key {src}");
    }
    w.with(|win, _| win.focus(&outer));
    w.key("a", Some("a"));
    assert_eq!(take_log(&events), ["root capture", "root key"]);
}

#[test]
fn tab_order_focus_on_mouse_down_and_shared_tab_stop_mutation() {
    let (mut w, handles) = Win::open_with(
        300.,
        100.,
        |cx| (0..4).map(|i| cx.focus_handle().tab_stop(i != 2)).collect::<Vec<_>>(),
        |hs| div().flex().size_full().children(hs.iter().map(|h| box_div(50., 20.).track_focus(h))),
    );
    let focused =
        |w: &mut Win| w.with(|win, cx| win.focused(cx).and_then(|h| handles.iter().position(|x| *x == h)));
    let step = |w: &mut Win, rev: bool| {
        w.with(|win, _| if rev { win.focus_prev() } else { win.focus_next() });
        w.frame();
        focused(w)
    };
    for (rev, want) in
        [(false, Some(0)), (false, Some(1)), (false, Some(3)), (false, Some(0)), (true, Some(3))]
    {
        assert_eq!(step(&mut w, rev), want);
    }
    w.down(110., 10.);
    assert_eq!(focused(&mut w), Some(2));
    w.frame();
    assert_eq!(step(&mut w, false), Some(3));
    w.with(|win, cx| {
        assert!(handles[3].is_focused(win) && !handles[0].contains_focused(win, cx));
        assert!(win.is_focus_mounted(&handles[0]) && !win.is_focus_mounted(&cx.focus_handle()));
    });

    // Mutating `tab_stop` on a sibling clone affects pre-existing tracked clones.
    let (mut w2, h2) = Win::open_with(
        300.,
        100.,
        |cx| (0..3).map(|_| cx.focus_handle().tab_stop(true)).collect::<Vec<_>>(),
        |hs| {
            let children: Vec<_> = hs.iter().map(|h| box_div(50., 20.).track_focus(h)).collect();
            let _ = hs[1].clone().tab_stop(false);
            div().flex().size_full().children(children)
        },
    );
    let mut next2 = || {
        w2.with(|win, cx| {
            win.focus_next();
            win.focused(cx).and_then(|h| h2.iter().position(|x| *x == h))
        })
    };
    assert_eq!((next2(), next2()), (Some(0), Some(2)));
}

#[test]
fn passthrough_divs_skip_dispatch_nodes_and_hidden_sibling_balances_stack() {
    let events = log();
    let ev = events.clone();
    let (mut w, (root_fh, hidden_fh, active_fh)) = Win::open_with(
        240.,
        100.,
        |cx| {
            cx.bind_keys([
                KeyBinding::new("a", Alpha, Some("HiddenCtx")),
                KeyBinding::new("b", Beta, Some("ActiveCtx")),
            ]);
            (cx.focus_handle(), cx.focus_handle(), cx.focus_handle())
        },
        move |(root_fh, hidden_fh, active_fh): &(FocusHandle, FocusHandle, FocusHandle)| {
            // Multiple nested plain layout divs between dispatch-bearing nodes must not allocate
            // extra dispatch nodes, and a hidden interactive sibling must pop its dispatch node.
            div()
                .key_context("Root")
                .track_focus(root_fh)
                .size_full()
                .child(div().flex().child(
                    div().invisible().key_context("HiddenCtx").track_focus(hidden_fh).on_action(record::<
                        Alpha,
                    >(
                        &ev,
                        "hidden alpha",
                    )),
                ))
                .child(
                    div().flex().child(
                        div().flex().child(
                            box_div(80., 24.)
                                .key_context("ActiveCtx")
                                .track_focus(active_fh)
                                .on_action(record::<Alpha>(&ev, "active alpha"))
                                .on_action(record::<Beta>(&ev, "active beta"))
                                .child("label"),
                        ),
                    ),
                )
        },
    );
    w.with(|win, _| win.focus(&active_fh));
    w.frame();
    // Only the 3 dispatch-bearing divs (root, hidden, active) allocate nodes; plain wrappers do not.
    w.with(|win, _| assert_eq!(win.rendered_frame.dispatch_tree.len(), 3));
    assert!(hidden_fh != active_fh && root_fh != active_fh);

    // Active sibling must receive its own context action (Beta) and must NOT inherit HiddenCtx (Alpha).
    w.key("b", Some("b"));
    assert_eq!(take_log(&events), ["active beta"]);
    w.key("a", Some("a"));
    assert!(take_log(&events).is_empty(), "hidden sibling context must not leak into active sibling");
}

#[test]
fn plain_wrapper_around_custom_canvas_isolates_direct_window_key_listener_from_focused_sibling() {
    let events = log();
    let ev = events.clone();
    let (mut w, (root_fh, sibling_fh)) = Win::open_with(
        240.,
        100.,
        |cx| (cx.focus_handle(), cx.focus_handle()),
        move |(root_fh, sibling_fh): &(FocusHandle, FocusHandle)| {
            let ev_canvas = ev.clone();
            let ev_sib = ev.clone();
            div()
                .track_focus(root_fh)
                .size_full()
                .child(
                    // Plain non-interactive wrapper containing a custom Canvas that registers a
                    // key listener directly on `Window`: must retain its own dispatch node so
                    // sibling focus does not trigger it.
                    div().flex().child(paint_hook(move |w, _| {
                        let ev_c = ev_canvas.clone();
                        w.on_key_event(move |_: &crate::KeyDownEvent, phase, _, _| {
                            if phase == crate::DispatchPhase::Bubble {
                                ev_c.borrow_mut().push("canvas key".into());
                            }
                        });
                    })),
                )
                .child(div().flex().child(
                    box_div(80., 24.).track_focus(sibling_fh).on_key_down(record(&ev_sib, "sibling key")),
                ))
        },
    );
    let _ = root_fh;
    w.with(|win, _| win.focus(&sibling_fh));
    w.frame();
    w.key("x", Some("x"));
    assert_eq!(
        take_log(&events),
        ["sibling key"],
        "custom canvas key listener in an unrelated sibling wrapper must not fire"
    );
}

#[test]
fn inline_text_and_interactivity_stay_compact_and_enforce_phases() {
    use crate::{
        AnyElement, AvailableSpace, Interactivity, IntoElement, SharedString, StyleRefinement, size,
    };

    assert!(
        std::mem::size_of::<AnyElement>() <= 24,
        "AnyElement grew to {} bytes",
        std::mem::size_of::<AnyElement>()
    );
    assert!(
        std::mem::size_of::<Interactivity>() < std::mem::size_of::<StyleRefinement>() + 80,
        "Interactivity grew to {} bytes (StyleRefinement is {} bytes)",
        std::mem::size_of::<Interactivity>(),
        std::mem::size_of::<StyleRefinement>()
    );

    let mut literal = "lit".into_any_element();
    assert_eq!(literal.downcast_mut::<SharedString>().map(|s| s.as_str()), Some("lit"));

    let mut el = SharedString::from("hello").into_any_element();
    assert_eq!(el.downcast_mut::<SharedString>().map(|s| s.as_str()), Some("hello"));
    if let Some(s) = el.downcast_mut::<SharedString>() {
        *s = SharedString::from("world");
    }

    let (mut w, ()) = Win::open_with(200., 80., |_| (), |_| div().size_full());
    w.with(|win, cx| {
        let measured = el.layout_as_root(
            size(AvailableSpace::Definite(px(200.)), AvailableSpace::Definite(px(80.))),
            win,
            cx,
        );
        assert!(measured.width > px(0.) && measured.height > px(0.));
        assert!(el.downcast_mut::<SharedString>().is_none());
        el.prepaint(win, cx);
        el.paint(win, cx);
    });

    // Out-of-order phase calls must still panic cleanly.
    let mut unlaid = "oops".into_any_element();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        w.with(|win, cx| {
            unlaid.prepaint(win, cx);
        });
    }));
    assert!(res.is_err(), "prepaint before request_layout must panic");

    let mut unprepainted = String::from("oops2").into_any_element();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        w.with(|win, cx| {
            let _ = unprepainted.request_layout(win, cx);
            unprepainted.paint(win, cx);
        });
    }));
    assert!(res.is_err(), "paint before prepaint must panic");
}
