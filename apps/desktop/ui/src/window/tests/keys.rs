//! Keyboard and focus: GPUI 0.2.2 dispatch order, context-dependent bindings, mouse-down focus,
//! Tab order with `focus_next` / `focus_prev`, and shared `tab_stop` mutation across clones.

use super::*;
use crate::{
    FocusHandle, InputHandler, InteractiveElement, KeyBinding, ParentElement, Styled, UTF16Selection, div,
};

crate::actions!(window_tests, [Alpha, Beta]);

type R = std::ops::Range<usize>;

struct Probe(Log);

impl InputHandler for Probe {
    fn selected_text_range(&mut self, _: bool, _: &mut Window, _: &mut App) -> Option<UTF16Selection> {
        None
    }
    fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<R> {
        None
    }
    fn text_for_range(&mut self, _: R, _: &mut Option<R>, _: &mut Window, _: &mut App) -> Option<String> {
        None
    }
    fn replace_text_in_range(&mut self, _: Option<R>, text: &str, _: &mut Window, _: &mut App) {
        self.0.borrow_mut().push(format!("text {text}"));
    }
    fn replace_and_mark_text_in_range(
        &mut self,
        _: Option<R>,
        _: &str,
        _: Option<R>,
        _: &mut Window,
        _: &mut App,
    ) {
    }
    fn unmark_text(&mut self, _: &mut Window, _: &mut App) {}
    fn bounds_for_range(&mut self, _: R, _: &mut Window, _: &mut App) -> Option<Bounds<Pixels>> {
        None
    }
    fn character_index_for_point(&mut self, _: Point<Pixels>, _: &mut Window, _: &mut App) -> Option<usize> {
        None
    }
}

#[test]
fn bindings_then_key_listeners_then_text_input_in_gpui_order() {
    let events = log();
    let (mut w, (outer, inner)) = Win::open_with(
        200.,
        100.,
        |cx| {
            cx.bind_keys([KeyBinding::new("a", Alpha, Some("Inner")), KeyBinding::new("b", Beta, None)]);
            (cx.focus_handle(), cx.focus_handle())
        },
        {
            let events = events.clone();
            move |(outer, inner): &(FocusHandle, FocusHandle), _, _| {
                let (rc, rb, ra, cb, ca) = (
                    push_fn(&events, "root capture"),
                    push_fn(&events, "root key"),
                    push_fn(&events, "root beta"),
                    push_fn(&events, "child key"),
                    push_fn(&events, "child alpha"),
                );
                let (probe_focus, probe_log) = (inner.clone(), events.clone());
                div()
                    .key_context("Root")
                    .track_focus(outer)
                    .size_full()
                    .capture_key_down(move |_, _, _| rc())
                    .on_key_down(move |_, _, _| rb())
                    .on_action(move |_: &Beta, _, _| ra())
                    .child(
                        box_div(50., 20.)
                            .key_context("Inner")
                            .track_focus(inner)
                            .on_key_down(move |_, _, _| cb())
                            .on_action(move |_: &Alpha, _, _| ca())
                            .child(paint_hook(move |win, cx| {
                                win.handle_input(&probe_focus, Probe(probe_log.clone()), cx);
                            })),
                    )
                    .into_any_element()
            }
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
        |handles, _, _| {
            div()
                .flex()
                .size_full()
                .children(handles.iter().map(|h| div().track_focus(h).w(px(50.)).h(px(20.))))
                .into_any_element()
        },
    );
    let focused = |w: &mut Win| {
        w.with(|win, cx| win.focused(cx).map(|h| handles.iter().position(|x| *x == h).unwrap()))
    };
    let next = |w: &mut Win, rev: bool| {
        w.with(|win, _| if rev { win.focus_prev() } else { win.focus_next() });
        w.frame();
        focused(w)
    };
    for (rev, want) in
        [(false, Some(0)), (false, Some(1)), (false, Some(3)), (false, Some(0)), (true, Some(3))]
    {
        assert_eq!(next(&mut w, rev), want);
    }
    w.down(110., 10.);
    assert_eq!(focused(&mut w), Some(2));
    w.frame();
    assert_eq!(next(&mut w, false), Some(3));
    w.with(|win, cx| {
        assert!(handles[3].is_focused(win) && !handles[0].contains_focused(win, cx));
        assert!(win.is_focus_mounted(&handles[0]) && !win.is_focus_mounted(&cx.focus_handle()));
    });

    // Mutating `tab_stop` on a sibling clone applies to pre-existing clones already tracked.
    let (mut w2, h2) = Win::open_with(
        300.,
        100.,
        |cx| (0..3).map(|_| cx.focus_handle().tab_stop(true)).collect::<Vec<_>>(),
        |handles, _, _| {
            let children: Vec<_> =
                handles.iter().map(|h| div().track_focus(h).w(px(50.)).h(px(20.))).collect();
            let _ = handles[1].clone().tab_stop(false);
            div().flex().size_full().children(children).into_any_element()
        },
    );
    let mut step = || {
        w2.with(|win, cx| {
            win.focus_next();
            win.focused(cx).map(|h| h2.iter().position(|x| *x == h).unwrap())
        })
    };
    assert_eq!((step(), step()), (Some(0), Some(2)));
}
