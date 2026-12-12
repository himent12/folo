//! Mouse tests: hover, clicks, capture/bubble, occlude, group hover/active, cursors,
//! tooltips, window controls, file drops, cancelled presses, focus/hover interleaving, hitbox clipping.

use std::{cell::Cell, path::PathBuf};

use super::*;
use crate::{
    ContentMask, CursorStyle, DispatchPhase, DragMoveEvent, ExternalPaths, FileDropEvent, FluentBuilder,
    HitboxBehavior, InteractiveElement, MouseExitEvent, ParentElement, StatefulInteractiveElement, Styled,
    WindowControlArea, div,
    window::{MouseDownEntry, MouseMoveEntry},
};

fn drop_enter(w: &mut Win, x: f32, y: f32, name: &str) {
    w.file_drop(FileDropEvent::Entered {
        position: point(px(x), px(y)),
        paths: ExternalPaths(smallvec::smallvec![PathBuf::from(name)]),
    });
}

fn drop_target(events: &Log) -> Win {
    let ev = events.clone();
    Win::open_1x(200., 100., move |_, _| {
        let ev = ev.clone();
        div()
            .size_full()
            .child(box_div(100., 50.).id("target").bg(color(1)).hover(|s| s.bg(color(2))).on_drop(
                move |p: &ExternalPaths, _, _| {
                    ev.borrow_mut().push(format!("drop {}", p.paths()[0].display()))
                },
            ))
            .into_any_element()
    })
}

fn tipped_win(shown: Rc<Cell<bool>>, drops: Rc<Cell<u32>>) -> Win {
    Win::open_1x(300., 200., move |_, _| {
        let d = drops.clone();
        let tipped = box_div(50., 20.).id("tipped").tooltip(move |_, cx| {
            let d = d.clone();
            cx.new(|_| Tip(30., 10., Some(d))).into()
        });
        div().size_full().children(shown.get().then_some(tipped)).into_any_element()
    })
}

fn show_tip(w: &mut Win) {
    w.move_to(10., 10.);
    w.advance_ms(500);
    w.frame();
    assert!(w.has_quad(color(9)));
}

#[test]
fn hover_group_hover_and_cursor_style() {
    let mut w = Win::open_1x(200., 100., |_, _| {
        div()
            .size_full()
            .child(box_div(50., 20.).id("button").bg(color(1)).hover(|s| s.bg(color(2))))
            .into_any_element()
    });
    w.move_frame(150., 50.);
    assert!(w.has_quad(color(1)));
    w.move_to(10., 10.);
    assert!(w.is_dirty());
    w.frame();
    assert!(w.has_quad(color(2)) && w.no_quad(color(1)));
    w.move_to(30., 12.);
    assert!(!w.is_dirty());
    w.move_to(150., 50.);
    assert!(w.is_dirty());
    w.frame();
    assert!(w.has_quad(color(1)));
    w.move_frame(10., 10.);
    assert!(w.has_quad(color(2)));
    w.set_hovered(false);
    assert!(w.is_dirty());
    w.frame();
    assert!(w.has_quad(color(1)));

    let mut g = Win::open_1x(200., 100., |_, _| {
        div()
            .size_full()
            .child(
                box_div(100., 40.)
                    .group("row")
                    .child(box_div(10., 10.).bg(color(1)).group_hover("row", |s| s.bg(color(2)))),
            )
            .into_any_element()
    });
    g.move_frame(150., 80.);
    assert!(g.has_quad(color(1)));
    g.move_to(80., 30.);
    assert!(g.is_dirty());
    g.frame();
    assert!(g.has_quad(color(2)));
    g.move_frame(150., 80.);
    assert!(g.has_quad(color(1)));

    let mut cur = Win::open_1x(200., 100., |_, _| {
        div()
            .size_full()
            .cursor_pointer()
            .child(box_div(50., 50.).cursor(CursorStyle::IBeam))
            .into_any_element()
    });
    for (x, y, want) in [(10., 10., CursorStyle::IBeam), (100., 10., CursorStyle::PointingHand)] {
        cur.move_to(x, y);
        assert_eq!(cur.app.platform().cursor_style.get(), want);
    }
}

#[test]
fn click_click_out_capture_bubble_and_occlude() {
    let events = log();
    let ev = events.clone();
    let mut w = Win::open_1x(200., 100., move |_, _| {
        let (a, b) = (ev.clone(), push_fn(&ev, "down out"));
        div()
            .size_full()
            .child(
                box_div(50., 20.)
                    .id("button")
                    .on_click(move |e, _, _| a.borrow_mut().push(format!("click {}", e.click_count())))
                    .on_mouse_down_out(move |_, _, _| b()),
            )
            .into_any_element()
    });
    for ((dx, dy), (ux, uy)) in
        [((10., 10.), (12., 12.)), ((10., 10.), (150., 50.)), ((150., 50.), (10., 10.))]
    {
        w.down(dx, dy);
        w.up(ux, uy);
        w.frame();
    }
    assert_eq!(take_log(&events), ["click 1", "down out"]);

    let stop = Rc::new(Cell::new(false));
    let (ev, st) = (events.clone(), stop.clone());
    let mut cb = Win::open_1x(200., 100., move |_, _| {
        let (pc, pb, cc, cbl) = (
            push_fn(&ev, "parent capture"),
            push_fn(&ev, "parent bubble"),
            push_fn(&ev, "child capture"),
            push_fn(&ev, "child bubble"),
        );
        let st = st.clone();
        div()
            .size_full()
            .capture_any_mouse_down(move |_, _, _| pc())
            .on_mouse_down(MouseButton::Left, move |_, _, _| pb())
            .child(box_div(50., 20.).capture_any_mouse_down(move |_, _, _| cc()).on_mouse_down(
                MouseButton::Left,
                move |_, _, cx| {
                    cbl();
                    if st.get() {
                        cx.stop_propagation();
                    }
                },
            ))
            .into_any_element()
    });
    cb.down(10., 10.);
    assert_eq!(take_log(&events), ["parent capture", "child capture", "child bubble", "parent bubble"]);
    stop.set(true);
    cb.down(10., 10.);
    assert_eq!(take_log(&events), ["parent capture", "child capture", "child bubble"]);

    let ev = events.clone();
    let mut occ = Win::open_1x(200., 100., move |_, _| {
        let (u, o) = (push_fn(&ev, "under"), push_fn(&ev, "over"));
        div()
            .size_full()
            .child(
                box_div(100., 100.)
                    .bg(color(1))
                    .hover(|s| s.bg(color(2)))
                    .on_mouse_down(MouseButton::Left, move |_, _, _| u()),
            )
            .child(
                box_div(100., 100.)
                    .absolute()
                    .left(px(50.))
                    .top_0()
                    .occlude()
                    .on_mouse_down(MouseButton::Left, move |_, _, _| o()),
            )
            .into_any_element()
    });
    occ.move_frame(75., 50.);
    assert!(occ.has_quad(color(1)));
    occ.down(75., 50.);
    occ.down(25., 50.);
    assert_eq!(take_log(&events), ["over", "under"]);
}

#[test]
fn window_controls_file_drops_and_cancelled_press() {
    let mut wc = Win::open_1x(200., 100., |_, _| {
        div()
            .size_full()
            .child(div().w_full().h(px(30.)).window_control_area(WindowControlArea::Drag))
            .child(box_div(50., 30.).absolute().left(px(150.)).top_0().occlude())
            .into_any_element()
    });
    for (x, y, want) in [(20., 10., Some(WindowControlArea::Drag)), (170., 10., None), (20., 60., None)] {
        wc.move_to(x, y);
        assert_eq!(wc.with(|w, _| w.hit_test_window_control()), want);
    }

    let events = log();
    let ev = events.clone();
    let mut fd = Win::open_1x(200., 100., move |_, _| {
        let (a, b) = (ev.clone(), ev.clone());
        div()
            .size_full()
            .child(
                box_div(100., 50.)
                    .id("target")
                    .on_drag_move(move |e: &DragMoveEvent<ExternalPaths>, _, cx| {
                        a.borrow_mut().push(format!("move {}", e.drag(cx).paths().len()))
                    })
                    .on_drop(move |p: &ExternalPaths, _, _| {
                        b.borrow_mut().push(format!("drop {}", p.paths()[0].display()))
                    }),
            )
            .into_any_element()
    });
    drop_enter(&mut fd, 150., 80., "a.png");
    fd.file_drop(FileDropEvent::Pending { position: point(px(20.), px(20.)) });
    fd.file_drop(FileDropEvent::Submit { position: point(px(20.), px(20.)) });
    assert_eq!(take_log(&events), ["move 1", "move 1", "drop a.png"]);
    assert!(fd.with(|w, _| w.active_drag.is_none()));

    let mut out = drop_target(&events);
    out.set_hovered(false);
    out.frame();
    drop_enter(&mut out, 20., 20., "a.png");
    out.frame();
    out.file_drop(FileDropEvent::Pending { position: point(px(25.), px(20.)) });
    out.file_drop(FileDropEvent::Submit { position: point(px(25.), px(20.)) });
    assert_eq!(take_log(&events), ["drop a.png"]);

    let mut exit = drop_target(&events);
    exit.set_hovered(false);
    exit.frame();
    drop_enter(&mut exit, 20., 20., "a.png");
    exit.frame();
    assert!(exit.with(|w, _| w.hovered.get()));
    exit.file_drop(FileDropEvent::Exited);
    assert!(exit.is_dirty());
    exit.frame();
    assert!(exit.has_quad(color(1)) && exit.with(|w, _| !w.hovered.get()));
    exit.move_frame(10., 10.);
    assert!(exit.has_quad(color(2)) && events.borrow().is_empty());

    // Cancelled press clicks/drops nothing and ends drags.
    let ev = events.clone();
    let mut cp = Win::open_1x(200., 100., move |_, _| {
        let (ru, ruo, u, c, d) = (
            push_fn(&ev, "root up"),
            push_fn(&ev, "root up out"),
            push_fn(&ev, "up"),
            push_fn(&ev, "click"),
            push_fn(&ev, "drop"),
        );
        div()
            .size_full()
            .on_mouse_up(MouseButton::Left, move |_, _, _| ru())
            .on_mouse_up_out(MouseButton::Left, move |_, _, _| ruo())
            .child(
                box_div(50., 20.)
                    .id("button")
                    .on_mouse_up(MouseButton::Left, move |_, _, _| u())
                    .on_click(move |_, _, _| c())
                    .on_drop(move |_: &ExternalPaths, _, _| d()),
            )
            .into_any_element()
    });
    cp.move_to(10., 10.);
    cp.down(10., 10.);
    cp.up(-1., -1.);
    assert_eq!(take_log(&events), ["root up out"]);
    cp.frame();
    cp.up(10., 10.);
    assert_eq!(take_log(&events), ["up", "root up"]);
    drop_enter(&mut cp, 10., 10., "a.png");
    assert!(cp.with(|w, _| w.active_drag.is_some()));
    cp.up(-1., -1.);
    assert_eq!(take_log(&events), ["root up out"]);
    assert!(cp.with(|w, _| w.active_drag.is_none()));
    cp.frame();
    cp.click(10., 10.);
    assert_eq!(take_log(&events), ["click", "up", "root up"]);
}

#[test]
fn tooltip_delay_cancel_hide_drop_clamping_and_occlusion() {
    let mut w = Win::open_1x(300., 200., |_, _| {
        div()
            .size_full()
            .child(
                box_div(50., 20.)
                    .id("tipped")
                    .hover(|s| s.bg(color(3)))
                    .tooltip(|_, cx| cx.new(|_| Tip(30., 10., None)).into()),
            )
            .into_any_element()
    });
    w.move_frame(200., 150.);
    w.move_frame(10., 10.);
    w.advance_ms(200);
    w.move_frame(200., 150.);
    w.advance_ms(600);
    w.frame();
    assert!(w.no_quad(color(9)));

    w.move_to(10., 10.);
    w.advance_ms(400);
    w.frame();
    assert!(w.no_quad(color(9)));
    w.advance_ms(100);
    assert!(w.is_dirty());
    w.frame();
    assert_bounds(w.quad(color(9)), device(11., 11., 30., 10., 1.));
    w.move_frame(200., 150.);
    assert!(w.no_quad(color(9)));

    // Without hover style: hides on leave, drops when element disappears (shown or pending).
    let mut plain = tipped_win(Rc::new(true.into()), Rc::default());
    show_tip(&mut plain);
    plain.move_to(200., 150.);
    assert!(plain.is_dirty());
    plain.frame();
    assert!(plain.no_quad(color(9)));

    for (show_first, expect_drops) in [(true, 1), (false, 0)] {
        let (shown, drops) = (Rc::new(Cell::new(true)), Rc::new(Cell::new(0)));
        let mut tw = tipped_win(shown.clone(), drops.clone());
        if show_first {
            show_tip(&mut tw);
        } else {
            tw.move_to(10., 10.);
        }
        shown.set(false);
        tw.refresh_frame();
        if !show_first {
            tw.advance_ms(500);
        }
        tw.app.run_until_idle();
        assert!(tw.no_quad(color(9)) && drops.get() == expect_drops && (show_first || !tw.is_dirty()));
    }

    // Viewport edge clamping.
    for ((tw, th), want) in
        [((120., 70.), device(80., 30., 120., 70., 1.)), ((260., 140.), device(0., 0., 260., 140., 1.))]
    {
        let mut c = Win::open_1x(200., 100., move |_, _| {
            div()
                .id("target")
                .size_full()
                .tooltip(move |_, cx| cx.new(|_| Tip(tw, th, None)).into())
                .into_any_element()
        });
        c.move_to(100., 50.);
        c.advance_ms(500);
        c.frame();
        assert_bounds(c.quad(color(9)), want);
    }

    // Hover loss clears tooltip hover; off-viewport MouseUp stays unhovered.
    let mut hl = tipped_win(Rc::new(true.into()), Rc::default());
    show_tip(&mut hl);
    hl.move_frame(15., 15.);
    let tip_id = hl.with(|w, _| {
        let (id, _) = w.tooltip_bounds.expect("tooltip visible");
        assert!(id.is_hovered(w));
        id
    });
    hl.with(|w, _| {
        w.hovered.set(false);
        assert!(!tip_id.is_hovered(w));
        w.refresh();
    });
    hl.frame();
    assert!(hl.no_quad(color(9)));
    hl.up(-1., -1.);
    assert!(hl.with(|w, _| !w.hovered.get()));

    // Occlusion and source movement hide visible/pending tooltips.
    let (occluded, left_off, drops) =
        (Rc::new(Cell::new(false)), Rc::new(Cell::new(0.0f32)), Rc::new(Cell::new(0u32)));
    let (o, l, d) = (occluded.clone(), left_off.clone(), drops.clone());
    let mut occ = Win::open_1x(300., 200., move |_, _| {
        let d = d.clone();
        div()
            .size_full()
            .child(box_div(50., 20.).id("tipped").ml(px(l.get())).tooltip(move |_, cx| {
                let d = d.clone();
                cx.new(|_| Tip(30., 10., Some(d))).into()
            }))
            .children(o.get().then(|| div().absolute().top_0().left_0().size_full().occlude()))
            .into_any_element()
    });
    let check_hidden = |w: &mut Win, expected: u32| {
        w.refresh_frame();
        w.app.run_until_idle();
        assert!(w.no_quad(color(9)) && drops.get() == expected);
    };
    show_tip(&mut occ);
    occluded.set(true);
    check_hidden(&mut occ, 1);

    occluded.set(false);
    occ.refresh_frame();
    occ.move_frame(200., 150.);
    occ.move_frame(10., 10.);
    occ.advance_ms(250);
    occluded.set(true);
    occ.refresh_frame();
    occ.advance_ms(300);
    check_hidden(&mut occ, 1);

    occluded.set(false);
    occ.refresh_frame();
    occ.move_frame(200., 150.);
    show_tip(&mut occ);
    left_off.set(120.);
    check_hidden(&mut occ, 2);
}

#[test]
fn active_style_inline_focus_hover_interleaving_and_hitbox_clipping() {
    let mut plain = Win::open_1x(200., 100., |_, _| {
        div()
            .size_full()
            .child(box_div(60., 30.).id("plain").bg(color(1)).hover(|s| s.bg(color(2))))
            .into_any_element()
    });
    assert_eq!(
        plain.with(|w, _| (
            w.rendered_frame.mouse_down_listeners.len(),
            w.rendered_frame.mouse_move_listeners.len()
        )),
        (0, 1)
    );
    plain.move_frame(10., 10.);
    plain.down(10., 10.);
    assert!(!plain.is_dirty());

    let enable_active = Rc::new(Cell::new(true));
    let ea = enable_active.clone();
    let mut w = Win::open_1x(200., 100., move |_, _| {
        let btn = box_div(60., 30.).id("btn").bg(color(1)).when(ea.get(), |b| b.active(|s| s.bg(color(3))));
        div()
            .size_full()
            .child(btn)
            .child(
                box_div(60., 30.).group("g").child(
                    box_div(20., 20.).id("g-child").bg(color(4)).group_active("g", |s| s.bg(color(5))),
                ),
            )
            .into_any_element()
    });
    assert!(w.has_quad(color(1)));
    w.down(10., 10.);
    assert!(w.is_dirty());
    w.frame();
    assert!(w.has_quad(color(3)));
    enable_active.set(false);
    w.refresh_frame();
    assert!(w.has_quad(color(1)));
    w.up(10., 10.);
    assert!(w.is_dirty());
    w.frame();
    enable_active.set(true);
    w.refresh_frame();
    assert!(w.has_quad(color(1)));
    w.down(45., 45.);
    w.frame();
    assert!(w.has_quad(color(5)));
    w.up(45., 45.);
    w.frame();
    assert!(w.has_quad(color(4)));
    w.down(10., 10.);
    w.up(-1., -1.);
    w.frame();
    assert!(w.has_quad(color(1)) && w.no_quad(color(3)));

    // Inline focus/hover interleaving + MouseExit/FileDrop listeners.
    let events = log();
    let (prevent, stop) = (Rc::new(Cell::new(true)), Rc::new(Cell::new(false)));
    let (ev, pr, st) = (events.clone(), prevent.clone(), stop.clone());
    let (mut iw, (_, child_focus)) = Win::open_with(
        200.,
        100.,
        |cx| (cx.focus_handle(), cx.focus_handle()),
        move |(pf, cf), _, _| {
            let (lp, lc, lm, pr, st) = (ev.clone(), ev.clone(), ev.clone(), pr.clone(), st.clone());
            div()
                .size_full()
                .track_focus(pf)
                .capture_any_mouse_down(move |_, _, cx| {
                    if st.get() {
                        cx.stop_propagation();
                    }
                })
                .on_mouse_down(MouseButton::Left, move |_, win, _| {
                    lp.borrow_mut().push(format!("parent down prevented={}", win.default_prevented()));
                })
                .child(paint_hook(move |win, _| {
                    let lm = lm.clone();
                    win.on_mouse_event(move |_: &MouseMoveEvent, p, _, cx| {
                        if p == DispatchPhase::Capture {
                            lm.borrow_mut().push("parent capture move".into());
                            cx.stop_propagation();
                        }
                    });
                }))
                .child(
                    box_div(60., 30.).bg(color(1)).hover(|s| s.bg(color(2))).track_focus(cf).on_mouse_down(
                        MouseButton::Left,
                        move |_, win, _| {
                            lc.borrow_mut().push("child down".into());
                            if pr.get() {
                                win.prevent_default();
                            }
                        },
                    ),
                )
                .into_any_element()
        },
    );
    iw.with(|win, _| {
        let f = &win.rendered_frame;
        assert!(f.mouse_down_listeners.iter().any(|e| matches!(e, MouseDownEntry::Focus { .. })));
        assert!(f.mouse_move_listeners.iter().any(|e| matches!(e, MouseMoveEntry::HoverRefresh { .. })));
    });
    iw.move_frame(150., 50.);
    take_log(&events);
    iw.move_to(10., 10.);
    assert_eq!(take_log(&events), ["parent capture move"]);
    assert!(!iw.is_dirty());
    iw.down(10., 10.);
    assert_eq!(take_log(&events), ["child down", "parent down prevented=true"]);
    assert!(iw.with(|win, cx| win.focused(cx).is_none()));
    prevent.set(false);
    iw.down(10., 10.);
    assert_eq!(take_log(&events), ["child down", "parent down prevented=true"]);
    assert!(iw.with(|win, _| child_focus.is_focused(win)));
    iw.with(|win, _| win.blur());
    iw.frame();
    stop.set(true);
    take_log(&events);
    iw.down(10., 10.);
    assert!(take_log(&events).is_empty() && iw.with(|win, cx| win.focused(cx).is_none()));

    let ev = events.clone();
    let mut w2 = Win::open_1x(100., 100., move |_, _| {
        let l = ev.clone();
        paint_hook(move |win, _| {
            let (le, ld) = (push_fn(&l, "exit"), push_fn(&l, "drop-exit"));
            win.on_mouse_event(move |_: &MouseExitEvent, p, _, _| {
                if p.bubble() {
                    le()
                }
            });
            win.on_mouse_event(move |_: &FileDropEvent, p, _, _| {
                if p.bubble() {
                    ld()
                }
            });
        })
    });
    w2.input(PlatformInput::MouseExited(MouseExitEvent::default()));
    w2.file_drop(FileDropEvent::Exited);
    assert_eq!(take_log(&events), ["exit", "drop-exit"]);

    // Hitbox clipping, signed-zero mask, and drag cursor exit.
    let ev = events.clone();
    let mut clip = Win::open_1x(100., 100., move |_, _| {
        let (off, edge) = (push_fn(&ev, "off"), push_fn(&ev, "edge"));
        box_div(50., 50.)
            .id("clip-box")
            .overflow_hidden()
            .child(
                box_div(20., 20.)
                    .id("off")
                    .absolute()
                    .left(px(60.))
                    .top(px(10.))
                    .on_click(move |_, _, _| off()),
            )
            .child(
                box_div(20., 20.)
                    .id("edge")
                    .absolute()
                    .left(px(50.))
                    .top(px(10.))
                    .on_click(move |_, _, _| edge()),
            )
            .into_any_element()
    });
    assert_eq!(clip.with(|w, _| w.last_frame_times().hitboxes), 1);
    clip.click(65., 15.);
    assert!(events.borrow().is_empty());
    clip.click(50., 15.);
    assert_eq!(take_log(&events), ["edge"]);

    let mask = Bounds::new(point(px(-0.0), px(0.0)), size(px(-0.0), px(20.0)));
    let box_b = Bounds::new(point(px(0.0), px(0.0)), size(px(10.0), px(20.0)));
    let clipped = box_b.intersect(&mask);
    assert!(clipped.size.width.0.is_sign_negative() && clipped.size.width.0 == 0.0);
    let rec = Rc::new(Cell::new(None));
    let r2 = rec.clone();
    let mut sz = Win::open_1x(100., 100., move |w, _| {
        r2.set(Some(w.with_content_mask(Some(ContentMask { bounds: mask }), |w| {
            w.insert_hitbox(box_b, HitboxBehavior::Normal).id
        })));
        div().into_any_element()
    });
    assert!(
        sz.with(|w, _| w.rendered_frame.hit_test(point(px(0.0), px(5.0))).ids).contains(&rec.get().unwrap())
    );

    let seen: Rc<RefCell<Vec<Option<MouseButton>>>> = Rc::default();
    let s2 = seen.clone();
    let mut dr = Win::open_1x(200., 100., move |_, _| {
        let s = s2.clone();
        div()
            .size_full()
            .child(box_div(60., 30.).id("btn").bg(color(1)).hover(|s| s.bg(color(2))))
            .child(paint_hook(move |win, _| {
                let s = s.clone();
                win.on_mouse_event(move |ev: &MouseMoveEvent, p, _, _| {
                    if p.capture() {
                        s.borrow_mut().push(ev.pressed_button);
                    }
                });
            }))
            .into_any_element()
    });
    dr.move_to(10., 10.);
    dr.down(10., 10.);
    dr.frame();
    assert!(dr.has_quad(color(2)));
    seen.borrow_mut().clear();
    dr.set_hovered(false);
    dr.frame();
    assert!(dr.has_quad(color(1)) && *seen.borrow() == [Some(MouseButton::Left)]);
    dr.set_hovered(true);
    dr.up(10., 10.);
    seen.borrow_mut().clear();
    dr.set_hovered(false);
    assert_eq!(*seen.borrow(), [None]);
}
