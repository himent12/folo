//! Views, canvas, anchored, deferred, svg, animation, and opacity-animation parity tests.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::Duration,
};

use super::{draw, draw_one, open, open_sized, quads, sb, solid, sprites};
use crate::{
    AnchoredFitMode, Animation, AnimationExt, AnyElement, AnyWindowHandle, AppContext, Bounds, BoxShadow,
    Corner, Div, Edges, HeadlessApp, InteractiveElement, IntoElement, ParentElement, PathBuilder, SpriteKind,
    Styled, anchored, canvas, deferred, div, ease_out_quint, fill, hsla, point, px, rgb, size, svg,
};

#[test]
fn views_notify_and_idle_behavior() {
    let (mut app, window) = open(|_, _| {
        div()
            .size_full()
            .bg(rgb(0x102030))
            .child(div().w(px(100.)).h(px(50.)).bg(rgb(0xff0000)))
            .into_any_element()
    });
    let qs = quads(&draw(&mut app, window));
    assert_eq!(
        (qs.len(), qs[0].bounds, qs[1].bounds, solid(&qs[1])),
        (2, sb(0., 0., 400., 300.), sb(0., 0., 100., 50.), rgb(0xff0000).into())
    );
    assert!(!app.is_dirty(window));

    let renders = Rc::new(Cell::new(0));
    let r2 = renders.clone();
    let (mut app, window) = open(move |_, _| {
        r2.set(r2.get() + 1);
        div().size_full().into_any_element()
    });
    draw(&mut app, window);
    draw(&mut app, window);
    assert_eq!(renders.get(), 1);
    app.update(|cx| window.update(cx, |root, _, cx| cx.notify(root.entity_id())).unwrap());
    assert!(app.is_dirty(window));
    draw(&mut app, window);
    assert_eq!(renders.get(), 2);

    // Notify during render does not redraw forever.
    let (mut app, window) = open(|_, cx| {
        cx.notify();
        div().size_full().into_any_element()
    });
    draw(&mut app, window);
    app.run_until_idle();
    assert!(!app.is_dirty(window));
}

#[test]
fn canvas_svg_and_deferred_elements() {
    let seen = Rc::new(RefCell::new(None));
    let seen2 = seen.clone();
    let qs = quads(&draw_one(move |_, _| {
        let seen = seen2.clone();
        div()
            .p(px(10.))
            .child(
                canvas(
                    move |b, _, _| {
                        *seen.borrow_mut() = Some(b);
                        b.size.width
                    },
                    |b, w, win, _| {
                        win.paint_quad(fill(Bounds::new(b.origin, size(w / 2., px(5.))), rgb(0x00ff00)))
                    },
                )
                .w(px(40.))
                .h(px(20.))
                .bg(rgb(0x0000ff))
                .border_1()
                .border_color(rgb(0xffffff)),
            )
            .into_any_element()
    }));
    assert_eq!(*seen.borrow(), Some(Bounds::new(point(px(10.), px(10.)), size(px(40.), px(20.)))));
    assert_eq!(
        (qs.len(), solid(&qs[0]), solid(&qs[1]), qs[1].bounds),
        (6, rgb(0x0000ff).into(), rgb(0x00ff00).into(), sb(10., 10., 20., 5.))
    );
    assert!(qs[2..].iter().all(|q| q.border_color == rgb(0xffffff).into()));

    // SVG tints mask with text colour; paints nothing without one.
    let sp = sprites(&draw_one(|_, _| {
        div()
            .p(px(4.))
            .child(svg().path("icons/square.svg").size(px(16.)).text_color(rgb(0x00ff00)))
            .child(svg().path("icons/square.svg").size(px(16.)))
            .into_any_element()
    }));
    assert_eq!(
        (sp.len(), sp[0].bounds, sp[0].kind, sp[0].color),
        (1, sb(4., 4., 16., 16.), SpriteKind::Svg, rgb(0x00ff00).into())
    );

    // Deferred paints after tree in priority order and preserves inherited text style.
    let observed = Rc::new(RefCell::new(None));
    let obs2 = observed.clone();
    let qs = quads(&draw_one(move |_, _| {
        let obs = obs2.clone();
        div()
            .size_full()
            .text_right()
            .line_height(px(30.))
            .child(deferred(div().size(px(10.)).bg(rgb(0x000002))).with_priority(2))
            .child(deferred(div().size(px(10.)).bg(rgb(0x000001))).with_priority(1))
            .child(div().size(px(10.)).bg(rgb(0x000003)))
            .child(deferred(
                canvas(
                    |_, _, _| (),
                    move |_, _, w, _| {
                        *obs.borrow_mut() = Some((w.text_style_ref().map(|s| s.text_align), w.line_height()));
                    },
                )
                .size(px(20.)),
            ))
            .into_any_element()
    }));
    let colors: Vec<_> = qs.iter().map(solid).collect();
    assert_eq!(colors, [rgb(0x000003).into(), rgb(0x000001).into(), rgb(0x000002).into()]);
    assert_eq!(qs[1].bounds, sb(0., 10., 10., 10.));
    assert_eq!(*observed.borrow(), Some((Some(crate::TextAlign::Right), px(30.))));
}

#[test]
fn anchored_snapping_margin_and_corner_switch() {
    let qs = quads(&draw_one(|_, _| {
        div()
            .size_full()
            .child(
                anchored()
                    .position(point(px(380.), px(290.)))
                    .snap_to_window_with_margin(px(8.))
                    .child(div().w(px(100.)).h(px(40.)).bg(rgb(0xff0000))),
            )
            .into_any_element()
    }));
    assert_eq!(qs[0].bounds, sb(292., 252., 100., 40.));

    let fit = crate::elements::overlay::fit;
    let limits = Bounds::new(point(px(0.), px(0.)), size(px(400.), px(300.)));
    let sz = size(px(100.), px(40.));
    let snap8 = AnchoredFitMode::SnapToWindowWithMargin(Edges::all(px(8.)));
    for (pos, off, mode, want_origin) in [
        (
            point(px(380.), px(290.)),
            point(px(0.), px(0.)),
            AnchoredFitMode::SwitchAnchor,
            point(px(280.), px(250.)),
        ),
        (point(px(298.), px(257.)), point(px(0.), px(0.)), snap8, point(px(292.), px(252.))),
        (point(px(2.), px(3.)), point(px(0.), px(0.)), snap8, point(px(8.), px(8.))),
        (
            point(px(350.), px(100.)),
            point(px(6.), px(12.)),
            AnchoredFitMode::SwitchAnchor,
            point(px(244.), px(112.)),
        ),
    ] {
        assert_eq!(fit(pos, off, Corner::TopLeft, mode, sz, limits), Bounds::new(want_origin, sz));
    }
}

#[test]
fn animation_progress_and_lifecycle() {
    let prog = Rc::new(RefCell::new(Vec::new()));
    let p2 = prog.clone();
    let (mut app, window) = open(move |_, _| {
        let p = p2.clone();
        div()
            .id("root")
            .size_full()
            .child(div().size(px(10.)).with_animation(
                "fade",
                Animation::new(Duration::from_millis(100)),
                move |el, v| {
                    p.borrow_mut().push(v);
                    el.bg(hsla(0., 0., 0., v))
                },
            ))
            .into_any_element()
    });
    draw(&mut app, window);
    assert!(app.is_dirty(window));
    app.advance_clock(Duration::from_millis(50));
    draw(&mut app, window);
    app.advance_clock(Duration::from_millis(60));
    draw(&mut app, window);
    assert_eq!(*prog.borrow(), [0.0, 0.5, 1.0]);
    assert!(!app.is_dirty(window));
    assert_eq!(solid(&quads(&draw(&mut app, window))[0]).a, 1.0);

    let rep = Animation::new(Duration::from_millis(100)).repeat();
    let (p, done) = crate::elements::animation::progress(&rep, Duration::from_millis(250));
    assert!((p - 0.5).abs() < 1e-6 && !done);
    let eased = Animation::new(Duration::from_millis(100)).with_easing(|t| t * t);
    assert_eq!(crate::elements::animation::progress(&eased, Duration::from_millis(50)).0, 0.25);
}

#[derive(Clone, Copy, PartialEq)]
enum Way {
    Rerender,
    Paint,
}

type Curve = Rc<dyn Fn(f32) -> f32>;

fn animated(way: Way, id: &'static str, anim: Animation, curve: Curve, el: Div) -> AnyElement {
    match way {
        Way::Rerender => el.with_animation(id, anim, move |el, p| el.opacity(curve(p))).into_any_element(),
        Way::Paint => el.with_opacity_animation(id, anim, move |p| curve(p)).into_any_element(),
    }
}

fn opacity_tree(way: Way) -> AnyElement {
    let breathe: Curve = Rc::new(|p| 0.7 + 0.3 * (p * std::f32::consts::TAU).cos());
    let shimmer: Curve = Rc::new(|p| 0.55 + 0.45 * ((p * std::f32::consts::TAU).sin() * 0.5 + 0.5));
    let rep = |ms| Animation::new(Duration::from_millis(ms)).repeat();
    let dot = |sz, h| div().size(px(sz)).rounded_full().bg(hsla(h, 0.9, 0.5, 1.));
    let skeleton = animated(
        way,
        "skeleton",
        rep(1400),
        shimmer,
        div().size(px(30.)).rounded(px(4.)).bg(hsla(0.6, 0.2, 0.5, 1.)),
    );
    let nested = div()
        .size(px(14.))
        .opacity(0.6)
        .bg(hsla(0.3, 0.8, 0.4, 1.))
        .child(div().size(px(7.)).opacity(0.35).bg(hsla(0.9, 0.8, 0.4, 0.8)));
    let stroke = canvas(
        |_, _, _| (),
        |b, _, w, _| {
            let mut p = PathBuilder::stroke(px(1.5));
            p.move_to(b.origin);
            p.line_to(b.origin + point(px(20.), px(12.)));
            p.line_to(b.origin + point(px(30.), px(2.)));
            if let Ok(p) = p.build() {
                w.paint_path(p, hsla(0.0, 0.8, 0.5, 1.));
            }
        },
    )
    .size(px(30.));
    let shadow = BoxShadow {
        color: hsla(0., 0., 0., 0.4),
        offset: point(px(0.), px(2.)),
        blur_radius: px(6.),
        spread_radius: px(0.),
    };
    let panel = div()
        .flex()
        .gap(px(6.))
        .p(px(8.))
        .bg(hsla(0.1, 0.3, 0.9, 1.))
        .border_1()
        .border_color(hsla(0.0, 0.5, 0.4, 0.9))
        .rounded(px(6.))
        .shadow(vec![shadow])
        .text_color(hsla(0.7, 0.4, 0.2, 1.))
        .child("Fade in")
        .child(nested)
        .child(svg().path("icons/square.svg").size(px(12.)).text_color(hsla(0.5, 0.9, 0.3, 1.)))
        .child(stroke)
        .child(skeleton);
    let appear_anim = Animation::new(Duration::from_millis(160)).with_easing(ease_out_quint());
    div()
        .size_full()
        .flex()
        .flex_col()
        .gap(px(10.))
        .p(px(10.))
        .bg(hsla(0., 0., 1., 1.))
        .child(animated(way, "dot", rep(2400), breathe.clone(), dot(9., 0.55)))
        .child(div().opacity(0.8).child(animated(way, "dot-in-opacity", rep(2400), breathe, dot(12., 0.35))))
        .child(animated(way, "appear", appear_anim, Rc::new(|p| p), panel))
        .into_any_element()
}

#[test]
fn an_opacity_animation_paints_what_a_rerendered_opacity_paints() {
    let (mut old, old_w) = open_sized(size(px(220.), px(130.)), 1.5, |_, _| opacity_tree(Way::Rerender));
    let (mut new, new_w) = open_sized(size(px(220.), px(130.)), 1.5, |_, _| opacity_tree(Way::Paint));
    assert_eq!(old.frame(old_w), new.frame(new_w));
    let frame_no = |app: &HeadlessApp, w: AnyWindowHandle| {
        app.read(|cx| cx.windows.get(&w.id).and_then(|w| w.as_ref()).map_or(0, |w| w.frame_times.frame))
    };
    let mut shown = old.frame(old_w).clone();
    let mut redraws = 0;
    for step in 1..=200 {
        old.advance_clock(Duration::from_millis(13));
        new.advance_clock(Duration::from_millis(13));
        assert!(new.wants_frame(new_w) && !new.is_dirty(new_w));
        let expected = old.frame(old_w).clone();
        let before = frame_no(&new, new_w);
        let frame = new.frame(new_w).clone();
        if frame_no(&new, new_w) != before {
            shown = expected.clone();
            redraws += 1;
        }
        assert!(frame == shown, "tick {} ms", step * 13);
        if step % 25 == 0 {
            new.update(|cx| cx.update_window(new_w, |_, w, _| w.refresh())).unwrap();
            assert!(new.frame(new_w) == &expected, "full redraw {} ms", step * 13);
            shown = expected;
        }
    }
    assert!(redraws > 150, "redraws={redraws}");
}

#[test]
fn opacity_animation_completion_zero_duration_and_nan_sanitization() {
    let open_anim = |id: &'static str, anim: Animation, curve: fn(f32) -> f32| {
        open_sized(size(px(40.), px(40.)), 1.0, move |_, _| {
            div()
                .size_full()
                .child(div().size(px(20.)).bg(hsla(0., 0., 0., 1.)).with_opacity_animation(
                    id,
                    anim.clone(),
                    curve,
                ))
                .into_any_element()
        })
    };
    let quad_alpha =
        |app: &mut HeadlessApp, w: AnyWindowHandle| quads(app.scene(w)).first().map(|q| solid(q).a);

    // 1. Past-the-end and exact-duration completion land on final value and stop.
    for (id, advance_ms, curve, want) in
        [("fade", 250u64, (|p: f32| p * 0.5) as fn(f32) -> f32, 0.5f32), ("exact", 100, |p| p * 0.6, 0.6)]
    {
        let (mut app, w) = open_anim(id, Animation::new(Duration::from_millis(100)), curve);
        app.frame(w);
        assert!(app.wants_frame(w));
        app.advance_clock(Duration::from_millis(advance_ms));
        app.frame(w);
        assert!(!app.wants_frame(w));
        assert_eq!(quad_alpha(&mut app, w), Some(want));
    }

    // 2. Zero-duration one-shot and repeating finish immediately.
    for anim in [Animation::new(Duration::ZERO), Animation::new(Duration::ZERO).repeat()] {
        let (mut app, w) = open_anim("zero", anim, |p| p * 0.4);
        app.frame(w);
        assert!(!app.wants_frame(w));
        assert_eq!(quad_alpha(&mut app, w), Some(0.4));
    }

    // 3. Non-finite output is sanitized on frame 0 and recovers on subsequent ticks.
    let (mut app, w) = open_anim("nan", Animation::new(Duration::from_millis(100)).repeat(), |p| {
        if p < 0.25 { f32::NAN } else { 0.4 }
    });
    app.frame(w);
    assert_eq!(quad_alpha(&mut app, w), Some(1.0));
    app.advance_clock(Duration::from_millis(50));
    app.frame(w);
    assert_eq!(quad_alpha(&mut app, w), Some(0.4));
}
