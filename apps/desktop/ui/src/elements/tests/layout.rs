//! Views, canvas, anchored, deferred, svg, animation, and opacity-animation parity tests.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::Duration,
};

use super::{Win, box_div, draw_one, open, open_sized, quads, sb, solid, sprites};
use crate::{
    AnchoredFitMode, Animation, AnimationExt, AnyElement, Bounds, BoxShadow, Corner, Div, Edges,
    InteractiveElement, IntoElement, ParentElement, PathBuilder, SpriteKind, Styled, anchored, canvas,
    deferred, div, ease_out_quint, fill, hsla, point, px, rgb, size, svg,
};

#[test]
fn views_canvas_svg_deferred_anchored_and_animation() {
    let mut win =
        open(|_, _| div().size_full().bg(rgb(0x102030)).child(box_div(100., 50.).bg(rgb(0xff0000))));
    let qs = quads(win.draw());
    assert_eq!(
        (qs.len(), qs[0].bounds, qs[1].bounds, solid(&qs[1])),
        (2, sb(0., 0., 400., 300.), sb(0., 0., 100., 50.), rgb(0xff0000).into())
    );
    assert!(!win.is_dirty());

    let renders = Rc::new(Cell::new(0));
    let r2 = renders.clone();
    let mut win = open(move |_, _| {
        r2.set(r2.get() + 1);
        div().size_full()
    });
    win.frame();
    win.frame();
    assert_eq!(renders.get(), 1);
    win.app.update(|cx| win.handle.update(cx, |root, _, cx| cx.notify(root.entity_id())).unwrap());
    assert!(win.is_dirty());
    win.frame();
    assert_eq!(renders.get(), 2);

    // Notify during render does not loop forever.
    let mut win = open(|_, cx| {
        cx.notify();
        div().size_full()
    });
    win.frame();
    win.app.run_until_idle();
    assert!(!win.is_dirty());

    // Canvas + SVG + Deferred.
    let seen = Rc::new(RefCell::new(None));
    let s2 = seen.clone();
    let qs = quads(&draw_one(move || {
        let s = s2.clone();
        div().p(px(10.)).child(
            canvas(
                move |b, _, _| {
                    *s.borrow_mut() = Some(b);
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
    }));
    assert_eq!(*seen.borrow(), Some(Bounds::new(point(px(10.), px(10.)), size(px(40.), px(20.)))));
    assert_eq!(
        (qs.len(), solid(&qs[0]), solid(&qs[1]), qs[1].bounds),
        (6, rgb(0x0000ff).into(), rgb(0x00ff00).into(), sb(10., 10., 20., 5.))
    );
    assert!(qs[2..].iter().all(|q| q.border_color == rgb(0xffffff).into()));

    let sp = sprites(&draw_one(|| {
        div()
            .p(px(4.))
            .child(svg().path("icons/square.svg").size(px(16.)).text_color(rgb(0x00ff00)))
            .child(svg().path("icons/square.svg").size(px(16.)))
    }));
    assert_eq!(
        (sp.len(), sp[0].bounds, sp[0].kind, sp[0].color),
        (1, sb(4., 4., 16., 16.), SpriteKind::Svg, rgb(0x00ff00).into())
    );

    let obs = Rc::new(RefCell::new(None));
    let o2 = obs.clone();
    let qs = quads(&draw_one(move || {
        let o = o2.clone();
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
                        *o.borrow_mut() = Some((w.text_style_ref().map(|s| s.text_align), w.line_height()))
                    },
                )
                .size(px(20.)),
            ))
    }));
    assert_eq!(
        qs.iter().map(solid).collect::<Vec<_>>(),
        [rgb(0x000003).into(), rgb(0x000001).into(), rgb(0x000002).into()]
    );
    assert_eq!(
        (qs[1].bounds, *obs.borrow()),
        (sb(0., 10., 10., 10.), Some((Some(crate::TextAlign::Right), px(30.))))
    );

    // Anchored snapping & corner switch.
    let qs = quads(&draw_one(|| {
        div().size_full().child(
            anchored()
                .position(point(px(380.), px(290.)))
                .snap_to_window_with_margin(px(8.))
                .child(box_div(100., 40.).bg(rgb(0xff0000))),
        )
    }));
    assert_eq!(qs[0].bounds, sb(292., 252., 100., 40.));
    let limits = Bounds::new(point(px(0.), px(0.)), size(px(400.), px(300.)));
    let sz = size(px(100.), px(40.));
    let snap8 = AnchoredFitMode::SnapToWindowWithMargin(Edges::all(px(8.)));
    for (pos, off, mode, want) in [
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
        assert_eq!(
            crate::elements::overlay::fit(pos, off, Corner::TopLeft, mode, sz, limits),
            Bounds::new(want, sz)
        );
    }

    // Standard animation lifecycle + easing/repeat.
    let prog = Rc::new(RefCell::new(Vec::new()));
    let p2 = prog.clone();
    let mut win = open(move |_, _| {
        let p = p2.clone();
        div().id("root").size_full().child(div().size(px(10.)).with_animation(
            "fade",
            Animation::new(Duration::from_millis(100)),
            move |el, v| {
                p.borrow_mut().push(v);
                el.bg(hsla(0., 0., 0., v))
            },
        ))
    });
    win.frame();
    assert!(win.is_dirty());
    win.advance_ms(50);
    win.frame();
    win.advance_ms(60);
    win.frame();
    assert_eq!(
        (prog.borrow().as_slice(), win.is_dirty(), solid(&quads(win.draw())[0]).a),
        (&[0.0, 0.5, 1.0][..], false, 1.0)
    );
    let (p, done) = crate::elements::animation::progress(
        &Animation::new(Duration::from_millis(100)).repeat(),
        Duration::from_millis(250),
    );
    assert!((p - 0.5).abs() < 1e-6 && !done);
    assert_eq!(
        crate::elements::animation::progress(
            &Animation::new(Duration::from_millis(100)).with_easing(|t| t * t),
            Duration::from_millis(50)
        )
        .0,
        0.25
    );
}

fn animated(
    paint_only: bool,
    id: &'static str,
    anim: Animation,
    curve: Rc<dyn Fn(f32) -> f32>,
    el: Div,
) -> AnyElement {
    if paint_only {
        el.with_opacity_animation(id, anim, move |p| curve(p)).into_any_element()
    } else {
        el.with_animation(id, anim, move |el, p| el.opacity(curve(p))).into_any_element()
    }
}

fn opacity_tree(paint_only: bool) -> impl IntoElement {
    let breathe: Rc<dyn Fn(f32) -> f32> = Rc::new(|p| 0.7 + 0.3 * (p * std::f32::consts::TAU).cos());
    let shimmer: Rc<dyn Fn(f32) -> f32> =
        Rc::new(|p| 0.55 + 0.45 * ((p * std::f32::consts::TAU).sin() * 0.5 + 0.5));
    let rep = |ms| Animation::new(Duration::from_millis(ms)).repeat();
    let dot = |sz, h| div().size(px(sz)).rounded_full().bg(hsla(h, 0.9, 0.5, 1.));
    let stroke = canvas(
        |_, _, _| (),
        |b, _, w, _| {
            let mut p = PathBuilder::stroke(px(1.5));
            p.move_to(b.origin);
            p.line_to(b.origin + point(px(20.), px(12.)));
            p.line_to(b.origin + point(px(30.), px(2.)));
            if let Ok(p) = p.build() {
                w.paint_path(p, hsla(0., 0.8, 0.5, 1.));
            }
        },
    )
    .size(px(30.));
    let panel = div()
        .flex()
        .gap(px(6.))
        .p(px(8.))
        .bg(hsla(0.1, 0.3, 0.9, 1.))
        .border_1()
        .border_color(hsla(0., 0.5, 0.4, 0.9))
        .rounded(px(6.))
        .shadow(vec![BoxShadow {
            color: hsla(0., 0., 0., 0.4),
            offset: point(px(0.), px(2.)),
            blur_radius: px(6.),
            spread_radius: px(0.),
        }])
        .text_color(hsla(0.7, 0.4, 0.2, 1.))
        .child("Fade in")
        .child(
            div()
                .size(px(14.))
                .opacity(0.6)
                .bg(hsla(0.3, 0.8, 0.4, 1.))
                .child(div().size(px(7.)).opacity(0.35).bg(hsla(0.9, 0.8, 0.4, 0.8))),
        )
        .child(svg().path("icons/square.svg").size(px(12.)).text_color(hsla(0.5, 0.9, 0.3, 1.)))
        .child(stroke)
        .child(animated(
            paint_only,
            "sk",
            rep(1400),
            shimmer,
            div().size(px(30.)).rounded(px(4.)).bg(hsla(0.6, 0.2, 0.5, 1.)),
        ));
    div()
        .size_full()
        .flex()
        .flex_col()
        .gap(px(10.))
        .p(px(10.))
        .bg(hsla(0., 0., 1., 1.))
        .child(animated(paint_only, "dot", rep(2400), breathe.clone(), dot(9., 0.55)))
        .child(div().opacity(0.8).child(animated(paint_only, "dot2", rep(2400), breathe, dot(12., 0.35))))
        .child(animated(
            paint_only,
            "appear",
            Animation::new(Duration::from_millis(160)).with_easing(ease_out_quint()),
            Rc::new(|p| p),
            panel,
        ))
}

#[test]
fn opacity_animation_parity_completion_and_nan_sanitization() {
    let mut old = open_sized(size(px(220.), px(130.)), 1.5, |_, _| opacity_tree(false));
    let mut new = open_sized(size(px(220.), px(130.)), 1.5, |_, _| opacity_tree(true));
    assert_eq!(old.frame(), new.frame());
    let frame_no = |win: &Win| win.read(|w| w.frame_times.frame);
    let (mut shown, mut redraws) = (old.frame().clone(), 0);
    for step in 1..=200 {
        old.advance_ms(13);
        new.advance_ms(13);
        assert!(new.wants_frame() && !new.is_dirty());
        let expected = old.frame().clone();
        let before = frame_no(&new);
        let frame = new.frame().clone();
        if frame_no(&new) != before {
            shown = expected.clone();
            redraws += 1;
        }
        assert!(frame == shown, "tick {} ms", step * 13);
        if step % 25 == 0 {
            new.with(|w, _| w.refresh());
            assert!(new.frame() == &expected, "full redraw {} ms", step * 13);
            shown = expected;
        }
    }
    assert!(redraws > 150, "redraws={redraws}");

    let open_anim = |id: &'static str, anim: Animation, curve: fn(f32) -> f32| {
        open_sized(size(px(40.), px(40.)), 1.0, move |_, _| {
            div().size_full().child(div().size(px(20.)).bg(hsla(0., 0., 0., 1.)).with_opacity_animation(
                id,
                anim.clone(),
                curve,
            ))
        })
    };
    let alpha = |win: &mut Win| quads(win.scene()).first().map(|q| solid(q).a);

    for (id, ms, curve, want) in
        [("fade", 250u64, (|p: f32| p * 0.5) as fn(f32) -> f32, 0.5f32), ("exact", 100, |p| p * 0.6, 0.6)]
    {
        let mut win = open_anim(id, Animation::new(Duration::from_millis(100)), curve);
        win.frame();
        assert!(win.wants_frame());
        win.advance_ms(ms);
        win.frame();
        assert!(!win.wants_frame() && alpha(&mut win) == Some(want));
    }
    for anim in [Animation::new(Duration::ZERO), Animation::new(Duration::ZERO).repeat()] {
        let mut win = open_anim("zero", anim, |p| p * 0.4);
        win.frame();
        assert!(!win.wants_frame() && alpha(&mut win) == Some(0.4));
    }
    let mut win = open_anim("nan", Animation::new(Duration::from_millis(100)).repeat(), |p| {
        if p < 0.25 { f32::NAN } else { 0.4 }
    });
    win.frame();
    assert_eq!(alpha(&mut win), Some(1.0));
    win.advance_ms(50);
    win.frame();
    assert_eq!(alpha(&mut win), Some(0.4));
}

#[test]
fn opacity_ticks_preserve_damage_and_reveal_covered_tiles_after_a_pending_draw() {
    let background = Rc::new(Cell::new(0x102030));
    let color = background.clone();
    let mut win = open_sized(size(px(192.), px(128.)), 1., move |_, _| {
        div().size_full().bg(rgb(color.get())).child(
            div().absolute().left(px(64.)).size(px(128.)).bg(rgb(0xffffff)).with_opacity_animation(
                "cover",
                Animation::new(Duration::from_secs(1)).repeat(),
                |p| (1. - 2. * p).abs(),
            ),
        )
    });
    let mut reference = crate::raster::Renderer::with_threads(1);
    let mut expected = crate::Framebuffer::new(192, 128);
    for step in 0..=8 {
        if step == 5 {
            // Like a draw during key dispatch or a UI Automation snapshot, this updates the
            // scene without presenting. Even tiles outside the moving group have changed.
            background.set(0x604020);
            win.with(|w, cx| w.draw(cx));
        }
        if step == 8 {
            reference.invalidate();
            win.with(|w, _| w.renderer.invalidate());
        }
        if step > 0 {
            win.advance_ms(250);
        }
        let actual = win.frame().clone();
        assert_eq!(actual.pixel(0, 0), background.get());
        match step % 4 {
            0 => assert_eq!(actual.pixel(191, 127), 0xffffff),
            2 => assert_eq!(actual.pixel(191, 127), background.get()),
            _ => {}
        }
        let damage = reference.render(win.scene(), crate::GlyphBlend::IDENTITY, &mut expected);
        let presented = win.with(|w, _| w.damage.clone());
        assert_eq!(presented, damage, "damage at step {step}");
        assert!(actual == expected, "pixels at step {step}");
    }
}

/// Compare full scene binning with reusing the previous presentation on the same run list.
/// Manual CPU measurement only (see PERF.md). No clock-dependent assertions in CI.
#[test]
#[ignore = "manual opacity tick benchmark, see PERF.md"]
fn bench_opacity_ticks() {
    use crate::{Framebuffer, GlyphBlend, raster::Renderer};
    use std::time::Instant;

    for (width, height, rows) in [(1280, 800, 20), (2560, 1440, 38)] {
        let mut win = open_sized(size(px(width as f32), px(height as f32)), 1.5, move |_, _| {
            let mut list =
                div().size_full().flex().flex_col().bg(rgb(0x14151a)).text_color(rgb(0xe6e6eb)).child(
                    div().h(px(48.)).flex().items_center().gap(px(12.)).child("Training runs").child(
                        div().size(px(9.)).rounded_full().bg(rgb(0x38a169)).with_opacity_animation(
                            "live",
                            Animation::new(Duration::from_millis(2400)).repeat(),
                            |_| 1.,
                        ),
                    ),
                );
            for i in 0..rows {
                list = list.child(
                    div()
                        .h(px(36.))
                        .flex()
                        .items_center()
                        .gap(px(32.))
                        .border_b_1()
                        .border_color(rgb(0x292b31))
                        .child(format!("Training run {i:03}"))
                        .child("folo-n")
                        .child("COCO validation")
                        .child("Epoch 42 / 100")
                        .child("mAP 0.438")
                        .child("2h 16m remaining"),
                );
            }
            list
        });
        let mut scene = win.draw().clone();
        assert_eq!(scene.opacity_groups.len(), 1);
        let mut renderers = [Renderer::with_threads(1), Renderer::with_threads(1)];
        let mut frames = [(); 2].map(|_| Framebuffer::new(width * 3 / 2, height * 3 / 2));
        for (renderer, frame) in renderers.iter_mut().zip(&mut frames) {
            renderer.render(&scene, GlyphBlend::IDENTITY, frame);
        }
        let mut samples = [Vec::new(), Vec::new()];
        for step in 0..210 {
            let p = step as f32 / 100.;
            scene.set_group_factor(0, 0.7 + 0.3 * (p * std::f32::consts::TAU).cos());
            scene.apply_opacity_groups();
            let mut damage = [Vec::new(), Vec::new()];
            for i in [step % 2, 1 - step % 2] {
                let start = Instant::now();
                damage[i] = renderers[i].render_frame(&scene, GlyphBlend::IDENTITY, &mut frames[i], i == 1);
                let elapsed = start.elapsed();
                if step >= 10 {
                    samples[i].push(elapsed);
                }
            }
            assert_eq!(damage[0], damage[1]);
        }
        assert!(frames[0] == frames[1]);
        for (label, mut times) in ["full binning", "reuse"].into_iter().zip(samples) {
            times.sort_unstable();
            println!(
                "{width}x{height}@1.5 {} prims {label} p50 {:?} p95 {:?}",
                scene.len(),
                times[99],
                times[189]
            );
        }
    }
}
