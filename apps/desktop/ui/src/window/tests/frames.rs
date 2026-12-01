//! Frames: idle windows, resizes, animation frames, scroll handles, appearance, text style stack,
//! deferred draws, GlobalElementId interning, compute_style preservation, no-op callbacks, and frame cost.

use std::{cell::Cell, sync::Arc, time::Instant};

use super::*;
use crate::{
    ElementId, FontFeatures, FontWeight, GlobalElementId, InteractiveElement, Interactivity, ParentElement,
    RequestFrameOptions, ScrollHandle, StatefulInteractiveElement, Styled, TextAlign, TextStyle,
    TextStyleRefinement, WindowAppearance, canvas, deferred, div,
};

const REQ_PRESENT: RequestFrameOptions =
    RequestFrameOptions { require_presentation: true, force_render: false };

#[test]
fn idle_resize_zero_size_present_and_noop_callbacks() {
    // Idle window draws/requests nothing; double refresh sets dirty once.
    let mut w = Win::open_bg(200., 100., color(1));
    assert!(!w.is_dirty());
    w.clear_frame_requested();
    let drawn = w.frame_count();
    w.app.run_until_idle();
    w.request_frame(RequestFrameOptions::default());
    assert_eq!(w.frame_count(), drawn);
    assert!(!w.frame_requested());
    w.move_to(50., 50.);
    assert!(!w.is_dirty() && !w.frame_requested());
    w.with(|win, _| {
        win.refresh();
        win.refresh();
    });
    assert!(w.is_dirty() && w.frame_requested());
    w.frame();

    // Required presentation presents full frame without redrawing.
    w.app.platform().windows.borrow()[0].last_damage.borrow_mut().clear();
    let drawn = w.frame_count();
    w.request_frame(REQ_PRESENT);
    assert_eq!(w.frame_count(), drawn);
    let dmg = w.app.platform().windows.borrow()[0].last_damage.borrow().clone();
    assert_eq!(dmg.len(), 1);
    assert_eq!((dmg[0].size.width.0, dmg[0].size.height.0), (200, 100));

    // Resize repaints at new size and scale; zero-area sizes draw and recover.
    let resize_present = |w: &mut Win, to: Size<Pixels>, scale: f32| {
        w.with(|win, cx| {
            win.on_resize(to, scale, cx);
            win.on_request_frame(REQ_PRESENT, cx);
        });
    };
    let drawn = w.frame_count();
    resize_present(&mut w, size(px(300.), px(120.)), 1.5);
    assert_eq!(w.frame_count(), drawn + 1);
    assert_bounds(w.quad(color(1)), device(0., 0., 300., 120., 1.5));
    assert_eq!((w.frame().width, w.frame().height), (450, 180));
    for to in [size(px(0.), px(0.)), size(px(200.), px(0.)), size(px(0.), px(100.))] {
        resize_present(&mut w, to, 1.0);
        let fb = w.frame();
        assert_eq!(fb.width * fb.height, 0);
    }
    resize_present(&mut w, size(px(200.), px(100.)), 1.0);
    let fb = w.frame();
    assert_eq!((fb.width, fb.height), (200, 100));
    let want = fb.pixel(100, 50);
    assert!(fb.pixels.iter().all(|&p| p == want));

    // No-op blur, hover, and active callbacks do not schedule frames.
    let clear = |w: &mut Win| {
        w.frame();
        w.clear_frame_requested();
    };
    clear(&mut w);
    w.with(|win, _| win.blur());
    assert!(!w.is_dirty() && !w.frame_requested());

    let (init_hov, init_act) = w.with(|win, _| (win.hovered.get(), win.active.get()));
    clear(&mut w);
    w.set_hovered(init_hov);
    assert!(!w.is_dirty() && !w.frame_requested());
    w.set_hovered(!init_hov);
    assert!(w.is_dirty());

    clear(&mut w);
    w.app.platform().set_active(init_act);
    assert!(!w.is_dirty() && !w.frame_requested());
    w.app.platform().set_active(!init_act);
    assert!(w.is_dirty());
}

#[test]
fn animation_frames_and_scroll_handle_lifecycle() {
    let frames_left = Rc::new(Cell::new(2));
    let mut w = Win::open_1x(100., 100., {
        let frames_left = frames_left.clone();
        move |win, _| {
            if frames_left.get() > 0 {
                frames_left.set(frames_left.get() - 1);
                win.request_animation_frame();
            }
            div().size_full().into_any_element()
        }
    });
    assert!(w.is_dirty());
    w.frame();
    assert!(w.is_dirty());
    w.frame();
    assert!(!w.is_dirty());

    let handle = ScrollHandle::new();
    let mut s = Win::open_1x(200., 100., {
        let handle = handle.clone();
        move |_, _| {
            div()
                .id("list")
                .size_full()
                .overflow_y_scroll()
                .track_scroll(&handle)
                .children((0..10).map(|i| div().h(px(30.)).flex_none().bg(color(i))))
                .into_any_element()
        }
    });
    assert_eq!(handle.max_offset(), size(px(0.), px(200.)));
    assert_eq!(handle.bounds(), Bounds::new(point(px(0.), px(0.)), size(px(200.), px(100.))));
    assert_eq!(handle.bounds_for_item(3).unwrap().origin.y, px(90.));
    handle.scroll_to_item(5);
    s.refresh_frame();
    assert_eq!(handle.offset().y, px(-80.));
    assert_bounds(s.quad(color(5)), device(0., 70., 200., 30., 1.));
    handle.scroll_to_bottom();
    s.refresh_frame();
    assert_eq!(handle.offset().y, px(-200.));
    handle.set_offset(point(px(0.), px(50.)));
    s.refresh_frame();
    assert_eq!(handle.offset().y, px(0.));
}

#[test]
#[ignore = "measurement: run by hand in release"]
fn frame_cost_of_a_mid_sized_tree() {
    let mut w = Win::open(1600., 1000., 1.5, |_, _| {
        div()
            .size_full()
            .flex()
            .flex_col()
            .p(px(8.))
            .gap(px(2.))
            .children((0..40).map(|row| {
                div().id(("row", row)).flex().gap(px(4.)).h(px(20.)).children((0..12).map(move |col| {
                    div()
                        .id(("cell", col))
                        .flex_1()
                        .h_full()
                        .rounded(px(3.))
                        .border_1()
                        .border_color(color(1))
                        .bg(color((row + col) % 7))
                        .hover(|s| s.bg(color(9)))
                        .on_click(|_, _, _| {})
                }))
            }))
            .into_any_element()
    });
    for _ in 0..20 {
        w.refresh_frame();
    }
    let (runs, mut sums, mut meta, start) = (200u32, [0u32; 7], (0u32, 0u32), Instant::now());
    for _ in 0..runs {
        w.refresh_frame();
        let t = w.with(|win, _| win.last_frame_times());
        for (s, v) in sums.iter_mut().zip([
            t.build_us,
            t.layout_us,
            t.prepaint_us,
            t.paint_us,
            t.finish_us,
            t.raster_us,
            t.present_us,
        ]) {
            *s += v;
        }
        meta = (t.primitives, t.hitboxes);
    }
    let m = sums.map(|v| v / runs);
    let wall = start.elapsed().as_micros() as u32 / runs;
    eprintln!(
        "mid-sized tree ({} prims, {} hitboxes), mean over {runs} frames: build {} layout {} prepaint {} paint {} finish {} raster {} present {} us; wall {wall} us/frame",
        meta.0, meta.1, m[0], m[1], m[2], m[3], m[4], m[5], m[6],
    );
}

#[test]
fn a_system_appearance_change_reaches_the_window_handler() {
    let mut w = Win::open_bg(200., 100., color(1));
    let seen: Rc<RefCell<Vec<WindowAppearance>>> = Rc::default();
    w.with(|win, cx| {
        assert_eq!(win.appearance(), WindowAppearance::Dark);
        let seen = seen.clone();
        win.on_appearance_changed(cx, move |win, _| {
            let appearance = win.appearance();
            seen.borrow_mut().push(appearance);
            win.set_frame_appearance(Some(appearance));
        });
    });
    w.frame();
    assert!(!w.is_dirty());
    w.app.set_system_appearance(WindowAppearance::Light);
    assert_eq!(*seen.borrow(), [WindowAppearance::Light]);
    assert!(w.is_dirty());
    assert_eq!(w.app.platform().frame_appearances(), [Some(WindowAppearance::Light)]);
    assert_eq!(w.app.read(|cx| cx.window_appearance()), WindowAppearance::Light);
    w.app.set_system_appearance(WindowAppearance::Light);
    w.app.set_system_appearance(WindowAppearance::Dark);
    assert_eq!(*seen.borrow(), [WindowAppearance::Light, WindowAppearance::Dark]);
    assert_eq!(w.app.platform().frame_appearances(), [Some(WindowAppearance::Dark)]);
}

#[test]
fn text_style_stack_cascades_and_restores_across_nesting() {
    assert!(Arc::ptr_eq(&FontFeatures::default().0, &FontFeatures::default().0));
    assert!(Arc::ptr_eq(&FontFeatures::disable_ligatures().0, &FontFeatures::disable_ligatures().0));

    let mut w = Win::open_1x(200., 100., |_, _| div().size_full().into_any_element());
    w.with(|win, _| {
        let default_style = TextStyle::default();
        assert!(win.text_style_ref().is_none());
        assert_eq!(win.text_style(), default_style);
        assert_eq!(win.line_height(), default_style.line_height_in_pixels(win.rem_size()));
        win.with_text_style(None, |win| assert!(win.text_style_ref().is_none()));

        let outer = TextStyleRefinement {
            color: Some(color(2)),
            font_size: Some(px(20.).into()),
            text_align: Some(TextAlign::Center),
            ..Default::default()
        };
        let inner = TextStyleRefinement {
            font_weight: Some(FontWeight::BOLD),
            line_height: Some(px(30.).into()),
            ..Default::default()
        };
        win.with_text_style_ref(Some(&outer), |win| {
            let outer_resolved = win.text_style_ref().expect("outer pushed").clone();
            assert_eq!(
                (
                    outer_resolved.color,
                    outer_resolved.font_size,
                    outer_resolved.text_align,
                    outer_resolved.font_weight
                ),
                (color(2), px(20.).into(), TextAlign::Center, FontWeight::NORMAL)
            );
            assert_eq!(win.line_height(), outer_resolved.line_height_in_pixels(win.rem_size()));
            win.with_text_style(Some(inner.clone()), |win| {
                let s = win.text_style();
                assert_eq!(
                    (s.color, s.font_size, s.text_align, s.font_weight, win.line_height()),
                    (color(2), px(20.).into(), TextAlign::Center, FontWeight::BOLD, px(30.))
                );
            });
            assert_eq!(win.text_style(), outer_resolved);
            assert_eq!(win.line_height(), outer_resolved.line_height_in_pixels(win.rem_size()));
        });

        fn nest(win: &mut Window, depth: usize) {
            if depth == 0 {
                assert_eq!((win.text_style().font_size, win.text_style().color), (px(24.).into(), color(9)));
                return;
            }
            let r = TextStyleRefinement {
                color: (depth == 1).then_some(color(9)),
                font_size: (depth == 10).then_some(px(24.).into()),
                ..Default::default()
            };
            win.with_text_style_ref(Some(&r), |win| nest(win, depth - 1));
        }
        nest(win, 10);
        assert!(win.text_style_ref().is_none());
        assert_eq!(win.text_style(), default_style);
    });
}

#[test]
fn deferred_draw_inherits_enclosing_text_style_in_prepaint() {
    let observed: Rc<RefCell<Option<TextStyle>>> = Rc::default();
    let obs = observed.clone();
    let mut w = Win::open_1x(200., 100., move |_, _| {
        let obs = obs.clone();
        div()
            .size_full()
            .text_color(color(4))
            .text_size(px(19.))
            .text_right()
            .child(deferred(
                canvas(move |_, win, _| *obs.borrow_mut() = Some(win.text_style()), |_, (), _, _| {})
                    .size_full(),
            ))
            .into_any_element()
    });
    let seen = observed.borrow().clone().expect("deferred canvas prepainted");
    assert_eq!((seen.color, seen.font_size, seen.text_align), (color(4), px(19.).into(), TextAlign::Right));
    w.with(|win, _| assert!(win.text_style_ref().is_none()));
}

#[test]
fn steady_frame_reuses_global_element_id_arcs_and_evicts_removed_ids() {
    let show_transient = Rc::new(Cell::new(true));
    let seen_ids: Rc<RefCell<Vec<GlobalElementId>>> = Rc::default();
    let (show_r, seen_r) = (show_transient.clone(), seen_ids.clone());
    let mut w = Win::open_1x(200., 100., move |win, _| {
        win.with_id("scope", |win| {
            win.with_global_id(ElementId::from("stable"), |id, _| seen_r.borrow_mut().push(id.clone()));
            if show_r.get() {
                win.with_global_id(ElementId::from("transient"), |id, _| {
                    seen_r.borrow_mut().push(id.clone())
                });
            }
        });
        div()
            .id("pure-id-only")
            .size_full()
            .child(div().id("clickable").size(px(20.)).on_click(|_, _, _| {}))
            .into_any_element()
    });

    let first_stable = seen_ids.borrow()[0].clone();
    assert_eq!(seen_ids.borrow().len(), 2);
    w.with(|win, _| assert_eq!(win.rendered_frame.element_states.len(), 1));

    seen_ids.borrow_mut().clear();
    w.refresh_frame();
    assert!(Arc::ptr_eq(&first_stable.0, &seen_ids.borrow()[0].0));

    show_transient.set(false);
    seen_ids.borrow_mut().clear();
    w.refresh_frame();
    assert!(Arc::ptr_eq(&first_stable.0, &seen_ids.borrow()[0].0));
    w.with(|win, _| {
        let has_transient = win
            .rendered_frame
            .element_ids
            .values()
            .flatten()
            .any(|id| id.path().last() == Some(&ElementId::from("transient")));
        assert!(!has_transient);
        assert!(win.next_frame.element_ids.is_empty());
        win.with_global_id(ElementId::from("outside-draw"), |id, _| {
            assert_eq!(id.path(), &[ElementId::from("outside-draw")]);
        });
        assert!(win.next_frame.element_ids.is_empty());
    });
}

#[test]
fn compute_style_preserves_existing_interactive_state_across_frame_swap() {
    let placeholder = Rc::new(Cell::new(false));
    let ph = placeholder.clone();
    let mut w = Win::open_1x(200., 100., move |win, cx| {
        if ph.get() {
            win.with_global_id(ElementId::from("clickable"), |id, win| {
                let _ = Interactivity::default().compute_style(Some(id), None, win, cx);
            });
            div().size_full().into_any_element()
        } else {
            div().id("clickable").size_full().on_click(|_, _, _| {}).into_any_element()
        }
    });
    w.with(|win, _| assert_eq!(win.rendered_frame.element_states.len(), 1));
    placeholder.set(true);
    w.refresh_frame();
    w.with(|win, _| assert_eq!(win.rendered_frame.element_states.len(), 1));
}
