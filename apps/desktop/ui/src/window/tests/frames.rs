//! Frames: idle windows, resizes, animation frames, scroll handles, appearance, text style stack,
//! deferred draws, GlobalElementId interning, compute_style preservation, and no-op callbacks.

use std::{cell::Cell, sync::Arc};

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
    let mut w = Win::open_1x(200., 100., |_, _| div().size_full().bg(color(1)).into_any_element());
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
    assert_eq!((dmg.len(), dmg[0].size.width.0, dmg[0].size.height.0), (1, 200, 100));

    // Resize repaints at new size/scale; zero-area sizes draw and recover.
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

    let (hov, act) = w.with(|win, _| (win.hovered.get(), win.active.get()));
    clear(&mut w);
    w.set_hovered(hov);
    assert!(!w.is_dirty() && !w.frame_requested());
    w.set_hovered(!hov);
    assert!(w.is_dirty());

    clear(&mut w);
    w.app.platform().set_active(act);
    assert!(!w.is_dirty() && !w.frame_requested());
    w.app.platform().set_active(!act);
    assert!(w.is_dirty());
}

#[test]
fn animation_frames_scroll_handle_and_appearance_callback() {
    let frames_left = Rc::new(Cell::new(2));
    let fl = frames_left.clone();
    let mut w = Win::open_1x(100., 100., move |win, _| {
        if fl.get() > 0 {
            fl.set(fl.get() - 1);
            win.request_animation_frame();
        }
        div().size_full().into_any_element()
    });
    assert!(w.is_dirty());
    w.frame();
    assert!(w.is_dirty());
    w.frame();
    assert!(!w.is_dirty());

    let handle = ScrollHandle::new();
    let h2 = handle.clone();
    let mut s = Win::open_1x(200., 100., move |_, _| {
        div()
            .id("list")
            .size_full()
            .overflow_y_scroll()
            .track_scroll(&h2)
            .children((0..10).map(|i| div().h(px(30.)).flex_none().bg(color(i))))
            .into_any_element()
    });
    assert_eq!(
        (handle.max_offset(), handle.bounds(), handle.bounds_for_item(3).unwrap().origin.y),
        (size(px(0.), px(200.)), Bounds::new(point(px(0.), px(0.)), size(px(200.), px(100.))), px(90.))
    );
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

    // Appearance changes reach window handler and redraw.
    let seen: Rc<RefCell<Vec<WindowAppearance>>> = Rc::default();
    let s2 = seen.clone();
    w.with(|win, cx| {
        assert_eq!(win.appearance(), WindowAppearance::Dark);
        win.on_appearance_changed(cx, move |win, _| {
            let a = win.appearance();
            s2.borrow_mut().push(a);
            win.set_frame_appearance(Some(a));
        });
    });
    w.frame();
    assert!(!w.is_dirty());
    w.app.set_system_appearance(WindowAppearance::Light);
    assert!(w.is_dirty());
    assert_eq!(w.app.platform().frame_appearances(), [Some(WindowAppearance::Light)]);
    assert_eq!(w.app.read(|cx| cx.window_appearance()), WindowAppearance::Light);
    w.app.set_system_appearance(WindowAppearance::Light);
    w.app.set_system_appearance(WindowAppearance::Dark);
    assert_eq!(*seen.borrow(), [WindowAppearance::Light, WindowAppearance::Dark]);
    assert_eq!(w.app.platform().frame_appearances(), [Some(WindowAppearance::Dark)]);
}

#[test]
fn text_style_stack_and_deferred_prepaint_inheritance() {
    assert!(Arc::ptr_eq(&FontFeatures::default().0, &FontFeatures::default().0));
    assert!(Arc::ptr_eq(&FontFeatures::disable_ligatures().0, &FontFeatures::disable_ligatures().0));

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
    let seen = observed.borrow().clone().expect("deferred prepainted");
    assert_eq!((seen.color, seen.font_size, seen.text_align), (color(4), px(19.).into(), TextAlign::Right));

    w.with(|win, _| {
        let def = TextStyle::default();
        assert!(win.text_style_ref().is_none() && win.text_style() == def);
        assert_eq!(win.line_height(), def.line_height_in_pixels(win.rem_size()));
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
            let r = win.text_style_ref().expect("outer").clone();
            assert_eq!(
                (r.color, r.font_size, r.text_align, r.font_weight),
                (color(2), px(20.).into(), TextAlign::Center, FontWeight::NORMAL)
            );
            win.with_text_style(Some(inner.clone()), |win| {
                let s = win.text_style();
                assert_eq!(
                    (s.color, s.font_size, s.text_align, s.font_weight, win.line_height()),
                    (color(2), px(20.).into(), TextAlign::Center, FontWeight::BOLD, px(30.))
                );
            });
            assert_eq!(win.text_style(), r);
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
        assert!(win.text_style_ref().is_none() && win.text_style() == def);
    });
}

#[test]
fn global_element_id_interning_eviction_and_compute_style_state_preservation() {
    let show = Rc::new(Cell::new(true));
    let seen_ids: Rc<RefCell<Vec<GlobalElementId>>> = Rc::default();
    let placeholder = Rc::new(Cell::new(false));
    let (sh, si, ph) = (show.clone(), seen_ids.clone(), placeholder.clone());
    let mut w = Win::open_1x(200., 100., move |win, cx| {
        win.with_id("scope", |win| {
            win.with_global_id(ElementId::from("stable"), |id, _| si.borrow_mut().push(id.clone()));
            if sh.get() {
                win.with_global_id(ElementId::from("transient"), |id, _| si.borrow_mut().push(id.clone()));
            }
        });
        if ph.get() {
            win.with_id("pure-id-only", |win| {
                win.with_global_id(ElementId::from("clickable"), |id, win| {
                    let _ = Interactivity::default().compute_style(Some(id), None, win, cx);
                });
            });
            div().size_full().into_any_element()
        } else {
            div()
                .id("pure-id-only")
                .size_full()
                .child(div().id("clickable").size(px(20.)).on_click(|_, _, _| {}))
                .into_any_element()
        }
    });

    let first = seen_ids.borrow()[0].clone();
    assert_eq!(seen_ids.borrow().len(), 2);
    w.with(|win, _| assert_eq!(win.rendered_frame.element_states.len(), 1));

    seen_ids.borrow_mut().clear();
    w.refresh_frame();
    assert!(Arc::ptr_eq(&first.0, &seen_ids.borrow()[0].0));

    show.set(false);
    placeholder.set(true);
    seen_ids.borrow_mut().clear();
    w.refresh_frame();
    assert!(Arc::ptr_eq(&first.0, &seen_ids.borrow()[0].0));
    w.with(|win, _| {
        assert_eq!(win.rendered_frame.element_states.len(), 1);
        let has_transient = win
            .rendered_frame
            .element_ids
            .values()
            .flatten()
            .any(|id| id.path().last() == Some(&ElementId::from("transient")));
        assert!(!has_transient && win.next_frame.element_ids.is_empty());
        win.with_global_id(ElementId::from("outside-draw"), |id, _| {
            assert_eq!(id.path(), &[ElementId::from("outside-draw")]);
        });
        assert!(win.next_frame.element_ids.is_empty());
    });
}
