//! The palette's text field driven by keys, pointer, and IME (stress d5-window-input-2).

use std::cell::Cell;
use std::ops::Range;
use std::rc::Rc;

use folo_ui::{EntityInputHandler, point, px};

use super::test_helpers::AppHarness;
use crate::theme::Mode;

fn palette_with(text: &str) -> AppHarness {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    let text = text.to_string();
    h.drive(move |t, w, cx| {
        t.open_palette(w, cx);
        t.palette.as_ref().unwrap().input.clone().update(cx, |i, cx| i.set_text(text, cx));
    });
    h.frame();
    h.press("end");
    h
}

fn field(h: &mut AppHarness) -> (String, Range<usize>) {
    h.drive(|t, _, cx| {
        let input = t.palette.as_ref().unwrap().input.read(cx);
        (input.text().to_string(), input.selection())
    })
}

#[test]
fn selection_word_navigation_and_ctrl_delete_shortcuts() {
    let mut h = palette_with("shapes hard");
    h.press("shift-home");
    assert_eq!(field(&mut h), ("shapes hard".into(), 0..11));
    h.press("home");
    h.press("shift-end");
    assert_eq!(field(&mut h).1, 0..11);
    h.press("backspace");
    assert_eq!(field(&mut h).0, "");

    let mut h = palette_with("shapes hard run");
    for (key, sel) in [("ctrl-shift-left", 12..15), ("ctrl-shift-left", 7..15)] {
        h.press(key);
        assert_eq!(field(&mut h).1, sel);
    }
    h.press("home");
    h.press("ctrl-shift-right");
    assert_eq!(field(&mut h).1, 0..6);

    let mut h = palette_with("shapes hard");
    h.press("home");
    h.press("ctrl-delete");
    assert_eq!(field(&mut h), (" hard".into(), 0..0));
    h.press("end");
    h.press("ctrl-delete");
    assert_eq!(field(&mut h).0, " hard");
}

#[test]
#[allow(clippy::reversed_empty_ranges)]
fn pointer_hit_test_drag_ime_sanitization_noop_deletes_and_double_click() {
    // 1. Empty hit-test -> 0; scrolled hit-test monotonic; missed MouseUp clears is_selecting.
    let mut h = palette_with("");
    h.drive(|t, w, cx| {
        let input = t.palette.as_ref().unwrap().input.clone();
        let b = input.read(cx).last_bounds().unwrap();
        let mid = point(b.left() + px(24.), b.top() + b.size.height * 0.5);
        assert_eq!(input.update(cx, |i, cx| i.character_index_for_point(mid, w, cx)), Some(0));
    });

    let mut h =
        palette_with("abcdefghijklmnopqrstuvwxyz_0123456789_abcdefghijklmnopqrstuvwxyz_0123456789_end");
    let (left, y) = h.drive(|t, w, cx| {
        let input = t.palette.as_ref().unwrap().input.clone();
        let b = input.read(cx).last_bounds().unwrap();
        let y = b.top() + b.size.height * 0.5;
        let i0 = input.update(cx, |i, cx| i.character_index_for_point(point(b.left() + px(4.), y), w, cx));
        let i1 = input.update(cx, |i, cx| i.character_index_for_point(point(b.left() + px(80.), y), w, cx));
        assert!(i1.unwrap() > i0.unwrap());
        (f32::from(b.left()), f32::from(y))
    });
    h.mouse_down(left + 80., y, 1);
    h.frame();
    h.mouse_move(left + 20., y, true);
    h.frame();
    let dragged = field(&mut h).1;
    assert!(!dragged.is_empty());
    h.hover(left + 140., y);
    assert_eq!(field(&mut h).1, dragged);

    // 2. IME composition after reversed selection resets direction; reversed ranges & multiline/CRLF sanitized.
    let mut h = palette_with("hello world");
    h.press("shift-left");
    h.press("shift-left");
    assert_eq!(field(&mut h).1, 9..11);
    h.drive(|t, w, cx| {
        t.palette
            .as_ref()
            .unwrap()
            .input
            .clone()
            .update(cx, |i, cx| i.replace_and_mark_text_in_range(None, "XY", Some(0..1), w, cx));
    });
    h.frame();
    assert_eq!(field(&mut h), ("hello worXY".into(), 9..10));
    h.press("shift-right");
    assert_eq!(field(&mut h).1, 9..11);

    let mut h = palette_with("abcdef");
    h.drive(|t, w, cx| {
        let input = t.palette.as_ref().unwrap().input.clone();
        let mut actual = None;
        assert_eq!(
            (input.update(cx, |i, cx| i.text_for_range(4..1, &mut actual, w, cx)).as_deref(), actual),
            (Some("bcd"), Some(1..4))
        );
        input.update(cx, |i, cx| i.replace_text_in_range(Some(4..1), "X\r\nY\u{0}", w, cx));
        assert_eq!(input.read(cx).text().as_ref(), "aX Yef");
        input.update(cx, |i, cx| i.replace_and_mark_text_in_range(Some(4..2), "PQ\n", Some(3..1), w, cx));
        assert_eq!((input.read(cx).text().as_ref(), input.read(cx).selection()), ("aXPQ ef", 3..5));
        input.update(cx, |i, cx| i.set_text("", cx));
        input.update(cx, |i, cx| i.replace_and_mark_text_in_range(None, "A\r\nBC", Some(3..3), w, cx));
        assert_eq!((input.read(cx).text().as_ref(), input.read(cx).selection()), ("A BC", 2..2));
    });

    // 3. No-op Backspace/Delete emit no Changed; double-click selects all and survives pointer jitter.
    let mut h = palette_with("abc");
    let changes = Rc::new(Cell::new(0usize));
    let sub_c = changes.clone();
    h.drive(move |t, _, cx| {
        let input = t.palette.as_ref().unwrap().input.clone();
        let sub = cx.subscribe(&input, move |_, _, _, _| sub_c.set(sub_c.get() + 1));
        t._subs.push(sub);
    });
    for (mv, del) in [("home", "backspace"), ("end", "delete")] {
        h.press(mv);
        h.press(del);
        assert_eq!(changes.get(), 0);
    }
    let (left, y) = h.drive(|t, _, cx| {
        let b = t.palette.as_ref().unwrap().input.read(cx).last_bounds().unwrap();
        (f32::from(b.left()), f32::from(b.top() + b.size.height * 0.5))
    });
    h.mouse_down(left + 16., y, 2);
    h.frame();
    assert_eq!(field(&mut h).1, 0..3);
    h.mouse_move(left + 22., y, true);
    h.frame();
    assert_eq!(field(&mut h).1, 0..3);
}
