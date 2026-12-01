//! The text element with `FixedTextSystem` (every glyph advances 0.6 em; whitespace paints nothing).

use std::{cell::Cell, rc::Rc};

use super::{draw, draw_one, open, quads, refresh_draw, sb, solid, sprites};
use crate::{
    AppContext as _, IntoElement, MonoSprite, ParentElement, Styled, StyledText, TextRun, canvas, div, font,
    point, px, rgb,
};

fn lines(sprites: &[MonoSprite]) -> Vec<Vec<&MonoSprite>> {
    let mut out: Vec<Vec<&MonoSprite>> = Vec::new();
    for s in sprites {
        match out.last_mut() {
            Some(line) if line[0].bounds.origin.y == s.bounds.origin.y => line.push(s),
            _ => out.push(vec![s]),
        }
    }
    out
}

fn text_box(width: f32) -> crate::Div {
    div().w(px(width)).text_size(px(10.)).line_height(px(20.)).text_color(rgb(0xffffff))
}

fn make_run(len: usize, color: u32, bg: Option<crate::Hsla>) -> TextRun {
    TextRun {
        len,
        font: font("Fixed"),
        color: rgb(color).into(),
        background_color: bg,
        underline: None,
        strikethrough: None,
    }
}

#[test]
fn plain_text_wrapping_nowrap_truncation_clamp_and_height() {
    // 1. Single line with fixed advances.
    let sp = sprites(&draw_one(|_, _| text_box(200.).child("hello world").into_any_element()));
    let ls = lines(&sp);
    assert_eq!((sp.len(), ls.len()), (10, 1));
    let x = |i: usize| ls[0][i].bounds.origin.x.0;
    assert_eq!((x(1) - x(0), x(5) - x(0)), (6.0, 36.0));
    assert!(sp.iter().all(|s| s.color == rgb(0xffffff).into()));

    // 2. Wrap at available width and container height = lines * line_height.
    let scene =
        draw_one(|_, _| div().child(text_box(40.).bg(rgb(0x123456)).child("hello world")).into_any_element());
    let sp = sprites(&scene);
    let ls = lines(&sp);
    assert_eq!(ls.iter().map(Vec::len).collect::<Vec<_>>(), [5, 5]);
    assert_eq!(ls[1][0].bounds.origin.y.0 - ls[0][0].bounds.origin.y.0, 20.0);
    assert_eq!(ls[1][0].bounds.origin.x, ls[0][0].bounds.origin.x);
    let q = quads(&scene).into_iter().find(|q| solid(q) == rgb(0x123456).into()).unwrap();
    assert_eq!(q.bounds, sb(0., 0., 40., 40.));

    // 3. Nowrap, single-line truncate, and line_clamp(1).
    let sp =
        sprites(&draw_one(|_, _| text_box(40.).whitespace_nowrap().child("hello world").into_any_element()));
    assert_eq!((lines(&sp).len(), sp.len()), (1, 10));

    let sp = sprites(&draw_one(|_, _| text_box(40.).truncate().child("hello world").into_any_element()));
    let ls = lines(&sp);
    assert_eq!(
        (ls.len(), ls[0].len(), ls[0][5].bounds.origin.x.0 - ls[0][0].bounds.origin.x.0),
        (1, 6, 30.0)
    );

    let sp =
        sprites(&draw_one(|_, _| text_box(40.).line_clamp(1).child("hello world again").into_any_element()));
    assert_eq!(lines(&sp).len(), 1);
}

#[test]
fn styled_text_colors_backgrounds_and_glyph_cache_reuse() {
    let scene = draw_one(|_, _| {
        text_box(200.)
            .child(
                StyledText::new("abcd")
                    .with_runs(vec![make_run(2, 0xff0000, None), make_run(2, 0x00ff00, None)]),
            )
            .into_any_element()
    });
    assert!(quads(&scene).is_empty());
    let colors: Vec<_> = sprites(&scene).iter().map(|s| s.color).collect();
    assert_eq!(
        colors,
        [rgb(0xff0000).into(), rgb(0xff0000).into(), rgb(0x00ff00).into(), rgb(0x00ff00).into()]
    );

    let hl = rgb(0x336699).into();
    let qs = quads(&draw_one(move |_, _| {
        text_box(200.)
            .child(StyledText::new("abcd").with_runs(vec![
                make_run(1, 0xffffff, None),
                make_run(2, 0xffffff, Some(hl)),
                make_run(1, 0xffffff, None),
            ]))
            .into_any_element()
    }));
    assert_eq!((qs.len(), solid(&qs[0]), qs[0].bounds), (1, hl, sb(6., 0., 12., 20.)));

    // Steady frame reuses glyph mask cache entries (including empty space entry).
    let (mut app, w) = open(|_, _| text_box(200.).child("hi world").into_any_element());
    let first = draw(&mut app, w);
    let cached =
        app.read(|cx| cx.windows.get(&w.id).and_then(|w| w.as_ref()).map_or(0, |w| w.glyph_masks.len()));
    assert_eq!(cached, 8);
    let second = refresh_draw(&mut app, w);
    assert_eq!(sprites(&first).len(), sprites(&second).len());
    for (a, b) in sprites(&first).iter().zip(sprites(&second).iter()) {
        assert_eq!((a.bounds, a.mask.id), (b.bounds, b.mask.id));
    }
}

#[test]
fn line_clamp_changes_across_frames_and_siblings_wrap_independently() {
    const TEXT: &str = "alpha beta gamma delta epsilon zeta eta theta";
    let view = |clamp: Rc<Cell<usize>>| {
        move |_: &mut crate::Window, _: &mut crate::Context<super::TestView>| {
            text_box(65.).line_clamp(clamp.get()).child(TEXT).into_any_element()
        }
    };
    for (from, to) in [(2, 4), (4, 2)] {
        let clamp = Rc::new(Cell::new(from));
        let (mut app, w) = open(view(clamp.clone()));
        draw(&mut app, w);
        clamp.set(to);
        app.update(|cx| cx.update_window(w, |_, w, _| w.refresh())).unwrap();
        let scene = draw(&mut app, w);

        let (mut fresh_app, fw) = open(view(Rc::new(Cell::new(to))));
        let fresh_scene = draw(&mut fresh_app, fw);
        assert_eq!(lines(&sprites(&fresh_scene)).len(), to);
        assert_eq!(lines(&sprites(&scene)).len(), to);
        assert!(app.frame(w).pixels == fresh_app.frame(fw).pixels);

        // Two siblings with different clamps in one frame.
        let sp = sprites(&draw_one(move |_, _| {
            div()
                .flex()
                .flex_row()
                .child(text_box(65.).line_clamp(from).child(TEXT))
                .child(text_box(65.).line_clamp(to).child(TEXT))
                .into_any_element()
        }));
        let col = |left: bool| {
            lines(&sp.iter().filter(|s| (s.bounds.origin.x.0 < 65.) == left).cloned().collect::<Vec<_>>())
                .len()
        };
        assert_eq!((col(true), col(false)), (from, to));
    }
}

#[test]
fn line_clamp_with_truncate_elides_from_actual_wrap_boundaries() {
    // 1. Stretched flex column with known.width = 60.
    let sp = sprites(&draw_one(|_, _| {
        div()
            .flex()
            .flex_col()
            .w(px(60.))
            .text_size(px(10.))
            .line_height(px(20.))
            .text_color(rgb(0xffffff))
            .line_clamp(2)
            .text_ellipsis()
            .child("alpha beta gamma delta")
            .into_any_element()
    }));
    let ls = lines(&sp);
    assert!(ls.len() == 2 && ls[1].last().unwrap().bounds.right().0 <= 60.0);

    // 2. Word-wrap overflow, explicit newline overflow, and exact-width word + overlong word.
    for (clamp, text, expect_lines, expect_elided) in [
        (2, "aaa bbb ccc", 2, true),
        (2, "aa\nbbbbbb\ncc", 2, true),
        (2, "  abcdefghij", 2, false),
        (3, "aaaaaa aaaaaaaaa", 3, true),
    ] {
        let sp = sprites(&draw_one(move |_, _| {
            div()
                .flex()
                .flex_col()
                .child(text_box(36.).line_clamp(clamp).text_ellipsis().child(text))
                .child(text_box(36.).child("…"))
                .into_any_element()
        }));
        let ls = lines(&sp);
        assert_eq!(ls.len(), expect_lines + 1, "text={text:?}");
        let ellipsis_id = ls.last().unwrap()[0].mask.id;
        let last_line = &ls[ls.len() - 2];
        assert!(last_line.last().unwrap().bounds.right().0 <= 36.0, "text={text:?}");
        assert_eq!(last_line.last().unwrap().mask.id == ellipsis_id, expect_elided, "text={text:?}");
        if !expect_elided {
            assert_eq!(ls[0].len() + ls[1].len(), 10);
        }
    }
}

#[test]
fn negative_glyph_origin_uses_euclidean_subpixel_variant() {
    let sp = sprites(&draw_one(|_, _| {
        canvas(
            |_, _, _| (),
            |_, _, win, cx| {
                let run = [make_run(1, 0xffffff, None)];
                let line = win.text_system().shape_line("A".into(), px(10.), &run, None);
                for x in [-1.2, 0.8, 0.0] {
                    line.paint(point(px(x), px(0.)), px(20.), win, cx).unwrap();
                }
            },
        )
        .w(px(60.))
        .h(px(30.))
        .into_any_element()
    }));
    assert_eq!((sp.len(), sp[0].bounds.origin.x.0), (3, -2.0));
    assert_eq!(sp[0].mask.id, sp[1].mask.id);
    assert_ne!(sp[0].mask.id, sp[2].mask.id);
}
