//! Text element with `FixedTextSystem` (0.6 em advances; whitespace paints nothing).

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

fn text_box(w: f32) -> crate::Div {
    div().w(px(w)).text_size(px(10.)).line_height(px(20.)).text_color(rgb(0xffffff))
}

fn run(len: usize, color: u32, bg: Option<crate::Hsla>) -> TextRun {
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
fn text_wrapping_truncation_runs_cache_clamp_and_negative_subpixel() {
    let sp = sprites(&draw_one(|_, _| text_box(200.).child("hello world").into_any_element()));
    let ls = lines(&sp);
    assert_eq!(
        (
            sp.len(),
            ls.len(),
            ls[0][1].bounds.origin.x.0 - ls[0][0].bounds.origin.x.0,
            ls[0][5].bounds.origin.x.0 - ls[0][0].bounds.origin.x.0
        ),
        (10, 1, 6.0, 36.0)
    );
    assert!(sp.iter().all(|s| s.color == rgb(0xffffff).into()));

    let scene =
        draw_one(|_, _| div().child(text_box(40.).bg(rgb(0x123456)).child("hello world")).into_any_element());
    let sp = sprites(&scene);
    let ls = lines(&sp);
    assert_eq!(
        (
            ls.iter().map(Vec::len).collect::<Vec<_>>(),
            ls[1][0].bounds.origin.y.0 - ls[0][0].bounds.origin.y.0,
            ls[1][0].bounds.origin.x
        ),
        (vec![5, 5], 20.0, ls[0][0].bounds.origin.x)
    );
    assert_eq!(
        quads(&scene).into_iter().find(|q| solid(q) == rgb(0x123456).into()).unwrap().bounds,
        sb(0., 0., 40., 40.)
    );

    let sp =
        sprites(&draw_one(|_, _| text_box(40.).whitespace_nowrap().child("hello world").into_any_element()));
    assert_eq!((lines(&sp).len(), sp.len()), (1, 10));
    let sp = sprites(&draw_one(|_, _| text_box(40.).truncate().child("hello world").into_any_element()));
    let ls = lines(&sp);
    assert_eq!(
        (ls.len(), ls[0].len(), ls[0][5].bounds.origin.x.0 - ls[0][0].bounds.origin.x.0),
        (1, 6, 30.0)
    );
    assert_eq!(
        lines(&sprites(&draw_one(|_, _| text_box(40.)
            .line_clamp(1)
            .child("hello world again")
            .into_any_element())))
        .len(),
        1
    );

    // Styled runs + background quad + glyph cache reuse.
    let scene = draw_one(|_, _| {
        text_box(200.)
            .child(StyledText::new("abcd").with_runs(vec![run(2, 0xff0000, None), run(2, 0x00ff00, None)]))
            .into_any_element()
    });
    assert!(quads(&scene).is_empty());
    assert_eq!(
        sprites(&scene).iter().map(|s| s.color).collect::<Vec<_>>(),
        [rgb(0xff0000).into(), rgb(0xff0000).into(), rgb(0x00ff00).into(), rgb(0x00ff00).into()]
    );

    let hl = rgb(0x336699).into();
    let qs = quads(&draw_one(move |_, _| {
        text_box(200.)
            .child(StyledText::new("abcd").with_runs(vec![
                run(1, 0xffffff, None),
                run(2, 0xffffff, Some(hl)),
                run(1, 0xffffff, None),
            ]))
            .into_any_element()
    }));
    assert_eq!((qs.len(), solid(&qs[0]), qs[0].bounds), (1, hl, sb(6., 0., 12., 20.)));

    let (mut app, w) = open(|_, _| text_box(200.).child("hi world").into_any_element());
    let first = draw(&mut app, w);
    assert_eq!(
        app.read(|cx| cx.windows.get(&w.id).and_then(|w| w.as_ref()).map_or(0, |w| w.glyph_masks.len())),
        8
    );
    let second = refresh_draw(&mut app, w);
    assert_eq!(
        sprites(&first).iter().map(|s| (s.bounds, s.mask.id)).collect::<Vec<_>>(),
        sprites(&second).iter().map(|s| (s.bounds, s.mask.id)).collect::<Vec<_>>()
    );

    // Line clamp transitions and sibling clamps.
    const TEXT: &str = "alpha beta gamma delta epsilon zeta eta theta";
    let view = |c: Rc<Cell<usize>>| {
        move |_: &mut crate::Window, _: &mut crate::Context<super::TestView>| {
            text_box(65.).line_clamp(c.get()).child(TEXT).into_any_element()
        }
    };
    for (from, to) in [(2, 4), (4, 2)] {
        let clamp = Rc::new(Cell::new(from));
        let (mut app, w) = open(view(clamp.clone()));
        draw(&mut app, w);
        clamp.set(to);
        app.update(|cx| cx.update_window(w, |_, w, _| w.refresh())).unwrap();
        let scene = draw(&mut app, w);
        let (mut fa, fw) = open(view(Rc::new(Cell::new(to))));
        let fresh_scene = draw(&mut fa, fw);
        assert_eq!((lines(&sprites(&fresh_scene)).len(), lines(&sprites(&scene)).len()), (to, to));
        assert!(app.frame(w).pixels == fa.frame(fw).pixels);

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

    // Line clamp + truncate elision.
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
        let (ellipsis_id, last_line) = (ls.last().unwrap()[0].mask.id, &ls[ls.len() - 2]);
        assert!(
            last_line.last().unwrap().bounds.right().0 <= 36.0
                && (last_line.last().unwrap().mask.id == ellipsis_id) == expect_elided,
            "text={text:?}"
        );
        if !expect_elided {
            assert_eq!(ls[0].len() + ls[1].len(), 10);
        }
    }

    // Negative glyph origin uses Euclidean subpixel variant.
    let sp = sprites(&draw_one(|_, _| {
        canvas(
            |_, _, _| (),
            |_, _, win, cx| {
                let line = win.text_system().shape_line("A".into(), px(10.), &[run(1, 0xffffff, None)], None);
                for x in [-1.2, 0.8, 0.0] {
                    line.paint(point(px(x), px(0.)), px(20.), win, cx).unwrap();
                }
            },
        )
        .w(px(60.))
        .h(px(30.))
        .into_any_element()
    }));
    assert_eq!((sp.len(), sp[0].bounds.origin.x.0, sp[0].mask.id), (3, -2.0, sp[1].mask.id));
    assert_ne!(sp[0].mask.id, sp[2].mask.id);
}
