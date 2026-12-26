//! Text element with `FixedTextSystem` (0.6 em advances; whitespace paints nothing).

use std::{cell::Cell, rc::Rc};

use super::{draw_one, open, quads, sb, solid, sprites};
use crate::{MonoSprite, ParentElement, Styled, StyledText, TextRun, canvas, div, font, point, px, rgb};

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
    let sp = sprites(&draw_one(|| text_box(200.).child("hello world")));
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

    let scene = draw_one(|| div().child(text_box(40.).bg(rgb(0x123456)).child("hello world")));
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

    let sp = sprites(&draw_one(|| text_box(40.).whitespace_nowrap().child("hello world")));
    assert_eq!((lines(&sp).len(), sp.len()), (1, 10));
    let sp = sprites(&draw_one(|| text_box(40.).truncate().child("hello world")));
    let ls = lines(&sp);
    assert_eq!(
        (ls.len(), ls[0].len(), ls[0][5].bounds.origin.x.0 - ls[0][0].bounds.origin.x.0),
        (1, 6, 30.0)
    );
    assert_eq!(
        lines(&sprites(&draw_one(|| text_box(40.).line_clamp(1).child("hello world again")))).len(),
        1
    );

    // Styled runs + background quad + glyph cache reuse.
    let scene = draw_one(|| {
        text_box(200.)
            .child(StyledText::new("abcd").with_runs(vec![run(2, 0xff0000, None), run(2, 0x00ff00, None)]))
    });
    assert!(quads(&scene).is_empty());
    assert_eq!(
        sprites(&scene).iter().map(|s| s.color).collect::<Vec<_>>(),
        [rgb(0xff0000).into(), rgb(0xff0000).into(), rgb(0x00ff00).into(), rgb(0x00ff00).into()]
    );

    let hl = rgb(0x336699).into();
    let qs = quads(&draw_one(move || {
        text_box(200.).child(StyledText::new("abcd").with_runs(vec![
            run(1, 0xffffff, None),
            run(2, 0xffffff, Some(hl)),
            run(1, 0xffffff, None),
        ]))
    }));
    assert_eq!((qs.len(), solid(&qs[0]), qs[0].bounds), (1, hl, sb(6., 0., 12., 20.)));

    let mut win = open(|_, _| text_box(200.).child("hi world"));
    let first = sprites(win.draw());
    assert_eq!(win.read(|w| w.glyph_masks.len()), 8);
    let second = win.refresh_draw();
    assert_eq!(
        first.iter().map(|s| (s.bounds, s.mask.id)).collect::<Vec<_>>(),
        sprites(second).iter().map(|s| (s.bounds, s.mask.id)).collect::<Vec<_>>()
    );

    // Line clamp transitions and sibling clamps.
    const TEXT: &str = "alpha beta gamma delta epsilon zeta eta theta";
    let view = |c: Rc<Cell<usize>>| {
        move |_: &mut crate::Window, _: &mut crate::Context<super::TestView>| {
            text_box(65.).line_clamp(c.get()).child(TEXT)
        }
    };
    for (from, to) in [(2, 4), (4, 2)] {
        let clamp = Rc::new(Cell::new(from));
        let mut win = open(view(clamp.clone()));
        win.frame();
        clamp.set(to);
        win.with(|w, _| w.refresh());
        let scene = win.draw();
        let mut fresh = open(view(Rc::new(Cell::new(to))));
        let fresh_scene = fresh.draw();
        assert_eq!((lines(&sprites(fresh_scene)).len(), lines(&sprites(scene)).len()), (to, to));
        assert!(win.frame().pixels == fresh.frame().pixels);

        let sp = sprites(&draw_one(move || {
            div()
                .flex()
                .flex_row()
                .child(text_box(65.).line_clamp(from).child(TEXT))
                .child(text_box(65.).line_clamp(to).child(TEXT))
        }));
        let col = |left: bool| {
            lines(&sp.iter().filter(|s| (s.bounds.origin.x.0 < 65.) == left).cloned().collect::<Vec<_>>())
                .len()
        };
        assert_eq!((col(true), col(false)), (from, to));
    }

    // Line clamp + truncate elision.
    let sp = sprites(&draw_one(|| {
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
    }));
    let ls = lines(&sp);
    assert!(ls.len() == 2 && ls[1].last().unwrap().bounds.right().0 <= 60.0);
    for (clamp, text, expect_lines, expect_elided) in [
        (2, "aaa bbb ccc", 2, true),
        (2, "aa\nbbbbbb\ncc", 2, true),
        (2, "  abcdefghij", 2, false),
        (3, "aaaaaa aaaaaaaaa", 3, true),
    ] {
        let sp = sprites(&draw_one(move || {
            div()
                .flex()
                .flex_col()
                .child(text_box(36.).line_clamp(clamp).text_ellipsis().child(text))
                .child(text_box(36.).child("…"))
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
    let sp = sprites(&draw_one(|| {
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
    }));
    assert_eq!((sp.len(), sp[0].bounds.origin.x.0, sp[0].mask.id), (3, -2.0, sp[1].mask.id));
    assert_ne!(sp[0].mask.id, sp[2].mask.id);
}

#[test]
fn zero_replay_text_reuse_keep_alive_and_decoration_updates() {
    use crate::{SharedString, StrikethroughStyle, UnderlineStyle, hsla};

    let hover = Rc::new(Cell::new(false));
    let view = |hover: Rc<Cell<bool>>| {
        move |_: &mut crate::Window, _: &mut crate::Context<super::TestView>| {
            let fg = if hover.get() { rgb(0x33ccff) } else { rgb(0xffffff) };
            let bg = hover.get().then(|| hsla(0.6, 0.5, 0.3, 1.0));
            let ul = hover.get().then(|| UnderlineStyle {
                thickness: px(1.),
                color: Some(rgb(0xffcc00).into()),
                wavy: false,
            });
            let st = hover
                .get()
                .then(|| StrikethroughStyle { thickness: px(1.), color: Some(rgb(0xff3366).into()) });
            let mut styled_runs = vec![run(4, if hover.get() { 0x00ff88 } else { 0xff0000 }, bg)];
            styled_runs.push(TextRun {
                len: 5,
                font: font("Fixed"),
                color: fg.into(),
                background_color: None,
                underline: ul,
                strikethrough: st,
            });
            let mut plain = text_box(120.).text_color(fg);
            if let Some(u) = ul {
                plain.style().text.get_or_insert_default().underline = Some(u);
            }
            if let Some(s) = st {
                plain.style().text.get_or_insert_default().strikethrough = Some(s);
            }
            if let Some(b) = bg {
                plain.style().text.get_or_insert_default().background_color = Some(b);
            }
            div()
                .size_full()
                .flex()
                .flex_col()
                .gap(px(4.))
                .child(plain.child("static label"))
                .child(text_box(40.).text_color(fg).truncate().child(SharedString::from("truncated text")))
                .child(
                    text_box(60.)
                        .text_color(fg)
                        .line_clamp(2)
                        .text_ellipsis()
                        .child("alpha beta gamma delta epsilon"),
                )
                .child(text_box(120.).text_color(fg).child(StyledText::new("plain styled")))
                .child(text_box(120.).child(StyledText::new("runs text").with_runs(styled_runs)))
        }
    };

    let mut win = open(view(hover.clone()));
    win.draw();
    let shaped_after_first = win.read(|w| w.text_system().shaped_line_count());
    assert!(shaped_after_first >= 5, "expected >= 5 shaped lines, got {shaped_after_first}");

    // Steady reused frames skip shaping completely while keeping cache entries alive in one lock session.
    for _ in 0..3 {
        win.refresh_draw();
        assert_eq!(win.layout_stats(), (1, 0));
        assert_eq!(win.read(|w| w.text_system().shaped_line_count()), shaped_after_first);
    }

    // Verify batched keep-alive kept WindowTextSystem's wrapped_lines entry alive across the 3 frames
    // and that truncate_layouts does not evict entries kept alive by begin_touch_wrapped.
    let shaped_before_probe = win.read(|w| w.text_system().shaped_line_count());
    win.with(|w, _| {
        let idx = w.text_system().layout_index();
        let probe_run = crate::TextStyle::default().to_run(12);
        let _ = w.text_system().shape_text(
            SharedString::from("static label"),
            px(10.),
            &[probe_run],
            Some(px(120.)),
            None,
        );
        w.text_system().truncate_layouts(idx);
    });
    assert_eq!(win.read(|w| w.text_system().shaped_line_count()), shaped_before_probe);
    // Another steady frame after truncate_layouts must finish_frame cleanly without re-shaping.
    win.refresh_draw();
    assert_eq!(win.layout_stats(), (1, 0));
    assert_eq!(win.read(|w| w.text_system().shaped_line_count()), shaped_before_probe);

    // Decoration-only changes (hover colour/bg/underline/strikethrough) reuse layout AND match fresh pixels.
    hover.set(true);
    win.refresh_draw();
    assert_eq!(win.layout_stats(), (1, 0));
    let hovered_pixels = win.frame().pixels.clone();
    let mut fresh_hovered = open(view(Rc::new(Cell::new(true))));
    assert!(hovered_pixels == fresh_hovered.frame().pixels);

    // Returning to unhovered matches a fresh unhovered window byte-for-byte.
    hover.set(false);
    win.refresh_draw();
    assert_eq!(win.layout_stats(), (1, 0));
    let unhovered_pixels = win.frame().pixels.clone();
    let mut fresh_unhovered = open(view(Rc::new(Cell::new(false))));
    assert!(unhovered_pixels == fresh_unhovered.frame().pixels);
}
