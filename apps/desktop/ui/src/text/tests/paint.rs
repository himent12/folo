//! `paint_line` through a recording `GlyphPainter`: baseline, alignment, wraps, colours, decorations,
//! the content mask and emoji.

use super::{MockPlatform, dummy_font, mock_layout, run, runs, window_text_system};
use crate::{
    Bounds, DecorationRun, FontId, GlyphId, GlyphPainter, Hsla, LineLayout, Pixels, Point,
    StrikethroughStyle, TextAlign, TextSystem, UnderlineStyle, WindowTextSystem, WrapBoundary, paint_line,
    paint_line_background, point, px, size,
};
use anyhow::Result;
use std::sync::Arc;

#[derive(Default)]
struct Recorder {
    glyphs: Vec<(f32, f32, char, Hsla)>,
    emojis: Vec<(f32, f32)>,
    underlines: Vec<(f32, f32, f32)>,
    strikes: Vec<(f32, f32, f32)>,
    bgs: Vec<(Bounds<Pixels>, Hsla)>,
}

impl GlyphPainter for Recorder {
    fn paint_glyph(&mut self, o: Point<Pixels>, _: FontId, g: GlyphId, _: Pixels, color: Hsla) -> Result<()> {
        self.glyphs.push((o.x.0, o.y.0, char::from_u32(g.0).unwrap(), color));
        Ok(())
    }
    fn paint_emoji(&mut self, o: Point<Pixels>, _: FontId, _: GlyphId, _: Pixels) -> Result<()> {
        self.emojis.push((o.x.0, o.y.0));
        Ok(())
    }
    fn paint_underline(&mut self, o: Point<Pixels>, w: Pixels, _: &UnderlineStyle) {
        self.underlines.push((o.x.0, o.y.0, w.0));
    }
    fn paint_strikethrough(&mut self, o: Point<Pixels>, w: Pixels, _: &StrikethroughStyle) {
        self.strikes.push((o.x.0, o.y.0, w.0));
    }
    fn paint_background(&mut self, bounds: Bounds<Pixels>, color: Hsla) {
        self.bgs.push((bounds, color));
    }
}

fn everywhere() -> Bounds<Pixels> {
    Bounds::new(point(px(-1000.), px(-1000.)), size(px(4000.), px(4000.)))
}
fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

fn dec(len: u32, color: Hsla, bg: Option<Hsla>) -> DecorationRun {
    DecorationRun { len, color, background_color: bg, underline: None, strikethrough: None }
}

fn paint_rec(
    layout: &LineLayout,
    decs: &[DecorationRun],
    wraps: &[WrapBoundary],
    align: TextAlign,
    align_w: Option<Pixels>,
    window: &WindowTextSystem,
    bg: bool,
) -> Recorder {
    let mut rec = Recorder::default();
    if bg {
        paint_line_background(
            point(px(0.), px(0.)),
            layout,
            px(20.),
            align,
            align_w,
            decs,
            wraps,
            window,
            &mut rec,
        )
        .unwrap();
    } else {
        paint_line(
            point(px(0.), px(0.)),
            layout,
            px(20.),
            align,
            align_w,
            decs,
            wraps,
            window,
            everywhere(),
            &mut rec,
        )
        .unwrap();
    }
    rec
}

fn shape_and_paint(
    window: &WindowTextSystem,
    text: &'static str,
    runs: &[crate::TextRun],
    origin: Point<Pixels>,
    lh: Pixels,
    mask: Bounds<Pixels>,
) -> Recorder {
    let mut rec = Recorder::default();
    window
        .shape_line(text.into(), px(16.), runs, None)
        .paint_with(origin, lh, window, mask, &mut rec)
        .unwrap();
    rec
}

const W: f32 = 9.6;
const BASELINE: f32 = 14.8;

#[test]
fn glyphs_baseline_colors_mask_and_alignment() {
    let window = window_text_system();
    let red = crate::red();
    let rec = shape_and_paint(
        &window,
        "ab·c",
        &[run(2, Hsla::default()), run(3, red)],
        point(px(10.), px(5.)),
        px(20.),
        everywhere(),
    );
    assert_eq!(
        rec.glyphs.iter().map(|g| g.3).collect::<Vec<_>>(),
        [Hsla::default(), Hsla::default(), red, red]
    );
    for (i, &(x, y, _, _)) in rec.glyphs.iter().enumerate() {
        assert!(near(x, 10. + W * i as f32) && near(y, 5. + BASELINE));
    }

    // Content mask skips glyphs outside x < 35 (glyphs 0..=3).
    let mask = Bounds::new(point(px(0.), px(0.)), size(px(35.), px(20.)));
    let rec = shape_and_paint(&window, "abcdefghij", &runs(&[10]), point(px(0.), px(0.)), px(20.), mask);
    assert_eq!(rec.glyphs.iter().map(|g| g.2).collect::<String>(), "abcd");

    // Empty layout and consecutive runs sharing one font id.
    let empty = LineLayout { font_size: px(16.), ..Default::default() };
    assert!(paint_rec(&empty, &[], &[], TextAlign::Left, None, &window, false).glyphs.is_empty());
    let rec = shape_and_paint(
        &window,
        "abcdef",
        &[run(2, red), run(2, crate::blue()), run(2, red)],
        point(px(0.), px(0.)),
        px(20.),
        everywhere(),
    );
    assert_eq!(rec.glyphs.len(), 6);

    // Alignment moves each visual line.
    let text = "aa bbb cccc";
    let line =
        &window.shape_text(text.into(), px(16.), &runs(&[text.len()]), Some(px(72.)), None).unwrap()[0];
    assert_eq!(line.wrap_boundaries().len(), 1);
    let bounds = Bounds::new(point(px(0.), px(0.)), size(px(100.), px(40.)));
    for (align, x0, x7) in [
        (TextAlign::Left, 0., 0.),
        (TextAlign::Center, (100. - 7. * W) / 2., (100. - 4. * W) / 2.),
        (TextAlign::Right, 100. - 7. * W, 100. - 4. * W),
    ] {
        let mut rec = Recorder::default();
        line.paint_with(point(px(0.), px(0.)), px(20.), align, Some(bounds), &window, everywhere(), &mut rec)
            .unwrap();
        let g = &rec.glyphs;
        assert_eq!((g.len(), g[7].2), (text.len(), 'c'));
        assert!(
            near(g[0].0, x0) && near(g[7].0, x7) && near(g[7].1, 20. + BASELINE) && near(g[8].0 - g[7].0, W)
        );
    }
}

#[test]
fn decorations_backgrounds_emoji_and_metrics_skip() {
    let window = window_text_system();
    let ul = UnderlineStyle { thickness: px(1.), color: None, wavy: false };
    let st = StrikethroughStyle { thickness: px(1.), color: None };
    let mut r = runs(&[2, 3, 2]);
    (r[1].underline, r[1].strikethrough) = (Some(ul), Some(st));
    let rec = shape_and_paint(&window, "abcdefg", &r, point(px(0.), px(0.)), px(20.), everywhere());
    let ((ux, uy, uw), (sx, sy, sw)) = (rec.underlines[0], rec.strikes[0]);
    assert!(near(ux, 2. * W) && near(uw, 3. * W) && near(uy, BASELINE + 3.2 * 0.618));
    assert!(near(sx, 2. * W) && near(sw, 3. * W) && near(sy, (12.8 * 0.5 + BASELINE) * 0.5));

    // Underline extending to end of line.
    let mut r = runs(&[4]);
    r[0].underline = Some(ul);
    let rec = shape_and_paint(&window, "abcd", &r, point(px(3.), px(0.)), px(20.), everywhere());
    assert!(rec.underlines.len() == 1 && near(rec.underlines[0].0, 3.) && near(rec.underlines[0].2, 4. * W));

    // Background run becomes a quad.
    let blue = crate::blue();
    let mut r = runs(&[1, 3, 2]);
    r[1].background_color = Some(blue);
    let mut rec = Recorder::default();
    window
        .shape_line("abcdef".into(), px(16.), &r, None)
        .paint_background_with(point(px(0.), px(10.)), px(20.), &window, &mut rec)
        .unwrap();
    let (b, c) = rec.bgs[0];
    assert!(
        c == blue
            && near(b.origin.x.0, W)
            && near(b.size.width.0, 3. * W)
            && (b.origin.y, b.size.height) == (px(10.), px(20.))
    );

    // paint_line_background skips font metrics when no run has a background.
    let platform = Arc::new(MockPlatform::default());
    let win = WindowTextSystem::new(Arc::new(TextSystem::new(platform.clone())));
    let mut rec = Recorder::default();
    win.shape_line("abcdef".into(), px(16.), &runs(&[6]), None)
        .paint_background_with(point(px(0.), px(0.)), px(20.), &win, &mut rec)
        .unwrap();
    assert!(rec.bgs.is_empty() && platform.metrics_calls() == 0);

    // Emoji glyphs dispatch to paint_emoji.
    let fid = window.resolve_font(&dummy_font()).0;
    let layout =
        mock_layout(30., 12.8, 3.2, 5, &[(fid, &[('a' as u32, 0., 0, false), ('a' as u32, 10., 1, true)])]);
    let rec =
        paint_rec(&layout, &[dec(5, Hsla::default(), None)], &[], TextAlign::Left, None, &window, false);
    assert!(
        rec.glyphs.len() == 1
            && rec.emojis.len() == 1
            && near(rec.emojis[0].0, 10.)
            && near(rec.emojis[0].1, BASELINE)
    );
}

#[test]
fn vertical_culling_bidi_and_aligned_decorations() {
    let window = window_text_system();
    let text = "aa bbb cccc ddddd";
    let line =
        &window.shape_text(text.into(), px(16.), &runs(&[text.len()]), Some(px(72.)), None).unwrap()[0];
    let mut rec = Recorder::default();
    let mask_below = Bounds::new(point(px(0.), px(200.)), size(px(200.), px(50.)));
    let mask_above = Bounds::new(point(px(0.), px(0.)), size(px(200.), px(10.)));
    line.paint_with(point(px(0.), px(0.)), px(20.), TextAlign::Left, None, &window, mask_below, &mut rec)
        .unwrap();
    line.paint_with(point(px(0.), px(100.)), px(20.), TextAlign::Left, None, &window, mask_above, &mut rec)
        .unwrap();
    assert!(rec.glyphs.is_empty() && rec.underlines.is_empty());

    let mut d = runs(&[4]);
    d[0].underline = Some(UnderlineStyle { thickness: px(1.), color: None, wavy: false });
    let rec = shape_and_paint(&window, "abcd", &d, point(px(0.), px(100.)), px(20.), mask_above);
    assert!(rec.glyphs.is_empty() && !rec.underlines.is_empty());

    // Wrapped accumulation rounding at mask top edge + non-finite line_height (+Inf).
    let two_wrap =
        &window.shape_text("aa bb cc".into(), px(16.), &runs(&[8]), Some(px(30.)), None).unwrap()[0];
    assert_eq!(two_wrap.wrap_boundaries().len(), 2);
    let mut wrap_rec = Recorder::default();
    let edge_mask = Bounds::new(point(px(0.), px(106.6)), size(px(200.), px(50.)));
    two_wrap
        .paint_with(
            point(px(0.), px(50.)),
            px(20.3),
            TextAlign::Left,
            None,
            &window,
            edge_mask,
            &mut wrap_rec,
        )
        .unwrap();
    assert!(!wrap_rec.glyphs.is_empty());
    assert_eq!(
        shape_and_paint(
            &window,
            "abcd",
            &runs(&[4]),
            point(px(0.), px(10.)),
            px(f32::INFINITY),
            everywhere()
        )
        .glyphs
        .len(),
        4
    );

    // Out-of-order bidi glyph indices preserve colors and backgrounds.
    let (red, blue, green) = (crate::red(), crate::blue(), crate::green());
    let layout =
        mock_layout(30., 12., 4., 6, &[(0, &[(3, 0., 4, false), (1, 10., 0, false), (2, 20., 2, false)])]);
    let decs = [dec(4, red, Some(green)), dec(2, blue, None)];
    let rec = paint_rec(&layout, &decs, &[], TextAlign::Left, None, &window, false);
    assert_eq!(rec.glyphs.iter().map(|g| g.3).collect::<Vec<_>>(), [blue, red, red]);
    let bgs: Vec<_> = paint_rec(&layout, &decs, &[], TextAlign::Left, None, &window, true)
        .bgs
        .into_iter()
        .map(|(b, c)| (b.origin.x, b.size.width, c))
        .collect();
    assert_eq!(bgs, [(px(10.), px(20.), green)]);

    // Right-aligned single-line background and wrapped underline/strikethrough.
    let white = Hsla { h: 0., s: 0., l: 1., a: 1. };
    let ul = UnderlineStyle { color: Some(blue), thickness: px(1.), wavy: false };
    let st = StrikethroughStyle { color: Some(blue), thickness: px(1.) };
    let mut r1 = run(2, white);
    (r1.background_color, r1.underline) = (Some(blue), Some(ul));
    let single = &window.shape_text("ab".into(), px(16.), &[r1], None, None).unwrap()[0];
    let (b, _) = paint_rec(
        &single.layout.unwrapped_layout,
        &single.decoration_runs,
        &single.layout.wrap_boundaries,
        TextAlign::Right,
        Some(px(100.)),
        &window,
        true,
    )
    .bgs[0];
    assert!((b.origin.x.0 - 80.8).abs() < 0.05 && (b.size.width.0 - 19.2).abs() < 0.05);

    let mut r2 = run(11, white);
    (r2.background_color, r2.underline, r2.strikethrough) = (Some(blue), Some(ul), Some(st));
    let wrapped = &window.shape_text("aa bbb cccc".into(), px(16.), &[r2], Some(px(72.)), None).unwrap()[0];
    let fg = paint_rec(
        &wrapped.layout.unwrapped_layout,
        &wrapped.decoration_runs,
        &wrapped.layout.wrap_boundaries,
        TextAlign::Right,
        Some(px(100.)),
        &window,
        false,
    );
    assert_eq!((fg.underlines.len(), fg.strikes.len()), (2, 2));
    assert!((fg.underlines[0].0 - 32.8).abs() < 0.05 && (fg.underlines[0].2 - 67.2).abs() < 0.05);
    assert!((fg.underlines[1].0 - 61.6).abs() < 0.05 && (fg.underlines[1].2 - 38.4).abs() < 0.05);
    assert!((fg.strikes[1].0 - 61.6).abs() < 0.05 && (fg.strikes[1].2 - 38.4).abs() < 0.05);
}
