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

#[rustfmt::skip]
impl GlyphPainter for Recorder {
    fn paint_glyph(&mut self, o: Point<Pixels>, _: FontId, g: GlyphId, _: Pixels, c: Hsla) -> Result<()> { self.glyphs.push((o.x.0, o.y.0, char::from_u32(g.0).unwrap(), c)); Ok(()) }
    fn paint_emoji(&mut self, o: Point<Pixels>, _: FontId, _: GlyphId, _: Pixels) -> Result<()> { self.emojis.push((o.x.0, o.y.0)); Ok(()) }
    fn paint_underline(&mut self, o: Point<Pixels>, w: Pixels, _: &UnderlineStyle) { self.underlines.push((o.x.0, o.y.0, w.0)); }
    fn paint_strikethrough(&mut self, o: Point<Pixels>, w: Pixels, _: &StrikethroughStyle) { self.strikes.push((o.x.0, o.y.0, w.0)); }
    fn paint_background(&mut self, b: Bounds<Pixels>, c: Hsla) { self.bgs.push((b, c)); }
}

crate::impl_fns! {
    fn everywhere() -> Bounds<Pixels> => Bounds::new(point(px(-1000.), px(-1000.)), size(px(4000.), px(4000.)));
    fn near(a: f32, b: f32) -> bool => (a - b).abs() < 1e-3;
    fn dec(len: u32, color: Hsla, bg: Option<Hsla>) -> DecorationRun => DecorationRun { len, color, background_color: bg, underline: None, strikethrough: None };
    fn paint_def(layout: &LineLayout, decs: &[DecorationRun], window: &WindowTextSystem, bg: bool) -> Recorder => paint_rec(layout, decs, &[], TextAlign::Left, None, window, bg);
    fn paint_wrapped(line: &crate::WrappedLine, align: TextAlign, align_w: Option<Pixels>, window: &WindowTextSystem, bg: bool) -> Recorder => paint_rec(&line.layout.unwrapped_layout, &line.decoration_runs, &line.layout.wrap_boundaries, align, align_w, window, bg);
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
            Point::default(),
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
            Point::default(),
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

fn paint_default(window: &WindowTextSystem, text: &'static str, runs: &[crate::TextRun]) -> Recorder {
    shape_and_paint(window, text, runs, Point::default(), px(20.), everywhere())
}

fn paint_wrapped_with(
    line: &crate::WrappedLine,
    origin: Point<Pixels>,
    lh: Pixels,
    align: TextAlign,
    bounds: Option<Bounds<Pixels>>,
    window: &WindowTextSystem,
    mask: Bounds<Pixels>,
) -> Recorder {
    let mut rec = Recorder::default();
    line.paint_with(origin, lh, align, bounds, window, mask, &mut rec).unwrap();
    rec
}

const W: f32 = 9.6;
const BASELINE: f32 = 14.8;

#[test]
fn glyphs_baseline_colors_mask_alignment_decorations_and_bidi() {
    let window = window_text_system();
    let (red, blue, green) = (crate::red(), crate::blue(), crate::green());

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
    assert!(
        rec.glyphs
            .iter()
            .enumerate()
            .all(|(i, &(x, y, _, _))| near(x, 10. + W * i as f32) && near(y, 5. + BASELINE))
    );

    let mask = Bounds::new(Point::default(), size(px(35.), px(20.)));
    let rec = shape_and_paint(&window, "abcdefghij", &runs(&[10]), Point::default(), px(20.), mask);
    assert_eq!(rec.glyphs.iter().map(|g| g.2).collect::<String>(), "abcd");

    let empty = LineLayout { font_size: px(16.), ..Default::default() };
    assert!(paint_def(&empty, &[], &window, false).glyphs.is_empty());
    assert_eq!(paint_default(&window, "abcdef", &[run(2, red), run(2, blue), run(2, red)]).glyphs.len(), 6);

    let text = "aa bbb cccc";
    let line =
        &window.shape_text(text.into(), px(16.), &runs(&[text.len()]), Some(px(72.)), None).unwrap()[0];
    let bounds = Bounds::new(Point::default(), size(px(100.), px(40.)));
    for (align, x0, x7) in [
        (TextAlign::Left, 0., 0.),
        (TextAlign::Center, (100. - 7. * W) / 2., (100. - 4. * W) / 2.),
        (TextAlign::Right, 100. - 7. * W, 100. - 4. * W),
    ] {
        let rec =
            paint_wrapped_with(line, Point::default(), px(20.), align, Some(bounds), &window, everywhere());
        let g = &rec.glyphs;
        assert!(g.len() == text.len() && g[7].2 == 'c' && near(g[0].0, x0) && near(g[7].0, x7));
        assert!(near(g[7].1, 20. + BASELINE) && near(g[8].0 - g[7].0, W));
    }

    // Decorations, backgrounds, metrics skip, emoji.
    let ul = UnderlineStyle { thickness: px(1.), color: None, wavy: false };
    let st = StrikethroughStyle { thickness: px(1.), color: None };
    let mut r = runs(&[2, 3, 2]);
    (r[1].underline, r[1].strikethrough) = (Some(ul), Some(st));
    let rec = paint_default(&window, "abcdefg", &r);
    let ((ux, uy, uw), (sx, sy, sw)) = (rec.underlines[0], rec.strikes[0]);
    assert!(near(ux, 2. * W) && near(uw, 3. * W) && near(uy, BASELINE + 3.2 * 0.618));
    assert!(near(sx, 2. * W) && near(sw, 3. * W) && near(sy, (12.8 * 0.5 + BASELINE) * 0.5));

    let mut r = runs(&[4]);
    r[0].underline = Some(ul);
    let rec = shape_and_paint(&window, "abcd", &r, point(px(3.), px(0.)), px(20.), everywhere());
    assert!(rec.underlines.len() == 1 && near(rec.underlines[0].0, 3.) && near(rec.underlines[0].2, 4. * W));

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

    let platform = Arc::new(MockPlatform::default());
    let win = WindowTextSystem::new(Arc::new(TextSystem::new(platform.clone())));
    let mut rec = Recorder::default();
    win.shape_line("abcdef".into(), px(16.), &runs(&[6]), None)
        .paint_background_with(Point::default(), px(20.), &win, &mut rec)
        .unwrap();
    assert!(rec.bgs.is_empty() && platform.metrics_calls() == 0);

    let fid = window.resolve_font(&dummy_font()).0;
    let layout =
        mock_layout(30., 12.8, 3.2, 5, &[(fid, &[('a' as u32, 0., 0, false), ('a' as u32, 10., 1, true)])]);
    let rec = paint_def(&layout, &[dec(5, Hsla::default(), None)], &window, false);
    assert!(
        rec.glyphs.len() == 1
            && rec.emojis.len() == 1
            && near(rec.emojis[0].0, 10.)
            && near(rec.emojis[0].1, BASELINE)
    );

    // Vertical culling, wrapped rounding at mask top edge, +Inf line_height, bidi order, right-aligned decs.
    let multi = &window
        .shape_text("aa bbb cccc ddddd".into(), px(16.), &runs(&[17]), Some(px(72.)), None)
        .unwrap()[0];
    let mask_below = Bounds::new(point(px(0.), px(200.)), size(px(200.), px(50.)));
    let mask_above = Bounds::new(Point::default(), size(px(200.), px(10.)));
    for (orig, mask) in [(Point::default(), mask_below), (point(px(0.), px(100.)), mask_above)] {
        let rec = paint_wrapped_with(multi, orig, px(20.), TextAlign::Left, None, &window, mask);
        assert!(rec.glyphs.is_empty() && rec.underlines.is_empty());
    }

    let mut d = runs(&[4]);
    d[0].underline = Some(ul);
    let rec = shape_and_paint(&window, "abcd", &d, point(px(0.), px(100.)), px(20.), mask_above);
    assert!(rec.glyphs.is_empty() && !rec.underlines.is_empty());

    let two_wrap =
        &window.shape_text("aa bb cc".into(), px(16.), &runs(&[8]), Some(px(30.)), None).unwrap()[0];
    let edge_mask = Bounds::new(point(px(0.), px(106.6)), size(px(200.), px(50.)));
    let wrap_rec = paint_wrapped_with(
        two_wrap,
        point(px(0.), px(50.)),
        px(20.3),
        TextAlign::Left,
        None,
        &window,
        edge_mask,
    );
    assert!(two_wrap.wrap_boundaries().len() == 2 && !wrap_rec.glyphs.is_empty());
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

    let layout =
        mock_layout(30., 12., 4., 6, &[(0, &[(3, 0., 4, false), (1, 10., 0, false), (2, 20., 2, false)])]);
    let decs = [dec(4, red, Some(green)), dec(2, blue, None)];
    assert_eq!(
        paint_def(&layout, &decs, &window, false).glyphs.iter().map(|g| g.3).collect::<Vec<_>>(),
        [blue, red, red]
    );
    let bgs: Vec<_> = paint_def(&layout, &decs, &window, true)
        .bgs
        .into_iter()
        .map(|(b, c)| (b.origin.x, b.size.width, c))
        .collect();
    assert_eq!(bgs, [(px(10.), px(20.), green)]);

    let mut r1 = run(2, crate::white());
    (r1.background_color, r1.underline) = (Some(blue), Some(UnderlineStyle { color: Some(blue), ..ul }));
    let single = &window.shape_text("ab".into(), px(16.), &[r1], None, None).unwrap()[0];
    let (b, _) = paint_wrapped(single, TextAlign::Right, Some(px(100.)), &window, true).bgs[0];
    assert!((b.origin.x.0 - 80.8).abs() < 0.05 && (b.size.width.0 - 19.2).abs() < 0.05);

    let mut r2 = run(11, crate::white());
    (r2.background_color, r2.underline, r2.strikethrough) = (
        Some(blue),
        Some(UnderlineStyle { color: Some(blue), ..ul }),
        Some(StrikethroughStyle { color: Some(blue), ..st }),
    );
    let wrapped = &window.shape_text("aa bbb cccc".into(), px(16.), &[r2], Some(px(72.)), None).unwrap()[0];
    let fg = paint_wrapped(wrapped, TextAlign::Right, Some(px(100.)), &window, false);
    assert_eq!((fg.underlines.len(), fg.strikes.len()), (2, 2));
    assert!((fg.underlines[0].0 - 32.8).abs() < 0.05 && (fg.underlines[0].2 - 67.2).abs() < 0.05);
    assert!((fg.underlines[1].0 - 61.6).abs() < 0.05 && (fg.underlines[1].2 - 38.4).abs() < 0.05);
    assert!((fg.strikes[1].0 - 61.6).abs() < 0.05 && (fg.strikes[1].2 - 38.4).abs() < 0.05);
}
