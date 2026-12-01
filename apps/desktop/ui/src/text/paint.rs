// Adapted from GPUI (Apache-2.0): crates/gpui/src/text_system/line.rs (paint_line, paint_line_background)
//! Painting shaped lines through `GlyphPainter`: baseline, alignment, wrap boundaries, decoration runs
//! and per-run colours, matching GPUI's `paint_line` / `paint_line_background`.

use crate::{
    Bounds, DecorationRun, FontId, GlyphId, Half, Hsla, LineLayout, Pixels, Point, ShapedGlyph, Size,
    StrikethroughStyle, TextAlign, TextSystem, UnderlineStyle, WrapBoundary, black, point, px, size,
};
use anyhow::Result;

/// Where painted text goes: the window implements it (`text/` does not depend on `window/`).
pub trait GlyphPainter {
    /// Paints a monochrome glyph whose baseline origin is `origin`.
    fn paint_glyph(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
        color: Hsla,
    ) -> Result<()>;
    /// Paints a colour emoji whose baseline origin is `origin`.
    fn paint_emoji(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
    ) -> Result<()>;
    /// Paints an underline starting at `origin`.
    fn paint_underline(&mut self, origin: Point<Pixels>, width: Pixels, style: &UnderlineStyle);
    /// Paints a strikethrough starting at `origin`.
    fn paint_strikethrough(&mut self, origin: Point<Pixels>, width: Pixels, style: &StrikethroughStyle);
    /// Fills `bounds` with `color`.
    fn paint_background(&mut self, bounds: Bounds<Pixels>, color: Hsla);
}

struct Span<T>(Option<(Point<Pixels>, T)>);

impl<T> Span<T> {
    fn new() -> Self {
        Self(None)
    }

    fn flush_wrap(
        &mut self,
        end_x: Pixels,
        next_x: Pixels,
        lh: Pixels,
        half_w: Pixels,
        mut paint: impl FnMut(Point<Pixels>, Pixels, &T),
    ) {
        if let Some((o, style)) = self.0.as_mut() {
            if end_x == o.x {
                o.x -= half_w;
            }
            paint(*o, end_x - o.x, style);
            o.x = next_x;
            o.y += lh;
        }
    }

    fn flush(
        span: Option<(Point<Pixels>, T)>,
        end_x: Pixels,
        half_w: Pixels,
        pre_nudge_w: bool,
        mut paint: impl FnMut(Point<Pixels>, Pixels, &T),
    ) {
        if let Some((mut o, style)) = span {
            let mut w = end_x - o.x;
            if o.x == end_x {
                o.x -= half_w;
                if !pre_nudge_w {
                    w = end_x - o.x;
                }
            }
            paint(o, w, &style);
        }
    }

    fn finish(&mut self, end_x: Pixels, half_w: Pixels, paint: impl FnMut(Point<Pixels>, Pixels, &T)) {
        Self::flush(self.0.take(), end_x, half_w, false, paint);
    }
}

impl<T: PartialEq> Span<T> {
    fn transition(
        &mut self,
        next: Option<&T>,
        start: Point<Pixels>,
        resolved: Option<T>,
        half_w: Pixels,
        pre_nudge_w: bool,
        paint: impl FnMut(Point<Pixels>, Pixels, &T),
    ) {
        let done = self.0.as_ref().is_some_and(|(_, cur)| next != Some(cur)).then(|| self.0.take()).flatten();
        if let Some(style) = resolved {
            self.0.get_or_insert((start, style));
        }
        Self::flush(done, start.x, half_w, pre_nudge_w, paint);
    }
}

struct WalkArgs<'a> {
    origin: Point<Pixels>,
    layout: &'a LineLayout,
    line_height: Pixels,
    align: TextAlign,
    align_width: Option<Pixels>,
    decoration_runs: &'a [DecorationRun],
    wrap_boundaries: &'a [WrapBoundary],
    text_system: &'a TextSystem,
    last_font_id: Option<FontId>,
    max_glyph_size: Size<Pixels>,
}

enum WalkEvent<'a> {
    Wrap(Pixels, Pixels, Pixels),
    Run(Option<&'a DecorationRun>, Point<Pixels>, Pixels),
    Glyph(FontId, &'a ShapedGlyph, Point<Pixels>, Size<Pixels>),
    Finish(Pixels, Pixels),
}

fn walk_line(mut a: WalkArgs<'_>, mut visit: impl FnMut(WalkEvent<'_>) -> Result<()>) -> Result<()> {
    let align_w = a.align_width.unwrap_or(a.layout.width);
    let mut wraps = a.wrap_boundaries.iter().peekable();
    let mut line_start_x = aligned_origin_x(a.origin, align_w, px(0.), &a.align, a.layout, wraps.peek());
    let mut glyph_origin = point(line_start_x, a.origin.y);
    let mut prev_pos = Point::default();
    let (mut dec_iter, mut run_start, mut run_end) = (a.decoration_runs.iter(), 0usize, 0usize);

    for (run_ix, run) in a.layout.runs.iter().enumerate() {
        if a.last_font_id != Some(run.font_id) {
            a.max_glyph_size = a.text_system.bounding_box(run.font_id, a.layout.font_size).size;
            a.last_font_id = Some(run.font_id);
        }
        let half_w = a.max_glyph_size.width.half();
        for (glyph_ix, glyph) in run.glyphs.iter().enumerate() {
            glyph_origin.x += glyph.position.x - prev_pos.x;
            if wraps.peek() == Some(&&WrapBoundary { run_ix, glyph_ix }) {
                wraps.next();
                let next_x =
                    aligned_origin_x(a.origin, align_w, glyph.position.x, &a.align, a.layout, wraps.peek());
                visit(WalkEvent::Wrap(glyph_origin.x, next_x, half_w))?;
                line_start_x = next_x;
                glyph_origin.x = next_x;
                glyph_origin.y += a.line_height;
            }
            prev_pos = glyph.position;
            if glyph.index < run_start || glyph.index >= run_end {
                if glyph.index < run_start {
                    dec_iter = a.decoration_runs.iter();
                    run_end = 0;
                }
                let mut cur = dec_iter.next();
                while let Some(r) = cur {
                    if glyph.index < run_end + r.len as usize {
                        break;
                    }
                    run_end += r.len as usize;
                    cur = dec_iter.next();
                }
                run_start = run_end;
                run_end = cur.map_or(a.layout.len, |r| run_end + r.len as usize);
                visit(WalkEvent::Run(cur, glyph_origin, half_w))?;
            }
            visit(WalkEvent::Glyph(run.font_id, glyph, glyph_origin, a.max_glyph_size))?;
        }
    }

    let mut end_x = line_start_x + a.layout.width;
    if let Some(b) = a.wrap_boundaries.last() {
        end_x -= a.layout.runs[b.run_ix].glyphs[b.glyph_ix].position.x;
    }
    visit(WalkEvent::Finish(end_x, a.max_glyph_size.width.half()))
}

/// Paints the glyphs and decorations of `layout` with its top-left at `origin`.
#[allow(clippy::too_many_arguments)]
pub fn paint_line(
    origin: Point<Pixels>,
    layout: &LineLayout,
    line_height: Pixels,
    align: TextAlign,
    align_width: Option<Pixels>,
    decoration_runs: &[DecorationRun],
    wrap_boundaries: &[WrapBoundary],
    text_system: &TextSystem,
    content_mask: Bounds<Pixels>,
    painter: &mut dyn GlyphPainter,
) -> Result<()> {
    if layout.runs.is_empty() {
        return Ok(());
    }
    let (mut max_glyph_size, mut last_font_id) = (size(px(0.), px(0.)), None);
    let has_decor = decoration_runs.iter().any(|r| r.underline.is_some() || r.strikethrough.is_some());
    if !has_decor
        && line_height.0.is_finite()
        && line_height.0 >= 0.0
        && origin.y.0.is_finite()
        && content_mask.origin.y.0.is_finite()
        && content_mask.size.height.0.is_finite()
    {
        let first_font = layout.runs[0].font_id;
        if layout.runs.iter().all(|r| r.font_id == first_font) {
            max_glyph_size = text_system.bounding_box(first_font, layout.font_size).size;
            last_font_id = Some(first_font);
            if max_glyph_size.height.0.is_finite() {
                let mut last_y = origin.y;
                for _ in wrap_boundaries {
                    last_y += line_height;
                }
                let max_bottom = last_y + max_glyph_size.height;
                if max_bottom.0.is_finite()
                    && !(origin.y < content_mask.bottom() && max_bottom > content_mask.top())
                {
                    return Ok(());
                }
            }
        }
    }

    let baseline_offset = point(px(0.), (line_height - layout.ascent - layout.descent) / 2. + layout.ascent);
    let (mut color, mut ul, mut st) =
        (black(), Span::<UnderlineStyle>::new(), Span::<StrikethroughStyle>::new());
    let args = WalkArgs {
        origin,
        layout,
        line_height,
        align,
        align_width,
        decoration_runs,
        wrap_boundaries,
        text_system,
        last_font_id,
        max_glyph_size,
    };
    walk_line(args, |ev| {
        match ev {
            WalkEvent::Wrap(ex, nx, hw) => {
                ul.flush_wrap(ex, nx, line_height, hw, |o, w, s| painter.paint_underline(o, w, s));
                st.flush_wrap(ex, nx, line_height, hw, |o, w, s| painter.paint_strikethrough(o, w, s));
            }
            WalkEvent::Run(run, go, hw) => {
                if let Some(r) = run {
                    color = r.color;
                }
                let ul_res = run.and_then(|r| {
                    r.underline.map(|u| UnderlineStyle { color: Some(u.color.unwrap_or(r.color)), ..u })
                });
                let st_res = run.and_then(|r| {
                    r.strikethrough
                        .map(|s| StrikethroughStyle { color: Some(s.color.unwrap_or(r.color)), ..s })
                });
                ul.transition(
                    run.and_then(|r| r.underline.as_ref()),
                    point(go.x, go.y + baseline_offset.y + layout.descent * 0.618),
                    ul_res,
                    hw,
                    false,
                    |o, w, s| painter.paint_underline(o, w, s),
                );
                st.transition(
                    run.and_then(|r| r.strikethrough.as_ref()),
                    point(go.x, go.y + (layout.ascent * 0.5 + baseline_offset.y) * 0.5),
                    st_res,
                    hw,
                    false,
                    |o, w, s| painter.paint_strikethrough(o, w, s),
                );
            }
            WalkEvent::Glyph(fid, g, go, ms) => {
                if (Bounds { origin: go, size: ms }).intersects(&content_mask) {
                    let pos = go + baseline_offset;
                    if g.is_emoji {
                        painter.paint_emoji(pos, fid, g.id, layout.font_size)?;
                    } else {
                        painter.paint_glyph(pos, fid, g.id, layout.font_size, color)?;
                    }
                }
            }
            WalkEvent::Finish(ex, hw) => {
                ul.finish(ex, hw, |o, w, s| painter.paint_underline(o, w, s));
                st.finish(ex, hw, |o, w, s| painter.paint_strikethrough(o, w, s));
            }
        }
        Ok(())
    })
}

/// Paints the background colours of `layout`'s decoration runs, as `paint_line` lays the line out.
#[allow(clippy::too_many_arguments)]
pub fn paint_line_background(
    origin: Point<Pixels>,
    layout: &LineLayout,
    line_height: Pixels,
    align: TextAlign,
    align_width: Option<Pixels>,
    decoration_runs: &[DecorationRun],
    wrap_boundaries: &[WrapBoundary],
    text_system: &TextSystem,
    painter: &mut dyn GlyphPainter,
) -> Result<()> {
    if layout.runs.is_empty() || !decoration_runs.iter().any(|r| r.background_color.is_some()) {
        return Ok(());
    }
    let mut bg = Span::<Hsla>::new();
    let args = WalkArgs {
        origin,
        layout,
        line_height,
        align,
        align_width,
        decoration_runs,
        wrap_boundaries,
        text_system,
        last_font_id: None,
        max_glyph_size: size(px(0.), px(0.)),
    };
    walk_line(args, |ev| {
        let draw = |o: Point<Pixels>, w: Pixels, &c: &Hsla| {
            painter.paint_background(Bounds { origin: o, size: size(w, line_height) }, c);
        };
        match ev {
            WalkEvent::Wrap(ex, nx, hw) => bg.flush_wrap(ex, nx, line_height, hw, draw),
            WalkEvent::Run(run, go, hw) => {
                let next = run.and_then(|r| r.background_color);
                bg.transition(next.as_ref(), go, next, hw, true, draw);
            }
            WalkEvent::Glyph(..) => {}
            WalkEvent::Finish(ex, hw) => bg.finish(ex, hw, draw),
        }
        Ok(())
    })
}

fn aligned_origin_x(
    origin: Point<Pixels>,
    align_width: Pixels,
    last_glyph_x: Pixels,
    align: &TextAlign,
    layout: &LineLayout,
    wrap_boundary: Option<&&WrapBoundary>,
) -> Pixels {
    let end_of_line = wrap_boundary.map_or(layout.width, |WrapBoundary { run_ix, glyph_ix }| {
        layout.runs[*run_ix].glyphs[*glyph_ix].position.x
    });
    let line_width = end_of_line - last_glyph_x;
    match align {
        TextAlign::Left => origin.x,
        TextAlign::Center => (origin.x * 2.0 + align_width - line_width) / 2.0,
        TextAlign::Right => origin.x + align_width - line_width,
    }
}
