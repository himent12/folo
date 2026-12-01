// Adapted from GPUI (Apache-2.0): crates/gpui/src/window.rs (`PaintQuad`, `quad`, `fill`, `outline`)
//! The element-author paint API on `Window` (quads, paths, images, SVG icons, glyphs, emoji, shadows,
//! underlines), `PaintQuad` builders, `impl GlyphPainter for Window`, and `ShapedLine`/`WrappedLine::paint`.
//! Owner tag: `"window"`.

use std::sync::Arc;

use anyhow::Result;

use crate::{
    AlphaMask, App, Background, BorderStyle, Bounds, BoxShadow, BuiltPath, ColorMask, ColorSprite, Corners,
    Edges, FontId, GlyphId, GlyphPainter, Hsla, Image, MonoSprite, Pixels, Point, RenderGlyphParams,
    RenderImage, RenderSvgParams, SUBPIXEL_VARIANTS_X, SUBPIXEL_VARIANTS_Y, ScaledPixels, ShapedLine,
    SharedString, Size, SpriteKind, StrikethroughStyle, StylePaint, TextAlign, Underline, UnderlineStyle,
    Window, WrappedLine,
    raster::{GlyphMask, Mask},
    size, svg_sprite_bounds, transparent_black,
};

/// A quad to paint: bounds, corner radii, background, borders.
#[derive(Clone, Debug)]
pub struct PaintQuad {
    /// The bounds (window logical px).
    pub bounds: Bounds<Pixels>,
    /// Corner radii.
    pub corner_radii: Corners<Pixels>,
    /// The fill.
    pub background: Background,
    /// Border widths.
    pub border_widths: Edges<Pixels>,
    /// Border colour.
    pub border_color: Hsla,
    /// Solid or dashed.
    pub border_style: BorderStyle,
}

impl PaintQuad {
    /// Sets the corner radii.
    pub fn corner_radii(self, corner_radii: impl Into<Corners<Pixels>>) -> Self {
        PaintQuad { corner_radii: corner_radii.into(), ..self }
    }

    /// Sets the border widths.
    pub fn border_widths(self, border_widths: impl Into<Edges<Pixels>>) -> Self {
        PaintQuad { border_widths: border_widths.into(), ..self }
    }

    /// Sets the border colour.
    pub fn border_color(self, border_color: impl Into<Hsla>) -> Self {
        PaintQuad { border_color: border_color.into(), ..self }
    }

    /// Sets the background.
    pub fn background(self, background: impl Into<Background>) -> Self {
        PaintQuad { background: background.into(), ..self }
    }
}

/// A quad with everything given.
pub fn quad(
    bounds: Bounds<Pixels>,
    corner_radii: impl Into<Corners<Pixels>>,
    background: impl Into<Background>,
    border_widths: impl Into<Edges<Pixels>>,
    border_color: impl Into<Hsla>,
    border_style: BorderStyle,
) -> PaintQuad {
    PaintQuad {
        bounds,
        corner_radii: corner_radii.into(),
        background: background.into(),
        border_widths: border_widths.into(),
        border_color: border_color.into(),
        border_style,
    }
}

/// A filled rectangle.
pub fn fill(bounds: impl Into<Bounds<Pixels>>, background: impl Into<Background>) -> PaintQuad {
    quad(bounds.into(), 0., background, 0., transparent_black(), BorderStyle::default())
}

/// A 1 px outline.
pub fn outline(
    bounds: impl Into<Bounds<Pixels>>,
    border_color: impl Into<Hsla>,
    border_style: BorderStyle,
) -> PaintQuad {
    quad(bounds.into(), 0., transparent_black(), 1., border_color, border_style)
}

impl Window {
    /// The window state the style package's paint functions read (rem size, scale, element opacity, mask).
    pub(crate) fn style_paint(&self) -> StylePaint {
        StylePaint {
            rem_size: self.rem_size(),
            scale_factor: self.scale_factor,
            opacity: self.element_opacity,
            content_mask: self.content_mask(),
        }
    }

    fn scaled_clip(&self) -> Bounds<ScaledPixels> {
        self.content_mask().bounds.scale(self.scale_factor)
    }

    /// Paints a quad (GPUI's `paint_quad`: scaled, not rounded; radii may exceed the bounds).
    pub fn paint_quad(&mut self, q: PaintQuad) {
        let cx = self.style_paint();
        crate::paint_quad(
            &mut self.next_frame.scene,
            &cx,
            q.bounds,
            q.corner_radii,
            q.background,
            q.border_widths,
            q.border_color,
            q.border_style,
        );
    }

    /// Paints a path built by `PathBuilder` (fill or stroke) with a colour or gradient.
    pub fn paint_path(&mut self, path: BuiltPath, color: impl Into<Background>) {
        let cx = self.style_paint();
        crate::paint_path(&mut self.next_frame.scene, &cx, &path, color);
    }

    /// Paints frame `frame_index` of an image (origin floored, size ceiled in device pixels, as GPUI).
    pub fn paint_image(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        data: Arc<RenderImage>,
        frame_index: usize,
        grayscale: bool,
    ) -> Result<()> {
        anyhow::ensure!(frame_index < data.frame_count(), "image frame {frame_index} out of range");
        let scale = self.scale_factor;
        let bounds = bounds.scale(scale).map_origin(|o| o.floor()).map_size(|s| s.ceil());
        let clip = self.scaled_clip();
        if !bounds.intersect(&clip).is_empty() {
            self.next_frame.scene.push_image(Image {
                bounds,
                clip,
                corner_radii: corner_radii.scale(scale),
                image: data,
                frame: frame_index,
                grayscale,
                opacity: self.element_opacity,
            });
        }
        Ok(())
    }

    /// Paints an SVG asset as a single-colour icon.
    pub fn paint_svg(
        &mut self,
        bounds: Bounds<Pixels>,
        path: SharedString,
        color: Hsla,
        cx: &App,
    ) -> Result<()> {
        self.paint_svg_ref(bounds, &path, color, cx)
    }

    /// Borrowed-path variant of [`Self::paint_svg`] that avoids cloning `path` on icon cache hits.
    pub(crate) fn paint_svg_ref(
        &mut self,
        bounds: Bounds<Pixels>,
        path: &SharedString,
        color: Hsla,
        _cx: &App,
    ) -> Result<()> {
        let bounds = bounds.scale(self.scale_factor);
        let size = RenderSvgParams::size_for_bounds(&bounds);
        let key = crate::svg::RenderSvgParamsRef { path: path.as_str(), size };
        let renderer = &self.svg_renderer;
        let mask = self.icon_masks.get_or_insert_with_by(
            &key as &dyn crate::svg::AsRenderSvgKeyRef,
            || RenderSvgParams { path: path.clone(), size },
            || Ok(renderer.render_ref(path, size)?.map(|m| Mask::from(Arc::new(m)))),
        )?;
        let Some(mask) = mask.and_then(Mask::into_alpha) else { return Ok(()) };
        let bounds = svg_sprite_bounds(bounds, mask.size);
        let clip = self.scaled_clip();
        if !bounds.intersect(&clip).is_empty() {
            let color = color.opacity(self.element_opacity);
            self.next_frame.scene.push_mono_sprite(MonoSprite {
                bounds,
                clip,
                color,
                mask,
                kind: SpriteKind::Svg,
            });
        }
        Ok(())
    }

    /// Paints one monochrome glyph whose baseline origin is `origin`.
    pub fn paint_glyph(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
        color: Hsla,
    ) -> Result<()> {
        self.paint_glyph_inner(origin, font_id, glyph_id, font_size, Some(color))
    }

    /// Paints a colour emoji glyph (no subpixel variants; a premultiplied BGRA mask).
    pub fn paint_emoji(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
    ) -> Result<()> {
        self.paint_glyph_inner(origin, font_id, glyph_id, font_size, None)
    }

    fn paint_glyph_inner(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
        color: Option<Hsla>,
    ) -> Result<()> {
        let scale_factor = self.scale_factor;
        let glyph_origin = origin.scale(scale_factor);
        let is_emoji = color.is_none();
        let subpixel_variant = if is_emoji {
            Point::default()
        } else {
            Point {
                x: ((glyph_origin.x.0.rem_euclid(1.0) * SUBPIXEL_VARIANTS_X as f32).floor() as u8)
                    .min(SUBPIXEL_VARIANTS_X.saturating_sub(1)),
                y: ((glyph_origin.y.0.rem_euclid(1.0) * SUBPIXEL_VARIANTS_Y as f32).floor() as u8)
                    .min(SUBPIXEL_VARIANTS_Y.saturating_sub(1)),
            }
        };
        let params =
            RenderGlyphParams { font_id, glyph_id, font_size, subpixel_variant, scale_factor, is_emoji };
        let clip = self.scaled_clip();
        let text_system = &self.text_system;
        let entry = self.glyph_masks.get_or_insert_with_ref(params, |params| {
            let raster_bounds = text_system.raster_bounds(params)?;
            if raster_bounds.size.width.0 <= 0 || raster_bounds.size.height.0 <= 0 {
                return Ok(Some(GlyphMask::Empty));
            }
            let (size, bytes) = text_system.rasterize_glyph(params)?;
            let mask = if is_emoji {
                Arc::new(ColorMask::new(size, bytes)).into()
            } else {
                Arc::new(AlphaMask::new(size, bytes)).into()
            };
            Ok(Some(GlyphMask::Present { raster_bounds, mask }))
        })?;
        let Some(GlyphMask::Present { raster_bounds, mask }) = entry else {
            return Ok(());
        };
        let mask_size = match mask {
            Mask::Alpha(m) => m.size,
            Mask::Color(m) => m.size,
        };
        let bounds = Bounds {
            origin: glyph_origin.map(|p| p.floor()) + raster_bounds.origin.map(Into::into),
            size: mask_size.map(Into::into),
        };
        if bounds.intersect(&clip).is_empty() {
            return Ok(());
        }
        match (color, mask) {
            (Some(color), Mask::Alpha(mask)) => {
                let mask = Arc::clone(mask);
                let color = color.opacity(self.element_opacity);
                self.next_frame.scene.push_mono_sprite(MonoSprite {
                    bounds,
                    clip,
                    color,
                    mask,
                    kind: SpriteKind::Glyph,
                });
            }
            (None, Mask::Color(mask)) => {
                let mask = Arc::clone(mask);
                let opacity = self.element_opacity;
                self.next_frame.scene.push_color_sprite(ColorSprite { bounds, clip, mask, opacity });
            }
            _ => {}
        }
        Ok(())
    }

    /// Paints box shadows under a rounded rectangle.
    pub fn paint_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadows: &[BoxShadow],
    ) {
        let cx = self.style_paint();
        crate::paint_shadows(&mut self.next_frame.scene, &cx, bounds, corner_radii, shadows);
    }

    /// Paints an underline (straight, or wavy and three times as tall), as GPUI.
    pub fn paint_underline(&mut self, origin: Point<Pixels>, width: Pixels, style: &UnderlineStyle) {
        let height = if style.wavy { style.thickness * 3. } else { style.thickness };
        self.push_underline(
            origin,
            size(width, height),
            style.color.unwrap_or_default(),
            style.thickness,
            style.wavy,
        );
    }

    /// Paints a strikethrough.
    pub fn paint_strikethrough(&mut self, origin: Point<Pixels>, width: Pixels, style: &StrikethroughStyle) {
        self.push_underline(
            origin,
            size(width, style.thickness),
            style.color.unwrap_or_default(),
            style.thickness,
            false,
        );
    }

    fn push_underline(
        &mut self,
        origin: Point<Pixels>,
        line: Size<Pixels>,
        color: Hsla,
        thickness: Pixels,
        wavy: bool,
    ) {
        let scale = self.scale_factor;
        let bounds = Bounds { origin, size: line }.scale(scale);
        let clip = self.scaled_clip();
        if !bounds.intersect(&clip).is_empty() {
            let color = color.opacity(self.element_opacity);
            self.next_frame.scene.push_underline(Underline {
                bounds,
                clip,
                color,
                thickness: thickness.scale(scale),
                wavy,
            });
        }
    }

    /// Runs `f` as one layer (the CPU renderer has nothing to batch).
    pub fn paint_layer<R>(&mut self, _bounds: Bounds<Pixels>, f: impl FnOnce(&mut Self) -> R) -> R {
        f(self)
    }
}

impl GlyphPainter for Window {
    fn paint_glyph(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
        color: Hsla,
    ) -> Result<()> {
        Window::paint_glyph(self, origin, font_id, glyph_id, font_size, color)
    }

    fn paint_emoji(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
    ) -> Result<()> {
        Window::paint_emoji(self, origin, font_id, glyph_id, font_size)
    }

    fn paint_underline(&mut self, origin: Point<Pixels>, width: Pixels, style: &UnderlineStyle) {
        Window::paint_underline(self, origin, width, style)
    }

    fn paint_strikethrough(&mut self, origin: Point<Pixels>, width: Pixels, style: &StrikethroughStyle) {
        Window::paint_strikethrough(self, origin, width, style)
    }

    fn paint_background(&mut self, bounds: Bounds<Pixels>, color: Hsla) {
        self.paint_quad(fill(bounds, color))
    }
}

impl ShapedLine {
    /// Paints the line with its top-left at `origin` (GPUI's `ShapedLine::paint`).
    pub fn paint(
        &self,
        origin: Point<Pixels>,
        line_height: Pixels,
        window: &mut Window,
        cx: &mut App,
    ) -> Result<()> {
        self.paint_with(origin, line_height, cx.text_system(), window.content_mask().bounds, window)
    }

    /// Paints the line's run backgrounds (GPUI's `ShapedLine::paint_background`).
    pub fn paint_background(
        &self,
        origin: Point<Pixels>,
        line_height: Pixels,
        window: &mut Window,
        cx: &mut App,
    ) -> Result<()> {
        self.paint_background_with(origin, line_height, cx.text_system(), window)
    }
}

impl WrappedLine {
    /// Paints the wrapped line, each visual line aligned within `bounds` (GPUI's `WrappedLine::paint`).
    pub fn paint(
        &self,
        origin: Point<Pixels>,
        line_height: Pixels,
        align: TextAlign,
        bounds: Option<Bounds<Pixels>>,
        window: &mut Window,
        cx: &mut App,
    ) -> Result<()> {
        self.paint_with(
            origin,
            line_height,
            align,
            bounds,
            cx.text_system(),
            window.content_mask().bounds,
            window,
        )
    }

    /// Paints the run backgrounds of the wrapped line (GPUI's `WrappedLine::paint_background`).
    pub fn paint_background(
        &self,
        origin: Point<Pixels>,
        line_height: Pixels,
        align: TextAlign,
        bounds: Option<Bounds<Pixels>>,
        window: &mut Window,
        cx: &mut App,
    ) -> Result<()> {
        self.paint_background_with(origin, line_height, align, bounds, cx.text_system(), window)
    }
}
