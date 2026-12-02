//! Playground annotated PNG rendering, Unicode text rasterization, and export file helpers.
//!
//! Renders boxes, halos, and crisp Unicode label chips onto an RGBA pixel buffer using the active
//! theme's class palette (`design/tokens.json`) and `folo-ui`'s `TextSystem` (falling back to a
//! compact 5×7 bitmap font when no `TextSystem` is supplied in pure unit tests), then encodes to PNG.

use std::borrow::Cow;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use folo_ui::{
    Font, FontWeight, Hsla, RenderGlyphParams, RenderImage, Rgba, SUBPIXEL_VARIANTS_X, ShapedLine,
    SharedString, TextRun, TextSystem, WindowTextSystem, font, point, px, white,
};
use image::{ImageFormat, RgbaImage};

use super::compare::ComparePaneCaption;
use super::{box_class_name, safe_score, slugify};
use crate::api::ScoredBox;
use crate::theme::{SANS, Theme, tokens};

/// Colours derived from the active theme for off-thread annotated PNG rendering.
#[derive(Clone, Debug)]
pub struct ExportPalette {
    pub classes: Vec<[u8; 4]>,
    pub halo: [u8; 4],
    pub chip_text: [u8; 4],
    pub header_bg: [u8; 4],
    pub header_text: [u8; 4],
    pub header_meta: [u8; 4],
    pub inset_bg: [u8; 4],
    pub divider: [u8; 4],
}

impl ExportPalette {
    /// Snapshots all theme class colours (`tokens::CLASS_PALETTE`) into plain RGBA bytes safe to send off-thread.
    pub fn from_theme(t: &Theme) -> Self {
        Self {
            classes: (0..tokens::CLASS_PALETTE.len() as u32).map(|i| hsla_to_rgba(t.class(i))).collect(),
            halo: tokens::CLASS_HALO.to_be_bytes(),
            chip_text: tokens::CLASS_CHIP_TEXT.to_be_bytes(),
            header_bg: hsla_to_rgba(t.bg_panel),
            header_text: hsla_to_rgba(t.text_primary),
            header_meta: hsla_to_rgba(t.text_secondary),
            inset_bg: hsla_to_rgba(t.bg_inset),
            divider: hsla_to_rgba(t.line_strong),
        }
    }

    pub fn class_color(&self, class: u32) -> [u8; 4] {
        self.classes
            .get((class as usize) % self.classes.len().max(1))
            .copied()
            .unwrap_or([0xC5, 0xF8, 0x2A, 0xFF])
    }
}

fn hsla_to_rgba(c: Hsla) -> [u8; 4] {
    let r: Rgba = c.into();
    let ch = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    [ch(r.r), ch(r.g), ch(r.b), ch(r.a)]
}

/// Converts a `RenderImage` (BGRA frame 0) back to an RGBA `image::RgbaImage`.
pub fn render_image_to_rgba(img: &RenderImage) -> Option<RgbaImage> {
    let sz = img.size(0);
    let (w, h) = (sz.width.0.max(0) as u32, sz.height.0.max(0) as u32);
    let byte_len = (w > 0 && h > 0).then(|| (w as usize).checked_mul(h as usize)?.checked_mul(4))??;
    let src = img.as_bytes(0).filter(|b| b.len() >= byte_len)?;
    let mut out = Vec::with_capacity(byte_len);
    for px in src[..byte_len].as_chunks::<4>().0 {
        out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    RgbaImage::from_raw(w, h, out)
}

fn sanitize_slug(raw: &str, strip_ext: bool) -> String {
    let tail = raw.rsplit(['/', '\\']).next().unwrap_or(raw).trim();
    let base = if strip_ext {
        tail.rsplit_once('.').map_or(tail, |(s, _)| if s.is_empty() { tail } else { s })
    } else {
        tail
    };
    slugify(base, 64, "playground")
}

/// Suggested filename for Single or Compare Playground export (`.png` or `.json`).
pub fn export_filename(image: &str, model_a: &str, model_b: Option<&str>, ext: &str) -> String {
    let (img, ma) = (sanitize_slug(image, true), sanitize_slug(model_a, false));
    match model_b {
        Some(b) => format!("{img}-{ma}-vs-{}.{ext}", sanitize_slug(b, false)),
        None => format!("{img}-{ma}.{ext}"),
    }
}

/// Renders a Single-model annotated PNG to bytes.
pub fn render_annotated_single_png(
    base: &RgbaImage,
    boxes: &[ScoredBox],
    show_boxes: bool,
    show_labels: bool,
    palette: &ExportPalette,
    text_system: Option<&Arc<TextSystem>>,
) -> anyhow::Result<Vec<u8>> {
    let mut canvas = base.clone();
    if show_boxes {
        let (w, h) = canvas.dimensions();
        draw_annotations(&mut canvas, 0, 0, w, h, boxes, show_labels, palette, &ExportText::new(text_system));
    }
    encode_png(&canvas)
}

/// Renders a Compare A/B side-by-side annotated PNG (with header captions and divider) to bytes.
#[allow(clippy::too_many_arguments)]
pub fn render_annotated_compare_png(
    base: &RgbaImage,
    caption_a: &ComparePaneCaption,
    boxes_a: &[ScoredBox],
    caption_b: &ComparePaneCaption,
    boxes_b: &[ScoredBox],
    show_boxes: bool,
    show_labels: bool,
    palette: &ExportPalette,
    text_system: Option<&Arc<TextSystem>>,
) -> anyhow::Result<Vec<u8>> {
    let (w, h) = base.dimensions();
    let scale = ((w.min(h) as f32) / 640.0).max(1.0).round() as u32;
    let (gap, text_scale) = ((4 * scale).max(2), scale.clamp(1, 4));
    let text_out = ExportText::new(text_system);
    let (title_px, meta_px) = (12.0 * text_scale as f32, 11.0 * text_scale as f32);

    let pane_w = w.max(240u32.saturating_mul(scale));
    let pad = 10u32.saturating_mul(scale).min(pane_w / 8);
    let avail_w = pane_w.saturating_sub(pad.saturating_mul(2)) as i64;

    let (single_a, single_b) = (caption_a.single_line(), caption_b.single_line());
    let fits_one = [&single_a, &single_b]
        .into_iter()
        .all(|s| text_out.measure(s, title_px, text_scale, true).0 <= avail_w as f32);
    let title_lh = text_out.line_height(title_px, text_scale);
    let head_h = if fits_one {
        28u32.saturating_mul(scale).max(title_lh.saturating_add(12u32.saturating_mul(scale)))
    } else {
        let lines = title_lh.saturating_add(text_out.line_height(meta_px, text_scale));
        46u32.saturating_mul(scale).max(lines.saturating_add(16u32.saturating_mul(scale)))
    };

    let (total_w, total_h) = (pane_w.saturating_mul(2).saturating_add(gap), h.saturating_add(head_h));
    let mut canvas = RgbaImage::from_pixel(total_w, total_h, image::Rgba(palette.inset_bg));
    let full = rect(0, 0, total_w as i64, total_h as i64);
    fill_rect_clipped(&mut canvas, rect(0, 0, total_w as i64, head_h as i64), palette.header_bg, full);
    fill_rect_clipped(&mut canvas, rect(pane_w as i64, 0, gap as i64, total_h as i64), palette.divider, full);

    for (pane_x, boxes, single, cap) in
        [(0u32, boxes_a, &single_a, caption_a), (pane_w.saturating_add(gap), boxes_b, &single_b, caption_b)]
    {
        let img_ox = pane_x.saturating_add((pane_w - w) / 2);
        blit(&mut canvas, base, img_ox, head_h);
        if show_boxes {
            draw_annotations(&mut canvas, img_ox, head_h, w, h, boxes, show_labels, palette, &text_out);
        }
        let clip = rect(pane_x as i64, 0, pane_w as i64, head_h as i64);
        let px_x = (pane_x + pad) as i64;
        let ts = TextStyle {
            font_px: title_px,
            scale: text_scale,
            medium: true,
            color: palette.header_text,
            clip,
        };
        if fits_one {
            text_out.draw_clipped(&mut canvas, single, rect(px_x, 0, avail_w, head_h as i64), ts);
        } else {
            let (top_h, pad_v) = ((head_h as i64 * 52) / 100, 2 * scale as i64);
            let ms = TextStyle { font_px: meta_px, medium: false, color: palette.header_meta, ..ts };
            text_out.draw_clipped(&mut canvas, &cap.title, rect(px_x, pad_v, avail_w, top_h - pad_v), ts);
            text_out.draw_clipped(
                &mut canvas,
                &cap.meta,
                rect(px_x, top_h, avail_w, head_h as i64 - top_h - pad_v),
                ms,
            );
        }
    }
    encode_png(&canvas)
}

/// Writes `bytes` to `path` cleanly.
pub fn write_export_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes)
}

fn encode_png(img: &RgbaImage) -> anyhow::Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)?;
    Ok(buf.into_inner())
}

fn blit(dst: &mut RgbaImage, src: &RgbaImage, ox: u32, oy: u32) {
    let ((dw, dh), (sw, sh)) = (dst.dimensions(), src.dimensions());
    for y in 0..sh.min(dh.saturating_sub(oy)) {
        for x in 0..sw.min(dw.saturating_sub(ox)) {
            dst.put_pixel(ox + x, oy + y, *src.get_pixel(x, y));
        }
    }
}

fn clip_box_to_pane(b: &ScoredBox, ox: u32, oy: u32, pane_w: u32, pane_h: u32) -> Option<RectI> {
    if ![b.x1, b.y1, b.x2, b.y2].into_iter().all(f32::is_finite)
        || b.x2 <= b.x1
        || b.y2 <= b.y1
        || pane_w == 0
        || pane_h == 0
    {
        return None;
    }
    let (pw, ph) = (pane_w as f64, pane_h as f64);
    let (x1, y1, x2, y2) = (
        (b.x1 as f64).clamp(0.0, pw),
        (b.y1 as f64).clamp(0.0, ph),
        (b.x2 as f64).clamp(0.0, pw),
        (b.y2 as f64).clamp(0.0, ph),
    );
    if x2 <= x1 || y2 <= y1 {
        return None;
    }
    let (lx, ty, rx, by) = (
        ox as i64 + x1.round() as i64,
        oy as i64 + y1.round() as i64,
        ox as i64 + x2.round() as i64,
        oy as i64 + y2.round() as i64,
    );
    Some(rect(lx, ty, (rx - lx).max(1), (by - ty).max(1)))
}

#[allow(clippy::too_many_arguments)]
fn draw_annotations(
    canvas: &mut RgbaImage,
    ox: u32,
    oy: u32,
    pane_w: u32,
    pane_h: u32,
    boxes: &[ScoredBox],
    show_labels: bool,
    palette: &ExportPalette,
    text_out: &ExportText,
) {
    let scale = ((pane_w.min(pane_h) as f32) / 640.0).max(1.0).round() as i64;
    let stroke = (2 * scale).max(2);
    let halo = stroke + (2 * scale).max(2);
    let clip = rect(ox as i64, oy as i64, pane_w as i64, pane_h as i64);
    let visible: Vec<_> =
        boxes.iter().filter_map(|b| clip_box_to_pane(b, ox, oy, pane_w, pane_h).map(|r| (b, r))).collect();

    let hp = (halo - stroke) / 2;
    for &(b, r) in &visible {
        stroke_rect(canvas, rect(r.x - hp, r.y - hp, r.w + hp * 2, r.h + hp * 2), halo, palette.halo, clip);
        stroke_rect(canvas, r, stroke, palette.class_color(b.class), clip);
    }
    if !show_labels {
        return;
    }

    let text_scale = (scale as u32).clamp(1, 3);
    let font_px = 11.0 * text_scale as f32;
    let (pad_x, pad_y) = ((4 * text_scale) as i64, (3 * text_scale) as i64);
    let chip_h = text_out.line_height(font_px, text_scale) as i64 + pad_y * 2;
    let style = TextStyle { font_px, scale: text_scale, medium: true, color: palette.chip_text, clip };
    let mut placed: Vec<RectI> = Vec::with_capacity(visible.len());

    for &(b, r) in &visible {
        let label = format!("{} {:.2}", box_class_name(b), safe_score(b.score));
        let cw = (text_out.measure(&label, font_px, text_scale, true).0.ceil() as i64 + pad_x * 2)
            .min((pane_w as i64 - 4).max(8));
        let cx = r.x.clamp(clip.x + 2, (clip.x + clip.w - cw - 2).max(clip.x + 2));
        let mut cy = (if r.y - chip_h - 1 < clip.y + 2 { r.y + 2 } else { r.y - chip_h - 1 })
            .clamp(clip.y + 2, (clip.y + clip.h - chip_h - 2).max(clip.y + 2));
        for _ in 0..4 {
            if let Some(hit) = placed.iter().find(|p| p.intersects(rect(cx, cy, cw, chip_h), 2))
                && hit.y + hit.h + 2 + chip_h <= clip.y + clip.h - 2
            {
                cy = hit.y + hit.h + 2;
            } else {
                break;
            }
        }
        placed.push(rect(cx, cy, cw, chip_h));
        fill_rect_clipped(canvas, rect(cx - 1, cy - 1, cw + 2, chip_h + 2), palette.halo, clip);
        fill_rect_clipped(canvas, rect(cx, cy, cw, chip_h), palette.class_color(b.class), clip);
        text_out.draw_clipped(canvas, &label, rect(cx + pad_x, cy, (cw - pad_x * 2).max(0), chip_h), style);
    }
}

fn stroke_rect(img: &mut RgbaImage, r: RectI, thickness: i64, color: [u8; 4], clip: RectI) {
    let t = thickness.max(1);
    let mid_h = r.h.saturating_sub(2 * t).max(0);
    for side in [
        rect(r.x, r.y, r.w, t),
        rect(r.x, r.y.saturating_add(r.h).saturating_sub(t), r.w, t),
        rect(r.x, r.y.saturating_add(t), t, mid_h),
        rect(r.x.saturating_add(r.w).saturating_sub(t), r.y.saturating_add(t), t, mid_h),
    ] {
        fill_rect_clipped(img, side, color, clip);
    }
}

#[derive(Clone, Copy)]
struct RectI {
    x: i64,
    y: i64,
    w: i64,
    h: i64,
}
fn rect(x: i64, y: i64, w: i64, h: i64) -> RectI {
    RectI { x, y, w, h }
}
impl RectI {
    fn intersects(self, o: RectI, pad: i64) -> bool {
        self.x < o.x + o.w + pad
            && self.x + self.w + pad > o.x
            && self.y < o.y + o.h + pad
            && self.y + self.h + pad > o.y
    }
}

#[derive(Clone, Copy)]
struct TextStyle {
    font_px: f32,
    scale: u32,
    medium: bool,
    color: [u8; 4],
    clip: RectI,
}

fn blend_pixel(dst: &mut image::Rgba<u8>, src: [u8; 4]) {
    let sa = src[3] as u32;
    if sa == 0 {
        return;
    }
    if sa == 255 {
        *dst = image::Rgba(src);
        return;
    }
    let inv = 255 - sa;
    for i in 0..3 {
        dst[i] = ((src[i] as u32 * sa + dst[i] as u32 * inv) / 255) as u8;
    }
    dst[3] = (sa + (dst[3] as u32 * inv) / 255).min(255) as u8;
}

fn fill_rect_clipped(img: &mut RgbaImage, r: RectI, color: [u8; 4], clip: RectI) {
    if r.w <= 0 || r.h <= 0 {
        return;
    }
    let (x0, y0) = (r.x.max(clip.x).max(0), r.y.max(clip.y).max(0));
    let x1 = r.x.saturating_add(r.w).min(clip.x + clip.w).min(img.width() as i64);
    let y1 = r.y.saturating_add(r.h).min(clip.y + clip.h).min(img.height() as i64);
    for py in y0..y1 {
        for px in x0..x1 {
            blend_pixel(img.get_pixel_mut(px as u32, py as u32), color);
        }
    }
}

/// Normalizes ASCII and Unicode line/paragraph breaks into single spaces for single-line shaping.
fn single_line_text(text: &str) -> Cow<'_, str> {
    let is_break = |ch: char| {
        matches!(
            ch,
            '\n' | '\r' | '\u{000B}' | '\u{000C}' | '\u{001C}'
                ..='\u{001E}' | '\u{0085}' | '\u{2028}' | '\u{2029}'
        )
    };
    if !text.chars().any(is_break) {
        return Cow::Borrowed(text);
    }
    let (mut out, mut prev_cr) = (String::with_capacity(text.len()), false);
    for ch in text.chars() {
        if ch == '\r' {
            out.push(' ');
            prev_cr = true;
        } else {
            if ch != '\n' || !prev_cr {
                out.push(if is_break(ch) { ' ' } else { ch });
            }
            prev_cr = false;
        }
    }
    Cow::Owned(out)
}

struct ExportText {
    wts: Option<WindowTextSystem>,
}

impl ExportText {
    fn new(text_system: Option<&Arc<TextSystem>>) -> Self {
        Self { wts: text_system.map(|ts| WindowTextSystem::new(Arc::clone(ts))) }
    }

    fn shape(
        wts: &WindowTextSystem,
        text: impl Into<SharedString>,
        font_px: f32,
        medium: bool,
    ) -> ShapedLine {
        let s: SharedString = text.into();
        let mut f: Font = font(SANS);
        if medium {
            f.weight = FontWeight::MEDIUM;
        }
        let run = TextRun {
            len: s.len(),
            font: f,
            color: white(),
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        wts.shape_line(s, px(font_px), &[run], None)
    }

    fn line_height(&self, font_px: f32, fallback_scale: u32) -> u32 {
        let Some(wts) = &self.wts else { return 7 * fallback_scale };
        let shaped = Self::shape(wts, "Ag", font_px, true);
        let h = (f32::from(shaped.ascent) + f32::from(shaped.descent)).ceil();
        if h.is_finite() && h >= 1.0 { h as u32 } else { font_px.ceil().max(1.0) as u32 }
    }

    fn measure(&self, text: &str, font_px: f32, fallback_scale: u32, medium: bool) -> (f32, f32) {
        let clean = single_line_text(text);
        if clean.is_empty() {
            return (0.0, self.line_height(font_px, fallback_scale) as f32);
        }
        if let Some(wts) = &self.wts {
            let shaped = Self::shape(wts, clean.into_owned(), font_px, medium);
            return (
                f32::from(shaped.width).max(0.0),
                (f32::from(shaped.ascent) + f32::from(shaped.descent)).max(font_px),
            );
        }
        let n = clean.chars().count() as u32;
        (
            (if n == 0 { 0 } else { n * 6 * fallback_scale - fallback_scale }) as f32,
            (7 * fallback_scale) as f32,
        )
    }

    fn draw_clipped(&self, img: &mut RgbaImage, text: &str, area: RectI, style: TextStyle) {
        let clean = single_line_text(text);
        if clean.is_empty() || area.w <= 0 || area.h <= 0 {
            return;
        }
        let Some(wts) = &self.wts else {
            let ty = area.y + ((area.h - (7 * style.scale) as i64) / 2).max(0);
            draw_text_5x7(img, &clean, area.x, ty, area.w as u32, style);
            return;
        };

        let fitted = Self::truncate_to_width(wts, &clean, area.w as f32, style.font_px, style.medium);
        if fitted.is_empty() {
            return;
        }
        let shaped = Self::shape(wts, fitted, style.font_px, style.medium);
        let ascent = f32::from(shaped.ascent);
        let baseline_y =
            area.y as f32 + ((area.h as f32 - (ascent + f32::from(shaped.descent))) * 0.5) + ascent;
        let (min_x, max_x) = (
            style.clip.x.max(0),
            area.x.saturating_add(area.w).min(style.clip.x + style.clip.w).min(img.width() as i64),
        );
        let (min_y, max_y) = (style.clip.y.max(0), (style.clip.y + style.clip.h).min(img.height() as i64));

        for run in &shaped.runs {
            for glyph in &run.glyphs {
                let (gx, gy) =
                    (area.x as f32 + f32::from(glyph.position.x), baseline_y + f32::from(glyph.position.y));
                if gx >= max_x as f32 {
                    continue;
                }
                let sub_x = if glyph.is_emoji {
                    0
                } else {
                    ((gx.rem_euclid(1.0) * SUBPIXEL_VARIANTS_X as f32).floor() as u8)
                        .min(SUBPIXEL_VARIANTS_X.saturating_sub(1))
                };
                let params = RenderGlyphParams {
                    font_id: run.font_id,
                    glyph_id: glyph.id,
                    font_size: shaped.font_size,
                    subpixel_variant: point(sub_x, 0),
                    scale_factor: 1.0,
                    is_emoji: glyph.is_emoji,
                };
                let Ok(bounds) = wts.raster_bounds(&params) else { continue };
                if bounds.size.width.0 <= 0 || bounds.size.height.0 <= 0 {
                    continue;
                }
                let Ok((sz, bytes)) = wts.rasterize_glyph(&params) else { continue };
                let (bw, bh, bpp) =
                    (sz.width.0 as i64, sz.height.0 as i64, if glyph.is_emoji { 4 } else { 1 });
                if bw <= 0 || bh <= 0 || bytes.len() < (bw * bh * bpp) as usize {
                    continue;
                }
                let (dx0, dy0) = (
                    gx.floor() as i64 + bounds.origin.x.0 as i64,
                    gy.floor() as i64 + bounds.origin.y.0 as i64,
                );
                for py in (min_y - dy0).max(0)..(max_y - dy0).min(bh) {
                    let ty = (dy0 + py) as u32;
                    for px_i in (min_x - dx0).max(0)..(max_x - dx0).min(bw) {
                        let (tx, off) = ((dx0 + px_i) as u32, (py * bw + px_i) as usize);
                        if glyph.is_emoji {
                            let [b, g, r, a] =
                                [bytes[off * 4], bytes[off * 4 + 1], bytes[off * 4 + 2], bytes[off * 4 + 3]];
                            if a > 0 {
                                let u = |c: u8| ((c as u32 * 255) / a as u32).min(255) as u8;
                                blend_pixel(img.get_pixel_mut(tx, ty), [u(r), u(g), u(b), a]);
                            }
                        } else {
                            let alpha = ((style.color[3] as u32 * bytes[off] as u32) + 127) / 255;
                            if alpha > 0 {
                                blend_pixel(
                                    img.get_pixel_mut(tx, ty),
                                    [style.color[0], style.color[1], style.color[2], alpha as u8],
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn truncate_to_width(
        wts: &WindowTextSystem,
        text: &str,
        max_width: f32,
        font_px: f32,
        medium: bool,
    ) -> String {
        let width_of = |s: &str| f32::from(Self::shape(wts, s.to_string(), font_px, medium).width);
        if width_of(text) <= max_width {
            return text.to_string();
        }
        let chars: Vec<char> = text.chars().collect();
        let (mut lo, mut hi) = (0usize, chars.len());
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let mut cand: String = chars[..mid].iter().collect();
            cand.push('…');
            if width_of(&cand) <= max_width { lo = mid } else { hi = mid - 1 }
        }
        if lo == 0 {
            if width_of("…") <= max_width { "…".into() } else { String::new() }
        } else {
            let mut out: String = chars[..lo].iter().collect();
            out.push('…');
            out
        }
    }
}

fn draw_text_5x7(img: &mut RgbaImage, text: &str, x: i64, y: i64, max_width: u32, style: TextStyle) {
    let (sc, max_x, mut cx) = (style.scale as i64, x.saturating_add(max_width as i64), x);
    for ch in text.chars() {
        if cx.saturating_add(5 * sc) > max_x {
            break;
        }
        let packed = glyph_5x7(ch);
        for row in 0..7i64 {
            let bits = (packed >> ((6 - row) * 8)) & 0x1F;
            for col in 0..5i64 {
                if (bits & (1 << (4 - col))) != 0 {
                    fill_rect_clipped(
                        img,
                        rect(cx + col * sc, y + row * sc, sc, sc),
                        style.color,
                        style.clip,
                    );
                }
            }
        }
        cx = cx.saturating_add(6 * sc);
    }
}

/// Crisp 5×7 bitmap fallback glyphs (7 rows packed MSB-first in 56 bits) used without a `TextSystem`.
fn glyph_5x7(ch: char) -> u64 {
    #[rustfmt::skip]
    const TABLE: &[(char, u64)] = &[
        ('0', 0x0E11131519110E), ('1', 0x040C040404040E), ('2', 0x0E11010204081F), ('3', 0x1E01010E01011E),
        ('4', 0x02060A121F0202), ('5', 0x1F101E0101110E), ('6', 0x0608101E11110E), ('7', 0x1F010204080808),
        ('8', 0x0E11110E11110E), ('9', 0x0E11110F01020C), ('A', 0x0E11111F111111), ('B', 0x1E11111E11111E),
        ('C', 0x0E11101010110E), ('D', 0x1C12111111121C), ('E', 0x1F10101E10101F), ('F', 0x1F10101E101010),
        ('G', 0x0E11101711110F), ('H', 0x1111111F111111), ('I', 0x0E04040404040E), ('J', 0x0702020212120C),
        ('K', 0x11121418141211), ('L', 0x1010101010101F), ('M', 0x111B1515111111), ('N', 0x11191513111111),
        ('O', 0x0E11111111110E), ('P', 0x1E11111E101010), ('Q', 0x0E11111115120D), ('R', 0x1E11111E141211),
        ('S', 0x0F10100E01011E), ('T', 0x1F040404040404), ('U', 0x1111111111110E), ('V', 0x11111111110A04),
        ('W', 0x11111115151B11), ('X', 0x11110A040A1111), ('×', 0x11110A040A1111), ('Y', 0x11110A04040404),
        ('Z', 0x1F01020408101F), ('.', 0x00000000000C0C), (',', 0x00000000040408), ('-', 0x0000001F000000),
        ('—', 0x0000001F000000), ('+', 0x0004041F040400), (':', 0x000C0C000C0C00), ('/', 0x01020204080810),
        ('_', 0x0000000000001F), ('(', 0x02040808080402), (')', 0x08040202020408), ('%', 0x191A0204080B13),
        ('·', 0x00000004000000), (' ', 0x00000000000000),
    ];
    let key = ch.to_ascii_uppercase();
    TABLE.iter().find_map(|&(c, bits)| (c == key).then_some(bits)).unwrap_or(0x0E110204040004)
}

#[cfg(test)]
mod tests {
    use super::super::test_util::sbox_rect;
    use super::*;
    use crate::theme::Mode;

    fn decode(bytes: &[u8]) -> RgbaImage {
        image::load_from_memory(bytes).unwrap().to_rgba8()
    }
    fn cap(title: &str, meta: &str) -> ComparePaneCaption {
        ComparePaneCaption { title: title.into(), meta: meta.into() }
    }
    fn test_ts(text: folo_ui::TextBackend) -> Arc<TextSystem> {
        let app = folo_ui::HeadlessApp::new(folo_ui::HeadlessOptions { text, ..Default::default() });
        let ts = app.read(|cx| cx.text_system().clone());
        ts.add_fonts(crate::FONTS.iter().map(|f| std::borrow::Cow::Borrowed(*f)).collect())
            .expect("load Geist fonts");
        ts
    }

    fn s_png(
        img: &RgbaImage,
        boxes: &[ScoredBox],
        show: bool,
        pal: &ExportPalette,
        ts: Option<&Arc<TextSystem>>,
    ) -> RgbaImage {
        decode(&render_annotated_single_png(img, boxes, show, true, pal, ts).unwrap())
    }
    fn c_png(
        img: &RgbaImage,
        ca: &ComparePaneCaption,
        ba: &[ScoredBox],
        cb: &ComparePaneCaption,
        bb: &[ScoredBox],
        pal: &ExportPalette,
        ts: Option<&Arc<TextSystem>>,
    ) -> RgbaImage {
        decode(&render_annotated_compare_png(img, ca, ba, cb, bb, true, true, pal, ts).unwrap())
    }

    #[test]
    fn filenames_single_compare_and_extreme_boxes_render_cleanly() {
        assert_eq!(
            export_filename("shapes / val_001.jpg", "folo-n v1.2", None, "png"),
            "val-001-folo-n-v1-2.png"
        );
        assert_eq!(
            export_filename("cells.png", "model A", Some("model B v2.0"), "json"),
            "cells-model-a-vs-model-b-v2-0.json"
        );
        assert_eq!(sanitize_slug("///...", true), "playground");

        let dir = folo_test_support::TestDir::new("desktop-playground-export");
        let pal = ExportPalette::from_theme(&Theme::new(Mode::Dark));
        assert_eq!(pal.classes.len(), tokens::CLASS_PALETTE.len());

        let base = RgbaImage::from_pixel(160, 120, image::Rgba([24, 32, 48, 255]));
        let ba = [
            sbox_rect(0, "circle", 0.94, [20., 25., 70., 85.]),
            sbox_rect(15, "square", 0.81, [80., 30., 140., 100.]),
        ];
        let bb = [sbox_rect(0, "circle", 0.97, [22., 24., 72., 86.])];

        let p = dir.path().join("single.png");
        write_export_bytes(&p, &render_annotated_single_png(&base, &ba, true, true, &pal, None).unwrap())
            .unwrap();
        let dec = image::open(&p).unwrap().to_rgba8();
        assert_eq!(dec.dimensions(), (160, 120));
        assert!(dec.pixels().zip(base.pixels()).filter(|(a, b)| a != b).count() > 200);
        assert_eq!(s_png(&base, &ba, false, &pal, None), base);

        let cp = dir.path().join("compare.png");
        let bytes = render_annotated_compare_png(
            &base,
            &cap("A · shapes-n", "2 dets · 12.0 ms"),
            &ba,
            &cap("B · shapes-s", "1 det · 8.5 ms"),
            &bb,
            true,
            true,
            &pal,
            None,
        )
        .unwrap();
        write_export_bytes(&cp, &bytes).unwrap();
        let dcmp = image::open(&cp).unwrap().to_rgba8();
        assert!(dcmp.width() > 320 && dcmp.height() > 120);

        let small = RgbaImage::from_pixel(120, 80, image::Rgba([20, 20, 20, 255]));
        let invisible = [
            sbox_rect(0, "nan", f32::NAN, [f32::NAN, 0., 50., 50.]),
            sbox_rect(0, "deg", 0.9, [50., 10., 50., 40.]),
            sbox_rect(0, "off", 0.9, [200., 10., 260., 40.]),
            sbox_rect(0, "huge-off", 0.9, [1e20, 0., 2e20, 50.]),
        ];
        assert_eq!(s_png(&small, &invisible, true, &pal, None), small);
        let huge = [sbox_rect(1, "huge", f32::NAN, [-1e20, -1e20, 1e20, 1e20])];
        assert!(
            c_png(&small, &cap("A", "1 det"), &huge, &cap("B", "1 det"), &huge, &pal, None).width() > 240
        );
    }

    #[test]
    fn narrow_two_line_headers_and_unicode_multiline_text_system_render_cleanly() {
        let ts = test_ts(folo_ui::TextBackend::Native);
        let pal = ExportPalette::from_theme(&Theme::new(Mode::Dark));
        let narrow = RgbaImage::from_pixel(64, 480, image::Rgba([24, 32, 48, 255]));
        let (ca, cb) = (
            cap("A · shapes-hard-s-best", "2 dets · 12.0 ms"),
            cap("B · shapes-hard-n-best", "1 det · 8.5 ms"),
        );
        for backend in [None, Some(&ts)] {
            let dec = c_png(&narrow, &ca, &[], &cb, &[], &pal, backend);
            assert!(dec.width() >= 480 && dec.height() >= 526);
            let head_h = dec.height() - 480;
            let meta_px = (0..240)
                .flat_map(|x| ((head_h * 52) / 100..head_h).map(move |y| (x, y)))
                .filter(|&(x, y)| dec.get_pixel(x, y).0 != pal.header_bg)
                .count();
            assert!(meta_px > 20);
        }

        let base = RgbaImage::from_pixel(220, 120, image::Rgba([24, 32, 48, 255]));
        let mk = |name: &str| [sbox_rect(0, name, 0.91, [20., 35., 180., 100.])];
        assert_ne!(
            s_png(&base, &mk("café"), true, &pal, Some(&ts)),
            s_png(&base, &mk("caf?"), true, &pal, Some(&ts))
        );
        assert_ne!(
            s_png(&base, &mk("丸"), true, &pal, Some(&ts)),
            s_png(&base, &mk("?"), true, &pal, Some(&ts))
        );

        let cb2 = cap("B · 丸-v2", "1 det · 3.0 ms");
        let cmp = |title: &str| {
            c_png(&base, &cap(title, "1 det · 4.0 ms"), &mk("café"), &cb2, &mk("丸"), &pal, Some(&ts))
        };
        assert_ne!(cmp("A · café-model"), cmp("A · caf?-model"));
        assert_eq!(
            s_png(&base, &mk("traffic\nlight\r\n\u{2028}\u{2029}إشارة"), true, &pal, Some(&ts)).dimensions(),
            (220, 120)
        );
        assert!(
            c_png(
                &base,
                &cap("A · model\nline2\u{2029}إشارة", "1 det\r\n· 2.0 ms"),
                &mk("sign\nstop\u{2029}إشارة"),
                &cap("B · model\rB\u{2028}C", "0 dets"),
                &[],
                &pal,
                Some(&ts)
            )
            .width()
                >= 480
        );

        #[cfg(any(not(windows), feature = "portable-text"))]
        assert_eq!(
            s_png(
                &base,
                &mk("traffic\u{2029}إشارة\u{001E}end"),
                true,
                &pal,
                Some(&test_ts(folo_ui::TextBackend::Portable))
            )
            .dimensions(),
            (220, 120)
        );
    }
}
