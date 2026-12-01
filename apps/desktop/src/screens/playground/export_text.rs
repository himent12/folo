//! Off-thread Unicode text rasterization and pixel-blending helpers for Playground PNG exports.
//!
//! Uses `folo-ui`'s `TextSystem` (DirectWrite on Windows, cosmic-text elsewhere) so non-ASCII
//! class and model names (accented Latin, CJK, symbols, emoji) render crisply, with a compact
//! 5×7 bitmap fallback when no `TextSystem` is supplied in pure unit tests.

use std::borrow::Cow;
use std::sync::Arc;

use folo_ui::{
    Font, FontWeight, RenderGlyphParams, SUBPIXEL_VARIANTS_X, ShapedLine, SharedString, TextRun, TextSystem,
    WindowTextSystem, font, point, px, white,
};
use image::RgbaImage;

use crate::theme::SANS;

/// Integer pixel rectangle used for canvas clipping and label collision checks.
#[derive(Clone, Copy)]
pub(super) struct RectI {
    pub(super) x: i64,
    pub(super) y: i64,
    pub(super) w: i64,
    pub(super) h: i64,
}

impl RectI {
    pub(super) fn new(x: i64, y: i64, w: i64, h: i64) -> Self {
        Self { x, y, w, h }
    }

    pub(super) fn intersects(self, other: RectI, pad: i64) -> bool {
        self.x < other.x + other.w + pad
            && self.x + self.w + pad > other.x
            && self.y < other.y + other.h + pad
            && self.y + self.h + pad > other.y
    }
}

/// Shared typography and clip settings for [`ExportText::draw_clipped`].
#[derive(Clone, Copy)]
pub(super) struct TextStyle {
    pub(super) font_px: f32,
    pub(super) scale: u32,
    pub(super) medium: bool,
    pub(super) color: [u8; 4],
    pub(super) clip: RectI,
}

/// Alpha-blends `src` (straight RGBA) over `dst`.
pub(super) fn blend_pixel(dst: &mut image::Rgba<u8>, src: [u8; 4]) {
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

/// Fills `rect` clipped to both `clip` and `img` dimensions.
pub(super) fn fill_rect_clipped(img: &mut RgbaImage, r: RectI, color: [u8; 4], clip: RectI) {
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

/// Normalizes ASCII and Unicode line/paragraph breaks into single spaces so `shape_line` always
/// receives a single paragraph on every text backend (DirectWrite and cosmic-text).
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

/// Text rasterizer for exported PNGs: shapes and rasterizes arbitrary Unicode text through
/// `folo-ui`'s `TextSystem` when available, falling back to the 5×7 ASCII bitmap font otherwise.
pub(super) struct ExportText {
    wts: Option<WindowTextSystem>,
}

impl ExportText {
    pub(super) fn new(text_system: Option<&Arc<TextSystem>>) -> Self {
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

    pub(super) fn line_height(&self, font_px: f32, fallback_scale: u32) -> u32 {
        let Some(wts) = &self.wts else { return 7 * fallback_scale };
        let shaped = Self::shape(wts, "Ag", font_px, true);
        let h = (f32::from(shaped.ascent) + f32::from(shaped.descent)).ceil();
        if h.is_finite() && h >= 1.0 { h as u32 } else { font_px.ceil().max(1.0) as u32 }
    }

    pub(super) fn measure(&self, text: &str, font_px: f32, fallback_scale: u32, medium: bool) -> (f32, f32) {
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

    pub(super) fn draw_clipped(&self, img: &mut RgbaImage, text: &str, area: RectI, style: TextStyle) {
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
                let Ok(bounds) = wts.raster_bounds(&params) else {
                    continue;
                };
                if bounds.size.width.0 <= 0 || bounds.size.height.0 <= 0 {
                    continue;
                }
                let Ok((sz, bytes)) = wts.rasterize_glyph(&params) else {
                    continue;
                };
                let (bw, bh) = (sz.width.0 as i64, sz.height.0 as i64);
                let bpp = if glyph.is_emoji { 4 } else { 1 };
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
                            let (b, g, r, a) =
                                (bytes[off * 4], bytes[off * 4 + 1], bytes[off * 4 + 2], bytes[off * 4 + 3]);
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
    let (sc, max_x) = (style.scale as i64, x.saturating_add(max_width as i64));
    let mut cx = x;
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
                        RectI::new(cx + col * sc, y + row * sc, sc, sc),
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
    const TABLE: &[(char, u64)] = &[
        ('0', 0x0E11131519110E),
        ('1', 0x040C040404040E),
        ('2', 0x0E11010204081F),
        ('3', 0x1E01010E01011E),
        ('4', 0x02060A121F0202),
        ('5', 0x1F101E0101110E),
        ('6', 0x0608101E11110E),
        ('7', 0x1F010204080808),
        ('8', 0x0E11110E11110E),
        ('9', 0x0E11110F01020C),
        ('A', 0x0E11111F111111),
        ('B', 0x1E11111E11111E),
        ('C', 0x0E11101010110E),
        ('D', 0x1C12111111121C),
        ('E', 0x1F10101E10101F),
        ('F', 0x1F10101E101010),
        ('G', 0x0E11101711110F),
        ('H', 0x1111111F111111),
        ('I', 0x0E04040404040E),
        ('J', 0x0702020212120C),
        ('K', 0x11121418141211),
        ('L', 0x1010101010101F),
        ('M', 0x111B1515111111),
        ('N', 0x11191513111111),
        ('O', 0x0E11111111110E),
        ('P', 0x1E11111E101010),
        ('Q', 0x0E11111115120D),
        ('R', 0x1E11111E141211),
        ('S', 0x0F10100E01011E),
        ('T', 0x1F040404040404),
        ('U', 0x1111111111110E),
        ('V', 0x11111111110A04),
        ('W', 0x11111115151B11),
        ('X', 0x11110A040A1111),
        ('×', 0x11110A040A1111),
        ('Y', 0x11110A04040404),
        ('Z', 0x1F01020408101F),
        ('.', 0x00000000000C0C),
        (',', 0x00000000040408),
        ('-', 0x0000001F000000),
        ('—', 0x0000001F000000),
        ('+', 0x0004041F040400),
        (':', 0x000C0C000C0C00),
        ('/', 0x01020204080810),
        ('_', 0x0000000000001F),
        ('(', 0x02040808080402),
        (')', 0x08040202020408),
        ('%', 0x191A0204080B13),
        ('·', 0x00000004000000),
        (' ', 0x00000000000000),
    ];
    let key = ch.to_ascii_uppercase();
    TABLE.iter().find_map(|&(c, bits)| (c == key).then_some(bits)).unwrap_or(0x0E110204040004)
}
