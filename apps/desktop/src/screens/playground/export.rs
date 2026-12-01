//! Playground annotated PNG rendering and export file helpers (Single and Compare A/B modes).
//!
//! Renders boxes, halos, and crisp Unicode label chips onto an RGBA pixel buffer using the active
//! theme's class palette (`design/tokens.json`) and `folo-ui`'s `TextSystem`, then encodes to PNG.

use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use folo_ui::{Hsla, RenderImage, Rgba, TextSystem};
use image::{ImageFormat, RgbaImage};

use super::compare::ComparePaneCaption;
use super::export_text::{ExportText, RectI, TextStyle, fill_rect_clipped};
use super::{box_class_name, safe_score, slugify};
use crate::api::ScoredBox;
use crate::theme::{Theme, tokens};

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
    let gap = (4 * scale).max(2);
    let text_scale = scale.clamp(1, 4);
    let text_out = ExportText::new(text_system);
    let (title_px, meta_px) = (12.0 * text_scale as f32, 11.0 * text_scale as f32);

    let pane_w = w.max(240u32.saturating_mul(scale));
    let pad = 10u32.saturating_mul(scale).min(pane_w / 8);
    let avail_w = pane_w.saturating_sub(pad.saturating_mul(2)) as i64;

    let (single_a, single_b) = (caption_a.single_line(), caption_b.single_line());
    let fits_one = text_out.measure(&single_a, title_px, text_scale, true).0 <= avail_w as f32
        && text_out.measure(&single_b, title_px, text_scale, true).0 <= avail_w as f32;
    let head_h = if fits_one {
        28u32
            .saturating_mul(scale)
            .max(text_out.line_height(title_px, text_scale).saturating_add(12u32.saturating_mul(scale)))
    } else {
        let lines = text_out
            .line_height(title_px, text_scale)
            .saturating_add(text_out.line_height(meta_px, text_scale));
        46u32.saturating_mul(scale).max(lines.saturating_add(16u32.saturating_mul(scale)))
    };

    let (total_w, total_h) = (pane_w.saturating_mul(2).saturating_add(gap), h.saturating_add(head_h));
    let mut canvas = RgbaImage::from_pixel(total_w, total_h, image::Rgba(palette.inset_bg));
    let full = RectI::new(0, 0, total_w as i64, total_h as i64);
    fill_rect_clipped(&mut canvas, RectI::new(0, 0, total_w as i64, head_h as i64), palette.header_bg, full);
    fill_rect_clipped(
        &mut canvas,
        RectI::new(pane_w as i64, 0, gap as i64, total_h as i64),
        palette.divider,
        full,
    );

    for (pane_x, boxes, single, cap) in
        [(0u32, boxes_a, &single_a, caption_a), (pane_w.saturating_add(gap), boxes_b, &single_b, caption_b)]
    {
        let img_ox = pane_x.saturating_add((pane_w - w) / 2);
        blit(&mut canvas, base, img_ox, head_h);
        if show_boxes {
            draw_annotations(&mut canvas, img_ox, head_h, w, h, boxes, show_labels, palette, &text_out);
        }
        let clip = RectI::new(pane_x as i64, 0, pane_w as i64, head_h as i64);
        let px_x = (pane_x + pad) as i64;
        let title_style = TextStyle {
            font_px: title_px,
            scale: text_scale,
            medium: true,
            color: palette.header_text,
            clip,
        };
        if fits_one {
            text_out.draw_clipped(
                &mut canvas,
                single,
                RectI::new(px_x, 0, avail_w, head_h as i64),
                title_style,
            );
        } else {
            let (top_h, pad_v) = ((head_h as i64 * 52) / 100, 2 * scale as i64);
            let meta_style =
                TextStyle { font_px: meta_px, medium: false, color: palette.header_meta, ..title_style };
            text_out.draw_clipped(
                &mut canvas,
                &cap.title,
                RectI::new(px_x, pad_v, avail_w, top_h - pad_v),
                title_style,
            );
            text_out.draw_clipped(
                &mut canvas,
                &cap.meta,
                RectI::new(px_x, top_h, avail_w, head_h as i64 - top_h - pad_v),
                meta_style,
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
    if !b.x1.is_finite()
        || !b.y1.is_finite()
        || !b.x2.is_finite()
        || !b.y2.is_finite()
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
    Some(RectI::new(lx, ty, (rx - lx).max(1), (by - ty).max(1)))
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
    let clip = RectI::new(ox as i64, oy as i64, pane_w as i64, pane_h as i64);
    let visible: Vec<_> =
        boxes.iter().filter_map(|b| clip_box_to_pane(b, ox, oy, pane_w, pane_h).map(|r| (b, r))).collect();

    let hp = (halo - stroke) / 2;
    for &(b, r) in &visible {
        stroke_rect(
            canvas,
            RectI::new(r.x - hp, r.y - hp, r.w + hp * 2, r.h + hp * 2),
            halo,
            palette.halo,
            clip,
        );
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
            if let Some(hit) = placed.iter().find(|p| p.intersects(RectI::new(cx, cy, cw, chip_h), 2))
                && hit.y + hit.h + 2 + chip_h <= clip.y + clip.h - 2
            {
                cy = hit.y + hit.h + 2;
            } else {
                break;
            }
        }
        placed.push(RectI::new(cx, cy, cw, chip_h));
        fill_rect_clipped(canvas, RectI::new(cx - 1, cy - 1, cw + 2, chip_h + 2), palette.halo, clip);
        fill_rect_clipped(canvas, RectI::new(cx, cy, cw, chip_h), palette.class_color(b.class), clip);
        text_out.draw_clipped(
            canvas,
            &label,
            RectI::new(cx + pad_x, cy, (cw - pad_x * 2).max(0), chip_h),
            style,
        );
    }
}

fn stroke_rect(img: &mut RgbaImage, r: RectI, thickness: i64, color: [u8; 4], clip: RectI) {
    let t = thickness.max(1);
    let mid_h = r.h.saturating_sub(2 * t).max(0);
    fill_rect_clipped(img, RectI::new(r.x, r.y, r.w, t), color, clip);
    fill_rect_clipped(img, RectI::new(r.x, r.y.saturating_add(r.h).saturating_sub(t), r.w, t), color, clip);
    fill_rect_clipped(img, RectI::new(r.x, r.y.saturating_add(t), t, mid_h), color, clip);
    fill_rect_clipped(
        img,
        RectI::new(r.x.saturating_add(r.w).saturating_sub(t), r.y.saturating_add(t), t, mid_h),
        color,
        clip,
    );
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

    #[test]
    fn filenames_preserve_model_versions_and_strip_image_extensions() {
        assert_eq!(
            export_filename("shapes / val_001.jpg", "folo-n v1.2", None, "png"),
            "val-001-folo-n-v1-2.png"
        );
        assert_eq!(
            export_filename("cells.png", "model A", Some("model B v2.0"), "json"),
            "cells-model-a-vs-model-b-v2-0.json"
        );
        assert_eq!(sanitize_slug("///...", true), "playground");
    }

    #[test]
    fn single_and_compare_annotated_png_render_and_write_to_test_dir() {
        let dir = folo_test_support::TestDir::new("desktop-playground-export");
        let palette = ExportPalette::from_theme(&Theme::new(Mode::Dark));
        assert_eq!(palette.classes.len(), tokens::CLASS_PALETTE.len());

        let base = RgbaImage::from_pixel(160, 120, image::Rgba([24, 32, 48, 255]));
        let boxes_a = [
            sbox_rect(0, "circle", 0.94, [20., 25., 70., 85.]),
            sbox_rect(15, "square", 0.81, [80., 30., 140., 100.]),
        ];
        let boxes_b = [sbox_rect(0, "circle", 0.97, [22., 24., 72., 86.])];

        let p = dir.path().join("single.png");
        write_export_bytes(
            &p,
            &render_annotated_single_png(&base, &boxes_a, true, true, &palette, None).unwrap(),
        )
        .unwrap();
        let dec = image::open(&p).unwrap().to_rgba8();
        assert!(
            dec.dimensions() == (160, 120)
                && dec.pixels().zip(base.pixels()).filter(|(a, b)| a != b).count() > 200
        );
        assert_eq!(
            decode(&render_annotated_single_png(&base, &boxes_a, false, true, &palette, None).unwrap()),
            base
        );

        let cp = dir.path().join("compare.png");
        let bytes = render_annotated_compare_png(
            &base,
            &cap("A · shapes-n", "2 dets · 12.0 ms"),
            &boxes_a,
            &cap("B · shapes-s", "1 det · 8.5 ms"),
            &boxes_b,
            true,
            true,
            &palette,
            None,
        )
        .unwrap();
        write_export_bytes(&cp, &bytes).unwrap();
        let dcmp = image::open(&cp).unwrap().to_rgba8();
        assert!(dcmp.width() > 320 && dcmp.height() > 120);
    }

    #[test]
    fn narrow_compare_png_pads_panes_and_uses_two_line_headers() {
        let ts = test_ts(folo_ui::TextBackend::Native);
        let palette = ExportPalette::from_theme(&Theme::new(Mode::Dark));
        let narrow = RgbaImage::from_pixel(64, 480, image::Rgba([24, 32, 48, 255]));
        let (ca, cb) = (
            cap("A · shapes-hard-s-best", "2 dets · 12.0 ms"),
            cap("B · shapes-hard-n-best", "1 det · 8.5 ms"),
        );
        for backend in [None, Some(&ts)] {
            let dec = decode(
                &render_annotated_compare_png(&narrow, &ca, &[], &cb, &[], true, true, &palette, backend)
                    .unwrap(),
            );
            assert!(dec.width() >= 480 && dec.height() >= 526);
            let head_h = dec.height() - 480;
            let meta_px = (0..240)
                .flat_map(|x| ((head_h * 52) / 100..head_h).map(move |y| (x, y)))
                .filter(|&(x, y)| dec.get_pixel(x, y).0 != palette.header_bg)
                .count();
            assert!(meta_px > 20);
        }
    }

    #[test]
    fn unicode_and_multiline_labels_and_captions_render_cleanly_via_text_system() {
        let ts = test_ts(folo_ui::TextBackend::Native);
        let palette = ExportPalette::from_theme(&Theme::new(Mode::Dark));
        let base = RgbaImage::from_pixel(220, 120, image::Rgba([24, 32, 48, 255]));
        let mk = |name: &str| [sbox_rect(0, name, 0.91, [20., 35., 180., 100.])];
        let single = |name: &str, t: &Arc<TextSystem>| {
            decode(&render_annotated_single_png(&base, &mk(name), true, true, &palette, Some(t)).unwrap())
        };
        assert_ne!(single("café", &ts), single("caf?", &ts));
        assert_ne!(single("丸", &ts), single("?", &ts));

        let cb = cap("B · 丸-v2", "1 det · 3.0 ms");
        let cmp = |title: &str| {
            decode(
                &render_annotated_compare_png(
                    &base,
                    &cap(title, "1 det · 4.0 ms"),
                    &mk("café"),
                    &cb,
                    &mk("丸"),
                    true,
                    true,
                    &palette,
                    Some(&ts),
                )
                .unwrap(),
            )
        };
        assert_ne!(cmp("A · café-model"), cmp("A · caf?-model"));
        assert_eq!(single("traffic\nlight\r\n\u{2028}\u{2029}إشارة", &ts).dimensions(), (220, 120));
        assert!(
            decode(
                &render_annotated_compare_png(
                    &base,
                    &cap("A · model\nline2\u{2029}إشارة", "1 det\r\n· 2.0 ms"),
                    &mk("sign\nstop\u{2029}إشارة"),
                    &cap("B · model\rB\u{2028}C", "0 dets"),
                    &[],
                    true,
                    true,
                    &palette,
                    Some(&ts)
                )
                .unwrap()
            )
            .width()
                >= 480
        );

        #[cfg(any(not(windows), feature = "portable-text"))]
        assert_eq!(
            single("traffic\u{2029}إشارة\u{001E}end", &test_ts(folo_ui::TextBackend::Portable)).dimensions(),
            (220, 120)
        );
    }

    #[test]
    fn extreme_nan_degenerate_and_offscreen_boxes_never_panic_or_paint_orphaned_chips() {
        let palette = ExportPalette::from_theme(&Theme::new(Mode::Dark));
        let base = RgbaImage::from_pixel(120, 80, image::Rgba([20, 20, 20, 255]));
        let invisible = [
            sbox_rect(0, "nan", f32::NAN, [f32::NAN, 0., 50., 50.]),
            sbox_rect(0, "deg", 0.9, [50., 10., 50., 40.]),
            sbox_rect(0, "off", 0.9, [200., 10., 260., 40.]),
            sbox_rect(0, "huge-off", 0.9, [1e20, 0., 2e20, 50.]),
        ];
        assert_eq!(
            decode(&render_annotated_single_png(&base, &invisible, true, true, &palette, None).unwrap()),
            base
        );
        let huge = [sbox_rect(1, "huge", f32::NAN, [-1e20, -1e20, 1e20, 1e20])];
        assert!(
            decode(
                &render_annotated_compare_png(
                    &base,
                    &cap("A", "1 det"),
                    &huge,
                    &cap("B", "1 det"),
                    &huge,
                    true,
                    true,
                    &palette,
                    None
                )
                .unwrap()
            )
            .width()
                > 240
        );
    }
}
