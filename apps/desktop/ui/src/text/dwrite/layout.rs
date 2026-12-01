// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/direct_write.rs,
// crates/gpui/src/platform/windows/color_text_raster.hlsl
//! DirectWrite line shaping (`IDWriteTextLayout` + `IDWriteTextRenderer`) and CPU glyph rasterization
//! (`CreateGlyphRunAnalysis`, `DWRITE_TEXTURE_ALIASED_1x1`, and COLR colour layer composition).

use super::{DirectWriteState, apply_contrast_and_gamma_correction, get_font_identifier_and_font_struct};
use crate::{
    Bounds, DevicePixels, FontRun, GlyphBlend, GlyphId, LineLayout, Pixels, RenderGlyphParams,
    SUBPIXEL_VARIANTS_X, SUBPIXEL_VARIANTS_Y, ShapedGlyph, ShapedRun, Size, point, px, size,
};
use anyhow::{Context as _, Result, bail};
use std::ffi::c_void;
use windows::Win32::Foundation::{E_NOTIMPL, RECT};
use windows::Win32::Graphics::DirectWrite::*;
use windows::core::{BOOL, HSTRING, IUnknown, Interface, Ref, implement};

pub(super) fn text_renderer(locale: &str) -> IDWriteTextRenderer {
    TextRenderer { locale: locale.to_owned() }.into()
}

fn vector2<T: Copy>(x: f32, y: f32) -> T {
    assert_eq!(std::mem::size_of::<T>(), 8, "Vector2 is two f32");
    // SAFETY: `T` is `windows_numerics::Vector2`, `#[repr(C)]` of two `f32`, size checked above.
    unsafe { std::mem::transmute_copy(&[x, y]) }
}

fn scale_transform(scale: f32) -> DWRITE_MATRIX {
    DWRITE_MATRIX { m11: scale, m12: 0.0, m21: 0.0, m22: scale, dx: 0.0, dy: 0.0 }
}

/// # Safety
/// The caller must keep `font_face`, `glyph_id`, `advance`, and `offset` alive for the lifetime of the run.
unsafe fn single_glyph_run(
    font_face: &IDWriteFontFace3,
    font_em_size: f32,
    glyph_id: &u16,
    advance: &f32,
    offset: &DWRITE_GLYPH_OFFSET,
) -> DWRITE_GLYPH_RUN {
    DWRITE_GLYPH_RUN {
        // SAFETY: borrowed copy of the face pointer, never released (`ManuallyDrop`).
        fontFace: unsafe { std::mem::transmute_copy(font_face) },
        fontEmSize: font_em_size,
        glyphCount: 1,
        glyphIndices: glyph_id,
        glyphAdvances: advance,
        glyphOffsets: offset,
        isSideways: BOOL(0),
        bidiLevel: 0,
    }
}

fn next_text_range(
    text: &str,
    utf8_offset: &mut usize,
    utf16_offset: &mut u32,
    len: usize,
) -> Result<DWRITE_TEXT_RANGE> {
    let slice = text.get(*utf8_offset..*utf8_offset + len).context("run outside the text")?;
    *utf8_offset += len;
    let utf16_len = slice.encode_utf16().count() as u32;
    let range = DWRITE_TEXT_RANGE { startPosition: *utf16_offset, length: utf16_len };
    *utf16_offset += utf16_len;
    Ok(range)
}

impl DirectWriteState {
    pub(super) fn layout_line(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> Result<LineLayout> {
        let Some(first_run) = font_runs.first() else {
            return Ok(LineLayout { font_size, ..Default::default() });
        };
        let text_renderer = self.text_renderer.clone();
        let text_wide: Vec<u16> = text.encode_utf16().collect();
        let (mut utf8_offset, mut utf16_offset) = (0usize, 0u32);
        let first_range = next_text_range(text, &mut utf8_offset, &mut utf16_offset, first_run.len)?;
        let font_info = &self.fonts[first_run.font_id.0];
        let collection = self.collection_of(font_info).context("the font's collection is gone")?;

        // SAFETY: plain DirectWrite calls on live objects; ranges stay within `text_wide`.
        let text_layout = unsafe {
            let format: IDWriteTextFormat1 = self
                .factory
                .CreateTextFormat(
                    &HSTRING::from(&font_info.font_family),
                    collection,
                    font_info.font_face.GetWeight(),
                    font_info.font_face.GetStyle(),
                    DWRITE_FONT_STRETCH_NORMAL,
                    font_size.0,
                    &HSTRING::from(&self.locale),
                )?
                .cast()?;
            if let Some(fallbacks) = &font_info.fallbacks {
                format.SetFontFallback(fallbacks)?;
            }
            let layout = self.factory.CreateTextLayout(&text_wide, &format, f32::INFINITY, f32::INFINITY)?;
            layout.SetTypography(&font_info.features, first_range)?;
            layout
        };

        let mut metrics = [DWRITE_LINE_METRICS::default(); 4];
        let mut line_count = 0u32;
        // SAFETY: `metrics` holds 4 lines; a single line of text has one.
        unsafe { text_layout.GetLineMetrics(Some(&mut metrics), &mut line_count)? };
        let (ascent, descent) = (px(metrics[0].baseline), px(metrics[0].height - metrics[0].baseline));

        for run in &font_runs[1..] {
            let font_info = &self.fonts[run.font_id.0];
            let range = next_text_range(text, &mut utf8_offset, &mut utf16_offset, run.len)?;
            let collection = self.collection_of(font_info).context("the font's collection is gone")?;
            // SAFETY: as above.
            unsafe {
                text_layout.SetFontCollection(collection, range)?;
                text_layout.SetFontFamilyName(&HSTRING::from(&font_info.font_family), range)?;
                text_layout.SetFontSize(font_size.0, range)?;
                text_layout.SetFontStyle(font_info.font_face.GetStyle(), range)?;
                text_layout.SetFontWeight(font_info.font_face.GetWeight(), range)?;
                text_layout.SetTypography(&font_info.features, range)?;
            }
        }

        let mut runs = Vec::new();
        let mut ctx = RendererContext {
            state: self,
            index_converter: StringIndexConverter::new(text),
            runs: &mut runs,
            width: 0.0,
        };
        // SAFETY: `ctx` outlives the synchronous `Draw`, which hands it back to `DrawGlyphRun` only.
        unsafe {
            text_layout.Draw(
                Some(&mut ctx as *mut RendererContext as *const c_void),
                &text_renderer,
                0.0,
                0.0,
            )?;
        }
        Ok(LineLayout { font_size, width: px(ctx.width), ascent, descent, runs, len: text.len() })
    }

    fn create_glyph_run_analysis(&self, params: &RenderGlyphParams) -> Result<IDWriteGlyphRunAnalysis> {
        let font = &self.fonts[params.font_id.0];
        let (glyph_id, advance, offset) = (params.glyph_id.0 as u16, 0.0f32, DWRITE_GLYPH_OFFSET::default());
        let transform = scale_transform(params.scale_factor);
        let bx = params.subpixel_variant.x as f32 / SUBPIXEL_VARIANTS_X as f32 / params.scale_factor;
        let by = params.subpixel_variant.y as f32 / SUBPIXEL_VARIANTS_Y as f32 / params.scale_factor;
        let (mut rendering_mode, mut grid_fit_mode) =
            (DWRITE_RENDERING_MODE1::default(), DWRITE_GRID_FIT_MODE::default());
        // SAFETY: out pointers and stack-local run arrays live for the duration of these synchronous calls.
        unsafe {
            let run = single_glyph_run(&font.font_face, params.font_size.0, &glyph_id, &advance, &offset);
            font.font_face.GetRecommendedRenderingMode(
                params.font_size.0,
                96.0,
                96.0,
                Some(&transform),
                false,
                DWRITE_OUTLINE_THRESHOLD_ANTIALIASED,
                DWRITE_MEASURING_MODE_NATURAL,
                None::<&IDWriteRenderingParams>,
                &mut rendering_mode,
                &mut grid_fit_mode,
            )?;
            let mode = match rendering_mode {
                DWRITE_RENDERING_MODE1_OUTLINE => DWRITE_RENDERING_MODE1_NATURAL_SYMMETRIC,
                m => m,
            };
            Ok(self.factory.CreateGlyphRunAnalysis(
                &run,
                Some(&transform),
                mode,
                DWRITE_MEASURING_MODE_NATURAL,
                grid_fit_mode,
                DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE,
                bx,
                by,
            )?)
        }
    }

    pub(super) fn raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        let analysis = self.create_glyph_run_analysis(params)?;
        // SAFETY: a live analysis.
        let b = unsafe { analysis.GetAlphaTextureBounds(DWRITE_TEXTURE_ALIASED_1x1)? };
        Ok(if b.right < b.left {
            Bounds::default()
        } else {
            Bounds {
                origin: point(b.left.into(), b.top.into()),
                size: size((b.right - b.left).into(), (b.bottom - b.top).into()),
            }
        })
    }

    pub(super) fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        bounds: Bounds<DevicePixels>,
        blend: &GlyphBlend,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        if bounds.size.width.0 <= 0 || bounds.size.height.0 <= 0 {
            bail!("glyph bounds are empty");
        }
        let data = if params.is_emoji {
            match self.rasterize_color(params, bounds, blend) {
                Ok(color) => color,
                Err(_) => self
                    .rasterize_monochrome(params, bounds)?
                    .into_iter()
                    .flat_map(|p| [0, 0, 0, p])
                    .collect(),
            }
        } else {
            self.rasterize_monochrome(params, bounds)?
        };
        Ok((bounds.size, data))
    }

    fn rasterize_monochrome(
        &self,
        params: &RenderGlyphParams,
        bounds: Bounds<DevicePixels>,
    ) -> Result<Vec<u8>> {
        let mut data = vec![0u8; bounds.size.width.0 as usize * bounds.size.height.0 as usize];
        let analysis = self.create_glyph_run_analysis(params)?;
        let rect = RECT {
            left: bounds.origin.x.0,
            top: bounds.origin.y.0,
            right: bounds.size.width.0 + bounds.origin.x.0,
            bottom: bounds.size.height.0 + bounds.origin.y.0,
        };
        // SAFETY: `data` holds exactly `rect`'s pixels, one byte each (aliased 1x1).
        unsafe { analysis.CreateAlphaTexture(DWRITE_TEXTURE_ALIASED_1x1, &rect, &mut data)? };
        Ok(data)
    }

    fn rasterize_color(
        &self,
        params: &RenderGlyphParams,
        bounds: Bounds<DevicePixels>,
        blend: &GlyphBlend,
    ) -> Result<Vec<u8>> {
        let (width, height) = (bounds.size.width.0 as usize, bounds.size.height.0 as usize);
        let shift = params.subpixel_variant.map(|v| v as f32 / SUBPIXEL_VARIANTS_X as f32);
        let (bx, by) = (shift.x / params.scale_factor, shift.y / params.scale_factor);
        let transform = scale_transform(params.scale_factor);
        let font = &self.fonts[params.font_id.0];
        let (glyph_id, advance) = (params.glyph_id.0 as u16, bounds.size.width.0 as f32);
        let offset = DWRITE_GLYPH_OFFSET {
            advanceOffset: -bounds.origin.x.0 as f32 / params.scale_factor,
            ascenderOffset: bounds.origin.y.0 as f32 / params.scale_factor,
        };

        // SAFETY: stack locals live through `TranslateColorGlyphRun`.
        let color_enum = unsafe {
            let run = single_glyph_run(&font.font_face, params.font_size.0, &glyph_id, &advance, &offset);
            self.factory.TranslateColorGlyphRun(
                vector2(bx, by),
                &run,
                None,
                DWRITE_GLYPH_IMAGE_FORMATS_COLR,
                DWRITE_MEASURING_MODE_NATURAL,
                Some(&transform),
                0,
            )?
        };

        let mut target = vec![0u8; width * height * 4];
        loop {
            // SAFETY: the enumerator's current run stays valid until `MoveNext`.
            let color_run = unsafe { &*color_enum.GetCurrentRun()? };
            if (color_run.glyphImageFormat & !DWRITE_GLYPH_IMAGE_FORMATS_TRUETYPE)
                == DWRITE_GLYPH_IMAGE_FORMATS_COLR
            {
                // SAFETY: the layer's glyph run is owned by the enumerator.
                let analysis = unsafe {
                    self.factory.CreateGlyphRunAnalysis(
                        &color_run.Base.glyphRun as *const _,
                        Some(&transform),
                        DWRITE_RENDERING_MODE1_NATURAL_SYMMETRIC,
                        DWRITE_MEASURING_MODE_NATURAL,
                        DWRITE_GRID_FIT_MODE_DEFAULT,
                        DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE,
                        bx,
                        by,
                    )?
                };
                // SAFETY: live analysis; `alpha` matches `cb`'s pixel count.
                let cb = unsafe { analysis.GetAlphaTextureBounds(DWRITE_TEXTURE_ALIASED_1x1)? };
                let (lw, lh) = (cb.right - cb.left, cb.bottom - cb.top);
                if lw > 0 && lh > 0 {
                    let mut alpha = vec![0u8; (lw * lh) as usize];
                    unsafe { analysis.CreateAlphaTexture(DWRITE_TEXTURE_ALIASED_1x1, &cb, &mut alpha)? };
                    let c = color_run.Base.runColor;
                    compose_layer(
                        &mut target,
                        width,
                        height,
                        (cb.left, cb.top, lw, lh),
                        &alpha,
                        [c.r, c.g, c.b, c.a],
                        blend,
                    );
                }
            }
            // SAFETY: live enumerator.
            if !unsafe { color_enum.MoveNext() }.map(|e| e.as_bool()).unwrap_or(false) {
                break;
            }
        }
        Ok(target)
    }
}

#[implement(IDWriteTextRenderer)]
struct TextRenderer {
    locale: String,
}

struct RendererContext<'t, 'a, 'b> {
    state: &'t mut DirectWriteState,
    index_converter: StringIndexConverter<'a>,
    runs: &'b mut Vec<ShapedRun>,
    width: f32,
}

#[allow(non_snake_case)]
impl IDWritePixelSnapping_Impl for TextRenderer_Impl {
    fn IsPixelSnappingDisabled(&self, _: *const c_void) -> windows::core::Result<BOOL> {
        Ok(BOOL(0))
    }
    fn GetCurrentTransform(
        &self,
        _: *const c_void,
        transform: *mut DWRITE_MATRIX,
    ) -> windows::core::Result<()> {
        // SAFETY: DirectWrite passes a valid out pointer.
        unsafe { *transform = scale_transform(1.0) };
        Ok(())
    }
    fn GetPixelsPerDip(&self, _: *const c_void) -> windows::core::Result<f32> {
        Ok(1.0)
    }
}

#[allow(non_snake_case)]
impl IDWriteTextRenderer_Impl for TextRenderer_Impl {
    fn DrawGlyphRun(
        &self,
        clientdrawingcontext: *const c_void,
        _: f32,
        _: f32,
        _: DWRITE_MEASURING_MODE,
        glyphrun: *const DWRITE_GLYPH_RUN,
        glyphrundescription: *const DWRITE_GLYPH_RUN_DESCRIPTION,
        _: Ref<IUnknown>,
    ) -> windows::core::Result<()> {
        if glyphrun.is_null() || glyphrundescription.is_null() || clientdrawingcontext.is_null() {
            return Ok(());
        }
        // SAFETY: DirectWrite passes valid non-null pointers for the duration of this call.
        let (glyphrun, desc) = unsafe { (&*glyphrun, &*glyphrundescription) };
        let glyph_count = glyphrun.glyphCount as usize;
        let Some(font_face) = glyphrun.fontFace.as_ref() else { return Ok(()) };
        if glyph_count == 0
            || glyphrun.glyphIndices.is_null()
            || glyphrun.glyphAdvances.is_null()
            || desc.clusterMap.is_null()
        {
            return Ok(());
        }
        // SAFETY: `clientdrawingcontext` is the live `RendererContext` passed to `Draw`.
        let ctx = unsafe { &mut *(clientdrawingcontext as *mut RendererContext) };
        let font_face: IDWriteFontFace3 = font_face.cast()?;
        let Some((id, font_struct, color_font)) =
            get_font_identifier_and_font_struct(&font_face, &self.locale)
        else {
            return Ok(());
        };
        let font_id = match ctx.state.font_id_by_identifier.get(&id) {
            Some(&fid) => fid,
            None => match ctx.state.select_font(&font_struct) {
                Ok(fid) => fid,
                Err(_) => return Ok(()),
            },
        };
        // SAFETY: DirectWrite's arrays hold `glyph_count` glyphs and `stringLength` cluster entries (non-null checked above).
        let (glyph_ids, glyph_advances, glyph_offsets, cluster_map) = unsafe {
            (
                std::slice::from_raw_parts(glyphrun.glyphIndices, glyph_count),
                std::slice::from_raw_parts(glyphrun.glyphAdvances, glyph_count),
                if glyphrun.glyphOffsets.is_null() {
                    &[]
                } else {
                    std::slice::from_raw_parts(glyphrun.glyphOffsets, glyph_count)
                },
                std::slice::from_raw_parts(desc.clusterMap, desc.stringLength as usize),
            )
        };
        let is_rtl = (glyphrun.bidiLevel & 1) != 0;
        let run_utf16_start = desc.textPosition as usize;
        let mut glyphs = Vec::with_capacity(glyph_count);
        for (cluster_utf16_offset, glyph_start, glyph_end) in
            visual_clusters(cluster_map, glyph_count, is_rtl)
        {
            ctx.index_converter.advance_to_utf16_ix(run_utf16_start + cluster_utf16_offset);
            let emit = |i: usize| {
                let gid = GlyphId(glyph_ids[i] as u32);
                let raw_off = glyph_offsets.get(i).map_or(0.0, |o| o.advanceOffset);
                let off = if is_rtl { -raw_off } else { raw_off };
                glyphs.push(ShapedGlyph {
                    id: gid,
                    position: point(px(ctx.width + off), px(0.0)),
                    index: ctx.index_converter.utf8_ix,
                    is_emoji: color_font && is_color_glyph(&font_face, gid, &ctx.state.factory),
                });
                ctx.width += glyph_advances[i];
            };
            if is_rtl {
                (glyph_start..glyph_end).rev().for_each(emit);
            } else {
                (glyph_start..glyph_end).for_each(emit);
            }
        }
        ctx.runs.push(ShapedRun { font_id, glyphs });
        Ok(())
    }

    fn DrawUnderline(
        &self,
        _: *const c_void,
        _: f32,
        _: f32,
        _: *const DWRITE_UNDERLINE,
        _: Ref<IUnknown>,
    ) -> windows::core::Result<()> {
        Err(windows::core::Error::new(E_NOTIMPL, "DrawUnderline unimplemented"))
    }
    fn DrawStrikethrough(
        &self,
        _: *const c_void,
        _: f32,
        _: f32,
        _: *const DWRITE_STRIKETHROUGH,
        _: Ref<IUnknown>,
    ) -> windows::core::Result<()> {
        Err(windows::core::Error::new(E_NOTIMPL, "DrawStrikethrough unimplemented"))
    }
    fn DrawInlineObject(
        &self,
        _: *const c_void,
        _: f32,
        _: f32,
        _: Ref<IDWriteInlineObject>,
        _: BOOL,
        _: BOOL,
        _: Ref<IUnknown>,
    ) -> windows::core::Result<()> {
        Err(windows::core::Error::new(E_NOTIMPL, "DrawInlineObject unimplemented"))
    }
}

struct ClusterAnalyzer<'t> {
    utf16_idx: usize,
    glyph_count: usize,
    cluster_map: &'t [u16],
}

impl Iterator for ClusterAnalyzer<'_> {
    type Item = (usize, usize);
    fn next(&mut self) -> Option<(usize, usize)> {
        if self.utf16_idx >= self.cluster_map.len() {
            return None;
        }
        let start = self.utf16_idx;
        let current = self.cluster_map[start] as usize;
        let mut end = start + 1;
        while end < self.cluster_map.len() && self.cluster_map[end] as usize == current {
            end += 1;
        }
        let next = self.cluster_map.get(end).map_or(self.glyph_count, |&g| g as usize);
        self.utf16_idx = end;
        Some((end - start, next.saturating_sub(current)))
    }
}

fn visual_clusters(cluster_map: &[u16], glyph_count: usize, is_rtl: bool) -> Vec<(usize, usize, usize)> {
    let (mut out, mut utf16_idx, mut glyph_idx) = (Vec::new(), 0, 0);
    for (utf16_len, count) in (ClusterAnalyzer { utf16_idx: 0, glyph_count, cluster_map }) {
        let end = (glyph_idx + count).min(glyph_count);
        out.push((utf16_idx, glyph_idx, end));
        utf16_idx += utf16_len;
        glyph_idx = end;
    }
    if is_rtl {
        out.reverse();
    }
    out
}

struct StringIndexConverter<'a> {
    text: &'a str,
    utf8_ix: usize,
    utf16_ix: usize,
}

impl<'a> StringIndexConverter<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, utf8_ix: 0, utf16_ix: 0 }
    }
    fn advance_to_utf16_ix(&mut self, target: usize) {
        if target < self.utf16_ix {
            (self.utf8_ix, self.utf16_ix) = (0, 0);
        }
        for (ix, c) in self.text[self.utf8_ix..].char_indices() {
            if self.utf16_ix >= target {
                self.utf8_ix += ix;
                return;
            }
            self.utf16_ix += c.len_utf16();
        }
        self.utf8_ix = self.text.len();
    }
}

fn is_color_glyph(font_face: &IDWriteFontFace3, glyph_id: GlyphId, factory: &IDWriteFactory5) -> bool {
    let (index, advance, offset) = (glyph_id.0 as u16, 0.0f32, DWRITE_GLYPH_OFFSET::default());
    // SAFETY: `font_face` and stack locals outlive the synchronous `TranslateColorGlyphRun` call.
    unsafe {
        let run = single_glyph_run(font_face, 14.0, &index, &advance, &offset);
        factory
            .TranslateColorGlyphRun(
                vector2(0.0, 0.0),
                &run,
                None,
                DWRITE_GLYPH_IMAGE_FORMATS_COLR
                    | DWRITE_GLYPH_IMAGE_FORMATS_SVG
                    | DWRITE_GLYPH_IMAGE_FORMATS_PNG
                    | DWRITE_GLYPH_IMAGE_FORMATS_JPEG
                    | DWRITE_GLYPH_IMAGE_FORMATS_PREMULTIPLIED_B8G8R8A8,
                DWRITE_MEASURING_MODE_NATURAL,
                None,
                0,
            )
            .is_ok()
    }
}

fn compose_layer(
    target: &mut [u8],
    width: usize,
    height: usize,
    (left, top, lw, lh): (i32, i32, i32, i32),
    layer_alpha: &[u8],
    [r, g, b, a]: [f32; 4],
    blend: &GlyphBlend,
) {
    let (x0, y0) = (left.max(0), top.max(0));
    let (x1, y1) = ((left + lw).min(width as i32), (top + lh).min(height as i32));
    for y in y0..y1 {
        let row = ((y - top) * lw) as usize;
        for x in x0..x1 {
            let sample = layer_alpha[row + (x - left) as usize] as f32 / 255.0;
            let corrected = apply_contrast_and_gamma_correction(
                sample,
                [r, g, b],
                blend.grayscale_enhanced_contrast,
                blend.gamma_ratios,
            );
            let alpha = corrected * a;
            let src = [b * alpha, g * alpha, r * alpha, alpha];
            let px = (y as usize * width + x as usize) * 4;
            for (ch, s) in target[px..px + 4].iter_mut().zip(src) {
                *ch = unorm8(s + (*ch as f32 / 255.0) * (1.0 - alpha));
            }
        }
    }
}

fn unorm8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Un-premultiplies BGRA pixels as GPUI did before atlas upload (`channel * 255 / a`, clamped, truncated).
pub fn unpremultiply_like_gpui(bgra: &mut [u8]) {
    for chunk in bgra.as_chunks_mut::<4>().0 {
        let a = chunk[3] as f32;
        if a > 0.0 {
            let inv_a = 255.0 / a;
            for ch in &mut chunk[..3] {
                *ch = (*ch as f32 * inv_a).clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clusters_utf16_layers_and_unpremultiply() {
        let analyze = |cluster_map: &[u16], glyph_count| {
            (ClusterAnalyzer { utf16_idx: 0, glyph_count, cluster_map }).collect::<Vec<_>>()
        };
        assert_eq!(analyze(&[0], 1), [(1, 1)]);
        assert_eq!(analyze(&[0, 1, 2], 3), [(1, 1), (1, 1), (1, 1)]);
        assert_eq!(analyze(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4], 5), [(11, 4), (5, 1)]);
        assert_eq!(analyze(&[0, 0, 0, 0, 0], 1), [(5, 1)]);

        let text = "a·é😀b";
        let mut conv = StringIndexConverter::new(text);
        let seen: Vec<_> = [0, 1, 2, 3, 5]
            .into_iter()
            .map(|t| {
                conv.advance_to_utf16_ix(t);
                conv.utf8_ix
            })
            .collect();
        assert_eq!(seen, [0, 1, 3, 5, 9]);
        for (target, want) in [(6, text.len()), (2, 3), (0, 0)] {
            conv.advance_to_utf16_ix(target);
            assert_eq!(conv.utf8_ix, want);
        }
        assert_eq!(visual_clusters(&[0, 1, 2], 3, true), vec![(2, 2, 3), (1, 1, 2), (0, 0, 1)]);
        assert_eq!(visual_clusters(&[0, 0, 2], 3, true), vec![(2, 2, 3), (0, 0, 2)]);
        assert_eq!(visual_clusters(&[0, 0], 1, true), vec![(0, 0, 1)]);

        let blend = GlyphBlend::new([0.; 4], 0.);
        let mut target = vec![0u8; 8];
        compose_layer(&mut target, 2, 1, (0, 0, 2, 1), &[255, 255], [1., 0., 0., 1.], &blend);
        assert_eq!(target, [0, 0, 255, 255, 0, 0, 255, 255]);
        compose_layer(&mut target, 2, 1, (1, 0, 2, 1), &[128, 128], [0., 0., 1., 1.], &blend);
        let a = 128.0f32 / 255.0;
        assert_eq!(
            (&target[..4], &target[4..]),
            (&[0, 0, 255, 255][..], &[unorm8(a), 0, unorm8(1. - a), 255][..])
        );

        let mut px = [64u8, 32, 0, 128, 10, 10, 10, 0];
        unpremultiply_like_gpui(&mut px);
        assert_eq!(px, [127, 63, 0, 128, 10, 10, 10, 0]);
    }
}
