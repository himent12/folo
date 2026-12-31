//! Maps over an image as pictures: blending for all of them, and [`PaintOptions`] and the colours of the classes for
//! class masks.

use folo_vision::semseg::ClassMask;
use serde::Deserialize;

use crate::detector::{ClassRef, resolve_classes};
use crate::runtime::with_len;

/// Default opacity of what is painted over an image.
pub(super) const OPACITY: f32 = 0.5;

/// Colours of the first classes: the class palette of `design/tokens.json`.
const PALETTE: [u32; 16] = [
    0x4cc9f0, 0xf72585, 0xffb703, 0x80ed99, 0x9d7cff, 0xff7b39, 0x2ec4b6, 0xe45cff, 0xf2f2f2, 0x5b8cff,
    0xffd166, 0xff5d8f, 0x3ddc97, 0xff4d4d, 0xa0c4ff, 0xffadad,
];

/// How [`super::SemSegmenter::colorize`] and [`super::SemSegmenter::overlay`] paint a mask. `None` stands for the
/// default. (JS: `FoloPaintOptions`; camelCase, unknown fields ignored.)
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PaintOptions {
    /// Strength of the colours, from 0 (invisible) to 1 (they hide the image). Default 0.5.
    pub opacity: Option<f32>,
    /// Colour of each class by id, as `#rrggbb` (default [`super::TaskInfo::colors`]).
    pub colors: Option<Vec<String>>,
    /// Paint only these classes, by id or name (`None` paints every class, an empty list none).
    pub classes: Option<Vec<ClassRef>>,
}

/// The colour of each value of a mask. `None` stays unpainted.
type Colors = [Option<[u8; 3]>; 256];

impl PaintOptions {
    /// The settings for a model with the classes `names`. Values that are no class, such as the 255 of unlabelled
    /// pixels, stay unpainted.
    fn resolve(&self, names: &[String]) -> Result<(Colors, f32), String> {
        let opacity = opacity(self.opacity, OPACITY)?;
        let own = self.colors.as_ref().map(|list| list.iter().map(|c| parse_color(c)).collect());
        let own: Option<Vec<_>> = own.transpose()?;
        if let Some(own) = own.as_ref().filter(|own| own.len() != names.len()) {
            return Err(format!(
                "colors: expected one for each of {} classes, got {}",
                names.len(),
                own.len()
            ));
        }
        let painted = resolve_classes(self.classes.as_deref(), names)?;
        let color = |class: usize| {
            let paint =
                class < names.len() && painted.as_ref().is_none_or(|ids| ids.contains(&(class as u32)));
            paint.then(|| own.as_ref().map_or_else(|| class_color(class), |own| own[class]))
        };
        Ok((std::array::from_fn(color), opacity))
    }

    /// RGBA pixels of `mask` in the colours of its classes, transparent where nothing is painted.
    pub(super) fn colorize(&self, mask: &ClassMask, names: &[String]) -> Result<Vec<u8>, String> {
        let (colors, opacity) = self.resolve(names)?;
        let table = colors.map(|color| rgba_pixel(color, opacity));
        layer(mask.data(), |class| table[usize::from(class)])
    }

    /// Blends the colours into `rgba`, rows of `width` pixels. Each pixel takes the class of the mask at its centre.
    pub(super) fn overlay(
        &self,
        mask: &ClassMask,
        names: &[String],
        rgba: &mut [u8],
        width: usize,
    ) -> Result<(), String> {
        let (colors, opacity) = self.resolve(names)?;
        if mask.data().is_empty() {
            return Err(format!("the mask is empty ({}x{})", mask.width(), mask.height()));
        }
        let table = colors.map(|color| Blend::new(color, opacity));
        blend(mask.data(), mask.width(), rgba, width, |class| table[usize::from(class)])
    }
}

/// An option `opacity`, or its default.
pub(super) fn opacity(given: Option<f32>, default: f32) -> Result<f32, String> {
    match given.unwrap_or(default) {
        v if (0.0..=1.0).contains(&v) => Ok(v),
        v => Err(format!("opacity must be in 0..=1, got {v}")),
    }
}

/// The RGBA pixel of a colour, or a transparent one.
pub(super) fn rgba_pixel(color: Option<[u8; 3]>, opacity: f32) -> [u8; 4] {
    color.map_or([0; 4], |[r, g, b]| [r, g, b, (opacity * 255.0).round() as u8])
}

/// A picture of a map, where `of` gives the pixel of each value.
pub(super) fn layer<T: Copy>(map: &[T], of: impl Fn(T) -> [u8; 4]) -> Result<Vec<u8>, String> {
    let mut out = rgba_of(map.len())?;
    for (pixel, &value) in out.as_chunks_mut().0.iter_mut().zip(map) {
        *pixel = of(value);
    }
    Ok(out)
}

/// What blending does to a pixel, in 256ths: `(pixel * keep + add) >> 8` rounds and fits 16 bits.
#[derive(Clone, Copy)]
pub(super) struct Blend {
    keep: u16,
    add: [u16; 3],
}

impl Blend {
    /// Blends in `color`, or leaves the pixel as it is.
    pub(super) fn new(color: Option<[u8; 3]>, opacity: f32) -> Self {
        let share = (opacity * 256.0).round() as u16;
        color.map_or(Blend { keep: 256, add: [128; 3] }, |rgb| Blend {
            keep: 256 - share,
            add: rgb.map(|v| u16::from(v) * share + 128),
        })
    }
}

/// Blends a map with rows of `columns` values, at least one, into `rgba`, which has rows of `width` pixels. Each pixel
/// takes the value at its centre. Keeps the alpha.
pub(super) fn blend<T: Copy>(
    map: &[T],
    columns: usize,
    rgba: &mut [u8],
    width: usize,
    of: impl Fn(T) -> Blend,
) -> Result<(), String> {
    let mut nearest = Vec::new();
    nearest.try_reserve_exact(width).map_err(|_| format!("cannot allocate {width} columns"))?;
    nearest.extend((0..width).map(|x| nearest_cell(x, width, columns)));
    let (rows, height) = (map.len() / columns, rgba.len() / (4 * width));
    for (y, pixels) in rgba.chunks_exact_mut(4 * width).enumerate() {
        let values = &map[nearest_cell(y, height, rows) * columns..][..columns];
        for (pixel, &x) in pixels.as_chunks_mut::<4>().0.iter_mut().zip(&nearest) {
            let Blend { keep, add } = of(values[x]);
            for (v, add) in pixel.iter_mut().zip(add) {
                *v = ((u16::from(*v) * keep + add) >> 8) as u8;
            }
        }
    }
    Ok(())
}

/// Transparent RGBA pixels. Too many are an `Err`, not a trap: a mask that fits into the 4 GiB of wasm32 can have a
/// picture that does not.
fn rgba_of(pixels: usize) -> Result<Vec<u8>, String> {
    let len = pixels.checked_mul(4).ok_or_else(|| format!("cannot allocate {pixels} RGBA pixels"))?;
    with_len(Vec::new(), len)
}

/// The cell, of `cells` along an axis, that the centre of pixel `i` of `pixels` lies in.
fn nearest_cell(i: usize, pixels: usize, cells: usize) -> usize {
    ((2 * i as u64 + 1) * cells as u64 / (2 * pixels as u64)) as usize
}

/// The default colour of a class. Those of the 256 classes that a mask can hold all differ.
fn class_color(class: usize) -> [u8; 3] {
    if let Some(&color) = PALETTE.get(class) {
        return rgb(color);
    }
    // Golden-ratio steps around the colour wheel keep the hues of following classes apart, in turns of bright, dark and
    // pale colours.
    let i = class - PALETTE.len();
    let hue = (i as f32 * 0.618_034).fract() * 6.0;
    let (saturation, value) = [(0.8, 0.95), (0.9, 0.6), (0.45, 1.0)][i % 3];
    [5.0, 3.0, 1.0].map(|offset: f32| {
        let k = (offset + hue) % 6.0;
        let v = value - value * saturation * k.min(4.0 - k).clamp(0.0, 1.0);
        (v * 255.0).round() as u8
    })
}

/// The default colours of `n` classes as `#rrggbb`.
pub(super) fn css_colors(n: usize) -> Vec<String> {
    let css = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    (0..n).map(|class| css(class_color(class))).collect()
}

fn parse_color(text: &str) -> Result<[u8; 3], String> {
    let digits = text.strip_prefix('#').filter(|d| d.len() == 6 && d.bytes().all(|b| b.is_ascii_hexdigit()));
    let value = digits.and_then(|d| u32::from_str_radix(d, 16).ok());
    value.map(rgb).ok_or_else(|| format!("colors: expected \"#rrggbb\", got {text:?}"))
}

/// The channels of `0xrrggbb`.
fn rgb(value: u32) -> [u8; 3] {
    let [_, channels @ ..] = value.to_be_bytes();
    channels
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn classes_have_the_colours_of_the_design_tokens_and_then_their_own() {
        let tokens: serde_json::Value =
            serde_json::from_str(include_str!("../../../../design/tokens.json")).unwrap();
        let palette = |v: &serde_json::Value| -> Option<Vec<String>> {
            v.get("palette")?.as_array()?.iter().map(|c| Some(c.as_str()?.to_lowercase())).collect()
        };
        let found: Vec<_> = tokens.as_object().unwrap().values().filter_map(palette).collect();
        assert_eq!(found, [css_colors(PALETTE.len())]);

        let all = css_colors(256);
        assert_eq!(all.iter().collect::<BTreeSet<_>>().len(), 256, "{all:?}");
        for (class, css) in all.iter().enumerate() {
            assert_eq!(parse_color(css), Ok(class_color(class)));
        }
        // The first hues after the palette: red, 222 and 85 degrees.
        assert_eq!(all[16..19], ["#f23030", "#0f3799", "#cfff8c"]);
        for bad in ["", "red", "#fff", "4cc9f0", "#4cc9f", "#4cc9f0ff", "#+cc9f0", "#4cc9é"] {
            assert_eq!(parse_color(bad), Err(format!("colors: expected \"#rrggbb\", got {bad:?}")));
        }
    }

    #[test]
    fn blending_rounds_within_one_step() {
        let names = vec![String::new(); 256];
        for opacity in [0.0, 0.003, 0.25, 0.5, 0.7, 0.999, 1.0] {
            let gray: Vec<_> = (0..=255u8).map(|v| format!("#{v:02x}{v:02x}{v:02x}")).collect();
            let opts = PaintOptions { opacity: Some(opacity), colors: Some(gray), classes: None };
            // Column = value of the pixel, row = value of the colour.
            let mask = ClassMask::from_raw(1, 256, (0..=255).collect()).unwrap();
            let mut rgba: Vec<u8> = (0..256).flat_map(|_| 0..=255).flat_map(|v| [v, v, v, v]).collect();
            opts.overlay(&mask, &names, &mut rgba, 256).unwrap();
            for (i, &[r, g, b, a]) in rgba.as_chunks().0.iter().enumerate() {
                let (pixel, color) = ((i % 256) as f32, (i / 256) as f32);
                let want = pixel + (color - pixel) * opacity;
                assert!((f32::from(r) - want).abs() <= 1.0, "{pixel} {color} {opacity}: {r}, not {want}");
                assert_eq!((g, b, a), (r, r, pixel as u8), "{opacity}");
                assert!((opacity != 0.0 && opacity != 1.0) || f32::from(r) == want, "{pixel} {color}");
            }
        }
    }

    #[test]
    fn a_pixel_takes_the_cell_at_its_centre() {
        let cells = |pixels, cells| (0..pixels).map(|i| nearest_cell(i, pixels, cells)).collect::<Vec<_>>();
        assert_eq!(cells(6, 3), [0, 0, 1, 1, 2, 2]);
        assert_eq!(cells(5, 2), [0, 0, 1, 1, 1]);
        assert_eq!(cells(2, 6), [1, 4]);
        assert_eq!(cells(1, 1), [0]);
        // Beyond 32 bits, which `usize` has on wasm.
        assert_eq!(nearest_cell(99_999, 100_000, 90_000), 89_999);
    }

    #[test]
    fn a_picture_that_cannot_exist_is_an_error() {
        assert_eq!(rgba_of(2), Ok(vec![0; 8]));
        // One byte over the limit of an allocation, like the 32768 x 16384 pixels of a 512 MiB mask on wasm32.
        let pixels = isize::MAX as usize / 4 + 1;
        assert_eq!(rgba_of(pixels), Err(format!("cannot allocate {} bytes", pixels * 4)));
        assert_eq!(rgba_of(usize::MAX), Err(format!("cannot allocate {} RGBA pixels", usize::MAX)));
    }
}
