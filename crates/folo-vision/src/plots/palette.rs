//! Colours of the plots: the light theme of the FOLO design system (`design/tokens.json`), on white.

/// An sRGB colour.
pub type Rgb = [u8; 3];

/// Plot background (`bg.panel`).
pub(super) const SURFACE: Rgb = [0xff, 0xff, 0xff];
/// Titles, the emphasised curve and the best-point ring (`text.primary`).
pub(super) const INK: Rgb = [0x0c, 0x0e, 0x12];
/// Subtitles, axis titles and reference lines (`text.secondary`).
pub(super) const INK_SOFT: Rgb = [0x48, 0x53, 0x62];
/// Tick labels (`chart.label`).
pub(super) const LABEL: Rgb = [0x5e, 0x69, 0x79];
/// Grid lines (`chart.grid` on white).
pub(super) const GRID: Rgb = [0xf1, 0xf1, 0xf1];
/// Axis lines (`chart.axis` on white).
pub(super) const AXIS: Rgb = [0xd8, 0xd8, 0xd9];
/// Thin lines behind an emphasised one (`chart.context`).
pub(super) const CONTEXT: Rgb = [0x80, 0x86, 0x8f];
/// The series colour of one measure (`chart.series[0]`).
pub(super) const SKY: Rgb = [0x0a, 0x8f, 0xd6];
/// The box loss everywhere FOLO draws a loss (`chart.series[1]`).
pub(super) const BOX_LOSS: Rgb = [0xad, 0x6c, 0x00];
/// The dfl loss (`chart.series[3]`).
pub(super) const DFL_LOSS: Rgb = [0x0b, 0x8a, 0x7b];
/// The cls loss (`chart.series[4]`).
pub(super) const CLS_LOSS: Rgb = [0x7c, 0x5c, 0xe6];
/// A right answer (`success.solid`). Always beside a word that says so.
pub(super) const SUCCESS: Rgb = [0x0f, 0x9b, 0x6b];
/// A wrong answer (`danger.solid`). Always beside a word that says so.
pub(super) const DANGER: Rgb = [0xe0, 0x38, 0x3e];
/// Text on a class colour (`classes.chip_text`).
pub(super) const CHIP_TEXT: Rgb = [0x0a, 0x0b, 0x0d];

/// `classes.palette`: class `i` has colour `i % 16` in every FOLO view.
const CLASSES: [Rgb; 16] = [
    [0x4c, 0xc9, 0xf0],
    [0xf7, 0x25, 0x85],
    [0xff, 0xb7, 0x03],
    [0x80, 0xed, 0x99],
    [0x9d, 0x7c, 0xff],
    [0xff, 0x7b, 0x39],
    [0x2e, 0xc4, 0xb6],
    [0xe4, 0x5c, 0xff],
    [0xf2, 0xf2, 0xf2],
    [0x5b, 0x8c, 0xff],
    [0xff, 0xd1, 0x66],
    [0xff, 0x5d, 0x8f],
    [0x3d, 0xdc, 0x97],
    [0xff, 0x4d, 0x4d],
    [0xa0, 0xc4, 0xff],
    [0xff, 0xad, 0xad],
];

/// Stops of the heatmap ramp, evenly spaced: one blue hue, each stop darker than the one before.
const HEAT: [Rgb; 7] = [
    [0xf1, 0xf8, 0xfd],
    [0xcd, 0xe7, 0xf7],
    [0x9a, 0xd0, 0xef],
    [0x55, 0xb0, 0xe2],
    [0x0a, 0x8f, 0xd6],
    [0x09, 0x63, 0x99],
    [0x07, 0x36, 0x57],
];

/// The fill colour of a class: boxes, tags and bars.
pub fn class_color(class: u32) -> Rgb {
    CLASSES[class as usize % CLASSES.len()]
}

/// The colour of a class for thin lines on white: the same hue, mixed with a third of black in OKLab.
pub(super) fn class_stroke(class: u32) -> Rgb {
    // Scaling OKLab by k scales linear light by k cubed.
    const LIGHT: f32 = 0.66 * 0.66 * 0.66;
    class_color(class).map(|v| from_linear(to_linear(v) * LIGHT))
}

crate::short_fns!(
    pub(super) fn heat(t: f32) -> Rgb => { let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) } * (HEAT.len() - 1) as f32; let i = (t as usize).min(HEAT.len() - 2); mix(HEAT[i], HEAT[i + 1], t - i as f32) } => "The heatmap colour for `t` in `0..=1` (clamped; NaN is 0).";
    fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb => over(a, b, (t * 255.0).round() as u8) => "The colour `t` of the way from `a` to `b`, with `t` in `0..=1`.";
    #[inline] pub(super) fn over(under: Rgb, top: Rgb, alpha: u8) -> Rgb => { let a = u32::from(alpha); std::array::from_fn(|k| ((u32::from(under[k]) * (255 - a) + u32::from(top[k]) * a + 127) / 255) as u8) } => "`top` over `under` with `alpha` from 0 (all `under`) to 255 (all `top`).";
    pub(super) fn ink_on(fill: Rgb) -> Rgb => if luminance(fill) > 0.179 { [0; 3] } else { [0xff; 3] } => "Black or white text, whichever has more contrast on `fill`: at least 4.5 to 1 on any colour, which the slightly\nlighter [`INK`] does not reach.";
    pub(super) fn luminance(c: Rgb) -> f32 => { let [r, g, b] = c.map(to_linear); 0.2126 * r + 0.7152 * g + 0.0722 * b } => "Relative luminance (WCAG 2).";
    fn to_linear(v: u8) -> f32 => { let v = f32::from(v) / 255.0; if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) } };
    fn from_linear(v: f32) -> u8 => { let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }; (s * 255.0).round() as u8 };
);
