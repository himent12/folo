// Adapted from GPUI (Apache-2.0): crates/gpui/src/color.rs, crates/gpui/src/style.rs (Fill)
//! Colours: `Rgba`, `Hsla`, `Background` (solid, linear gradient, slash pattern) and `Fill`.

use std::cmp::Ordering;
use std::fmt::{self, Display, Formatter};
use std::hash::{Hash, Hasher};

/// Convert an RGB hex color code number to a color type.
pub fn rgb(hex: u32) -> Rgba {
    let [_, r, g, b] = hex.to_be_bytes().map(|b| (b as f32) / 255.0);
    Rgba { r, g, b, a: 1.0 }
}

/// Convert an RGBA hex color code number to [`Rgba`].
pub fn rgba(hex: u32) -> Rgba {
    let [r, g, b, a] = hex.to_be_bytes().map(|b| (b as f32) / 255.0);
    Rgba { r, g, b, a }
}

/// Swap from RGBA with premultiplied alpha to BGRA.
pub fn swap_rgba_pa_to_bgra(color: &mut [u8]) {
    color.swap(0, 2);
    if color[3] > 0 {
        let a = color[3] as f32 / 255.;
        for c in &mut color[..3] {
            *c = (*c as f32 / a) as u8;
        }
    }
}

/// An RGBA color.
#[derive(PartialEq, Clone, Copy, Default)]
#[repr(C)]
pub struct Rgba {
    /// Red component (0.0..=1.0).
    pub r: f32,
    /// Green component (0.0..=1.0).
    pub g: f32,
    /// Blue component (0.0..=1.0).
    pub b: f32,
    /// Alpha component (0.0..=1.0).
    pub a: f32,
}

impl fmt::Debug for Rgba {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "rgba({:#010x})", u32::from(*self))
    }
}

impl Rgba {
    /// Create a new [`Rgba`] color by blending `other` on top of `self`.
    pub fn blend(&self, other: Rgba) -> Self {
        if other.a >= 1.0 {
            other
        } else if other.a <= 0.0 {
            *self
        } else {
            let inv = 1.0 - other.a;
            Rgba {
                r: self.r * inv + other.r * other.a,
                g: self.g * inv + other.g * other.a,
                b: self.b * inv + other.b * other.a,
                a: self.a,
            }
        }
    }
}

impl From<Rgba> for u32 {
    fn from(rgba: Rgba) -> Self {
        let [r, g, b, a] = [rgba.r, rgba.g, rgba.b, rgba.a].map(|c| (c * 255.0) as u32);
        (r << 24) | (g << 16) | (b << 8) | a
    }
}

impl From<Hsla> for Rgba {
    fn from(Hsla { h, s, l, a }: Hsla) -> Self {
        let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
        let x = c * (1.0 - ((h * 6.0) % 2.0 - 1.0).abs());
        let m = l - c / 2.0;
        let (cm, xm) = (c + m, x + m);
        let (r, g, b) = match (h * 6.0).floor() as i32 {
            0 | 6 => (cm, xm, m),
            1 => (xm, cm, m),
            2 => (m, cm, xm),
            3 => (m, xm, cm),
            4 => (xm, m, cm),
            _ => (cm, m, xm),
        };
        Rgba { r: r.clamp(0., 1.), g: g.clamp(0., 1.), b: b.clamp(0., 1.), a }
    }
}

/// An HSLA color.
#[derive(Default, Copy, Clone, Debug)]
#[repr(C)]
pub struct Hsla {
    /// Hue (0.0..=1.0).
    pub h: f32,
    /// Saturation (0.0..=1.0).
    pub s: f32,
    /// Lightness (0.0..=1.0).
    pub l: f32,
    /// Alpha (0.0..=1.0).
    pub a: f32,
}

impl Ord for Hsla {
    fn cmp(&self, other: &Self) -> Ordering {
        self.h
            .total_cmp(&other.h)
            .then_with(|| self.s.total_cmp(&other.s))
            .then_with(|| self.l.total_cmp(&other.l))
            .then_with(|| self.a.total_cmp(&other.a))
    }
}
impl PartialOrd for Hsla {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Hsla {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Hsla {}
impl Hash for Hsla {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for c in [self.h, self.s, self.l, self.a] {
            state.write_u32(c.to_bits());
        }
    }
}
impl Display for Hsla {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "hsla({:.2}, {:.2}%, {:.2}%, {:.2})", self.h * 360., self.s * 100., self.l * 100., self.a)
    }
}

/// Construct an [`Hsla`] object from plain values clamped to `[0, 1]`.
pub fn hsla(h: f32, s: f32, l: f32, a: f32) -> Hsla {
    Hsla { h: h.clamp(0., 1.), s: s.clamp(0., 1.), l: l.clamp(0., 1.), a: a.clamp(0., 1.) }
}

/// Opaque grey in [`Hsla`], values clamped to `[0, 1]`.
pub fn opaque_grey(lightness: f32, opacity: f32) -> Hsla {
    Hsla { h: 0., s: 0., l: lightness.clamp(0., 1.), a: opacity.clamp(0., 1.) }
}

macro_rules! const_colors {
    ($( $(#[$doc:meta])* $name:ident $( ($assoc:ident) )? => ($h:expr, $s:expr, $l:expr, $a:expr) ),* $(,)?) => {
        $(
            $(#[$doc])*
            pub const fn $name() -> Hsla { Hsla { h: $h, s: $s, l: $l, a: $a } }
        )*
        impl Hsla {
            $(
                $(
                    #[doc = concat!("The color ", stringify!($assoc), ".")]
                    pub const fn $assoc() -> Self { $name() }
                )?
            )*
        }
    };
}

const_colors! {
    /// Pure black in [`Hsla`].
    black (black) => (0., 0., 0., 1.),
    /// Transparent black in [`Hsla`].
    transparent_black (transparent_black) => (0., 0., 0., 0.),
    /// Transparent white in [`Hsla`].
    transparent_white => (0., 0., 1., 0.),
    /// Pure white in [`Hsla`].
    white (white) => (0., 0., 1., 1.),
    /// The color red in [`Hsla`].
    red (red) => (0., 1., 0.5, 1.),
    /// The color blue in [`Hsla`].
    blue (blue) => (0.6666667, 1., 0.5, 1.),
    /// The color green in [`Hsla`].
    green (green) => (0.33333334, 1., 0.25, 1.),
    /// The color yellow in [`Hsla`].
    yellow => (0.16666667, 1., 0.5, 1.),
}

impl Hsla {
    /// Converts this HSLA color to an RGBA color.
    pub fn to_rgb(self) -> Rgba {
        self.into()
    }
    /// Returns true if the HSLA color is fully transparent.
    pub fn is_transparent(&self) -> bool {
        self.a == 0.0
    }
    /// Returns true if the HSLA color is fully opaque.
    pub fn is_opaque(&self) -> bool {
        self.a == 1.0
    }
    /// Blends `other` on top of `self` based on `other`'s alpha value.
    pub fn blend(self, other: Hsla) -> Hsla {
        if other.a >= 1.0 {
            other
        } else if other.a <= 0.0 {
            self
        } else {
            Hsla::from(Rgba::from(self).blend(Rgba::from(other)))
        }
    }
    /// Returns a new HSLA color with no saturation.
    pub fn grayscale(&self) -> Self {
        Self { s: 0., ..*self }
    }
    /// Fade out the color by `factor` in `0.0..=1.0`.
    pub fn fade_out(&mut self, factor: f32) {
        self.a *= 1.0 - factor.clamp(0., 1.);
    }
    /// Multiplies the alpha value of the color by `factor`.
    pub fn opacity(&self, factor: f32) -> Self {
        Self { a: self.a * factor.clamp(0., 1.), ..*self }
    }
    /// Returns a new HSLA color with a new alpha value `a`.
    pub fn alpha(&self, a: f32) -> Self {
        Self { a: a.clamp(0., 1.), ..*self }
    }
}

impl From<Rgba> for Hsla {
    fn from(Rgba { r, g, b, a }: Rgba) -> Self {
        let (max, min) = (r.max(g.max(b)), r.min(g.min(b)));
        let (delta, l) = (max - min, (max + min) / 2.0);
        let s = if l == 0.0 || l == 1.0 {
            0.0
        } else if l < 0.5 {
            delta / (2.0 * l)
        } else {
            delta / (2.0 - 2.0 * l)
        };
        let h = if delta == 0.0 {
            0.0
        } else if max == r {
            ((g - b) / delta).rem_euclid(6.0) / 6.0
        } else if max == g {
            ((b - r) / delta + 2.0) / 6.0
        } else {
            ((r - g) / delta + 4.0) / 6.0
        };
        Hsla { h, s, l, a }
    }
}

/// The kind of a `Background`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub enum BackgroundTag {
    /// One colour.
    Solid = 0,
    /// A linear gradient between two stops.
    LinearGradient = 1,
    /// Diagonal stripes.
    PatternSlash = 2,
}

/// A color space for color interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub enum ColorSpace {
    /// The sRGB color space.
    #[default]
    Srgb = 0,
    /// The Oklab color space.
    Oklab = 1,
}

impl Display for ColorSpace {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ColorSpace::Srgb => "sRGB",
            ColorSpace::Oklab => "Oklab",
        })
    }
}

/// A background color, which can be either a solid color or a linear gradient.
#[derive(Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Background {
    /// Which kind of background this is.
    pub tag: BackgroundTag,
    /// The colour space gradients interpolate in.
    pub color_space: ColorSpace,
    /// The colour of a solid background (and of a pattern's stripes).
    pub solid: Hsla,
    /// A gradient's angle in degrees, or a pattern's stripe height.
    pub gradient_angle_or_pattern_height: f32,
    /// A gradient's two colour stops.
    pub colors: [LinearColorStop; 2],
}

impl fmt::Debug for Background {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self.tag {
            BackgroundTag::Solid => write!(f, "Solid({:?})", self.solid),
            BackgroundTag::LinearGradient => write!(
                f,
                "LinearGradient({}, {:?}, {:?})",
                self.gradient_angle_or_pattern_height, self.colors[0], self.colors[1]
            ),
            BackgroundTag::PatternSlash => {
                write!(f, "PatternSlash({:?}, {})", self.solid, self.gradient_angle_or_pattern_height)
            }
        }
    }
}

impl Eq for Background {}
impl Default for Background {
    fn default() -> Self {
        Self {
            tag: BackgroundTag::Solid,
            solid: Hsla::default(),
            color_space: ColorSpace::default(),
            gradient_angle_or_pattern_height: 0.0,
            colors: [LinearColorStop::default(); 2],
        }
    }
}

/// Creates a hash pattern background.
pub fn pattern_slash(color: Hsla, width: f32, interval: f32) -> Background {
    let height = (((width * 255.0) as u32 * 0xFFFF) + (interval * 255.0) as u32) as f32;
    Background {
        tag: BackgroundTag::PatternSlash,
        solid: color,
        gradient_angle_or_pattern_height: height,
        ..Default::default()
    }
}

/// Creates a solid background color.
pub fn solid_background(color: impl Into<Hsla>) -> Background {
    color.into().into()
}

/// Creates a LinearGradient background color.
pub fn linear_gradient(
    angle: f32,
    from: impl Into<LinearColorStop>,
    to: impl Into<LinearColorStop>,
) -> Background {
    Background {
        tag: BackgroundTag::LinearGradient,
        gradient_angle_or_pattern_height: angle,
        colors: [from.into(), to.into()],
        ..Default::default()
    }
}

/// A color stop in a linear gradient.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
pub struct LinearColorStop {
    /// The color of the color stop.
    pub color: Hsla,
    /// The percentage of the gradient, in `0.0..=1.0`.
    pub percentage: f32,
}

/// Creates a new linear color stop.
pub fn linear_color_stop(color: impl Into<Hsla>, percentage: f32) -> LinearColorStop {
    LinearColorStop { color: color.into(), percentage }
}

impl LinearColorStop {
    /// Returns a new color stop with its alpha multiplied by `factor`.
    pub fn opacity(&self, factor: f32) -> Self {
        Self { color: self.color.opacity(factor), ..*self }
    }
}

impl Background {
    /// Use specified color space for color interpolation.
    pub fn color_space(mut self, color_space: ColorSpace) -> Self {
        self.color_space = color_space;
        self
    }
    /// Returns a new background color with its alpha multiplied by `factor`.
    pub fn opacity(&self, factor: f32) -> Self {
        Self { solid: self.solid.opacity(factor), colors: self.colors.map(|c| c.opacity(factor)), ..*self }
    }
    /// Returns whether the background color is transparent.
    pub fn is_transparent(&self) -> bool {
        match self.tag {
            BackgroundTag::Solid | BackgroundTag::PatternSlash => self.solid.is_transparent(),
            BackgroundTag::LinearGradient => self.colors.iter().all(|c| c.color.is_transparent()),
        }
    }
}

impl From<Hsla> for Background {
    fn from(solid: Hsla) -> Self {
        Self { solid, ..Default::default() }
    }
}
impl From<Rgba> for Background {
    fn from(value: Rgba) -> Self {
        Hsla::from(value).into()
    }
}

/// The kinds of fill that can be applied to a shape.
#[derive(Clone, Debug, PartialEq)]
pub enum Fill {
    /// A solid color fill.
    Color(Background),
}

impl Fill {
    /// Unwrap this fill into a solid color, if it is one.
    pub fn color(&self) -> Option<Background> {
        let Fill::Color(color) = self;
        Some(*color)
    }
}
impl Default for Fill {
    fn default() -> Self {
        Self::Color(Background::default())
    }
}

macro_rules! impl_fill_from {
    ($($t:ty),+) => {$( impl From<$t> for Fill { fn from(v: $t) -> Self { Self::Color(v.into()) } } )+};
}
impl_fill_from!(Hsla, Rgba, Background);

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Rgba, [r, g, b, alpha]: [f32; 4]) {
        assert!([a.r - r, a.g - g, a.b - b, a.a - alpha].iter().all(|d| d.abs() < 1e-5), "{a:?}");
    }

    #[test]
    fn hsla_to_rgba_matches_gpui_formula() {
        for (c, want) in [
            (hsla(0., 1., 0.5, 1.), [1., 0., 0., 1.]),
            (hsla(2. / 3., 1., 0.5, 1.), [0., 0., 1., 1.]),
            (hsla(0.5, 0.5, 0.25, 0.8), [0.125, 0.375, 0.375, 0.8]),
            (hsla(0.1, 0.6, 0.7, 1.), [0.88, 0.736, 0.52, 1.]),
            (hsla(1., 1., 0.5, 1.), [1., 0., 0., 1.]),
            (black(), [0., 0., 0., 1.]),
            (white(), [1., 1., 1., 1.]),
        ] {
            close(c.to_rgb(), want);
        }
    }

    #[test]
    fn rgb_hex_and_back() {
        close(rgb(0x336699), [0.2, 0.4, 0.6, 1.]);
        close(rgba(0x33669980), [0.2, 0.4, 0.6, 128. / 255.]);
        close(Hsla::from(rgb(0x336699)).to_rgb(), [0.2, 0.4, 0.6, 1.]);
        assert!(transparent_black().is_transparent() && black().is_opaque() && black().opacity(0.5).a == 0.5);
    }
}
