//! The stress conditions of a benchmark (docs/BENCH.md, *Conditions*).
//!
//! A [`Condition`] is a deterministic change to an image that keeps its size, at severities 1 (barely visible) to
//! [`BENCH_SEVERITIES`](folo_api::BENCH_SEVERITIES) (severe, and a person can still do the job). [`apply`]
//! makes a variant from decoded pixels; [`render`] goes from an image file to the canonical JPEG of the
//! variant ([`encode_jpeg`], quality 95), the bytes every contestant is graded on, with the variant's true
//! boxes.
//!
//! **Resolution.** Everything measured in pixels (blur sizes, motion length, how much detail low resolution keeps)
//! is given for an image whose long side is 640 px and scales with the image's long side, so a severity means the
//! same on a 320 px thumbnail and on a 4K frame. The parameters are the `const` tables of this module;
//! [`markdown_table`] renders them for docs/BENCH.md, and a test keeps the two in step.
//!
//! **Determinism.** A variant is a function of the pixels, the condition, the severity and the seed alone: noise is
//! drawn per row from the seed, patches per box, and no value depends on the platform's libm or on the thread
//! count (see the `pixels` module). [`variant_seed`] derives the seed from the benchmark's seed, the image and the
//! variant, so every image and every variant has its own noise.
//!
//! Files: `catalog.rs` (each condition's id, name, group, description and the docs table), `transform.rs`
//! ([`apply`]: pixels and boxes), `encoding.rs` ([`variant_seed`], decoding, the canonical JPEG), `jpeg.rs` (its
//! encoder), `render.rs` ([`render`]) and `tests.rs`. This file: [`Condition`] and the parameter tables.

mod catalog;
mod encoding;
mod jpeg;
mod render;
mod transform;

pub use catalog::markdown_table;
pub use encoding::{decode, encode_jpeg, variant_seed};
pub use render::{Rendered, render};
pub use transform::{apply, moved_boxes};
pub(crate) use transform::{low_light, sensor_noise};

/// The JPEG quality of the canonical encoding of a variant ([`encode_jpeg`]).
pub const CANONICAL_QUALITY: u8 = 95;

/// The long side, in pixels, that the pixel sizes of the tables below are given for.
pub const REFERENCE_SIDE: f32 = 640.0;

// ---------------------------------------------------------------------------------------------------------------
// Parameters, per severity 1..=5
// ---------------------------------------------------------------------------------------------------------------

/// `low_light`: exposure gain in linear light.
pub(crate) const LOW_LIGHT_GAIN: [f32; 5] = [0.6, 0.4, 0.25, 0.15, 0.08];
/// `low_light`: noise level `n`; the noise is Gaussian in linear light with `σ = n · √(signal + 0.004)` (shot
/// noise plus a read-noise floor).
pub(crate) const LOW_LIGHT_NOISE: [f32; 5] = [0.02, 0.03, 0.04, 0.05, 0.06];
/// `overexposure`: exposure gain in linear light, clipped at white.
const OVEREXPOSURE_GAIN: [f32; 5] = [1.3, 1.6, 2.0, 2.5, 3.2];
/// `low_contrast`: the share of each value's deviation from the image's mean grey that is kept.
const LOW_CONTRAST_KEEP: [f32; 5] = [0.75, 0.58, 0.45, 0.34, 0.25];
/// `defocus`: Gaussian σ in px at 640.
const DEFOCUS_SIGMA: [f32; 5] = [1.0, 2.0, 3.0, 4.5, 6.0];
/// `motion_blur`: length of the linear blur in px at 640.
const MOTION_LENGTH: [f32; 5] = [4.0, 8.0, 13.0, 19.0, 26.0];
/// `sensor_noise`: Gaussian σ per pixel and channel, in 8-bit levels.
pub(crate) const SENSOR_NOISE_SIGMA: [f32; 5] = [5.0, 12.0, 22.0, 34.0, 50.0];
/// `haze`: transmission, the share of the scene's own light that reaches the camera.
const HAZE_TRANSMISSION: [f32; 5] = [0.82, 0.66, 0.52, 0.4, 0.3];
/// `haze`: Gaussian σ of the scattering blur in px at 640.
const HAZE_SIGMA: [f32; 5] = [0.4, 0.8, 1.2, 1.6, 2.0];
/// `haze`: the airlight the scene is blended toward (8-bit sRGB, a cool white).
const HAZE_AIRLIGHT: [f32; 3] = [222.0, 228.0, 234.0];
/// `color_cast`: the share of red kept, in linear light.
const CAST_RED: [f32; 5] = [0.8, 0.6, 0.45, 0.33, 0.22];
/// `color_cast`: green keeps `1 − CAST_GREEN_SHARE · (1 − red kept)` (water absorbs green a little too).
const CAST_GREEN_SHARE: f32 = 0.25;
/// `color_cast`: the scene is mixed toward this blue-green (linear light) by `CAST_TINT_SHARE · (1 − red kept)`.
const CAST_TINT: [f32; 3] = [0.0, 0.16, 0.2];
/// See [`CAST_TINT`].
const CAST_TINT_SHARE: f32 = 0.3;
/// `jpeg`: the quality of the re-encoding.
const JPEG_QUALITY: [u8; 5] = [40, 20, 12, 8, 5];
/// `low_resolution`: downscale factor at 640 (the image keeps the detail of a `640 / factor` px long side).
const LOW_RESOLUTION_FACTOR: [f32; 5] = [1.5, 2.0, 3.0, 4.0, 6.0];
/// `distance`: the scale of the scene on the canvas.
const DISTANCE_SCALE: [f32; 5] = [0.8, 0.65, 0.5, 0.375, 0.25];
/// `occlusion`: the share of each box's area covered.
const OCCLUSION_AREA: [f32; 5] = [0.1, 0.2, 0.3, 0.4, 0.5];

/// Streams of a variant's seed (so the motion direction and the patches do not reuse the rows' noise).
const MOTION_STREAM: u64 = 0x4D07_10B1;
const OCCLUSION_STREAM: u64 = 0x0CC1_0510;

// ---------------------------------------------------------------------------------------------------------------
// The catalog
// ---------------------------------------------------------------------------------------------------------------

macro_rules! define_conditions {
    ($($var:ident => ($id:literal, $name:literal, $grp:ident, $short:literal, $desc:literal)),* $(,)?) => {
        /// A stress condition. [`Condition::ALL`] lists them in display order; [`Condition::id`] is the stable id a plan
        /// names.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum Condition { $(#[doc = $short] $var),* }
        impl Condition {
            /// Every condition, in display order.
            pub const ALL: [Condition; 12] = [$(Condition::$var),*];
            /// `(id, name, group, description)` for each condition in one place.
            pub(super) const fn meta(self) -> (&'static str, &'static str, folo_api::BenchConditionGroup, &'static str) {
                match self { $(Condition::$var => ($id, $name, folo_api::BenchConditionGroup::$grp, $desc)),* }
            }
        }
    };
}

define_conditions! {
    LowLight => ("low_light", "Low light", Light, "Darker, as a short exposure, with its noise.", "Darkens the scene as a short exposure does and adds the sensor noise that comes with it: dusk, indoors, night."),
    Overexposure => ("overexposure", "Overexposure", Light, "Brighter, highlights clipped.", "Brightens the scene as a long exposure does, clipping highlights to white: glare, a bright sky, a flash too close."),
    LowContrast => ("low_contrast", "Low contrast", Light, "Values pulled toward the mean grey.", "Pulls every pixel toward the image's mean grey: flat light, an overcast day, a washed-out screen."),
    Defocus => ("defocus", "Defocus", Blur, "Gaussian blur.", "Blurs the image as a lens out of focus does."),
    MotionBlur => ("motion_blur", "Motion blur", Blur, "Linear blur along a seeded direction.", "Smears the image along one direction, as a moving camera or subject does during the exposure."),
    SensorNoise => ("sensor_noise", "Sensor noise", Noise, "Gaussian noise per pixel and channel.", "Adds grain to every pixel and channel, as a small or hot sensor does."),
    Haze => ("haze", "Haze", Medium, "Blend toward a bright airlight, softened.", "Scatters light: blends the scene toward a bright veil and softens detail, as fog, smoke or murky water do."),
    ColorCast => ("color_cast", "Colour cast", Medium, "Red absorbed, a blue-green tint.", "Absorbs red and tints the scene blue-green, as water does with depth (or tinted light)."),
    Jpeg => ("jpeg", "JPEG compression", Digital, "A low-quality JPEG round trip.", "Re-encodes the image as a low-quality JPEG, with the blocks and smeared colour of strong compression."),
    LowResolution => ("low_resolution", "Low resolution", Digital, "Downscaled and scaled back up.", "Downscales the image and scales it back up, so fine detail is lost: a cheap camera, a digital zoom."),
    Distance => ("distance", "Distance", Geometry, "The scene shrunk onto a same-size canvas; boxes move with it.", "Shrinks the whole scene onto a canvas of the same size, so every object is smaller, as if seen from farther away; the true boxes move with it."),
    Occlusion => ("occlusion", "Occlusion", Geometry, "A flat patch over part of every box; boxes stay.", "Covers part of every object with a flat patch, as something in front of it would; the true boxes stay."),
}

#[cfg(test)]
mod tests;
