// Adapted from GPUI (Apache-2.0): crates/gpui/src/scene.rs (BorderStyle, primitive field names)
//! The scene: one frame's display list, in painter's order, in device pixels (`ui/DESIGN.md`, Scene).
//! It is the seam between the window (which paints into it) and the renderer (`raster`).

use crate::{
    Background, Bounds, Corners, DevicePixels, Edges, Hsla, Pixels, Point, ScaledPixels, Size,
    image::RenderImage,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// A frame's primitives, drawn in order (each over every earlier one).
#[derive(Default, Debug, Clone)]
pub struct Scene {
    /// The primitives, in painter's order.
    pub primitives: Vec<Primitive>,
    /// Opacity groups (`opacity.rs`): factors faded into spans of `primitives`, changeable after paint.
    pub opacity_groups: Vec<crate::OpacityGroup>,
    pub(crate) group_spans: Vec<crate::opacity::GroupSpan>,
    pub(crate) group_base: Vec<Primitive>,
}

impl Scene {
    /// An empty scene.
    pub fn new() -> Self {
        Self::default()
    }
    /// Removes every primitive, keeping the capacity.
    pub fn clear(&mut self) {
        self.primitives.clear();
        self.opacity_groups.clear();
        self.group_spans.clear();
        self.group_base.clear();
    }
    /// Appends any primitive.
    pub fn push(&mut self, primitive: impl Into<Primitive>) {
        self.primitives.push(primitive.into());
    }
    /// How many primitives the scene holds.
    pub fn len(&self) -> usize {
        self.primitives.len()
    }
    /// Whether the scene is empty.
    pub fn is_empty(&self) -> bool {
        self.primitives.is_empty()
    }
}

macro_rules! define_scene_primitives {
    ($(
        $(#[$doc:meta])*
        $name:ident ($push:ident, $push_doc:literal) {
            $( $(#[$fdoc:meta])* $field:ident : $fty:ty ),* $(,)?
        }
    ),* $(,)?) => {
        /// One thing to draw. Every primitive carries its clip (the content mask, already intersected).
        #[derive(Debug, Clone)]
        pub enum Primitive {
            $( $(#[$doc])* $name($name), )*
        }

        impl Primitive {
            /// The primitive's bounds.
            pub fn bounds(&self) -> &Bounds<ScaledPixels> {
                match self { $( Self::$name(p) => &p.bounds, )* }
            }
            /// The primitive's clip rectangle.
            pub fn clip(&self) -> &Bounds<ScaledPixels> {
                match self { $( Self::$name(p) => &p.clip, )* }
            }
        }

        impl Scene {
            $(
                #[doc = $push_doc]
                pub fn $push(&mut self, value: $name) { self.primitives.push(Primitive::$name(value)); }
            )*
        }

        $(
            $(#[$doc])*
            #[derive(Debug, Clone)]
            pub struct $name {
                /// Primitive bounds in device pixels.
                pub bounds: Bounds<ScaledPixels>,
                /// Clip rectangle in device pixels.
                pub clip: Bounds<ScaledPixels>,
                $( $(#[$fdoc])* pub $field: $fty, )*
            }
        )*
    };
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// What a monochrome sprite's mask is: a glyph is drawn 1:1; an SVG is sampled linearly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpriteKind {
    /// A text glyph.
    Glyph,
    /// An SVG icon.
    Svg,
}

define_scene_primitives! {
    /// A filled, bordered, rounded rectangle (GPUI's `Quad`).
    Quad(push_quad, "Appends a quad.") {
        /// Fill (solid, gradient or pattern).
        background: Background,
        /// Border colour.
        border_color: Hsla,
        /// Corner radii.
        corner_radii: Corners<ScaledPixels>,
        /// Border widths.
        border_widths: Edges<ScaledPixels>,
        /// Solid or dashed.
        border_style: BorderStyle,
    },
    /// A blurred box shadow (GPUI's `Shadow`).
    Shadow(push_shadow, "Appends a shadow.") {
        /// Corner radii.
        corner_radii: Corners<ScaledPixels>,
        /// Shadow colour.
        color: Hsla,
        /// Blur radius.
        blur_radius: ScaledPixels,
    },
    /// An alpha mask tinted with `color` (glyphs, SVG icons).
    MonoSprite(push_mono_sprite, "Appends a monochrome sprite (a glyph or an SVG).") {
        /// Tint colour.
        color: Hsla,
        /// Coverage mask.
        mask: Arc<AlphaMask>,
        /// Glyph or SVG.
        kind: SpriteKind,
    },
    /// A colour mask (emoji).
    ColorSprite(push_color_sprite, "Appends a colour sprite (an emoji).") {
        /// Colour mask pixels.
        mask: Arc<ColorMask>,
        /// Opacity multiplied into every pixel.
        opacity: f32,
    },
    /// A decoded image drawn into `bounds` (GPUI's `PolychromeSprite`).
    Image(push_image, "Appends an image.") {
        /// Corner radii for rounding.
        corner_radii: Corners<ScaledPixels>,
        /// Decoded image.
        image: Arc<RenderImage>,
        /// Frame index.
        frame: usize,
        /// Draw in grayscale.
        grayscale: bool,
        /// Opacity multiplied into every pixel.
        opacity: f32,
    },
    /// A filled or stroked path.
    Path(push_path, "Appends a path.") {
        /// Path geometry.
        path: Arc<PathData>,
        /// Fill/stroke paint.
        paint: Background,
    },
    /// A straight or wavy underline (or strikethrough).
    Underline(push_underline, "Appends an underline.") {
        /// Line colour.
        color: Hsla,
        /// Line thickness.
        thickness: ScaledPixels,
        /// Wavy (spell-check) line rather than straight.
        wavy: bool,
    },
}

macro_rules! define_mask {
    ($(#[$doc:meta])* $name:ident, $bpp:expr, $new_doc:literal) => {
        $(#[$doc])*
        #[derive(Debug)]
        pub struct $name {
            /// Process-unique id (tile hashes and caches use it, never the bytes).
            pub id: u64,
            /// Mask size in device pixels.
            pub size: Size<DevicePixels>,
            /// Pixel bytes, rows top-down.
            pub data: Box<[u8]>,
        }
        impl $name {
            #[doc = $new_doc]
            pub fn new(size: Size<DevicePixels>, data: impl Into<Box<[u8]>>) -> Self {
                let data = data.into();
                debug_assert_eq!(data.len(), size.width.0.max(0) as usize * size.height.0.max(0) as usize * $bpp);
                Self { id: next_id(), size, data }
            }
        }
    };
}

define_mask!(
    /// A coverage mask: one byte of alpha per device pixel, rows top-down.
    AlphaMask,
    1,
    "Wraps `data` (`width * height` bytes) with a new id."
);
define_mask!(
    /// A colour mask: four bytes per device pixel, BGRA premultiplied, rows top-down.
    ColorMask,
    4,
    "Wraps `data` (`width * height * 4` bytes, BGRA premultiplied) with a new id."
);

/// A path's immutable geometry in device pixels: lyon triangles, or contours filled/stroked.
#[derive(Debug)]
pub struct PathData {
    /// Process-unique id.
    pub id: u64,
    pub(crate) contours: Vec<Contour>,
    pub(crate) kind: PathKind,
    pub(crate) tessellation: OnceLock<Tessellation>,
    /// A closed polygon and the scale factor, for a tessellation that is made when first needed.
    pub(crate) outline: Option<(Vec<Point<Pixels>>, f32)>,
    pub(crate) geometry_hash: OnceLock<u64>,
}

/// A path's triangles in device pixels.
#[derive(Debug, Default)]
pub(crate) struct Tessellation {
    /// Three points per triangle.
    pub triangles: Vec<Point<ScaledPixels>>,
    /// The triangles' bounding box, for a path that went into the scene before they were made. lyon merges points that
    /// almost touch, so only the triangles tell. `None`: the scene's bounds are already exact.
    pub bounds: Option<Bounds<ScaledPixels>>,
}

impl PathData {
    /// Wraps contour geometry with a new id.
    pub fn new(contours: Vec<Contour>, kind: PathKind) -> Self {
        Self {
            id: next_id(),
            contours,
            kind,
            tessellation: OnceLock::new(),
            outline: None,
            geometry_hash: OnceLock::new(),
        }
    }
    /// Wraps triangles (three points each) with a new id.
    pub fn from_triangles(triangles: Vec<Point<ScaledPixels>>) -> Self {
        debug_assert_eq!(triangles.len() % 3, 0);
        let tessellation = Tessellation { triangles, bounds: None }.into();
        Self { tessellation, ..Self::new(Vec::new(), PathKind::Triangles) }
    }
    /// The filled polygon through `outline`, with a new id. The first call of [`Self::triangles`] tessellates it.
    pub(crate) fn from_outline(outline: Vec<Point<Pixels>>, scale_factor: f32) -> Self {
        Self { outline: Some((outline, scale_factor)), ..Self::new(Vec::new(), PathKind::Triangles) }
    }
    /// The contours (empty for `PathKind::Triangles`).
    pub fn contours(&self) -> &[Contour] {
        &self.contours
    }
    /// How this path is filled, stroked, or tessellated.
    pub fn kind(&self) -> &PathKind {
        &self.kind
    }
    /// The triangles (three points per triangle) when `kind` is `PathKind::Triangles`.
    pub fn triangles(&self) -> &[Point<ScaledPixels>] {
        &self.tessellation().triangles
    }
    pub(crate) fn tessellation(&self) -> &Tessellation {
        self.tessellation.get_or_init(|| {
            let Some((outline, scale_factor)) = &self.outline else { return Tessellation::default() };
            crate::path_builder::tessellate_outline(outline, *scale_factor)
        })
    }
    pub(crate) fn geometry_hash(&self) -> u64 {
        *self.geometry_hash.get_or_init(|| crate::raster::path::compute_geometry_hash(self))
    }
}

/// One contour: points in device pixels, and whether it closes back to its first point.
#[derive(Debug, Clone, Default)]
pub struct Contour {
    /// Points in order.
    pub points: Vec<Point<ScaledPixels>>,
    /// Closed (last point joins the first).
    pub closed: bool,
}

/// How a path is painted.
#[derive(Debug, Clone, PartialEq)]
pub enum PathKind {
    /// Filled with a rule.
    Fill(FillRule),
    /// Stroked with a style.
    Stroke(StrokeStyle),
    /// Union of `PathData::triangles` (4x MSAA, top-left rule, 1/256 px vertex snap).
    Triangles,
}

/// Which points are inside a filled path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum FillRule {
    /// Non-zero winding.
    #[default]
    NonZero,
    /// Even-odd.
    EvenOdd,
}

crate::struct_defaults! {
/// How a path is stroked (lyon's `StrokeOptions` as GPUI's `PathBuilder` uses them).
#[derive(Debug, Clone, PartialEq)]
pub struct StrokeStyle {
    /// Line width in device pixels.
    pub width: ScaledPixels = ScaledPixels(1.),
    /// Cap at open ends.
    pub cap: LineCap,
    /// Join between segments.
    pub join: LineJoin,
    /// Miter limit (lyon's default 4).
    pub miter_limit: f32 = 4.,
    /// Alternating on/off dash lengths in device pixels (`None`: solid).
    pub dash: Option<Vec<ScaledPixels>>,
}
}

/// The shape at the open ends of a stroke.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum LineCap {
    /// Flat, at the end point.
    #[default]
    Butt,
    /// Flat, half a width past the end point.
    Square,
    /// A half circle.
    Round,
}

/// The shape where stroke segments meet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum LineJoin {
    /// Sharp corner, up to the miter limit.
    #[default]
    Miter,
    /// Cut corner.
    Bevel,
    /// Rounded corner.
    Round,
}

/// Contrast / gamma correction applied to glyph masks at blend time (`apply == false`: plain alpha).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphBlend {
    /// GPUI's gamma ratios (`get_gamma_correction_ratios`).
    pub gamma_ratios: [f32; 4],
    /// GPUI's grayscale enhanced contrast.
    pub grayscale_enhanced_contrast: f32,
    /// Whether to apply correction.
    pub apply: bool,
}

impl GlyphBlend {
    /// No correction (the fixed text backend).
    pub const IDENTITY: GlyphBlend =
        GlyphBlend { gamma_ratios: [0.; 4], grayscale_enhanced_contrast: 0., apply: false };
    /// No correction.
    pub const fn none() -> Self {
        Self::IDENTITY
    }
    /// GPUI's correction with these parameters.
    pub const fn new(gamma_ratios: [f32; 4], grayscale_enhanced_contrast: f32) -> Self {
        Self { gamma_ratios, grayscale_enhanced_contrast, apply: true }
    }
    /// Whether this applies no correction.
    pub fn is_identity(&self) -> bool {
        !self.apply
    }
}
impl Default for GlyphBlend {
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{point, size};

    #[test]
    fn ids_are_unique_and_clear_keeps_capacity() {
        let a = AlphaMask::new(size(DevicePixels(2), DevicePixels(1)), vec![0u8, 255]);
        let b = ColorMask::new(size(DevicePixels(1), DevicePixels(1)), vec![0u8; 4]);
        let c = PathData::new(
            vec![Contour { points: vec![point(ScaledPixels(0.), ScaledPixels(0.))], closed: true }],
            PathKind::Fill(FillRule::NonZero),
        );
        assert!(a.id != b.id && b.id != c.id && a.id != c.id);

        let mut scene = Scene::new();
        let r =
            Bounds::new(point(ScaledPixels(0.), ScaledPixels(0.)), size(ScaledPixels(4.), ScaledPixels(4.)));
        scene.push_underline(Underline {
            bounds: r,
            clip: r,
            color: crate::black(),
            thickness: ScaledPixels(1.),
            wavy: false,
        });
        assert_eq!((scene.len(), *scene.primitives[0].clip()), (1, r));
        let cap = scene.primitives.capacity();
        scene.clear();
        assert!(scene.is_empty() && scene.primitives.capacity() == cap);
        assert!(GlyphBlend::none().is_identity() && !GlyphBlend::new([1.; 4], 1.).is_identity());
    }
}
