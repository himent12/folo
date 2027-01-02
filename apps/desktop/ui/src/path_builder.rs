// Adapted from GPUI (Apache-2.0): crates/gpui/src/path_builder.rs
//! `PathBuilder`: GPUI's SVG-style path builder tessellated by lyon into logical-pixel triangles.

use crate::*;
use std::fmt::Debug;
use std::sync::Arc;

crate::struct_defaults! {
/// How a stroked path is drawn (lyon's `StrokeOptions` defaults).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrokeOptions {
    /// Line width in logical pixels.
    pub line_width: f32 = 1.,
    /// Cap at open ends.
    pub line_cap: LineCap,
    /// Join between segments.
    pub line_join: LineJoin,
    /// Miter limit (beyond it a miter join is beveled).
    pub miter_limit: f32 = 4.,
    /// Maximum distance between a curve and its flattened polyline.
    pub tolerance: f32 = 0.1,
}
}

impl StrokeOptions {
    crate::impl_fns! {
        /// These options with `width`.
        pub fn with_line_width(mut self, width: f32) -> Self => { self.line_width = width; self };
    }
}

crate::struct_defaults! {
/// How a filled path is drawn (lyon's `FillOptions` defaults: even-odd).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FillOptions {
    /// Which points are inside.
    pub fill_rule: FillRule = FillRule::EvenOdd,
    /// Maximum distance between a curve and its flattened polyline.
    pub tolerance: f32 = 0.1,
}
}

/// Whether a [`PathBuilder`] strokes or fills.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathStyle {
    /// Stroked.
    Stroke(StrokeOptions),
    /// Filled.
    Fill(FillOptions),
}

/// A built path (GPUI's `Path<Pixels>`): lyon's triangles and their vertex bounding box.
#[derive(Clone, Debug)]
pub struct BuiltPath<P: Clone + Debug + Default + PartialEq = Pixels> {
    /// Three points per triangle (shared across cache hits).
    pub triangles: Arc<[Point<P>]>,
    /// Vertices' bounding box.
    pub bounds: Bounds<P>,
    /// Key hash of the [`crate::path_cache`] entry this path came from (verified via `Arc::ptr_eq`).
    pub(crate) cache_hash: Option<u64>,
}

impl<P: Clone + Debug + Default + PartialEq> BuiltPath<P> {
    crate::impl_fns! {
        /// Wraps pre-tessellated triangles (three points per triangle) and their bounding box.
        pub fn new(triangles: impl Into<Arc<[Point<P>]>>, bounds: Bounds<P>) -> Self => Self { triangles: triangles.into(), bounds, cache_hash: None };
    }
}

impl<P: Clone + Debug + Default + PartialEq> PartialEq for BuiltPath<P> {
    crate::impl_fns! { fn eq(&self, other: &Self) -> bool => self.triangles == other.triangles && self.bounds == other.bounds; }
}

impl BuiltPath<Pixels> {
    crate::impl_fns! {
        /// This path in device pixels.
        pub fn scale(&self, factor: f32) -> BuiltPath<ScaledPixels> => BuiltPath { triangles: self.triangles.iter().map(|p| p.scale(factor)).collect(), bounds: self.bounds.scale(factor), cache_hash: None };
    }
}

impl BuiltPath<ScaledPixels> {
    crate::impl_fns! {
        /// The scene's geometry for this path (a new id).
        pub fn to_path_data(&self) -> PathData => PathData::from_triangles(self.triangles.to_vec());
    }
}

crate::impl_fns! {
    /// Pushes a path scaled to device pixels, faded by element opacity, and clipped by the content mask.
    pub fn paint_path(scene: &mut Scene, cx: &StylePaint, path: &BuiltPath<Pixels>, color: impl Into<Background>) => push_path(scene, cx, path.bounds, color.into(), || crate::path_cache::scaled_path_data(path, cx.scale_factor));
}

fn push_path(
    scene: &mut Scene,
    cx: &StylePaint,
    bounds: Bounds<Pixels>,
    color: Background,
    path: impl FnOnce() -> Arc<PathData>,
) {
    let bounds = bounds.scale(cx.scale_factor);
    let clip = cx.content_mask.scale(cx.scale_factor).bounds;
    if !bounds.intersect(&clip).is_empty() {
        scene.push_path(crate::scene::Path { bounds, clip, path: path(), paint: color.opacity(cx.opacity) });
    }
}

/// Fills the area between `curve` and the horizontal line at `bottom`. It paints what a [`PathBuilder::fill`] of that
/// outline paints. A chart's curve takes longer to tessellate than the rest of the chart takes to paint, so the renderer
/// does it, on its own threads, and only when it has no mask for the area yet. A curve with a point that is not finite
/// paints nothing.
pub fn paint_area(
    scene: &mut Scene,
    cx: &StylePaint,
    curve: &[Point<Pixels>],
    bottom: Pixels,
    color: impl Into<Background>,
) {
    let [first, .., last] = curve else { return };
    // lyon takes finite points only.
    if !(bottom.0.is_finite() && curve.iter().all(|p| p.x.0.is_finite() && p.y.0.is_finite())) {
        return;
    }
    let mut outline = Vec::with_capacity(curve.len() + 2);
    outline.push(point(first.x, bottom));
    outline.extend_from_slice(curve);
    outline.push(point(last.x, bottom));
    let (mut min, mut max) = (outline[0], outline[0]);
    for p in curve {
        min = point(min.x.min(p.x), min.y.min(p.y));
        max = point(max.x.max(p.x), max.y.max(p.y));
    }
    // The triangles never leave the points' bounding box, but they can end before it. The renderer takes their own
    // bounds once it has them. These only have to hold them, a pixel wider so that no rounding cuts anything off.
    let bounds = Bounds::from_corners(min, max).dilate(px(1.));
    push_path(scene, cx, bounds, color.into(), || Arc::new(PathData::from_outline(outline, cx.scale_factor)));
}

/// The filled polygon through `outline` in device pixels. Empty if lyon cannot tessellate it.
pub(crate) fn tessellate_outline(outline: &[Point<Pixels>], scale_factor: f32) -> Tessellation {
    let mut b = PathBuilder::fill();
    b.add_polygon(outline, true);
    let Ok(path) = b.build_uncached() else { return Tessellation::default() };
    Tessellation {
        triangles: path.triangles.iter().map(|p| p.scale(scale_factor)).collect(),
        bounds: (!path.triangles.is_empty()).then_some(path.bounds.scale(scale_factor)),
    }
}

#[derive(Clone, Copy, Debug)]
enum Segment {
    Line(Point<Pixels>),
    Quadratic { ctrl: Point<Pixels>, to: Point<Pixels> },
    Cubic { ctrl1: Point<Pixels>, ctrl2: Point<Pixels>, to: Point<Pixels> },
}

#[derive(Clone, Debug)]
struct SubPath {
    start: Point<Pixels>,
    segments: Vec<Segment>,
    closed: bool,
}

/// Affine transform `x' = a x + c y + e`, `y' = b x + d y + f` (lyon's `Transform` layout).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Affine([f32; 6]);

impl Affine {
    fn then(self, Affine([na, nb, nc, nd, ne, nf]): Affine) -> Affine {
        let [a, b, c, d, e, f] = self.0;
        Affine([
            a * na + b * nc,
            a * nb + b * nd,
            c * na + d * nc,
            c * nb + d * nd,
            e * na + f * nc + ne,
            e * nb + f * nd + nf,
        ])
    }
}

crate::struct_defaults! {
/// Builds a filled or stroked [`BuiltPath`] (GPUI's `PathBuilder`).
#[derive(Clone, Debug)]
pub struct PathBuilder {
    subpaths: Vec<SubPath>,
    in_subpath: bool,
    current: Point<Pixels>,
    first: Point<Pixels>,
    transform: Option<Affine>,
    /// Fill or stroke, and their options.
    pub style: PathStyle = PathStyle::Fill(FillOptions::default()),
    dash_array: Option<Vec<Pixels>>,
}
}

impl PathBuilder {
    crate::impl_fns! {
        /// A builder for a stroke `width` wide.
        pub fn stroke(width: Pixels) -> Self => Self { style: PathStyle::Stroke(StrokeOptions::default().with_line_width(width.into())), ..Self::default() };
        /// A builder for a fill.
        pub fn fill() -> Self => Self::default();
        /// Sets fill or stroke and their options.
        pub fn with_style(self, style: PathStyle) -> Self => Self { style, ..self };
        /// A straight line from the current point to `to`.
        pub fn line_to(&mut self, to: Point<Pixels>) => self.push(Segment::Line(to), to);
        /// A quadratic curve to `to` with control point `ctrl`.
        pub fn curve_to(&mut self, to: Point<Pixels>, ctrl: Point<Pixels>) => self.push(Segment::Quadratic { ctrl, to }, to);
        /// A cubic Bézier to `to` with control points `control_a` and `control_b`.
        pub fn cubic_bezier_to(&mut self, to: Point<Pixels>, control_a: Point<Pixels>, control_b: Point<Pixels>) => self.push(Segment::Cubic { ctrl1: control_a, ctrl2: control_b, to }, to);
        fn then_transform(&mut self, next: Affine) => self.transform = Some(self.transform.map_or(next, |t| t.then(next)));
        /// Translates the whole path by `to` (after any transform set so far).
        pub fn translate(&mut self, to: Point<Pixels>) => self.then_transform(Affine([1., 0., 0., 1., to.x.into(), to.y.into()]));
        /// Scales the whole path by `scale` (after any transform set so far).
        pub fn scale(&mut self, scale: f32) => self.then_transform(Affine([scale, 0., 0., scale, 0., 0.]));
        /// Rotates the whole path by `angle` degrees (after any transform set so far).
        pub fn rotate(&mut self, angle: f32) => { let (sin, cos) = angle.to_radians().sin_cos(); self.then_transform(Affine([cos, sin, -sin, cos, 0., 0.])); };
        /// Builds the path (transform, dash, tessellate), reusing recent results via [`crate::path_cache`].
        pub fn build(self) -> anyhow::Result<BuiltPath<Pixels>> => crate::path_cache::cached(|k| self.write_key(k), || self.build_uncached());
    }
    /// Sets alternating on/off dash lengths (an odd list is repeated once, as SVG does).
    pub fn dash_array(mut self, dash_array: &[Pixels]) -> Self {
        let mut array = dash_array.to_vec();
        if dash_array.len() % 2 == 1 {
            array.extend_from_slice(dash_array);
        }
        self.dash_array = Some(array);
        self
    }

    /// Starts a new contour at `to` (ending the current one, open).
    pub fn move_to(&mut self, to: Point<Pixels>) {
        self.subpaths.push(SubPath { start: to, segments: Vec::new(), closed: false });
        self.in_subpath = true;
        self.current = to;
        self.first = to;
    }

    fn push(&mut self, segment: Segment, to: Point<Pixels>) {
        if !self.in_subpath {
            self.move_to(self.current);
        }
        if let Some(subpath) = self.subpaths.last_mut() {
            subpath.segments.push(segment);
        }
        self.current = to;
    }

    /// Adds a polygon as its own contour.
    pub fn add_polygon(&mut self, points: &[Point<Pixels>], closed: bool) {
        let Some((&first, rest)) = points.split_first() else {
            return;
        };
        self.move_to(first);
        for &p in rest {
            self.line_to(p);
        }
        if closed {
            self.close();
        } else {
            self.in_subpath = false;
        }
    }

    /// Closes the current contour; the current point returns to its start.
    pub fn close(&mut self) {
        if self.in_subpath {
            if let Some(subpath) = self.subpaths.last_mut() {
                subpath.closed = true;
            }
            self.in_subpath = false;
            self.current = self.first;
        }
    }

    /// Encodes all inputs of [`Self::build`] as `u32` words (floats by bits) for exact cache matching.
    fn write_key(&self, k: &mut Vec<u32>) {
        let seg_words = |seg: &Segment| match seg {
            Segment::Line(_) => 3,
            Segment::Quadratic { .. } => 5,
            Segment::Cubic { .. } => 7,
        };
        let len = match self.style {
            PathStyle::Stroke(_) => 6,
            PathStyle::Fill(_) => 3,
        } + if self.transform.is_some() { 7 } else { 1 }
            + self.dash_array.as_ref().map_or(1, |d| 2 + d.len())
            + self
                .subpaths
                .iter()
                .map(|s| 5 + s.segments.iter().map(seg_words).sum::<usize>())
                .sum::<usize>();
        k.clear();
        if k.capacity() < len {
            let cap = crate::path_cache::MAX_SCRATCH_WORDS;
            if len <= cap && k.capacity().saturating_mul(2) > cap {
                k.reserve_exact(len);
            } else {
                k.reserve(len);
            }
        }
        match self.style {
            PathStyle::Stroke(o) => k.extend([
                0,
                o.line_width.to_bits(),
                o.line_cap as u32,
                o.line_join as u32,
                o.miter_limit.to_bits(),
                o.tolerance.to_bits(),
            ]),
            PathStyle::Fill(o) => k.extend([1, o.fill_rule as u32, o.tolerance.to_bits()]),
        }
        match self.transform {
            Some(Affine(t)) => {
                k.push(1);
                k.extend(t.map(f32::to_bits));
            }
            None => k.push(0),
        }
        match &self.dash_array {
            Some(d) => {
                k.extend([1, d.len() as u32]);
                k.extend(d.iter().map(|v| f32::from(*v).to_bits()));
            }
            None => k.push(0),
        }
        let push_pts = |k: &mut Vec<u32>, tag: u32, pts: &[Point<Pixels>]| {
            k.push(tag);
            for p in pts {
                k.extend([p.x.0.to_bits(), p.y.0.to_bits()]);
            }
        };
        for s in &self.subpaths {
            k.extend([
                2,
                u32::from(s.closed),
                s.segments.len() as u32,
                s.start.x.0.to_bits(),
                s.start.y.0.to_bits(),
            ]);
            for &seg in &s.segments {
                match seg {
                    Segment::Line(to) => push_pts(k, 0, &[to]),
                    Segment::Quadratic { ctrl, to } => push_pts(k, 1, &[ctrl, to]),
                    Segment::Cubic { ctrl1, ctrl2, to } => push_pts(k, 2, &[ctrl1, ctrl2, to]),
                }
            }
        }
        debug_assert_eq!(k.len(), len);
    }

    /// [`PathBuilder::build`] without the cache: always tessellates.
    pub(crate) fn build_uncached(&self) -> anyhow::Result<BuiltPath<Pixels>> {
        let mut b = lyon::path::Path::svg_builder();
        let lp = |p: Point<Pixels>| lyon::math::point(p.x.into(), p.y.into());
        for s in &self.subpaths {
            b.move_to(lp(s.start));
            for &seg in &s.segments {
                let _ = match seg {
                    Segment::Line(to) => b.line_to(lp(to)),
                    Segment::Quadratic { ctrl, to } => b.quadratic_bezier_to(lp(ctrl), lp(to)),
                    Segment::Cubic { ctrl1, ctrl2, to } => b.cubic_bezier_to(lp(ctrl1), lp(ctrl2), lp(to)),
                };
            }
            if s.closed {
                b.close();
            }
        }
        let path = match self.transform {
            Some(Affine([a, b2, c, d, e, f])) => {
                b.build().transformed(&lyon::math::Transform::new(a, b2, c, d, e, f))
            }
            None => b.build(),
        };
        match self.style {
            PathStyle::Stroke(options) => tessellate_stroke(self.dash_array.as_deref(), &path, &options),
            PathStyle::Fill(options) => tessellate_fill(&path, &options),
        }
    }
}

fn tessellate_fill(path: &lyon::path::Path, options: &FillOptions) -> anyhow::Result<BuiltPath<Pixels>> {
    use lyon::tessellation as lt;
    let rule = match options.fill_rule {
        FillRule::NonZero => lt::FillRule::NonZero,
        FillRule::EvenOdd => lt::FillRule::EvenOdd,
    };
    let opts = lt::FillOptions::default().with_fill_rule(rule).with_tolerance(options.tolerance);
    let mut buf: lt::VertexBuffers<lyon::math::Point, u16> = lt::VertexBuffers::new();
    lt::FillTessellator::new()
        .tessellate_path(
            path,
            &opts,
            &mut lt::BuffersBuilder::new(&mut buf, |v: lt::FillVertex| v.position()),
        )
        .map_err(|e| anyhow::anyhow!("fill tessellation: {e:?}"))?;
    Ok(built_path(buf))
}

fn tessellate_stroke(
    dash_array: Option<&[Pixels]>,
    path: &lyon::path::Path,
    options: &StrokeOptions,
) -> anyhow::Result<BuiltPath<Pixels>> {
    use lyon::algorithms::measure::{PathMeasurements, SampleType};
    use lyon::tessellation as lt;
    let dashed;
    let path = if let Some(dash_array) = dash_array {
        if dash_array.iter().any(|d| !d.0.is_finite() || d.0 < 0.) {
            anyhow::bail!("dash lengths must be finite and not negative: {dash_array:?}");
        }
        let measurements = PathMeasurements::from_path(path, 0.01);
        let mut sampler = measurements.create_sampler(path, SampleType::Normalized);
        let total = sampler.length();
        anyhow::ensure!(!total.is_infinite(), "dashing a path of infinite length");
        let mut builder = lyon::path::Path::builder();
        let (mut pos, mut idx, mut period_start) = (0., 0, 0.);
        while pos < total && !dash_array.is_empty() {
            let next_pos = (pos + dash_array[idx % dash_array.len()].0).min(total);
            if idx % 2 == 0 {
                sampler.split_range(pos / total..next_pos / total, &mut builder);
            }
            pos = next_pos;
            idx += 1;
            if idx % dash_array.len() == 0 {
                if pos == period_start {
                    break;
                }
                period_start = pos;
            }
        }
        dashed = builder.build();
        &dashed
    } else {
        path
    };
    let cap = match options.line_cap {
        LineCap::Butt => lt::LineCap::Butt,
        LineCap::Square => lt::LineCap::Square,
        LineCap::Round => lt::LineCap::Round,
    };
    let join = match options.line_join {
        LineJoin::Miter => lt::LineJoin::Miter,
        LineJoin::Bevel => lt::LineJoin::Bevel,
        LineJoin::Round => lt::LineJoin::Round,
    };
    let opts = lt::StrokeOptions::default()
        .with_line_width(options.line_width)
        .with_line_cap(cap)
        .with_line_join(join)
        .with_miter_limit(options.miter_limit.max(lt::StrokeOptions::MINIMUM_MITER_LIMIT))
        .with_tolerance(options.tolerance);
    let mut buf: lt::VertexBuffers<lyon::math::Point, u16> = lt::VertexBuffers::new();
    lt::StrokeTessellator::new()
        .tessellate_path(
            path,
            &opts,
            &mut lt::BuffersBuilder::new(&mut buf, |v: lt::StrokeVertex| v.position()),
        )
        .map_err(|e| anyhow::anyhow!("stroke tessellation: {e:?}"))?;
    Ok(built_path(buf))
}

fn built_path(buf: lyon::tessellation::VertexBuffers<lyon::math::Point, u16>) -> BuiltPath<Pixels> {
    let Some(first) = buf.vertices.first() else {
        return BuiltPath { triangles: Arc::from([]), bounds: Bounds::default(), cache_hash: None };
    };
    let (mut min, mut max) = ((first.x, first.y), (first.x, first.y));
    let mut triangles = Vec::with_capacity(buf.indices.len());
    for tri in buf.indices.as_chunks::<3>().0 {
        for &v in tri {
            let p = buf.vertices[v as usize];
            min = (min.0.min(p.x), min.1.min(p.y));
            max = (max.0.max(p.x), max.1.max(p.y));
            triangles.push(point(px(p.x), px(p.y)));
        }
    }
    let bounds = Bounds::from_corners(point(px(min.0), px(min.1)), point(px(max.0), px(max.1)));
    BuiltPath { triangles: Arc::from(triangles), bounds, cache_hash: None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::Renderer;

    type Curve = Vec<(f32, f32)>;

    crate::impl_fns! {
        fn curve_of(curve: &[(f32, f32)]) -> Vec<Point<Pixels>> => curve.iter().map(|&(x, y)| point(px(x), px(y))).collect();
        fn path_in(scene: &Scene) -> Option<&scene::Path> => scene.primitives.iter().find_map(|p| if let Primitive::Path(p) = p { Some(p) } else { None });
    }

    /// A backdrop, and on it the area under `curve` or the same outline as a filled path.
    fn scene(
        area: bool,
        backdrop: u32,
        curve: &[Point<Pixels>],
        bottom: f32,
        scale: f32,
        angle: f32,
    ) -> Scene {
        let window = Bounds::from_corners(point(px(0.), px(0.)), point(px(330.), px(240.)));
        let cx = StylePaint {
            rem_size: px(16.),
            scale_factor: scale,
            opacity: 0.9,
            content_mask: ContentMask { bounds: window },
        };
        let mut scene = Scene::new();
        let clear = crate::transparent_black();
        crate::paint_quad(
            &mut scene,
            &cx,
            window,
            Corners::default(),
            crate::rgb(backdrop).into(),
            Edges::default(),
            clear,
            BorderStyle::default(),
        );
        let color =
            linear_gradient(angle, linear_color_stop(crate::red(), 0.), linear_color_stop(crate::blue(), 1.));
        if area {
            paint_area(&mut scene, &cx, curve, px(bottom), color);
        } else if let [first, .., last] = curve {
            let mut b = PathBuilder::fill();
            b.move_to(point(first.x, px(bottom)));
            curve.iter().for_each(|&p| b.line_to(p));
            b.line_to(point(last.x, px(bottom)));
            b.close();
            paint_path(&mut scene, &cx, &b.build().unwrap(), color);
        }
        scene
    }

    /// Curves of every shape a chart draws, and the ones that lyon does not tessellate up to the outermost points.
    fn curves() -> Vec<(Curve, f32)> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u32 << 24) as f32
        };
        let mut curves = vec![
            // An almost level start, and a thin spike down at the start (both found in review).
            (vec![(0., 200.), (100., 199.999), (200., 200.), (300., 0.)], 200.),
            (vec![(40.3, 31.043015), (40.30798, 219.12239), (103.795425, 219.99997)], 220.),
            // Flat along the bottom at one end, all of it, below it, going back, and straight up.
            (vec![(1., 220.), (50., 220.), (90., 10.)], 220.),
            (vec![(1., 10.), (50., 220.), (90., 220.)], 220.),
            (vec![(1., 220.), (50., 220.)], 220.),
            (vec![(1., 10.), (50., 235.), (90., 30.)], 220.),
            (vec![(1., 10.), (90., 40.), (50., 30.)], 220.),
            (vec![(1., 90.), (50., 90.), (50., 5.), (50., 90.), (90., 95.)], 220.),
            (vec![(1., 1.)], 220.),
            (vec![], 220.),
            // Outside the window.
            (vec![(2000., 10.), (2001., 30.)], 220.),
        ];
        for i in 0..150 {
            let (n, kind) = ([2, 3, 30, 300][i % 4], i / 4 % 6);
            let curve = (0..n).map(|k| {
                let f = k as f32 / (n - 1) as f32;
                let y = match kind {
                    0 => random(),
                    1 => (-3. * f).exp() * (0.8 + 0.2 * random()),
                    2 => 1. - (-3. * f).exp(),
                    3 => 0.4,
                    // Touches the bottom, and hovers just above it.
                    4 => (f * 9.).fract() * (k % 3 != 2) as u8 as f32,
                    _ => {
                        if k % 5 == 3 {
                            random()
                        } else {
                            random() * 1e-5
                        }
                    }
                };
                // Most points are a pixel or more apart, some almost touch.
                let near = if kind == 5 && k % 4 == 1 { 0.99 * 280. / (n - 1) as f32 } else { 0. };
                (10.3 + i as f32 * 0.13 + 280. * f - near, 20. + 200. * (1. - y))
            });
            curves.push((curve.collect(), 220.));
        }
        curves
    }

    /// An area has the pixels of the same filled path, also when its mask was kept from an earlier frame.
    #[test]
    fn areas_equal_filled_paths() {
        let (mut hashes, mut shorter) = (std::collections::HashSet::new(), 0);
        for (curve, bottom) in curves() {
            let curve = curve_of(&curve);
            for (scale, angle) in [(1., 90.), (1.5, 180.)] {
                let (w, h) = ((330. * scale) as u32, (240. * scale) as u32);
                let mut renderers = [Renderer::with_threads(1), Renderer::with_threads(1)];
                let mut frames = [Framebuffer::new(w, h), Framebuffer::new(w, h)];
                for (n, backdrop) in [0xffffff, 0x204060].into_iter().enumerate() {
                    let scenes =
                        [true, false].map(|area| scene(area, backdrop, &curve, bottom, scale, angle));
                    let area = path_in(&scenes[0]);
                    assert!(
                        area.is_none_or(|p| p.path.tessellation.get().is_none()),
                        "tessellated too early"
                    );
                    for ((r, scene), frame) in renderers.iter_mut().zip(&scenes).zip(&mut frames) {
                        r.render(scene, GlyphBlend::none(), frame);
                    }
                    assert!(frames[0] == frames[1], "frame {n}, scale {scale}, angle {angle}: {curve:?}");
                    let (Some(area), Some(path)) = (area, path_in(&scenes[1])) else { continue };
                    if n == 1 {
                        assert!(area.path.tessellation.get().is_none(), "the kept mask was not used");
                        continue;
                    }
                    let made = area.path.tessellation();
                    assert!(made.triangles == path.path.triangles() && made.bounds == Some(path.bounds));
                    assert!(hashes.insert(area.path.geometry_hash()), "each geometry has its own hash");
                    let points = curve.iter().fold(px(bottom), |top, p| top.min(p.y));
                    let left = curve[0].x.scale(scale);
                    shorter += (path.bounds.origin != point(left, points.scale(scale))) as usize;
                }
            }
        }
        assert!(shorter >= 4, "the two curves from review end before their outermost points");
    }

    #[test]
    fn an_area_with_a_broken_point_is_not_painted() {
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for curve in [[(1., 10.), (5., v)], [(1., 10.), (v, 5.)], [(v, 10.), (5., 5.)]] {
                assert!(path_in(&scene(true, 0, &curve_of(&curve), 220., 1., 90.)).is_none());
            }
            let curve = curve_of(&[(1., 10.), (5., 30.)]);
            assert!(path_in(&scene(true, 0, &curve, 220., 1., 90.)).is_some());
            assert!(path_in(&scene(true, 0, &curve, v, 1., 90.)).is_none());
        }
    }
}
