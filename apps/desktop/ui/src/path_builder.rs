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
    /// These options with `width`.
    pub fn with_line_width(mut self, width: f32) -> Self {
        self.line_width = width;
        self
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
    /// Wraps pre-tessellated triangles (three points per triangle) and their bounding box.
    pub fn new(triangles: impl Into<Arc<[Point<P>]>>, bounds: Bounds<P>) -> Self {
        Self { triangles: triangles.into(), bounds, cache_hash: None }
    }
}

impl<P: Clone + Debug + Default + PartialEq> PartialEq for BuiltPath<P> {
    fn eq(&self, other: &Self) -> bool {
        self.triangles == other.triangles && self.bounds == other.bounds
    }
}

impl BuiltPath<Pixels> {
    /// This path in device pixels.
    pub fn scale(&self, factor: f32) -> BuiltPath<ScaledPixels> {
        BuiltPath {
            triangles: self.triangles.iter().map(|p| p.scale(factor)).collect(),
            bounds: self.bounds.scale(factor),
            cache_hash: None,
        }
    }
}

impl BuiltPath<ScaledPixels> {
    /// The scene's geometry for this path (a new id).
    pub fn to_path_data(&self) -> PathData {
        PathData::from_triangles(self.triangles.to_vec())
    }
}

/// Pushes a path scaled to device pixels, faded by element opacity, and clipped by the content mask.
pub fn paint_path(
    scene: &mut Scene,
    cx: &StylePaint,
    path: &BuiltPath<Pixels>,
    color: impl Into<Background>,
) {
    push_path(scene, cx, path.bounds, color.into(), || {
        crate::path_cache::scaled_path_data(path, cx.scale_factor)
    });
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

/// Fills the area between `curve` (left to right) and the horizontal line at `bottom`. It paints what a
/// [`PathBuilder::fill`] of that outline paints. A chart's curve takes longer to tessellate than the rest of the chart
/// takes to paint, so the renderer does it, on its own threads, and only when it has no mask for the area yet.
pub fn paint_area(
    scene: &mut Scene,
    cx: &StylePaint,
    curve: &[Point<Pixels>],
    bottom: Pixels,
    color: impl Into<Background>,
) {
    let ([first, .., last], color) = (curve, color.into()) else { return };
    let mut outline = Vec::with_capacity(curve.len() + 2);
    outline.push(point(first.x, bottom));
    outline.extend_from_slice(curve);
    outline.push(point(last.x, bottom));
    if let Some(bounds) = area_bounds(curve, bottom) {
        push_path(scene, cx, bounds, color, || Arc::new(PathData::from_outline(outline, cx.scale_factor)));
    } else if let Ok(path) = polygon(&outline).build() {
        paint_path(scene, cx, &path, color);
    }
}

/// The bounding box of the triangles of [`paint_area`], if the points alone decide it: every outermost point is a
/// corner of a part that has an area. A gradient spans these bounds, so an estimate would change its colors.
fn area_bounds(curve: &[Point<Pixels>], bottom: Pixels) -> Option<Bounds<Pixels>> {
    let [first, second, ..] = curve else { return None };
    let [.., before, last] = curve else { return None };
    let rises = curve.windows(2).all(|w| w[0].x < w[1].x);
    let above = bottom.0.is_finite() && curve.iter().all(|p| p.y <= bottom && p.y.0.is_finite());
    let open_ends = first.y.min(second.y) < bottom && last.y.min(before.y) < bottom;
    if !(rises && above && open_ends && first.x.0.is_finite() && last.x.0.is_finite()) {
        return None;
    }
    let top = curve.iter().fold(bottom, |top, p| top.min(p.y));
    Some(Bounds::from_corners(point(first.x, top), point(last.x, bottom)))
}

fn polygon(outline: &[Point<Pixels>]) -> PathBuilder {
    let mut b = PathBuilder::fill();
    b.add_polygon(outline, true);
    b
}

/// The triangles of the filled polygon through `outline`, in device pixels. Empty if lyon cannot tessellate it.
pub(crate) fn tessellate_outline(outline: &[Point<Pixels>], scale_factor: f32) -> Vec<Point<ScaledPixels>> {
    let Ok(path) = polygon(outline).build_uncached() else { return Vec::new() };
    path.triangles.iter().map(|p| p.scale(scale_factor)).collect()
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

    fn paint(area: bool, curve: &[Point<Pixels>], bottom: f32, scale_factor: f32) -> Vec<scene::Path> {
        let mask = Bounds::from_corners(point(px(-50.), px(-50.)), point(px(900.), px(900.)));
        let cx = StylePaint {
            rem_size: px(16.),
            scale_factor,
            opacity: 0.5,
            content_mask: ContentMask { bounds: mask },
        };
        let color =
            linear_gradient(180., linear_color_stop(crate::red(), 0.), linear_color_stop(crate::blue(), 1.));
        let mut scene = Scene::new();
        if area {
            paint_area(&mut scene, &cx, curve, px(bottom), color);
        } else if curve.len() > 1 {
            let mut b = PathBuilder::fill();
            b.move_to(point(curve[0].x, px(bottom)));
            curve.iter().for_each(|&p| b.line_to(p));
            b.line_to(point(curve[curve.len() - 1].x, px(bottom)));
            b.close();
            if let Ok(path) = b.build() {
                paint_path(&mut scene, &cx, &path, color);
            }
        }
        let paths = scene.primitives.iter().map(|p| match p {
            Primitive::Path(p) => p.clone(),
            _ => panic!("a path"),
        });
        paths.collect()
    }

    /// An area is painted from exactly the bounds and triangles of the same filled path, tessellated later or not.
    #[test]
    fn areas_equal_filled_paths() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u32 << 24) as f32
        };
        let mut cases: Vec<(Vec<(f32, f32)>, bool)> = Vec::new();
        for i in 0..120 {
            let (n, kind) = ([2, 3, 30, 300][i % 4], i / 4 % 5);
            let curve = (0..n).map(|k| {
                let f = k as f32 / (n - 1) as f32;
                let y = match kind {
                    0 => random(),
                    1 => (-3. * f).exp() * (0.8 + 0.2 * random()),
                    2 => 1. - (-3. * f).exp(),
                    3 => 0.4,
                    // Touches the bottom line, also at both ends, but never runs along it there.
                    _ => (f * 9.).fract().min(1. - f) * (k % 3 != 2) as u8 as f32,
                };
                (10.3 + i as f32 * 0.37 + 500. * f, 20. + 200. * (1. - y))
            });
            cases.push((curve.collect(), kind != 4 || n > 2));
        }
        cases.extend([
            (vec![], false),
            (vec![(1., 1.)], false),
            // Flat along the bottom at one end, all of it, below it, going back, and straight up.
            (vec![(1., 220.), (5., 220.), (9., 10.)], false),
            (vec![(1., 10.), (5., 220.), (9., 220.)], false),
            (vec![(1., 220.), (5., 220.)], false),
            (vec![(1., 10.), (5., 300.), (9., 30.)], false),
            (vec![(1., 10.), (9., 40.), (5., 30.)], false),
            (vec![(1., 10.), (5., 90.), (5., 0.), (5., 90.), (9., 30.)], false),
            // Outside the content mask.
            (vec![(2000., 10.), (2001., 30.)], true),
        ]);
        // lyon takes finite points only.
        for broken in [(5., f32::NAN), (f32::NAN, 5.), (5., f32::NEG_INFINITY), (f32::INFINITY, 5.)] {
            let curve = [(1., 10.), broken].map(|(x, y)| point(px(x), px(y)));
            assert_eq!(area_bounds(&curve, px(220.)), None);
        }
        let mut hashes = std::collections::HashSet::new();
        for (curve, later) in cases {
            let curve: Vec<_> = curve.into_iter().map(|(x, y)| point(px(x), px(y))).collect();
            assert_eq!(area_bounds(&curve, px(220.)).is_some(), later, "{curve:?}");
            for scale in [1., 1.5] {
                let (area, path) = (paint(true, &curve, 220., scale), paint(false, &curve, 220., scale));
                assert_eq!(area.len(), path.len(), "{curve:?}");
                for (a, b) in area.iter().zip(&path) {
                    assert_eq!(a.path.outline.is_some(), later);
                    assert!(!later || a.path.triangles.get().is_none(), "nothing is tessellated yet");
                    assert!(hashes.insert(a.path.geometry_hash()), "each geometry has its own hash");
                    assert_eq!(
                        paint(true, &curve, 220., scale)[0].path.geometry_hash(),
                        a.path.geometry_hash()
                    );
                    assert!(a.path.triangles() == b.path.triangles(), "{curve:?}");
                    assert_eq!((a.bounds, a.clip, a.paint), (b.bounds, b.clip, b.paint), "{curve:?}");
                }
            }
        }
    }
}
