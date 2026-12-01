//! Paths (`path_builder.rs`): lyon's strokes and fills, dashes, curve flattening, and `paint_path`.

use crate::{lbounds, p, paint_cx};
use folo_ui::{
    Bounds, BuiltPath, ContentMask, PathBuilder, PathKind, Primitive, Scene, StylePaint, linear_color_stop,
    linear_gradient, paint_path, px, red, size,
};

fn polyline(points: &[(f32, f32)], width: f32, dash: &[f32]) -> BuiltPath {
    let mut b = PathBuilder::stroke(px(width));
    if !dash.is_empty() {
        b = b.dash_array(&dash.iter().map(|&d| px(d)).collect::<Vec<_>>());
    }
    b.move_to(p(points[0].0, points[0].1));
    for &(x, y) in &points[1..] {
        b.line_to(p(x, y));
    }
    b.build().unwrap()
}

fn area(path: &BuiltPath) -> f32 {
    path.triangles
        .as_chunks::<3>()
        .0
        .iter()
        .map(|[a, b, c]| {
            let (abx, aby) = (f32::from(b.x - a.x), f32::from(b.y - a.y));
            let (acx, acy) = (f32::from(c.x - a.x), f32::from(c.y - a.y));
            (abx * acy - aby * acx).abs() / 2.
        })
        .sum()
}

fn xs(path: &BuiltPath) -> Vec<f32> {
    let mut v: Vec<f32> = path.triangles.iter().map(|q| f32::from(q.x)).collect();
    v.sort_by(f32::total_cmp);
    v.dedup();
    v
}

#[test]
fn a_stroked_polyline_is_lyons_tessellation_with_its_defaults() {
    let path = polyline(&[(0., 0.), (10., 0.), (10., 10.)], 2., &[]);
    assert_eq!(path.triangles.len() % 3, 0);
    assert!(path.triangles.contains(&p(11., -1.)));
    assert_eq!(path.bounds, Bounds::from_corners(p(0., -1.), p(11., 10.)));
    assert!((area(&path) - 40.).abs() < 1e-3, "{}", area(&path));
}

#[test]
fn fills_are_lyons_with_its_even_odd_rule() {
    let mut b = PathBuilder::fill();
    for (x, y) in [(0., 0.), (2., 2.)] {
        b.add_polygon(&[p(x, y), p(x + 4., y), p(x + 4., y + 4.), p(x, y + 4.)], true);
    }
    let path = b.build().unwrap();
    assert!((area(&path) - 24.).abs() < 1e-3, "{}", area(&path));
    assert_eq!(path.bounds, Bounds::new(p(0., 0.), size(px(6.), px(6.))));

    let mut b = PathBuilder::fill();
    b.add_polygon(&[p(0., 0.), p(4., 0.), p(4., 4.), p(0., 4.)], true);
    b.line_to(p(2., 8.));
    let path = b.build().unwrap();
    assert!((area(&path) - 16.).abs() < 1e-3);
    assert_eq!(path.bounds, Bounds::new(p(0., 0.), size(px(4.), px(4.))));
}

#[test]
fn dashes_cut_the_whole_path_as_gpui_does() {
    let path = polyline(&[(0., 0.), (10., 0.)], 1., &[3., 2.]);
    assert_eq!(xs(&path), vec![0., 3., 5., 8.]);
    assert!((area(&path) - 6.).abs() < 1e-3);

    let path = polyline(&[(0., 0.), (4., 0.), (4., 10.)], 1., &[6.]);
    let ys: Vec<f32> = path.triangles.iter().map(|q| f32::from(q.y)).filter(|&y| y > 7.).collect();
    assert!(!ys.is_empty() && ys.iter().all(|&y| (y - 8.).abs() < 1e-3 || (y - 10.).abs() < 1e-3), "{ys:?}");
}

#[test]
fn curves_flatten_within_tolerance() {
    let mut b = PathBuilder::stroke(px(1.));
    b.move_to(p(0., 0.));
    b.curve_to(p(20., 0.), p(10., 10.));
    let path = b.build().unwrap();
    assert!(path.triangles.len() > 12);
    let max_y = path.triangles.iter().map(|q| f32::from(q.y)).fold(f32::MIN, f32::max);
    assert!((5.4..5.6).contains(&max_y), "{max_y}");
}

#[test]
fn paint_path_scales_clips_and_fades() {
    let path = polyline(&[(0., 0.), (10., 0.)], 2., &[]);
    let mut scene = Scene::new();
    let cx = StylePaint {
        content_mask: ContentMask { bounds: lbounds(0., 0., 100., 100.) },
        ..paint_cx(1.5, 0.5)
    };
    paint_path(&mut scene, &cx, &path, red());
    let Primitive::Path(prim) = &scene.primitives[0] else { panic!("a path") };
    assert_eq!(
        (prim.bounds, prim.paint, prim.path.kind()),
        (path.bounds.scale(1.5), red().opacity(0.5).into(), &PathKind::Triangles)
    );
    let scaled: Vec<_> = path.triangles.iter().map(|q| q.scale(1.5)).collect();
    assert_eq!(prim.path.triangles(), scaled.as_slice());

    let gradient = linear_gradient(180., linear_color_stop(red(), 0.), linear_color_stop(red(), 1.));
    paint_path(&mut scene, &cx, &path, gradient);
    assert_eq!(scene.len(), 2);
    paint_path(&mut scene, &cx, &polyline(&[(200., 200.), (210., 200.)], 2., &[]), red());
    paint_path(&mut scene, &cx, &PathBuilder::fill().build().unwrap(), red());
    assert_eq!(scene.len(), 2);
}

#[test]
fn degenerate_dash_arrays_end() {
    for dash in [&[0., 0.][..], &[0.], &[0., 2.]] {
        assert!(polyline(&[(0., 0.), (10., 0.)], 1., dash).triangles.is_empty(), "{dash:?}");
    }
    assert!((area(&polyline(&[(0., 0.), (10., 0.)], 1., &[2., 0.])) - 10.).abs() < 1e-3);
    for bad in [[-1., 2.], [f32::NAN, 2.], [f32::INFINITY, 1.], [1., f32::NEG_INFINITY]] {
        let mut b = PathBuilder::stroke(px(1.)).dash_array(&bad.map(px));
        b.move_to(p(0., 0.));
        b.line_to(p(10., 0.));
        assert!(b.build().is_err(), "{bad:?}");
    }
}
