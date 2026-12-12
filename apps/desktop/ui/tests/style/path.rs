//! Paths (`path_builder.rs`): lyon strokes, fills, dashes, curves, and `paint_path`.

use crate::{lbounds, p, paint_cx};
use folo_ui::{
    Bounds, BuiltPath, ContentMask, PathBuilder, PathKind, Primitive, Scene, StylePaint, linear_color_stop,
    linear_gradient, paint_path, px, red, size,
};

fn polyline(pts: &[(f32, f32)], width: f32, dash: &[f32]) -> BuiltPath {
    let mut b = PathBuilder::stroke(px(width));
    if !dash.is_empty() {
        b = b.dash_array(&dash.iter().map(|&d| px(d)).collect::<Vec<_>>());
    }
    b.move_to(p(pts[0].0, pts[0].1));
    for &(x, y) in &pts[1..] {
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

#[test]
fn strokes_fills_dashes_curves_and_paint_path() {
    let path = polyline(&[(0., 0.), (10., 0.), (10., 10.)], 2., &[]);
    assert!(path.triangles.len().is_multiple_of(3) && path.triangles.contains(&p(11., -1.)));
    assert!(path.bounds == Bounds::from_corners(p(0., -1.), p(11., 10.)) && (area(&path) - 40.).abs() < 1e-3);

    // Even-odd fill & trailing line_to ignored.
    let mut b = PathBuilder::fill();
    for (x, y) in [(0., 0.), (2., 2.)] {
        b.add_polygon(&[p(x, y), p(x + 4., y), p(x + 4., y + 4.), p(x, y + 4.)], true);
    }
    let fill_path = b.build().unwrap();
    assert!(
        (area(&fill_path) - 24.).abs() < 1e-3
            && fill_path.bounds == Bounds::new(p(0., 0.), size(px(6.), px(6.)))
    );
    let mut b = PathBuilder::fill();
    b.add_polygon(&[p(0., 0.), p(4., 0.), p(4., 4.), p(0., 4.)], true);
    b.line_to(p(2., 8.));
    let fp2 = b.build().unwrap();
    assert!((area(&fp2) - 16.).abs() < 1e-3 && fp2.bounds == Bounds::new(p(0., 0.), size(px(4.), px(4.))));

    // Dashes + degenerate dash arrays.
    let dashed = polyline(&[(0., 0.), (10., 0.)], 1., &[3., 2.]);
    let mut xs: Vec<f32> = dashed.triangles.iter().map(|q| f32::from(q.x)).collect();
    xs.sort_by(f32::total_cmp);
    xs.dedup();
    assert!(xs == [0., 3., 5., 8.] && (area(&dashed) - 6.).abs() < 1e-3);
    let ys: Vec<f32> = polyline(&[(0., 0.), (4., 0.), (4., 10.)], 1., &[6.])
        .triangles
        .iter()
        .map(|q| f32::from(q.y))
        .filter(|&y| y > 7.)
        .collect();
    assert!(!ys.is_empty() && ys.iter().all(|&y| (y - 8.).abs() < 1e-3 || (y - 10.).abs() < 1e-3));
    for dash in [&[0., 0.][..], &[0.], &[0., 2.]] {
        assert!(polyline(&[(0., 0.), (10., 0.)], 1., dash).triangles.is_empty());
    }
    assert!((area(&polyline(&[(0., 0.), (10., 0.)], 1., &[2., 0.])) - 10.).abs() < 1e-3);
    for bad in [[-1., 2.], [f32::NAN, 2.], [f32::INFINITY, 1.], [1., f32::NEG_INFINITY]] {
        let mut b = PathBuilder::stroke(px(1.)).dash_array(&bad.map(px));
        b.move_to(p(0., 0.));
        b.line_to(p(10., 0.));
        assert!(b.build().is_err());
    }

    // Curve flattening.
    let mut b = PathBuilder::stroke(px(1.));
    b.move_to(p(0., 0.));
    b.curve_to(p(20., 0.), p(10., 10.));
    let curve = b.build().unwrap();
    let max_y = curve.triangles.iter().map(|q| f32::from(q.y)).fold(f32::MIN, f32::max);
    assert!(curve.triangles.len() > 12 && (5.4..5.6).contains(&max_y));

    // paint_path scaling, opacity, clipping, empty path.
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
    assert_eq!(
        prim.path.triangles(),
        path.triangles.iter().map(|q| q.scale(1.5)).collect::<Vec<_>>().as_slice()
    );
    paint_path(
        &mut scene,
        &cx,
        &path,
        linear_gradient(180., linear_color_stop(red(), 0.), linear_color_stop(red(), 1.)),
    );
    paint_path(&mut scene, &cx, &polyline(&[(200., 200.), (210., 200.)], 2., &[]), red());
    paint_path(&mut scene, &cx, &PathBuilder::fill().build().unwrap(), red());
    assert_eq!(scene.len(), 2);
}
