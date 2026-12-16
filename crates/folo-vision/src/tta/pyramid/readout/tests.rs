use super::*;
use crate::tta::pyramid::{ABSENT, fuse, refine_active};

const SIDES: [u32; 4] = [576, 640, 832, 1152];

fn det(coords: [f32; 4], score: f32, class: u32) -> Detection {
    Detection { bbox: Xyxy::from_array(coords), score, class }
}

#[test]
fn frozen_numpy_prediction_with_a_missing_scale_and_two_competitors() {
    let a = det([10., 20., 30., 60.], 0.73, 1);
    let b = det([14., 20., 34., 60.], 0.41, 1);
    let c = det(a.bbox.to_array(), 0.9, 3);
    let mut out = [a, b, c];
    let scene = Scene::new(&out, &[(0, [0, ABSENT, 1, 0])], [200, 120], SIDES);
    let v0 = [det([9., 18., 32., 56.], 0.84, 1)];
    let v2 = [c, det([10., 21., 27., 62.], 0.80, 1)];
    let v3 = [det([11., 19., 31., 59.], 0.74, 1)];
    let views: Observations<'_> = [&v0, &[], &v2, &v3];
    scene.refine(&mut out, views);
    assert!((out[0].score - 0.7336906).abs() < 2e-6, "{:?}", out[0]);
    let expected = [10.221362, 20.063997, 29.573542, 60.33036];
    for (p, q) in out[0].bbox.to_array().into_iter().zip(expected) {
        assert!((p - q).abs() < 2e-5, "{p} vs {q}");
    }
    // Later writes may not change the messages used by this receiver.
    out[2].score = 0.01;
    let expected = out[0];
    scene.refine(&mut out, views);
    assert_eq!(out[0].score, expected.score);
    assert_eq!(out[0].bbox, expected.bbox);
    assert_eq!(out[1].bbox, b.bbox);
    assert_eq!(out[1].score, b.score);
}

#[test]
fn column_and_row_refinement_commute_with_transposition() {
    let samples = [
        det([0., 1., 7., 20.], 0.8, 17),
        det([0., 2., 8., 20.], 0.7, 17),
        det([1., 2., 8., 20.], 0.6, 17),
        det([0., 0., 9., 20.], 0.65, 17),
    ];
    let transpose = |p: Xyxy| Xyxy::new(p.y1, p.x1, p.y2, p.x2);
    let rotated = samples.map(|d| Detection { bbox: transpose(d.bbox), class: 400, ..d });
    let run = |rows: &[Detection; 4], size| {
        let views = rows.each_ref().map(std::slice::from_ref);
        let base = fuse(views, SIDES, size);
        let y = refine_active(views, SIDES, size, SIDES);
        assert_eq!((base.len(), y.len()), (1, 1));
        assert_ne!(base[0].bbox, y[0].bbox);
        let b = base[0].bbox;
        let logit = |p: f32| p.ln() - (-p).ln_1p();
        assert!((logit(y[0].score) - logit(base[0].score)).abs() <= 1.250_001);
        for (i, (x, z)) in b.to_array().into_iter().zip(y[0].bbox.to_array()).enumerate() {
            assert!((0.0..=size[i % 2] as f32).contains(&z));
            assert!((x - z).abs() <= [b.width(), b.height()][i % 2] / 16. + 1e-5);
        }
        y[0]
    };
    let a = run(&samples, [12, 20]);
    let b = run(&rotated, [20, 12]);
    assert!((a.score - b.score).abs() < 1e-6);
    for (x, y) in a.bbox.to_array().into_iter().zip(transpose(b.bbox).to_array()) {
        assert!((x - y).abs() < 1e-5);
    }
}

#[test]
fn only_eligible_groups_in_the_frozen_prefix_can_change() {
    let d = det([1., 2., 9., 10.], 0.5, 1);
    let mut out = vec![d; LIMIT + 3];
    out[0].score = 1.;
    out[1].score = FLOOR;
    out[2].bbox.x1 = out[2].bbox.x2;
    let inputs = out.clone();
    let group = [0, ABSENT, ABSENT, ABSENT];
    let groups = (0..out.len()).map(|id| (id, group)).collect::<Vec<_>>();
    let views: Observations<'_> = [std::slice::from_ref(&d), &[], &[], &[]];
    refine(&mut out, &groups, views, SIDES, [24, 16]);
    assert_eq!(out[0].score, 1.);
    // One low score is outside the prefix and score ties keep input order.
    for i in [1, 2, LIMIT + 1, LIMIT + 2] {
        assert_eq!(out[i].score, inputs[i].score);
        assert_eq!(out[i].bbox, inputs[i].bbox);
    }
    assert_ne!(out[LIMIT].score, d.score);
    let mut low = [det(d.bbox.to_array(), FLOOR, 1)];
    refine(&mut low, &[(0, group)], views, SIDES, [24, 16]);
    assert_eq!(low[0].score, FLOOR);
    assert_eq!(low[0].bbox, d.bbox);
    assert!(refine_active([&[]; 4], SIDES, [0; 2], SIDES).is_empty());
}
