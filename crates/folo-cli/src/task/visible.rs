//! What a label file can hold of a rotated box that goes over the edge of the image: its corners must be inside.

type Quad = [[f64; 2]; 4];

/// The largest box at the same angle that is inside both the box with these `corners` and a `width x height` image, or
/// `None` if they do not meet. `save_txt` in Python has the same rule.
///
/// Moving corners to the edge of the image would turn the box, and find boxes that only pass by a corner of the image.
pub(super) fn visible(corners: Quad, width: f64, height: f64) -> Option<Quad> {
    let inside = |[x, y]: [f64; 2]| (0.0..=width).contains(&x) && (0.0..=height).contains(&y);
    if corners.into_iter().all(inside) {
        return Some(corners);
    }
    // The points of the box are its first corner plus shares `s` and `t` of the two sides that follow it.
    let [[x, y], [x1, y1], [x2, y2], _] = corners;
    let ([ax, ay], [bx, by]) = ([x1 - x, y1 - y], [x2 - x1, y2 - y1]);
    // Each edge of the image limits the corner that is furthest that way: `s * along + t * across <= room`. So it bounds
    // one end of the shares `s` by `limit - at_t0 * t0 - at_t1 * t1`.
    let (mut lows, mut highs) = ([[0.0; 3]; 2], [[0.0; 3]; 2]);
    for (i, (along, across, near, far)) in
        [(ax, bx, x, width - x), (ay, by, y, height - y)].into_iter().enumerate()
    {
        // A side along an edge is all inside or all outside of it.
        let along = if along.abs() > 1e-9 { along } else { 1e-9 };
        for (side, turn, room) in [(-along, -across, near), (along, across, far)] {
            let slope = turn / side;
            let bound = if turn > 0.0 { [room / side, 0.0, slope] } else { [room / side, slope, 0.0] };
            (if side < 0.0 { &mut lows } else { &mut highs })[i] = bound;
        }
    }
    let reach = |t0: f64, t1: f64| {
        let at = |[limit, at_t0, at_t1]: [f64; 3]| limit - at_t0 * t0 - at_t1 * t1;
        (lows.map(at).into_iter().fold(0.0, f64::max), highs.map(at).into_iter().fold(1.0, f64::min))
    };
    // Below 0 it tells how far from fitting the box is.
    let size = |t0: f64, t1: f64| {
        let (s0, s1) = reach(t0, t1);
        (s1 - s0) * if s1 > s0 { t1 - t0 } else { 1.0 }
    };
    let (share, t0) = peak(|t| peak(|other| size(t, other), t, 1.0).0, 0.0, 1.0);
    if share * (ax * by - ay * bx).abs() < 1e-6 {
        return None;
    }
    let t1 = peak(|other| size(t0, other), t0, 1.0).1;
    let (s0, s1) = reach(t0, t1);
    // But for rounding, all are inside.
    let point = |(s, t): (f64, f64)| {
        [(x + s * ax + t * bx).clamp(0.0, width), (y + s * ay + t * by).clamp(0.0, height)]
    };
    Some([(s0, t0), (s1, t0), (s1, t1), (s0, t1)].map(point))
}

/// The highest value of a function that rises to one peak and falls, and where that is, by golden section search.
fn peak(value: impl Fn(f64) -> f64, mut low: f64, mut high: f64) -> (f64, f64) {
    let golden = (5f64.sqrt() - 1.0) / 2.0;
    let at = |x: f64| (value(x), x);
    let ends = [at(low), at(high)];
    let (mut a, mut b) = (at(high - golden * (high - low)), at(low + golden * (high - low)));
    // To less than a millionth of the range.
    for _ in 0..32 {
        if a.0 < b.0 {
            (low, a) = (a.1, b);
            b = at(low + golden * (high - low));
        } else {
            (high, b) = (b.1, a);
            a = at(high - golden * (high - low));
        }
    }
    [b, ends[0], ends[1]].into_iter().fold(a, |best, other| if other > best { other } else { best })
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_data::dataset::obb::ObbBox;

    use super::*;

    #[test]
    fn it_is_the_largest_box_at_the_same_angle_inside_both() {
        let (width, height) = (80.0, 60.0);
        let mut rng = Rng::seed(4);
        let (mut cut, mut gone) = (0, 0);
        for _ in 0..300 {
            let mut number = |low, high| rng.uniform(low, high);
            let b = ObbBox::new(
                number(-30.0, 110.0),
                number(-30.0, 90.0),
                number(4.0, 70.0),
                number(4.0, 30.0),
                number(0.0, 1.57),
            );
            let part = f64::from(b.visible_fraction(80.0, 60.0));
            let Some(found) = visible(b.corners_f64(), width, height) else {
                assert!(part < 1e-4, "{b:?}: {part} of it is visible");
                gone += 1;
                continue;
            };
            assert!(found.iter().all(|&[x, y]| (0.0..=width).contains(&x) && (0.0..=height).contains(&y)));
            // In the axes of the box, both are upright.
            let (sin, cos) = f64::from(b.angle).sin_cos();
            let own = |[x, y]: [f64; 2]| {
                let (x, y) = (x - f64::from(b.cx), y - f64::from(b.cy));
                [x * cos + y * sin, y * cos - x * sin]
            };
            let ([w, h], c) = ([b.w, b.h].map(|v| f64::from(v) / 2.0), found.map(own));
            assert!(c.iter().all(|[u, v]| u.abs() < w + 1e-3 && v.abs() < h + 1e-3), "{b:?}: {c:?}");
            for i in 0..4 {
                let side = [c[(i + 1) % 4][0] - c[i][0], c[(i + 1) % 4][1] - c[i][1]];
                assert!(side[0].abs().min(side[1].abs()) < 1e-3, "{b:?} is turned: {c:?}");
            }
            // No box on a grid is larger.
            let area = |lo: [f64; 2], hi: [f64; 2]| (hi[0] - lo[0]) * (hi[1] - lo[1]);
            let bound =
                |k: usize| c.iter().fold([f64::MAX, f64::MIN], |[lo, hi], p| [lo.min(p[k]), hi.max(p[k])]);
            let ([u0, u1], [v0, v1]) = (bound(0), bound(1));
            let largest = area([u0, v0], [u1, v1]);
            let fits = |u: f64, v: f64| {
                let (x, y) = (f64::from(b.cx) + u * cos - v * sin, f64::from(b.cy) + u * sin + v * cos);
                (0.0..=width).contains(&x) && (0.0..=height).contains(&y)
            };
            let step = |k: usize, half: f64| -half + 2.0 * half * k as f64 / 8.0;
            for (i, j) in (0..9).flat_map(|i| (i + 1..9).map(move |j| (i, j))) {
                for (k, l) in (0..9).flat_map(|k| (k + 1..9).map(move |l| (k, l))) {
                    let (lo, hi) = ([step(i, w), step(k, h)], [step(j, w), step(l, h)]);
                    if [lo[0], hi[0]].iter().all(|&u| fits(u, lo[1]) && fits(u, hi[1])) {
                        assert!(area(lo, hi) <= largest * (1.0 + 1e-4) + 1e-3, "{b:?}: {lo:?} {hi:?}");
                    }
                }
            }
            cut += usize::from(part < 0.999);
        }
        assert!(cut > 60 && gone > 20, "{cut} {gone}");
    }
}
