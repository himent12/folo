//! Turns masks back into polygons.

use folo_data::dataset::seg::{BitMask, polygon_area};

/// Directions of travel along pixel edges, clockwise on the screen: right, down, left, up.
const STEPS: [[isize; 2]; 4] = [[1, 0], [0, 1], [-1, 0], [0, -1]];

/// The outlines of a mask as closed polygons in pixels, largest first. They run along the pixel edges, with the mask
/// on their right-hand side, and list only the corners.
///
/// Regions that touch at a corner only get separate outlines. A hole is an outline of its own that runs the other way,
/// so filling all outlines with the even-odd rule gives back the mask exactly. The first one is the outer outline of
/// the largest region.
pub fn mask_polygons(mask: &BitMask) -> Vec<Vec<[f32; 2]>> {
    let Some([left, top, right, bottom]) = mask.bounds() else { return Vec::new() };
    let set = |x: isize, y: isize| x >= 0 && y >= 0 && mask.get(x as usize, y as usize);
    // Every outline runs right along some top edge, which is where the tracing starts.
    let mut seen = BitMask::new(mask.width(), mask.height());
    let mut out = Vec::new();
    for y in top..bottom {
        for x in left..right {
            let on_top_edge = mask.get(x, y) && !(y > 0 && mask.get(x, y - 1));
            if !on_top_edge || seen.get(x, y) {
                continue;
            }
            let start = [x as isize, y as isize];
            let ([mut px, mut py], mut dir) = (start, 0);
            let mut corners = Vec::new();
            loop {
                if dir == 0 {
                    seen.fill_span(py as usize, px as usize, px as usize + 1);
                }
                let [dx, dy] = STEPS[dir];
                (px, py) = (px + dx, py + dy);
                // The two pixels ahead of this grid point, right and left of the direction of travel.
                let (ahead_right, ahead_left) = match dir {
                    0 => (set(px, py), set(px, py - 1)),
                    1 => (set(px - 1, py), set(px, py)),
                    2 => (set(px - 1, py - 1), set(px - 1, py)),
                    _ => (set(px, py - 1), set(px - 1, py - 1)),
                };
                let turn = match (ahead_right, ahead_left) {
                    (false, _) => 1,
                    (true, true) => 3,
                    (true, false) => 0,
                };
                if turn != 0 {
                    corners.push([px as f32, py as f32]);
                    dir = (dir + turn) % 4;
                }
                if [px, py] == start && dir == 0 {
                    break;
                }
            }
            out.push(corners);
        }
    }
    out.sort_by(|a, b| polygon_area(b).total_cmp(&polygon_area(a)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_data::Rng;
    use folo_data::dataset::seg::rasterize_polygon;

    fn filled(polygons: &[Vec<[f32; 2]>], w: usize, h: usize) -> Vec<bool> {
        let parts: Vec<_> = polygons.iter().map(|p| rasterize_polygon(p, w, h)).collect();
        (0..w * h).map(|i| parts.iter().filter(|m| m.get(i % w, i / w)).count() % 2 == 1).collect()
    }

    fn check(mask: &BitMask) -> Vec<Vec<[f32; 2]>> {
        let (w, h) = (mask.width(), mask.height());
        let polygons = mask_polygons(mask);
        let want: Vec<bool> = (0..w * h).map(|i| mask.get(i % w, i / w)).collect();
        assert_eq!(filled(&polygons, w, h), want, "{mask:?}");
        polygons
    }

    #[test]
    fn outlines_give_back_the_mask() {
        let mut rng = Rng::new(5);
        for case in 0..60 {
            let (w, h) = (1 + rng.below(80), 1 + rng.below(12));
            // From sparse specks to nearly full masks with holes.
            let keep = rng.uniform(0.05, 0.95);
            let values: Vec<f32> = (0..w * h).map(|_| f32::from(rng.uniform(0.0, 1.0) < keep)).collect();
            let polygons = check(&BitMask::from_values(&values, w, h, 0.5));
            for p in &polygons {
                assert!(p.len() >= 4 && p.len() % 2 == 0, "case {case}: {p:?}");
            }
        }
    }

    #[test]
    fn corners_holes_and_touching_regions() {
        let mask = |rows: &[&str]| {
            let values: Vec<f32> =
                rows.iter().flat_map(|r| r.bytes().map(|b| f32::from(b == b'#'))).collect();
            BitMask::from_values(&values, rows[0].len(), rows.len(), 0.5)
        };
        assert_eq!(
            check(&mask(&["....", ".##.", "...."])),
            [vec![[3.0, 1.0], [3.0, 2.0], [1.0, 2.0], [1.0, 1.0]]]
        );
        let ring = check(&mask(&["####", "#..#", "####"]));
        assert_eq!((ring.len(), polygon_area(&ring[0]), polygon_area(&ring[1])), (2, 12.0, 2.0));
        assert_eq!(check(&mask(&["#..", ".#.", "..#"])).len(), 3);
        assert_eq!(check(&mask(&["..", ".."])).len(), 0);
        assert_eq!(check(&BitMask::new(0, 3)).len(), 0);
    }
}
