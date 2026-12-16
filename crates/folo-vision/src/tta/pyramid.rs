//! Four square views. Join reciprocal matches in order of decreasing
//! affinity, with at most one observation from any view in each object.
//! The second and fourth views are reflected on their own canvas.

use super::paired::{LIMIT, for_each_pair};
use crate::boxes::{Xyxy, box_iou};
use crate::nms::Detection;

mod readout;

const VIEWS: usize = 4;
const NODES: usize = VIEWS * LIMIT;
const ABSENT: u8 = u8::MAX;
const _: () = assert!(LIMIT < ABSENT as usize && NODES <= u16::MAX as usize);
type Group = [u8; VIEWS];
type Observations<'a> = [&'a [Detection]; VIEWS];

struct Edge {
    confidence: f64,
    a: u16,
    b: u16,
}

fn fourth(x: f32) -> f32 {
    let square = x * x;
    square * square
}

fn edges(views: Observations<'_>) -> Vec<Edge> {
    let mut edges = Vec::new();
    for a in 0..VIEWS {
        for b in a + 1..VIEWS {
            for_each_pair(views[a], views[b], |i, j| {
                let (x, y) = (&views[a][i], &views[b][j]);
                // A zero cutoff can admit scores whose product underflows in F32.
                let overlap = f64::from(box_iou(&x.bbox, &y.bbox));
                let score = (f64::from(x.score) * f64::from(y.score)).sqrt();
                edges.push(Edge {
                    confidence: overlap.powi(4) * score,
                    a: (a * LIMIT + i) as u16,
                    b: (b * LIMIT + j) as u16,
                });
            });
        }
    }
    // The node IDs also order ties by view and per-view detection rank.
    edges.sort_unstable_by(|x, y| {
        y.confidence.total_cmp(&x.confidence).then_with(|| (x.a, x.b).cmp(&(y.a, y.b)))
    });
    edges
}

struct Forest {
    parent: [u16; NODES],
    members: [Group; NODES],
}

impl Forest {
    fn new() -> Self {
        let parent = std::array::from_fn(|i| i as u16);
        let members = std::array::from_fn(|i| {
            let mut group = [ABSENT; VIEWS];
            group[i / LIMIT] = (i % LIMIT) as u8;
            group
        });
        Self { parent, members }
    }
    fn root(&self, i: u16) -> usize {
        let mut x = i as usize;
        while self.parent[x] as usize != x {
            x = self.parent[x] as usize;
        }
        x
    }
    fn join(&mut self, edge: Edge) {
        let (x, y) = (self.root(edge.a), self.root(edge.b));
        if x == y {
            return;
        }
        let (left, right) = (x.min(y), x.max(y));
        let mut merged = self.members[left];
        for (slot, j) in merged.iter_mut().zip(self.members[right]) {
            if j != ABSENT {
                if *slot != ABSENT {
                    return;
                }
                *slot = j;
            }
        }
        // Every successful join adds at least one view, so walks are
        // at most three hops. The first observation owns the result.
        self.parent[right] = left as u16;
        self.members[left] = merged;
    }
}

struct Scales([f32; VIEWS]);

impl Scales {
    // The most reliable scale puts this length near 112 canvas pixels.
    // Offset the exponents by their peak to keep even extreme ratios finite.
    fn weights(&self, length: f32, precision: f32, min: f32) -> [f32; VIEWS] {
        let u = length.max(1e-4).ln();
        let logs = self.0.map(|s| -precision * (s + u).powi(2));
        let peak = logs.into_iter().fold(f32::NEG_INFINITY, f32::max);
        logs.map(|w| if w == f32::NEG_INFINITY { 0. } else { (w - peak).exp().max(min) })
    }

    fn single(&self, v: usize, mut d: Detection) -> Detection {
        let a = self.weights(d.bbox.area().sqrt(), 1.25, 1e-25);
        let share = a[v] / a.iter().sum::<f32>();
        d.score *= share * share.sqrt();
        d
    }

    fn combine(&self, group: Group, views: Observations<'_>) -> Detection {
        let members = || {
            group
                .into_iter()
                .enumerate()
                .filter(|(_, j)| *j != ABSENT)
                .map(|(v, j)| (v, &views[v][j as usize]))
        };
        let (view, first) = members().next().expect("one or more views");
        let mut count = 0.;
        let (mut width, mut height, mut size) = (0., 0., 0.);
        for (_, d) in members() {
            count += 1.;
            size += d.bbox.area().sqrt();
            width += d.bbox.width();
            height += d.bbox.height();
        }
        if count == 1. {
            return self.single(view, *first);
        }

        let a = self.weights(size / count, 1.25, 1e-25);
        let (mut mass, mut log_miss) = (0., 0.);
        for (v, d) in members() {
            mass += a[v];
            // The largest F32 below one keeps the weighted logarithm finite.
            log_miss += a[v] * (-d.score.min(1. - f32::EPSILON / 2.)).ln_1p();
        }
        let share = (mass / a.iter().sum::<f32>()).min(1.);
        let score = (-(log_miss / mass).exp_m1() * share * share.sqrt()).clamp(0., 1.);

        let wx = self.weights(width / count, 2., 1. / 31.);
        let wy = self.weights(height / count, 2., 1. / 31.);
        // Two reweightings after the initial estimate. Use one positive
        // weight for both ends of an axis to preserve the corner order.
        let mut bbox = first.bbox;
        for pass in 0..3 {
            let (mut sum, mut weight) = ([0f64; 4], [0f64; 2]);
            for (v, d) in members() {
                let agreement = if pass == 0 { 1. } else { fourth(box_iou(&bbox, &d.bbox).max(0.01)) };
                let base = f64::from(agreement) * f64::from(d.score);
                let w = [base * f64::from(wx[v]), base * f64::from(wy[v])];
                for (j, x) in d.bbox.to_array().into_iter().enumerate() {
                    sum[j] += f64::from(x) * w[j % 2];
                }
                weight[0] += w[0];
                weight[1] += w[1];
            }
            let next = Xyxy::from_array(std::array::from_fn(|i| (sum[i] / weight[i % 2]) as f32));
            if !(next.x2 > next.x1 && next.y2 > next.y1) {
                break;
            }
            bbox = next;
        }
        Detection { bbox, class: first.class, score }
    }
}

pub(super) fn fuse(views: Observations<'_>, sides: [u32; VIEWS], size: [u32; 2]) -> Vec<Detection> {
    collect(views, sides, size, |_, _| {})
}

/// Exclude skipped views from agreement. The readout still uses the
/// original scale coordinates of the complete schedule.
pub(super) fn refine_active(
    views: Observations<'_>,
    sides: [u32; VIEWS],
    size: [u32; 2],
    active: [u32; VIEWS],
) -> Vec<Detection> {
    let mut groups = Vec::with_capacity(NODES);
    let mut out = collect(views, active, size, |i, group| groups.push((i, group)));
    readout::refine(&mut out, &groups, views, sides, size);
    out
}

fn collect(
    views: Observations<'_>,
    sides: [u32; VIEWS],
    size: [u32; 2],
    mut record: impl FnMut(usize, Group),
) -> Vec<Detection> {
    let mut forest = Forest::new();
    for edge in edges(views) {
        forest.join(edge);
    }
    let pivot = 112. * size[0].max(size[1]).max(1) as f32;
    let scale = Scales(sides.map(|x| if x == 0 { f32::NEG_INFINITY } else { (x as f32 / pivot).ln() }));
    let mut out = Vec::with_capacity(views.iter().map(|v| v.len()).sum());
    for (v, dets) in views.iter().enumerate() {
        for (i, d) in dets.iter().enumerate() {
            if i >= LIMIT {
                out.push(scale.single(v, *d));
                continue;
            }
            let node = v * LIMIT + i;
            if forest.parent[node] as usize == node {
                record(out.len(), forest.members[node]);
                out.push(scale.combine(forest.members[node], views));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nms::NmsConfig;
    use crate::tta::paired::ViewSet;

    fn det(x: f32, w: f32, score: f32, class: u32) -> Detection {
        Detection { bbox: Xyxy::new(x, 1., x + w, 1. + w), class, score }
    }

    #[test]
    fn conflict_does_not_replace_an_earlier_match() {
        let mut f = Forest::new();
        let edge = |i: usize, j: usize| Edge { a: i as u16, b: j as u16, confidence: 1. };
        f.join(edge(3, LIMIT));
        f.join(edge(5, 2 * LIMIT));
        // A third link between these objects would count the first pass twice.
        f.join(edge(LIMIT, 2 * LIMIT));
        assert_eq!(f.root(LIMIT as u16), 3);
        assert_eq!(f.root((2 * LIMIT) as u16), 5);
        f.join(edge(2 * LIMIT, 3 * LIMIT));
        assert_eq!(f.members[5], [5, ABSENT, 0, 0]);
        assert_eq!(f.members[3], [3, 0, ABSENT, ABSENT]);
    }

    #[test]
    fn weak_scores_still_resolve_conflicts_in_affinity_order() {
        let a = [det(0., 16., 1e-25, 0), det(4., 16., 1e-25, 0)];
        let b = [det(1., 16., 3e-24, 0)];
        let c = [det(3., 16., 2e-24, 0)];
        // B and C prefer different boxes in A. Their strongest mutual link
        // must survive even though multiplying their scores in F32 gives zero.
        let links = edges([&a, &b, &c, &[]]);
        assert_eq!(links.len(), 3);
        assert_eq!((links[0].a, links[0].b), (LIMIT as u16, (2 * LIMIT) as u16));
        let mut f = Forest::new();
        for edge in links {
            f.join(edge);
        }
        assert_eq!(f.members[0], [0, 0, 0, ABSENT]);
        assert_eq!(f.root(1), 1);
    }

    #[test]
    fn support_survival_and_class_collisions() {
        let a = [det(1., 16., 0.75, 1)];
        let b = [det(1., 16., 0.75, 1), det(1., 16., 0.5, 129)];
        let all = fuse([&a, &b, &a, &a], [64; 4], [64, 64]);
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].class, 1);
        assert_eq!(all[0].bbox, a[0].bbox);
        assert!((all[0].score - 0.75).abs() < 1e-6);
        // Equal scales. A singleton has one fourth the support and one eighth the score.
        assert_eq!(all[1].score, 0.0625);
        let lower = [det(1., 16., 0.25, 1)];
        let halves = fuse([&a, &lower, &[], &[]], [64; 4], [64, 64]);
        let expected = (1. - (0.25f32 * 0.75).sqrt()) * 0.5f32.powf(1.5);
        assert!((halves[0].score - expected).abs() < 1e-6);
        let ones = [det(1., 16., 1., 1)];
        let certain = fuse([&ones; 4], [32, 8192, 32, 8192], [u32::MAX, 1]);
        assert!(certain[0].score.is_finite() && certain[0].score > 0.999);
    }

    #[test]
    fn two_axis_refinement_matches_independent_f64_example() {
        let views = [
            ([10., 19., 108., 118.], 0.86),
            ([15., 17., 107., 115.], 0.72),
            ([11., 16., 109., 110.], 0.80),
            ([18., 19., 114., 109.], 0.93),
        ]
        .map(|(b, score)| [Detection { bbox: Xyxy::from_array(b), class: 2, score }]);
        let found = fuse(views.each_ref().map(|a| a.as_slice()), [576, 640, 832, 1152], [640, 427]);
        assert_eq!(found.len(), 1);
        // The initial left edge is 13.26162. After round one it is 13.09025.
        let reference = [13.048953, 17.55013, 109.0746, 113.176895];
        for (x, y) in found[0].bbox.to_array().into_iter().zip(reference) {
            assert!((x - y).abs() < 3e-5)
        }
        assert!((found[0].score - 0.84071493).abs() < 1e-6);
    }

    #[test]
    fn top_window_tie_and_final_cutoff() {
        let mut a = vec![det(10., 12., 0.8, 3); LIMIT];
        let b = [det(12., 12., 0.8, 3), det(48., 12., 0.8, 3)];
        a.push(b[1]);
        let pairs = edges([&a, &b, &[], &[]]);
        assert_eq!(pairs.len(), 1);
        assert_eq!((pairs[0].a, pairs[0].b), (0, LIMIT as u16));
        let views = ViewSet::pyramid([64; 4]).unwrap();
        let mut nms = NmsConfig { conf: 0.12, max_det: 1, ..NmsConfig::default() };
        let run =
            |n: &NmsConfig| views.merge(&a, |k| Some(if k == 1 { b.as_slice() } else { &[] }), [64; 2], n);
        assert_eq!(run(&nms).len(), 1);
        nms.conf = 0.3;
        assert!(run(&nms).is_empty());
        nms.multi_label = true;
        nms.conf_inclusive = false;
        assert_eq!(run(&nms).len(), 1);
    }

    #[test]
    fn adaptive_gate_scales_with_the_source_and_keeps_ambiguous_scenes() {
        use crate::tta::paired::needs_detail;
        let keep = |p, w, side| needs_detail([det(0., w, p, 0); 2].into_iter(), [side, side / 2]);
        assert!(needs_detail(std::iter::empty(), [640, 320]));
        // A box in letterbox padding can clip to a line. It cannot resolve
        // an empty scene or add small-object evidence beside a large box.
        let mut padding = det(0., 32., 0.95, 0);
        padding.bbox.y2 = padding.bbox.y1;
        assert!(needs_detail([padding].into_iter(), [640, 320]));
        assert!(!needs_detail([det(0., 160., 0.7, 0), padding, padding].into_iter(), [640, 320]));
        assert!(keep(0.24, 120., 640));
        assert!(!keep(0.25, 120., 640));
        assert!(keep(0.81, 16., 640));
        assert!(!keep(0.81, 32., 640));
        assert!(keep(0.81, 32., 1280));
        let dim = det(0., 1., 0.10, 1);
        assert!(!needs_detail([det(0., 160., 0.7, 0), dim, dim, dim, dim].into_iter(), [640, 320]));
        assert!(ViewSet::adaptive_pyramid([32, 64, 96, 96]).is_err());
    }

    #[test]
    fn adaptive_pair_thresholds_and_slots_are_in_original_pixels() {
        let sizes = [576, 640, 832, 1152];
        let views = ViewSet::adaptive_pair(sizes).unwrap();
        assert!(ViewSet::adaptive_pair([576, 832, 832, 1152]).is_err());
        assert!(ViewSet::adaptive_pair([640, 576, 832, 1152]).is_err());
        let choose =
            |w, score, count| views.select(std::iter::repeat_n(det(0., w, score, 0), count), [640, 320]);
        assert_eq!(choose(32., 0.25, 1), Some(1));
        assert_eq!(choose(32., 0.25, 8), Some(2));
        assert_eq!(choose(32., 0.25, 9), Some(3));
        assert_eq!(choose(192., 0.249, 1), Some(3));
        assert_eq!(choose(0., 1., 1), Some(3));
        assert_eq!(choose(32., 0.9, 0), Some(3));
        let a = [det(12., 112., 0.8, 0)];
        let b = [det(10., 120., 0.75, 0)];
        let nms = NmsConfig { conf: 0., ..NmsConfig::default() };
        for slot in 1..4 {
            let mut active = [576, 0, 0, 0];
            active[slot] = sizes[slot];
            let mut obs: Observations<'_> = [&a, &[], &[], &[]];
            obs[slot] = &b;
            let reference = refine_active(obs, sizes, [640, 320], active);
            assert_eq!(reference.len(), 1);
            assert_eq!(views.merge(&a, |k| (k == slot).then_some(b.as_slice()), [640, 320], &nms), reference);
        }
    }

    #[test]
    fn adaptive_gate_distinguishes_an_omitted_scale_from_a_missed_object() {
        let a = [det(12., 112., 0.8, 3)];
        let obs = [a.as_slice(), &a, &a, &[]];
        let kept = collect(obs, [640, 640, 640, 0], [640, 427], |_, _| {});
        let missed = fuse(obs, [640, 640, 640, 1280], [640, 427]);
        assert_eq!(kept.len(), 1);
        assert!((kept[0].score - 0.8).abs() < 1e-6);
        assert!(kept[0].score > missed[0].score + 0.1);
        let sides = [640, 640, 640, 1280];
        let adapt = ViewSet::adaptive_pyramid(sides).unwrap();
        let nms = NmsConfig { conf: 0., ..NmsConfig::default() };
        let short = adapt.merge(&a, |k| (k != 3).then_some(a.as_slice()), [640, 427], &nms);
        let full = adapt.merge(&a, |k| Some(obs[k]), [640, 427], &nms);
        assert_eq!(full, refine_active(obs, sides, [640, 427], sides));
        assert_eq!(short, refine_active(obs, sides, [640, 427], [640, 640, 640, 0]));
        assert_ne!(short, full);
    }
}
