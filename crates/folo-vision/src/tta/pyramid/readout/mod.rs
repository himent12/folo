//! Calibrate a four-view hypothesis using the other frozen hypotheses in this image.
//! The score and the four edge adjustments are independent reads of the same snapshot.

use super::{Detection, Group, LIMIT, Observations, VIEWS, Xyxy};
use crate::boxes::box_iou;

mod features;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod fit;
#[cfg(test)]
mod tests;
mod weights;

const SENDERS: usize = 32;
const UNITS: usize = 16;
const FLOOR: f32 = 0.001;
const FULL: f32 = 0.010;

struct Readout<const N: usize> {
    center: [f32; N],
    gain: [f32; N],
    projection: [[f32; UNITS]; N],
    bias: [f32; UNITS],
    response: [f32; UNITS],
    intercept: f32,
}

impl<const N: usize> Readout<N> {
    fn apply(&self, input: [f32; N]) -> f32 {
        let mut h = self.bias;
        for (i, x) in input.into_iter().enumerate() {
            let a = ((x - self.center[i]) * self.gain[i]).clamp(-4., 4.);
            for (y, w) in h.iter_mut().zip(&self.projection[i]) {
                *y += a * w;
            }
        }
        let mut y = self.intercept;
        for (z, w) in h.into_iter().zip(self.response) {
            y += w * (z / (1. + (-z).exp()));
        }
        y
    }
}

#[derive(Clone, Copy)]
struct Proposal {
    index: usize,
    d: Detection,
    group: Option<Group>,
}

struct Scene {
    proposals: Vec<Proposal>,
    log_scale: f32,
    offset: [f32; VIEWS],
    size: [u32; 2],
}

impl Scene {
    fn new(out: &[Detection], groups: &[(usize, Group)], size: [u32; 2], sides: [u32; VIEWS]) -> Self {
        // Select the prefix without rearranging the output. Original order breaks ties.
        let mut order: Vec<_> = (0..out.len()).collect();
        let cmp = |&a: &usize, &b: &usize| out[b].score.total_cmp(&out[a].score).then(a.cmp(&b));
        if order.len() > LIMIT {
            order.select_nth_unstable_by(LIMIT, cmp);
            order.truncate(LIMIT);
        }
        order.sort_unstable_by(cmp);
        let proposals = order
            .into_iter()
            .map(|index| {
                let group = groups.binary_search_by_key(&index, |&(id, _)| id).ok().map(|i| groups[i].1);
                Proposal { index, d: out[index], group }
            })
            .collect();
        let pivot = 112. * size[0].max(size[1]).max(1) as f32;
        let log_scale = sides.iter().map(|&v| (v as f32 / pivot).ln()).sum::<f32>() * 0.25;
        let lengths = sides.map(|s| (s as f32).ln());
        let mean = lengths.iter().sum::<f32>() * 0.25;
        Self { proposals, log_scale, offset: lengths.map(|s| s - mean), size }
    }

    fn refine(&self, out: &mut [Detection], views: Observations<'_>) {
        for (i, &Proposal { index, d, .. }) in self.proposals.iter().enumerate() {
            let Some(input) = self.input(i, views) else { continue };
            let fade = ((d.score - FLOOR) / (FULL - FLOOR)).min(1.);
            let residual = weights::SCORE.apply(input.quality(self.offset));
            let shift = fade * (0.875 * residual + 1.).clamp(-1.25, 1.25);
            // Apply a log-odds shift without taking the log of the prior.
            // This leaves an exact one unchanged and keeps every score finite.
            let num = f64::from(d.score) * f64::from(shift).exp();
            let score = (num / (num + (1. - f64::from(d.score)))) as f32;
            let [x, y, u, v] = d.bbox.to_array();
            let (w, h) = (u - x, v - y);
            let [left, top, right, bottom] = std::array::from_fn(|k| {
                let z = weights::EDGE.apply(input.edge(k));
                fade * (z / 20.).clamp(-0.0625, 0.0625)
            });
            let bbox = Xyxy::new(x - left * w, y - top * h, u + right * w, v + bottom * h)
                .clip(self.size[0] as f32, self.size[1] as f32);
            if score.is_finite() && bbox.x1 < bbox.x2 && bbox.y1 < bbox.y2 {
                out[index] = Detection { bbox, score, ..d };
            }
        }
    }
}

pub(super) fn refine(
    out: &mut [Detection],
    groups: &[(usize, Group)],
    views: Observations<'_>,
    sides: [u32; VIEWS],
    size: [u32; 2],
) {
    Scene::new(out, groups, size, sides).refine(out, views);
}
