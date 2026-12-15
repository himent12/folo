//! Synchronous feedback between retained hypotheses of a single class.
//! A weaker neighbor can support an object while losing its own duplicate score.

use super::{Bands, DFL_REPULSE_FLOOR, Xyxy, branch_safe_sigmoid, diou_pos};

const PASSES: usize = 4;
const FAN_IN: usize = 8;
const MIN_DIOU: f64 = 0.375;

#[derive(Clone, Copy, Default)]
struct Edge {
    from: usize,
    support: f64,
    overlap4: f64,
    rank: f64,
}

struct Node {
    base: f64,
    prior: f64,
    strength: f64,
    odds8: f64,
    next: f64,
    edges: [Edge; FAN_IN],
    count: usize,
}

impl Node {
    fn new(base: f64) -> Self {
        let prior = branch_safe_sigmoid(base);
        Self {
            base,
            prior,
            strength: prior.sqrt().sqrt(),
            odds8: (8.0 * base).exp(),
            next: base,
            edges: [Edge::default(); FAN_IN],
            count: 0,
        }
    }

    fn consider(&mut self, from: usize, d: f64, donor: f64) {
        let d3 = d * d * d;
        let rank = d3 * donor.sqrt();
        // Incoming sources arrive in NMS order. Drop the latest of equal weakest links.
        let pos = if self.count < FAN_IN {
            self.count += 1;
            self.count - 1
        } else {
            let mut weakest = 0;
            for k in 1..FAN_IN {
                if self.edges[k].rank <= self.edges[weakest].rank {
                    weakest = k;
                }
            }
            if rank <= self.edges[weakest].rank {
                return;
            }
            self.edges.copy_within(weakest + 1.., weakest);
            FAN_IN - 1
        };
        let ratio = if donor >= self.prior { 1.0 } else { donor / self.prior };
        self.edges[pos] = Edge { from, support: d3 * ratio, overlap4: (d * d) * (d * d), rank };
    }
}

/// Reuse the same storage across all class groups in an image.
#[derive(Default)]
pub(super) struct Feedback {
    nodes: Vec<Node>,
}

impl Feedback {
    pub(super) fn update(&mut self, group: &[usize], boxes: &[Xyxy], logits: &mut [f64]) {
        self.nodes.clear();
        self.nodes.extend(group.iter().map(|&k| Node::new(logits[k])));
        let masks = (group.len() >= 96).then(|| Bands::new(group, boxes, MIN_DIOU as f32));
        let mut linked = false;
        for (i, &k) in group.iter().enumerate().skip(1) {
            let b = boxes[k];
            let area = b.area();
            let inside = masks.as_ref().map(|index| index.query(b));
            for (w, chunk) in group[..i].chunks(64).enumerate() {
                let mut bits = (u64::MAX >> (64 - chunk.len())) & inside.as_ref().map_or(u64::MAX, |f| f(w));
                while bits != 0 {
                    let j = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let c = &boxes[group[j]];
                    if b.x2 <= c.x1 || c.x2 <= b.x1 || b.y2 <= c.y1 || c.y2 <= b.y1 {
                        continue;
                    }
                    let d = diou_pos(&b, area, c).min(1.0);
                    if d > MIN_DIOU {
                        let (a, b) = (self.nodes[i].prior, self.nodes[j].prior);
                        self.nodes[i].consider(j, d, b);
                        self.nodes[j].consider(i, d, a);
                        linked = true;
                    }
                }
            }
        }
        if linked {
            for pass in 0..PASSES {
                self.step(group, logits, pass + 1 == PASSES);
            }
        }
    }

    fn step(&mut self, group: &[usize], logits: &mut [f64], last: bool) {
        // Read a snapshot, always anchoring the next estimate to the initial evidence.
        for (i, &k) in group.iter().enumerate() {
            let node = &self.nodes[i];
            if node.count == 0 {
                continue;
            }
            let (mut support, mut survival) = (0.0, 0.0);
            for edge in &node.edges[..node.count] {
                let sender = &self.nodes[edge.from];
                // sigmoid(8 (z_j-z_i)) via cached exponentials. Use the difference
                // directly if extreme logits push both terms into underflow.
                let denom = node.odds8 + sender.odds8;
                let gate = if denom.is_normal() {
                    sender.odds8 / denom
                } else {
                    branch_safe_sigmoid(8.0 * (logits[group[edge.from]] - logits[k]))
                };
                support += (1.0 - gate) * edge.support;
                survival += gate * (1.0 - sender.strength * edge.overlap4).max(DFL_REPULSE_FLOOR).ln();
            }
            let target = node.base + support.ln_1p().min(2.0) + 4.0 * survival;
            self.nodes[i].next = logits[k] + 0.875 * (target - logits[k]);
        }
        for (&k, node) in group.iter().zip(&mut self.nodes) {
            if node.count == 0 {
                continue;
            }
            logits[k] = node.next;
            if !last {
                node.strength = branch_safe_sigmoid(node.next).sqrt().sqrt();
                node.odds8 = (8.0 * node.next).exp();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::{BoxFusion, ScoreRule, dfl_cgr_diou_scores, dfl_loop_scores};
    use crate::nms::{Detection, NmsConfig, nms_detections};

    // Dense scalar reference. Rebuild the neighborhood by a full sort, then read a
    // snapshot on every pass. No masks, compressed edges or in-place state.
    fn reference(boxes: &[Xyxy], base: &[f64], depth: usize) -> Vec<f64> {
        let prior: Vec<_> = base.iter().copied().map(branch_safe_sigmoid).collect();
        let neighbors: Vec<_> = boxes
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let mut links: Vec<_> = boxes
                    .iter()
                    .enumerate()
                    .filter_map(|(j, c)| {
                        let d = diou_pos(b, b.area(), c).min(1.0);
                        (i != j && d > 0.375).then(|| (j, d, d.powi(3) * prior[j].sqrt()))
                    })
                    .collect();
                links.sort_by(|a, b| b.2.total_cmp(&a.2));
                links.truncate(8);
                links
            })
            .collect();
        let mut z = base.to_vec();
        for _ in 0..depth {
            z = neighbors
                .iter()
                .enumerate()
                .map(|(i, links)| {
                    let (mut s, mut penalty) = (0.0, 0.0);
                    for &(j, d, _) in links {
                        let p = branch_safe_sigmoid(z[j]);
                        let gate = 1.0 / (1.0 + ((z[i] - z[j]) * 8.0).exp());
                        s += (1.0 - gate) * d.powi(3) * (prior[j] / prior[i]).min(1.0);
                        penalty += gate * (1.0 - p.powf(0.25) * d.powi(4)).max(1e-4).ln();
                    }
                    (z[i] + 7.0 * (base[i] + s.ln_1p().min(2.0) + 4.0 * penalty)) / 8.0
                })
                .collect();
        }
        z
    }

    #[test]
    fn four_passes_match_dense_reference_across_mask_words_and_neighbor_ties() {
        let boxes: Vec<_> = (0..137)
            .map(|i| {
                let x = (i % 17) as f32 * 2.0;
                let y = (i % 5) as f32 * 3.0;
                Xyxy::new(x, y, x + 30.0, y + 25.0)
            })
            .collect();
        let group: Vec<_> = (0..boxes.len()).collect();
        let base: Vec<_> = group.iter().map(|&i| (i % 7) as f64 * 0.2 - 0.6).collect();
        let want = reference(&boxes, &base, 4);
        let first = reference(&boxes, &base, 1);
        let mut got = base.clone();
        let mut looped = Feedback::default();
        looped.update(&group, &boxes, &mut got);
        assert!(looped.nodes.iter().all(|node| node.count == 8));
        assert!(want.iter().zip(first).any(|(a, b)| (a - b).abs() > 0.01));
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        }
    }

    #[test]
    fn overlap_supports_the_leader_and_competes_only_within_class() {
        let boxes = [Xyxy::new(0., 0., 100., 100.), Xyxy::new(20., 0., 120., 100.)];
        let candidates = [0, 1];
        let scores = [0.9, 0.5];
        let cfg = NmsConfig {
            conf: 0.,
            iou: 0.78,
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflLoop,
            ..NmsConfig::default()
        };
        let run = |classes: [u32; 2]| {
            let dets = candidates.map(|i| Detection { bbox: boxes[i], score: scores[i], class: classes[i] });
            nms_detections(&dets, &cfg)
        };
        let same = run([0, 0]);
        let separate = run([0, 1]);
        let unary =
            dfl_cgr_diou_scores(&candidates, &boxes, &boxes, &scores, &[0, 1], None, 0.78, None, None);
        assert_eq!(separate.iter().map(|d| d.score).collect::<Vec<_>>(), unary);
        assert_eq!(same.len(), 2);
        assert!(same[0].score > unary[0] && same[1].score < unary[1]);
        assert_eq!([same[0].bbox, same[1].bbox], boxes);
        let reversed =
            dfl_loop_scores(&[1, 0], &boxes, &[boxes[1], boxes[0]], &scores, &[0, 0], None, 0.78, None, None);
        assert_eq!(reversed, [same[1].score, same[0].score]);
    }

    #[test]
    fn sebf_can_connect_two_previously_isolated_detections() {
        // The last proposal is suppressed by the first. SEBF moves the first
        // toward the second just enough to cross the graph's DIoU cutoff.
        let run = |fusion, other_class| {
            let proposal =
                |x, score, class| Detection { bbox: Xyxy::new(x, 0., x + 100., 100.), score, class };
            let dets = [proposal(0., 0.9, 0), proposal(40.5, 0.7, other_class), proposal(4., 0.65, 0)];
            let cfg =
                NmsConfig { conf: 0., iou: 0.78, fusion, score: ScoreRule::DflLoop, ..NmsConfig::default() };
            let kept = nms_detections(&dets, &cfg);
            assert_eq!(kept.len(), 2);
            kept
        };
        let isolated = run(BoxFusion::None, 1);
        let raw = run(BoxFusion::None, 0);
        let fused = run(BoxFusion::Sebf, 0);
        let d = |v: &[Detection]| diou_pos(&v[0].bbox, v[0].bbox.area(), &v[1].bbox);
        assert!(d(&raw) < MIN_DIOU && d(&fused) > MIN_DIOU);
        assert_eq!(raw[0].score, isolated[0].score);
        assert_eq!(raw[1].score, isolated[1].score);
        assert!(fused[0].score > raw[0].score && fused[1].score < raw[1].score);
    }

    #[test]
    fn near_zero_donors_use_logit_differences_without_nan() {
        let b = Xyxy::new(0., 0., 1., 1.);
        let boxes = [b; 3];
        let mut logits = [-96., -96.1, -95.9];
        let expected = reference(&boxes, &logits, 4);
        Feedback::default().update(&[0, 1, 2], &boxes, &mut logits);
        for (got, want) in logits.iter().zip(expected) {
            assert!((got - want).abs() < 1e-10, "{got} vs {want}");
        }
        // Even the unscaled starting probabilities may underflow when an
        // external caller supplies exceptionally high finite entropy.
        let scores = dfl_loop_scores(
            &[0, 1, 2],
            &boxes,
            &boxes,
            &[0.1; 3],
            &[0; 3],
            None,
            0.78,
            Some(&|_| 2_000.),
            None,
        );
        assert_eq!(scores, [0.0; 3]);
    }

    #[test]
    fn identical_ties_stay_symmetric_and_invalid_inputs_do_not_spread() {
        let b = Xyxy::new(0., 0., 1., 1.);
        let bad = Xyxy::new(f32::NAN, 0., 1., 1.);
        let got = dfl_loop_scores(
            &[0, 1, 2, 3],
            &[b, b, b, bad],
            &[b, b, b, bad],
            &[1., 1., f32::NAN, 0.5],
            &[0; 4],
            None,
            0.78,
            Some(&|_| f32::NAN),
            Some(&|_| 0.),
        );
        assert_eq!(got[0], got[1]);
        assert!(got[0].is_finite() && (0.0..=1.0).contains(&got[0]));
        assert!(got[2].is_nan() && got[3].is_finite());
        let s = ScoreRule::DflLoop;
        assert_eq!(s.as_str(), "dfl-loop");
        assert_eq!(serde_json::to_string(&s).unwrap(), r#""dfl-loop""#);
        assert_eq!(serde_json::from_str::<ScoreRule>(r#""dfl-loop""#).unwrap(), s);
        assert!(s.is_calibrated() && s.wants_dfl_entropy() && s.wants_strides() && !s.wants_bin_precisions());
    }
}
