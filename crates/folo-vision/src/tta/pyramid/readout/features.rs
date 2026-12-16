//! Features use relative lengths, same-class comparisons and a shared frame of
//! reference for all four edges. No class ID is passed to either network.
use super::{FLOOR, Observations, Proposal, SENDERS, Scene, VIEWS, box_iou};
use crate::tta::pyramid::ABSENT;

#[derive(Default, Clone, Copy)]
pub(super) struct View {
    pub score: f32,
    pub agreement: f32,
    pub rank: f32,
    // Outward displacement from the merged rectangle, relative to width or height.
    pub delta: [f32; 4],
}

pub(super) struct Input {
    pub prior: f32,
    pub lengths: [f32; 2],
    pub views: [View; VIEWS],
    pub n: f32,
    pub rank: f32,
    pub best: f32,
    pub border: [f32; 4],
    pub competition: [f32; 22],
}

#[derive(Default)]
struct Competition {
    ahead: f32,
    max_iou: f32,
    max_weighted: f32,
    max_covered: f32,
    max_inside: f32,
    mass: f32,
    squared: f32,
    covered: f32,
    inside: f32,
    score: f32,
    overlap: f32,
    support: f32,
}

impl Scene {
    // All receivers compare against the same top 32 senders. A different-label
    // alternative can be evidence of ambiguity even with perfect localization.
    fn competition(&self, i: usize) -> [f32; 22] {
        let d = self.proposals[i].d;
        let b = d.bbox;
        let mut groups = [Competition::default(), Competition::default()];
        for (k, &Proposal { d: other, group, .. }) in self.proposals.iter().take(SENDERS).enumerate() {
            if i == k {
                continue;
            }
            let slot = &mut groups[usize::from(other.class != d.class)];
            if k < i {
                slot.ahead += 1.;
            }
            let p = other.bbox;
            let x = b.x2.min(p.x2) - b.x1.max(p.x1);
            let y = b.y2.min(p.y2) - b.y1.max(p.y1);
            if x <= 0. || y <= 0. {
                continue;
            }
            let covered = x * y / b.area();
            let inside = x * y / p.area();
            let iou = box_iou(&b, &p);
            let z = other.score / (d.score + other.score);
            if z * iou > slot.max_weighted {
                slot.score = other.score;
                slot.overlap = iou;
                slot.support = group.map_or(1, |g| g.iter().filter(|&&e| e != ABSENT).count()) as f32;
            }
            slot.max_iou = slot.max_iou.max(iou);
            slot.max_weighted = slot.max_weighted.max(z * iou);
            slot.max_covered = slot.max_covered.max(z * covered);
            slot.max_inside = slot.max_inside.max(z * inside);
            slot.mass += iou * other.score;
            slot.squared += iou * iou * z;
            slot.covered += covered * z;
            slot.inside += inside * z;
        }
        let [a, b] = groups;
        [
            a.ahead,
            a.max_iou,
            a.max_weighted,
            a.max_covered,
            a.max_inside,
            a.mass,
            a.squared,
            a.covered,
            a.inside,
            a.score,
            a.overlap,
            a.support,
            b.max_iou,
            b.max_weighted,
            b.max_covered,
            b.max_inside,
            b.mass,
            b.squared,
            b.covered,
            b.inside,
            b.score,
            b.overlap,
        ]
    }

    pub(super) fn input(&self, i: usize, views: Observations<'_>) -> Option<Input> {
        let Proposal { d, group, .. } = self.proposals[i];
        let b = d.bbox;
        if !(d.score > FLOOR && d.score <= 1. && b.area().is_normal()) {
            return None;
        }
        let w = b.width().max(1e-5);
        let h = b.height().max(1e-5);
        let mut samples = [View::default(); VIEWS];
        let mut n = 0.;
        for (v, j) in group?.into_iter().enumerate() {
            if j == ABSENT {
                continue;
            }
            let s = views[v][j as usize];
            let p = s.bbox;
            samples[v] = View {
                score: s.score,
                agreement: box_iou(&p, &b),
                rank: (f32::from(j) + 1.).ln(),
                delta: [(b.x1 - p.x1) / w, (b.y1 - p.y1) / h, (p.x2 - b.x2) / w, (p.y2 - b.y2) / h],
            };
            n += 1.;
        }
        let [sw, sh] = self.size.map(|s| s as f32);
        Some(Input {
            prior: d.score,
            lengths: [w.ln() + self.log_scale, h.ln() + self.log_scale],
            views: samples,
            n,
            rank: (i as f32 + 1.).ln(),
            best: self.proposals[0].d.score,
            border: [b.x1 / w, b.y1 / h, (sw - b.x2) / w, (sh - b.y2) / h],
            competition: self.competition(i),
        })
    }
}

fn logit(x: f32) -> f32 {
    x.max(1e-6).ln() - (1. - x).max(1e-6).ln()
}

impl Input {
    pub(super) fn quality(&self, offsets: [f32; VIEWS]) -> [f32; 50] {
        let mean = |a: [f32; 4]| a.iter().sum::<f32>() / self.n;
        let seen = |i: usize| self.views[i].score > 0.;
        let observed = |a: [f32; 4]| std::array::from_fn(|i| if seen(i) { a[i] } else { 0. });
        let deviation = |a: [f32; 4], m: f32| mean(observed(a.map(|x| (x - m) * (x - m)))).sqrt();
        let min = |a: [f32; 4]| a.into_iter().reduce(f32::min).unwrap();
        let low = |a: [f32; 4]| min(std::array::from_fn(|i| if seen(i) { a[i] } else { 1. }));
        let max = |a: [f32; 4]| a.into_iter().reduce(f32::max).unwrap();
        let [x, y] = self.lengths;
        let scores = self.views.map(|s| s.score);
        let agreements = self.views.map(|s| s.agreement);
        let logits = observed(scores.map(logit));
        let pos = self.border.map(|q| q.clamp(-0.5, 1.));
        let u = mean(scores);
        let ell = mean(logits);
        let scale = mean(observed(offsets));
        let cov = mean(std::array::from_fn(|i| scores[i] * offsets[i])) - u * scale;
        let mut center = 0.;
        let mut size = 0.;
        let mut expansion = 0.;
        let mut peak = 0f32;
        for s in &self.views {
            let [l, t, r, b] = s.delta;
            center += (l - r).abs() + (t - b).abs();
            size += (l + r).abs() + (t + b).abs();
            expansion += (l + r) + (t + b);
            peak = peak.max(max(s.delta.map(f32::abs)));
        }
        let mut row = [0.; 50];
        row[..28].copy_from_slice(&[
            self.prior,
            logit(self.prior),
            0.5 * (x + y),
            (x - y).abs(),
            x.max(y),
            x.min(y),
            self.n,
            max(scores),
            low(scores),
            u,
            deviation(scores, u),
            mean(agreements),
            low(agreements),
            mean(self.views.map(|s| s.rank)),
            ell,
            deviation(logits, ell),
            logit(max(scores)),
            scale,
            cov,
            center / self.n,
            size / self.n,
            peak,
            expansion / self.n,
            self.rank,
            self.best,
            min(pos),
            min(pos.map(f32::abs)),
            pos.iter().filter(|&&q| q < 1. / 64.).count() as f32,
        ]);
        row[28..].copy_from_slice(&self.competition);
        row
    }

    // Rotate the four displacement vectors into own, opposite and transverse
    // coordinates. The same 16 units predict all four sides.
    pub(super) fn edge(&self, k: usize) -> [f32; 31] {
        let mut row = [0.; 31];
        row[0] = self.prior;
        row[1] = self.n * 0.25;
        let mut sq = 0.;
        let mut own = 0.;
        let mut opposite = 0.;
        for (i, s) in self.views.iter().enumerate() {
            row[2 + i] = s.score;
            row[6 + i] = s.agreement;
            row[10 + i] = s.rank * 0.25;
            let d = s.delta;
            let (a, b) = (d[k], d[k ^ 2]);
            own += a;
            opposite += b;
            sq += a * a;
            row[19 + i] = 10. * a;
            row[23 + i] = 10. * b;
            row[27 + i] = 5. * (d[k ^ 1] + d[k ^ 3]);
        }
        row[14] = self.lengths[k % 2];
        row[15] = self.lengths[1 - k % 2];
        row[16] = 10. * (own / self.n);
        row[17] = 10. * (sq / self.n).sqrt();
        row[18] = 10. * (opposite / self.n);
        row
    }
}
