//! Causal refinement of anticipated boxes from one autoregressive trajectory.
//! Uses only decoded detections. No frame readback, training, or track IDs.

use folo_vision::{boxes::Xyxy, nms::Detection};

use crate::error::{Result, ensure_omni};

const LIMIT: usize = 64;

/// Post-NMS readout for a single sequence of anticipated detections.
///
/// Feed steps in order, including empty steps. Use a separate instance for
/// each trajectory or batch lane, and [reset](Self::reset) after a real
/// observation or before starting another forecast. The first step seeds
/// the history. Later steps smooth the inferred size and make a bounded
/// allowance for localization error. Scores can only decrease.
///
/// This is a heuristic ranking and geometry adjustment. It supplies no
/// statistical coverage guarantee. Use it on raw future detections, before
/// any other horizon adjustment. It does not alter the rollout engine.
#[derive(Clone, Debug, Default)]
pub struct ForecastBoxFilter {
    age: usize,
    previous: Vec<Estimate>,
    next: Vec<Estimate>,
}

impl ForecastBoxFilter {
    /// Forget the trajectory and reuse the allocated buffers.
    pub fn reset(&mut self) {
        self.previous.clear();
        self.next.clear();
        self.age = 0;
    }

    /// Refine one frame in place. Return all input boxes, ordered by
    /// descending score. Apply the desired confidence cutoff again after
    /// calling this method. Clip the result to the image when displaying it.
    ///
    /// At most the first 64 boxes by input score exchange information with
    /// the previous frame. Other boxes receive the unsupported score factor
    /// and retain their geometry. Matching is class-specific, with ties in
    /// previous input order. Invalid boxes or scores return an error before
    /// changing the slice or advancing the trajectory.
    pub fn update(&mut self, boxes: &mut [Detection]) -> Result<()> {
        ensure_omni!(
            boxes.iter().all(|d| valid(d.bbox) && (0.0..=1.0).contains(&d.score)),
            "forecast boxes need finite, positive-area geometry and scores in [0, 1]"
        );
        let descending = |a: &Detection, b: &Detection| b.score.total_cmp(&a.score);
        if !boxes.is_sorted_by(|a, b| !descending(a, b).is_gt()) {
            boxes.sort_by(descending);
        }
        let (head, tail) = boxes.split_at_mut(boxes.len().min(LIMIT));
        self.next.clear();
        self.next.reserve(head.len());
        // A constant component and a mixture of exponential decay rates.
        // Keeping a floor avoids a time after which even perfect, stationary
        // detections would all fail a 0.25 threshold.
        let age = self.age as f64;
        let factor = (24.0 + age) / (24.0 + 3.0 * age);
        for d in &mut *head {
            let mut state = Estimate::from_detection(*d);
            if self.age > 0 {
                state.correct(d, &self.previous, factor);
            }
            self.next.push(state);
        }
        if self.age > 0 {
            // Even the lowest possible head multiplier is the tail
            // multiplier. Thus only the head can change relative order.
            for d in tail {
                d.score = (f64::from(d.score) * 0.75 * factor) as f32;
            }
            head.sort_by(descending);
        }
        std::mem::swap(&mut self.next, &mut self.previous);
        self.age = self.age.saturating_add(1);
        Ok(())
    }
}

fn valid(b: Xyxy) -> bool {
    b.x1 < b.x2 && b.y1 < b.y2 && b.to_array().into_iter().all(f32::is_finite)
}

// Use f64 so extreme but finite f32 coordinates can be subtracted,
// normalized by very small box widths and squared without overflow.
#[derive(Clone, Copy, Debug)]
struct Axis {
    center: f64,
    width: f64,
}

impl Axis {
    fn new(lo: f32, hi: f32) -> Self {
        let (lo, hi) = (f64::from(lo), f64::from(hi));
        Self { center: (lo + hi) * 0.5, width: hi - lo }
    }

    // Mean squared displacement of the two edges, normalized by mean width.
    fn error(self, prev: Self) -> f64 {
        let dc = self.center - prev.center;
        let dr = 0.5 * (self.width - prev.width);
        let mean = 0.5 * (self.width + prev.width);
        (dc * dc + dr * dr) / (mean * mean)
    }

    fn adjust(&mut self, prev: Self, support: f64, scale: f64) -> (f32, f32) {
        let w = self.width;
        let offset = (prev.center - self.center).clamp(-0.5 * w, 0.5 * w);
        self.center += 0.125 * support * offset;
        self.width = (w + 0.75 * support * (prev.width - w)).clamp(0.8 * w, 1.25 * w);
        // Only the emitted interval expands. Feeding it back would let
        // the allowance for uncertainty grow even on a stationary sequence.
        let r = 0.5 * (scale * self.width).min(1.5 * w);
        ((self.center - r) as f32, (self.center + r) as f32)
    }
}

#[derive(Clone, Copy, Debug)]
struct Estimate {
    x: Axis,
    y: Axis,
    class: u32,
    root_score: f64,
}

impl Estimate {
    fn from_detection(d: Detection) -> Self {
        Self {
            x: Axis::new(d.bbox.x1, d.bbox.x2),
            y: Axis::new(d.bbox.y1, d.bbox.y2),
            class: d.class,
            root_score: f64::from(d.score).sqrt(),
        }
    }

    fn correct(&mut self, d: &mut Detection, previous: &[Self], factor: f64) {
        let (mut best, mut q) = (*self, 0.0);
        for &prev in previous {
            if prev.class != self.class {
                continue;
            }
            let energy = self.x.error(prev.x) + self.y.error(prev.y);
            let weight = prev.root_score / (1.0 + 2.0 * energy);
            if weight > q {
                (best, q) = (prev, weight);
            }
        }
        let p = f64::from(d.score);
        let scale = 1.0 + 0.25 * (1.0 - (p * q).sqrt()).sqrt();
        let (x1, x2) = self.x.adjust(best.x, q, scale);
        let (y1, y2) = self.y.adjust(best.y, q, scale);
        let bbox = Xyxy::new(x1, y1, x2, y2);
        if valid(bbox) {
            d.bbox = bbox;
        }
        // Carry local evidence. Applying age to this state would compound
        // the temporal discount at every step.
        let local = p * (0.75 + 0.25 * q);
        self.root_score = local.sqrt();
        d.score = (local * factor) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(cx: f32, score: f32, class: u32) -> Detection {
        Detection { bbox: Xyxy::new(cx - 4., 0., cx + 4., 12.), score, class }
    }

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 2e-6, "got {a} expected {b}");
    }

    #[test]
    fn first_step_is_exact_and_ties_use_the_previous_raw_order() -> Result<()> {
        let mut filter = ForecastBoxFilter::default();
        let original = [det(-2., 1., 1), det(2., 1., 1), det(0., 1., 2)];
        let mut first = original;
        filter.update(&mut first)?;
        assert_eq!(first, original);

        // The class-2 match is exact. The two class-1 matches have identical
        // scores and normalized squared edge error (2/8)^2.
        let mut second = [det(0., 1., 1), det(0., 1., 2)];
        filter.update(&mut second)?;
        assert_eq!(second[0].class, 2);
        assert_eq!(second[0].bbox, original[2].bbox);
        close(second[0].score, 25. / 27.);
        let q = 8.0_f32 / 9.;
        let local = (3. + q) * 0.25;
        close(second[1].bbox.center().0, -q / 4.);
        close(second[1].bbox.width(), 8. + 2. * (1. - q.sqrt()).sqrt());
        close(second[1].score, local * 25. / 27.);

        // The third step sees the filtered center, the unexpanded width,
        // and the local score before horizon decay.
        let mut third = [det(0., 1., 1)];
        filter.update(&mut third)?;
        let support = local.sqrt() / (1. + 2. * (q / 32.).powi(2));
        close(third[0].bbox.center().0, -support * q / 32.);
        close(third[0].score, (3. + support) * 0.25 * 26. / 30.);
        Ok(())
    }

    #[test]
    fn invalid_input_is_atomic_and_empty_frames_or_resets_break_association() -> Result<()> {
        let mut filter = ForecastBoxFilter::default();
        let original = det(0., 1., 2);
        filter.update(&mut [original])?;
        for bad in [
            det(1., f32::NAN, 1),
            det(1., 1.1, 1),
            det(f32::INFINITY, 1., 1),
            Detection { bbox: Xyxy::default(), ..original },
        ] {
            let mut invalid = [det(0., 0.3, 1), original, bad];
            assert!(filter.update(&mut invalid).is_err());
            assert_eq!(invalid[0].score, 0.3);
        }
        filter.update(&mut [])?;
        let mut box_now = [original];
        filter.update(&mut box_now)?;
        close(box_now[0].bbox.width(), 10.);
        close(box_now[0].score, 0.75 * 26. / 30.);
        filter.reset();
        let mut first = [original];
        filter.update(&mut first)?;
        assert_eq!(first, [original]);
        Ok(())
    }

    #[test]
    fn fixed_point_and_uncertain_boxes_do_not_expand_recursively() -> Result<()> {
        let mut filter = ForecastBoxFilter::default();
        for _ in 0..128 {
            let mut boxes = [det(0., 1., 0), det(0., 0.6, 1)];
            filter.update(&mut boxes)?;
            assert_eq!(boxes[0].bbox, det(0., 1., 0).bbox);
            assert!(boxes[0].score > 1. / 3.);
            assert!((8.0..=10.).contains(&boxes[1].bbox.width()));
            assert!(boxes[1].score <= 0.6);
        }
        Ok(())
    }

    #[test]
    fn head_and_tail_stay_sorted_and_only_the_head_votes() -> Result<()> {
        let mut filter = ForecastBoxFilter::default();
        let mut boxes = vec![det(0., 0.8, 1); LIMIT + 4];
        boxes[LIMIT] = det(0., 0.8, 2);
        filter.update(&mut boxes)?;
        // Promote the former tail class. It has no history. The cut between
        // the head and tail is a score tie and the tail keeps its geometry.
        boxes[0] = det(0., 0.8, 2);
        filter.update(&mut boxes)?;
        assert!(boxes.is_sorted_by(|a, b| a.score >= b.score));
        assert_eq!(boxes[LIMIT - 1].class, 2);
        close(boxes[LIMIT - 1].score, 0.8 * 0.75 * 25. / 27.);
        close(boxes[LIMIT - 1].bbox.width(), 10.);
        assert_eq!(boxes[LIMIT].bbox, det(0., 0.8, 2).bbox);
        assert_eq!(boxes[LIMIT].score, boxes[LIMIT - 1].score);
        Ok(())
    }

    #[test]
    fn extreme_shapes_preserve_validity_and_bound_displacement() -> Result<()> {
        let mut filter = ForecastBoxFilter::default();
        let huge = Detection { bbox: Xyxy::new(-f32::MAX, 0., f32::MAX, 1.), ..det(0., 1., 0) };
        let tiny = Detection { bbox: Xyxy::new(0., 0., f32::from_bits(1), 1.), ..huge };
        // With no same-class support the 25% allowance would overflow
        // each endpoint of the huge box. Keep both original axes.
        filter.update(&mut [Detection { class: 1, ..tiny }])?;
        let mut wide = [huge];
        filter.update(&mut wide)?;
        assert_eq!(wide[0].bbox, huge.bbox);
        let mut narrow = [tiny];
        filter.update(&mut narrow)?;
        assert!(valid(narrow[0].bbox));
        // The tiny same-class estimate pulls the width back enough to
        // make both adjusted endpoints representable.
        filter.update(&mut wide)?;
        assert!(valid(wide[0].bbox));
        assert!(wide[0].bbox.x1 > -f32::MAX && wide[0].bbox.x2 < f32::MAX);

        for (width, cx) in [(2., -400.), (4., 0.), (128., 100.), (8., -3.), (2., 9.)] {
            let mut boxes =
                [Detection { bbox: Xyxy::new(cx - width / 2., 0., cx + width / 2., 8.), ..det(0., 0.7, 0) }];
            filter.update(&mut boxes)?;
            let b = boxes[0].bbox;
            assert!((b.center().0 - cx).abs() <= width / 16. + 1e-4);
            assert!(b.width() >= width * 0.8 - 1e-4 && b.width() <= width * 1.5 + 1e-4);
            assert!((0.0..=0.7).contains(&boxes[0].score));
        }
        Ok(())
    }
}
