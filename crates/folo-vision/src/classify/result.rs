//! What a classifier says about one image.

use std::sync::Arc;

/// Class probabilities of one image, with the best classes picked out.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassificationResult {
    /// The most likely class.
    pub top1: u32,
    /// The five most likely classes (all of them when there are fewer), best first. Equal classes are in id order.
    pub top5: Vec<u32>,
    /// Probability of each class. They add up to 1.
    pub probs: Vec<f32>,
    /// Class names, by id.
    pub class_names: Arc<[String]>,
}

impl ClassificationResult {
    /// The result for one image from its class scores: probabilities, one per name.
    pub fn new(probs: Vec<f32>, class_names: Arc<[String]>) -> Self {
        assert!(!probs.is_empty() && probs.len() == class_names.len(), "one probability per class name");
        let top5 = top_classes(&probs, 5);
        ClassificationResult { top1: top5[0], top5, probs, class_names }
    }

    /// Name of the most likely class.
    pub fn top1_name(&self) -> &str {
        &self.class_names[self.top1 as usize]
    }

    /// Probability of the most likely class.
    pub fn top1_prob(&self) -> f32 {
        self.probs[self.top1 as usize]
    }

    /// `(name, probability)` of the five most likely classes, best first.
    pub fn top5_named(&self) -> impl Iterator<Item = (&str, f32)> {
        self.top5.iter().map(|&c| (self.class_names[c as usize].as_str(), self.probs[c as usize]))
    }
}

/// The `k` classes with the highest scores, best first; equal scores in id order, NaN last.
pub(super) fn top_classes(scores: &[f32], k: usize) -> Vec<u32> {
    let rank = |c: &u32| {
        let s = scores[*c as usize];
        if s.is_nan() { f32::NEG_INFINITY } else { s }
    };
    let order = |a: &u32, b: &u32| rank(b).total_cmp(&rank(a)).then(a.cmp(b));
    let mut ids: Vec<u32> = (0..scores.len() as u32).collect();
    if k < ids.len() {
        ids.select_nth_unstable_by(k, order);
        ids.truncate(k);
    }
    ids.sort_unstable_by(order);
    ids
}
