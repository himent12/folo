//! Classification metrics.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::result::top_classes;

/// Most classes for which [`ClassifyReport::confusion`] is filled in: 128 MiB of counts.
const MAX_CONFUSION_CLASSES: usize = 4096;

pub_structs! {
    /// Accuracy of one class.
    #[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
    pub struct ClassifyClassReport {
        pub class: u32 => "Class id.", pub images: usize => "Images of this class.",
        pub top1_acc: f64 => "Share of them given the right class (the class's recall).",
        pub top5_acc: f64 => "Share of them with the right class among the five best.",
    }
    /// Metrics over a set of images. Shares are in `0..=1`, and 0 when there are no images.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct ClassifyReport {
        pub images: usize => "Images seen.", pub top1_acc: f64 => "Share of images given the right class.",
        pub top5_acc: f64 => "Share of images with the right class among the five best.",
        pub mean_class_acc: f64 => "Mean of the classes' top-1 accuracy, over classes with images. Unlike [`ClassifyReport::top1_acc`] it does not favour frequent classes.",
        pub classes: Vec<ClassifyClassReport> => "The classes that have images.",
        pub confusion: Vec<Vec<usize>> => "`confusion[truth][predicted]`: number of images. Empty with more than 4096 classes, for which the table would not fit in memory.",
    }
}

/// Collects predictions and measures them.
#[derive(Clone, Debug)]
pub struct ClassifyEvaluator {
    /// Images by `(truth, predicted)`.
    confusion: BTreeMap<(u32, u32), usize>,
    /// Images of each class with the truth among the five best.
    top5: Vec<usize>,
}

impl ClassifyEvaluator {
    /// An evaluator for `num_classes` classes.
    pub fn new(num_classes: usize) -> Self {
        ClassifyEvaluator { confusion: BTreeMap::new(), top5: vec![0; num_classes] }
    }

    /// Adds one image from its class scores: logits or probabilities. Panics when the numbers of classes differ.
    pub fn add_image(&mut self, scores: &[f32], label: u32) {
        let (nc, truth) = (self.top5.len(), label as usize);
        assert!(scores.len() == nc && truth < nc, "scores and label must fit {nc} classes");
        let top = top_classes(scores, 5);
        *self.confusion.entry((label, top[0])).or_default() += 1;
        self.top5[truth] += top.contains(&label) as usize;
    }

    /// Adds everything `other` has seen. Panics when the numbers of classes differ.
    pub fn merge(&mut self, other: &ClassifyEvaluator) {
        assert_eq!(self.top5.len(), other.top5.len(), "evaluators for different numbers of classes");
        other.confusion.iter().for_each(|(k, n)| *self.confusion.entry(*k).or_default() += n);
        self.top5.iter_mut().zip(&other.top5).for_each(|(a, b)| *a += b);
    }

    /// The metrics so far.
    pub fn compute(&self) -> ClassifyReport {
        let nc = self.top5.len();
        let share = |n: usize, of: usize| if of == 0 { 0.0 } else { n as f64 / of as f64 };
        let side = if nc <= MAX_CONFUSION_CLASSES { nc } else { 0 };
        let mut confusion = vec![vec![0; side]; side];
        // Of each class: its images, and those given the right class.
        let mut counts = vec![(0, 0); nc];
        for (&(truth, predicted), &n) in &self.confusion {
            let (truth, predicted) = (truth as usize, predicted as usize);
            counts[truth].0 += n;
            counts[truth].1 += if truth == predicted { n } else { 0 };
            if side > 0 {
                confusion[truth][predicted] = n;
            }
        }
        let (images, correct) = counts.iter().fold((0, 0), |(n, right), c| (n + c.0, right + c.1));
        let classes: Vec<ClassifyClassReport> = (0..nc)
            .filter(|&c| counts[c].0 > 0)
            .map(|c| ClassifyClassReport {
                class: c as u32,
                images: counts[c].0,
                top1_acc: share(counts[c].1, counts[c].0),
                top5_acc: share(self.top5[c], counts[c].0),
            })
            .collect();
        let mean_class_acc = classes.iter().map(|c| c.top1_acc).sum::<f64>() / classes.len().max(1) as f64;
        ClassifyReport {
            images,
            top1_acc: share(correct, images),
            top5_acc: share(self.top5.iter().sum(), images),
            mean_class_acc,
            classes,
            confusion,
        }
    }
}
