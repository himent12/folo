//! Classification metrics.

use serde::{Deserialize, Serialize};

use super::result::top_classes;

/// Accuracy of one class.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassifyClassReport {
    /// Class id.
    pub class: u32,
    /// Images of this class.
    pub images: usize,
    /// Share of them given the right class (the class's recall).
    pub top1_acc: f64,
    /// Share of them with the right class among the five best.
    pub top5_acc: f64,
}

/// Metrics over a set of images. Shares are in `0..=1`, and 0 when there are no images.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassifyReport {
    /// Images seen.
    pub images: usize,
    /// Share of images given the right class.
    pub top1_acc: f64,
    /// Share of images with the right class among the five best.
    pub top5_acc: f64,
    /// Mean of the classes' top-1 accuracy, over classes with images. Unlike [`ClassifyReport::top1_acc`] it does not
    /// favour frequent classes.
    pub mean_class_acc: f64,
    /// The classes that have images.
    pub classes: Vec<ClassifyClassReport>,
    /// `confusion[truth][predicted]`: number of images.
    pub confusion: Vec<Vec<usize>>,
}

/// Collects predictions and measures them.
#[derive(Clone, Debug)]
pub struct ClassifyEvaluator {
    /// `[truth · nc + predicted]`.
    confusion: Vec<usize>,
    /// Images of each class with the truth among the five best.
    top5: Vec<usize>,
}

impl ClassifyEvaluator {
    /// An evaluator for `num_classes` classes.
    pub fn new(num_classes: usize) -> Self {
        ClassifyEvaluator { confusion: vec![0; num_classes * num_classes], top5: vec![0; num_classes] }
    }

    /// Adds one image from its class scores: logits or probabilities. Panics when the numbers of classes differ.
    pub fn add_image(&mut self, scores: &[f32], label: u32) {
        let (nc, truth) = (self.top5.len(), label as usize);
        assert!(scores.len() == nc && truth < nc, "scores and label must fit {nc} classes");
        let top = top_classes(scores, 5);
        self.confusion[truth * nc + top[0] as usize] += 1;
        self.top5[truth] += top.contains(&label) as usize;
    }

    /// Adds everything `other` has seen.
    pub fn merge(&mut self, other: &ClassifyEvaluator) {
        assert_eq!(self.top5.len(), other.top5.len(), "evaluators for different numbers of classes");
        self.confusion.iter_mut().zip(&other.confusion).for_each(|(a, b)| *a += b);
        self.top5.iter_mut().zip(&other.top5).for_each(|(a, b)| *a += b);
    }

    /// The metrics so far.
    pub fn compute(&self) -> ClassifyReport {
        let nc = self.top5.len();
        let share = |n: usize, of: usize| if of == 0 { 0.0 } else { n as f64 / of as f64 };
        let confusion: Vec<Vec<usize>> = self.confusion.chunks(nc.max(1)).map(<[usize]>::to_vec).collect();
        let correct: usize = (0..nc).map(|c| confusion[c][c]).sum();
        let images: usize = self.confusion.iter().sum();
        let classes: Vec<ClassifyClassReport> = (0..nc)
            .filter_map(|c| {
                let n: usize = confusion[c].iter().sum();
                (n > 0).then(|| ClassifyClassReport {
                    class: c as u32,
                    images: n,
                    top1_acc: share(confusion[c][c], n),
                    top5_acc: share(self.top5[c], n),
                })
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
