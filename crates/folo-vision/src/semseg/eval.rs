//! IoU and accuracy of class masks from a confusion matrix.

use folo_data::dataset::semseg::ClassMask;
use folo_data::dataset::task::Unreadable;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Pixels per task. Counting is about as fast as reading the masks from memory.
const CHUNK: usize = 1 << 17;

pub_structs! {
    /// The result for one class.
    #[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
    pub struct ClassIou {
        pub class: usize => "Class index.", pub pixels: u64 => "Pixels of this class in the true masks.",
        pub iou: Option<f64> => "Pixels in both masks over pixels in either one. `None` when neither the true nor the predicted masks have the class.",
        pub accuracy: Option<f64> => "The part of the class's true pixels that were found. `None` without any.",
    }
    /// Results over a dataset. Pixels with the ignore index in the true mask count for nothing.
    #[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
    pub struct SemSegReport {
        pub num_images: usize => "Images measured.", pub num_pixels: u64 => "Pixels measured.",
        pub miou: f64 => "Mean IoU of the classes that have one.", pub fw_iou: f64 => "IoU of each class weighted by its share of the true pixels.",
        pub pixel_accuracy: f64 => "The part of all pixels with the right class.", pub mean_accuracy: f64 => "Mean accuracy of the classes that have one.",
        pub per_class: Vec<ClassIou> => "One entry per class.",
        pub confusion: Vec<u64> => "Pixels by true class (rows) and predicted class (columns), `classes * classes` values row by row.",
        pub unreadable: Vec<Unreadable> => "Images that could not be read. They are left out of the results.",
    }
}

/// Counts how often each class is predicted for each true class.
#[derive(Clone, Debug)]
pub struct SemSegEvaluator {
    classes: usize,
    ignore: u8,
    num_images: usize,
    /// `[truth * classes + prediction]`.
    confusion: Vec<u64>,
}

impl SemSegEvaluator {
    /// An empty evaluator for `classes` classes, at most `ignore_index`.
    pub fn new(classes: usize, ignore_index: u8) -> Result<Self> {
        config_error_if!(
            classes == 0 || classes > usize::from(ignore_index),
            "an evaluator needs between 1 and ignore_index ({ignore_index}) classes, got {classes}"
        );
        Ok(SemSegEvaluator {
            classes,
            ignore: ignore_index,
            num_images: 0,
            confusion: vec![0; classes * classes],
        })
    }

    /// Adds the predicted and the true mask of an image. Fails, counting nothing, when their sizes differ or one of
    /// them has a value that is not a class. The true mask can also have the ignore index.
    pub fn add_image(&mut self, prediction: &ClassMask, truth: &ClassMask) -> Result<()> {
        let [have, want] = [prediction, truth].map(|m| [m.width(), m.height()]);
        if have != want {
            return Err(Error::Dataset(format!("a {have:?} prediction for a {want:?} mask")));
        }
        // One row per true class, one for the ignore index, and one that other values share.
        let nc = self.classes;
        let row = |t: usize| match t {
            t if t < nc => t,
            t if t == usize::from(self.ignore) => nc,
            _ => nc + 1,
        };
        let rows: Vec<usize> = (0..256).map(row).collect();
        let count = |(prediction, truth): (&[u8], &[u8])| {
            let mut counts = vec![[0u32; 256]; nc + 2];
            let ((p8, p_rest), (t8, t_rest)) = (prediction.as_chunks::<8>(), truth.as_chunks::<8>());
            let mut add = |p: u8, t: u8, n: u32| counts[rows[usize::from(t)]][usize::from(p)] += n;
            for (p, t) in p8.iter().zip(t8) {
                // Most pixels are inside an object, where eight equal ones can be counted at once.
                let same = |v: &[u8; 8]| u64::from_ne_bytes(*v) == u64::from_ne_bytes([v[0]; 8]);
                if same(p) && same(t) {
                    add(p[0], t[0], 8);
                } else {
                    p.iter().zip(t).for_each(|(&p, &t)| add(p, t, 1));
                }
            }
            p_rest.iter().zip(t_rest).for_each(|(&p, &t)| add(p, t, 1));
            counts
        };
        let sum = |mut a: Vec<[u32; 256]>, b: Vec<[u32; 256]>| {
            a.as_flattened_mut().iter_mut().zip(b.as_flattened()).for_each(|(a, b)| *a += b);
            a
        };
        let chunks = prediction.data().par_chunks(CHUNK).zip(truth.data().par_chunks(CHUNK));
        let Some(counts) = chunks.map(count).reduce_with(sum) else { return Ok(()) };
        let stray = |row: &[u32; 256]| row[nc..].iter().any(|n| *n > 0);
        if counts[nc + 1].iter().any(|n| *n > 0) || counts.iter().any(stray) {
            return Err(Error::Dataset(format!("a mask has a value that is not one of the {nc} classes")));
        }
        for (to, from) in self.confusion.chunks_exact_mut(nc).zip(&counts) {
            to.iter_mut().zip(from).for_each(|(a, b)| *a += u64::from(*b));
        }
        self.num_images += 1;
        Ok(())
    }

    /// The results so far. All are 0 without any pixel.
    pub fn compute(&self) -> SemSegReport {
        let nc = self.classes;
        let ratio = |a: u64, b: u64| (b > 0).then_some(a as f64 / b as f64);
        let mean = |values: &mut dyn Iterator<Item = f64>| {
            let (sum, n) = values.fold((0.0, 0u32), |(s, n), v| (s + v, n + 1));
            if n == 0 { 0.0 } else { sum / f64::from(n) }
        };
        let mut correct = 0;
        let per_class: Vec<ClassIou> = (0..nc)
            .map(|c| {
                let hit = self.confusion[c * nc + c];
                let pixels = self.confusion[c * nc..][..nc].iter().sum::<u64>();
                let predicted = self.confusion[c..].iter().step_by(nc).sum::<u64>();
                correct += hit;
                let iou = ratio(hit, pixels + predicted - hit);
                ClassIou { class: c, pixels, iou, accuracy: ratio(hit, pixels) }
            })
            .collect();
        let num_pixels = per_class.iter().map(|c| c.pixels).sum();
        let share = |c: &ClassIou| c.iou.unwrap_or(0.0) * ratio(c.pixels, num_pixels).unwrap_or(0.0);
        SemSegReport {
            num_images: self.num_images,
            num_pixels,
            miou: mean(&mut per_class.iter().filter_map(|c| c.iou)),
            fw_iou: per_class.iter().map(share).sum(),
            pixel_accuracy: ratio(correct, num_pixels).unwrap_or(0.0),
            mean_accuracy: mean(&mut per_class.iter().filter_map(|c| c.accuracy)),
            per_class,
            confusion: self.confusion.clone(),
            unreadable: Vec::new(),
        }
    }
}
