//! The weight of each class in the classification loss: [`TrainConfig::cls_weights`] or, from the number of boxes of
//! each class, [`TrainConfig::auto_cls_weights`].

use folo_core::{Device, Tensor};
use folo_data::Dataset;

use super::TrainConfig;
use crate::assign::is_pseudo_ignore;
use crate::error::{Error, Result};

/// The weights of `cfg` for `classes` as a tensor on `device`, with a line for the log. `None` when `cfg` weights all
/// classes the same. `train` is the whole training split, so every worker of a swarm gets the same weights.
pub(super) fn resolve(
    cfg: &TrainConfig,
    classes: &[String],
    train: &dyn Dataset,
    device: Device,
) -> Result<Option<(Tensor, String)>> {
    let (weights, source) = if let Some(w) = &cfg.cls_weights {
        config_error_if!(
            w.len() != classes.len(),
            "cls_weights has {} values, but the model has {} classes; give one weight per class, in their order",
            w.len(),
            classes.len()
        );
        (w.clone(), "as given".to_string())
    } else if cfg.auto_cls_weights > 0.0 {
        let mut counts = vec![0u64; classes.len()];
        for i in 0..train.len() {
            let scores = train.weights(i).unwrap_or_default();
            for (k, b) in train.boxes(i).iter().enumerate() {
                // The loss does not learn from these.
                if scores.get(k).is_some_and(|&s| is_pseudo_ignore(s, cfg.loss.pseudo_ignore_below)) {
                    continue;
                }
                *counts.get_mut(b.class as usize).ok_or_else(|| {
                    Error::Dataset(format!("a training box has class {}, of {}", b.class, classes.len()))
                })? += 1;
            }
        }
        let source = format!("inverse of the number of boxes to the power {}", cfg.auto_cls_weights);
        (inverse_frequency(&counts, cfg.auto_cls_weights), source)
    } else {
        return Ok(None);
    };
    let at = |i: usize| format!("{:.3} for {}", weights[i], classes[i]);
    let by_weight = |a: &usize, b: &usize| weights[*a].total_cmp(&weights[*b]);
    let (low, high) = ((0..weights.len()).min_by(by_weight), (0..weights.len()).max_by(by_weight));
    let range = low.zip(high).map(|(l, h)| format!("{} to {}", at(l), at(h))).unwrap_or_default();
    let line = format!("class weights of the classification loss ({source}): {range}");
    Ok(Some((Tensor::from_slice(&weights, [weights.len()])?.to_device(device)?, line)))
}

crate::short_fns!(
    fn inverse_frequency(counts: &[u64], power: f64) -> Vec<f32> => { let raw: Vec<Option<f64>> = counts.iter().map(|&n| (n > 0).then(|| (n as f64).powf(-power))).collect(); let mean = raw.iter().flatten().sum::<f64>() / raw.iter().flatten().count().max(1) as f64; raw.iter().map(|w| w.map_or(1.0, |w| (w / mean) as f32)).collect() } => "`counts^-power`, scaled to a mean of 1 over the classes that have boxes. A class without boxes gets 1: it only has\nbackground to learn from, which no count says to weight more or less.";
);

#[cfg(test)]
mod tests {
    use folo_data::{BBox, Image, InMemoryDataset, Sample, Split};

    use super::*;

    #[test]
    fn rare_classes_weigh_more_and_the_mean_is_one() {
        // 1/100, 1/50 and 1/25 have the ratios 1 : 2 : 4 and the mean 7/3.
        let near = |got: Vec<f32>, want: [f64; 4]| {
            assert!(got.iter().zip(want).all(|(&g, w)| (g as f64 - w).abs() < 1e-6), "{got:?} vs {want:?}");
        };
        near(inverse_frequency(&[100, 0, 50, 25], 1.0), [3.0 / 7.0, 1.0, 6.0 / 7.0, 12.0 / 7.0]);
        // The square roots have the ratios 1 : √2 : 2.
        let r = 2f64.sqrt();
        let mean = (1.0 + r + 2.0) / 3.0;
        near(inverse_frequency(&[100, 0, 50, 25], 0.5), [1.0 / mean, 1.0, r / mean, 2.0 / mean]);
        assert_eq!(inverse_frequency(&[7, 7], 1.0), [1.0, 1.0]);
        assert_eq!(inverse_frequency(&[0, 0], 1.0), [1.0, 1.0]);
    }

    #[test]
    fn boxes_that_the_loss_ignores_do_not_count() {
        let names = ["a", "b"].map(String::from).to_vec();
        let boxes = [0, 1, 1, 1].map(|c| BBox::new(c, 0.5, 0.5, 0.5, 0.5)).to_vec();
        let image = Image::new(8, 8, [0; 3]);
        let weights = Some(vec![0.9, 0.9, 0.1, 0.1]);
        let samples = vec![Sample { image, boxes, weights }];
        let ds = InMemoryDataset { samples, classes: names.clone(), split: Split::Train };
        let ratio = |below: f32| {
            let mut cfg = TrainConfig { auto_cls_weights: 1.0, ..TrainConfig::default() };
            cfg.loss.pseudo_ignore_below = below;
            let (w, _) = resolve(&cfg, &names, &ds, Device::Cpu).unwrap().unwrap();
            let w = w.to_vec::<f32>().unwrap();
            w[0] / w[1]
        };
        assert!((ratio(0.0) - 3.0).abs() < 1e-5);
        assert_eq!(ratio(0.5), 1.0);
    }
}
