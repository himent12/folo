//! Loss, result and metrics.

use folo_core::Tensor;
use folo_core::rng::Rng;

use crate::classify::*;
use crate::test_util::{assert_serde_rt, assert_slice_close, f32v};

fn logits(rows: usize, nc: usize) -> Tensor {
    Tensor::rand_uniform([rows, nc], -3.0, 3.0, &mut Rng::seed(1))
}

#[test]
fn loss_matches_the_definition() {
    // -log softmax([1, 2, 0.5])[1] and its smoothed form, by hand.
    let x = [1.0f64, 2.0, 0.5];
    let z = x.iter().map(|v| v.exp()).sum::<f64>().ln();
    let lp = x.map(|v| v - z);
    let one = Tensor::from_slice(&x.map(|v| v as f32), [1, 3]).unwrap();
    for eps in [0.0f64, 0.1, 0.7] {
        let want = -(1.0 - eps) * lp[1] - eps / 3.0 * lp.iter().sum::<f64>();
        let got = f32v(&classification_loss(&one, &[1], eps as f32).unwrap())[0];
        assert!((got as f64 - want).abs() < 1e-6, "{eps}: {got} {want}");
    }
    // The batch gives the mean over its images.
    let (x, labels) = (logits(3, 4), [2, 0, 3]);
    let rows = f32v(&x);
    let single = |i: usize| {
        let row = Tensor::from_slice(&rows[4 * i..4 * i + 4], [1, 4]).unwrap();
        f32v(&classification_loss(&row, &labels[i..=i], 0.1).unwrap())[0]
    };
    let mean = (0..3).map(single).sum::<f32>() / 3.0;
    assert!((f32v(&classification_loss(&x, &labels, 0.1).unwrap())[0] - mean).abs() < 1e-6);
    // Large logits stay finite.
    let big = Tensor::from_slice(&[1e4f32, -1e4], [1, 2]).unwrap();
    assert_eq!(f32v(&classification_loss(&big, &[1], 0.0).unwrap())[0], 2e4);
}

#[test]
fn loss_gradient_matches_finite_differences() {
    let (rows, nc, labels) = (3usize, 5usize, [4u32, 0, 2]);
    let base = f32v(&logits(rows, nc));
    for eps in [0.0f32, 0.15] {
        let x = Tensor::from_slice(&base, [rows, nc]).unwrap().requires_grad_();
        let grads = classification_loss(&x, &labels, eps).unwrap().backward().unwrap();
        let got = f32v(grads.get(&x).unwrap());
        // The loss in f64, so that the differences are not lost in rounding.
        let value = |v: &[f64]| -> f64 {
            let row = |(r, &l): (&[f64], &u32)| {
                let z = r.iter().map(|v| v.exp()).sum::<f64>().ln();
                let sum: f64 = r.iter().map(|v| v - z).sum();
                -(1.0 - eps as f64) * (r[l as usize] - z) - eps as f64 / nc as f64 * sum
            };
            v.chunks(nc).zip(&labels).map(row).sum::<f64>() / rows as f64
        };
        let mut v: Vec<f64> = base.iter().map(|&x| x as f64).collect();
        let want: Vec<f32> = (0..v.len())
            .map(|i| {
                let (x, h) = (v[i], 1e-5);
                v[i] = x + h;
                let up = value(&v);
                v[i] = x - h;
                let down = value(&v);
                v[i] = x;
                ((up - down) / (2.0 * h)) as f32
            })
            .collect();
        assert_slice_close(&got, &want, 1e-6, "gradient");
    }
}

#[test]
fn loss_rejects_bad_input() {
    let x = logits(2, 3);
    for (labels, eps) in
        [(&[0u32][..], 0.0), (&[0, 3], 0.0), (&[0, 1], 1.0), (&[0, 1], -0.1), (&[0, 1], f32::NAN)]
    {
        assert!(classification_loss(&x, labels, eps).is_err(), "{labels:?} {eps}");
    }
}

#[test]
fn result_ranks_the_classes() {
    let names: std::sync::Arc<[String]> = (0..7).map(|c| format!("c{c}")).collect();
    let r = ClassificationResult::new(vec![0.1, 0.3, 0.05, 0.3, 0.1, 0.1, 0.05], names);
    assert_eq!((r.top1, r.top5.as_slice()), (1, &[1, 3, 0, 4, 5][..]));
    assert_eq!((r.top1_name(), r.top1_prob()), ("c1", 0.3));
    assert_eq!(r.top5_named().nth(1), Some(("c3", 0.3)));
    let two = ClassificationResult::new(vec![0.2, 0.8], ["a", "b"].map(String::from).into());
    assert_eq!(two.top5, [1, 0]);
}

#[test]
fn metrics_count_top1_top5_and_confusions() {
    let nc = 7;
    // Scores that put `first` on top and `rest` behind it, in order.
    let scores = |order: &[usize]| {
        let mut s = vec![0.0; nc];
        order.iter().enumerate().for_each(|(i, &c)| s[c] = 10.0 - i as f32);
        s
    };
    let images: [(&[usize], u32); 5] = [
        (&[0, 1, 2, 3, 4], 0),
        (&[1, 0, 2, 3, 4], 0),
        (&[1, 2, 3, 4, 5], 0),
        (&[2, 1, 0, 3, 4], 2),
        (&[3, 4, 5, 6, 2], 2),
    ];
    let mut whole = ClassifyEvaluator::new(nc);
    images.iter().for_each(|(o, l)| whole.add_image(&scores(o), *l));
    let r = whole.compute();
    assert_eq!((r.images, r.top1_acc, r.top5_acc), (5, 0.4, 0.8));
    assert_eq!(r.classes.iter().map(|c| (c.class, c.images)).collect::<Vec<_>>(), [(0, 3), (2, 2)]);
    assert_eq!((r.classes[0].top1_acc, r.classes[0].top5_acc), (1.0 / 3.0, 2.0 / 3.0));
    assert_eq!((r.classes[1].top1_acc, r.classes[1].top5_acc), (0.5, 1.0));
    assert!((r.mean_class_acc - (1.0 / 3.0 + 0.5) / 2.0).abs() < 1e-12);
    assert_eq!((r.confusion[0][0], r.confusion[0][1], r.confusion[2][3]), (1, 2, 1));
    assert_eq!(r.confusion.iter().flatten().sum::<usize>(), 5);

    // With very many classes there is no table, and the rest is as usual.
    let mut many = ClassifyEvaluator::new(60_000);
    let mut wide = vec![0.0; 60_000];
    wide[59_999] = 1.0;
    many.add_image(&wide, 59_999);
    many.add_image(&wide, 7);
    let wide = many.compute();
    assert_eq!((wide.images, wide.top1_acc, wide.classes.len(), wide.confusion.len()), (2, 0.5, 2, 0));
    assert_serde_rt(&r);

    // Two halves add up to the whole. Equal scores go to the lower class, NaN never wins.
    let (mut a, mut b) = (ClassifyEvaluator::new(nc), ClassifyEvaluator::new(nc));
    images[..2].iter().for_each(|(o, l)| a.add_image(&scores(o), *l));
    images[2..].iter().for_each(|(o, l)| b.add_image(&scores(o), *l));
    a.merge(&b);
    assert_eq!(a.compute(), r);
    let mut ties = ClassifyEvaluator::new(3);
    ties.add_image(&[1.0, 1.0, 0.0], 0);
    ties.add_image(&[f32::NAN, 0.0, -1.0], 1);
    assert_eq!(ties.compute().top1_acc, 1.0);
    let empty = ClassifyEvaluator::new(3).compute();
    assert_eq!((empty.images, empty.top1_acc, empty.mean_class_acc), (0, 0.0, 0.0));
}
