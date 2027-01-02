use folo_core::no_grad;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};

use super::*;
use crate::test_util::f32v;

const IGNORE: u8 = 255;

crate::short_fns!(
    fn logits(dims: [usize; 4], size: f32, seed: u64) -> Tensor => Tensor::rand_uniform(dims, -size, size, &mut Rng::seed(seed));
    fn masks(len: usize, classes: &[u8], seed: u64) -> Vec<u8> => { let picks = Tensor::rand_uniform([len], 0.0, 1.0, &mut Rng::seed(seed)); let n = classes.len() as f32 * 1.25; f32v(&picks).iter().map(|v| classes.get((v * n) as usize).copied().unwrap_or(IGNORE)).collect() } => "Random masks of the given classes, with every fifth pixel or so ignored.";
);

/// The value of a plane upsampled by `factor`, from the definition of bilinear sampling with half-pixel centers.
pub(in crate::semseg) fn sample(plane: &[f32], [h, w]: [usize; 2], factor: usize, [y, x]: [usize; 2]) -> f64 {
    let place = |i: usize, n: usize| {
        let at = ((i as f64 + 0.5) / factor as f64 - 0.5).clamp(0.0, n as f64 - 1.0);
        (at as usize, (at as usize + 1).min(n - 1), at.fract())
    };
    let ((y0, y1, t), (x0, x1, s)) = (place(y, h), place(x, w));
    let at = |y: usize, x: usize| f64::from(plane[y * w + x]);
    (at(y0, x0) * (1.0 - s) + at(y0, x1) * s) * (1.0 - t) + (at(y1, x0) * (1.0 - s) + at(y1, x1) * s) * t
}

/// Both terms before their gains, computed pixel by pixel.
fn reference(logits: &Tensor, masks: &[u8], factor: usize) -> [f64; 2] {
    let [b, nc, h, w] = logits.dims()[..] else { panic!() };
    let (values, [mh, mw]) = (f32v(logits), [h * factor, w * factor]);
    let (mut ce, mut pixels, mut sums) = (0.0, 0.0, vec![[0.0; 3]; nc]);
    for (i, &t) in masks.iter().enumerate().filter(|(_, t)| **t != IGNORE) {
        let (image, at) = (i / (mh * mw), [i / mw % mh, i % mw]);
        let plane = |c: usize| &values[(image * nc + c) * h * w..][..h * w];
        let z: Vec<f64> = (0..nc).map(|c| sample(plane(c), [h, w], factor, at)).collect();
        let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = z.iter().map(|z| (z - max).exp()).sum();
        ce += total.ln() + max - z[usize::from(t)];
        pixels += 1.0;
        for (c, sum) in sums.iter_mut().enumerate() {
            let (p, own) = ((z[c] - max).exp() / total, f64::from(u8::from(c == usize::from(t))));
            *sum = [sum[0] + p, sum[1] + p * own, sum[2] + own];
        }
    }
    assert_eq!(masks.len(), b * mh * mw);
    let dice: Vec<f64> = sums
        .iter()
        .filter(|s| s[2] > 0.0)
        .map(|[p, both, t]| 1.0 - (2.0 * both + 1.0) / (p + t + 1.0))
        .collect();
    [ce / pixels, dice.iter().sum::<f64>() / dice.len() as f64]
}

#[test]
fn loss_matches_its_definition_at_every_mask_size() {
    let cfg = SemSegLossConfig { ce_gain: 2.0, dice_gain: 0.5 };
    // The last two have a single row or column of logits. Class 1 is missing from the masks.
    for (i, (dims, factor)) in
        [([2, 4, 3, 5], 1), ([2, 4, 3, 5], 2), ([1, 4, 4, 3], 3), ([2, 4, 2, 3], 4), ([1, 4, 3, 2], 8)]
            .into_iter()
            .chain([([1, 4, 1, 6], 4), ([3, 4, 5, 1], 5)])
            .enumerate()
    {
        let x = logits(dims, 3.0, i as u64);
        let masks = masks(dims[0] * dims[2] * dims[3] * factor * factor, &[0, 2, 3], 10 + i as u64);
        let (loss, items) = semseg_loss(&x, &masks, IGNORE, &cfg).unwrap();
        let [ce, dice] = reference(&x, &masks, factor);
        let off = [f64::from(items.ce) - 2.0 * ce, f64::from(items.dice) - 0.5 * dice];
        assert!(off.iter().all(|v| v.abs() < 2e-6 * (1.0 + ce)), "{dims:?} x{factor}: off by {off:?}");
        assert_eq!((f32v(&loss)[0], loss.dims()), (items.total(), &[][..]));
    }
}

#[test]
fn exponentials_of_negative_numbers_are_accurate() {
    for i in 0..=100_000 {
        let x = i as f32 * -86e-5;
        let (got, want) = (f64::from(exp_negative(x)), f64::from(x).exp());
        assert!((got - want).abs() < 2e-7 * want, "e^{x}: {got}, not {want}");
    }
    assert_eq!(exp_negative(0.0), 1.0);
    let least = exp_negative(-86.0);
    assert!([-87.0, -1e30, f32::NEG_INFINITY].iter().all(|x| exp_negative(*x) == least) && least > 0.0);
}

/// Taller than one band of rows, where neighboring tasks add to the same logits.
#[test]
fn tall_masks_have_the_gradient_of_their_parts() {
    let (dims, factor) = ([2, 3, 19, 2], 4);
    let x = logits(dims, 1.5, 40);
    let masks = masks(2 * 19 * 2 * 16, &[0, 1, 2], 41);
    let f = |x: &[Tensor]| Ok(semseg_loss(&x[0], &masks, IGNORE, &Default::default()).unwrap().0);
    let all = GradCheck { max_checks: 0, atol: 1e-4, rtol: 5e-3, ..Default::default() };
    grad_check_with(f, std::slice::from_ref(&x), &all).unwrap();
    let [ce, dice] = reference(&x, &masks, factor);
    let items = semseg_loss(&x, &masks, IGNORE, &Default::default()).unwrap().1;
    assert!((f64::from(items.ce) - ce).abs() < 2e-6 && (f64::from(items.dice) - dice).abs() < 2e-6);
}

#[test]
fn gradients_match_finite_differences() {
    for (i, (dims, factor)) in
        [([2, 3, 2, 3], 1), ([1, 3, 3, 2], 2), ([2, 3, 2, 2], 3), ([1, 3, 2, 3], 4), ([1, 2, 1, 1], 8)]
            .into_iter()
            .enumerate()
    {
        let x = logits(dims, 1.5, 20 + i as u64);
        // The last class is missing where there are three.
        let masks = masks(dims[0] * dims[2] * dims[3] * factor * factor, &[0, 1], 30 + i as u64);
        for (ce_gain, dice_gain) in [(1.0, 1.0), (3.0, 0.0), (0.0, 3.0)] {
            let cfg = SemSegLossConfig { ce_gain, dice_gain };
            let f = |x: &[Tensor]| Ok(semseg_loss(&x[0], &masks, IGNORE, &cfg).unwrap().0);
            let all = GradCheck { max_checks: 0, atol: 3e-4, rtol: 3e-3, ..Default::default() };
            grad_check_with(f, std::slice::from_ref(&x), &all)
                .unwrap_or_else(|e| panic!("{dims:?} x{factor}, {cfg:?}: {e}"));
        }
    }
}

#[test]
fn ignored_pixels_and_perfect_logits_need_no_change() {
    let cfg = SemSegLossConfig::default();
    let x = logits([1, 3, 4, 4], 2.0, 1).requires_grad_();
    let (loss, items) = semseg_loss(&x, &[IGNORE; 256], IGNORE, &cfg).unwrap();
    assert_eq!((f32v(&loss)[0], items), (0.0, SemSegLossItems::default()));
    assert!(f32v(loss.backward().unwrap().get(&x).unwrap()).iter().all(|g| *g == 0.0));

    // The value under an ignored pixel does not matter, at the size of the masks.
    let mask = [0, 0, 1, 1, 0, IGNORE, 1, 2, 2, 2, 0, 1, 1, 0, IGNORE, 2];
    let mut values = f32v(&x);
    let want = semseg_loss(&x, &mask, IGNORE, &cfg).unwrap();
    let grad = f32v(want.0.backward().unwrap().get(&x).unwrap());
    assert!((0..3).all(|c| grad[c * 16 + 5] == 0.0) && grad.iter().any(|g| *g != 0.0));
    values[5] = 50.0;
    let changed = Tensor::from_vec(values, [1, 3, 4, 4]).unwrap();
    assert_eq!(semseg_loss(&changed, &mask, IGNORE, &cfg).unwrap().1, want.1);
    // Another ignore index gives the same loss.
    let zero = mask.iter().map(|t| if *t == IGNORE { 3 } else { *t }).collect::<Vec<_>>();
    assert_eq!(semseg_loss(&x, &zero, 3, &cfg).unwrap().1, want.1);

    let one_hot = |size: f32| {
        let v = (0..48).map(|i| if usize::from(mask[i % 16]) == i / 16 { size } else { 0.0 });
        Tensor::from_vec(v.collect::<Vec<f32>>(), [1, 3, 4, 4]).unwrap().requires_grad_()
    };
    for size in [100.0, 1e30] {
        let right = one_hot(size);
        let (loss, items) = semseg_loss(&right, &mask, IGNORE, &cfg).unwrap();
        assert!(items.ce.abs() < 1e-6 && items.dice.abs() < 1e-6, "{items:?}");
        assert!(f32v(loss.backward().unwrap().get(&right).unwrap()).iter().all(|g| g.abs() < 1e-6));
        // All pixels wrong: large, but finite, with gradients that point back.
        let wrong = one_hot(-size);
        let (loss, items) = semseg_loss(&wrong, &mask, IGNORE, &cfg).unwrap();
        assert!((items.ce / size - 1.0).abs() < 0.02 && items.dice > 0.7, "{items:?}");
        let grad = f32v(loss.backward().unwrap().get(&wrong).unwrap());
        let pixel = (0..16).find(|i| mask[*i] == 0).unwrap();
        assert!(grad.iter().all(|g| g.is_finite()) && grad[pixel] < -0.05, "{grad:?}");
    }
}

/// The probability of the right class gets too small for its logarithm, but the loss keeps the slope of its gradient.
#[test]
fn cross_entropy_grows_with_the_gap_to_the_right_class() {
    let cfg = SemSegLossConfig { ce_gain: 1.0, dice_gain: 0.0 };
    for gap in [80.0f32, 86.0, 99.0, 100.0, 101.0, 200.0, 1e6] {
        let x = Tensor::from_vec(vec![0.0, gap], [1, 2, 1, 1]).unwrap().requires_grad_();
        let (loss, items) = semseg_loss(&x, &[0; 4], IGNORE, &cfg).unwrap();
        assert_eq!((items.ce, reference(&x, &[0; 4], 2)[0] as f32), (gap, gap));
        assert_eq!(f32v(loss.backward().unwrap().get(&x).unwrap()), [-1.0, 1.0], "gap {gap}");
    }
}

#[test]
fn bad_inputs_are_errors_and_bad_logits_are_nan() {
    let cfg = SemSegLossConfig::default();
    let x = logits([2, 3, 4, 4], 1.0, 3).requires_grad_();
    let good = vec![1u8; 2 * 16 * 16];
    let mut stray = good.clone();
    stray[300] = 3;
    let half = x.to_dtype(DType::F16).unwrap();
    for (x, masks, want) in [
        (&x, &stray[..], "value 3"),
        (&x, &good[..511], "whole multiple"),
        // Three pixels per logit are no square.
        (&x, &good[..96], "whole multiple"),
        (&x, &[], "whole multiple"),
        (&half, &good, "F32"),
        (&Tensor::zeros([3, 4, 4]), &good, "[B, C, h, w]"),
        (&Tensor::zeros([2, 3, 0, 4]), &good, "empty"),
        (&Tensor::zeros([0, 3, 4, 4]), &[], "empty"),
    ] {
        let e = semseg_loss(x, masks, IGNORE, &cfg).unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3e38, -3e38] {
        let mut values = f32v(&x);
        values[40] = bad;
        let x = Tensor::from_vec(values, [2, 3, 4, 4]).unwrap().requires_grad_();
        let (loss, items) = semseg_loss(&x, &good, IGNORE, &cfg).unwrap();
        assert!(f32v(&loss)[0].is_nan() && items.ce.is_nan() && items.dice.is_nan());
        assert!(f32v(loss.backward().unwrap().get(&x).unwrap()).iter().all(|g| g.is_nan()));
    }
    for (ce_gain, dice_gain, want) in
        [(-1.0, 1.0, "ce_gain"), (f32::NAN, 1.0, "ce_gain"), (1.0, f32::INFINITY, "dice_gain")]
    {
        let e = semseg_loss(&x, &good, IGNORE, &SemSegLossConfig { ce_gain, dice_gain }).unwrap_err();
        assert!(e.to_string().contains(want), "{e}");
    }
    // Without gradients the value is the same and nothing is recorded.
    let recorded = semseg_loss(&x, &good, IGNORE, &cfg).unwrap().0;
    let _g = no_grad();
    let plain = semseg_loss(&x, &good, IGNORE, &cfg).unwrap().0;
    assert_eq!((f32v(&plain), plain.requires_grad()), (f32v(&recorded), false));
}
