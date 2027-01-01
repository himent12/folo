//! `try_layer_norm_planes` (transpose, LayerNorm and cast in one pass) against the separate steps on the CPU, and the
//! cast of a transposed view against its two steps.

use folo_core::{DType, Device, Tensor, no_grad};
use half::f16;

use super::fixtures::{
    assert_close_t, assert_registered, assert_same, assert_traced_ops, check_plans_replay_many, f16_round,
    f32_t, f32_v, force_no_subgroups, lift, randn, randn_w, to_dev, trace_ops,
};
use crate::backend::try_layer_norm_planes;
use crate::kernels::use_subgroups;
use crate::tests::{alloc_private_dev, dev16};

/// The separate steps in F32.
fn steps(x: &Tensor, w: Option<&Tensor>, b: Option<&Tensor>, eps: f32) -> Tensor {
    let (n, c) = (x.dims()[0], x.dims()[1]);
    let tokens = x.reshape([n, c, x.numel() / (n * c)]).unwrap().transpose(1, 2).unwrap();
    tokens.contiguous().unwrap().layer_norm(w, b, eps).unwrap()
}

fn planes(x: &Tensor, w: Option<&Tensor>, b: Option<&Tensor>, eps: f32, dt: DType) -> Tensor {
    try_layer_norm_planes(x, w, b, eps, dt).unwrap().expect("a map the kernels take")
}

#[test]
fn tokens_and_gradients_match_the_separate_steps() {
    let dev = dev16!();
    if !use_subgroups(&crate::GpuContext::shared().unwrap()) {
        return;
    }
    let f16_leaf = |t: &Tensor| lift(t, dev, DType::F16);
    // Every number of blocks per lane, full and partly used. Maps that fill the last 16 positions of a subgroup or do
    // not, also across images, and one that takes the subgroups of the backward two rounds.
    let shapes: [&[usize]; 13] = [
        &[1, 4, 2, 2],
        &[3, 8, 54, 54],
        &[2, 96, 6, 6],
        &[3, 128, 5, 4],
        &[1, 132, 12],
        &[2, 192, 40, 40],
        &[1, 192, 36, 61],
        &[2, 384, 10, 10],
        &[1, 512, 9, 8],
        &[2, 768, 5, 8],
        &[1, 900, 4, 8],
        &[1, 1000, 4, 5],
        &[1, 1024, 6, 6],
    ];
    for (i, shape) in shapes.into_iter().enumerate() {
        let seed = 9900 + 10 * i as u64;
        let c = shape[1];
        let x = f16_round(&randn(shape, seed).add_scalar(0.4).unwrap());
        let (w, b) = (f16_round(&randn_w(&[c], seed + 1)), f16_round(&randn(&[c], seed + 2)));
        let tokens = [shape[0], x.numel() / (shape[0] * c), c];
        let g = f16_round(&randn(&tokens, seed + 3));
        let configs = [(true, true, DType::F16), (true, true, DType::F32), (false, true, DType::F16)];
        let configs = configs.into_iter().chain([(true, false, DType::F32), (false, false, DType::F16)]);
        for (has_w, has_b, dt) in configs.take(if i.is_multiple_of(2) { 5 } else { 2 }) {
            // The parameters are F32 under autocast and F16 in a model that was converted.
            for param_dt in [DType::F32, DType::F16] {
                let what = format!("{shape:?} w={has_w} b={has_b} {param_dt:?} -> {dt:?}");
                let cpu = [&x, &w, &b].map(|t| t.detach().requires_grad_());
                let gpu = [f16_leaf(&x), lift(&w, dev, param_dt), lift(&b, dev, param_dt)];
                let want = steps(&cpu[0], has_w.then_some(&cpu[1]), has_b.then_some(&cpu[2]), 1e-6);
                let got = planes(&gpu[0], has_w.then_some(&gpu[1]), has_b.then_some(&gpu[2]), 1e-6, dt);
                assert_eq!((got.dims(), got.dtype()), (&tokens[..], dt), "{what}");
                let tol = if dt == DType::F16 { 3e-3 } else { 1e-5 };
                assert_close_t(&f32_t(&got), &want, tol, tol, &what);

                let gc = want.backward_with(&g).unwrap();
                let gg = got.backward_with(&to_dev(&g, dev, dt)).unwrap();
                for (k, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
                    let (Some(c), Some(g)) = (gc.get(c), gg.get(g)) else {
                        assert!(gc.get(c).is_none() && gg.get(g).is_none(), "{what}: gradient {k}");
                        continue;
                    };
                    assert_eq!(g.dtype(), if k == 0 { DType::F16 } else { param_dt }, "{what}: gradient {k}");
                    let atol = if g.dtype() == DType::F16 { 2e-2 } else { 1e-3 };
                    assert_close_t(&f32_t(g), c, atol, 2e-3, &format!("{what}: gradient {k}"));
                }
            }
        }
    }
}

/// Multiples of 1/64 up to 1.9 around `center`. F16 holds them and their neighbours at the steps below exactly.
fn coarse(shape: &[usize], seed: u64, center: f32) -> Tensor {
    let v = f32_v(&randn(shape, seed));
    let v: Vec<f32> = v.iter().map(|v| (v.clamp(-1.9, 1.9) * 64.0).round() / 64.0 + center).collect();
    Tensor::from_vec(v, shape).unwrap()
}

/// The LayerNorm of a `[B, C, N]` map as `[B, N, C]` tokens, in f64 and straight from its definition. With a loss
/// `Σ g · y`, `direct` is the part of its gradient that ignores that `x` also moves the mean and the variance.
fn definition(n: usize, x: &[f32], w: &[f32], b: &[f32], g: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let c = w.len();
    let (mut y, mut direct) = (Vec::new(), vec![0.0; x.len()]);
    for (i, image) in x.chunks(c * n).enumerate() {
        for t in 0..n {
            let v: Vec<f64> = (0..c).map(|ch| f64::from(image[ch * n + t])).collect();
            let mean = v.iter().sum::<f64>() / c as f64;
            let var = v.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / c as f64;
            for ch in 0..c {
                let scale = f64::from(w[ch]) / (var + 1e-6).sqrt();
                direct[(i * c + ch) * n + t] = f64::from(g[y.len()]) * scale;
                y.push((v[ch] - mean) * scale + f64::from(b[ch]));
            }
        }
    }
    (y, direct)
}

/// `(f(v + h) - f(v - h)) / 2h` for the elements `picks` of `v`.
fn central_differences(v: &[f32], picks: &[usize], h: f32, f: impl Fn(&[f32]) -> f64) -> Vec<f64> {
    let at = |i: usize, to: f32| {
        assert_eq!(f16::from_f32(to).to_f32(), to, "a step to a value that F16 does not have");
        let mut v = v.to_vec();
        v[i] = to;
        f(&v)
    };
    picks.iter().map(|&i| (at(i, v[i] + h) - at(i, v[i] - h)) / (2.0 * f64::from(h))).collect()
}

/// The largest distance between the two, relative to the largest value of `want`. It is infinite when they cannot be
/// compared: `f64::max` skips NaN, so a gradient full of NaN would look exact.
fn peak_error(got: &[f64], want: &[f64]) -> f64 {
    let peak = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if got.len() != want.len() || peak == 0.0 || !got.iter().chain(want).all(|v| v.is_finite()) {
        return f64::INFINITY;
    }
    got.iter().zip(want).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / peak
}

/// The backward against central differences of the forward kernel, and of the definition in f64. An error that the
/// forward and the backward share shows in the second.
#[test]
fn gradients_match_central_differences() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    if !folo_core::backend::computes_f16(dev) || !use_subgroups(&ctx) {
        return;
    }
    // Every element of a map with two blocks of channels, and some of one with more than one block per lane. The steps
    // for F16 tokens are far above their rounding, and small enough next to the spread of a token.
    for (shape, stride, half_step) in [([2, 8, 12], 1, 0.125), ([1, 132, 12], 23, 0.25)] {
        let [batch, c, n] = shape;
        let inputs = [coarse(&shape, 21, 0.0), coarse(&[c], 22, 1.0), coarse(&[c], 23, 0.0)];
        let g = coarse(&[batch, n, c], 24, 0.0);
        let (vals, gv) = (inputs.each_ref().map(f32_v), f32_v(&g));
        let loss = |y: &[f64]| y.iter().zip(&gv).map(|(y, g)| y * f64::from(*g)).sum::<f64>();
        for (param_dt, out) in [(DType::F32, DType::F32), (DType::F16, DType::F16)] {
            let dtypes = [DType::F16, param_dt, param_dt];
            let run = |t: [&Tensor; 3]| {
                assert_traced_ops(&ctx, &["norm_planes_fwd"], || {
                    planes(t[0], Some(t[1]), Some(t[2]), 1e-6, out)
                })
            };
            let leaves: [Tensor; 3] = std::array::from_fn(|k| lift(&inputs[k], dev, dtypes[k]));
            let y = run(leaves.each_ref());
            let (want_y, direct) = definition(n, &vals[0], &vals[1], &vals[2], &gv);
            let want_y: Vec<f32> = want_y.iter().map(|&v| v as f32).collect();
            let tol = if out == DType::F16 { 1e-3 } else { 2e-6 };
            crate::tests::assert_close(&f32_v(&f32_t(&y)), &want_y, tol, tol, "the definition");

            // The sums for F16 parameters are cast once at the end.
            let ops = ["norm_planes_bwd", "split_col_sum_finish", "cast_f16_vec4", "cast_f16_vec4"];
            let (ops, seed) = (&ops[..if param_dt == DType::F16 { 4 } else { 2 }], to_dev(&g, dev, out));
            let grads = assert_traced_ops(&ctx, ops, || y.backward_with(&seed).unwrap());
            for (k, name) in ["x", "weight", "bias"].into_iter().enumerate() {
                let what = format!("{shape:?} {param_dt:?} -> {out:?}: gradient of {name}");
                // With the last element, so that the channels of the last block count for the parameters too.
                let (len, step) = (vals[k].len(), if k == 0 { stride } else { 1 + stride / 4 });
                let picks: Vec<usize> = (0..len).filter(|i| i % step == 0 || i + 1 == len).collect();
                // The output is linear in the weight and the bias, so their steps can be large.
                let h = match (k, out) {
                    (0, DType::F32) => 1.0 / 32.0,
                    (0, _) => half_step,
                    _ => 0.5,
                };
                let kernel = central_differences(&vals[k], &picks, h, |v| {
                    let _ng = no_grad();
                    let moved = to_dev(&Tensor::from_slice(v, inputs[k].shape()).unwrap(), dev, dtypes[k]);
                    let mut t = leaves.each_ref();
                    t[k] = &moved;
                    loss(&f32_v(&f32_t(&run(t))).into_iter().map(f64::from).collect::<Vec<_>>())
                });
                let exact = central_differences(&vals[k], &picks, 1.0 / 128.0, |v| {
                    let mut t = vals.each_ref().map(Vec::as_slice);
                    t[k] = v;
                    loss(&definition(n, t[0], t[1], t[2], &gv).0)
                });
                let got = f32_v(&f32_t(grads.get(&leaves[k]).unwrap()));
                let got: Vec<f64> = picks.iter().map(|&i| f64::from(got[i])).collect();
                // Differences of F16 tokens see their rounding, the gradient of `x` itself is F16.
                let tol = if out == DType::F16 { 2e-2 } else { 2e-3 };
                for (want, tol, from) in [(&kernel, tol, "the kernel"), (&exact, 2e-3, "the definition")] {
                    let error = peak_error(&got, want);
                    assert!(error < tol, "{what}: {error} from {from}");
                    for i in [0, got.len() - 1] {
                        let mut broken = got.clone();
                        broken[i] = f64::NAN;
                        assert_eq!(peak_error(&broken, want), f64::INFINITY, "{what}: NaN passes");
                    }
                }
                if k == 0 {
                    // Both comparisons are sharp enough to refuse a backward without the mean and the variance.
                    let wrong: Vec<f64> = picks.iter().map(|&i| direct[i]).collect();
                    let errors = [&kernel, &exact].map(|want| peak_error(&wrong, want));
                    assert!(errors[0] > 2.0 * tol && errors[1] > 0.05, "{what}: {errors:?}");
                    assert!(errors.iter().all(|e| e.is_finite()), "{what}: {errors:?}");
                }
            }
        }
    }
}

#[test]
fn only_wanted_gradients_are_returned_and_runs_agree_bit_for_bit() {
    let dev = dev16!();
    if !use_subgroups(&crate::GpuContext::shared().unwrap()) {
        return;
    }
    let (x, w, b) = (randn(&[2, 96, 20, 20], 1), randn_w(&[96], 2), randn(&[96], 3));
    let g = to_dev(&randn(&[2, 400, 96], 4), dev, DType::F16);
    let run = |need: [bool; 3]| {
        let leaf = |t: &Tensor, dt, need| {
            let t = to_dev(t, dev, dt).detach();
            if need { t.requires_grad_() } else { t }
        };
        let ts =
            [leaf(&x, DType::F16, need[0]), leaf(&w, DType::F32, need[1]), leaf(&b, DType::F32, need[2])];
        let y = planes(&ts[0], Some(&ts[1]), Some(&ts[2]), 1e-6, DType::F16);
        assert_eq!(y.requires_grad(), need.contains(&true));
        let grads = need.contains(&true).then(|| y.backward_with(&g).unwrap());
        ts.each_ref().map(|t| grads.as_ref().and_then(|gr| gr.get(t)).map(|g| f32_v(&f32_t(g))))
    };
    let all = run([true; 3]);
    assert_eq!(all, run([true; 3]));
    for bits in 0..7 {
        let need = [0, 1, 2].map(|k| bits >> k & 1 == 1);
        for (k, got) in run(need).iter().enumerate() {
            assert_eq!(got, if need[k] { &all[k] } else { &None }, "{need:?}: gradient {k}");
        }
    }
}

#[test]
fn constant_nan_and_huge_tokens_do_not_touch_their_neighbours() {
    let dev = dev16!();
    if !use_subgroups(&crate::GpuContext::shared().unwrap()) {
        return;
    }
    // Most GPUs divide exactly by 384, but not by 1000. Tokens 0..4 share their vectors.
    for c in [384usize, 1000] {
        let value = |token: usize, ch: usize| match token {
            0 => 0.1,
            1 if ch == c - 1 => f32::NAN,
            2 => 65504.0 * if ch.is_multiple_of(2) { 1.0 } else { -1.0 },
            4 if ch == 0 => f32::INFINITY,
            _ => (token * 31 + ch * 17 % 101) as f32 / 50.0 - 1.0,
        };
        let map: Vec<f32> = (0..c).flat_map(|ch| (0..8).map(move |t| value(t, ch))).collect();
        let x = f16_round(&Tensor::from_vec(map, [1, c, 8]).unwrap()).requires_grad_();
        let xg = lift(&x, dev, DType::F16);
        let (got, want) = (planes(&xg, None, None, 1e-6, DType::F32), steps(&x, None, None, 1e-6));
        let g = randn(&[1, 8, c], 9);
        let dx = got.backward_with(&to_dev(&g, dev, DType::F32)).unwrap().get(&xg).unwrap().clone();
        let want_dx = want.backward_with(&g).unwrap().get(&x).unwrap().clone();
        let (got, want) = (f32_v(&got), f32_v(&want));
        for (t, (got, want)) in got.chunks(c).zip(want.chunks(c)).enumerate() {
            match t {
                0 => assert!(got.iter().all(|&v| v == 0.0), "a constant token gives exactly 0"),
                1 | 4 => assert!(got.iter().all(|v| v.is_nan()), "token {t}"),
                _ => crate::tests::assert_close(got, want, 1e-5, 1e-5, &format!("C={c} token {t}")),
            }
        }
        // The same for the gradient, whose planes hold the channels of a token 8 values apart.
        let (dx, want_dx) = (f32_v(&f32_t(&dx)), f32_v(&want_dx));
        for t in 0..8 {
            let [got, want] =
                [&dx, &want_dx].map(|v| v[t..].iter().step_by(8).copied().collect::<Vec<f32>>());
            match t {
                1 | 4 => assert!(got.iter().all(|v| v.is_nan()), "gradient of token {t}"),
                // The huge token has a tiny gradient, down to the smallest F16 values.
                _ => {
                    let atol = if t == 2 { 1e-7 } else { 1e-4 };
                    crate::tests::assert_close(&got, &want, atol, 2e-3, &format!("C={c} gradient {t}"));
                }
            }
        }
    }
}

#[test]
fn other_maps_are_left_to_the_separate_steps() {
    let dev = dev16!();
    let _ng = no_grad();
    let half = |shape: &[usize]| to_dev(&randn(shape, 5), dev, DType::F16);
    let declined = |x: &Tensor, w: Option<&Tensor>, eps, dt| {
        assert!(try_layer_norm_planes(x, w, None, eps, dt).unwrap().is_none(), "{:?}", x.shape());
    };
    for shape in [&[2, 6, 4, 4][..], &[1, 8, 3, 3], &[1, 1028, 2, 2], &[0, 8, 2, 2], &[1, 8, 0, 4], &[8, 8]] {
        declined(&half(shape), None, 1e-6, DType::F16);
    }
    let x = half(&[1, 8, 2, 2]);
    declined(&f32_t(&x), None, 1e-6, DType::F16);
    declined(&x.to_device(Device::Cpu).unwrap(), None, 1e-6, DType::F16);
    declined(&x, None, 0.0, DType::F16);
    declined(&x, None, 1e-6, DType::I64);
    declined(&x, Some(&half(&[4])), 1e-6, DType::F16);
    declined(&x, Some(&randn(&[8], 6)), 1e-6, DType::F16);
    let _portable = force_no_subgroups(true);
    declined(&x, None, 1e-6, DType::F16);
}

#[test]
fn one_dispatch_forward_two_backward_and_plans_replay() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    if !folo_core::backend::computes_f16(dev) || !use_subgroups(&ctx) {
        return;
    }
    let x = lift(&randn(&[2, 96, 8, 8], 7), dev, DType::F16);
    let (w, b) = (lift(&randn_w(&[96], 8), dev, DType::F32), lift(&randn(&[96], 9), dev, DType::F32));
    let g = to_dev(&randn(&[2, 64, 96], 10), dev, DType::F16);
    let run = |x: &Tensor| planes(x, Some(&w), Some(&b), 1e-6, DType::F16);
    let y = assert_traced_ops(&ctx, &["norm_planes_fwd"], || run(&x));
    assert_traced_ops(&ctx, &["norm_planes_bwd", "split_col_sum_finish"], || y.backward_with(&g).unwrap());
    assert_registered(&ctx);
    check_plans_replay_many(78, &[&x.detach()], &[&w, &b], |v| Ok(vec![f32_t(&run(v[0]))]), "norm_planes");
}

#[test]
fn a_transposed_cast_takes_one_pass_and_gives_the_bits_of_two() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let _ng = no_grad();
    // Every F16 value, and F32 values on and next to each halfway point between two of them.
    let halves: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
    let singles: Vec<f32> = halves
        .iter()
        .flat_map(|h| [h.to_bits(), h.to_bits() ^ 1].map(|b| f16::from_bits(b).to_f32()))
        .zip([-1i32, 0, 1, 0x1000].into_iter().cycle())
        .map(|(v, step)| f32::from_bits((v.to_bits() as i32).wrapping_add(step) as u32))
        .collect();
    let cases = [
        (Tensor::from_vec(halves, [2, 128, 256]).unwrap(), DType::F32),
        (Tensor::from_vec(singles, [2, 1024, 64]).unwrap(), DType::F16),
    ];
    for (x, to) in cases {
        let xg = x.to_device(dev).unwrap();
        // The whole tensor, a part of it whose rows and columns end within a tile, and one that is no whole vectors.
        let parts = [None, Some(([4, 76], [8, 44])), Some(([3, 77], [5, 45]))];
        for (k, part) in parts.into_iter().enumerate() {
            let view = |t: &Tensor| {
                let t = match part {
                    Some((r, c)) => t.narrow(1, r[0], r[1]).unwrap().narrow(2, c[0], c[1]).unwrap(),
                    None => t.clone(),
                };
                t.transpose(1, 2).unwrap()
            };
            let (got, ops) = trace_ops(&ctx, || view(&xg).to_dtype(to).unwrap());
            let two_steps = ops.len() == 2 && ops[0] == "strided_transpose";
            assert!(if k < 2 { ops == ["cast_transpose_vec4"] } else { two_steps }, "{ops:?}");
            let what = format!("{:?} -> {to:?} {part:?}", x.dtype());
            assert_same(&got, &view(&x).contiguous().unwrap().to_dtype(to).unwrap(), &what);
            assert_same(&view(&xg).contiguous().unwrap(), &view(&x).contiguous().unwrap(), &what);
        }
    }
    // Other casts of a view keep their two steps.
    let ints = randn(&[8, 12], 11).to_device(dev).unwrap().t().unwrap();
    let (_, ops) = trace_ops(&ctx, || ints.to_dtype(DType::I64).unwrap());
    assert_eq!(ops.len(), 2, "{ops:?}");
}
