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
