use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor, no_grad};
use folo_nn::{Conv2d, Conv2dConfig, Linear};

use super::block::transpose_to;
use super::*;
use crate::test_util::{
    assert_param_grads_match_finite_differences, assert_tensors_close, f32v, max_abs_diff,
    private_gpu_context,
};

const TINY: ConvNeXtSpec = ConvNeXtSpec { name: "custom", dims: [4, 8, 8, 16], depths: [1, 1, 2, 1] };
const OUT: [usize; 4] = [8, 16, 16, 16];

fn tiny_backbone(seed: u64) -> ConvNeXtBackbone {
    let bb = ConvNeXtBackbone::new(TINY, 3, OUT, &mut Init::new(&mut Rng::seed(seed))).unwrap();
    // The default LayerScale of 1e-6 would hide every error inside a block.
    for blk in bb.stages.iter().flat_map(|s| s.items()) {
        folo_nn::init::constant_(&blk.gamma, 0.7).unwrap();
    }
    bb
}

fn autograd_err(e: Error) -> folo_core::Error {
    folo_core::Error::Autograd(e.to_string())
}

#[test]
fn block_gradients_match_finite_differences_for_the_input_and_every_parameter() {
    let (dim, hw) = (6usize, (5usize, 4usize));
    let mut rng = Rng::seed(3);
    let mut randn = |shape: &[usize], std: f32| Tensor::randn(shape, 0.0, std, &mut rng);
    let inputs = [
        randn(&[2, hw.0 * hw.1, dim], 0.8),
        randn(&[dim, 1, 7, 7], 0.3),
        randn(&[dim], 0.3),
        randn(&[dim], 0.2).add_scalar(1.0).unwrap(),
        randn(&[dim], 0.2),
        randn(&[4 * dim, dim], 0.4),
        randn(&[4 * dim], 0.2),
        randn(&[dim, 4 * dim], 0.4),
        randn(&[dim], 0.2),
        randn(&[dim], 0.5),
    ];
    let cfg = Conv2dConfig::new(dim, dim, 7).padding(3).groups(dim).bias(true);
    let run = |xs: &[Tensor]| -> folo_core::Result<Tensor> {
        let [x, dw, dwb, nw, nb, w1, b1, w2, b2, gamma] = xs else { unreachable!("ten inputs") };
        let blk = ConvNeXtBlock {
            dwconv: Conv2d::from_tensors(cfg, dw.clone(), Some(dwb.clone())).map_err(autograd_err)?,
            norm: LayerNorm::from_tensors(dim, Some(nw.clone()), Some(nb.clone()), CONVNEXT_NORM_EPS)
                .map_err(autograd_err)?,
            pwconv1: Linear { weight: w1.clone(), bias: Some(b1.clone()) },
            pwconv2: Linear { weight: w2.clone(), bias: Some(b2.clone()) },
            gamma: gamma.clone(),
            dim,
        };
        blk.forward_tokens(x, hw, DType::F32).map_err(autograd_err)
    };
    // `grad_check_with` weights every output element itself. A mean here would shrink the gradients below `atol`.
    let opts = GradCheck { eps: 5e-3, atol: 2e-3, rtol: 1e-2, max_checks: 24, seed: 5 };
    grad_check_with(run, &inputs, &opts).unwrap();
}

#[test]
fn block_equals_the_published_formula_and_rejects_other_shapes() {
    let mut rng = Rng::seed(11);
    let blk = ConvNeXtBlock::new(8, &mut Init::new(&mut rng)).unwrap();
    folo_nn::init::copy_(&blk.gamma, &Tensor::rand_uniform([8], -1.0, 1.0, &mut rng)).unwrap();
    let x = Tensor::randn([2, 8, 6, 5], 0.0, 1.0, &mut rng);
    let _g = no_grad();
    let got = blk.forward_tokens(&nchw_to_tokens(&x).unwrap(), (6, 5), DType::F32).unwrap();

    let y = x.conv2d(&blk.dwconv.weight, blk.dwconv.bias.as_ref(), 1, 3, 1, 8).unwrap();
    let y = y.permute([0, 2, 3, 1]).unwrap().contiguous().unwrap();
    let y = blk.pwconv1.forward(&blk.norm.forward(&y).unwrap()).unwrap().gelu().unwrap();
    let y = blk.pwconv2.forward(&y).unwrap().mul(&blk.gamma).unwrap();
    let want = x.permute([0, 2, 3, 1]).unwrap().contiguous().unwrap().add(&y).unwrap();
    assert_tensors_close(&got, &want.reshape([2, 30, 8]).unwrap(), 1e-5, "block");

    for (shape, hw) in [([2, 30, 7], (6, 5)), ([2, 30, 8], (5, 5)), ([2, 0, 8], (0, 5))] {
        assert!(blk.forward_tokens(&Tensor::zeros(shape), hw, DType::F32).is_err(), "{shape:?} {hw:?}");
    }
    assert!(ConvNeXtBlock::new(0, &mut Init::new(&mut rng)).is_err());
}

#[test]
fn pyramid_shapes_gradients_checkpointing_and_fusion_agree() {
    let mut bb = tiny_backbone(41);
    bb.eval();
    let mut rng = Rng::seed(42);
    for (h, w) in [(32usize, 32usize), (64, 96)] {
        let _g = no_grad();
        let x = Tensor::randn([2, 3, h, w], 0.0, 0.5, &mut rng);
        let (p2, p3, p4, p5, gs) = bb.forward_pyramid(&x).unwrap();
        for (p, (c, s)) in [&p2, &p3, &p4, &p5].into_iter().zip(OUT.into_iter().zip([4, 8, 16, 32])) {
            assert_eq!(p.dims(), [2, c, h / s, w / s]);
        }
        assert_eq!((gs.dims(), gs.dtype()), (&[2, OUT[3] / 2][..], DType::F32));
    }

    let x = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
    // All five outputs in one vector.
    let run = |bb: &ConvNeXtBackbone, x: &Tensor| -> folo_core::Result<Tensor> {
        let (p2, p3, p4, p5, gs) = bb.forward_pyramid(x).map_err(autograd_err)?;
        let flat =
            [p2, p3, p4, p5, gs].iter().map(Tensor::flatten_all).collect::<folo_core::Result<Vec<_>>>()?;
        Tensor::cat(&flat, 0)
    };
    let opts = GradCheck { eps: 5e-3, atol: 4e-3, rtol: 2e-2, max_checks: 24, seed: 7 };
    grad_check_with(|xs| run(&bb, &xs[0]), std::slice::from_ref(&x), &opts).unwrap();
    let opts = GradCheck { max_checks: 3, ..opts };
    assert_param_grads_match_finite_differences(&bb, || run(&bb, &x), &opts);

    let backward = |bb: &ConvNeXtBackbone| {
        let y = run(bb, &x).unwrap();
        let weights = Tensor::randn(y.shape().clone(), 0.0, 1.0, &mut Rng::seed(43));
        y.mul(&weights).unwrap().sum_all().unwrap().backward().unwrap()
    };
    let grads = backward(&bb);
    bb.set_grad_checkpoint(true);
    assert!(bb.grad_checkpoint());
    let ckpt = backward(&bb);
    for (name, p) in bb.named_parameters() {
        let (g, c) = (f32v(grads.get(&p).unwrap()), f32v(ckpt.get(&p).unwrap()));
        let (d, peak) = (max_abs_diff(&g, &c), g.iter().fold(0.0f32, |m, v| m.max(v.abs())));
        assert!(d <= 1e-5 * peak, "checkpointed gradient of `{name}` differs by {d} (largest {peak})");
    }

    let _g = no_grad();
    let outputs = |bb: &ConvNeXtBackbone, x: &Tensor| {
        let (p2, p3, p4, p5, gs) = bb.forward_pyramid(x).unwrap();
        [p2, p3, p4, p5, gs]
    };
    let before = outputs(&bb, &x);
    bb.fuse_().unwrap();
    assert!(bb.laterals.iter().all(ConvBnAct::is_fused));
    for (k, (a, b)) in before.iter().zip(&outputs(&bb, &x)).enumerate() {
        assert_tensors_close(a, b, 1e-4, &format!("fused output {k}"));
    }
    // The CPU computes in F32, whatever the input dtype and autocast say.
    let half = x.to_dtype(DType::F16).unwrap();
    for autocast in [false, true] {
        let out = folo_core::with_autocast(autocast, || outputs(&bb, &half));
        assert!(out.iter().all(|t| f32v(t).iter().all(|v| v.is_finite())), "autocast={autocast}");
    }
}

/// The transpose that also casts has its own backward on the GPU. All values here are multiples of 1/64, which both
/// dtypes hold exactly, so outputs and central differences must be exact.
#[test]
fn gradients_of_the_casting_transpose_match_central_differences() {
    let Some((dev, ctx)) = private_gpu_context() else { return };
    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let coarse = |shape: &[usize], seed: u64| -> Vec<f32> {
        let v = f32v(&Tensor::randn(shape, 0.0, 1.0, &mut Rng::seed(seed)));
        v.iter().map(|v| (v.clamp(-1.9, 1.9) * 64.0).round() / 64.0).collect()
    };
    // Whole vectors, which take the one-pass kernel, and rows and columns that are none.
    for (shape, one_pass) in [([2usize, 8, 12], true), ([2, 5, 7], false)] {
        let [b, rows, cols] = shape;
        let (x, g) = (coarse(&shape, 61), coarse(&[b, cols, rows], 62));
        let moved_to = |i: usize| {
            let (image, r, c) = (i / (rows * cols), i / cols % rows, i % cols);
            (image * cols + c) * rows + r
        };
        for (from, to) in [(DType::F32, DType::F16), (DType::F16, DType::F32)] {
            let on_gpu = |v: &[f32], dims: [usize; 3], dt| {
                Tensor::from_slice(v, dims).unwrap().to_device(dev).unwrap().to_dtype(dt).unwrap()
            };
            let traced = |f: &dyn Fn() -> Tensor| {
                ctx.trace_begin();
                let t = f();
                let ops: Vec<_> = ctx.trace_end().into_iter().map(|op| op.name).collect();
                let passes = if one_pass { ops == ["cast_transpose_vec4"] } else { ops.len() == 2 };
                assert!(passes, "{shape:?} {from:?} -> {to:?}: {ops:?}");
                f32v(&t)
            };
            let leaf = on_gpu(&x, shape, from).detach().requires_grad_();
            let y = transpose_to(&leaf, to).unwrap();
            assert_eq!((y.dims(), y.dtype()), (&[b, cols, rows][..], to));
            let seed = on_gpu(&g, [b, cols, rows], to);
            let got = traced(&|| {
                let dx = y.backward_with(&seed).unwrap().get(&leaf).unwrap().clone();
                assert_eq!((dx.dims(), dx.dtype()), (&shape[..], from));
                dx
            });
            let _ng = no_grad();
            let forward = |x: &[f32]| {
                let x = on_gpu(x, shape, from);
                traced(&|| transpose_to(&x, to).unwrap())
            };
            let y = forward(&x);
            assert!((0..x.len()).all(|i| y[moved_to(i)] == x[i]), "{shape:?} {from:?} -> {to:?}");
            let loss = |x: &[f32]| -> f64 {
                forward(x).iter().zip(&g).map(|(y, g)| f64::from(*y) * f64::from(*g)).sum()
            };
            let numeric: Vec<f64> = (0..x.len())
                .map(|i| {
                    let at = |step: f32| {
                        let mut x = x.clone();
                        x[i] += step;
                        loss(&x)
                    };
                    (at(0.25) - at(-0.25)) / 0.5
                })
                .collect();
            let exact = |v: &[f32]| v.iter().zip(&numeric).all(|(&a, &b)| f64::from(a) == b);
            assert!(exact(&got), "{shape:?} {from:?} -> {to:?}: {got:?}, want {numeric:?}");
            // A gradient that was cast but not transposed back is refused.
            assert!(!exact(&g), "{shape:?}: the check cannot tell the two layouts apart");
        }
    }
}

/// Under autocast the stem and every block normalize the map in one pass, whose outputs and gradients must be those of
/// the CPU, with and without checkpointing.
#[test]
fn fused_norms_of_the_gpu_match_the_cpu() {
    let Some((dev, ctx)) = private_gpu_context() else { return };
    let mut bb = tiny_backbone(51);
    let x = Tensor::randn([2, 3, 64, 64], 0.0, 0.5, &mut Rng::seed(52));
    let run = |bb: &ConvNeXtBackbone, x: &Tensor| {
        let (p2, p3, p4, p5, gs) = folo_core::with_autocast(true, || bb.forward_pyramid(x)).unwrap();
        let loss = [p2, p3, p4, p5, gs].into_iter().enumerate().map(|(k, t)| {
            let weights = Tensor::randn(t.shape().clone(), 0.0, 1.0, &mut Rng::seed(53 + k as u64));
            let t = t.to_dtype(DType::F32).unwrap();
            t.mul(&weights.to_device(t.device()).unwrap()).unwrap().sum_all().unwrap()
        });
        loss.reduce(|a, b| a.add(&b).unwrap()).unwrap()
    };
    let cpu = run(&bb, &x);
    let want = cpu.backward().unwrap();
    let want: Vec<_> =
        bb.named_parameters().iter().map(|(n, p)| (n.clone(), f32v(want.get(p).unwrap()))).collect();

    bb.to_device(dev).unwrap();
    let x = x.to_device(dev).unwrap();
    let caps = ctx.caps();
    let subgroups = caps.subgroups && caps.subgroup_size == (32, 32);
    let fused = subgroups && caps.max_storage_buffers >= 7 && folo_core::backend::computes_f16(dev);
    // The BatchNorm after `cnx_norm` takes any constant out again, so the gradient of its bias is only rounding, and
    // an F16 one rounds more. A tolerance relative to that gradient alone would mean nothing.
    let peak = |v: &[f32]| v.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let largest = want.iter().fold(0.0f32, |m, (_, g)| m.max(peak(g)));
    for ckpt in [false, true] {
        bb.set_grad_checkpoint(ckpt);
        ctx.trace_begin();
        let loss = run(&bb, &x);
        let grads = loss.backward().unwrap();
        let trace = ctx.trace_end();
        let (got, want_loss) = (f32v(&loss)[0], f32v(&cpu)[0]);
        assert!((got - want_loss).abs() <= 2e-2 * want_loss.abs().max(1.0), "loss {got}, want {want_loss}");
        for ((name, p), (_, want)) in bb.named_parameters().iter().zip(&want) {
            let (d, peak) = (max_abs_diff(&f32v(grads.get(p).unwrap()), want), peak(want));
            let tol = 2e-2 * peak + 1e-5 * largest;
            assert!(
                d <= tol,
                "ckpt={ckpt}: gradient of `{name}` differs by {d} (its peak {peak}, of all {largest})"
            );
        }
        // Checkpointing runs the five blocks twice.
        let count = |name: &str| trace.iter().filter(|op| op.name == name).count();
        let want = if fused { (if ckpt { 11 } else { 6 }, 6) } else { (0, 0) };
        assert_eq!((count("norm_planes_fwd"), count("norm_planes_bwd")), want, "ckpt={ckpt}");
    }
}

#[test]
fn specs_and_inputs_are_validated() {
    for name in folo_nn::io::VALID_CONVNEXT_BACKBONES {
        assert_eq!(ConvNeXtSpec::from_name(name).unwrap().name, name);
    }
    assert_eq!(ConvNeXtSpec::from_name("convnext_l"), None);
    let mut rng = Rng::seed(1);
    let mut build = |spec, c_in, out| ConvNeXtBackbone::new(spec, c_in, out, &mut Init::new(&mut rng));
    assert!(build(ConvNeXtSpec { depths: [1, 0, 1, 1], ..TINY }, 3, OUT).is_err());
    assert!(build(ConvNeXtSpec { dims: [4, 8, 0, 8], ..TINY }, 3, OUT).is_err());
    assert!(build(TINY, 0, OUT).is_err());
    assert!(build(TINY, 3, [8, 8, 8, 9]).is_err());
    let bb = build(TINY, 3, OUT).unwrap();
    for bad in [&[1usize, 4, 32, 32][..], &[1, 3, 48, 32], &[1, 3, 0, 32], &[3, 32, 32]] {
        assert!(bb.forward_pyramid(&Tensor::zeros(bad)).is_err(), "{bad:?}");
    }
}
