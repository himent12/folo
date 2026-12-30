//! Layers and the Module trait: names, modes, gradient checks, hand-computed BatchNorm values, fusion.

use folo_core::rng::Rng;
use folo_core::testing::GradCheck;
use folo_core::{DType, Tensor, autocast, no_grad};
use folo_nn::*;

mod common;
#[path = "../../folo-core/benches/common/null_backend.rs"]
mod null_backend;
use common::{assert_bits_eq, assert_max_diff, bits, close_f64 as close, f32s, gc, in_threads, randomize_bn};

fn no_grad_run<R>(f: impl FnOnce() -> R) -> R {
    let _g = no_grad();
    f()
}

fn no_grad_fwd(m: &dyn Layer, x: &Tensor) -> Tensor {
    no_grad_run(|| m.forward(x).unwrap())
}

#[test]
fn names_order_counts_and_modes() {
    let mut rng = Rng::seed(0);
    let stem = ConvBnAct::new(3, 16, 3, 2, 1, Activation::Silu, &mut rng);
    assert_eq!(stem.num_parameters(), 464);
    stem.eval();
    assert_eq!(no_grad_fwd(&stem, &Tensor::zeros([1, 3, 640, 640])).dims(), &[1, 16, 320, 320]);

    let model = Sequential::new()
        .push_named("stem", stem)
        .push_named(
            "blocks",
            ModuleList::new(vec![ConvBnAct::new(16, 16, 3, 1, 4, Activation::Silu, &mut rng)]),
        )
        .push_named("out", Conv2d::new(Conv2dConfig::new(16, 4, 1), &mut rng));
    let names: Vec<_> = model.named_tensors().into_iter().map(|t| (t.name, t.kind)).collect();
    assert_eq!(
        names.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        [
            "stem.conv.weight",
            "stem.bn.weight",
            "stem.bn.bias",
            "stem.bn.running_mean",
            "stem.bn.running_var",
            "blocks.0.conv.weight",
            "blocks.0.bn.weight",
            "blocks.0.bn.bias",
            "blocks.0.bn.running_mean",
            "blocks.0.bn.running_var",
            "out.weight",
            "out.bias",
        ]
    );
    assert_eq!(model.named_buffers().len(), 4);
    assert!(names.iter().filter(|(n, _)| n.contains("running")).all(|(_, k)| *k == TensorKind::Buffer));
    assert_eq!(model.named_parameters()[3].1.dims(), &[16, 4, 3, 3]);

    assert!(!model.is_training());
    model.train();
    assert!(model.is_training());
    model.eval();
    let mut bns = Vec::new();
    model.for_each_module(&mut |path, m| {
        if let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>() {
            bns.push((path.to_string(), bn.mode().unwrap().is_training()));
        }
    });
    assert_eq!(bns, [("stem.bn".into(), false), ("blocks.0.bn".into(), false)]);
    model.train();
    assert!(model.is_training());

    let again = ConvBnAct::new(3, 16, 3, 2, 1, Activation::Silu, &mut Rng::seed(0));
    let first = f32s(&model.named_parameters()[0].1);
    assert_eq!(f32s(&again.conv.weight), first);
    assert!(first.iter().all(|v| v.abs() <= 1.0 / 27f32.sqrt()));
}

#[test]
fn simple_layers() {
    let x = Tensor::from_vec((0..32).map(|v| v as f32).collect(), [1, 2, 4, 4]).unwrap();
    let up = Upsample::nearest(2).forward(&x).unwrap();
    assert_eq!((up.dims(), &f32s(&up)[..4]), (&[1, 2, 8, 8][..], &[0., 0., 1., 1.][..]));
    let mp = MaxPool2d::new(5, 1, 2).forward(&x).unwrap();
    assert_eq!((mp.dims(), f32s(&mp)[0]), (&[1, 2, 4, 4][..], 10.0));
    assert_eq!(Concat::channels().forward(&[&x, &mp]).unwrap().dims(), &[1, 4, 4, 4]);
    assert_eq!(f32s(&Identity.forward(&x).unwrap()), f32s(&x));

    let a = Tensor::from_slice(&[-1.0f32, 2.0], [2]).unwrap();
    assert_eq!(f32s(&Activation::LeakyRelu(0.1).forward(&a).unwrap()), [-0.1, 2.0]);
    assert_eq!(f32s(&Activation::Relu.forward(&a).unwrap()), [0.0, 2.0]);
    close(
        &f32s(&Activation::Silu.forward(&a).unwrap()),
        &[-1.0 / (1.0 + 1f64.exp()), 2.0 / (1.0 + (-2f64).exp())],
        1e-6,
    );

    let mut rng = Rng::seed(3);
    let lin = Linear::new(4, 3, true, &mut rng);
    let y = lin.forward(&Tensor::ones([2, 5, 4])).unwrap();
    assert_eq!(y.dims(), &[2, 5, 3]);
    let (w, b) = (lin.weight.to_vec2::<f32>().unwrap(), f32s(lin.bias.as_ref().unwrap()));
    let want: Vec<f64> = (0..3).map(|o| w[o].iter().map(|&v| v as f64).sum::<f64>() + b[o] as f64).collect();
    close(&f32s(&y)[..3], &want, 1e-6);
    assert!(Conv2d::try_new(Conv2dConfig::new(3, 4, 3).groups(2), &mut rng).is_err());
}

#[test]
fn conv2d_grad_check_groups_stride_dilation() {
    let (mut rng, opts) = (Rng::seed(1), GradCheck { max_checks: 24, ..Default::default() });
    for cfg in [
        Conv2dConfig::new(4, 6, 3).stride(2).groups(2),
        Conv2dConfig::new(4, 4, 3).groups(4).padding(2).dilation(2),
        Conv2dConfig::new(3, 2, 1).bias(false),
    ] {
        let conv = Conv2d::new(cfg, &mut rng);
        let mut inputs =
            vec![Tensor::randn([2, cfg.in_channels, 6, 6], 0.0, 1.0, &mut rng), conv.weight.detach()];
        inputs.extend(conv.bias.as_ref().map(Tensor::detach));
        gc(&inputs, &opts, |v| Conv2d::from_tensors(cfg, v[1].clone(), v.get(2).cloned())?.forward(&v[0]));
    }
}

#[test]
fn batchnorm_and_conv_block_grad_check_in_train_mode() {
    let (mut rng, opts) = (Rng::seed(2), GradCheck { max_checks: 32, ..Default::default() });
    let mk_bn = |c, w: &Tensor, b: &Tensor| {
        BatchNorm2d::from_tensors(
            w.clone(),
            b.clone(),
            Tensor::zeros([c]),
            Tensor::ones([c]),
            BN_EPS,
            BN_MOMENTUM,
        )
    };
    let inputs = [
        Tensor::randn([2, 3, 4, 4], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([3], 0.5, 1.5, &mut rng),
        Tensor::rand_uniform([3], -0.5, 0.5, &mut rng),
    ];
    gc(&inputs, &opts, |v| mk_bn(3, &v[1], &v[2])?.forward(&v[0]));

    let x = Tensor::randn([2, 8, 6, 6], 0.0, 1.0, &mut rng);
    let blk = ConvBnAct::new(8, 8, 3, 2, 2, Activation::Silu, &mut rng);
    let inputs =
        [x, blk.conv.weight.detach(), Tensor::rand_uniform([8], 0.5, 1.5, &mut rng), Tensor::zeros([8])];
    gc(&inputs, &opts, |v| {
        let conv = Conv2d::from_tensors(*blk.conv.config(), v[1].clone(), None)?;
        ConvBnAct { conv, bn: Some(mk_bn(8, &v[2], &v[3])?), act: Activation::Silu }.forward(&v[0])
    });
}

#[test]
fn batchnorm_hand_computed_train_and_eval() {
    let bn = BatchNorm2d::new(1);
    no_grad_run(|| {
        bn.weight.fill_assign(2.0).unwrap();
        bn.bias.fill_assign(0.5).unwrap();
    });
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [2, 1, 1, 2]).unwrap();
    close(
        &f32s(&bn.forward(&x).unwrap()),
        &[-2.1822089039291006, -0.3940696346430336, 1.3940696346430337, 3.1822089039291006],
        1e-6,
    );
    close(&f32s(&bn.running_mean), &[0.075], 1e-7);
    close(&f32s(&bn.running_var), &[1.02], 1e-7);
    bn.eval();
    let rm = f32s(&bn.running_mean);
    close(
        &f32s(&bn.forward(&x).unwrap()),
        &[2.3308756862901383, 4.310200752549747, 6.289525818809356, 8.268850885068964],
        1e-6,
    );
    assert_eq!(f32s(&bn.running_mean), rm);
    bn.train();
    assert!(bn.forward(&Tensor::ones([1, 1, 1, 1])).is_err());
    assert!(bn.forward(&Tensor::ones([1, 2, 2, 2])).is_err());
}

#[test]
fn running_stats_guard_restores_after_non_finite_batch() {
    let mut rng = Rng::seed(4);
    let m = Sequential::new().push_named("a", ConvBnAct::new(2, 3, 3, 1, 1, Activation::Silu, &mut rng));
    m.forward(&Tensor::randn([2, 2, 4, 4], 0.0, 1.0, &mut rng)).unwrap();
    let bufs = |m: &Sequential| m.named_buffers().iter().map(|(_, t)| f32s(t)).collect::<Vec<_>>();
    let (before, snap) = (bufs(&m), RunningStats::capture(&m).unwrap());
    let mut bad = f32s(&Tensor::randn([2, 2, 4, 4], 0.0, 1.0, &mut rng));
    bad[5] = f32::NAN;
    m.forward(&Tensor::from_vec(bad, [2, 2, 4, 4]).unwrap()).unwrap();
    assert!(!RunningStats::all_finite(&m).unwrap());
    snap.restore().unwrap();
    assert!(RunningStats::all_finite(&m).unwrap() && before == bufs(&m));
}

#[test]
fn fused_conv_matches_unfused_eval() {
    let mut rng = Rng::seed(5);
    for (k, s, g) in [(3, 1, 1), (3, 2, 4), (1, 1, 1)] {
        let mut blk = ConvBnAct::new(8, 8, k, s, g, Activation::Silu, &mut rng);
        for _ in 0..3 {
            blk.forward(&Tensor::randn([2, 8, 6, 6], 0.5, 2.0, &mut rng)).unwrap();
        }
        no_grad_run(|| {
            let bn = blk.bn.as_ref().unwrap();
            bn.weight.copy_from(&Tensor::rand_uniform([8], 0.5, 1.5, &mut rng)).unwrap();
            bn.bias.copy_from(&Tensor::rand_uniform([8], -0.5, 0.5, &mut rng)).unwrap();
        });
        blk.eval();
        let x = Tensor::randn([2, 8, 6, 6], 0.0, 1.0, &mut rng);
        let want = no_grad_run(|| {
            f32s(
                &blk.act
                    .forward(&blk.bn.as_ref().unwrap().forward(&blk.conv.forward(&x).unwrap()).unwrap())
                    .unwrap(),
            )
        });
        assert_max_diff(&f32s(&no_grad_fwd(&blk, &x)), &want, 1e-5, &format!("k{k} s{s} g{g} fold"));
        blk.fuse_().unwrap();
        assert!(blk.is_fused());
        assert_eq!(
            blk.named_tensors().into_iter().map(|t| t.name).collect::<Vec<_>>(),
            ["conv.weight", "conv.bias"]
        );
        assert_max_diff(&f32s(&no_grad_fwd(&blk, &x)), &want, 1e-5, &format!("k{k} s{s} g{g} fused"));
    }
}

#[test]
fn linear_cpu_no_grad_fast_path_matches_grad_path() {
    let mut rng = Rng::seed(9);
    let check = |lin: &Linear, x: &Tensor, tag: &str| {
        assert_max_diff(&f32s(&lin.forward(x).unwrap()), &f32s(&no_grad_fwd(lin, x)), 1e-5, tag);
    };
    for (has_bias, shape) in
        [(true, vec![5, 16]), (false, vec![5, 16]), (true, vec![2, 4, 16]), (false, vec![2, 3, 16])]
    {
        let lin = Linear::new(16, 12, has_bias, &mut rng);
        check(&lin, &Tensor::randn(shape, 0.0, 1.0, &mut rng), &format!("has_bias={has_bias}"));
    }
    let lin = Linear::new(8, 8, true, &mut rng);
    check(&lin, &lin.weight.clone(), "aliased linear");
}

#[test]
fn linear_reuse_tracks_bias_partial_writes_and_train_eval_transitions() -> Result<()> {
    let mut rng = Rng::seed(521);
    let mut layer = Linear::new(256, 512, true, &mut rng);
    let x = Tensor::randn([1, 2, 256], 0., 1., &mut rng).requires_grad_();
    let run = |l: &Linear| bits(&no_grad_fwd(l, &x));
    layer.eval();
    let cold = run(&layer);
    assert_eq!(cold, run(&layer));
    let bias = layer.bias.as_ref().unwrap();
    no_grad_run(|| bias.update_f32(|b| b[7] += 2.))?;
    let updated = run(&layer);
    assert_ne!(cold[7], updated[7]);
    assert_eq!(&cold[8..512], &updated[8..512]);

    // Eval with gradients must still record all three edges.
    let loss = layer.forward(&x)?.sum_all()?;
    let grads = loss.backward()?;
    for t in [&x, &layer.weight, bias] {
        assert_eq!(grads.get(t).unwrap().dims(), t.dims());
    }
    layer.train();
    let saved = layer.forward(&x)?.sum_all()?;
    no_grad_run(|| layer.weight.narrow(0, 7, 1)?.narrow(1, 12, 13)?.fill_assign(0.5))?;
    assert!(saved.backward().is_err());
    let changed = run(&layer);
    assert_ne!(updated[7], changed[7]);
    assert_eq!(changed, run(&layer));
    layer.eval();
    assert_eq!(changed, run(&layer));

    layer.to_dtype(folo_core::DType::F16)?;
    let x16 = x.to_dtype(folo_core::DType::F16)?;
    assert!(no_grad_run(|| layer.forward(&x16)).is_err());
    layer.to_dtype(folo_core::DType::F32)?;
    let converted = run(&layer);
    assert_ne!(converted, changed);
    assert_eq!(converted, run(&layer));
    Ok(())
}

#[test]
fn linear_shared_storage_and_replaced_parameters_match_the_graph() -> Result<()> {
    let mut rng = Rng::seed(317);
    let mut l = Linear::new(256, 256, true, &mut rng);
    let x = Tensor::randn([1, 256], 0., 0.5, &mut rng);
    let check = |l: &Linear, x: &Tensor| -> Result<()> {
        let expected = bits(&l.forward(x)?);
        for _ in 0..3 {
            assert_eq!(bits(&no_grad_fwd(l, x)), expected);
        }
        Ok(())
    };
    check(&l, &x)?;
    check(&l, &l.weight.narrow(0, 2, 1)?)?;
    l.bias = Some(x.reshape([256])?);
    check(&l, &x)?;
    l.bias = Some(l.weight.narrow(0, 3, 1)?.reshape([256])?);
    check(&l, &x)?;
    l.bias = None;
    l.weight = Tensor::randn([256, 256], 0., 0.1, &mut rng);
    check(&l, &x)?;
    l.weight = l.weight.t()?;
    check(&l, &x)?;
    Ok(())
}

/// The graph of a linear layer must not keep the handle of its input, whether or not the input required grad then: a
/// leaf that is switched off and dropped gets its gradient from another graph (as core's `EdgeTarget::Leaf` says).
#[test]
fn linear_does_not_keep_its_input_alive() -> Result<()> {
    let mut rng = Rng::seed(5);
    let l = Linear::new(4, 3, true, &mut rng);
    for (shape, frozen) in [(vec![2, 4], true), (vec![2, 4], false), (vec![1, 2, 4], true)] {
        let x = Tensor::randn(shape, 0., 1., &mut rng);
        x.set_requires_grad(!frozen);
        let early = l.forward(&x)?;
        x.set_requires_grad(true);
        let (id, want, loss) = (x.id(), bits(&x.mul_scalar(2.)?), x.square()?.sum_all()?);
        x.set_requires_grad(false);
        assert!(loss.backward()?.is_empty(), "switched off, frozen={frozen}");
        drop(x);
        let grads = loss.backward()?;
        let got = grads.iter().find(|(k, _)| *k == id).map(|(_, g)| bits(g));
        assert_eq!(got, Some(want), "dropped, frozen={frozen}");
        assert!(early.sum_all()?.backward()?.get(&l.weight).is_some());
    }
    Ok(())
}

/// `Linear` as the graph of separate ops its one node replaces.
fn linear_composite(l: &Linear, x: &Tensor) -> Result<Tensor> {
    let (o, i) = l.weight.dims2()?;
    let mut dims = x.dims().to_vec();
    *dims.last_mut().unwrap() = o;
    let mut y = x.reshape([x.numel() / i, i])?.matmul(&l.weight.t()?)?;
    if let Some(b) = &l.bias {
        y = y.add(b)?;
    }
    Ok(y.reshape(dims)?)
}

#[test]
fn recorded_linear_matches_the_composite_bit_for_bit() -> Result<()> {
    let mut rng = Rng::seed(733);
    let base = Tensor::randn([3, 5, 24], 0., 1., &mut rng);
    let inputs = [
        ("3-D", base.clone()),
        ("2-D", base.reshape([15, 24])?),
        ("strided", Tensor::randn([24, 5, 3], 0., 1., &mut rng).transpose(0, 2)?),
        ("4-D", base.reshape([3, 1, 5, 24])?),
        ("1-D", Tensor::randn([24], 0., 1., &mut rng)),
    ];
    for (tag, input) in &inputs {
        for case in 0..16 {
            let [has_bias, x_grad, w_grad, b_grad] = [0, 1, 2, 3].map(|bit| case >> bit & 1 == 1);
            let l = Linear::new(24, 10, has_bias, &mut rng);
            l.weight.set_requires_grad(w_grad);
            if let Some(b) = &l.bias {
                b.set_requires_grad(b_grad);
            }
            let x = input.detach();
            x.set_requires_grad(x_grad);
            // A non-leaf input that two branches share: gradient sums must keep their order too.
            let run = |f: &dyn Fn(&Tensor) -> Result<Tensor>| -> Result<Tensor> {
                let h = x.mul_scalar(1.5)?;
                Ok(f(&h)?.add(&f(&h.silu()?)?)?)
            };
            let (y, want) = (run(&|h| l.forward(h))?, run(&|h| linear_composite(&l, h))?);
            let tag = format!("{tag} case {case:04b}");
            assert_eq!((y.dims(), bits(&y)), (want.dims(), bits(&want)), "{tag}: forward");
            assert_eq!(y.requires_grad(), want.requires_grad(), "{tag}");
            if !y.requires_grad() {
                continue;
            }
            let seed = Tensor::randn(y.dims(), 0., 1., &mut rng);
            let (got, want) = (y.backward_with(&seed)?, want.backward_with(&seed)?);
            assert_eq!(got.len(), want.len(), "{tag}");
            for t in [Some(&x), Some(&l.weight), l.bias.as_ref()].into_iter().flatten() {
                assert_eq!(got.get(t).map(bits), want.get(t).map(bits), "{tag}: gradient of {:?}", t.dims());
            }
        }
    }
    Ok(())
}

#[test]
fn linear_weight_gradient_is_contiguous_where_that_is_faster() -> Result<()> {
    let mut rng = Rng::seed(734);
    // Few and many rows of narrow, square and wide layers, on both sides of the rule and of the GEMM's own splits.
    for (rows, i, o, contiguous) in [
        (12, 16, 48, true),
        (16, 16, 48, true),
        (17, 16, 48, false),
        (300, 96, 64, true),
        (300, 64, 64, true),
        (300, 64, 96, false),
        (2047, 96, 24, true),
        (2048, 96, 24, false),
        (2048, 260, 256, false),
        (2048, 260, 257, true),
        (2100, 24, 8, false),
        (2100, 8, 24, false),
    ] {
        let l = Linear::new(i, o, true, &mut rng);
        let x = Tensor::randn([rows, i], 0., 1., &mut rng).requires_grad_();
        let seed = Tensor::randn([rows, o], 0., 1., &mut rng);
        let want = in_threads(1, || linear_composite(&l, &x).unwrap().backward_with(&seed))?;
        for threads in [1, 4] {
            let got = in_threads(threads, || l.forward(&x).unwrap().backward_with(&seed))?;
            let tag = format!("[{rows},{i}->{o}] on {threads} threads");
            for t in [&x, &l.weight, l.bias.as_ref().unwrap()] {
                assert_bits_eq(got.get(t).unwrap(), want.get(t).unwrap(), &format!("{tag}: {:?}", t.dims()));
            }
            assert_eq!(got.get(&l.weight).unwrap().is_contiguous(), contiguous, "{tag}");
        }
    }
    let opts = GradCheck { max_checks: 40, ..Default::default() };
    for (rows, i, o) in [(4, 5, 7), (9, 5, 7), (9, 7, 5)] {
        let inputs = [[rows, i], [o, i], [1, o]].map(|s| Tensor::randn(s, 0., 1., &mut rng));
        gc(&inputs, &opts, |v| Linear::from_tensors(v[1].clone(), Some(v[2].reshape([o])?))?.forward(&v[0]));
    }
    Ok(())
}

#[test]
fn recorded_linear_with_computed_and_tied_operands() -> Result<()> {
    let mut rng = Rng::seed(736);
    let x = Tensor::randn([7, 12], 0., 1., &mut rng).requires_grad_();
    let w = Tensor::randn([12, 12], 0., 1., &mut rng).requires_grad_();
    let b = Tensor::randn([12], 0., 1., &mut rng).requires_grad_();
    let mut check = |tag: &str, leaves: &[&Tensor], f: &dyn Fn(bool) -> Result<Tensor>| -> Result<()> {
        let (y, want) = (f(true)?, f(false)?);
        assert_bits_eq(&y, &want, tag);
        let seed = Tensor::randn(y.dims(), 0., 1., &mut rng);
        let (got, want) = (y.backward_with(&seed)?, want.backward_with(&seed)?);
        assert_eq!((got.len(), want.len()), (leaves.len(), leaves.len()), "{tag}");
        for t in leaves {
            assert_bits_eq(got.get(t).unwrap(), want.get(t).unwrap(), &format!("{tag} {:?}", t.dims()));
        }
        Ok(())
    };
    let forward =
        |l: &Linear, x: &Tensor, one_node| if one_node { l.forward(x) } else { linear_composite(l, x) };

    // Weight and bias come out of other ops, and two calls share them.
    check("computed", &[&x, &w, &b], &|one_node| {
        let l = Linear::from_tensors(w.mul_scalar(1.5)?, Some(b.silu()?))?;
        Ok(forward(&l, &x, one_node)?.add(&forward(&l, &x.silu()?, one_node)?)?)
    })?;
    check("tied leaf", &[&w], &|one_node| forward(&Linear::from_tensors(w.clone(), None)?, &w, one_node))?;
    check("tied non-leaf", &[&w, &b], &|one_node| {
        let h = w.silu()?;
        forward(&Linear::from_tensors(h.clone(), Some(b.clone()))?, &h, one_node)
    })?;

    // Three operands from one tensor: its gradient is input + weight + bias, summed in that order.
    let tied = Linear::from_tensors(w.clone(), Some(w.narrow(0, 3, 1)?.reshape([12])?))?;
    let y = tied.forward(&w)?;
    let seed = Tensor::randn(y.dims(), 0., 1., &mut rng);
    let own = |t: &Tensor| t.detach().requires_grad_();
    let (x, l) = (own(&w), Linear::from_tensors(own(&w), tied.bias.as_ref().map(own))?);
    let parts = l.forward(&x)?.backward_with(&seed)?;
    let want = parts.get(&x).unwrap().add(parts.get(&l.weight).unwrap())?;
    want.narrow(0, 3, 1)?.add_assign(&parts.get(l.bias.as_ref().unwrap()).unwrap().reshape([1, 12])?)?;
    assert_bits_eq(y.backward_with(&seed)?.get(&w).unwrap(), &want, "tied input, weight and bias");
    Ok(())
}

#[test]
fn linear_backward_keeps_f32_precision_under_an_f16_seed() -> Result<()> {
    // 65536 is finite in F32 and infinite in F16.
    let x = Tensor::ones([1, 1]).requires_grad_();
    let l = Linear::from_tensors(Tensor::full([1, 1], 65536.).requires_grad_(), None)?;
    let grads = l.forward(&x)?.backward_with(&Tensor::ones([1, 1]).to_dtype(DType::F16)?)?;
    assert_eq!((f32s(grads.get(&x).unwrap()), f32s(grads.get(&l.weight).unwrap())), (vec![65536.], vec![1.]));

    let mut rng = Rng::seed(737);
    let x = Tensor::randn([2, 3, 8], 0., 1., &mut rng).requires_grad_();
    let l = Linear::new(8, 6, true, &mut rng);
    let y = l.forward(&x)?;
    let seed = Tensor::randn(y.dims(), 0., 1., &mut rng).to_dtype(DType::F16)?;
    let (got, want) = (y.backward_with(&seed)?, y.backward_with(&seed.to_dtype(DType::F32)?)?);
    for t in [&x, &l.weight, l.bias.as_ref().unwrap()] {
        assert_eq!(got.get(t).unwrap().dtype(), DType::F32);
        assert_bits_eq(got.get(t).unwrap(), want.get(t).unwrap(), "F16 seed");
    }
    Ok(())
}

/// The CPU does not compute in F16, so this checks the dtypes on a backend that has no kernels. Autograd refuses a
/// gradient whose dtype is not its input's.
#[test]
fn linear_gradients_have_their_operands_dtypes_for_every_seed() -> Result<()> {
    let dtypes = [DType::F32, DType::F16];
    let leaf = |dims: &[usize], dtype| -> Result<Tensor> {
        Ok(Tensor::zeros_with(dims, dtype, null_backend::null_device())?.requires_grad_())
    };
    let _amp = autocast();
    for case in 0..16 {
        let [x_dtype, w_dtype, b_dtype, seed] = [0, 1, 2, 3].map(|bit| dtypes[case >> bit & 1]);
        let x = leaf(&[2, 3, 8], x_dtype)?;
        let l = Linear::from_tensors(leaf(&[6, 8], w_dtype)?, Some(leaf(&[6], b_dtype)?))?;
        let y = l.forward(&x)?;
        assert_eq!(y.dtype(), DType::F16);
        let grads = y.backward_with(&y.detach().to_dtype(seed)?)?;
        for t in [&x, &l.weight, l.bias.as_ref().unwrap()] {
            let what = format!("x {x_dtype}, weight {w_dtype}, bias {b_dtype}, seed {seed}");
            assert_eq!(grads.get(t).unwrap().dtype(), t.dtype(), "{what}");
        }
    }
    Ok(())
}

#[test]
fn cpu_batch_norm_backward_uses_the_scale_and_shift_of_its_forward() -> Result<()> {
    let mut rng = Rng::seed(738);
    for act in [Activation::Identity, Activation::Silu, Activation::Relu] {
        let bn = BatchNorm2d::new(4);
        randomize_bn(&bn, 4, &mut rng);
        let x = Tensor::randn([2, 4, 3, 3], 0., 1., &mut rng).requires_grad_();
        let seed = Tensor::randn(x.dims(), 0., 1., &mut rng);
        let y = bn.forward_act(&x, act)?;
        let want = y.backward_with(&seed)?;
        no_grad_run(|| bn.weight.fill_assign(7.).and_then(|_| bn.bias.fill_assign(-3.)))?;
        let got = y.backward_with(&seed)?;
        for t in [&x, &bn.weight, &bn.bias] {
            assert_bits_eq(got.get(t).unwrap(), want.get(t).unwrap(), &format!("{act:?} {:?}", t.dims()));
        }
    }
    Ok(())
}

#[test]
fn linear_and_batch_norm_pin_only_what_their_backward_reads() -> Result<()> {
    use folo_core::Error::ModifiedInPlace;
    let mut rng = Rng::seed(734);
    let zero = |t: &Tensor| no_grad_run(|| t.fill_assign(0.));
    let l = Linear::new(8, 6, true, &mut rng);
    let leaf = Tensor::randn([2, 3, 8], 0., 1., &mut rng).requires_grad_();

    let x = leaf.mul_scalar(2.)?;
    let y = l.forward(&x)?;
    assert_eq!((y.storage_ref_count(), x.storage_ref_count()), (1, 3), "x: handle, closure, version check");
    zero(&y)?;
    zero(l.bias.as_ref().unwrap())?;
    assert_eq!(y.sum_all()?.backward()?.len(), 3);
    zero(&x)?;
    assert!(matches!(y.sum_all()?.backward(), Err(ModifiedInPlace { op: "linear", .. })));
    let y = l.forward(&leaf)?;
    zero(&l.weight)?;
    assert!(matches!(y.sum_all()?.backward(), Err(ModifiedInPlace { op: "linear", .. })));

    // A frozen weight needs no gradient, so its input is free to go.
    l.weight.set_requires_grad(false);
    let x = leaf.mul_scalar(2.)?;
    let y = l.forward(&x)?;
    assert_eq!(x.storage_ref_count(), 1);
    zero(&x)?;
    assert_eq!(y.sum_all()?.backward()?.len(), 2);

    let bn = BatchNorm2d::new(4);
    bn.train();
    for act in [Activation::Identity, Activation::Silu, Activation::Relu] {
        let x = Tensor::randn([2, 4, 3, 3], 0., 1., &mut rng).requires_grad_();
        let y = bn.forward_act(&x, act)?;
        assert_eq!(y.storage_ref_count(), 1, "{act:?}");
        zero(&y)?;
        assert_eq!(y.sum_all()?.backward()?.len(), 3, "{act:?}");
        zero(&x)?;
        assert!(matches!(y.sum_all()?.backward(), Err(ModifiedInPlace { .. })), "{act:?}");
    }
    Ok(())
}
