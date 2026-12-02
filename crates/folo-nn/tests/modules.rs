//! Layers and the Module trait: names, modes, gradient checks, hand-computed BatchNorm values, fusion.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Tensor, no_grad};
use folo_nn::*;

fn close(a: &[f32], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x as f64 - y).abs() <= tol * (1.0 + y.abs()), "element {i}: {x} vs {y}");
    }
}

fn assert_max_diff(a: &[f32], b: &[f32], tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: len mismatch");
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(worst <= tol, "{label}: max diff {worst}");
}

fn no_grad_fwd(m: &dyn Layer, x: &Tensor) -> Tensor {
    let _g = no_grad();
    m.forward(x).unwrap()
}

fn core(e: Error) -> folo_core::Error {
    match e {
        Error::Core(c) => c,
        other => folo_core::Error::InvalidArgument { op: "test", msg: other.to_string() },
    }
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
    let first = model.named_parameters()[0].1.to_vec::<f32>().unwrap();
    assert_eq!(again.conv.weight.to_vec::<f32>().unwrap(), first);
    assert!(first.iter().all(|v| v.abs() <= 1.0 / 27f32.sqrt()));
}

#[test]
fn simple_layers() {
    let x = Tensor::from_vec((0..32).map(|v| v as f32).collect(), [1, 2, 4, 4]).unwrap();
    let up = Upsample::nearest(2).forward(&x).unwrap();
    assert_eq!((up.dims(), &up.to_vec::<f32>().unwrap()[..4]), (&[1, 2, 8, 8][..], &[0., 0., 1., 1.][..]));
    let mp = MaxPool2d::new(5, 1, 2).forward(&x).unwrap();
    assert_eq!((mp.dims(), mp.to_vec::<f32>().unwrap()[0]), (&[1, 2, 4, 4][..], 10.0));
    assert_eq!(Concat::channels().forward(&[&x, &mp]).unwrap().dims(), &[1, 4, 4, 4]);
    assert_eq!(Identity.forward(&x).unwrap().to_vec::<f32>().unwrap(), x.to_vec::<f32>().unwrap());

    let a = Tensor::from_slice(&[-1.0f32, 2.0], [2]).unwrap();
    assert_eq!(Activation::LeakyRelu(0.1).forward(&a).unwrap().to_vec::<f32>().unwrap(), [-0.1, 2.0]);
    assert_eq!(Activation::Relu.forward(&a).unwrap().to_vec::<f32>().unwrap(), [0.0, 2.0]);
    close(
        &Activation::Silu.forward(&a).unwrap().to_vec::<f32>().unwrap(),
        &[-1.0 / (1.0 + 1f64.exp()), 2.0 / (1.0 + (-2f64).exp())],
        1e-6,
    );
    let mut rng = Rng::seed(3);
    let lin = Linear::new(4, 3, true, &mut rng);
    let y = lin.forward(&Tensor::ones([2, 5, 4])).unwrap();
    assert_eq!(y.dims(), &[2, 5, 3]);
    let (w, b) = (lin.weight.to_vec2::<f32>().unwrap(), lin.bias.as_ref().unwrap().to_vec::<f32>().unwrap());
    let want: Vec<f64> = (0..3).map(|o| w[o].iter().map(|&v| v as f64).sum::<f64>() + b[o] as f64).collect();
    close(&y.to_vec::<f32>().unwrap()[..3], &want, 1e-6);
    assert!(Conv2d::try_new(Conv2dConfig::new(3, 4, 3).groups(2), &mut rng).is_err());
}

#[test]
fn conv2d_grad_check_groups_stride_dilation() {
    let mut rng = Rng::seed(1);
    let opts = GradCheck { max_checks: 24, ..Default::default() };
    for cfg in [
        Conv2dConfig::new(4, 6, 3).stride(2).groups(2),
        Conv2dConfig::new(4, 4, 3).groups(4).padding(2).dilation(2),
        Conv2dConfig::new(3, 2, 1).bias(false),
    ] {
        let conv = Conv2d::new(cfg, &mut rng);
        let mut inputs =
            vec![Tensor::randn([2, cfg.in_channels, 6, 6], 0.0, 1.0, &mut rng), conv.weight.detach()];
        inputs.extend(conv.bias.as_ref().map(Tensor::detach));
        grad_check_with(
            |v| {
                Conv2d::from_tensors(cfg, v[1].clone(), v.get(2).cloned())
                    .map_err(core)?
                    .forward(&v[0])
                    .map_err(core)
            },
            &inputs,
            &opts,
        )
        .unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
    }
}

#[test]
fn batchnorm_and_conv_block_grad_check_in_train_mode() {
    let mut rng = Rng::seed(2);
    let opts = GradCheck { max_checks: 32, ..Default::default() };
    let mk_bn = |c, w: &Tensor, b: &Tensor| {
        BatchNorm2d::from_tensors(
            w.clone(),
            b.clone(),
            Tensor::zeros([c]),
            Tensor::ones([c]),
            BN_EPS,
            BN_MOMENTUM,
        )
        .map_err(core)
    };
    let inputs = [
        Tensor::randn([2, 3, 4, 4], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([3], 0.5, 1.5, &mut rng),
        Tensor::rand_uniform([3], -0.5, 0.5, &mut rng),
    ];
    grad_check_with(|v| mk_bn(3, &v[1], &v[2])?.forward(&v[0]).map_err(core), &inputs, &opts).unwrap();

    let x = Tensor::randn([2, 8, 6, 6], 0.0, 1.0, &mut rng);
    let blk = ConvBnAct::new(8, 8, 3, 2, 2, Activation::Silu, &mut rng);
    let inputs =
        [x, blk.conv.weight.detach(), Tensor::rand_uniform([8], 0.5, 1.5, &mut rng), Tensor::zeros([8])];
    grad_check_with(
        |v| {
            let conv = Conv2d::from_tensors(*blk.conv.config(), v[1].clone(), None).map_err(core)?;
            ConvBnAct { conv, bn: Some(mk_bn(8, &v[2], &v[3])?), act: Activation::Silu }
                .forward(&v[0])
                .map_err(core)
        },
        &inputs,
        &opts,
    )
    .unwrap();
}

#[test]
fn batchnorm_hand_computed_train_and_eval() {
    let bn = BatchNorm2d::new(1);
    {
        let _g = no_grad();
        bn.weight.fill_assign(2.0).unwrap();
        bn.bias.fill_assign(0.5).unwrap();
    }
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [2, 1, 1, 2]).unwrap();
    close(
        &bn.forward(&x).unwrap().to_vec::<f32>().unwrap(),
        &[-2.1822089039291006, -0.3940696346430336, 1.3940696346430337, 3.1822089039291006],
        1e-6,
    );
    close(&bn.running_mean.to_vec::<f32>().unwrap(), &[0.075], 1e-7);
    close(&bn.running_var.to_vec::<f32>().unwrap(), &[1.02], 1e-7);
    bn.eval();
    let rm = bn.running_mean.to_vec::<f32>().unwrap();
    close(
        &bn.forward(&x).unwrap().to_vec::<f32>().unwrap(),
        &[2.3308756862901383, 4.310200752549747, 6.289525818809356, 8.268850885068964],
        1e-6,
    );
    assert_eq!(bn.running_mean.to_vec::<f32>().unwrap(), rm);
    bn.train();
    assert!(bn.forward(&Tensor::ones([1, 1, 1, 1])).is_err());
    assert!(bn.forward(&Tensor::ones([1, 2, 2, 2])).is_err());
}

#[test]
fn running_stats_guard_restores_after_non_finite_batch() {
    let mut rng = Rng::seed(4);
    let m = Sequential::new().push_named("a", ConvBnAct::new(2, 3, 3, 1, 1, Activation::Silu, &mut rng));
    m.forward(&Tensor::randn([2, 2, 4, 4], 0.0, 1.0, &mut rng)).unwrap();
    let bufs = |m: &Sequential| {
        m.named_buffers().iter().map(|(_, t)| t.to_vec::<f32>().unwrap()).collect::<Vec<_>>()
    };
    let (before, snap) = (bufs(&m), RunningStats::capture(&m).unwrap());
    let mut bad = Tensor::randn([2, 2, 4, 4], 0.0, 1.0, &mut rng).to_vec::<f32>().unwrap();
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
        {
            let bn = blk.bn.as_ref().unwrap();
            let _g = no_grad();
            bn.weight.copy_from(&Tensor::rand_uniform([8], 0.5, 1.5, &mut rng)).unwrap();
            bn.bias.copy_from(&Tensor::rand_uniform([8], -0.5, 0.5, &mut rng)).unwrap();
        }
        blk.eval();
        let x = Tensor::randn([2, 8, 6, 6], 0.0, 1.0, &mut rng);
        let want = {
            let _g = no_grad();
            blk.act
                .forward(&blk.bn.as_ref().unwrap().forward(&blk.conv.forward(&x).unwrap()).unwrap())
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        };
        assert_max_diff(
            &no_grad_fwd(&blk, &x).to_vec::<f32>().unwrap(),
            &want,
            1e-5,
            &format!("k{k} s{s} g{g} fold"),
        );
        blk.fuse_().unwrap();
        assert!(blk.is_fused());
        assert_eq!(
            blk.named_tensors().into_iter().map(|t| t.name).collect::<Vec<_>>(),
            ["conv.weight", "conv.bias"]
        );
        assert_max_diff(
            &no_grad_fwd(&blk, &x).to_vec::<f32>().unwrap(),
            &want,
            1e-5,
            &format!("k{k} s{s} g{g} fused"),
        );
    }
}

#[test]
fn linear_cpu_no_grad_fast_path_matches_grad_path() {
    let mut rng = Rng::seed(9);
    let check = |lin: &Linear, x: &Tensor, tag: &str| {
        assert_max_diff(
            &lin.forward(x).unwrap().to_vec::<f32>().unwrap(),
            &no_grad_fwd(lin, x).to_vec::<f32>().unwrap(),
            1e-5,
            tag,
        );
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
