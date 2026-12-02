//! SGD, AdamW, parameter groups, and LR schedule application tests.

use folo_core::rng::Rng;
use folo_core::{Grads, Tensor};
use folo_nn::optim::*;
use folo_nn::*;

use crate::{
    G1, G2, VecModule, assert_bits_eq, bits, close, f32s, grads_for, non_contig_pair, param, param_names,
    vec1,
};

#[test]
fn sgd_nesterov_with_l2_weight_decay() {
    let p = param(&[1.0, -2.0]);
    let mut opt = Sgd::new(vec![
        ParamGroup::new("decay", vec![("p".into(), p.clone())]).lr(0.1).momentum(0.9).weight_decay(0.01),
    ])
    .unwrap();
    opt.step(&grads_for(&p, &G1)).unwrap();
    close(&f32s(&p), &[0.9031, -2.0437], 1e-6);
    close(&f32s(opt.momentum_buffer(0, 0).unwrap()), &[0.51, 0.23], 1e-6);
    opt.step(&grads_for(&p, &G2)).unwrap();
    close(&f32s(&p), &[1.05007411, -2.43844697], 1e-6);
    close(&f32s(opt.momentum_buffer(0, 0).unwrap()), &[-0.531969, 2.186563], 1e-6);
    assert_eq!(opt.step_count(), 2);
}

#[test]
fn sgd_plain_momentum_and_missing_grads() {
    let (p, q) = (param(&[1.0, -2.0]), param(&[3.0]));
    let mut opt = Sgd::new(vec![
        ParamGroup::new("g", vec![("p".into(), p.clone()), ("q".into(), q.clone())])
            .lr(0.1)
            .momentum(0.9)
            .nesterov(false),
    ])
    .unwrap();
    opt.step(&grads_for(&p, &G1)).unwrap();
    opt.step(&grads_for(&p, &G2)).unwrap();
    close(&f32s(&p), &[1.005, -2.2475], 1e-6);
    assert_eq!(f32s(&q), [3.0]);
    let st = opt.state_tensors().unwrap();
    assert_eq!(param_names(&st), ["p.momentum_buffer", "q.momentum_buffer"]);
    assert_eq!(f32s(&st[1].1), [0.0]);
}

#[test]
fn adamw_decoupled_decay_and_groups() {
    let (p, b) = (param(&[1.0, -2.0]), param(&[1.0, -2.0]));
    let mut opt = AdamW::new(vec![
        ParamGroup::new("decay", vec![("w".into(), p.clone())]).lr(0.01).momentum(0.9).weight_decay(0.1),
        ParamGroup::new("bias", vec![("b".into(), b.clone())]).lr(0.01).momentum(0.9),
    ])
    .unwrap();
    for g in [G1, G2] {
        let mut grads = grads_for(&p, &g);
        grads.insert(&b, grads_for(&b, &g).get(&b).unwrap().clone());
        opt.step(&grads).unwrap();
    }
    close(&f32s(&p), &[0.9916720354238566, -2.0142066571261106], 1e-6);
    close(&f32s(&b), &[0.9936610354240566, -2.0182146571257107], 1e-6);
    let c = opt.contract();
    assert_eq!(
        (c.kind, c.groups[0].betas, c.groups[0].momentum),
        (OptimKind::AdamW, Some([0.9, 0.999]), None)
    );
}

#[test]
fn generic_path_matches_fast_path_bitwise() {
    let vals: Vec<f32> = (0..6).map(|i| i as f32 * 0.3 - 0.7).collect();
    let (fast, slow) = non_contig_pair(&vals, 2, 3);
    let gv: Vec<f32> = (0..6).map(|i| (i as f32 - 2.5) * 0.11).collect();
    for kind in [OptimKind::Sgd, OptimKind::AdamW] {
        let mk_opt = |t: &Tensor| -> Box<dyn Optimizer> {
            let g = vec![
                ParamGroup::new("decay", vec![("w".into(), t.clone())])
                    .lr(0.05)
                    .momentum(0.9)
                    .weight_decay(0.01),
            ];
            match kind {
                OptimKind::Sgd => Box::new(Sgd::new(g).unwrap()),
                OptimKind::AdamW => Box::new(AdamW::new(g).unwrap()),
                OptimKind::MuSgd => unreachable!(),
            }
        };
        let (mut a, mut b) = (mk_opt(&fast), mk_opt(&slow));
        for _ in 0..3 {
            a.step(&grads_for(&fast, &gv)).unwrap();
            b.step(&grads_for(&slow, &gv)).unwrap();
            assert_bits_eq(&fast, &slow, &format!("{kind:?}"));
        }
    }
}

#[test]
fn standard_groups_and_schedule_application() {
    let mut rng = Rng::seed(0);
    let model = Sequential::new()
        .push_named("stem", ConvBnAct::new(3, 4, 3, 1, 1, Activation::Silu, &mut rng))
        .push_named("out", Conv2d::new(Conv2dConfig::new(4, 2, 1), &mut rng));
    let sg = StandardGroups::from_module(&model);
    assert_eq!(param_names(&sg.decay), ["stem.conv.weight", "out.weight"]);
    assert_eq!(param_names(&sg.bn), ["stem.bn.weight"]);
    assert_eq!(param_names(&sg.bias), ["stem.bn.bias", "out.bias"]);
    let groups = sg.into_groups(0.01, 0.937, 5e-4);
    assert_eq!(groups.iter().map(|g| g.weight_decay).collect::<Vec<_>>(), [5e-4, 0.0, 0.0]);
    let mut opt = Sgd::new(groups).unwrap();
    let mut sched = LrSchedule::new(DecayKind::Linear, 30, 13, 0.01, 3.0, 0.1, 0.8).unwrap();
    sched.apply(&mut opt);
    let g = opt.groups();
    assert_eq!((g[0].lr, g[1].lr, g[2].lr, g[0].momentum), (0.0, 0.0, 0.1, 0.8));
    (0..50).for_each(|_| sched.advance());
    sched.apply(&mut opt);
    let target = 0.01 * ((1.0 - 50.0 / 389.0) * 0.99 + 0.01);
    assert!((opt.groups()[0].lr - target * 0.5).abs() < 1e-15);
    assert!((opt.groups()[2].lr - (0.1 + (target - 0.1) * 0.5)).abs() < 1e-15);
    assert!((opt.groups()[1].momentum - (0.8 + 0.137 * 0.5)).abs() < 1e-15);
    let p = param(&[1.0]);
    assert!(
        Sgd::new(vec![
            ParamGroup::new("a", vec![("p".into(), p.clone())]),
            ParamGroup::new("b", vec![("p".into(), p)])
        ])
        .is_err()
    );
}

#[test]
fn standard_groups_puts_v2_scale_and_gate_params_in_no_decay_bn_group() {
    let sg = StandardGroups::from_module(&VecModule::params([
        ("block.w3x3", Tensor::ones([4, 4, 3, 3]).requires_grad_()),
        ("block.gamma_id", Tensor::ones([4]).requires_grad_()),
        ("head.o2o_cls.0.suppress.alpha_raw", Tensor::full([3], -2.0).requires_grad_()),
        ("block.gamma_id_extra", Tensor::ones([4, 4]).requires_grad_()),
        ("head.bias", Tensor::zeros([3]).requires_grad_()),
    ]));
    assert_eq!(param_names(&sg.bn), ["block.gamma_id", "head.o2o_cls.0.suppress.alpha_raw"]);
    assert_eq!(param_names(&sg.decay), ["block.w3x3", "block.gamma_id_extra"]);
    assert_eq!(param_names(&sg.bias), ["head.bias"]);

    let top = StandardGroups::from_module(&VecModule::params([
        ("gamma_id", Tensor::ones([4]).requires_grad_()),
        ("alpha_raw", Tensor::ones([4]).requires_grad_()),
        ("proj.gamma_id", Tensor::ones([4, 4]).requires_grad_()),
    ]));
    assert_eq!(param_names(&top.bn), ["gamma_id", "alpha_raw"]);
    assert_eq!(param_names(&top.decay), ["proj.gamma_id"]);
    assert!(top.bias.is_empty());
}

#[test]
fn boosted_groups_and_bias_warmup() {
    let mut rng = Rng::seed(0);
    let model = Sequential::new()
        .push_named("stem", ConvBnAct::new(3, 4, 3, 1, 1, Activation::Silu, &mut rng))
        .push_named("out", Conv2d::new(Conv2dConfig::new(4, 2, 1), &mut rng));
    let gs = StandardGroups::from_module(&model).into_boosted_groups(
        0.01,
        0.9,
        5e-4,
        |n| n.starts_with("out."),
        3.0,
    );
    assert_eq!(
        gs.iter().map(|g| (g.name.as_str(), g.params.len(), g.base_lr, g.weight_decay)).collect::<Vec<_>>(),
        [
            ("decay", 1, 0.01, 5e-4),
            ("decay.cls", 1, 0.03, 5e-4),
            ("bn", 1, 0.01, 0.0),
            ("bias", 1, 0.01, 0.0),
            ("bias.cls", 1, 0.03, 0.0)
        ]
    );
    assert!(
        is_bias_group("bias")
            && is_bias_group("bias.cls")
            && !is_bias_group("biased")
            && !is_bias_group("bn")
    );
    assert!(is_muon_group("decay") && is_muon_group("decay.cls") && !is_muon_group("bn"));
    let sched = LrSchedule::new(DecayKind::Linear, 30, 13, 0.01, 3.0, 0.1, 0.8).unwrap();
    assert_eq!((sched.lr_at(0, &gs[4]), sched.lr_at(0, &gs[1])), (0.1, 0.0));
}

#[test]
fn large_multi_group_sgd_and_adamw_parallel_plan_is_exact() {
    let mut rng = Rng::seed(77);
    let make_params = |rng: &mut Rng| -> Vec<Vec<(String, Tensor)>> {
        vec![
            (0..8)
                .map(|i| (format!("w{i}"), Tensor::randn([32, 32, 3, 3], 0.0, 0.5, rng).requires_grad_()))
                .collect(),
            (0..6)
                .map(|i| (format!("bn{i}"), Tensor::randn([512], 1.0, 0.1, rng).requires_grad_()))
                .collect(),
            (0..6).map(|i| (format!("b{i}"), Tensor::randn([512], 0.0, 0.1, rng).requires_grad_())).collect(),
        ]
    };
    let clone_ps = |ps: &[Vec<(String, Tensor)>]| -> Vec<Vec<(String, Tensor)>> {
        ps.iter()
            .map(|g| {
                g.iter()
                    .map(|(n, t)| {
                        (n.clone(), Tensor::from_vec(f32s(t), t.shape().clone()).unwrap().requires_grad_())
                    })
                    .collect()
            })
            .collect()
    };
    let mk_groups = |ps: &[Vec<(String, Tensor)>]| {
        vec![
            ParamGroup::new("decay", ps[0].clone()).lr(0.01).momentum(0.9).weight_decay(5e-4),
            ParamGroup::new("bn", ps[1].clone()).lr(0.01).momentum(0.9),
            ParamGroup::new("bias", ps[2].clone()).lr(0.01).momentum(0.9),
        ]
    };
    let (ps_sgd, ps_adam) = (make_params(&mut rng), make_params(&mut rng));
    assert!(ps_sgd.iter().flat_map(|g| g.iter()).map(|(_, t)| t.numel()).sum::<usize>() >= 65_536);
    let (ref_sgd_ps, ref_adam_ps) = (clone_ps(&ps_sgd), clone_ps(&ps_adam));
    type Groups = [Vec<(String, Tensor)>];
    type OptPair<'a> = (Box<dyn Optimizer>, Box<dyn Optimizer>, &'a Groups, &'a Groups);
    let mut pairs: [OptPair<'_>; 2] = [
        (
            Box::new(Sgd::new(mk_groups(&ps_sgd)).unwrap()),
            Box::new(Sgd::new(mk_groups(&ref_sgd_ps)).unwrap()),
            &ps_sgd,
            &ref_sgd_ps,
        ),
        (
            Box::new(AdamW::new(mk_groups(&ps_adam)).unwrap()),
            Box::new(AdamW::new(mk_groups(&ref_adam_ps)).unwrap()),
            &ps_adam,
            &ref_adam_ps,
        ),
    ];

    let pool_par = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let pool_ser = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    for _ in 0..3 {
        for (opt, opt_ref, ps, rps) in &mut pairs {
            let (mut gs, mut gs_ref) = (Grads::default(), Grads::default());
            assert_eq!(ps.len(), rps.len());
            for (g, rg) in ps.iter().zip(rps.iter()) {
                assert_eq!(g.len(), rg.len());
                for ((_, p), (_, rp)) in g.iter().zip(rg) {
                    let gv = Tensor::randn(p.shape().clone(), 0.0, 0.1, &mut rng);
                    gs.insert(p, gv.clone());
                    gs_ref.insert(rp, gv);
                }
            }
            pool_par.install(|| opt.step(&gs).unwrap());
            pool_ser.install(|| opt_ref.step(&gs_ref).unwrap());
        }
    }
    for (g, rg) in ps_sgd.iter().zip(&ref_sgd_ps).chain(ps_adam.iter().zip(&ref_adam_ps)) {
        assert_eq!(g.len(), rg.len());
        for ((n, p), (_, rp)) in g.iter().zip(rg) {
            assert_bits_eq(p, rp, &format!("parallel ParamPlan diverged on `{n}`"));
        }
    }
}

#[test]
fn adamw_per_param_step_bias_correction_and_contract() {
    let (bb, head) = (param(&[1.0, -2.0]), param(&[0.5, 0.5]));
    let mk_adamw = |ps: Vec<(String, Tensor)>| {
        AdamW::new(vec![ParamGroup::new("decay", ps).lr(0.01).momentum(0.9).weight_decay(0.05)]).unwrap()
    };
    let mut opt = mk_adamw(vec![("bb".into(), bb.clone()), ("head".into(), head.clone())]);

    for _ in 0..50 {
        opt.step(&grads_for(&head, &G1)).unwrap();
    }
    assert_eq!((opt.step_count(), opt.param_step(0, 0), opt.param_step(0, 1)), (50, Some(0), Some(50)));
    assert_eq!(f32s(&bb), [1.0, -2.0]);

    let c = opt.contract();
    assert_eq!((c.param_steps.len(), c.param_steps.get("bb")), (1, Some(&0)));
    let parsed: OptimContract = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
    assert_eq!(parsed, c);

    let (bb_res, head_res) =
        (param(&[1.0, -2.0]), Tensor::from_vec(f32s(&head), [2]).unwrap().requires_grad_());
    let mut opt_res = mk_adamw(vec![("bb".into(), bb_res.clone()), ("head".into(), head_res.clone())]);
    let st: std::collections::HashMap<String, Tensor> = opt.state_tensors().unwrap().into_iter().collect();
    opt_res.apply_contract(&parsed).unwrap();
    opt_res.load_state(parsed.step, &st).unwrap();
    assert_eq!((opt_res.param_step(0, 0), opt_res.param_step(0, 1)), (Some(0), Some(50)));

    let bb_ref = param(&[1.0, -2.0]);
    let mut opt_ref = mk_adamw(vec![("bb".into(), bb_ref.clone())]);

    for g in [G1, G2] {
        for (o, a, b) in [(&mut opt, &bb, &head), (&mut opt_res, &bb_res, &head_res)] {
            let mut both = grads_for(a, &g);
            both.insert(b, vec1(&g));
            o.step(&both).unwrap();
        }
        opt_ref.step(&grads_for(&bb_ref, &g)).unwrap();
    }
    assert_bits_eq(&bb, &bb_ref, "unfrozen param must match fresh AdamW bias correction");
    assert_bits_eq(&bb_res, &bb_ref, "resumed AdamW must preserve per-param step count");
    assert_bits_eq(&head_res, &head, "resumed head must match uninterrupted AdamW");
    assert_eq!((opt.param_step(0, 0), opt.param_step(0, 1)), (Some(2), Some(52)));

    let uniform_json = serde_json::to_string(&opt_ref.contract()).unwrap();
    assert!(!uniform_json.contains("param_steps"), "{uniform_json}");

    let prev_lr = opt_res.groups()[0].base_lr;
    for (k, v, lr) in [("nope", 0, 0.777), ("bb", parsed.step + 1, 0.888)] {
        let mut bad = parsed.clone();
        bad.groups[0].lr = lr;
        bad.param_steps.insert(k.into(), v);
        assert!(opt_res.apply_contract(&bad).is_err());
        assert_eq!(opt_res.groups()[0].base_lr, prev_lr);
    }

    opt_res.apply_contract(&parsed).unwrap();
    assert!(opt_res.load_state(10, &st).is_err(), "step != contract.step must fail");
    opt_res.load_state(0, &std::collections::HashMap::new()).unwrap();
    assert_eq!(
        (opt_res.step_count(), opt_res.param_step(0, 0), opt_res.param_step(0, 1)),
        (0, Some(0), Some(0))
    );

    let (bb_before, m0_before) = (bits(&bb), bits(opt.moments(0, 0).unwrap().0));
    let mut bad_grads = grads_for(&bb, &G1);
    bad_grads.insert(&head, vec1(&[1.0, 2.0, 3.0]));
    assert!(opt.step(&bad_grads).is_err());
    assert_eq!((bits(&bb), bits(opt.moments(0, 0).unwrap().0)), (bb_before, m0_before));
    assert_eq!((opt.step_count(), opt.param_step(0, 0)), (52, Some(2)));

    let mut sgd = Sgd::new(vec![ParamGroup::new("decay", vec![("bb".into(), param(&[1.0, -2.0]))])]).unwrap();
    let mut sgd_c = sgd.contract();
    sgd_c.param_steps.insert("bb".into(), 0);
    assert!(sgd.apply_contract(&sgd_c).is_err());
}
