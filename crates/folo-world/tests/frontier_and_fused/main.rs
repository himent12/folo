//! Integration tests for PR #1208 frontier layers (`DiffMultiHeadAttention`, `ManifoldHyperConnect`,
//! `LoopedStepModulator`) wired into [`DiTWorldModel`] and PR #1215 fused WGSL kernels
//! (`adagn_act`, `qk_rmsnorm_rope2d`) wired into [`FlowWorldModel`] and [`DiTWorldModel`].

#[path = "../common/mod.rs"]
pub(crate) mod common;
mod gpu;

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Tensor, no_grad};
use folo_nn::io::{
    CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, save_weights_any, write_weights_any,
};
use folo_nn::optim::{AdamW, GradAccumulator, MuSgd, Optimizer, StandardGroups};
use folo_nn::{ManifoldHyperConnect, Module, RoPE2d};
use folo_test_support::TestDir;
use folo_world::{
    DiTBlock, DiTScale, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig, WorldActionConfig,
    WorldModel,
};

use common::{assert_close, assert_param_grads_close, bits, perturb_layers, tiny_dit_cfg};

#[test]
fn dit_frontier_config_serde_backward_compat_and_validation() {
    let base = DiTWorldConfig::from_scale(
        DiTScale::Nano,
        [64, 64],
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    );
    assert!(!base.diff_attn && base.mhc_streams == 0 && base.loop_steps == 1);

    // Default JSON must NOT emit any of the new opt-in fields (100% byte-identity with legacy `.folo`).
    let json = serde_json::to_string(&base).unwrap();
    assert!(!json.contains("diff_attn"), "default JSON leaked diff_attn: {json}");
    assert!(!json.contains("mhc_streams"), "default JSON leaked mhc_streams: {json}");
    assert!(!json.contains("loop_steps"), "default JSON leaked loop_steps: {json}");
    let round: DiTWorldConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(round, base);

    // Explicit opt-in flags serialize and deserialize cleanly and affect `same_architecture`.
    let frontier = base.clone().with_diff_attn(true).with_mhc_streams(4).with_loop_steps(3);
    frontier.validate().unwrap();
    let fjson = serde_json::to_string(&frontier).unwrap();
    assert!(fjson.contains("\"diff_attn\":true"));
    assert!(fjson.contains("\"mhc_streams\":4"));
    assert!(fjson.contains("\"loop_steps\":3"));
    assert_eq!(serde_json::from_str::<DiTWorldConfig>(&fjson).unwrap(), frontier);
    assert!(!base.same_architecture(&base.clone().with_diff_attn(true)));
    assert!(!base.same_architecture(&base.clone().with_mhc_streams(2)));
    assert!(!base.same_architecture(&base.clone().with_loop_steps(2)));

    // Invalid `loop_steps = 0` must survive serde round-trip (not silently default to 1) and fail validation.
    let bad_zero_loop = base.clone().with_loop_steps(0);
    let bad_zero_json = serde_json::to_string(&bad_zero_loop).unwrap();
    assert!(bad_zero_json.contains("\"loop_steps\":0"), "expected loop_steps:0 in {bad_zero_json}");
    let bad_zero_rt: DiTWorldConfig = serde_json::from_str(&bad_zero_json).unwrap();
    assert_eq!(bad_zero_rt.loop_steps, 0);
    assert!(bad_zero_rt.validate().is_err());

    // Validation bounds: mhc_streams in {0} U 2..=8, loop_steps in 1..=8, diff_attn head_dim % 8 == 0.
    for bad in [
        base.clone().with_mhc_streams(1),
        base.clone().with_mhc_streams(9),
        base.clone().with_loop_steps(0),
        base.clone().with_loop_steps(9),
        tiny_dit_cfg(16, 2, 4).with_dims(16, 2, 4).with_diff_attn(true), // head_dim = 4 (< 8)
        tiny_dit_cfg(16, 2, 4).with_dims(24, 2, 2).with_diff_attn(true), // head_dim = 12 (not % 8)
    ] {
        assert!(bad.validate().is_err(), "expected validation error for {bad:?}");
    }
    for ok in [
        tiny_dit_cfg(16, 2, 4).with_dims(32, 2, 4).with_diff_attn(true), // head_dim = 8 -> qk_hd = 4
        base.clone().with_mhc_streams(2),
        base.clone().with_mhc_streams(8),
        base.clone().with_loop_steps(2),
        base.clone().with_loop_steps(8),
    ] {
        ok.validate().unwrap_or_else(|e| panic!("expected valid config {ok:?}, got {e}"));
    }

    // Default model has zero extra parameters compared to standard DiT.
    let m_default = DiTWorldModel::new(tiny_dit_cfg(16, 2, 4), &mut Rng::seed(1)).unwrap();
    let names: Vec<String> = m_default.named_parameters().into_iter().map(|(n, _)| n).collect();
    assert!(!names.iter().any(|n| n.contains("loop_mod") || n.contains("mhc_") || n.contains("lambda_")));
}

#[test]
fn dit_frontier_step0_identity_folo_roundtrip_and_standard_groups() {
    let mut rng = Rng::seed(42);
    let cases = [
        ("diff_attn", tiny_dit_cfg(16, 2, 5).with_dims(64, 2, 4).with_diff_attn(true)),
        ("mhc3", tiny_dit_cfg(16, 2, 5).with_dims(64, 2, 4).with_mhc_streams(3)),
        ("loop3", tiny_dit_cfg(16, 2, 5).with_dims(64, 2, 4).with_loop_steps(3)),
        (
            "all_frontier",
            tiny_dit_cfg(16, 2, 5)
                .with_dims(64, 2, 4)
                .with_diff_attn(true)
                .with_mhc_streams(3)
                .with_loop_steps(2)
                .with_memory_channels(8)
                .with_reward_done(true),
        ),
    ];

    let (x_t, ctx) = (
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
    );
    let (t, tau, act) = (
        Tensor::from_slice(&[0.25f32, 0.8], [2]).unwrap(),
        Tensor::from_slice(&[0.0f32, 0.2], [2]).unwrap(),
        Tensor::from_slice(&[1u32, 3, 2, 4], [2, 2]).unwrap(),
    );
    let want_v = ctx
        .narrow(1, 3, 3)
        .unwrap()
        .mul(&tau.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap())
        .unwrap()
        .sub(&x_t)
        .unwrap()
        .div(&t.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap().maximum_scalar(0.05).unwrap())
        .unwrap();

    for (label, cfg) in &cases {
        let model = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(7)).unwrap();
        let _ng = no_grad();
        let out = model.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
        assert_close(&out.velocity, &want_v, 1e-5, 1e-5, &format!("{label} step-0 identity"));
    }

    // Verify DiTBlock mHC step-0 identity directly on `[B, S, N, D]` streams.
    let blk = DiTBlock::new_configured(32, 32, 4, 64, true, 3, 1, &mut Rng::seed(9)).unwrap();
    let rope = RoPE2d::new(4, 4, 4).unwrap();
    let tok = Tensor::randn([2, 16, 32], 0.0, 0.5, &mut rng);
    let streams = ManifoldHyperConnect::expand_streams(&tok, 3).unwrap();
    let cond = Tensor::randn([2, 32], 0.0, 0.5, &mut rng);
    {
        let _ng = no_grad();
        let out_s = blk.forward_streams(&streams, &cond, &rope, 4, 4).unwrap();
        assert_close(&out_s, &streams, 1e-4, 1e-4, "mhc block step-0 identity");
    }

    // Verify `StandardGroups` classification + `MuSgd` step + `.folo` save/load round-trip on `all_frontier`.
    let cfg = cases[3].1.clone();
    let model = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(15)).unwrap();
    perturb_layers(
        &model,
        101,
        0.1,
        &["adaln.proj.", "final_film.proj.", "final_proj.", "loop_mod.proj.", "dyn.alpha_"],
    );

    let sg = StandardGroups::from_module(&model);
    let bn_names: Vec<&str> = sg.bn.iter().map(|(n, _)| n.as_str()).collect();
    let decay_names: Vec<&str> = sg.decay.iter().map(|(n, _)| n.as_str()).collect();
    for expected_bn in [
        "blocks.0.attn.lambda_q1",
        "blocks.0.attn.lambda_k1",
        "blocks.0.attn.lambda_q2",
        "blocks.0.attn.lambda_k2",
        "blocks.0.attn.subln.weight",
        "blocks.0.attn.q_norm.weight",
        "blocks.0.attn.k_norm.weight",
        "blocks.0.mhc_attn.res_bias",
        "blocks.0.mhc_attn.pre_bias",
        "blocks.0.mhc_attn.post_bias",
        "blocks.0.mhc_attn.dyn.alpha_res",
        "blocks.0.mhc_attn.dyn.alpha_pre",
        "blocks.0.mhc_attn.dyn.alpha_post",
        "blocks.0.mhc_attn.dyn.norm.weight",
        "blocks.1.mhc_mlp.res_bias",
    ] {
        assert!(bn_names.contains(&expected_bn), "`{expected_bn}` missing from StandardGroups::bn");
        assert!(!decay_names.contains(&expected_bn), "`{expected_bn}` must not be in decay/Muon group");
    }
    assert!(decay_names.contains(&"blocks.0.mhc_attn.dyn.proj.weight"));
    assert!(decay_names.contains(&"loop_mod.step_embed.weight"));
    assert!(decay_names.contains(&"loop_mod.proj.weight"));

    // Run 1 MuSgd step to verify orthogonalization + update cleanly skips bn routing params.
    let mut musgd = MuSgd::new(sg.into_groups(1e-3, 0.9, 1e-4)).unwrap();
    let mut acc = GradAccumulator::new(&model.parameters());
    let out = model.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
    let loss = out
        .velocity
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&out.reward.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(&out.done_logits.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(&out.memory_out.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap();
    acc.add(&loss.backward().unwrap()).unwrap();
    musgd.step(&acc).unwrap();
    assert_eq!(musgd.step_count(), 1);
    for (name, p) in model.named_parameters() {
        assert!(
            p.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()),
            "non-finite param `{name}` after MuSgd"
        );
    }

    // `.folo` byte-buffer and disk save/load round-trip (bit-identical inference outputs).
    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct DiTTestMeta {
        family: String,
        spec: u32,
        dit: DiTWorldConfig,
    }
    let meta = DiTTestMeta { family: "folo-dit".into(), spec: 1, dit: cfg.clone() };
    let cm = CustomMetadata::new(TaskKind::World, FileKind::Weights, cfg.scale.as_str(), &meta).unwrap();
    let fm = FileMetadata::from(cm);
    let mut bytes = Vec::new();
    write_weights_any(&mut bytes, &fm, &model).unwrap();

    let dir = TestDir::new("folo-dit-frontier-io");
    let path = dir.path().join("dit_frontier.folo");
    save_weights_any(&path, &fm, &model).unwrap();

    for file in [FoloFile::from_bytes(bytes).unwrap(), FoloFile::open(&path).unwrap()] {
        let loaded_meta: DiTTestMeta = file.as_custom_metadata().unwrap().parse_config().unwrap();
        assert_eq!(loaded_meta, meta);
        let loaded = DiTWorldModel::new(loaded_meta.dit, &mut Rng::seed(999)).unwrap();
        file.load_for_inference(&loaded).unwrap();
        loaded.eval();
        let _ng = no_grad();
        let y0 = model.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
        let y1 = loaded.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
        assert_eq!(bits(&y0.velocity), bits(&y1.velocity));
        assert_eq!(bits(y0.reward.as_ref().unwrap()), bits(y1.reward.as_ref().unwrap()));
        assert_eq!(bits(y0.done_logits.as_ref().unwrap()), bits(y1.done_logits.as_ref().unwrap()));
        assert_eq!(bits(y0.memory_out.as_ref().unwrap()), bits(y1.memory_out.as_ref().unwrap()));
    }
}

#[test]
fn dit_frontier_autograd_grad_check_checkpoint_and_loss_drop() {
    let mut rng = Rng::seed(303);

    // 1. Finite-difference grad_check on DiTBlock with DiffMultiHeadAttention + ManifoldHyperConnect.
    let blk = DiTBlock::new_configured(16, 16, 2, 32, true, 2, 0, &mut Rng::seed(31)).unwrap();
    perturb_layers(&blk, 32, 0.25, &["adaln.proj.", "dyn.alpha_"]);
    let rope = RoPE2d::new(4, 4, 4).unwrap();
    let streams = Tensor::randn([1, 2, 4, 16], 0.0, 0.4, &mut rng);
    let cond = Tensor::randn([1, 16], 0.0, 0.4, &mut rng);
    let opts = GradCheck { eps: 1e-3, atol: 3e-3, rtol: 3e-2, max_checks: 16, seed: 303 };
    grad_check_with(
        |vs| {
            blk.forward_streams(&vs[0], &vs[1], &rope, 2, 2)
                .map_err(|e| folo_core::Error::InvalidArgument { op: "dit_blk", msg: e.to_string() })
        },
        &[streams, cond],
        &opts,
    )
    .unwrap();

    // 2. Full parameter gradient flow + grad_checkpoint parity on combined frontier DiTWorldModel.
    let cfg = tiny_dit_cfg(16, 2, 5)
        .with_dims(32, 2, 4)
        .with_diff_attn(true)
        .with_mhc_streams(2)
        .with_loop_steps(2)
        .with_memory_channels(8)
        .with_reward_done(true);
    let mut model = DiTWorldModel::new(cfg, &mut Rng::seed(44)).unwrap();
    perturb_layers(
        &model,
        45,
        0.15,
        &["adaln.proj.", "final_film.proj.", "final_proj.", "loop_mod.proj.", "dyn.alpha_", "fuse_out."],
    );
    let (x_t, ctx) = (
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).requires_grad_(),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
    );
    let (t, tau, act) = (
        Tensor::from_slice(&[0.3f32, 0.7], [2]).unwrap(),
        Tensor::from_slice(&[0.0f32, 0.1], [2]).unwrap(),
        Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap(),
    );

    let y_plain = model.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
    let loss_plain = y_plain
        .velocity
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&y_plain.reward.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(&y_plain.done_logits.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(&y_plain.memory_out.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap();
    let g_plain = loss_plain.backward().unwrap();
    for (name, p) in model.named_parameters() {
        let g = g_plain.get(&p).unwrap_or_else(|| panic!("missing grad for `{name}`"));
        let gv = g.to_vec::<f32>().unwrap();
        assert!(gv.iter().all(|v| v.is_finite()), "non-finite grad for `{name}`");
        let norm: f32 = gv.iter().map(|v| v * v).sum();
        assert!(norm > 0.0, "zero grad for `{name}`");
    }

    model.set_grad_checkpoint(true);
    let y_ckpt = model.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
    let loss_ckpt = y_ckpt
        .velocity
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&y_ckpt.reward.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(&y_ckpt.done_logits.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap()
        .add(&y_ckpt.memory_out.as_ref().unwrap().square().unwrap().mean_all().unwrap())
        .unwrap();
    let g_ckpt = loss_ckpt.backward().unwrap();
    assert_close(&y_ckpt.velocity, &y_plain.velocity, 1e-5, 1e-5, "frontier ckpt fwd");
    assert_param_grads_close(&model, &model, &g_plain, &g_ckpt, 2e-4, true, "frontier ckpt bwd");

    // 3. Training loss drop with AdamW on FlowObjective.
    let train_cfg = tiny_dit_cfg(16, 2, 4)
        .with_dims(32, 2, 4)
        .with_diff_attn(true)
        .with_mhc_streams(2)
        .with_loop_steps(2);
    let train_model = DiTWorldModel::new(train_cfg, &mut Rng::seed(55)).unwrap();
    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let mut opt = AdamW::new(StandardGroups::from_module(&train_model).into_groups(3e-3, 0.9, 1e-4)).unwrap();
    let mut acc = GradAccumulator::new(&train_model.parameters());
    let x1 = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);
    let c_train = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let a_train = Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap();
    let mut losses = Vec::new();
    for _ in 0..8 {
        let fl =
            obj.compute_loss(&train_model, &x1, &c_train, &a_train, None, None, &mut Rng::seed(77)).unwrap();
        losses.push(fl.total_value);
        acc.add(&fl.total.backward().unwrap()).unwrap();
        opt.step(&acc).unwrap();
        acc.zero();
    }
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "frontier DiT training loss did not drop: {losses:?}"
    );
}
