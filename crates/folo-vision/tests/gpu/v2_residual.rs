//! Real-GPU parity, dispatch-trace, and `ForwardPlans` tests for fused `norm_res_fwd` and `gated_res_add`
//! in FOLO v2 attention blocks (`AreaAttentionBlock`, `AifiBlock`, `VitBlock`, and `FoloModelV2`).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Grads, Tensor, no_grad, with_autocast};
use folo_gpu::GpuContext;
use folo_nn::{Forward, Module};
use folo_vision::model::blocks::Init;
use folo_vision::model::v2::vit_backbone::VitBlock;
use folo_vision::model::v2::{
    AifiBlock, AreaAttentionBlock, CDN_ATTN_MASK_VALUE, FoloV2Config, FoloV2Model, SparseRefineLayer,
    VitBackboneSpec, VitStaBackbone,
};

use crate::common::gpu::{close_scale, close_tensor, f32s, with_locked_gpu};

mod padded_window;
mod qkv_bias;

fn fill_non_zero_bias(m: &dyn Module, seed: u64) {
    let mut rng = Rng::seed(seed);
    folo_core::with_no_grad(|| {
        for (name, p) in m.named_parameters() {
            if name.ends_with(".bias")
                || name.ends_with("gamma1")
                || name.ends_with("gamma2")
                || name.ends_with("ls1")
                || name.ends_with("ls2")
            {
                let v: Vec<f32> = (0..p.numel()).map(|_| (rng.next_f32() - 0.5) * 0.4).collect();
                p.copy_from(&Tensor::from_vec(v, p.dims()).unwrap()).unwrap();
            }
        }
    });
}

fn copy_module_state(dst: &dyn Module, src: &dyn Module) {
    folo_core::with_no_grad(|| {
        for ((_, d), (_, s)) in dst.named_parameters().into_iter().zip(src.named_parameters()) {
            d.copy_from(&s).unwrap();
        }
        for ((_, d), (_, s)) in dst.named_buffers().into_iter().zip(src.named_buffers()) {
            d.copy_from(&s).unwrap();
        }
    });
}

fn trace_ops<T>(ctx: &GpuContext, f: impl FnOnce() -> T) -> (T, Vec<&'static str>) {
    ctx.trace_begin();
    let out = f();
    (out, ctx.trace_end().into_iter().map(|o| o.name).collect())
}

#[track_caller]
fn assert_has_ops(ops: &[&str], required: &[&str], tag: &str) {
    for &op in required {
        assert!(ops.contains(&op), "{tag}: missing {op} in {ops:?}");
    }
}

fn pyr_mean_sq_f32((p2, p3, p4, p5, gs): (Tensor, Tensor, Tensor, Tensor, Tensor)) -> Tensor {
    [p2, p3, p4, p5, gs]
        .into_iter()
        .map(|t| {
            let f = if t.dtype() == DType::F32 { t } else { t.to_dtype(DType::F32).unwrap() };
            f.mul(&f).unwrap().mean_all().unwrap()
        })
        .reduce(|a, b| a.add(&b).unwrap())
        .unwrap()
}

fn build_vit_sta_gpu(
    spec: VitBackboneSpec,
    seed: u64,
    bias_seed: u64,
    ckpt: bool,
    dev: Device,
) -> VitStaBackbone {
    let mut bb =
        VitStaBackbone::new(spec, 3, [16, 32, 32, 32], &mut Init::new(&mut Rng::seed(seed))).unwrap();
    fill_non_zero_bias(&bb, bias_seed);
    bb.set_grad_checkpoint(ckpt);
    bb.to_device(dev).unwrap();
    bb.train();
    bb
}

#[allow(clippy::too_many_arguments)]
#[track_caller]
fn check_param_grads(
    m_ref: &dyn Module,
    m_cmp: &dyn Module,
    g_ref: &Grads,
    g_cmp: &Grads,
    inv_scale: f32,
    tol: f32,
    require_all: bool,
    tag: &str,
) {
    let norm = |t: &Tensor| {
        if inv_scale == 1.0 {
            t.clone()
        } else {
            t.to_dtype(DType::F32).unwrap().mul_scalar(inv_scale).unwrap()
        }
    };
    for ((name, pr), (_, pc)) in m_ref.named_parameters().into_iter().zip(m_cmp.named_parameters()) {
        match (g_ref.get(&pr), g_cmp.get(&pc)) {
            (Some(gr), Some(gc)) => close_tensor(&norm(gc), &norm(gr), tol, tol, &format!("{tag} {name}")),
            (None, None) if !require_all => {}
            _ => panic!("{tag}: missing grad for `{name}`"),
        }
    }
}

#[track_caller]
fn assert_v2_plan_replays(model: &FoloV2Model, x: &Tensor, ref_cls: &Tensor, tag: &str) {
    let ref_bits: Vec<u32> = ref_cls.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
    model.set_forward_plans(true);
    for _ in 0..4 {
        let out = model.forward(x).unwrap();
        let bits: Vec<u32> = out.cls_raw.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(bits, ref_bits, "{tag} ForwardPlans replay must be bit-identical");
    }
    assert!(
        model.plan_replays() >= 2 && model.plan_refusal().is_none(),
        "{tag} replays={} refusal={:?}",
        model.plan_replays(),
        model.plan_refusal()
    );
}

#[allow(clippy::too_many_arguments)]
#[track_caller]
fn check_vit_sta_ckpt(
    ctx: &GpuContext,
    dev: Device,
    spec: VitBackboneSpec,
    (seed, bias_seed): (u64, u64),
    x_img: &Tensor,
    use_amp: bool,
    scale: f32,
    (ltol, gtol): (f32, f32),
    tag: &str,
) -> (Vec<&'static str>, Vec<&'static str>) {
    let bb_ref = build_vit_sta_gpu(spec, seed, bias_seed, false, dev);
    let bb_ck = build_vit_sta_gpu(spec, seed, bias_seed, true, dev);
    let (xr, xc) = (x_img.detach().requires_grad_(), x_img.detach().requires_grad_());
    let loss_r = with_autocast(use_amp, || pyr_mean_sq_f32(bb_ref.forward_pyramid(&xr).unwrap()));
    let (loss_c, fwd_ops) =
        trace_ops(ctx, || with_autocast(use_amp, || pyr_mean_sq_f32(bb_ck.forward_pyramid(&xc).unwrap())));
    let bwd = |l: &Tensor| {
        if scale == 1.0 { l.backward().unwrap() } else { l.mul_scalar(scale).unwrap().backward().unwrap() }
    };
    let g_ref = bwd(&loss_r);
    let (g_ck, bwd_ops) = trace_ops(ctx, || bwd(&loss_c));
    let inv = 1.0 / scale;
    let unscale = |t: &Tensor| {
        if scale == 1.0 { t.clone() } else { t.to_dtype(DType::F32).unwrap().mul_scalar(inv).unwrap() }
    };
    close_tensor(&loss_c, &loss_r, ltol, ltol, &format!("{tag} loss"));
    close_tensor(
        &unscale(g_ck.get(&xc).unwrap()),
        &unscale(g_ref.get(&xr).unwrap()),
        gtol,
        gtol,
        &format!("{tag} dx"),
    );
    check_param_grads(&bb_ref, &bb_ck, &g_ref, &g_ck, inv, gtol, false, tag);
    (fwd_ops, bwd_ops)
}

#[track_caller]
fn check_v2_vit_plan_replays(
    ctx: &GpuContext,
    dev: Device,
    seed: u64,
    h: usize,
    w: usize,
    tag: &str,
) -> Vec<&'static str> {
    let _ng = no_grad();
    let cfg = FoloV2Config::new("n", 4).unwrap().with_vit_backbone(Some("vit_t".into()));
    let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap();
    m.eval();
    m.fuse().unwrap();
    m.to_device(dev).unwrap();
    let x = Tensor::rand_uniform([1, 3, h, w], 0.0, 1.0, &mut Rng::seed(seed + 1)).to_device(dev).unwrap();
    let (ref_out, ops) = trace_ops(ctx, || m.forward(&x).unwrap());
    assert_v2_plan_replays(&m, &x, &ref_out.cls_raw, tag);
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
    ops
}

#[test]
fn v2_area_attn_aifi_and_vit_fused_residuals_match_cpu_and_trace() {
    with_locked_gpu(|dev, ctx| {
        let _ng = no_grad();
        let has_8 = ctx.caps().max_storage_buffers >= 8;
        let has_f16 = folo_core::backend::computes_f16(dev);
        let dtypes: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
        let mut rng = Rng::seed(9201);

        let eval_gpu = |blk: &mut dyn Module, src: &dyn Module, dt: DType| {
            copy_module_state(blk, src);
            blk.eval();
            blk.to_device(dev).unwrap();
            if dt == DType::F16 {
                blk.to_dtype(DType::F16).unwrap();
            }
        };

        // 1. AreaAttentionBlock: GPU F32 & F16 parity vs CPU + `gated_res_add` trace.
        let area_cpu = AreaAttentionBlock::new(32, 2, 4, &mut Init::new(&mut rng)).unwrap();
        fill_non_zero_bias(&area_cpu, 9202);
        area_cpu.eval();
        let x_area = Tensor::randn([2, 32, 8, 8], 0.0, 0.5, &mut rng);
        let want_area = area_cpu.forward(&x_area).unwrap();

        for &dt in dtypes {
            let mut blk = AreaAttentionBlock::new(32, 2, 4, &mut Init::new(&mut Rng::seed(9201))).unwrap();
            eval_gpu(&mut blk, &area_cpu, dt);
            let xg = x_area.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let (got, ops) = trace_ops(&ctx, || blk.forward(&xg).unwrap());
            assert_eq!(got.dtype(), dt);
            assert_has_ops(&ops, &["gated_res_add"], &format!("AreaAttentionBlock {dt}"));
            let tol = if dt == DType::F16 { 2e-2 } else { 1e-3 };
            close_tensor(
                &got.to_dtype(DType::F32).unwrap(),
                &want_area,
                tol,
                tol,
                &format!("area_attn {dt}"),
            );
        }

        // 2. AifiBlock: GPU F32 & F16 parity vs CPU + `norm_res_fwd` & `gated_res_add` traces.
        let aifi_cpu = AifiBlock::new(32, 2, &mut Init::new(&mut rng)).unwrap();
        fill_non_zero_bias(&aifi_cpu, 9203);
        aifi_cpu.eval();
        let x_aifi = Tensor::randn([2, 32, 4, 4], 0.0, 0.5, &mut rng);
        let want_aifi = aifi_cpu.forward(&x_aifi).unwrap();

        for &dt in dtypes {
            let mut blk = AifiBlock::new(32, 2, &mut Init::new(&mut Rng::seed(9201))).unwrap();
            eval_gpu(&mut blk, &aifi_cpu, dt);
            let xg = x_aifi.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let (got, ops) = trace_ops(&ctx, || blk.forward(&xg).unwrap());
            assert_eq!(got.dtype(), dt);
            let req: &[&str] = if has_8 { &["norm_res_fwd", "gated_res_add"] } else { &["gated_res_add"] };
            assert_has_ops(&ops, req, &format!("AifiBlock {dt}"));
            let tol = if dt == DType::F16 { 2e-2 } else { 1e-3 };
            close_tensor(&got.to_dtype(DType::F32).unwrap(), &want_aifi, tol, tol, &format!("aifi {dt}"));
        }

        // 3. VitBlock: GPU F32 & F16 attention parity vs CPU + `norm_res_fwd` & `gated_res_add` traces.
        let vit_cpu = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut rng)).unwrap();
        fill_non_zero_bias(&vit_cpu, 9204);
        vit_cpu.eval();
        let x_vit = Tensor::randn([2, 16, 64], 0.0, 0.5, &mut rng);
        let want_vit = vit_cpu.forward_tokens(&x_vit, 4, 4, 0, DType::F32).unwrap();

        for &dt in dtypes {
            let mut blk = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut Rng::seed(9201))).unwrap();
            eval_gpu(&mut blk, &vit_cpu, dt);
            let xg = x_vit.to_device(dev).unwrap();
            let (got, ops) = trace_ops(&ctx, || blk.forward_tokens(&xg, 4, 4, 0, dt).unwrap());
            assert_eq!(got.dtype(), DType::F32);
            let req: &[&str] = if has_8 {
                &["norm_res_fwd", "bias_act_fwd", "gated_res_add"]
            } else {
                &["bias_act_fwd", "gated_res_add"]
            };
            assert_has_ops(&ops, req, &format!("VitBlock {dt}"));
            let tol = if dt == DType::F16 { 2e-2 } else { 1e-3 };
            close_tensor(&got, &want_vit, tol, tol, &format!("vit_block {dt}"));
        }

        // 4. Full fused `FoloModelV2` (AreaAttn + AIFI): `ForwardPlans` bit-identical replay + traces.
        let cfg = FoloV2Config::new("n", 4).unwrap().with_area_attn(true).with_aifi_layers(1);
        let mut model = FoloV2Model::with_rng(cfg, &mut Rng::seed(9205)).unwrap();
        model.eval();
        model.fuse().unwrap();
        model.to_device(dev).unwrap();
        let x_img = Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        let (ref_out, ops) = trace_ops(&ctx, || model.forward(&x_img).unwrap());
        assert_has_ops(
            &ops,
            if has_8 { &["gated_res_add", "norm_res_fwd"] } else { &["gated_res_add"] },
            "FoloModelV2",
        );
        assert_v2_plan_replays(&model, &x_img, &ref_out.cls_raw, "FoloModelV2");
        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());

        // 5. VitStaBackbone GPU `grad_checkpoint` parity (pure F32 without autocast): checkpointed
        //    forward (`with_no_grad`) and backward recomputation (`with_grad`) agree on outputs & grads.
        let vit_cfg = FoloV2Config::new("n", 4).unwrap().with_vit_backbone(Some("vit_t".into()));
        let mut m_ref = FoloV2Model::with_rng(vit_cfg.clone(), &mut Rng::seed(9206)).unwrap();
        fill_non_zero_bias(&m_ref, 9207);
        let mut m_ck = FoloV2Model::with_rng(vit_cfg, &mut Rng::seed(9206)).unwrap();
        fill_non_zero_bias(&m_ck, 9207);
        m_ref.set_grad_checkpoint(false);
        m_ck.set_grad_checkpoint(true);
        m_ref.to_device(dev).unwrap();
        m_ck.to_device(dev).unwrap();
        drop(_ng);
        m_ref.train();
        m_ck.train();
        let x_in =
            Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(9208)).to_device(dev).unwrap();
        let (x_ref, x_ck) = (x_in.detach().requires_grad_(), x_in.detach().requires_grad_());
        let (o_ref, o_ck) = (m_ref.forward(&x_ref).unwrap(), m_ck.forward(&x_ck).unwrap());
        close_tensor(&o_ck.box_raw, &o_ref.box_raw, 1e-4, 1e-4, "vit grad_ckpt box");
        close_tensor(&o_ck.cls_raw, &o_ref.cls_raw, 1e-4, 1e-4, "vit grad_ckpt cls");
        let loss_of = |o: &folo_vision::model::v2::HeadOutputV2| {
            o.box_raw
                .mul(&o.box_raw)
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&o.cls_raw.mul(&o.cls_raw).unwrap().mean_all().unwrap())
                .unwrap()
        };
        let (g_ref, g_ck) = (loss_of(&o_ref).backward().unwrap(), loss_of(&o_ck).backward().unwrap());
        close_tensor(g_ck.get(&x_ck).unwrap(), g_ref.get(&x_ref).unwrap(), 1e-4, 1e-4, "vit grad_ckpt dx");
        check_param_grads(&m_ref, &m_ck, &g_ref, &g_ck, 1.0, 1e-4, false, "vit grad_ckpt");
    });
}

#[test]
fn v2_vit_train_fusion_parity_amp_ckpt_and_traces() {
    with_locked_gpu(|dev, ctx| {
        let has_9 = ctx.caps().max_storage_buffers >= 9;
        let has_f16 = folo_core::backend::computes_f16(dev);

        // 1. Standalone VitBlock (global & divisible windowed, num_reg = 0 & 4) F32 GPU training vs CPU F32.
        for &(ws, num_reg, tag) in &[(0usize, 0usize, "global r=0"), (4, 4, "win4 r=4")] {
            let mut rng = Rng::seed(9301 + ws as u64);
            let blk_cpu = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut rng)).unwrap();
            fill_non_zero_bias(&blk_cpu, 9302 + ws as u64);
            let mut blk_gpu =
                VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9301 + ws as u64))).unwrap();
            copy_module_state(&blk_gpu, &blk_cpu);
            blk_gpu.to_device(dev).unwrap();

            let x_c = Tensor::randn([2, num_reg + 64, 64], 0.0, 0.4, &mut rng);
            let go_c = Tensor::randn([2, num_reg + 64, 64], 0.0, 0.4, &mut rng);
            let xc = x_c.detach().requires_grad_();
            let yc = blk_cpu.forward_tokens(&xc, 8, 8, num_reg, DType::F32).unwrap();
            let gc = yc.backward_with(&go_c).unwrap();

            let xg = x_c.to_device(dev).unwrap().detach().requires_grad_();
            let go_g = go_c.to_device(dev).unwrap();
            let (yg, fwd_ops) =
                trace_ops(&ctx, || blk_gpu.forward_tokens(&xg, 8, 8, num_reg, DType::F32).unwrap());
            close_tensor(&yg, &yc, 2e-3, 2e-3, &format!("vit_block train fwd {tag}"));

            let (gg, bwd_ops) = trace_ops(&ctx, || yg.backward_with(&go_g).unwrap());
            close_tensor(
                gg.get(&xg).unwrap(),
                gc.get(&xc).unwrap(),
                3e-3,
                3e-3,
                &format!("vit_block dx {tag}"),
            );
            check_param_grads(&blk_cpu, &blk_gpu, &gc, &gg, 1.0, 4e-3, true, &format!("vit_block {tag}"));

            assert_has_ops(&fwd_ops, &["vit_qkv_split_bias", "bias_act_fwd", "gated_res_add"], tag);
            assert_has_ops(&bwd_ops, &["vit_qkv_pack_bias_bwd", "bias_act_bwd", "gated_res_bwd"], tag);
            if ws > 0 {
                assert_has_ops(&fwd_ops, &["vit_win_unpart_fwd"], tag);
                assert_has_ops(&bwd_ops, &["vit_win_unpart_bwd"], tag);
            }
            if has_9 {
                assert_has_ops(&fwd_ops, &["norm_res_train_fwd"], tag);
                assert_has_ops(&bwd_ops, &["norm_res_bwd_dx", "norm_res_bwd_dwb"], tag);
            }
        }

        // 2. VitStaBackbone with `num_register_tokens = 4` + windowed & global layers under F16 AMP
        //    + GradScaler + `grad_checkpoint = true` vs `grad_checkpoint = false`: parity AND fused traces
        //    on BOTH forward (`with_no_grad`) and backward recomputation (`with_grad`)!
        let spec = VitBackboneSpec {
            name: "test_reg4",
            dim: 64,
            depth: 4,
            heads: 4,
            mlp_ratio: 2,
            patch_size: 16,
            base_grid: 4,
            window_size: 4,
            global_layers: [1, 3, 3, 3],
            num_global_layers: 2,
            tap_layers: [1, 2, 3],
            sta_channels: [16, 32, 32],
            num_register_tokens: 4,
        };
        let x_img =
            Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(9312)).to_device(dev).unwrap();
        let modes: &[(bool, &str)] =
            if has_f16 { &[(false, "F32"), (true, "AMP")] } else { &[(false, "F32")] };
        for &(use_amp, mlbl) in modes {
            let (scale, tols) = if use_amp { (1024.0, (2e-2, 5e-2)) } else { (1.0, (2e-4, 5e-4)) };
            let (ck_fwd_ops, ck_bwd_ops) = check_vit_sta_ckpt(
                &ctx,
                dev,
                spec,
                (9310, 9311),
                &x_img,
                use_amp,
                scale,
                tols,
                &format!("vit_sta ckpt {mlbl}"),
            );
            // Checkpointed forward runs under `no_grad`; backward recomputes under `with_grad`.
            assert_has_ops(
                &ck_fwd_ops,
                &["vit_qkv_split_bias", "vit_win_unpart_fwd", "bias_act_fwd", "gated_res_add"],
                mlbl,
            );
            assert_has_ops(
                &ck_bwd_ops,
                &[
                    "vit_qkv_split_bias",
                    "vit_qkv_pack_bias_bwd",
                    "vit_win_unpart_bwd",
                    "bias_act_bwd",
                    "gated_res_bwd",
                ],
                mlbl,
            );
            if has_9 {
                assert_has_ops(&ck_fwd_ops, &["norm_res_fwd"], mlbl);
                assert_has_ops(&ck_bwd_ops, &["norm_res_train_fwd", "norm_res_bwd_dx"], mlbl);
            }
        }

        // 3. FoloV2Model (`vit_t`) eval `ForwardPlans` bit-identical replay exercising `vit_qkv_split` + `vit_win_unpart_fwd`.
        check_v2_vit_plan_replays(&ctx, dev, 9320, 256, 256, "FoloV2Model vit_t");
    });
}

struct StorageCapGuard(Option<u32>);
impl Drop for StorageCapGuard {
    fn drop(&mut self) {
        folo_gpu::set_storage_slots_cap(self.0);
    }
}

#[test]
fn v2_vit_amp_scaled_grad_and_8buf_checkpoint_regressions() {
    with_locked_gpu(|dev, ctx| {
        let has_f16 = folo_core::backend::computes_f16(dev);

        // 1. Scaled-gradient AMP overflow regression (`32768 * 2 = 65536 > F16::MAX` in `d_n2`):
        //    `VitBlock` must keep `n2` in `F32` under active AMP so `fc1` backward produces `F32`
        //    `d_n2` and never overflows `F16` while upstream `d_fc1_out` stays finite in `F16`.
        if has_f16 {
            let mut rng = Rng::seed(9401);
            let mut blk = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut rng)).unwrap();
            folo_core::with_no_grad(|| {
                // Force `fc1.weight[0..2, 0] = 1.0` and `fc2.weight[0, 0..2] = 1.0`, `ls2 = 1.0`,
                // `fc1.bias[0..2] = 4.0` so `gelu'(z) ≈ 1.0` and `go[0,0,0] = 32768` yields
                // `d_fc1_out[0,0,0..2] ≈ 32768` (finite F16) and `d_n2[0,0,0] ≈ 65536` (> F16 max).
                let mut w1 = vec![0.0f32; 128 * 64];
                w1[0] = 1.0;
                w1[64] = 1.0;
                blk.fc1.weight.copy_from(&Tensor::from_vec(w1, [128, 64]).unwrap()).unwrap();
                let mut b1 = vec![0.0f32; 128];
                b1[0] = 4.0;
                b1[1] = 4.0;
                blk.fc1.bias.as_ref().unwrap().copy_from(&Tensor::from_vec(b1, [128]).unwrap()).unwrap();
                let mut w2 = vec![0.0f32; 64 * 128];
                w2[0] = 1.0;
                w2[1] = 1.0;
                blk.fc2.weight.copy_from(&Tensor::from_vec(w2, [64, 128]).unwrap()).unwrap();
                blk.ls2.copy_from(&Tensor::full([64], 1.0)).unwrap();
                blk.ls1.copy_from(&Tensor::full([64], 0.05)).unwrap();
            });
            blk.to_device(dev).unwrap();

            let x_base = Tensor::randn([1, 16, 64], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
            let mut go_v = vec![0.0f32; 16 * 64];
            go_v[0] = 32768.0;
            let go = Tensor::from_vec(go_v, [1, 16, 64]).unwrap().to_device(dev).unwrap();

            let x = x_base.detach().requires_grad_();
            let y = with_autocast(true, || blk.forward_tokens(&x, 4, 4, 0, DType::F16).unwrap());
            let g = y.backward_with(&go).unwrap();

            // Check every input & parameter gradient is 100% finite (no F16 overflow NaN/Inf).
            let assert_finite = |t: &Tensor, lbl: &str| {
                let vals = t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
                assert!(vals.iter().all(|v| v.is_finite()), "{lbl}: non-finite gradient detected");
            };
            assert_finite(g.get(&x).unwrap(), "amp scaled dx");
            for (name, p) in blk.named_parameters() {
                assert_finite(g.get(&p).unwrap(), &format!("amp scaled {name}"));
            }
            // Compare against an explicit unfused AMP forward+backward on the exact same weights & input.
            let x_ref = x_base.detach().requires_grad_();
            let y_ref = with_autocast(true, || {
                let ln = |n: &folo_nn::LayerNorm, inp: &Tensor| {
                    with_autocast(false, || {
                        inp.layer_norm(n.weight.as_ref(), n.bias.as_ref(), n.epsilon() as f32).unwrap()
                    })
                };
                let n1 = ln(&blk.norm1, &x_ref);
                let qkv = blk.qkv.forward(&n1).unwrap().to_dtype(DType::F16).unwrap();
                let attn = with_autocast(false, || {
                    folo_gpu::try_vit_qkv_flash_attn(&qkv, 4, 16.0f32.powf(-0.5), None).unwrap().unwrap()
                });
                let p = blk.proj.forward(&attn).unwrap().to_dtype(DType::F32).unwrap();
                let t1 = with_autocast(false, || {
                    x_ref.add(&p.mul(&blk.ls1.reshape([1, 1, 64]).unwrap()).unwrap()).unwrap()
                });
                let n2 = ln(&blk.norm2, &t1);
                let h = blk.fc1.forward(&n2).unwrap().to_dtype(DType::F16).unwrap().gelu().unwrap();
                let f2 = blk.fc2.forward(&h).unwrap().to_dtype(DType::F32).unwrap();
                with_autocast(false, || {
                    t1.add(&f2.mul(&blk.ls2.reshape([1, 1, 64]).unwrap()).unwrap()).unwrap()
                })
            });
            let g_ref = y_ref.backward_with(&go).unwrap();
            close_tensor(
                g.get(&x).unwrap(),
                g_ref.get(&x_ref).unwrap(),
                1.0,
                2e-2,
                "amp scaled dx vs unfused",
            );
            close_tensor(
                g.get(blk.norm2.weight.as_ref().unwrap()).unwrap(),
                g_ref.get(blk.norm2.weight.as_ref().unwrap()).unwrap(),
                2.0,
                2e-2,
                "amp scaled norm2.weight vs unfused",
            );

            // 1b. Mixed-weight non-AMP (`proj` F32, `fc1` F16, autocast off) matches `align_input_dtype`.
            let mut blk_mix = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut Rng::seed(9402))).unwrap();
            fill_non_zero_bias(&blk_mix, 9403);
            blk_mix.to_device(dev).unwrap();
            folo_core::with_no_grad(|| {
                blk_mix.fc1.weight = blk_mix.fc1.weight.to_dtype(DType::F16).unwrap().requires_grad_();
                blk_mix.fc1.bias =
                    Some(blk_mix.fc1.bias.as_ref().unwrap().to_dtype(DType::F16).unwrap().requires_grad_());
                blk_mix.fc2.weight = blk_mix.fc2.weight.to_dtype(DType::F16).unwrap().requires_grad_();
                blk_mix.fc2.bias =
                    Some(blk_mix.fc2.bias.as_ref().unwrap().to_dtype(DType::F16).unwrap().requires_grad_());
            });
            let xm = x_base.detach().requires_grad_();
            let ym = with_autocast(false, || blk_mix.forward_tokens(&xm, 4, 4, 0, DType::F32).unwrap());
            assert_eq!(ym.dtype(), DType::F32);
            let gm = ym
                .backward_with(&Tensor::randn([1, 16, 64], 0.0, 0.2, &mut rng).to_device(dev).unwrap())
                .unwrap();
            assert_finite(gm.get(&xm).unwrap(), "mixed-weight non-AMP dx");
        }

        // 2. 8-buffer WebGPU adapter consistency under `grad_checkpoint`:
        //    Cap effective storage slots to 8 and verify BOTH checkpoint passes (`with_no_grad`
        //    forward and `with_grad` recomputation) skip `norm_res_{fwd,train_fwd}` identically,
        //    still fuse `vit_qkv_split_bias`/`vit_win_unpart`/`gated_res_add`, and match uncheckpointed.
        let _cap = StorageCapGuard(folo_gpu::set_storage_slots_cap(Some(8)));
        assert_eq!(folo_gpu::effective_storage_slots(dev), Some(8));

        let spec = VitBackboneSpec {
            name: "test_8buf",
            dim: 64,
            depth: 2,
            heads: 4,
            mlp_ratio: 2,
            patch_size: 16,
            base_grid: 4,
            window_size: 4,
            global_layers: [1, 1, 1, 1],
            num_global_layers: 1,
            tap_layers: [0, 1, 1],
            sta_channels: [16, 32, 32],
            num_register_tokens: 4,
        };
        let x_img =
            Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(9412)).to_device(dev).unwrap();
        let modes: &[(bool, &str)] =
            if has_f16 { &[(false, "F32"), (true, "AMP")] } else { &[(false, "F32")] };
        for &(use_amp, mlbl) in modes {
            let tol = if use_amp { 2e-2 } else { 5e-4 };
            let (fwd_ops, bwd_ops) = check_vit_sta_ckpt(
                &ctx,
                dev,
                spec,
                (9410, 9411),
                &x_img,
                use_amp,
                1.0,
                (tol, tol),
                &format!("8-buf ckpt {mlbl}"),
            );
            // Neither checkpoint pass may dispatch 9-buffer `norm_res_train_fwd` or divergent 8-buffer `norm_res_fwd`.
            for (pass, ops) in [("fwd", &fwd_ops), ("bwd", &bwd_ops)] {
                assert!(
                    !ops.contains(&"norm_res_fwd") && !ops.contains(&"norm_res_train_fwd"),
                    "8-buf {mlbl} ckpt {pass} must decompose norm_res: {ops:?}"
                );
            }
            assert_has_ops(
                &fwd_ops,
                &["vit_qkv_split_bias", "vit_win_unpart_fwd", "bias_act_fwd", "gated_res_add"],
                mlbl,
            );
            assert_has_ops(
                &bwd_ops,
                &["vit_qkv_pack_bias_bwd", "vit_win_unpart_bwd", "bias_act_bwd", "gated_res_bwd"],
                mlbl,
            );
        }
        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
    });
}

#[test]
fn v2_sparse_refine_layer_fused_ops_amp_and_8buf_fallback() {
    with_locked_gpu(|dev, ctx| {
        let has_9 = ctx.caps().max_storage_buffers >= 9;
        let has_f16 = folo_core::backend::computes_f16(dev);
        let mut rng = Rng::seed(9501);
        let (b, n, d_q, heads) = (2usize, 24usize, 192usize, 6usize);

        let blk_cpu = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(9502))).unwrap();
        fill_non_zero_bias(&blk_cpu, 9503);
        let clone_to_gpu = || {
            let mut g = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(9502))).unwrap();
            copy_module_state(&g, &blk_cpu);
            g.to_device(dev).unwrap();
            g
        };

        let x_c = Tensor::randn([b, n, d_q], 0.0, 0.4, &mut rng);
        let geo_c = Tensor::randn([b, n, n, 5], 0.0, 0.4, &mut rng);
        let mut mk_v = vec![CDN_ATTN_MASK_VALUE; b * n * n];
        for bi in 0..b {
            for i in 0..n {
                for j in 0..n {
                    if (i / 6) == (j / 6) {
                        mk_v[(bi * n + i) * n + j] = 0.0;
                    }
                }
            }
        }
        let mask_c = Tensor::from_vec(mk_v, [b, 1, n, n]).unwrap();
        let go_c = Tensor::randn([b, n, d_q], 0.0, 0.3, &mut rng);

        // 1. CPU reference (with and without mask).
        let run_cpu = |with_mask: bool| {
            let (xc, gc_in) = (x_c.detach().requires_grad_(), geo_c.detach().requires_grad_());
            let yc = blk_cpu.forward_with_geo_and_mask(&xc, &gc_in, with_mask.then_some(&mask_c)).unwrap();
            let g = yc.backward_with(&go_c).unwrap();
            (xc, gc_in, yc, g)
        };

        let modes: &[(bool, &str)] =
            if has_f16 { &[(false, "F32"), (true, "AMP")] } else { &[(false, "F32")] };
        for &with_mask in &[false, true] {
            let (xc, gc_in, yc, gc) = run_cpu(with_mask);
            let mask_g = with_mask.then(|| mask_c.to_device(dev).unwrap());
            let go_g = go_c.to_device(dev).unwrap();

            for &(use_amp, mlbl) in modes {
                let blk_gpu = clone_to_gpu();
                let xg = x_c.to_device(dev).unwrap().detach().requires_grad_();
                let gg_in = geo_c.to_device(dev).unwrap().detach().requires_grad_();

                let (yg, fwd_ops) = trace_ops(&ctx, || {
                    with_autocast(use_amp, || {
                        blk_gpu.forward_with_geo_and_mask(&xg, &gg_in, mask_g.as_ref()).unwrap()
                    })
                });
                assert_eq!(yg.dtype(), DType::F32);
                let (gg, bwd_ops) = trace_ops(&ctx, || yg.backward_with(&go_g).unwrap());

                let tag = format!("sparse_layer {mlbl} mask={with_mask}");
                assert_has_ops(
                    &fwd_ops,
                    &["vit_qkv_split", "softmax_bias_mask_fwd", "bias_act_fwd", "gated_res_add"],
                    &tag,
                );
                assert_has_ops(&bwd_ops, &["bias_act_bwd", "gated_res_bwd", "vit_qkv_pack_bwd"], &tag);
                if has_9 {
                    assert_has_ops(&fwd_ops, &["norm_res_train_fwd"], &tag);
                    assert_has_ops(&bwd_ops, &["norm_res_bwd_dx"], &tag);
                }

                let (ftol, gtol) = if use_amp { (2e-2, 4e-2) } else { (1e-3, 3e-3) };
                close_tensor(&yg, &yc, ftol, ftol, &format!("{tag} fwd"));
                close_tensor(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), gtol, gtol, &format!("{tag} dx"));
                close_tensor(
                    gg.get(&gg_in).unwrap(),
                    gc.get(&gc_in).unwrap(),
                    gtol,
                    gtol,
                    &format!("{tag} dgeo"),
                );
                check_param_grads(&blk_cpu, &blk_gpu, &gc, &gg, 1.0, gtol, true, &tag);
            }
        }

        // 2. 8-buffer WebGPU adapter fallback during training.
        let _cap = StorageCapGuard(folo_gpu::set_storage_slots_cap(Some(8)));
        let (xc, _, yc, gc) = run_cpu(false);
        let blk_8 = clone_to_gpu();
        let (x8, geo8) = (
            x_c.to_device(dev).unwrap().detach().requires_grad_(),
            geo_c.to_device(dev).unwrap().detach().requires_grad_(),
        );
        let (y8, fwd8) = trace_ops(&ctx, || blk_8.forward_with_geo_and_mask(&x8, &geo8, None).unwrap());
        let (g8, bwd8) = trace_ops(&ctx, || y8.backward_with(&go_c.to_device(dev).unwrap()).unwrap());
        assert!(!fwd8.contains(&"norm_res_train_fwd"), "8-buf must not dispatch norm_res_train_fwd");
        assert_has_ops(
            &fwd8,
            &["vit_qkv_split", "softmax_bias_mask_fwd", "bias_act_fwd", "gated_res_add"],
            "8-buf fwd",
        );
        assert_has_ops(&bwd8, &["bias_act_bwd", "gated_res_bwd"], "8-buf bwd");
        close_tensor(&y8, &yc, 1e-3, 1e-3, "8-buf sparse fwd");
        close_tensor(g8.get(&x8).unwrap(), gc.get(&xc).unwrap(), 3e-3, 3e-3, "8-buf sparse dx");

        // 3. `no_grad` inference on 8-buffer adapter: `norm_res_fwd` (8 bufs) + `bias_act_fwd` + `softmax_bias_mask_fwd` all fuse!
        let _ng = no_grad();
        let y_inf_c = blk_cpu.forward_with_geo(&x_c, &geo_c).unwrap();
        let (y_inf_g, inf_ops) = trace_ops(&ctx, || {
            blk_8.forward_with_geo(&x_c.to_device(dev).unwrap(), &geo_c.to_device(dev).unwrap()).unwrap()
        });
        assert_has_ops(&inf_ops, &["norm_res_fwd", "bias_act_fwd", "softmax_bias_mask_fwd"], "8-buf eval");
        close_tensor(&y_inf_g, &y_inf_c, 1e-3, 1e-3, "8-buf sparse eval");

        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
    });
}
