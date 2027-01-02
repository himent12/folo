//! GPU parity, dispatch-trace, and `ForwardPlans` tests for fused `norm_res_fwd` / `gated_res_add`
//! in FOLO v2 attention blocks (`AreaAttentionBlock`, `AifiBlock`, `VitBlock`, `SparseRefineLayer`, `FoloV2Model`).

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

use crate::common::gpu::{close_scale, close_tensor, f32s, trace_ops, with_locked_gpu};

mod padded_window;
mod qkv_bias;

#[allow(clippy::too_many_arguments)]
fn test_vit_spec(
    name: &'static str,
    dim: usize,
    depth: usize,
    heads: usize,
    base_grid: usize,
    window_size: usize,
    global_layers: [usize; 4],
    num_global_layers: usize,
    tap_layers: [usize; 3],
) -> VitBackboneSpec {
    VitBackboneSpec {
        name,
        dim,
        depth,
        heads,
        mlp_ratio: 2,
        patch_size: 16,
        base_grid,
        window_size,
        global_layers,
        num_global_layers,
        tap_layers,
        sta_channels: [16, 32, 32],
        num_register_tokens: 4,
    }
}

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
            _ => panic!("{tag}: missing grad `{name}`"),
        }
    }
}

#[track_caller]
fn assert_v2_plan_replays(model: &FoloV2Model, x: &Tensor, ref_cls: &Tensor, tag: &str) {
    let ref_bits: Vec<u32> = ref_cls.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
    model.set_forward_plans(true);
    for _ in 0..4 {
        let bits: Vec<u32> = model
            .forward(x)
            .unwrap()
            .cls_raw
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(bits, ref_bits, "{tag} plan replay");
    }
    assert!(model.plan_replays() >= 2 && model.plan_refusal().is_none(), "{tag}");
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
    let (bb_ref, bb_ck) = (
        build_vit_sta_gpu(spec, seed, bias_seed, false, dev),
        build_vit_sta_gpu(spec, seed, bias_seed, true, dev),
    );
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
    let mut m = FoloV2Model::with_rng(
        FoloV2Config::new("n", 4).unwrap().with_vit_backbone(Some("vit_t".into())),
        &mut Rng::seed(seed),
    )
    .unwrap();
    m.eval();
    m.fuse().unwrap();
    m.to_device(dev).unwrap();
    let x = Tensor::rand_uniform([1, 3, h, w], 0.0, 1.0, &mut Rng::seed(seed + 1)).to_device(dev).unwrap();
    let (ref_out, ops) = trace_ops(ctx, || m.forward(&x).unwrap());
    assert_v2_plan_replays(&m, &x, &ref_out.cls_raw, tag);
    assert!(ctx.kernels_without_registry().is_empty());
    ops
}

const VIT_CKPT_FWD_OPS: &[&str] =
    &["vit_qkv_split_bias", "vit_win_unpart_fwd", "bias_act_fwd", "gated_res_add"];
const VIT_CKPT_BWD_OPS: &[&str] =
    &["vit_qkv_pack_bias_bwd", "vit_win_unpart_bwd", "bias_act_bwd", "gated_res_bwd"];
const SPARSE_FWD_OPS: &[&str] = &["vit_qkv_split", "softmax_bias_mask_fwd", "bias_act_fwd", "gated_res_add"];

fn amp_modes(has_f16: bool) -> &'static [(bool, &'static str)] {
    if has_f16 { &[(false, "F32"), (true, "AMP")] } else { &[(false, "F32")] }
}

struct StorageCapGuard(Option<u32>);
impl Drop for StorageCapGuard {
    fn drop(&mut self) {
        folo_gpu::set_storage_slots_cap(self.0);
    }
}

#[allow(clippy::too_many_arguments)]
#[track_caller]
fn check_eval_block_parity<M: Module + Forward>(
    ctx: &GpuContext,
    dev: Device,
    dtypes: &[DType],
    src: &M,
    mk: impl Fn() -> M,
    x: &Tensor,
    req: &[&str],
    tag: &str,
) {
    src.eval();
    let want = src.forward(x).unwrap();
    for &dt in dtypes {
        let mut blk = mk();
        copy_module_state(&blk, src);
        blk.eval();
        blk.to_device(dev).unwrap();
        if dt == DType::F16 {
            blk.to_dtype(DType::F16).unwrap();
        }
        let (got, ops) =
            trace_ops(ctx, || blk.forward(&x.to_device(dev).unwrap().to_dtype(dt).unwrap()).unwrap());
        assert_eq!(got.dtype(), dt);
        assert_has_ops(&ops, req, &format!("{tag} {dt}"));
        let tol = if dt == DType::F16 { 2e-2 } else { 1e-3 };
        close_tensor(&got.to_dtype(DType::F32).unwrap(), &want, tol, tol, &format!("{tag} {dt}"));
    }
}

#[test]
fn v2_area_attn_aifi_vit_fused_residuals_train_amp_ckpt_and_8buf_regressions() {
    with_locked_gpu(|dev, ctx| {
        let has_8 = ctx.caps().max_storage_buffers >= 8;
        let has_9 = ctx.caps().max_storage_buffers >= 9;
        let has_f16 = folo_core::backend::computes_f16(dev);
        let dtypes: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
        let mut rng = Rng::seed(9201);

        // 1. AreaAttentionBlock, AifiBlock, VitBlock eval parity + full FoloV2Model ForwardPlans
        {
            let _ng = no_grad();
            let area_cpu = AreaAttentionBlock::new(32, 2, 4, &mut Init::new(&mut rng)).unwrap();
            fill_non_zero_bias(&area_cpu, 9202);
            check_eval_block_parity(
                &ctx,
                dev,
                dtypes,
                &area_cpu,
                || AreaAttentionBlock::new(32, 2, 4, &mut Init::new(&mut Rng::seed(9201))).unwrap(),
                &Tensor::randn([2, 32, 8, 8], 0., 0.5, &mut rng),
                &["gated_res_add"],
                "AreaAttn",
            );

            let aifi_cpu = AifiBlock::new(32, 2, &mut Init::new(&mut rng)).unwrap();
            fill_non_zero_bias(&aifi_cpu, 9203);
            check_eval_block_parity(
                &ctx,
                dev,
                dtypes,
                &aifi_cpu,
                || AifiBlock::new(32, 2, &mut Init::new(&mut Rng::seed(9201))).unwrap(),
                &Tensor::randn([2, 32, 4, 4], 0., 0.5, &mut rng),
                if has_8 { &["norm_res_fwd", "gated_res_add"] } else { &["gated_res_add"] },
                "Aifi",
            );

            let vit_cpu = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut rng)).unwrap();
            fill_non_zero_bias(&vit_cpu, 9204);
            vit_cpu.eval();
            let x_vit = Tensor::randn([2, 16, 64], 0., 0.5, &mut rng);
            let want_vit = vit_cpu.forward_tokens(&x_vit, 4, 4, 0, DType::F32).unwrap();
            for &dt in dtypes {
                let mut blk = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut Rng::seed(9201))).unwrap();
                copy_module_state(&blk, &vit_cpu);
                blk.eval();
                blk.to_device(dev).unwrap();
                if dt == DType::F16 {
                    blk.to_dtype(DType::F16).unwrap();
                }
                let (got, ops) = trace_ops(&ctx, || {
                    blk.forward_tokens(&x_vit.to_device(dev).unwrap(), 4, 4, 0, dt).unwrap()
                });
                assert_eq!(got.dtype(), DType::F32);
                assert_has_ops(
                    &ops,
                    if has_8 {
                        &["norm_res_fwd", "bias_act_fwd", "gated_res_add"]
                    } else {
                        &["bias_act_fwd", "gated_res_add"]
                    },
                    "VitBlock",
                );
                let tol = if dt == DType::F16 { 2e-2 } else { 1e-3 };
                close_tensor(&got, &want_vit, tol, tol, "vit_block");
            }

            let mut model = FoloV2Model::with_rng(
                FoloV2Config::new("n", 4).unwrap().with_area_attn(true).with_aifi_layers(1),
                &mut Rng::seed(9205),
            )
            .unwrap();
            model.eval();
            model.fuse().unwrap();
            model.to_device(dev).unwrap();
            let x_img = Tensor::rand_uniform([1, 3, 128, 128], 0., 1., &mut rng).to_device(dev).unwrap();
            let (ref_out, ops) = trace_ops(&ctx, || model.forward(&x_img).unwrap());
            assert_has_ops(
                &ops,
                if has_8 { &["gated_res_add", "norm_res_fwd"] } else { &["gated_res_add"] },
                "FoloModelV2",
            );
            assert_v2_plan_replays(&model, &x_img, &ref_out.cls_raw, "FoloModelV2");
        }

        // 2. VitStaBackbone pure-F32 grad_checkpoint parity on full FoloV2Model
        let vit_cfg = FoloV2Config::new("n", 4).unwrap().with_vit_backbone(Some("vit_t".into()));
        let (mut m_ref, mut m_ck) = (
            FoloV2Model::with_rng(vit_cfg.clone(), &mut Rng::seed(9206)).unwrap(),
            FoloV2Model::with_rng(vit_cfg, &mut Rng::seed(9206)).unwrap(),
        );
        fill_non_zero_bias(&m_ref, 9207);
        fill_non_zero_bias(&m_ck, 9207);
        m_ck.set_grad_checkpoint(true);
        m_ref.to_device(dev).unwrap();
        m_ck.to_device(dev).unwrap();
        m_ref.train();
        m_ck.train();
        let x_in = Tensor::rand_uniform([1, 3, 64, 64], 0., 1., &mut Rng::seed(9208)).to_device(dev).unwrap();
        let (xr, xc) = (x_in.detach().requires_grad_(), x_in.detach().requires_grad_());
        let (o_ref, o_ck) = (m_ref.forward(&xr).unwrap(), m_ck.forward(&xc).unwrap());
        close_tensor(&o_ck.box_raw, &o_ref.box_raw, 1e-4, 1e-4, "vit ckpt box");
        close_tensor(&o_ck.cls_raw, &o_ref.cls_raw, 1e-4, 1e-4, "vit ckpt cls");
        let loss_of = |o: &folo_vision::model::v2::HeadOutputV2| {
            o.box_raw
                .mul(&o.box_raw)
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&o.cls_raw.mul(&o.cls_raw).unwrap().mean_all().unwrap())
                .unwrap()
        };
        let (gr, gc) = (loss_of(&o_ref).backward().unwrap(), loss_of(&o_ck).backward().unwrap());
        close_tensor(gc.get(&xc).unwrap(), gr.get(&xr).unwrap(), 1e-4, 1e-4, "vit ckpt dx");
        check_param_grads(&m_ref, &m_ck, &gr, &gc, 1.0, 1e-4, false, "vit ckpt");

        // 3. VitBlock training fusion parity + traces (global & windowed), VitSta AMP+ckpt traces, vit_t plans
        for &(ws, num_reg, tag) in &[(0usize, 0usize, "global r=0"), (4, 4, "win4 r=4")] {
            let mut r = Rng::seed(9301 + ws as u64);
            let blk_cpu = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut r)).unwrap();
            fill_non_zero_bias(&blk_cpu, 9302 + ws as u64);
            let mut blk_gpu =
                VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9301 + ws as u64))).unwrap();
            copy_module_state(&blk_gpu, &blk_cpu);
            blk_gpu.to_device(dev).unwrap();
            let (x_c, go_c) = (
                Tensor::randn([2, num_reg + 64, 64], 0., 0.4, &mut r),
                Tensor::randn([2, num_reg + 64, 64], 0., 0.4, &mut r),
            );
            let xc = x_c.detach().requires_grad_();
            let yc = blk_cpu.forward_tokens(&xc, 8, 8, num_reg, DType::F32).unwrap();
            let gc = yc.backward_with(&go_c).unwrap();
            let xg = x_c.to_device(dev).unwrap().detach().requires_grad_();
            let (yg, fwd_ops) =
                trace_ops(&ctx, || blk_gpu.forward_tokens(&xg, 8, 8, num_reg, DType::F32).unwrap());
            close_tensor(&yg, &yc, 2e-3, 2e-3, tag);
            let (gg, bwd_ops) = trace_ops(&ctx, || yg.backward_with(&go_c.to_device(dev).unwrap()).unwrap());
            close_tensor(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), 3e-3, 3e-3, tag);
            check_param_grads(&blk_cpu, &blk_gpu, &gc, &gg, 1.0, 4e-3, true, tag);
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

        let spec = test_vit_spec("test_reg4", 64, 4, 4, 4, 4, [1, 3, 3, 3], 2, [1, 2, 3]);
        let x128 =
            Tensor::rand_uniform([2, 3, 128, 128], 0., 1., &mut Rng::seed(9312)).to_device(dev).unwrap();
        for &(use_amp, mlbl) in amp_modes(has_f16) {
            let (scale, tols) = if use_amp { (1024.0, (2e-2, 5e-2)) } else { (1.0, (2e-4, 5e-4)) };
            let (fops, bops) =
                check_vit_sta_ckpt(&ctx, dev, spec, (9310, 9311), &x128, use_amp, scale, tols, mlbl);
            assert_has_ops(&fops, VIT_CKPT_FWD_OPS, mlbl);
            assert_has_ops(&bops, VIT_CKPT_BWD_OPS, mlbl);
            assert_has_ops(&bops, &["vit_qkv_split_bias"], mlbl);
            if has_9 {
                assert_has_ops(&fops, &["norm_res_fwd"], mlbl);
                assert_has_ops(&bops, &["norm_res_train_fwd", "norm_res_bwd_dx"], mlbl);
            }
        }
        check_v2_vit_plan_replays(&ctx, dev, 9320, 256, 256, "FoloV2Model vit_t");

        // 4. Scaled-gradient AMP overflow regression + mixed-weight non-AMP + 8-buffer checkpoint consistency
        if has_f16 {
            let mut r = Rng::seed(9401);
            let mut blk = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut r)).unwrap();
            folo_core::with_no_grad(|| {
                let (mut w1, mut b1, mut w2) =
                    (vec![0.0f32; 128 * 64], vec![0.0f32; 128], vec![0.0f32; 64 * 128]);
                (w1[0], w1[64], b1[0], b1[1], w2[0], w2[1]) = (1.0, 1.0, 4.0, 4.0, 1.0, 1.0);
                blk.fc1.weight.copy_from(&Tensor::from_vec(w1, [128, 64]).unwrap()).unwrap();
                blk.fc1.bias.as_ref().unwrap().copy_from(&Tensor::from_vec(b1, [128]).unwrap()).unwrap();
                blk.fc2.weight.copy_from(&Tensor::from_vec(w2, [64, 128]).unwrap()).unwrap();
                blk.ls2.copy_from(&Tensor::full([64], 1.0)).unwrap();
                blk.ls1.copy_from(&Tensor::full([64], 0.05)).unwrap();
            });
            blk.to_device(dev).unwrap();
            let x_base = Tensor::randn([1, 16, 64], 0., 0.5, &mut r).to_device(dev).unwrap();
            let mut go_v = vec![0.0f32; 16 * 64];
            go_v[0] = 32768.0;
            let go = Tensor::from_vec(go_v, [1, 16, 64]).unwrap().to_device(dev).unwrap();
            let x = x_base.detach().requires_grad_();
            let g = with_autocast(true, || blk.forward_tokens(&x, 4, 4, 0, DType::F16).unwrap())
                .backward_with(&go)
                .unwrap();
            let assert_finite = |t: &Tensor| {
                assert!(
                    t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite())
                )
            };
            assert_finite(g.get(&x).unwrap());
            blk.named_parameters().iter().for_each(|(_, p)| assert_finite(g.get(p).unwrap()));

            let x_ref = x_base.detach().requires_grad_();
            let y_ref = with_autocast(true, || {
                let ln = |n: &folo_nn::LayerNorm, inp: &Tensor| {
                    with_autocast(false, || {
                        inp.layer_norm(n.weight.as_ref(), n.bias.as_ref(), n.epsilon() as f32).unwrap()
                    })
                };
                let qkv = blk.qkv.forward(&ln(&blk.norm1, &x_ref)).unwrap().to_dtype(DType::F16).unwrap();
                let attn = with_autocast(false, || {
                    folo_gpu::try_vit_qkv_flash_attn(&qkv, 4, 16.0f32.powf(-0.5), None).unwrap().unwrap()
                });
                let p = blk.proj.forward(&attn).unwrap().to_dtype(DType::F32).unwrap();
                let t1 = with_autocast(false, || {
                    x_ref.add(&p.mul(&blk.ls1.reshape([1, 1, 64]).unwrap()).unwrap()).unwrap()
                });
                let h = blk
                    .fc1
                    .forward(&ln(&blk.norm2, &t1))
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap()
                    .gelu()
                    .unwrap();
                let f2 = blk.fc2.forward(&h).unwrap().to_dtype(DType::F32).unwrap();
                with_autocast(false, || {
                    t1.add(&f2.mul(&blk.ls2.reshape([1, 1, 64]).unwrap()).unwrap()).unwrap()
                })
            });
            let g_ref = y_ref.backward_with(&go).unwrap();
            close_tensor(g.get(&x).unwrap(), g_ref.get(&x_ref).unwrap(), 1.0, 2e-2, "amp scaled dx");
            close_tensor(
                g.get(blk.norm2.weight.as_ref().unwrap()).unwrap(),
                g_ref.get(blk.norm2.weight.as_ref().unwrap()).unwrap(),
                2.0,
                2e-2,
                "amp scaled norm2",
            );

            let mut blk_mix = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut Rng::seed(9402))).unwrap();
            fill_non_zero_bias(&blk_mix, 9403);
            blk_mix.to_device(dev).unwrap();
            folo_core::with_no_grad(|| {
                for lin in [&mut blk_mix.fc1, &mut blk_mix.fc2] {
                    lin.weight = lin.weight.to_dtype(DType::F16).unwrap().requires_grad_();
                    lin.bias =
                        Some(lin.bias.as_ref().unwrap().to_dtype(DType::F16).unwrap().requires_grad_());
                }
            });
            let xm = x_base.detach().requires_grad_();
            let ym = with_autocast(false, || blk_mix.forward_tokens(&xm, 4, 4, 0, DType::F32).unwrap());
            assert_eq!(ym.dtype(), DType::F32);
            assert_finite(
                ym.backward_with(&Tensor::randn([1, 16, 64], 0., 0.2, &mut r).to_device(dev).unwrap())
                    .unwrap()
                    .get(&xm)
                    .unwrap(),
            );
        }

        let _cap = StorageCapGuard(folo_gpu::set_storage_slots_cap(Some(8)));
        assert_eq!(folo_gpu::effective_storage_slots(dev), Some(8));
        let spec8 = test_vit_spec("test_8buf", 64, 2, 4, 4, 4, [1, 1, 1, 1], 1, [0, 1, 1]);
        let x8 = Tensor::rand_uniform([1, 3, 128, 128], 0., 1., &mut Rng::seed(9412)).to_device(dev).unwrap();
        for &(use_amp, mlbl) in amp_modes(has_f16) {
            let tol = if use_amp { 2e-2 } else { 5e-4 };
            let (fops, bops) =
                check_vit_sta_ckpt(&ctx, dev, spec8, (9410, 9411), &x8, use_amp, 1.0, (tol, tol), mlbl);
            for ops in [&fops, &bops] {
                assert!(!ops.contains(&"norm_res_fwd") && !ops.contains(&"norm_res_train_fwd"));
            }
            assert_has_ops(&fops, VIT_CKPT_FWD_OPS, mlbl);
            assert_has_ops(&bops, VIT_CKPT_BWD_OPS, mlbl);
        }
        assert!(ctx.kernels_without_registry().is_empty());
    });
}

#[test]
fn v2_sparse_refine_layer_fused_ops_amp_and_8buf_fallback() {
    with_locked_gpu(|dev, ctx| {
        let (has_9, has_f16, mut rng) =
            (ctx.caps().max_storage_buffers >= 9, folo_core::backend::computes_f16(dev), Rng::seed(9501));
        let (b, n, d_q, heads) = (2usize, 24usize, 192usize, 6usize);
        let blk_cpu = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(9502))).unwrap();
        fill_non_zero_bias(&blk_cpu, 9503);
        let clone_to_gpu = || {
            let mut g = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(9502))).unwrap();
            copy_module_state(&g, &blk_cpu);
            g.to_device(dev).unwrap();
            g
        };

        let (x_c, geo_c, go_c) = (
            Tensor::randn([b, n, d_q], 0., 0.4, &mut rng),
            Tensor::randn([b, n, n, 5], 0., 0.4, &mut rng),
            Tensor::randn([b, n, d_q], 0., 0.3, &mut rng),
        );
        let mask_c = Tensor::from_vec(
            (0..b * n * n)
                .map(|k| if ((k / n) % n) / 6 == (k % n) / 6 { 0.0 } else { CDN_ATTN_MASK_VALUE })
                .collect(),
            [b, 1, n, n],
        )
        .unwrap();
        let run_cpu = |with_mask: bool| {
            let (xc, gc_in) = (x_c.detach().requires_grad_(), geo_c.detach().requires_grad_());
            let yc = blk_cpu.forward_with_geo_and_mask(&xc, &gc_in, with_mask.then_some(&mask_c)).unwrap();
            let g = yc.backward_with(&go_c).unwrap();
            (xc, gc_in, yc, g)
        };

        for with_mask in [false, true] {
            let (xc, gc_in, yc, gc) = run_cpu(with_mask);
            let (mask_g, go_g) =
                (with_mask.then(|| mask_c.to_device(dev).unwrap()), go_c.to_device(dev).unwrap());
            for &(use_amp, mlbl) in amp_modes(has_f16) {
                let blk_gpu = clone_to_gpu();
                let (xg, gg_in) = (
                    x_c.to_device(dev).unwrap().detach().requires_grad_(),
                    geo_c.to_device(dev).unwrap().detach().requires_grad_(),
                );
                let (yg, fops) = trace_ops(&ctx, || {
                    with_autocast(use_amp, || {
                        blk_gpu.forward_with_geo_and_mask(&xg, &gg_in, mask_g.as_ref()).unwrap()
                    })
                });
                assert_eq!(yg.dtype(), DType::F32);
                let (gg, bops) = trace_ops(&ctx, || yg.backward_with(&go_g).unwrap());
                let tag = format!("sparse {mlbl} mask={with_mask}");
                assert_has_ops(&fops, SPARSE_FWD_OPS, &tag);
                assert_has_ops(&bops, &["bias_act_bwd", "gated_res_bwd", "vit_qkv_pack_bwd"], &tag);
                if has_9 {
                    assert_has_ops(&fops, &["norm_res_train_fwd"], &tag);
                    assert_has_ops(&bops, &["norm_res_bwd_dx"], &tag);
                }
                let (ftol, gtol) = if use_amp { (2e-2, 4e-2) } else { (1e-3, 3e-3) };
                close_tensor(&yg, &yc, ftol, ftol, &tag);
                close_tensor(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), gtol, gtol, &tag);
                close_tensor(gg.get(&gg_in).unwrap(), gc.get(&gc_in).unwrap(), gtol, gtol, &tag);
                check_param_grads(&blk_cpu, &blk_gpu, &gc, &gg, 1.0, gtol, true, &tag);
            }
        }

        let _cap = StorageCapGuard(folo_gpu::set_storage_slots_cap(Some(8)));
        let (xc, _, yc, gc) = run_cpu(false);
        let blk_8 = clone_to_gpu();
        let (x8, geo8) = (
            x_c.to_device(dev).unwrap().detach().requires_grad_(),
            geo_c.to_device(dev).unwrap().detach().requires_grad_(),
        );
        let (y8, fwd8) = trace_ops(&ctx, || blk_8.forward_with_geo_and_mask(&x8, &geo8, None).unwrap());
        let (g8, bwd8) = trace_ops(&ctx, || y8.backward_with(&go_c.to_device(dev).unwrap()).unwrap());
        assert!(!fwd8.contains(&"norm_res_train_fwd"));
        assert_has_ops(&fwd8, SPARSE_FWD_OPS, "8-buf fwd");
        assert_has_ops(&bwd8, &["bias_act_bwd", "gated_res_bwd"], "8-buf bwd");
        close_tensor(&y8, &yc, 1e-3, 1e-3, "8-buf fwd");
        close_tensor(g8.get(&x8).unwrap(), gc.get(&xc).unwrap(), 3e-3, 3e-3, "8-buf dx");

        let _ng = no_grad();
        let (y_inf_g, inf_ops) = trace_ops(&ctx, || {
            blk_8.forward_with_geo(&x_c.to_device(dev).unwrap(), &geo_c.to_device(dev).unwrap()).unwrap()
        });
        assert_has_ops(&inf_ops, &["norm_res_fwd", "bias_act_fwd", "softmax_bias_mask_fwd"], "8-buf eval");
        close_tensor(&y_inf_g, &blk_cpu.forward_with_geo(&x_c, &geo_c).unwrap(), 1e-3, 1e-3, "8-buf eval");
        assert!(ctx.kernels_without_registry().is_empty());
    });
}
