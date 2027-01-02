//! Tensor-Core F16 FlashAttention, ForwardPlans, and LUT1 packing parity on FOLO v2 Frontier.

use folo_core::Device;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_nn::io::safetensors::{Container, FileDType};
use folo_nn::io::{FloatDType, Lut1Summary, ModelFile, pack_lut1_file};
use folo_nn::{Forward, GradScaler, init};
use folo_test_support::TestDir;
use folo_vision::Detector;
use folo_vision::model::blocks::{Fuse, Init};
use folo_vision::model::v2::{
    AifiBlock, AreaAttentionBlock, DEFAULT_AREA_ATTN_AREAS, default_aifi_heads, default_area_heads,
    effective_areas,
};

use crate::*;

/// Reference `AreaAttentionBlock::forward` using double-contiguous prep and double-transpose output in F32.
fn area_attn_double_transpose_ref(blk: &AreaAttentionBlock, x: &Tensor) -> Tensor {
    let (b, c, h, w) = x.dims4().unwrap();
    let a = effective_areas(h, w, blk.areas);
    let (l, hd) = ((h * w) / a, blk.head_dim());
    let scale = (hd as f64).powf(-0.5) as f32;
    let qkv = blk.qkv.forward(x).unwrap();
    let v_sp = qkv.narrow(1, 2 * c, c).unwrap();
    let prep = |sp: Tensor| {
        sp.to_dtype(DType::F32)
            .unwrap()
            .reshape([b, c, a, l])
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape([b * a, blk.heads, hd, l])
            .unwrap()
            .transpose(2, 3)
            .unwrap()
            .contiguous()
            .unwrap()
    };
    let (q, k, v) =
        (prep(qkv.narrow(1, 0, c).unwrap()), prep(qkv.narrow(1, c, c).unwrap()), prep(v_sp.clone()));
    let attn = Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)
        .unwrap()
        .reshape([b, a, l, c])
        .unwrap()
        .transpose(2, 3)
        .unwrap()
        .transpose(1, 2)
        .unwrap()
        .contiguous()
        .unwrap()
        .reshape([b, c, h, w])
        .unwrap();
    let pe = blk.pe.forward(&v_sp).unwrap().to_dtype(DType::F32).unwrap();
    let proj = blk.proj.forward(&attn.add(&pe).unwrap()).unwrap().to_dtype(DType::F32).unwrap();
    let mid = x.add(&proj.mul(&blk.gamma1.reshape([1, c, 1, 1]).unwrap()).unwrap()).unwrap();
    let ffn = blk.ffn2.forward(&blk.ffn1.forward(&mid).unwrap()).unwrap().to_dtype(DType::F32).unwrap();
    mid.add(&ffn.mul(&blk.gamma2.reshape([1, c, 1, 1]).unwrap()).unwrap()).unwrap()
}

#[test]
fn area_attn_and_aifi_cpu_f32_exact_parity_and_grad_check() {
    let mut rng = CoreRng::seed(901);
    let mut aa = AreaAttentionBlock::new(16, 4, 4, &mut Init::new(&mut rng)).unwrap();
    for g in [&aa.gamma1, &aa.gamma2] {
        init::copy_(g, &unif(&mut rng, [16], 0.35)).unwrap();
    }
    aa.eval();
    for (b, h, w) in [(2, 4, 6), (1, 5, 5)] {
        let x = unif(&mut rng, [b, 16, h, w], 0.5);
        let (got, want) = {
            let _g = no_grad();
            (aa.forward(&x).unwrap(), area_attn_double_transpose_ref(&aa, &x))
        };
        assert!(max_abs_diff(&f32s(&got), &f32s(&want)) < 1e-6);
    }
    aa.fuse_().unwrap();
    let xf = unif(&mut rng, [2, 16, 4, 6], 0.5);
    assert!(
        max_abs_diff(
            &{
                let _g = no_grad();
                f32s(&aa.forward(&xf).unwrap())
            },
            &{
                let _g = no_grad();
                f32s(&area_attn_double_transpose_ref(&aa, &xf))
            }
        ) < 1e-6
    );

    let cfg = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 902 };
    let (x_g, w_g) = (unif(&mut rng, [2, 16, 4, 4], 0.3), unif(&mut rng, [2, 16, 4, 4], 0.4));
    grad_check_with(|v| nn_err(aa.forward(&v[0]))?.mul(&w_g)?.mean_all(), &[x_g], &cfg).unwrap();

    let aifi = AifiBlock::new(16, 4, &mut Init::new(&mut rng)).unwrap();
    for g in [&aifi.gamma1, &aifi.gamma2] {
        init::copy_(g, &unif(&mut rng, [16], 0.35)).unwrap();
    }
    aifi.eval();
    let (x_a, w_a) = (unif(&mut rng, [2, 16, 2, 3], 0.3), unif(&mut rng, [2, 16, 2, 3], 0.4));
    grad_check_with(|v| nn_err(aifi.forward(&v[0]))?.mul(&w_a)?.mean_all(), &[x_a], &cfg).unwrap();
}

fn check_attention<B: Forward + Module>(
    label: &str,
    cpu: B,
    mut gpu: B,
    shape: [usize; 4],
    rng: &mut CoreRng,
    (dev, ctx): (Device, &folo_gpu::GpuContext),
    fuse: Option<fn(&mut B)>,
) {
    cpu.train();
    copy_module_tensors(&gpu, &cpu);
    gpu.to_device(dev).unwrap();
    gpu.train();

    let (x_cpu, target_cpu) = (unif(rng, shape, 0.4), unif(rng, shape, 0.4));
    let x_gpu_f16 = x_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
    let target_gpu = target_cpu.to_device(dev).unwrap();
    let y_ref = cpu.forward(&x_cpu.detach().requires_grad_()).unwrap();
    let g_ref = mean_sq(&y_ref.sub(&target_cpu).unwrap()).backward().unwrap();

    let scaler = GradScaler::new();
    ctx.trace_begin();
    let y_amp = folo_core::with_autocast(true, || gpu.forward(&x_gpu_f16.detach().requires_grad_())).unwrap();
    assert!(ctx.trace_end().iter().any(|op| op.name == "flash_attn_fwd_coop_lse"), "{label} fwd coop");
    assert!(max_abs_diff(&f32_host(&y_amp), &f32s(&y_ref)) < 3e-2, "{label} fwd");

    let scaled = mean_sq(&y_amp.to_dtype(DType::F32).unwrap().sub(&target_gpu).unwrap())
        .mul_scalar(scaler.scale() as f32)
        .unwrap();
    ctx.trace_begin();
    let g_amp = scaled.backward().unwrap();
    let bwd_ops = ctx.trace_end();
    assert!(
        bwd_ops.iter().any(|op| op.name == "flash_attn_bwd_dq_coop")
            && bwd_ops.iter().any(|op| op.name == "flash_attn_bwd_dkv_coop"),
        "{label} bwd coop"
    );
    let inv_scale = scaler.inv_scale();
    for ((name, p_cpu), (_, p_gpu)) in cpu.named_parameters().into_iter().zip(gpu.named_parameters()) {
        let gv: Vec<f32> = f32_host(g_amp.get(&p_gpu).unwrap()).into_iter().map(|v| v * inv_scale).collect();
        let gr = f32s(g_ref.get(&p_cpu).unwrap());
        let max_ref = gr.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(max_abs_diff(&gv, &gr) < 1e-4 + 5e-2 * max_ref, "{label} AMP grad `{name}`");
    }

    let (mut inf, reference) = if let Some(fuse) = fuse {
        let mut f = cpu;
        f.eval();
        fuse(&mut f);
        let y = {
            let _g = no_grad();
            f.forward(&x_cpu).unwrap()
        };
        f.to_device(dev).unwrap();
        (f, y)
    } else {
        gpu.eval();
        (gpu, y_ref)
    };
    inf.to_dtype(DType::F16).unwrap();
    ctx.trace_begin();
    let y_f16 = {
        let _g = no_grad();
        inf.forward(&x_gpu_f16).unwrap()
    };
    assert!(ctx.trace_end().iter().any(|op| op.name == "flash_attn_fwd_coop"), "{label} inf coop");
    assert!(max_abs_diff(&f32_host(&y_f16), &f32s(&reference)) < 3e-2, "{label} F16 inf");
}

#[test]
fn area_attn_aifi_gpu_coop_and_frontier_forward_plans() {
    if let Some((dev, ctx, _guard)) = common::gpu::gpu_tc_only() {
        let mut rng = CoreRng::seed(911);
        let set_gammas = |g1: &Tensor, g2: &Tensor, c, rng: &mut CoreRng| {
            [g1, g2].into_iter().for_each(|g| init::copy_(g, &unif(rng, [c], 0.25)).unwrap())
        };
        let mk_aa = |r: &mut CoreRng| {
            AreaAttentionBlock::new(64, default_area_heads(64), DEFAULT_AREA_ATTN_AREAS, &mut Init::new(r))
                .unwrap()
        };
        let aa_cpu = mk_aa(&mut rng);
        set_gammas(&aa_cpu.gamma1, &aa_cpu.gamma2, 64, &mut rng);
        check_attention(
            "AreaAttention",
            aa_cpu,
            mk_aa(&mut CoreRng::seed(911)),
            [2, 64, 8, 8],
            &mut rng,
            (dev, &ctx),
            Some(|m| m.fuse_().unwrap()),
        );

        let aifi_cpu = AifiBlock::new(128, default_aifi_heads(128), &mut Init::new(&mut rng)).unwrap();
        set_gammas(&aifi_cpu.gamma1, &aifi_cpu.gamma2, 128, &mut rng);
        let aifi_gpu =
            AifiBlock::new(128, default_aifi_heads(128), &mut Init::new(&mut CoreRng::seed(912))).unwrap();
        check_attention("AifiBlock", aifi_cpu, aifi_gpu, [2, 128, 4, 4], &mut rng, (dev, &ctx), None);
    }

    let Some((dev, ctx, _guard)) = common::gpu::gpu_with_tc(false) else { return };
    let mut m_cpu = v2_model(frontier_cfg("n", 4, 2).with_head(HeadMode::O2o).with_iou_head(true), Some(921));
    activate_attention(&m_cpu, &mut CoreRng::seed(922));
    randomize_bn_params(&m_cpu, 923, (0.8, 1.2), (-0.1, 0.1));
    m_cpu.fuse().unwrap();
    m_cpu.eval();
    let (x_sq_cpu, x_rect_cpu) = (rand_img_tensor(1, 64, 64, 924), rand_img_tensor(1, 64, 96, 925));
    let (ref_sq, ref_rect) = {
        let _g = no_grad();
        (m_cpu.forward(&x_sq_cpu).unwrap(), m_cpu.forward(&x_rect_cpu).unwrap())
    };
    let check_alt = |dtype: DType, tol: f32, tag: &str| {
        let mut m = m_cpu.fused_eval_clone().unwrap();
        m.to_device(dev).unwrap();
        if dtype != DType::F32 {
            m.to_dtype(dtype).unwrap();
        }
        m.set_forward_plans(true);
        let (x_sq, x_rect) = (
            x_sq_cpu.to_device(dev).unwrap().to_dtype(dtype).unwrap(),
            x_rect_cpu.to_device(dev).unwrap().to_dtype(dtype).unwrap(),
        );
        let _g = no_grad();
        let _ = (m.forward(&x_sq).unwrap(), m.forward(&x_rect).unwrap());
        let (s2, r2) = (m.forward(&x_sq).unwrap(), m.forward(&x_rect).unwrap());
        let before = m.plan_replays();
        let (s3, r3) = (m.forward(&x_sq).unwrap(), m.forward(&x_rect).unwrap());
        assert!(m.plan_refusal().is_none() && m.plan_replays() == before + 2, "{tag}");
        let (s2v, s3v, r2v, r3v) =
            (f32_host(&s2.box_raw), f32_host(&s3.box_raw), f32_host(&r2.box_raw), f32_host(&r3.box_raw));
        assert!(
            s2v == s3v
                && r2v == r3v
                && max_abs_diff(&s3v, &f32s(&ref_sq.box_raw)) < tol
                && max_abs_diff(&r3v, &f32s(&ref_rect.box_raw)) < tol,
            "{tag}"
        );
        (m, x_sq)
    };
    check_alt(DType::F32, 2e-3, "F32");
    if ctx.caps().shader_f16 {
        let (m_f16, x_sq_f16) = check_alt(DType::F16, 5e-2, "F16");
        if ctx.tensor_cores() {
            let _g = no_grad();
            ctx.trace_begin();
            let _ = m_f16.forward(&x_sq_f16).unwrap();
            assert_eq!(ctx.trace_end().iter().filter(|op| op.name == "flash_attn_fwd_coop").count(), 3);
        }
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (dot, na, nb) = a.iter().zip(b).fold((0.0f64, 0.0f64, 0.0f64), |(d, x, y), (&a, &b)| {
        let (a, b) = (f64::from(a), f64::from(b));
        (d + a * b, x + a * a, y + b * b)
    });
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[track_caller]
fn assert_lut1_dtypes(path: &std::path::Path, label: &str, has_aifi: bool, extra_f16: &[&str]) {
    let raw = std::fs::read(path).unwrap();
    let c = Container::parse(&raw).unwrap();
    let check = |names: &[&str], want: FileDType| {
        for &name in names {
            assert_eq!(c.tensors.iter().find(|t| t.name == name).unwrap().dtype, want, "{label} {name}");
        }
    };
    check(
        &[
            "backbone.area_attn.qkv.conv.weight",
            "backbone.area_attn.proj.conv.weight",
            "backbone.area_attn.ffn1.conv.weight",
            "backbone.area_attn.ffn2.conv.weight",
        ],
        FileDType::U8,
    );
    check(
        &[
            "backbone.hyper.pe.conv.weight",
            "backbone.area_attn.pe.conv.weight",
            "backbone.area_attn.gamma1",
            "head.fdr.in_proj.weight",
            "head.fdr.box_delta.weight",
        ],
        FileDType::F16,
    );
    check(extra_f16, FileDType::F16);
    if has_aifi {
        check(
            &[
                "backbone.aifi0.qkv.weight",
                "backbone.aifi0.proj.weight",
                "backbone.aifi0.ffn1.weight",
                "backbone.aifi0.ffn2.weight",
            ],
            FileDType::U8,
        );
        check(&["backbone.aifi0.norm1.weight", "backbone.aifi0.gamma1"], FileDType::F16);
    }
}

fn export_and_pack(
    model: &FoloV2Model,
    f16_path: &std::path::Path,
    lut1_path: &std::path::Path,
) -> (ModelFile, usize, Lut1Summary, ModelFile) {
    model.eval();
    model.export(f16_path, FloatDType::F16).unwrap();
    let f16_file = ModelFile::open(f16_path).unwrap();
    let f16_bytes = std::fs::metadata(f16_path).unwrap().len() as usize;
    let summary = pack_lut1_file(&f16_file, lut1_path).unwrap();
    let packed_file = ModelFile::open(lut1_path).unwrap();
    assert!(!f16_file.is_packed() && packed_file.is_packed());
    (f16_file, f16_bytes, summary, packed_file)
}

#[test]
fn folo2_frontier_lut1_pack_reload_metadata_parity_and_budgets() {
    let dir = TestDir::new("folo2-frontier-lut1");
    let (f16_path, lut1_path) = (dir.join("frontier-n-f16.folo"), dir.join("frontier-n-lut1.folo"));
    let model = v2_model(frontier_cfg("n", 80, 1).with_iou_head(true), Some(19));
    activate_frontier(&model, 37, true);
    let (f16_file, f16_bytes, summary, packed_file) = export_and_pack(&model, &f16_path, &lut1_path);
    assert!(summary.bytes < f16_bytes && summary.bytes <= 2_200_000);
    assert_lut1_dtypes(&lut1_path, "folo2-n-frontier", true, &["head.fdr.iou_delta.weight"]);
    let meta = packed_file.metadata();
    assert!(meta.fused && meta.dtype == FloatDType::F16 && !meta.to_map().contains_key("folo.packing"));
    assert_eq!(packed_file.info("backbone.aifi0.qkv.weight").unwrap().dtype, FileDType::F16);

    let fwd = |det: &Detector, x: &Tensor| {
        let _g = no_grad();
        let o = det.as_v2().unwrap().forward(x).unwrap();
        (f32_host(&o.box_raw), f32_host(&o.cls_raw), f32_host(&o.iou_raw.unwrap()))
    };
    let det_ref = Detector::from_file_for_inference(&f16_file, Device::Cpu, DType::F32).unwrap();
    let det_lut = Detector::from_file_for_inference(&packed_file, Device::Cpu, DType::F32).unwrap();
    let x = unif(&mut CoreRng::seed(77), [1, 3, 64, 64], 1.0);
    let ((rb, rc, ri), (lb, lc, li)) = (fwd(&det_ref, &x), fwd(&det_lut, &x));
    for (tag, a, b) in [("box", &rb, &lb), ("cls", &rc, &lc), ("iou", &ri, &li)] {
        assert!(b.iter().all(|v| v.is_finite()) && cosine_sim(a, b) > 0.99, "CPU LUT1 {tag}");
    }
    let _lock = common::gpu_lock();
    if let Some(dev) = common::gpu_dev() {
        let det_gpu = Detector::from_file_for_inference(&packed_file, dev, DType::F32).unwrap();
        let (gb, gc, gi) = fwd(&det_gpu, &x.to_device(dev).unwrap());
        for (tag, cpu_v, gpu_v) in [("box", &lb, &gb), ("cls", &lc, &gc), ("iou", &li, &gi)] {
            assert!(max_abs_diff(cpu_v, gpu_v) < 1e-2, "GPU LUT1 {tag}");
        }
    }
    for (label, cfg, max_bytes) in [
        ("folo2-n", frontier_cfg("n", 80, 0).with_iou_head(true), 1_900_000),
        ("folo2-s", frontier_cfg("s", 80, 0).with_iou_head(true), 5_500_000),
        ("folo2-l", frontier_cfg("l", 80, 1).with_iou_head(true), 17_000_000),
    ] {
        let (p16, plut, has_aifi) = (
            dir.join(format!("{label}-f16.folo")),
            dir.join(format!("{label}-lut1.folo")),
            cfg.aifi_layers > 0,
        );
        let (_, _, s, packed) = export_and_pack(&v2_model(cfg, Some(5)), &p16, &plut);
        assert_lut1_dtypes(&plut, label, has_aifi, &[]);
        let _det = Detector::from_file_for_inference(&packed, Device::Cpu, DType::F16).unwrap();
        assert!(s.bytes <= max_bytes, "{label} {} > {max_bytes}", s.bytes);
        let _ = (std::fs::remove_file(&p16), std::fs::remove_file(&plut));
    }
}
