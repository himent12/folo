//! Integration tests for LUT1 weight packing and round-trip inference parity on FOLO v2 Frontier
//! models (`wide_p5`, `spatial_pe`, `area_attn`, `aifi_layers`, `fdr_cls_ctx`, `fdr_loops`,
//! `mhc_neck`, `iou_head`).

use folo_core::{DType, Device};
use folo_nn::init;
use folo_nn::io::{
    FloatDType, ModelFile, pack_lut1_file,
    safetensors::{Container, FileDType},
};
use folo_test_support::TestDir;
use folo_vision::Detector;

use crate::*;

fn frontier_cfg(scale: &str, nc: usize) -> FoloV2Config {
    v2_cfg(scale, nc)
        .with_wide_p5(true)
        .with_spatial_pe(true)
        .with_area_attn(true)
        .with_aifi_layers(1)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_mhc_neck(true)
        .with_iou_head(true)
}

fn activate_frontier_zero_inits(m: &FoloV2Model, seed: u64) {
    let mut rng = CoreRng::seed(seed);
    if let Some(aa) = &m.backbone.area_attn {
        init::copy_(&aa.gamma1, &unif(&mut rng, [aa.channels], 0.25)).unwrap();
        init::copy_(&aa.gamma2, &unif(&mut rng, [aa.channels], 0.25)).unwrap();
    }
    for blk in m.backbone.aifi.items() {
        init::copy_(&blk.gamma1, &unif(&mut rng, [blk.channels], 0.25)).unwrap();
        init::copy_(&blk.gamma2, &unif(&mut rng, [blk.channels], 0.25)).unwrap();
    }
    if let Some(pad) = &m.neck.pad_p3 {
        init::copy_(&pad.proj.weight, &unif(&mut rng, pad.proj.weight.shape().clone(), 0.1)).unwrap();
    }
    if let Some(pad) = &m.neck.pad_p4 {
        init::copy_(&pad.proj.weight, &unif(&mut rng, pad.proj.weight.shape().clone(), 0.1)).unwrap();
    }
    if let Some(mhc) = &m.neck.mhc_mix {
        init::copy_(&mhc.mix_logits, &unif(&mut rng, [9], 1.2)).unwrap();
        for lin in &mhc.proj_out {
            init::copy_(&lin.weight, &unif(&mut rng, lin.weight.shape().clone(), 0.12)).unwrap();
            if let Some(b) = &lin.bias {
                init::copy_(b, &unif(&mut rng, b.shape().clone(), 0.1)).unwrap();
            }
        }
    }
    if let Some(fdr) = &m.head.fdr {
        if let Some(cp) = &fdr.cls_proj {
            init::copy_(&cp.weight, &unif(&mut rng, cp.weight.shape().clone(), 0.18)).unwrap();
        }
        for t in [
            &fdr.box_delta.weight,
            fdr.box_delta.bias.as_ref().unwrap(),
            &fdr.cls_delta.weight,
            fdr.cls_delta.bias.as_ref().unwrap(),
        ] {
            init::copy_(t, &unif(&mut rng, t.shape().clone(), 0.12)).unwrap();
        }
        if let Some(iou_d) = &fdr.iou_delta {
            init::copy_(&iou_d.weight, &unif(&mut rng, iou_d.weight.shape().clone(), 0.12)).unwrap();
            init::copy_(
                iou_d.bias.as_ref().unwrap(),
                &unif(&mut rng, iou_d.bias.as_ref().unwrap().shape().clone(), 0.1),
            )
            .unwrap();
        }
        for s in fdr.steps.items() {
            init::copy_(&s.step_gamma, &unif(&mut rng, s.step_gamma.shape().clone(), 0.25)).unwrap();
            init::copy_(&s.bias, &unif(&mut rng, s.bias.shape().clone(), 0.1)).unwrap();
        }
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn folo2_frontier_lut1_pack_reload_metadata_and_parity() {
    let dir = TestDir::new("folo2-frontier-lut1");
    let f16_path = dir.join("frontier-n-f16.folo");
    let lut1_path = dir.join("frontier-n-lut1.folo");

    let cfg = frontier_cfg("n", 80);
    let model = v2_model(cfg, Some(19));
    activate_frontier_zero_inits(&model, 37);
    model.eval();
    model.export(&f16_path, FloatDType::F16).unwrap();

    let f16_file = ModelFile::open(&f16_path).unwrap();
    assert!(!f16_file.is_packed());
    let f16_bytes = std::fs::metadata(&f16_path).unwrap().len() as usize;

    let summary = pack_lut1_file(&f16_file, &lut1_path).unwrap();
    println!(
        "Packed All-5 Frontier folo2-n: f16_bytes={f16_bytes} lut1_bytes={} packed_tensors={} f16_tensors={} params={}",
        summary.bytes, summary.packed_tensors, summary.f16_tensors, summary.total_params
    );
    assert!(summary.bytes < f16_bytes, "packed {} must be < f16 {}", summary.bytes, f16_bytes);
    assert!(
        summary.bytes <= 2_200_000,
        "All-5 Frontier folo2-n packed size {} bytes exceeds 2.2 MB",
        summary.bytes
    );

    // Inspect raw safetensors container to confirm exact physical U8 vs F16 eligibility policy.
    let raw_bytes = std::fs::read(&lut1_path).unwrap();
    let container = Container::parse(&raw_bytes).unwrap();
    let raw_dtype = |name: &str| -> FileDType {
        container
            .tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing tensor `{name}` in packed container"))
            .dtype
    };
    for packed_name in [
        "backbone.area_attn.qkv.conv.weight",
        "backbone.area_attn.proj.conv.weight",
        "backbone.area_attn.ffn1.conv.weight",
        "backbone.area_attn.ffn2.conv.weight",
        "backbone.aifi0.qkv.weight",
        "backbone.aifi0.proj.weight",
        "backbone.aifi0.ffn1.weight",
        "backbone.aifi0.ffn2.weight",
    ] {
        assert_eq!(raw_dtype(packed_name), FileDType::U8, "{packed_name} must be LUT1-packed U8");
    }
    for uncompressed_name in [
        "backbone.hyper.pe.conv.weight",
        "backbone.area_attn.pe.conv.weight",
        "backbone.area_attn.gamma1",
        "backbone.area_attn.gamma2",
        "backbone.aifi0.norm1.weight",
        "backbone.aifi0.norm1.bias",
        "backbone.aifi0.norm2.weight",
        "backbone.aifi0.norm2.bias",
        "backbone.aifi0.gamma1",
        "backbone.aifi0.gamma2",
        "head.fdr.in_proj.weight",
        "head.fdr.cls_proj.weight",
        "head.fdr.dw_conv.weight",
        "head.fdr.box_delta.weight",
        "head.fdr.cls_delta.weight",
        "head.fdr.iou_delta.weight",
    ] {
        assert_eq!(raw_dtype(uncompressed_name), FileDType::F16, "{uncompressed_name} must stay F16");
    }

    // Reopen through ModelFile::open and verify metadata & logical shapes.
    let packed_file = ModelFile::open(&lut1_path).unwrap();
    assert!(packed_file.is_packed());
    let mc = &packed_file.metadata().config;
    assert_eq!(mc.family, "folo2");
    assert_eq!(mc.scale, "n");
    assert_eq!(mc.max_channels, 1024);
    assert_eq!(mc.wide_p5, Some(true));
    assert_eq!(mc.spatial_pe, Some(true));
    assert_eq!(mc.area_attn, Some(true));
    assert_eq!(mc.aifi_layers, Some(1));
    assert_eq!(mc.fdr_loops, Some(1));
    assert_eq!(mc.fdr_cls_ctx, Some(true));
    assert_eq!(mc.mhc_neck, Some(true));
    assert_eq!(mc.iou_head, Some(true));
    assert!(packed_file.metadata().fused);
    assert_eq!(packed_file.metadata().dtype, FloatDType::F16);
    assert!(!packed_file.metadata().to_map().contains_key("folo.packing"));
    assert_eq!(packed_file.info("backbone.aifi0.qkv.weight").unwrap().shape, [768, 256]);
    assert_eq!(packed_file.info("backbone.aifi0.qkv.weight").unwrap().dtype, FileDType::F16);

    // Reload both unpacked F16 and LUT1-packed files via Detector::from_file_for_inference on CPU.
    let det_ref = Detector::from_file_for_inference(&f16_file, Device::Cpu, DType::F32).unwrap();
    let det_lut = Detector::from_file_for_inference(&packed_file, Device::Cpu, DType::F32).unwrap();
    // Also verify F16 load path succeeds cleanly.
    let _det_lut_f16 = Detector::from_file_for_inference(&packed_file, Device::Cpu, DType::F16).unwrap();

    let mut rng = CoreRng::seed(77);
    let x = unif(&mut rng, [1, 3, 64, 64], 1.0);
    let (ref_b, ref_c, ref_i, lut_b, lut_c, lut_i) = {
        let _g = no_grad();
        let o_ref = det_ref.as_v2().unwrap().forward(&x).unwrap();
        let o_lut = det_lut.as_v2().unwrap().forward(&x).unwrap();
        (
            o_ref.box_raw.to_vec::<f32>().unwrap(),
            o_ref.cls_raw.to_vec::<f32>().unwrap(),
            o_ref.iou_raw.unwrap().to_vec::<f32>().unwrap(),
            o_lut.box_raw.to_vec::<f32>().unwrap(),
            o_lut.cls_raw.to_vec::<f32>().unwrap(),
            o_lut.iou_raw.unwrap().to_vec::<f32>().unwrap(),
        )
    };
    for (tag, a, b) in [("box", &ref_b, &lut_b), ("cls", &ref_c, &lut_c), ("iou", &ref_i, &lut_i)] {
        assert!(b.iter().all(|v| v.is_finite()), "CPU LUT1 {tag} produced non-finite values");
        let cos = cosine_sim(a, b);
        assert!(cos > 0.99, "CPU LUT1 {tag} cosine similarity too low: {cos:.5}");
    }

    // Verify GPU inference parity too when a non-CPU GPU adapter is present.
    if let Ok(ctx) = folo_gpu::GpuContext::shared()
        && ctx.summary().device_type != "Cpu"
        && let Ok(dev) = folo_gpu::init()
    {
        let det_gpu = Detector::from_file_for_inference(&packed_file, dev, DType::F32).unwrap();
        let xg = x.to_device(dev).unwrap();
        let (gb, gc, gi) = {
            let _g = no_grad();
            let o = det_gpu.as_v2().unwrap().forward(&xg).unwrap();
            (
                o.box_raw.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap(),
                o.cls_raw.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap(),
                o.iou_raw.unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap(),
            )
        };
        for (tag, cpu_v, gpu_v) in [("box", &lut_b, &gb), ("cls", &lut_c, &gc), ("iou", &lut_i, &gi)] {
            assert!(gpu_v.iter().all(|v| v.is_finite()), "GPU LUT1 {tag} produced non-finite values");
            let max_diff = cpu_v.iter().zip(gpu_v).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-2, "GPU vs CPU LUT1 {tag} max_diff={max_diff}");
        }
    }
}

/// Exact on-disk packed byte-size, metadata, and reload verification across Frontier `folo2-n`,
/// `folo2-s`, and `folo2-l` (including `head.fdr.cls_proj` `[64, 128, 1, 1]` and
/// `backbone.hyper.pe` `[256, 1, 5, 5]` on `s`/`l`).
#[test]
fn folo2_frontier_lut1_eligibility_and_size_budgets_n_s_l() {
    let dir = TestDir::new("folo2-frontier-lut1-nsl");
    let configs: [(&str, FoloV2Config, usize); 3] = [
        (
            "folo2-n-flagship",
            v2_cfg("n", 80)
                .with_wide_p5(true)
                .with_spatial_pe(true)
                .with_area_attn(true)
                .with_fdr_loops(1)
                .with_fdr_cls_ctx(true)
                .with_mhc_neck(true)
                .with_iou_head(true),
            1_900_000,
        ),
        (
            "folo2-s-flagship",
            v2_cfg("s", 80)
                .with_wide_p5(true)
                .with_spatial_pe(true)
                .with_area_attn(true)
                .with_fdr_loops(1)
                .with_fdr_cls_ctx(true)
                .with_mhc_neck(true)
                .with_iou_head(true),
            5_500_000,
        ),
        ("folo2-l-flagship", frontier_cfg("l", 80), 17_000_000),
    ];

    for (label, cfg, max_bytes) in configs {
        let has_aifi = cfg.aifi_layers > 0;
        let m = v2_model(cfg, Some(5));
        m.eval();
        let f16_path = dir.join(format!("{label}-f16.folo"));
        let lut1_path = dir.join(format!("{label}-lut1.folo"));
        m.export(&f16_path, FloatDType::F16).unwrap();
        let f16_file = ModelFile::open(&f16_path).unwrap();
        let f16_bytes = std::fs::metadata(&f16_path).unwrap().len() as usize;

        let summary = pack_lut1_file(&f16_file, &lut1_path).unwrap();
        let raw = std::fs::read(&lut1_path).unwrap();
        let container = Container::parse(&raw).unwrap();
        let raw_dtype = |name: &str| -> FileDType {
            container
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("{label}: missing `{name}`"))
                .dtype
        };
        for keep_f16 in [
            "backbone.hyper.pe.conv.weight",
            "backbone.area_attn.pe.conv.weight",
            "backbone.area_attn.gamma1",
            "backbone.area_attn.gamma2",
            "head.fdr.in_proj.weight",
            "head.fdr.cls_proj.weight",
            "head.fdr.dw_conv.weight",
            "head.fdr.box_delta.weight",
            "head.fdr.cls_delta.weight",
        ] {
            assert_eq!(raw_dtype(keep_f16), FileDType::F16, "{label} {keep_f16} must stay F16");
        }
        for must_pack in [
            "backbone.area_attn.qkv.conv.weight",
            "backbone.area_attn.proj.conv.weight",
            "backbone.area_attn.ffn1.conv.weight",
            "backbone.area_attn.ffn2.conv.weight",
        ] {
            assert_eq!(raw_dtype(must_pack), FileDType::U8, "{label} {must_pack} must be LUT1 U8");
        }
        if has_aifi {
            for keep_f16 in ["backbone.aifi0.norm1.weight", "backbone.aifi0.gamma1"] {
                assert_eq!(raw_dtype(keep_f16), FileDType::F16, "{label} {keep_f16} must stay F16");
            }
            for must_pack in [
                "backbone.aifi0.qkv.weight",
                "backbone.aifi0.proj.weight",
                "backbone.aifi0.ffn1.weight",
                "backbone.aifi0.ffn2.weight",
            ] {
                assert_eq!(raw_dtype(must_pack), FileDType::U8, "{label} {must_pack} must be LUT1 U8");
            }
        }

        let packed_file = ModelFile::open(&lut1_path).unwrap();
        assert!(packed_file.is_packed());
        let _det = Detector::from_file_for_inference(&packed_file, Device::Cpu, DType::F16).unwrap();
        println!(
            "{label:<20} params={:>10} f16_bytes={f16_bytes:>10} lut1_bytes={:>10} packed={:>2} f16={:>3}",
            summary.total_params, summary.bytes, summary.packed_tensors, summary.f16_tensors
        );
        assert!(summary.bytes <= max_bytes, "{label} packed {} bytes > budget {max_bytes}", summary.bytes);
        // Clean up large scratch files inside TestDir immediately to keep disk usage small.
        let _ = std::fs::remove_file(&f16_path);
        let _ = std::fs::remove_file(&lut1_path);
    }
}
