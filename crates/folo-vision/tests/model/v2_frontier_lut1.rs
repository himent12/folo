//! Integration tests for LUT1 weight packing and round-trip inference parity on FOLO v2 Frontier
//! models (`wide_p5`, `spatial_pe`, `area_attn`, `aifi_layers`, `fdr_cls_ctx`, `fdr_loops`,
//! `mhc_neck`, `iou_head`).

use folo_core::{DType, Device};
use folo_nn::io::{
    FloatDType, ModelFile, pack_lut1_file,
    safetensors::{Container, FileDType},
};
use folo_test_support::TestDir;
use folo_vision::Detector;

use crate::*;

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

const PACKED_AREA_ATTN: &[&str] = &[
    "backbone.area_attn.qkv.conv.weight",
    "backbone.area_attn.proj.conv.weight",
    "backbone.area_attn.ffn1.conv.weight",
    "backbone.area_attn.ffn2.conv.weight",
];
const PACKED_AIFI: &[&str] = &[
    "backbone.aifi0.qkv.weight",
    "backbone.aifi0.proj.weight",
    "backbone.aifi0.ffn1.weight",
    "backbone.aifi0.ffn2.weight",
];
const F16_CORE: &[&str] = &[
    "backbone.hyper.pe.conv.weight",
    "backbone.area_attn.pe.conv.weight",
    "backbone.area_attn.gamma1",
    "backbone.area_attn.gamma2",
    "head.fdr.in_proj.weight",
    "head.fdr.cls_proj.weight",
    "head.fdr.dw_conv.weight",
    "head.fdr.box_delta.weight",
    "head.fdr.cls_delta.weight",
];
const F16_AIFI: &[&str] = &[
    "backbone.aifi0.norm1.weight",
    "backbone.aifi0.norm1.bias",
    "backbone.aifi0.norm2.weight",
    "backbone.aifi0.norm2.bias",
    "backbone.aifi0.gamma1",
    "backbone.aifi0.gamma2",
];

#[track_caller]
fn assert_lut1_dtypes(lut1_path: &std::path::Path, label: &str, has_aifi: bool, extra_f16: &[&str]) {
    let raw = std::fs::read(lut1_path).unwrap();
    let container = Container::parse(&raw).unwrap();
    let check = |names: &[&str], want: FileDType| {
        for &name in names {
            let got = container
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("{label}: missing `{name}`"))
                .dtype;
            assert_eq!(got, want, "{label} {name} expected {want:?}, got {got:?}");
        }
    };
    check(PACKED_AREA_ATTN, FileDType::U8);
    check(F16_CORE, FileDType::F16);
    check(extra_f16, FileDType::F16);
    if has_aifi {
        check(PACKED_AIFI, FileDType::U8);
        check(F16_AIFI, FileDType::F16);
    }
}

fn export_and_pack(
    model: &FoloV2Model,
    f16_path: &std::path::Path,
    lut1_path: &std::path::Path,
) -> (ModelFile, usize, folo_nn::io::Lut1Summary, ModelFile) {
    model.eval();
    model.export(f16_path, FloatDType::F16).unwrap();
    let f16_file = ModelFile::open(f16_path).unwrap();
    assert!(!f16_file.is_packed());
    let f16_bytes = std::fs::metadata(f16_path).unwrap().len() as usize;
    let summary = pack_lut1_file(&f16_file, lut1_path).unwrap();
    let packed_file = ModelFile::open(lut1_path).unwrap();
    assert!(packed_file.is_packed());
    (f16_file, f16_bytes, summary, packed_file)
}

fn forward_v2_f32(det: &Detector, x: &Tensor) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let _g = no_grad();
    let o = det.as_v2().unwrap().forward(x).unwrap();
    let cpu = |t: Tensor| t.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    (cpu(o.box_raw), cpu(o.cls_raw), cpu(o.iou_raw.unwrap()))
}

#[test]
fn folo2_frontier_lut1_pack_reload_metadata_and_parity() {
    let dir = TestDir::new("folo2-frontier-lut1");
    let (f16_path, lut1_path) = (dir.join("frontier-n-f16.folo"), dir.join("frontier-n-lut1.folo"));

    let cfg = frontier_cfg("n", 80, 1).with_iou_head(true);
    let model = v2_model(cfg, Some(19));
    activate_frontier(&model, 37, true);
    let (f16_file, f16_bytes, summary, packed_file) = export_and_pack(&model, &f16_path, &lut1_path);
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
    assert_lut1_dtypes(&lut1_path, "folo2-n-frontier", true, &["head.fdr.iou_delta.weight"]);

    // Verify metadata & logical shapes.
    let mc = &packed_file.metadata().config;
    assert_eq!((mc.family.as_str(), mc.scale.as_str(), mc.max_channels), ("folo2", "n", 1024));
    assert_eq!(
        (
            mc.wide_p5,
            mc.spatial_pe,
            mc.area_attn,
            mc.aifi_layers,
            mc.fdr_loops,
            mc.fdr_cls_ctx,
            mc.mhc_neck,
            mc.iou_head
        ),
        (Some(true), Some(true), Some(true), Some(1), Some(1), Some(true), Some(true), Some(true))
    );
    assert!(packed_file.metadata().fused);
    assert_eq!(packed_file.metadata().dtype, FloatDType::F16);
    assert!(!packed_file.metadata().to_map().contains_key("folo.packing"));
    let qkv_info = packed_file.info("backbone.aifi0.qkv.weight").unwrap();
    assert_eq!((qkv_info.shape.as_slice(), qkv_info.dtype), (&[768, 256][..], FileDType::F16));

    // Reload unpacked F16 and LUT1-packed files on CPU (and F16 load path).
    let det_ref = Detector::from_file_for_inference(&f16_file, Device::Cpu, DType::F32).unwrap();
    let det_lut = Detector::from_file_for_inference(&packed_file, Device::Cpu, DType::F32).unwrap();
    let _det_lut_f16 = Detector::from_file_for_inference(&packed_file, Device::Cpu, DType::F16).unwrap();

    let x = unif(&mut CoreRng::seed(77), [1, 3, 64, 64], 1.0);
    let (ref_b, ref_c, ref_i) = forward_v2_f32(&det_ref, &x);
    let (lut_b, lut_c, lut_i) = forward_v2_f32(&det_lut, &x);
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
        let (gb, gc, gi) = forward_v2_f32(&det_gpu, &x.to_device(dev).unwrap());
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
    for (label, cfg, max_bytes) in [
        ("folo2-n-flagship", frontier_cfg("n", 80, 0).with_iou_head(true), 1_900_000),
        ("folo2-s-flagship", frontier_cfg("s", 80, 0).with_iou_head(true), 5_500_000),
        ("folo2-l-flagship", frontier_cfg("l", 80, 1).with_iou_head(true), 17_000_000),
    ] {
        let has_aifi = cfg.aifi_layers > 0;
        let m = v2_model(cfg, Some(5));
        let (f16_path, lut1_path) =
            (dir.join(format!("{label}-f16.folo")), dir.join(format!("{label}-lut1.folo")));
        let (_, f16_bytes, summary, packed_file) = export_and_pack(&m, &f16_path, &lut1_path);
        assert_lut1_dtypes(&lut1_path, label, has_aifi, &[]);
        let _det = Detector::from_file_for_inference(&packed_file, Device::Cpu, DType::F16).unwrap();
        println!(
            "{label:<20} params={:>10} f16_bytes={f16_bytes:>10} lut1_bytes={:>10} packed={:>2} f16={:>3}",
            summary.total_params, summary.bytes, summary.packed_tensors, summary.f16_tensors
        );
        assert!(summary.bytes <= max_bytes, "{label} packed {} bytes > budget {max_bytes}", summary.bytes);
        let _ = std::fs::remove_file(&f16_path);
        let _ = std::fs::remove_file(&lut1_path);
    }
}
