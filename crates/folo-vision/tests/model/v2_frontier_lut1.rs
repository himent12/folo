//! LUT1 weight packing/reload parity and file-size budgets on FOLO v2 Frontier.

use folo_core::Device;
use folo_nn::io::safetensors::{Container, FileDType};
use folo_nn::io::{FloatDType, Lut1Summary, ModelFile, pack_lut1_file};
use folo_test_support::TestDir;
use folo_vision::Detector;

use crate::*;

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
