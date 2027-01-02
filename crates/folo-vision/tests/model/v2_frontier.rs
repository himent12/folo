//! FOLO v2 frontier extensions (`wide_p5`, `spatial_pe`, `area_attn`, `aifi_layers`, `fdr_cls_ctx`,
//! `fdr_edge_sample`): params/GFLOPs, grad checks, fuse/IO/transfer/Trainer, int8, ONNX, and GPU parity.

use folo_core::Device;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_nn::Forward;
use folo_nn::io::{FloatDType, ModelFile};
use folo_test_support::TestDir;
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::model::blocks::{Fuse, Init};
use folo_vision::model::quant;
use folo_vision::model::v2::{
    DEFAULT_AREA_ATTN_AREAS, DEFAULT_IOU_FUSION_ALPHA, FoloBlock, HyperContext, ScalingV2, WsQARepConv3x3,
};
use folo_vision::train::{estimate_training_footprint, forward_gflops};
use folo_vision::{Detector, TrainConfig};

use crate::*;

const YOLO26N_FUSED_PARAMS: usize = 2_408_932;
const YOLO26S_FUSED_PARAMS: usize = 9_500_000;
const FOLO2L_FRONTIER_MAX_PARAMS: usize = 29_000_000;

fn frontier_train_cfg(base: TrainConfig, aifi: usize) -> TrainConfig {
    TrainConfig {
        v2_wide_p5: Some(true),
        v2_spatial_pe: Some(true),
        v2_area_attn: Some(true),
        v2_aifi_layers: Some(aifi),
        v2_fdr_loops: Some(1),
        v2_fdr_cls_ctx: Some(true),
        v2_mhc_neck: Some(true),
        ..base
    }
}

fn active_fused_frontier(cfg: FoloV2Config, seed: u64, bn_hi: f32) -> FoloV2Model {
    let mut m = v2_model(cfg, Some(seed));
    randomize_bn_params(&m, seed + 1, (0.8, bn_hi), (-0.1, 0.1));
    activate_frontier(&m, seed + 2, false);
    m.fuse().unwrap();
    m.eval();
    m
}

fn hardware_gpu_ready() -> Option<(folo_gpu::GpuContext, Device)> {
    let ctx = folo_gpu::GpuContext::shared().ok().filter(|c| c.summary().device_type != "Cpu")?;
    Some((ctx, folo_gpu::init().ok()?))
}

fn v2_fused_gflops(m: &FoloV2Model, imgsz: usize) -> f64 {
    let mut fl = 0.0f64;
    let conv = |f: &mut f64, ci, co, k, g, h| *f += 2. * co as f64 * (ci / g) as f64 * (k * k * h * h) as f64;
    let c2d = |f: &mut f64, c: &folo_nn::Conv2d, h| {
        let g = c.config();
        conv(f, g.in_channels, g.out_channels, g.kernel, g.groups, h);
    };
    let rep = |f: &mut f64, r: &WsQARepConv3x3, h| conv(f, r.in_channels, r.out_channels, 3, 1, h);
    let fba = |f: &mut f64, b: &FoloBlock, h| {
        c2d(f, &b.cv1.conv, h);
        b.reps.items().iter().for_each(|r| rep(f, r, h));
        c2d(f, &b.cv2.conv, h);
    };
    let (h2, h4, h8, h16, h32, bb, nk) =
        (imgsz / 2, imgsz / 4, imgsz / 8, imgsz / 16, imgsz / 32, m.backbone.cnn(), &m.neck);
    for (c, h) in [
        (&bb.stem.conv, h2),
        (&bb.down2, h4),
        (&bb.down3, h8),
        (&bb.down4, h16),
        (&bb.down5, h32),
        (&bb.sppf.cv1, h32),
        (&bb.sppf.cv2, h32),
        (&bb.hyper.av_proj, h32),
        (&bb.hyper.out_proj, h32),
        (&nk.p2_proj, h8),
        (&nk.down3, h16),
        (&nk.down4, h32),
    ] {
        c2d(&mut fl, &c.conv, h);
    }
    if let Some(pe) = &bb.hyper.pe {
        c2d(&mut fl, &pe.conv, h32);
    }
    match &bb.stage2 {
        folo_vision::model::v2::Stage2V2::Folo(fb) => fba(&mut fl, fb, h4),
        folo_vision::model::v2::Stage2V2::RepList(l) => l.items().iter().for_each(|r| rep(&mut fl, r, h4)),
    }
    for (blk, h) in [
        (&bb.stage3, h8),
        (&bb.stage4, h16),
        (&bb.stage5, h32),
        (&nk.td4, h16),
        (&nk.out3, h8),
        (&nk.out4, h16),
        (&nk.out5, h32),
    ] {
        fba(&mut fl, blk, h);
    }
    if let Some(aa) = &bb.area_attn {
        let (c, l) = (aa.channels, (h16 * h16) / DEFAULT_AREA_ATTN_AREAS);
        for (ci, co, k, g) in
            [(c, 3 * c, 1, 1), (c, c, 7, c), (c, c, 1, 1), (c, 2 * c, 1, 1), (2 * c, c, 1, 1)]
        {
            conv(&mut fl, ci, co, k, g, h16);
        }
        fl += 4. * DEFAULT_AREA_ATTN_AREAS as f64 * (l * l * c) as f64;
    }
    let n32 = (h32 * h32) as f64;
    fl += 4. * bb.hyper.m_edges as f64 * (bb.hyper.c_g as f64 * n32 + (bb.hyper.c_g * bb.hyper.c_g) as f64);
    for blk in bb.aifi.items() {
        let c = blk.channels as f64;
        fl += 2. * n32 * 8. * c * c + 4. * n32 * n32 * c;
    }
    for (lv, &h) in m.head.levels.iter().zip(&[h8, h16, h32]) {
        [&lv.box_branch.conv0, &lv.box_branch.conv1, &lv.cls_branch.conv0]
            .into_iter()
            .for_each(|r| rep(&mut fl, r, h));
        if let Some(al) = &lv.cls_branch.align {
            c2d(&mut fl, &al.conv, h);
        }
        [&lv.box_branch.out, &lv.cls_branch.out]
            .into_iter()
            .chain(&lv.box_branch.iou_out)
            .for_each(|c| c2d(&mut fl, c, h));
        if let Some(fdr) = &m.head.fdr {
            fdr.cls_proj.iter().chain(&fdr.edge_in).for_each(|c| c2d(&mut fl, c, h));
            for _ in 0..fdr.loops {
                [&fdr.in_proj, &fdr.dw_conv, &fdr.box_delta, &fdr.cls_delta]
                    .into_iter()
                    .chain(&fdr.edge_proj)
                    .chain(&fdr.iou_delta)
                    .for_each(|c| c2d(&mut fl, c, h));
            }
        }
    }
    for (name, t) in m.named_parameters() {
        if name.starts_with("neck.") && t.dims().len() == 2 {
            fl += 2. * t.numel() as f64;
        }
    }
    fl / 1e9
}

fn export_v2_onnx_quad(m: &mut FoloV2Model) -> ([OnnxOptions; 3], [OnnxExport; 4]) {
    m.set_head_mode(HeadMode::O2m).unwrap();
    let opts = [
        OnnxOptions::new(64),
        OnnxOptions { half: true, ..OnnxOptions::new(64) },
        OnnxOptions { decode: true, ..OnnxOptions::new(64) },
    ];
    let (e0, e1, e2) = (
        m.to_onnx(&opts[0]).unwrap(),
        m.to_onnx(&opts[1]).unwrap(),
        m.to_onnx_with_axes(&opts[2], DynamicAxes::ALL).unwrap(),
    );
    m.set_head_mode(HeadMode::O2o).unwrap();
    let e3 = m.to_onnx(&opts[0]).unwrap();
    (opts, [e0, e1, e2, e3])
}

fn push_v2_onnx_quad(
    cases: &mut Vec<serde_json::Value>,
    dir: &TestDir,
    m: &FoloV2Model,
    pfx: &str,
    opts: &[OnnxOptions; 3],
    exps: &[OnnxExport; 4],
    (sr, sd): (u64, u64),
) {
    let (xr, xd) = (rand_img_tensor(1, 64, 64, sr), rand_img_tensor(2, 64, 96, sd));
    for (sfx, mode, exp, opt, xs) in [
        ("o2m_raw", HeadMode::O2m, &exps[0], &opts[0], vec![xr.clone()]),
        ("o2m_f16", HeadMode::O2m, &exps[1], &opts[1], vec![xr.clone()]),
        ("o2m_dyn", HeadMode::O2m, &exps[2], &opts[2], vec![xd]),
        ("o2o_raw", HeadMode::O2o, &exps[3], &opts[0], vec![xr]),
    ] {
        let name = format!("{pfx}{sfx}");
        crate::onnx::push_case(cases, dir, &name, exp, opt, &xs, |i, x| {
            let _g = no_grad();
            crate::onnx::ref_v2(
                &m.forward_head(x, mode).unwrap(),
                opt.decode,
                opt.max_det,
                dir,
                &format!("{name}-{i}"),
            )
        });
        if opt.half && !opt.decode {
            cases.last_mut().unwrap()["tolerance"] = serde_json::json!(2e-2);
        }
    }
}

#[test]
fn folo2_frontier_params_gflops_spatial_pe_io_int8_and_o2o_routing() {
    // 1. Exact GFLOPs vs forward_gflops, param budgets, StandardGroups, auto_batch footprint
    let measure = |cfg: FoloV2Config| -> (usize, f64) {
        let counted = forward_gflops(&cfg.to_model_config().unwrap(), 640).unwrap();
        let mut m = v2_model(cfg, Some(7));
        m.fuse().unwrap();
        let g = v2_fused_gflops(&m, 640);
        assert!((counted - g).abs() < 1e-9, "{counted} vs {g}");
        (m.num_parameters(), g)
    };
    let (n_front_p, n_front_g) = measure(frontier_cfg("n", 80, 0).with_area_attn(false));
    let (s_front_p, s_front_g) = measure(frontier_cfg("s", 80, 0));
    let (l_front_p, _) = measure(frontier_cfg("l", 80, 1));
    let _ = measure(v2_cfg("n", 80).with_fdr_loops(2).with_fdr_edge_sample(true).with_iou_head(true));
    assert!(
        ScalingV2::of(&v2_cfg("n", 80).with_wide_p5(true)).ch(1024) == 256
            && n_front_p < YOLO26N_FUSED_PARAMS
            && n_front_g < 6.2
    );
    assert!(
        ScalingV2::of(&v2_cfg("s", 80).with_wide_p5(true)).ch(1024) == 512
            && s_front_p < YOLO26S_FUSED_PARAMS
            && s_front_g < 24.0
    );
    assert!(l_front_p <= FOLO2L_FRONTIER_MAX_PARAMS);

    let full_cfg = frontier_cfg("n", 80, 2).with_iou_head(true);
    let m_full = v2_model(full_cfg.clone(), Some(9));
    let sg = folo_nn::optim::StandardGroups::from_module(&m_full);
    assert_std_group(
        &sg,
        "bn",
        &[
            "backbone.area_attn.gamma1",
            "backbone.aifi0.gamma1",
            "backbone.aifi0.norm1.weight",
            "backbone.aifi1.norm2.weight",
        ],
    );
    assert!(
        sg.depthwise.contains("backbone.hyper.pe.conv.weight")
            && sg.depthwise.contains("backbone.area_attn.pe.conv.weight")
    );
    let mc_full = full_cfg.to_model_config().unwrap();
    let tcfg = TrainConfig {
        imgsz: 640,
        v2_iou_head: Some(true),
        ..frontier_train_cfg(TrainConfig::for_arch("folo2-n"), 2)
    };
    assert_eq!(
        estimate_training_footprint(&auto_batch_req(&tcfg, 80, 16).with_model_config(mc_full))
            .unwrap()
            .model_params,
        m_full.num_parameters()
    );

    // 2. HyperContext spatial_pe flip asymmetry, grad_check, and fuse parity
    let mut rng = CoreRng::seed(61);
    let mut hc = HyperContext::new_with_pe(16, 4, true, &mut Init::new(&mut rng));
    hc.eval();
    let xh = unif(&mut rng, [1, 16, 4, 4], 0.5);
    let rev_rows = |t: &Tensor| {
        let mut v = f32s(t);
        v.as_chunks_mut::<4>().0.iter_mut().for_each(|c| c.reverse());
        v
    };
    let (y0, y1) = {
        let _g = no_grad();
        (
            hc.forward(&xh).unwrap(),
            hc.forward(&Tensor::from_vec(rev_rows(&xh), [1, 16, 4, 4]).unwrap()).unwrap(),
        )
    };
    assert!(max_abs_diff(&rev_rows(&y0), &f32s(&y1)) > 1e-4);
    let w = unif(&mut rng, [1, 16, 4, 4], 0.4);
    grad_check_with(
        |v| nn_err(hc.forward(&v[0]))?.mul(&w)?.mean_all(),
        std::slice::from_ref(&xh),
        &GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 67 },
    )
    .unwrap();
    let hg = hc
        .forward(&xh.clone().requires_grad_())
        .unwrap()
        .mul(&w)
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();
    assert!(f32s(hg.get(&hc.pe.as_ref().unwrap().conv.weight).unwrap()).iter().any(|v| v.abs() > 1e-7));
    hc.fuse_().unwrap();
    assert!(
        max_abs_diff(&f32s(&y0), &{
            let _g = no_grad();
            f32s(&hc.forward(&xh).unwrap())
        }) < 1e-4
    );

    // 3. Step-0 transfer, IO/fuse/F16/Trainer wiring, int8 FakeQuant parity
    let dir = TestDir::new("v2-frontier-io");
    let legacy = v2_model(v2_cfg("n", 4), Some(101));
    randomize_bn_params(&legacy, 102, (0.8, 1.25), (-0.1, 0.1));
    legacy.eval();
    let x = rand_img_tensor(1, 64, 64, 105);
    check_v2_step0_transfer(
        &dir,
        "legacy_v2.folo",
        &legacy,
        v2_cfg("n", 4)
            .with_area_attn(true)
            .with_aifi_layers(2)
            .with_fdr_loops(1)
            .with_fdr_cls_ctx(true)
            .with_mhc_neck(true),
        202,
        &x,
        "legacy",
    );

    let cfg = frontier_cfg("n", 2, 2).with_fdr_loops(2).with_head(HeadMode::O2o).with_iou_head(true);
    let mut m = v2_model(cfg, Some(303));
    randomize_bn_params(&m, 304, (0.75, 1.35), (-0.15, 0.15));
    activate_frontier(&m, 305, false);
    m.set_classes(["circle", "square"].map(String::from).to_vec()).unwrap();
    m.set_imgsz(64);
    m.eval();
    let (unfused_path, _, fused, _) = check_v2_io_and_fuse(&dir, "frontier", &m, &x);
    let f16_p = dir.path().join("frontier_f16.folo");
    fused.export(&f16_p, FloatDType::F16).unwrap();
    assert!(
        Detector::from_file_for_inference(&ModelFile::open(&f16_p).unwrap(), Device::Cpu, DType::F32)
            .unwrap()
            .is_v2()
    );
    let (ckpt_mc, t_inh) = run_v2_train_and_inherit(
        &dir,
        frontier_train_cfg(tiny_v2(1, 2), 1),
        Some(unfused_path),
        &shapes_cfg(4, 2, 64, 12, &["circle", "square"]),
    );
    assert_eq!(
        (ckpt_mc.wide_p5, ckpt_mc.area_attn, ckpt_mc.aifi_layers, ckpt_mc.fdr_cls_ctx),
        (Some(true), Some(true), Some(1), Some(true))
    );
    let ic = t_inh.model_v2().unwrap().config();
    assert_eq!(
        (ic.wide_p5, ic.area_attn, ic.aifi_layers, ic.fdr_loops, ic.fdr_cls_ctx),
        (true, true, 2, 2, true)
    );

    let mut m_q8 = active_fused_frontier(frontier_cfg("n", 4, 1), 404, 1.2);
    let imgs = [rand_img_tensor(1, 64, 64, 407), rand_img_tensor(1, 64, 64, 408)];
    let cal = check_v2_int8_fake_quant_parity(
        &mut m_q8,
        &imgs,
        &rand_img_tensor(1, 64, 64, 409),
        5e-2,
        "frontier int8",
    );
    assert!(
        cal.ranges.contains_key("backbone.area_attn")
            && cal.ranges.contains_key("backbone.aifi")
            && !quant::analyze_sensitivity_v2(&m_q8, &cal).unwrap().is_empty()
    );

    // 4. fdr_cls_ctx O2O undetached routing, single BN update, and train/eval/cross parity
    let ocfg =
        v2_cfg("n", 4).with_head(HeadMode::O2o).with_iou_head(true).with_fdr_loops(1).with_fdr_cls_ctx(true);
    let make_o = || {
        let mut mm = v2_model(ocfg.clone(), Some(701));
        activate_frontier(&mm, 702, false);
        randomize_bn_params(&mm, 703, (0.8, 1.2), (-0.1, 0.1));
        mm.head.o2o_detach = false;
        mm
    };
    let (x2, mo, m_ref) = (rand_img_tensor(2, 64, 64, 704), make_o(), make_o());
    mo.train();
    m_ref.train();
    let out = mo.forward(&x2).unwrap();
    let rf = m_ref.forward_features(&x2).unwrap();
    let _ = m_ref.head.forward_with_aux([&rf[0], &rf[1], &rf[2]], true).unwrap();
    for (a, b) in mo.named_tensors().into_iter().zip(m_ref.named_tensors()) {
        if a.name.starts_with("head.box.")
            && (a.name.ends_with(".running_mean") || a.name.ends_with(".running_var"))
        {
            assert_eq!(f32s(&a.tensor), f32s(&b.tensor), "{}", a.name);
        }
    }
    let (grads, mut hits) = (mean_sq(&out.o2o.as_ref().unwrap().0).backward().unwrap(), [false; 3]);
    for (name, p) in mo.named_parameters() {
        assert!(!name.starts_with("head.cls.") || grads.get(&p).is_none());
        if let Some(g) = grads.get(&p)
            && f32s(g).into_iter().map(f32::abs).fold(0.0f32, f32::max) > 1e-7
        {
            hits[0] |= name.starts_with("head.o2o.");
            hits[1] |= name == "head.fdr.cls_proj.weight";
            hits[2] |= name.starts_with("backbone.");
        }
    }
    assert_eq!(hits, [true; 3]);
    let mut mf = make_o();
    mf.fuse().unwrap();
    mf.train();
    let tr = mf.forward(&x2).unwrap();
    mf.eval();
    mf.set_head_mode(HeadMode::O2o).unwrap();
    let (ev, ev_c) = {
        let _g = no_grad();
        (mf.forward_head(&x2, HeadMode::O2o).unwrap(), mf.forward_with_cross_features(&x2).unwrap().0)
    };
    assert!(
        max_abs_diff(&f32s(&tr.o2o.as_ref().unwrap().0), &f32s(&ev.box_raw)) < 1e-5
            && max_abs_diff(&f32s(&ev_c.box_raw), &f32s(&ev.box_raw)) < 1e-5
    );
}

#[test]
fn frontier_and_fdr_edge_sample_onnx_train_lazy_and_gpu_parity() {
    let dir = TestDir::new("v2-frontier-onnx-edge");
    assert!(v2_cfg("n", 80).with_fdr_edge_sample(true).validate().is_err());
    assert!(
        TrainConfig {
            v2_fdr_loops: Some(0),
            v2_fdr_edge_sample: Some(true),
            ..TrainConfig::for_arch("folo2-n")
        }
        .validate()
        .is_err()
    );
    let ecfg = frontier_cfg("n", 80, 1).with_iou_head(true).with_fdr_edge_sample(true);
    let em = v2_model(ecfg.clone(), Some(82));
    assert_eq!(
        estimate_training_footprint(
            &auto_batch_req(
                &TrainConfig {
                    v2_fdr_loops: Some(1),
                    v2_fdr_edge_sample: Some(true),
                    ..TrainConfig::for_arch("folo2-n")
                },
                80,
                16
            )
            .with_model_config(ecfg.to_model_config().unwrap())
        )
        .unwrap()
        .model_params,
        em.num_parameters()
    );
    let sg = folo_nn::optim::StandardGroups::from_module(&em);
    assert_std_group(&sg, "decay", &["head.fdr.edge_in.weight", "head.fdr.edge_proj.weight"]);

    let legacy = v2_model(v2_cfg("n", 4).with_fdr_loops(1).with_fdr_cls_ctx(true), Some(83));
    randomize_bn_params(&legacy, 84, (0.8, 1.2), (-0.1, 0.1));
    activate_frontier(&legacy, 85, false);
    legacy.eval();
    let x = rand_img_tensor(1, 64, 64, 87);
    check_v2_step0_transfer(
        &dir,
        "legacy_fdr1.folo",
        &legacy,
        v2_cfg("n", 4).with_fdr_loops(1).with_fdr_cls_ctx(true).with_fdr_edge_sample(true),
        86,
        &x,
        "edge transfer",
    );

    // Frontier + edge_sample IO/fuse/train/inherit/lazy/ONNX
    let mut m_front = active_fused_frontier(
        frontier_cfg("n", 4, 2).with_head(HeadMode::O2o).with_iou_head(true),
        501,
        1.25,
    );
    let (f_opts, f_exps) = export_v2_onnx_quad(&mut m_front);
    for (k, v) in [
        ("folo.v2.wide_p5", "true"),
        ("folo.v2.spatial_pe", "true"),
        ("folo.v2.area_attn", "true"),
        ("folo.v2.aifi_layers", "2"),
        ("folo.v2.fdr_cls_ctx", "true"),
    ] {
        assert_eq!(f_exps[0].metadata.get(k).map(String::as_str), Some(v));
    }
    assert!(f_exps[0].ops.iter().any(|o| o == "Sin") && f_exps[0].ops.iter().any(|o| o == "Cos"));

    let edge_cfg = v2_cfg("n", 2)
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_fdr_edge_sample(true);
    let mut m_edge = v2_model(edge_cfg, Some(90));
    randomize_bn_params(&m_edge, 91, (0.8, 1.25), (-0.1, 0.1));
    activate_frontier(&m_edge, 92, false);
    zero_v2_cls_bias(&m_edge);
    m_edge.set_classes(["circle", "square"].map(String::from).to_vec()).unwrap();
    m_edge.set_imgsz(64);
    m_edge.eval();
    let (up, _, mut m_edge, _) = check_v2_io_and_fuse(&dir, "edge", &m_edge, &x);
    let (saved_mc, t_inh) = run_v2_train_and_inherit(
        &dir,
        TrainConfig {
            v2_fdr_loops: Some(1),
            v2_fdr_cls_ctx: Some(true),
            v2_fdr_edge_sample: Some(true),
            ..tiny_v2(1, 2)
        },
        Some(up),
        &shapes_cfg(4, 2, 64, 12, &["circle", "square"]),
    );
    assert!(saved_mc.fdr_edge_sample == Some(true) && t_inh.model_v2().unwrap().config().fdr_edge_sample);

    let nms = NmsConfig { conf: 0.25, iou: 0.7, max_det: 50, ..Default::default() };
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        m_edge.set_head_mode(mode).unwrap();
        let _g = no_grad();
        let d = m_edge.forward(&x).unwrap().detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(!d[0].is_empty());
        assert_dets_close(&lazy_dets_v2(&m_edge, &x, &nms)[0], &d[0], 1e-4, 2e-3, "cpu edge lazy");
    }
    let (e_opts, e_exps) = export_v2_onnx_quad(&mut m_edge);
    assert!(
        e_exps[0].metadata.get("folo.v2.fdr_edge_sample").map(String::as_str) == Some("true")
            && e_exps[0].ops.iter().any(|o| o == "GatherElements")
    );

    let (_glk, gpu_ready) = (gpu_lock(), hardware_gpu_ready());
    if let Some(py) = onnx_python() {
        let mut cases = Vec::new();
        push_v2_onnx_quad(&mut cases, &dir, &m_front, "front_", &f_opts, &f_exps, (511, 512));
        push_v2_onnx_quad(&mut cases, &dir, &m_edge, "edge_", &e_opts, &e_exps, (95, 96));
        crate::onnx::run_onnx_check(&py, &dir, cases);
    }

    // GPU forward/backward/plans/lazy/AMP parity for frontier + edge_sample
    let Some((ctx, dev)) = gpu_ready else { return };
    let cfg = frontier_cfg("n", 4, 1).with_head(HeadMode::O2o).with_iou_head(true).with_fdr_edge_sample(true);
    let (m_cpu, mut m_gpu) = (v2_model(cfg.clone(), Some(601)), v2_model(cfg.clone(), Some(601)));
    activate_frontier(&m_cpu, 602, false);
    activate_frontier(&m_gpu, 602, false);
    m_gpu.to_device(dev).unwrap();
    m_cpu.train();
    m_gpu.train();
    let x_cpu = rand_img_tensor(1, 64, 64, 603);
    let x_gpu = x_cpu.to_device(dev).unwrap();
    let (o_c, o_g) = (m_cpu.forward(&x_cpu).unwrap(), m_gpu.forward(&x_gpu).unwrap());
    assert!(
        max_abs_diff(&f32s(&o_c.box_raw), &f32_host(&o_g.box_raw)) < 2e-3
            && max_abs_diff(&f32s(&o_c.cls_raw), &f32_host(&o_g.cls_raw)) < 2e-3
    );
    assert_grad_parity(
        &m_cpu,
        &m_gpu,
        &v2_loss(&o_c, false).backward().unwrap(),
        &v2_loss(&o_g, false).backward().unwrap(),
        1.0,
        5e-3,
        false,
        "CPU vs GPU",
    );

    let mut mf_cpu = v2_model(cfg.clone(), Some(601));
    activate_frontier(&mf_cpu, 602, false);
    randomize_bn_params(&mf_cpu, 604, (0.8, 1.2), (-0.1, 0.1));
    zero_v2_cls_bias(&mf_cpu);
    mf_cpu.fuse().unwrap();
    mf_cpu.eval();
    let mut mf_gpu = mf_cpu.fused_eval_clone().unwrap();
    mf_gpu.to_device(dev).unwrap();
    mf_gpu.set_forward_plans(true);
    let x_rect = rand_img_tensor(1, 64, 96, 605).to_device(dev).unwrap();
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        mf_cpu.set_head_mode(mode).unwrap();
        mf_gpu.set_head_mode(mode).unwrap();
        let _g = no_grad();
        let c_d = mf_cpu.forward(&x_cpu).unwrap();
        let (g1, _) = (mf_gpu.forward(&x_gpu).unwrap(), mf_gpu.forward(&x_rect).unwrap());
        let (g2, r2) = (mf_gpu.forward(&x_gpu).unwrap(), mf_gpu.forward(&x_rect).unwrap());
        let (g3, r3) = (mf_gpu.forward(&x_gpu).unwrap(), mf_gpu.forward(&x_rect).unwrap());
        assert!(
            f32_host(&g2.box_raw) == f32_host(&g3.box_raw) && f32_host(&r2.box_raw) == f32_host(&r3.box_raw)
        );
        assert!(max_abs_diff(&f32s(&c_d.box_raw), &f32_host(&g1.box_raw)) < 2e-3);
        let (dc, dg, lg) = (
            c_d.detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(),
            g1.detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(),
            lazy_dets_v2(&mf_gpu, &x_gpu, &nms),
        );
        assert!(!dc[0].is_empty() && lg[0].len() == dc[0].len());
        assert_dets_close(&lazy_dets_v2(&mf_cpu, &x_cpu, &nms)[0], &dc[0], 2e-3, 2e-2, "CPU lazy");
        assert_dets_close(&lg[0], &dg[0], 2e-3, 2e-2, "GPU lazy");
    }
    if ctx.caps().shader_f16 {
        let mut ma = v2_model(cfg, Some(601));
        activate_frontier(&ma, 602, false);
        ma.to_device(dev).unwrap();
        ma.train();
        let ga = v2_loss(&folo_core::with_autocast(true, || ma.forward(&x_gpu)).unwrap(), true)
            .backward()
            .unwrap();
        for name in ["head.fdr.edge_in.weight", "head.fdr.edge_proj.weight"] {
            let gv = f32_host(
                ga.get(&ma.named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1).unwrap(),
            );
            assert!(gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 1e-7));
        }
    }
}
