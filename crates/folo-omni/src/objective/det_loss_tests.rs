use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::loss::{ImageTargets, LossConfig};
use folo_vision::model::HeadMode;
use folo_vision::model::v2::HeadOutputV2;

use super::{
    compute_head_detection_loss, compute_head_detection_loss_host, compute_heads_detection_losses_batched,
    fused_detect_dims_supported, head_gpu_fused_supported,
};
use crate::objective::OmniObjectiveConfig;

#[test]
fn dfl_margin_gpu_fused_vs_host_parity_subcell_unexpanded_and_stal_fused() {
    let mut rng = Rng::seed(721);
    let (b, reg_max, nc) = (2usize, 4usize, 3usize);
    let mut anchors = make_anchors(32, 32, &[8, 16, 32], 0.5);
    anchors.dfl_margin = 4;
    let num_anchors = anchors.len();
    // Sub-8px targets (including near border) so unexpanded boxes qualify for `subcell` while
    // `dfl_margin = 4` expanded boxes (11x11 >= 8) would NOT if targets were wrongly mutated.
    let targets = vec![
        ImageTargets { boxes: vec![Xyxy::new(1.0, 1.0, 4.0, 4.0)], labels: vec![0], weights: None },
        ImageTargets { boxes: vec![Xyxy::new(11.0, 11.0, 14.0, 14.0)], labels: vec![2], weights: None },
    ];
    let box_c = Tensor::randn([b, 4 * reg_max, num_anchors], 0.0, 0.5, &mut rng);
    let cls_c = Tensor::randn([b, nc, num_anchors], -1.0, 0.5, &mut rng);
    let iou_c = Tensor::randn([b, 1, num_anchors], 0.0, 0.4, &mut rng);
    let o2o_box_c = Tensor::randn([b, 4 * reg_max, num_anchors], 0.0, 0.5, &mut rng);
    let o2o_cls_c = Tensor::randn([b, nc, num_anchors], -1.0, 0.5, &mut rng);

    let mk_head = |bx: Tensor, cl: Tensor, iou: Tensor, ob: Tensor, oc: Tensor| HeadOutputV2 {
        box_raw: bx,
        cls_raw: cl,
        iou_raw: Some(iou),
        aux_box_raw: Vec::new(),
        mode: HeadMode::O2m,
        o2o: Some((ob, oc)),
        anchors: anchors.clone(),
        reg_max,
        num_classes: nc,
    };
    let mut obj_cfg =
        OmniObjectiveConfig { iou_loss_weight: 0.25, subcell_weight: 0.0, ..Default::default() };
    obj_cfg.loss_cfg.reg_max = reg_max;

    let h_cpu = mk_head(
        box_c.detach().requires_grad_(),
        cls_c.detach().requires_grad_(),
        iou_c.detach().requires_grad_(),
        o2o_box_c.detach().requires_grad_(),
        o2o_cls_c.detach().requires_grad_(),
    );
    let base_cpu = compute_head_detection_loss(&h_cpu, &targets, &obj_cfg, 0.5).unwrap();
    assert!(base_cpu.known_finite);
    let base_val = base_cpu.tensor.item::<f32>().unwrap();
    assert!(base_val.is_finite() && base_val > 0.0);

    // Enabling `subcell_weight = 0.25` with `dfl_margin = 4` MUST still add positive location loss
    // because `subcell::add` sees the caller's unexpanded 3x3 (< 8px) boxes.
    obj_cfg.subcell_weight = 0.25;
    let sub_cpu = compute_head_detection_loss(&h_cpu, &targets, &obj_cfg, 0.5).unwrap();
    assert!(sub_cpu.known_finite);
    let sub_val = sub_cpu.tensor.item::<f32>().unwrap();
    assert!(
        sub_val > base_val + 1e-4,
        "subcell_weight=0.25 must supervise unexpanded <8px boxes even when dfl_margin=4 (base={base_val}, sub={sub_val})"
    );
    let sub_grads = sub_cpu.tensor.backward().unwrap();
    for t in [&h_cpu.box_raw, &h_cpu.cls_raw, h_cpu.iou_raw.as_ref().unwrap()] {
        let g = sub_grads.get(t).unwrap().to_vec::<f32>().unwrap();
        assert!(g.iter().all(|v| v.is_finite()) && g.iter().any(|v| v.abs() > 1e-7));
    }

    // GPU fused vs GPU host-fallback parity with `dfl_margin = 4`, `iou_head`, `o2o_head`, `subcell`.
    let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return;
    }
    let Ok(gpu_dev) = folo_gpu::init() else { return };
    let to_gpu_req = |t: &Tensor| t.detach().to_device(gpu_dev).unwrap().requires_grad_();
    let h_gpu_fused = mk_head(
        to_gpu_req(&box_c),
        to_gpu_req(&cls_c),
        to_gpu_req(&iou_c),
        to_gpu_req(&o2o_box_c),
        to_gpu_req(&o2o_cls_c),
    );
    let h_gpu_host = mk_head(
        to_gpu_req(&box_c),
        to_gpu_req(&cls_c),
        to_gpu_req(&iou_c),
        to_gpu_req(&o2o_box_c),
        to_gpu_req(&o2o_cls_c),
    );
    let caps = ctx.caps();
    let max_sb = caps.max_buffer_size.min(caps.max_storage_buffer_binding_size);
    assert!(head_gpu_fused_supported(
        &h_gpu_fused,
        &targets,
        &obj_cfg.loss_cfg,
        gpu_dev,
        caps.max_workgroups_per_dim,
        caps.max_workgroup_storage,
        max_sb,
    ));
    let g_fused = compute_head_detection_loss(&h_gpu_fused, &targets, &obj_cfg, 0.5).unwrap();
    let mut g_host = compute_head_detection_loss_host(
        &h_gpu_host,
        &targets,
        &obj_cfg.loss_cfg,
        obj_cfg.iou_loss_weight,
        0.5,
    )
    .unwrap();
    super::super::subcell::add(&mut g_host, &h_gpu_host, &targets, obj_cfg.subcell_weight).unwrap();
    assert!(g_fused.known_finite && g_host.known_finite);
    let fv = g_fused.tensor.to_device(Device::Cpu).unwrap().item::<f32>().unwrap();
    let hv = g_host.tensor.to_device(Device::Cpu).unwrap().item::<f32>().unwrap();
    assert!((fv - hv).abs() <= 1e-3 + 1e-4 * hv.abs(), "GPU fused {fv} vs GPU host {hv}");
    assert!((fv - sub_val).abs() <= 1e-3 + 1e-4 * sub_val.abs(), "GPU fused {fv} vs CPU {sub_val}");

    let fg = g_fused.tensor.backward().unwrap();
    let hg = g_host.tensor.backward().unwrap();
    for (name, ft, ht) in [
        ("box_raw", &h_gpu_fused.box_raw, &h_gpu_host.box_raw),
        ("cls_raw", &h_gpu_fused.cls_raw, &h_gpu_host.cls_raw),
        ("iou_raw", h_gpu_fused.iou_raw.as_ref().unwrap(), h_gpu_host.iou_raw.as_ref().unwrap()),
        ("o2o_box", &h_gpu_fused.o2o.as_ref().unwrap().0, &h_gpu_host.o2o.as_ref().unwrap().0),
        ("o2o_cls", &h_gpu_fused.o2o.as_ref().unwrap().1, &h_gpu_host.o2o.as_ref().unwrap().1),
    ] {
        let a = fg
            .get(ft)
            .unwrap_or_else(|| panic!("missing fused grad for {name}"))
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let b_v = hg
            .get(ht)
            .unwrap_or_else(|| panic!("missing host grad for {name}"))
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(a.len(), b_v.len(), "{name} grad len");
        for (i, (&x, &y)) in a.iter().zip(&b_v).enumerate() {
            assert!(
                x.is_finite() && (x - y).abs() <= 2e-3 + 1e-3 * y.abs(),
                "{name} grad[{i}]: fused {x} vs host {y}"
            );
        }
    }

    // `stal_min_px = 16.0` runs natively on GPU via fused GPU TAL + STAL.
    let mut stal_cfg = obj_cfg.loss_cfg;
    stal_cfg.tal.stal_min_px = 16.0;
    assert!(head_gpu_fused_supported(
        &h_gpu_fused,
        &targets,
        &stal_cfg,
        gpu_dev,
        caps.max_workgroups_per_dim,
        caps.max_workgroup_storage,
        max_sb,
    ));
    let h_stal_c = mk_head(
        box_c.detach().requires_grad_(),
        cls_c.detach().requires_grad_(),
        iou_c.detach().requires_grad_(),
        o2o_box_c.detach().requires_grad_(),
        o2o_cls_c.detach().requires_grad_(),
    );
    let h_stal_g = mk_head(
        to_gpu_req(&box_c),
        to_gpu_req(&cls_c),
        to_gpu_req(&iou_c),
        to_gpu_req(&o2o_box_c),
        to_gpu_req(&o2o_cls_c),
    );
    let sc = compute_heads_detection_losses_batched(&[(&h_stal_c, &targets)], &stal_cfg, 0.25, 0.5)
        .unwrap()
        .pop()
        .unwrap();
    let sg = compute_heads_detection_losses_batched(&[(&h_stal_g, &targets)], &stal_cfg, 0.25, 0.5)
        .unwrap()
        .pop()
        .unwrap();
    assert!(sc.known_finite && sg.known_finite && sg.tensor.requires_grad());
    let scv = sc.tensor.item::<f32>().unwrap();
    let sgv = sg.tensor.to_device(Device::Cpu).unwrap().item::<f32>().unwrap();
    assert!((scv - sgv).abs() <= 1e-3 + 1e-4 * scv.abs(), "STAL CPU {scv} vs GPU fused {sgv}");
    let sg_grads = sg.tensor.backward().unwrap();
    for t in [&h_stal_g.box_raw, &h_stal_g.cls_raw, h_stal_g.iou_raw.as_ref().unwrap()] {
        let v = sg_grads.get(t).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| x.abs() > 1e-7));
    }
}

#[test]
fn fused_detect_dims_limits_and_per_head_gpu_fallback() {
    let (wg, sm, b128, b4g) = (65_535u32, 16_384u32, 128u64 << 20, 4u64 << 30);
    assert!(fused_detect_dims_supported(4, 8400, 80, 32, 10, 16, false, (wg, sm, b128)));
    assert!(fused_detect_dims_supported(4, 8400, 80, 32, 10, 16, true, (wg, sm, b128)));
    assert!(fused_detect_dims_supported(1, 1, 65_535, 0, 1, 2, false, (wg, sm, b128)));
    assert!(fused_detect_dims_supported(1, 1, 65_535, 0, 1, 2, true, (wg, 32, b128)));
    assert!(fused_detect_dims_supported(64, 16, 4, 2000, 64, 16, false, (wg, sm, 256 << 20)));
    assert!(fused_detect_dims_supported(1, 16, 4, 0, 10, 8, false, (wg, 132, b128)));
    for &(b, a, nc, g, topk, rm, stal, mwg, msm, mb) in &[
        (64, 16, 4, 2000, 64, 16, false, wg, sm, b128),
        (64, 8400, 4, 1, 10, 16, false, wg, sm, b128),
        (64, 8400, 80, 1, 10, 8, false, wg, sm, b128),
        (2, 1, 32_768, 1, 4, 2, false, wg, sm, b4g),
        (65_536, 1, 1, 0, 4, 2, false, wg, sm, b4g),
        (1, 1, 1, 65_536, 4, 2, false, wg, sm, b4g),
        (1, 65_535 * 1024 + 1, 1, 0, 4, 2, false, wg, sm, b4g),
        (64, 500_000, 100, 0, 4, 16, false, wg, sm, b4g),
        (0, 16, 4, 1, 4, 8, false, wg, sm, b128),
        (1, 0, 4, 1, 4, 8, false, wg, sm, b128),
        (1, 16, 0, 1, 4, 8, false, wg, sm, b128),
        (1, 16, 4, 1, 0, 8, false, wg, sm, b128),
        (1, 16, 4, 1, folo_gpu::detect::MAX_TOPK + 1, 8, false, wg, sm, b128),
        (1, 16, 4, 1, 4, 1, false, wg, sm, b128),
        (1, 16, 4, 1, 4, folo_gpu::detect::MAX_REG_MAX + 1, false, wg, sm, b128),
        (4, 16, 8, 1, 4, 8, false, 16, sm, b128),
        (1, 16, 4, 1, 10, 8, false, wg, 64, b128),
        (1, 16, 4, 0, 10, 8, true, wg, 136, b128),
        (1, 16, 4, 1, 10, 8, true, wg, 3104, b128),
        (1, 16, 4, 1, 4, 8, false, wg, sm, 32),
    ] {
        assert!(!fused_detect_dims_supported(b, a, nc, g, topk, rm, stal, (mwg, msm, mb)));
    }

    let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
    if ctx.summary().device_type == "Cpu" {
        return;
    }
    let Ok(gpu_dev) = folo_gpu::init() else { return };
    let mut rng = Rng::seed(711);
    let reg_max = 2usize;
    let targets = vec![
        ImageTargets { boxes: vec![Xyxy::new(1.0, 1.0, 7.0, 7.0)], labels: vec![0], weights: None },
        ImageTargets { boxes: vec![Xyxy::new(1.0, 1.0, 7.0, 7.0)], labels: vec![1], weights: None },
    ];
    let lcfg = LossConfig { reg_max, ..LossConfig::default() };
    let mk = |box_t: Tensor, cls_t: Tensor, sz: u32, nc: usize, o2o: Option<(Tensor, Tensor)>| HeadOutputV2 {
        box_raw: box_t,
        cls_raw: cls_t,
        iou_raw: None,
        aux_box_raw: Vec::new(),
        mode: HeadMode::O2m,
        o2o,
        anchors: make_anchors(sz, sz, &[8], 0.5),
        reg_max,
        num_classes: nc,
    };
    let (b0, c0) = (
        Tensor::randn([2, 4 * reg_max, 4], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 4, 4], -1.0, 0.5, &mut rng),
    );
    let (b1, c1) =
        (Tensor::randn([2, 4 * reg_max, 1], 0.0, 0.5, &mut rng), Tensor::full([2, 32_768, 1], -2.0));
    let (h0_c, h1_c) = (mk(b0.clone(), c0.clone(), 16, 4, None), mk(b1.clone(), c1.clone(), 8, 32_768, None));
    let (h0_g, h1_g) = (
        mk(
            b0.to_device(gpu_dev).unwrap().requires_grad_(),
            c0.to_device(gpu_dev).unwrap().requires_grad_(),
            16,
            4,
            None,
        ),
        mk(
            b1.to_device(gpu_dev).unwrap().requires_grad_(),
            c1.to_device(gpu_dev).unwrap().requires_grad_(),
            8,
            32_768,
            None,
        ),
    );
    let caps = ctx.caps();
    let max_sb = caps.max_buffer_size.min(caps.max_storage_buffer_binding_size);
    let gpu_ok = |h: &HeadOutputV2| {
        head_gpu_fused_supported(
            h,
            &targets,
            &lcfg,
            gpu_dev,
            caps.max_workgroups_per_dim,
            caps.max_workgroup_storage,
            max_sb,
        )
    };
    assert!(gpu_ok(&h0_g) && !gpu_ok(&h1_g));
    let h0_bad_o2o = mk(h0_g.box_raw.clone(), h0_g.cls_raw.clone(), 16, 4, Some((b0, c0)));
    assert!(!gpu_ok(&h0_bad_o2o));

    let c_res =
        compute_heads_detection_losses_batched(&[(&h0_c, &targets), (&h1_c, &targets)], &lcfg, 0.0, 0.5)
            .unwrap();
    let g_res =
        compute_heads_detection_losses_batched(&[(&h0_g, &targets), (&h1_g, &targets)], &lcfg, 0.0, 0.5)
            .unwrap();
    for i in 0..2 {
        assert!(g_res[i].known_finite && g_res[i].tensor.requires_grad());
        let (cv, gv) = (
            c_res[i].tensor.item::<f32>().unwrap(),
            g_res[i].tensor.to_device(Device::Cpu).unwrap().item::<f32>().unwrap(),
        );
        assert!((cv - gv).abs() <= 1e-3 + 1e-4 * cv.abs());
    }
    let nan_h = mk(
        Tensor::full([2, 4 * reg_max, 4], f32::NAN).to_device(gpu_dev).unwrap(),
        h0_g.cls_raw.clone(),
        16,
        4,
        None,
    );
    let nan_r = compute_heads_detection_losses_batched(&[(&nan_h, &targets)], &lcfg, 0.0, 0.5).unwrap();
    assert!(
        !nan_r[0].known_finite
            && nan_r[0].tensor.to_device(Device::Cpu).unwrap().item::<f32>().unwrap().is_nan()
    );
    for bad_w in [vec![0.5, 0.5], vec![f32::NAN], vec![f32::INFINITY], vec![f32::NEG_INFINITY]] {
        let bt = [ImageTargets { weights: Some(bad_w), ..targets[0].clone() }, targets[1].clone()];
        assert!(compute_heads_detection_losses_batched(&[(&h0_c, &bt)], &lcfg, 0.0, 0.5).is_err());
        assert!(compute_heads_detection_losses_batched(&[(&h0_g, &bt)], &lcfg, 0.0, 0.5).is_err());
    }
}
