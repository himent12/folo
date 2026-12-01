//! CPU-vs-GPU parity tests for `S-AEIoU`, `CRPS-DFL`, and GPU-fused `VFL` / `QFL`.

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_vision::decode::make_anchors;
use folo_vision::loss::{BoxLossKind, ClsLossKind, LossConfig};

use crate::{ParityOpts, check_case, check_parity, common::gpu::on_dev, gpu, gpu_loss_settings, single_gt};

#[test]
fn saeiou_crps_vfl_qfl_match_host() {
    let dev = gpu!();
    let opts = ParityOpts {
        check_asg: true,
        check_cls: true,
        item_tol: 2e-4,
        grad_atol: 2e-4,
        grad_rtol: 2e-3,
        scale_floor: 1e-4,
    };
    let configs = [
        ("saeiou", 71u64, LossConfig { box_loss: BoxLossKind::Saeiou, ..LossConfig::default() }),
        (
            "saeiou+nwd",
            72,
            LossConfig { box_loss: BoxLossKind::Saeiou, nwd_weight: 0.5, ..LossConfig::default() },
        ),
        ("crps_dfl", 73, LossConfig { dfl_crps_weight: 0.5, ..LossConfig::default() }),
        ("vfl", 77, LossConfig { cls_loss: ClsLossKind::Vfl, ..LossConfig::default() }),
        ("qfl", 78, LossConfig { cls_loss: ClsLossKind::Qfl, ..LossConfig::default() }),
        (
            "combo",
            80,
            LossConfig {
                box_loss: BoxLossKind::Saeiou,
                cls_loss: ClsLossKind::Vfl,
                dfl_crps_weight: 0.25,
                ..LossConfig::default()
            },
        ),
    ];
    for (name, seed, cfg) in configs {
        check_case(dev, (seed, 128, 5), &cfg, opts, name);
    }
    let ctx = folo_gpu::GpuContext::shared().unwrap();
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn saeiou_and_crps_gpu_extreme_params_and_validation() {
    let dev = gpu!();
    let anc = make_anchors(32, 32, &[8], 0.5);
    let mut rng = Rng::seed(999);
    let bx = Tensor::rand_uniform([1, 64, anc.len()], -1.0, 2.0, &mut rng);
    let cx = Tensor::rand_uniform([1, 2, anc.len()], -2.0, 1.0, &mut rng);
    let (norm, thin) = (single_gt(2.0, 2.0, 26.0, 26.0), single_gt(0.0, 3.2, 1.6e7, 4.8));
    let saeiou = LossConfig { box_loss: BoxLossKind::Saeiou, ..LossConfig::default() };
    let opts = ParityOpts {
        check_asg: false,
        check_cls: false,
        item_tol: 2e-4,
        grad_atol: 2e-4,
        grad_rtol: 2e-3,
        scale_floor: 1e-4,
    };
    for (tag, cfg, tgts) in [
        ("delta_max", LossConfig { rpiou_delta: f32::MAX, ..saeiou }, &norm),
        ("thin_large", saeiou, &thin),
        ("crps_3e38_zero_gain", LossConfig { dfl_crps_weight: 3e38, dfl_gain: 0.0, ..saeiou }, &norm),
    ] {
        let r = check_parity(dev, &anc, (&bx, &cx), tgts, &cfg, opts, tag);
        assert!(r.want.num_fg > 0, "{tag}: expected fg");
    }

    let at = folo_gpu::detect::AnchorTable { points: &anc.points, strides: &anc.strides };
    let settings = gpu_loss_settings(
        &LossConfig { mal_gamma: 1.0, ..LossConfig::default() },
        folo_gpu::detect::ClsLossKind::Vfl,
    );
    let gt = [folo_gpu::detect::ImageGt { boxes: &[[2.0, 2.0, 26.0, 26.0]], labels: &[0] }];
    assert!(
        folo_gpu::detect::detection_loss_with_assignment(
            &on_dev(&bx, dev),
            &on_dev(&cx, dev),
            &at,
            &gt,
            &settings
        )
        .is_err()
    );
}
