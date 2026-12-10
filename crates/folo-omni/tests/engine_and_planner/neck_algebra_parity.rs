//! Parity, autograd/finite-difference gradient, GPU F16 AMP `GradScaler`, and GPU `ForwardPlans`
//! replay tests for `OmniNeck` algebraic optimizations:
//! 1. `OmniNeck` algebraic `SPD(2×2) + Conv1×1 -> Conv2×2(stride=2)` (`p2_proj`) and
//!    `Conv1×1(cat[Up2x(a), b])` split (`td4_proj`, `out3_proj`) parity across even, odd, equal,
//!    and large GPU spatial grids (`B * th * tw >= 512`): CPU F32 `< 1e-5`, CPU `grad == no_grad`
//!    bit-exact, GPU F32 `< 1e-5`, GPU F16 direct-op `< 2e-3` & full-neck `max_abs < 1e-2 &
//!    mean_abs < 1e-3`, GPU `no_grad() + with_autocast(true)` F16 shadow-cache reuse, plus odd-`s2`
//!    fallback parity.
//! 2. `OmniNeck` CPU autograd backward parity (even & odd grids, all inputs and parameters) AND
//!    central finite-difference gradient check for `p2_proj` and `Conv1×1` up-split.
//! 3. `OmniNeck` GPU F32 and GPU F16 AMP (`with_autocast(true, ...)` + `GradScaler(65536.0)`)
//!    autograd backward parity on `large_gpu_split` (`s2=64×64, p3=32×32, p4=16×16, p5=8×8`, `B=2`)
//!    and an odd large grid (`s2=66×66, p3=33×33, p4=17×17, p5=9×9`, `B=2`) verifying both
//!    `forward_p2_proj` and `conv_gn_silu_up_split` parameter/input gradients are finite, `F32` for
//!    master params, and match the unsplit reference.
//! 4. GPU `ForwardPlans` 100% replay verification (`replays == 3/3`, `refusal == None`) for
//!    `detect_image` (`64×64` & `256×256`, F32 & F16).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_nn::amp::{GradScaler, ScaleUpdate, unscale_};
use folo_nn::{Forward, Module};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, space_to_depth_2x2};
use folo_vision::nms::NmsConfig;
use folo_world::WorldActionConfig;

use folo_omni::{OmniModelConfig, OmniNeck, OmniNeckFeatures, OmniScale, PerceptionPyramid};

use crate::{gpu, gpu_plan_lock, make_test_image, make_tiny_model};

fn gpu_supports_f16(dev: Device) -> bool {
    folo_gpu::context_for(dev).is_some_and(|ctx| ctx.caps().shader_f16)
}

fn max_and_mean_abs_diff(got: &Tensor, want: &Tensor) -> (f32, f32) {
    assert_eq!(got.dims(), want.dims(), "shape mismatch: {:?} vs {:?}", got.dims(), want.dims());
    let g = got.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    let w = want.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    let mut max_d = 0.0f32;
    let mut sum_d = 0.0f64;
    for (&a, &b) in g.iter().zip(&w) {
        let d = (a - b).abs();
        if d > max_d {
            max_d = d;
        }
        sum_d += d as f64;
    }
    (max_d, (sum_d / g.len().max(1) as f64) as f32)
}

fn assert_max_abs(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    let (diff, _) = max_and_mean_abs_diff(got, want);
    assert!(diff < tol, "{label}: max_abs_diff {diff:.6e} >= {tol:.6e}");
}

fn assert_bit_identical(got: &Tensor, want: &Tensor, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let to_bits = |t: &Tensor| -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };
    assert_eq!(to_bits(got), to_bits(want), "{label}: not bit-identical");
}

fn ref_match_dtype(t: &Tensor, target: DType) -> Tensor {
    if t.dtype() == target { t.clone() } else { t.to_dtype(target).unwrap() }
}

fn ref_upsample_to(x: &Tensor, target_hw: [usize; 2]) -> Tensor {
    let (_, _, h, w) = x.dims4().unwrap();
    let [th, tw] = target_hw;
    if th == 2 * h && tw == 2 * w {
        x.upsample_nearest2d(2).unwrap()
    } else if th == h && tw == w {
        x.clone()
    } else {
        x.upsample_nearest2d(2).unwrap().narrow(2, 0, th).unwrap().narrow(3, 0, tw).unwrap()
    }
}

fn ref_neck_forward(neck: &OmniNeck, pyr: &PerceptionPyramid) -> OmniNeckFeatures {
    let (_, _, h4, w4) = pyr.p4.dims4().unwrap();
    let (_, _, h3, w3) = pyr.p3.dims4().unwrap();
    let up5 = ref_upsample_to(&pyr.p5, [h4, w4]);
    let td4_cat = Tensor::cat(&[up5.clone(), ref_match_dtype(&pyr.p4, up5.dtype())], 1).unwrap();
    let td4 = neck.td4_res.forward(&neck.td4_proj.forward(&td4_cat).unwrap()).unwrap();
    let p2_spd = neck.p2_proj.forward(&space_to_depth_2x2(&pyr.s2).unwrap()).unwrap();
    let up4 = ref_upsample_to(&td4, [h3, w3]);
    let up4_dt = up4.dtype();
    let out3_cat =
        Tensor::cat(&[up4, ref_match_dtype(&pyr.p3, up4_dt), ref_match_dtype(&p2_spd, up4_dt)], 1).unwrap();
    let n3 = neck.out3_res.forward(&neck.out3_proj.forward(&out3_cat).unwrap()).unwrap();
    let d3 = neck.down3.forward(&n3).unwrap();
    let out4_cat = Tensor::cat(&[d3.clone(), ref_match_dtype(&td4, d3.dtype())], 1).unwrap();
    let n4 = neck.out4_res.forward(&neck.out4_proj.forward(&out4_cat).unwrap()).unwrap();
    let d4 = neck.down4.forward(&n4).unwrap();
    let out5_cat = Tensor::cat(&[d4.clone(), ref_match_dtype(&pyr.p5, d4.dtype())], 1).unwrap();
    let n5 = neck.out5_res.forward(&neck.out5_proj.forward(&out5_cat).unwrap()).unwrap();
    OmniNeckFeatures { n3, n4, n5 }
}

fn make_pyramid(
    b: usize,
    hw2: [usize; 2],
    hw3: [usize; 2],
    hw4: [usize; 2],
    hw5: [usize; 2],
    rng: &mut Rng,
) -> PerceptionPyramid {
    let [c0, c1, c2, c3, c4, c5] = OmniScale::TinyTest.spec().encoder;
    PerceptionPyramid {
        s0: Tensor::zeros([b, c0, hw2[0] * 4, hw2[1] * 4]),
        s1: Tensor::zeros([b, c1, hw2[0] * 2, hw2[1] * 2]),
        s2: Tensor::randn([b, c2, hw2[0], hw2[1]], 0.0, 0.4, rng),
        p3: Tensor::randn([b, c3, hw3[0], hw3[1]], 0.0, 0.4, rng),
        p4: Tensor::randn([b, c4, hw4[0], hw4[1]], 0.0, 0.4, rng),
        p5: Tensor::randn([b, c5, hw5[0], hw5[1]], 0.0, 0.4, rng),
        scene_vec: Tensor::zeros([b, 2 * c5]),
    }
}

fn pyr_to(pyr: &PerceptionPyramid, dev: Device, dt: DType, req_grad: bool) -> PerceptionPyramid {
    let mv = |t: &Tensor| {
        let x = t.detach().to_dtype(dt).unwrap().to_device(dev).unwrap();
        if req_grad { x.requires_grad_() } else { x }
    };
    PerceptionPyramid {
        s0: mv(&pyr.s0),
        s1: mv(&pyr.s1),
        s2: mv(&pyr.s2),
        p3: mv(&pyr.p3),
        p4: mv(&pyr.p4),
        p5: mv(&pyr.p5),
        scene_vec: mv(&pyr.scene_vec),
    }
}

fn weighted_neck_loss(out: &OmniNeckFeatures, w3: &Tensor, w4: &Tensor, w5: &Tensor) -> Tensor {
    out.n3
        .mul(w3)
        .unwrap()
        .sum_all()
        .unwrap()
        .add(&out.n4.mul(w4).unwrap().sum_all().unwrap())
        .unwrap()
        .add(&out.n5.mul(w5).unwrap().sum_all().unwrap())
        .unwrap()
}

fn mean_weighted_neck_loss_f32(out: &OmniNeckFeatures, w3: &Tensor, w4: &Tensor, w5: &Tensor) -> Tensor {
    out.n3
        .to_dtype(DType::F32)
        .unwrap()
        .mul(w3)
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&out.n4.to_dtype(DType::F32).unwrap().mul(w4).unwrap().mean_all().unwrap())
        .unwrap()
        .add(&out.n5.to_dtype(DType::F32).unwrap().mul(w5).unwrap().mean_all().unwrap())
        .unwrap()
}

#[test]
fn omni_neck_algebra_parity_even_odd_equal_and_large_gpu_grid() {
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let mut rng = Rng::seed(2010);
    let neck = OmniNeck::new(&cfg, &mut rng).unwrap();
    neck.eval();

    // Even grid, odd p3/p4 grid (even s2 so SPD->Conv2x2 runs + odd upsample narrow: 10->5->3->2),
    // equal p4==p5 grid (fallback when no upsampling occurs), and large grid exercising GPU
    // `b * th * tw >= 512` on both `td4_proj` (`2*16*16=512`) and `out3_proj` (`2*32*32=2048`).
    let grids = [
        ("even_8x8", make_pyramid(2, [8, 8], [4, 4], [2, 2], [1, 1], &mut rng)),
        ("odd_p3p4_10x10", make_pyramid(2, [10, 10], [5, 5], [3, 3], [2, 2], &mut rng)),
        ("equal_p4p5", make_pyramid(1, [4, 4], [2, 2], [1, 1], [1, 1], &mut rng)),
        ("large_gpu_split", make_pyramid(2, [64, 64], [32, 32], [16, 16], [8, 8], &mut rng)),
    ];

    // CPU F32: `< 1e-5` vs unoptimized reference, plus bit-exact `grad == no_grad`.
    for (label, pyr) in &grids[..3] {
        let got_grad = neck.forward(pyr).unwrap();
        let got_ng = {
            let _ng = no_grad();
            neck.forward(pyr).unwrap()
        };
        let want = {
            let _ng = no_grad();
            ref_neck_forward(&neck, pyr)
        };
        assert_bit_identical(&got_grad.n3, &got_ng.n3, &format!("cpu {label} grad vs no_grad n3"));
        assert_bit_identical(&got_grad.n4, &got_ng.n4, &format!("cpu {label} grad vs no_grad n4"));
        assert_bit_identical(&got_grad.n5, &got_ng.n5, &format!("cpu {label} grad vs no_grad n5"));
        assert_max_abs(&got_ng.n3, &want.n3, 1e-5, &format!("cpu {label} n3"));
        assert_max_abs(&got_ng.n4, &want.n4, 1e-5, &format!("cpu {label} n4"));
        assert_max_abs(&got_ng.n5, &want.n5, 1e-5, &format!("cpu {label} n5"));
    }

    // Odd `s2` spatial dims must fall back to `space_to_depth_2x2` (returning Err, not panicking).
    let odd_s2 = make_pyramid(1, [7, 9], [4, 5], [2, 3], [1, 2], &mut rng);
    assert!(neck.forward(&odd_s2).is_err(), "odd s2 must fall back to space_to_depth_2x2 error");

    // GPU F32 (`max_abs < 1e-5`), GPU F16 (direct `p2_proj` linear `< 2e-3`, full 6-stage
    // GroupNorm+Conv neck `max_abs < 1e-2` & `mean_abs < 1e-3`), and GPU `no_grad() + autocast(F16)`
    // F16 shadow cache verification on `large_gpu_split`.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for (dt_label, dt) in [("gpu_f32", DType::F32), ("gpu_f16", DType::F16)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let mut g_neck = OmniNeck::new(&cfg, &mut Rng::seed(2010)).unwrap();
        if dt != DType::F32 {
            g_neck.to_dtype(dt).unwrap();
        }
        g_neck.to_device(dev).unwrap();
        g_neck.eval();
        let _ng = no_grad();
        for (label, pyr) in &grids {
            let g_pyr = pyr_to(pyr, dev, dt, false);
            let got = g_neck.forward(&g_pyr).unwrap();
            let want = ref_neck_forward(&g_neck, &g_pyr);
            if dt == DType::F32 {
                assert_max_abs(&got.n3, &want.n3, 1e-5, &format!("{dt_label} {label} n3"));
                assert_max_abs(&got.n4, &want.n4, 1e-5, &format!("{dt_label} {label} n4"));
                assert_max_abs(&got.n5, &want.n5, 1e-5, &format!("{dt_label} {label} n5"));
            } else {
                // Direct `p2_proj` SPD(2x2)+Conv1x1 == Conv2x2(s=2) check (`max_abs < 2e-3`).
                let (_, c2, _, _) = g_pyr.s2.dims4().unwrap();
                let w_2x2 = g_neck
                    .p2_proj
                    .conv
                    .weight
                    .reshape([g_neck.p2_proj.conv.config().out_channels, 2, 2, c2])
                    .unwrap()
                    .permute([0, 3, 1, 2])
                    .unwrap();
                let p2_conv = g_pyr.s2.conv2d(&w_2x2, g_neck.p2_proj.conv.bias.as_ref(), 2, 0, 1, 1).unwrap();
                let p2_ref = g_neck.p2_proj.conv.forward(&space_to_depth_2x2(&g_pyr.s2).unwrap()).unwrap();
                assert_max_abs(&p2_conv, &p2_ref, 2e-3, &format!("{dt_label} {label} p2_proj linear"));
                // Full 6-stage GroupNorm+Conv neck parity (`mean_abs < 1e-3`, `max_abs < 1e-2`).
                for (lvl, g_t, w_t) in
                    [("n3", &got.n3, &want.n3), ("n4", &got.n4, &want.n4), ("n5", &got.n5, &want.n5)]
                {
                    let (max_d, mean_d) = max_and_mean_abs_diff(g_t, w_t);
                    assert!(
                        max_d < 1e-2 && mean_d < 1e-3,
                        "{dt_label} {label} {lvl}: max_abs={max_d:.4e} (limit 1e-2), mean_abs={mean_d:.4e} (limit 1e-3)"
                    );
                }
            }
        }
    }

    if gpu_supports_f16(dev) {
        let mut amp_neck = OmniNeck::new(&cfg, &mut Rng::seed(2010)).unwrap();
        amp_neck.to_device(dev).unwrap();
        amp_neck.eval();
        let _ng = no_grad();
        let g_pyr = pyr_to(&grids[3].1, dev, DType::F16, false);
        let got = with_autocast(true, || amp_neck.forward(&g_pyr).unwrap());
        assert!(
            amp_neck.td4_proj.conv.weight.has_f16_cache(),
            "conv_gn_silu_up_split must populate td4_proj.conv.weight F16 shadow cache before slicing"
        );
        assert!(
            amp_neck.out3_proj.conv.weight.has_f16_cache(),
            "conv_gn_silu_up_split must populate out3_proj.conv.weight F16 shadow cache before slicing"
        );
        assert_eq!((got.n3.dtype(), got.n4.dtype(), got.n5.dtype()), (DType::F16, DType::F16, DType::F16));
        let want = with_autocast(true, || ref_neck_forward(&amp_neck, &g_pyr));
        for (lvl, g_t, w_t) in
            [("n3", &got.n3, &want.n3), ("n4", &got.n4, &want.n4), ("n5", &got.n5, &want.n5)]
        {
            let (max_d, mean_d) = max_and_mean_abs_diff(g_t, w_t);
            assert!(
                max_d < 1e-2 && mean_d < 1e-3,
                "gpu_amp_no_grad large_gpu_split {lvl}: max_abs={max_d:.4e}, mean_abs={mean_d:.4e}"
            );
        }
    }
}

#[test]
fn omni_neck_autograd_and_finite_diff_gradient_parity() {
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let mut rng = Rng::seed(2020);
    let even_pyr = make_pyramid(2, [8, 8], [4, 4], [2, 2], [1, 1], &mut rng);
    let odd_pyr = make_pyramid(1, [10, 6], [5, 3], [3, 2], [2, 1], &mut rng);

    // 1. Autograd backward parity vs unoptimized reference across ALL inputs and ALL parameters
    //    for both even and odd spatial grids.
    for (label, pyr) in [("even", &even_pyr), ("odd", &odd_pyr)] {
        let neck_opt = OmniNeck::new(&cfg, &mut Rng::seed(2021)).unwrap();
        let neck_ref = OmniNeck::new(&cfg, &mut Rng::seed(2021)).unwrap();

        let p_opt = pyr_to(pyr, Device::Cpu, DType::F32, true);
        let p_ref = pyr_to(pyr, Device::Cpu, DType::F32, true);

        let out_opt = neck_opt.forward(&p_opt).unwrap();
        let out_ref = ref_neck_forward(&neck_ref, &p_ref);

        let mut w_rng = Rng::seed(2022);
        let w3 = Tensor::randn(out_opt.n3.dims(), 0.0, 0.5, &mut w_rng);
        let w4 = Tensor::randn(out_opt.n4.dims(), 0.0, 0.5, &mut w_rng);
        let w5 = Tensor::randn(out_opt.n5.dims(), 0.0, 0.5, &mut w_rng);

        let g_opt = weighted_neck_loss(&out_opt, &w3, &w4, &w5).backward().unwrap();
        let g_ref = weighted_neck_loss(&out_ref, &w3, &w4, &w5).backward().unwrap();

        for (tag, a, b) in [
            ("s2", &p_opt.s2, &p_ref.s2),
            ("p3", &p_opt.p3, &p_ref.p3),
            ("p4", &p_opt.p4, &p_ref.p4),
            ("p5", &p_opt.p5, &p_ref.p5),
        ] {
            assert_max_abs(
                g_opt.get(a).unwrap(),
                g_ref.get(b).unwrap(),
                1e-4,
                &format!("{label} grad {tag}"),
            );
        }

        for ((n1, t1), (n2, t2)) in neck_opt.named_parameters().into_iter().zip(neck_ref.named_parameters()) {
            assert_eq!(n1, n2);
            let g1 = g_opt.get(&t1).unwrap_or_else(|| panic!("{label}: missing opt grad for {n1}"));
            let g2 = g_ref.get(&t2).unwrap_or_else(|| panic!("{label}: missing ref grad for {n2}"));
            assert_max_abs(g1, g2, 1e-4, &format!("{label} param grad {n1}"));
        }
    }

    // 2. Central finite-difference check on `s2`, `p5`, `p2_proj.conv.weight`,
    //    `td4_proj.conv.weight`, and `out3_proj.conv.weight` (`[6,6]->[3,3]->[2,2]->[1,1]`
    //    activates both `p2_proj` Conv2x2(s=2) and `td4_proj`/`out3_proj` up-splits).
    let neck_fd = OmniNeck::new(&cfg, &mut Rng::seed(2025)).unwrap();
    let base_pyr = make_pyramid(1, [6, 6], [3, 3], [2, 2], [1, 1], &mut Rng::seed(2026));
    let p_fd = pyr_to(&base_pyr, Device::Cpu, DType::F32, true);
    let out_fd = neck_fd.forward(&p_fd).unwrap();
    let mut w_rng = Rng::seed(2027);
    let w3 = Tensor::randn(out_fd.n3.dims(), 0.0, 0.3, &mut w_rng);
    let w4 = Tensor::randn(out_fd.n4.dims(), 0.0, 0.3, &mut w_rng);
    let w5 = Tensor::randn(out_fd.n5.dims(), 0.0, 0.3, &mut w_rng);
    let eval_loss = |n: &OmniNeck, p: &PerceptionPyramid| -> f32 {
        let _ng = no_grad();
        let o = n.forward(p).unwrap();
        weighted_neck_loss(&o, &w3, &w4, &w5).to_vec::<f32>().unwrap()[0]
    };
    let fd_grads = weighted_neck_loss(&out_fd, &w3, &w4, &w5).backward().unwrap();

    let eps = 1e-3f32;
    let check_fd = |target: &Tensor, label: &str| {
        let analytical = fd_grads.get(target).unwrap().to_vec::<f32>().unwrap();
        let orig = target.to_vec::<f32>().unwrap();
        let step = (orig.len() / 8).max(1);
        for idx in (0..orig.len()).step_by(step) {
            let mut plus = orig.clone();
            plus[idx] += eps;
            let mut minus = orig.clone();
            minus[idx] -= eps;
            {
                let _ng = no_grad();
                target.copy_from(&Tensor::from_vec(plus, target.dims()).unwrap()).unwrap();
            }
            let lp = eval_loss(&neck_fd, &p_fd);
            {
                let _ng = no_grad();
                target.copy_from(&Tensor::from_vec(minus, target.dims()).unwrap()).unwrap();
            }
            let lm = eval_loss(&neck_fd, &p_fd);
            {
                let _ng = no_grad();
                target.copy_from(&Tensor::from_vec(orig.clone(), target.dims()).unwrap()).unwrap();
            }
            let num = (lp - lm) / (2.0 * eps);
            let ana = analytical[idx];
            assert!(
                (num - ana).abs() <= 2e-2 + 2e-2 * num.abs(),
                "finite-diff {label}[{idx}]: analytical={ana:.6}, numeric={num:.6}"
            );
        }
    };
    check_fd(&p_fd.s2, "s2");
    check_fd(&p_fd.p5, "p5");
    check_fd(&neck_fd.p2_proj.conv.weight, "p2_proj.conv.weight");
    check_fd(&neck_fd.td4_proj.conv.weight, "td4_proj.conv.weight");
    check_fd(&neck_fd.out3_proj.conv.weight, "out3_proj.conv.weight");
}

#[test]
fn omni_neck_gpu_f32_and_amp_autograd_large_split_parity() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let mut rng = Rng::seed(2040);
    // Both grids satisfy `B * th * tw >= 512` on `td4_proj` (`2*16*16=512`, `2*17*17=578`) and
    // `out3_proj` (`2*32*32=2048`, `2*33*33=2178`) while keeping `s2` even for `forward_p2_proj`.
    let grids = [
        ("large_gpu_split", make_pyramid(2, [64, 64], [32, 32], [16, 16], [8, 8], &mut rng)),
        ("large_odd_gpu_split", make_pyramid(2, [66, 66], [33, 33], [17, 17], [9, 9], &mut rng)),
    ];

    for (label, pyr) in &grids {
        // 1. GPU F32 autograd backward parity against unsplit reference.
        let mut neck_opt = OmniNeck::new(&cfg, &mut Rng::seed(2041)).unwrap();
        let mut neck_ref = OmniNeck::new(&cfg, &mut Rng::seed(2041)).unwrap();
        neck_opt.to_device(dev).unwrap();
        neck_ref.to_device(dev).unwrap();

        let p_opt = pyr_to(pyr, dev, DType::F32, true);
        let p_ref = pyr_to(pyr, dev, DType::F32, true);
        let out_opt = neck_opt.forward(&p_opt).unwrap();
        let out_ref = ref_neck_forward(&neck_ref, &p_ref);

        assert_max_abs(&out_opt.n3, &out_ref.n3, 5e-5, &format!("gpu_f32 {label} fwd n3"));
        assert_max_abs(&out_opt.n4, &out_ref.n4, 5e-5, &format!("gpu_f32 {label} fwd n4"));
        assert_max_abs(&out_opt.n5, &out_ref.n5, 5e-5, &format!("gpu_f32 {label} fwd n5"));

        let mut w_rng = Rng::seed(2042);
        let w3 = Tensor::randn(out_opt.n3.dims(), 0.0, 0.5, &mut w_rng).to_device(dev).unwrap();
        let w4 = Tensor::randn(out_opt.n4.dims(), 0.0, 0.5, &mut w_rng).to_device(dev).unwrap();
        let w5 = Tensor::randn(out_opt.n5.dims(), 0.0, 0.5, &mut w_rng).to_device(dev).unwrap();

        let g_opt = mean_weighted_neck_loss_f32(&out_opt, &w3, &w4, &w5).backward().unwrap();
        let g_ref = mean_weighted_neck_loss_f32(&out_ref, &w3, &w4, &w5).backward().unwrap();

        for (tag, a, b) in [
            ("s2", &p_opt.s2, &p_ref.s2),
            ("p3", &p_opt.p3, &p_ref.p3),
            ("p4", &p_opt.p4, &p_ref.p4),
            ("p5", &p_opt.p5, &p_ref.p5),
        ] {
            let ga = g_opt.get(a).unwrap_or_else(|| panic!("gpu_f32 {label}: missing opt grad {tag}"));
            let gb = g_ref.get(b).unwrap_or_else(|| panic!("gpu_f32 {label}: missing ref grad {tag}"));
            assert_eq!(ga.dtype(), DType::F32);
            let vals = ga.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            assert!(vals.iter().all(|v| v.is_finite()), "gpu_f32 {label}: non-finite grad {tag}");
            assert_max_abs(ga, gb, 5e-4, &format!("gpu_f32 {label} input grad {tag}"));
        }

        let opt_params = neck_opt.named_parameters();
        let ref_params = neck_ref.named_parameters();
        for ((n1, t1), (n2, t2)) in opt_params.iter().zip(ref_params.iter()) {
            assert_eq!(n1, n2);
            let g1 = g_opt.get(t1).unwrap_or_else(|| panic!("gpu_f32 {label}: missing opt param grad {n1}"));
            let g2 = g_ref.get(t2).unwrap_or_else(|| panic!("gpu_f32 {label}: missing ref param grad {n2}"));
            assert_eq!(g1.dtype(), DType::F32);
            let vals = g1.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            assert!(vals.iter().all(|v| v.is_finite()), "gpu_f32 {label}: non-finite param grad {n1}");
            assert_max_abs(g1, g2, 5e-4, &format!("gpu_f32 {label} param grad {n1}"));
        }

        if !gpu_supports_f16(dev) {
            continue;
        }

        // 2. GPU F16 AMP (`with_autocast(true)` + `GradScaler(65536.0)`) autograd backward parity.
        let mut amp_opt = OmniNeck::new(&cfg, &mut Rng::seed(2041)).unwrap();
        let mut amp_ref = OmniNeck::new(&cfg, &mut Rng::seed(2041)).unwrap();
        amp_opt.to_device(dev).unwrap();
        amp_ref.to_device(dev).unwrap();

        let p_amp_opt = pyr_to(pyr, dev, DType::F16, true);
        let p_amp_ref = pyr_to(pyr, dev, DType::F16, true);

        let out_amp_opt = with_autocast(true, || amp_opt.forward(&p_amp_opt).unwrap());
        let out_amp_ref = with_autocast(true, || ref_neck_forward(&amp_ref, &p_amp_ref));
        assert_eq!(
            (out_amp_opt.n3.dtype(), out_amp_opt.n4.dtype(), out_amp_opt.n5.dtype()),
            (DType::F16, DType::F16, DType::F16),
            "gpu_amp {label}: neck outputs must stay F16"
        );

        let mut scaler_opt = GradScaler::new();
        let mut scaler_ref = GradScaler::new();
        assert_eq!(scaler_opt.scale(), 65_536.0);

        let loss_amp_opt = mean_weighted_neck_loss_f32(&out_amp_opt, &w3, &w4, &w5)
            .mul_scalar(scaler_opt.scale() as f32)
            .unwrap();
        let loss_amp_ref = mean_weighted_neck_loss_f32(&out_amp_ref, &w3, &w4, &w5)
            .mul_scalar(scaler_ref.scale() as f32)
            .unwrap();

        let g_amp_opt = loss_amp_opt.backward().unwrap();
        let g_amp_ref = loss_amp_ref.backward().unwrap();

        let amp_opt_params = amp_opt.named_parameters();
        let amp_ref_params = amp_ref.named_parameters();
        let mut opt_p_grads: Vec<Tensor> = Vec::with_capacity(amp_opt_params.len());
        let mut ref_p_grads: Vec<Tensor> = Vec::with_capacity(amp_ref_params.len());
        for ((n1, t1), (n2, t2)) in amp_opt_params.iter().zip(amp_ref_params.iter()) {
            assert_eq!(n1, n2);
            let g1 = g_amp_opt.get(t1).unwrap_or_else(|| panic!("gpu_amp {label}: missing opt grad {n1}"));
            let g2 = g_amp_ref.get(t2).unwrap_or_else(|| panic!("gpu_amp {label}: missing ref grad {n2}"));
            assert_eq!(g1.dtype(), DType::F32, "gpu_amp {label}: master param grad {n1} must stay F32");
            assert_eq!(g2.dtype(), DType::F32, "gpu_amp {label}: ref master param grad {n2} must stay F32");
            opt_p_grads.push(g1.clone());
            ref_p_grads.push(g2.clone());
        }
        let opt_p_refs: Vec<&Tensor> = opt_p_grads.iter().collect();
        let ref_p_refs: Vec<&Tensor> = ref_p_grads.iter().collect();
        let opt_finite = unscale_(&opt_p_refs, scaler_opt.inv_scale()).unwrap();
        let ref_finite = unscale_(&ref_p_refs, scaler_ref.inv_scale()).unwrap();
        assert!(opt_finite, "gpu_amp {label}: opt param grads overflowed under GradScaler(65536)");
        assert!(ref_finite, "gpu_amp {label}: ref param grads overflowed under GradScaler(65536)");
        assert_eq!(scaler_opt.update(!opt_finite), ScaleUpdate::Kept);
        assert_eq!(scaler_ref.update(!ref_finite), ScaleUpdate::Kept);

        for (((name, _), g1), g2) in amp_opt_params.iter().zip(opt_p_grads.iter()).zip(ref_p_grads.iter()) {
            let (max_d, mean_d) = max_and_mean_abs_diff(g1, g2);
            assert!(
                max_d < 2e-2 && mean_d < 2e-3,
                "gpu_amp {label} param grad {name}: max_abs={max_d:.4e}, mean_abs={mean_d:.4e}"
            );
            if matches!(
                name.as_str(),
                "p2_proj.conv.weight" | "td4_proj.conv.weight" | "out3_proj.conv.weight"
            ) {
                let vals = g1.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
                assert!(
                    vals.iter().any(|v| v.abs() > 1e-6),
                    "gpu_amp {label}: {name} grad unexpectedly all-zero"
                );
            }
        }

        let inv = scaler_opt.inv_scale();
        for (tag, a, b) in [
            ("s2", &p_amp_opt.s2, &p_amp_ref.s2),
            ("p3", &p_amp_opt.p3, &p_amp_ref.p3),
            ("p4", &p_amp_opt.p4, &p_amp_ref.p4),
            ("p5", &p_amp_opt.p5, &p_amp_ref.p5),
        ] {
            let ga = g_amp_opt
                .get(a)
                .unwrap_or_else(|| panic!("gpu_amp {label}: missing opt input grad {tag}"))
                .to_dtype(DType::F32)
                .unwrap()
                .mul_scalar(inv)
                .unwrap();
            let gb = g_amp_ref
                .get(b)
                .unwrap_or_else(|| panic!("gpu_amp {label}: missing ref input grad {tag}"))
                .to_dtype(DType::F32)
                .unwrap()
                .mul_scalar(inv)
                .unwrap();
            let vals = ga.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            assert!(vals.iter().all(|v| v.is_finite()), "gpu_amp {label}: non-finite input grad {tag}");
            let (max_d, mean_d) = max_and_mean_abs_diff(&ga, &gb);
            assert!(
                max_d < 2e-2 && mean_d < 2e-3,
                "gpu_amp {label} input grad {tag}: max_abs={max_d:.4e}, mean_abs={mean_d:.4e}"
            );
        }
    }
}

#[test]
fn gpu_forward_plans_replays_neck_detect_image() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    let base_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2030);
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };

    for (dt_label, dt) in [("F32", DType::F32), ("F16", DType::F16)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let mut gm = base_model.clone_weights().unwrap();
        if dt != DType::F32 {
            gm.to_dtype(dt).unwrap();
        }
        gm.to_device(dev).unwrap();
        gm.eval();

        // Single-image detection at both 64×64 (p2_proj Conv2x2) and 256×256 (also GPU
        // `conv_gn_silu_up_split`): expect 100% post-record replays (3/3) and zero refusals.
        for sz in [64u32, 256u32] {
            let dm = gm.clone_weights().unwrap();
            dm.eval();
            let img = make_test_image(sz, sz, 7);
            for _ in 0..5 {
                let _ = dm.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
            }
            assert_eq!(
                dm.vision_plan_replays(),
                3,
                "{dt_label} detect_image {sz}x{sz}: expected 3/3 replays, refusal={:?}",
                dm.vision_plan_refusal()
            );
            assert!(dm.vision_plan_refusal().is_none());
        }
    }
}
