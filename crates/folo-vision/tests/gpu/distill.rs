//! Distillation (`docs/MODEL.md` §8.9) on the GPU against the CPU reference: teacher targets, fused-vs-tensor
//! parity & numerical edge cases, and an AMP run with an f16 teacher.

use std::sync::{Arc, Mutex};

use crate::common::gpu::{
    close_scale, f32s, gpu_train_cfg, gpu_with_tc, log_messages, on_dev, stopping_opts, synth_data,
};
use folo_api::RunEvent;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_test_support::TestDir;
use folo_vision::decode::make_anchors;
use folo_vision::loss::distill::{distill_loss_fused, fused_supported};
use folo_vision::loss::{DistillConfig, DistillTargets, TeacherView, distill_loss};
use folo_vision::{TrainConfig, Trainer};

const R: usize = 16;
const UPSTREAM: f32 = 0.37;
type Term = ([f32; 3], Vec<f32>, Vec<f32>);

macro_rules! gpu_kd {
    () => {
        match gpu_with_tc(false) {
            Some((d, ctx, g)) => {
                let tc = ctx.caps().coop_f16;
                if tc {
                    ctx.set_tensor_cores(true);
                }
                (d, tc, g)
            }
            None => return,
        }
    };
}

fn raw(seed: u64, b: usize, nc: usize, a: usize) -> (Tensor, Tensor) {
    let mut rng = Rng::seed(seed);
    (Tensor::randn([b, 4 * R, a], 0., 2., &mut rng), Tensor::rand_uniform([b, nc, a], -6., 3., &mut rng))
}

fn term(dev: Device, fused: bool, s: [&Tensor; 2], t: [&Tensor; 2], cfg: &DistillConfig) -> Term {
    let (z, x) = (on_dev(s[0], dev).detach().requires_grad_(), on_dev(s[1], dev).detach().requires_grad_());
    let (tb, tc) = (on_dev(t[0], dev), on_dev(t[1], dev));
    let out = if fused {
        distill_loss_fused(&z, &x, &tb, &tc, 7.5, cfg).unwrap()
    } else {
        let view = TeacherView::new(&tb, &tc, R, cfg.temperature).unwrap();
        distill_loss(&z, &x, &DistillTargets::new(&view).unwrap(), 7.5, cfg).unwrap()
    };
    let v = [out.cls, out.dfl, f32s(&out.total)[0]];
    if !out.is_finite() {
        return (v, vec![], vec![]);
    }
    let g = out.total.mul_scalar(UPSTREAM).unwrap().backward().unwrap();
    (v, f32s(g.get(&x).unwrap()), f32s(g.get(&z).unwrap()))
}

#[track_caller]
fn same_term((v, gx, gz): &Term, (v0, gx0, gz0): &Term, rel: f32, what: &str) {
    (0..3).for_each(|k| assert!((v[k] - v0[k]).abs() <= rel * v0[k].abs(), "{what}: {v:?} vs {v0:?}"));
    close_scale(gx, gx0, 0.0, rel, true, &format!("{what}: cls"));
    close_scale(gz, gz0, 0.0, rel, true, &format!("{what}: box"));
}

#[track_caller]
fn check_finite_pair(
    dev: Device,
    s: [&Tensor; 2],
    t: [&Tensor; 2],
    cfg: &DistillConfig,
    (finite, rel, check_nan): (bool, f32, bool),
    what: &str,
) {
    let (want, got) = (term(dev, false, s, t, cfg), term(dev, true, s, t, cfg));
    assert_eq!(
        (want.0[0].is_finite() && want.0[1].is_finite(), got.0[0].is_finite() && got.0[1].is_finite()),
        (finite, finite),
        "{what}"
    );
    if finite {
        same_term(&got, &want, rel, what);
    } else if check_nan {
        assert!(got.0.iter().all(|v| v.is_nan()), "{what}");
    }
}

#[test]
fn gpu_distill_tensor_and_fused_parity_f16_large_logits_and_dispatch() {
    let (dev, _, _g) = gpu_kd!();

    // 1. Tensor path CPU vs GPU (f32 + AMP + f16 teacher)
    let a = make_anchors(64, 96, &[8, 16, 32], 0.5).len();
    let ((sb, sc), (tb, tc)) = (raw(1, 2, 5, a), raw(2, 2, 5, a));
    let run_t = |d: Device, amp: bool, temp: f32| {
        let (z, x) = (on_dev(&sb, d).detach().requires_grad_(), on_dev(&sc, d).detach().requires_grad_());
        let _a = amp.then(folo_core::autocast);
        let t = DistillTargets::new(&TeacherView::new(&on_dev(&tb, d), &on_dev(&tc, d), R, temp).unwrap())
            .unwrap();
        let out =
            distill_loss(&z, &x, &t, 3.5, &DistillConfig { temperature: temp, ..DistillConfig::new("t") })
                .unwrap();
        let g = out.total.backward().unwrap();
        (
            out.cls,
            out.dfl,
            [f32s(g.get(&x).unwrap()), f32s(g.get(&z).unwrap()), f32s(&t.cls_entropy), f32s(&t.box_weight)],
        )
    };
    for temp in [1.0, 2.0] {
        let (c0, d0, g0) = run_t(Device::Cpu, false, temp);
        for amp in [false, true] {
            let (c, d, g) = run_t(dev, amp, temp);
            assert!((c - c0).abs() <= 1e-5 * c0 && (d - d0).abs() <= 1e-5 * d0);
            (0..4).for_each(|k| close_scale(&g[k], &g0[k], 1e-6, 1e-4, false, "kd tensor"));
        }
    }
    let (hb, hc) = (tb.to_dtype(DType::F16).unwrap(), tc.to_dtype(DType::F16).unwrap());
    let (vc, vg) = (
        TeacherView::new(&hb, &hc, R, 1.0).unwrap(),
        TeacherView::new(&on_dev(&hb, dev), &on_dev(&hc, dev), R, 1.0).unwrap(),
    );
    assert_eq!(vg.cls_prob.dtype(), DType::F32);
    close_scale(&f32s(&vg.cls_prob), &f32s(&vc.cls_prob), 1e-6, 1e-4, false, "f16 teacher cls");

    // 2. Fused path parity (f32 + f16 teacher, T=1/4, large logit offsets, >65535 dispatch rows)
    assert!(
        fused_supported(&on_dev(&sc, dev), R)
            && !fused_supported(&on_dev(&sc, dev), 1)
            && !fused_supported(&sc, R)
    );
    assert!(!folo_gpu::distill::supports(1usize << (usize::BITS - 2), 4, 1, 2));
    let a320 = make_anchors(320, 320, &[8, 16, 32], 0.5).len();
    let ((sb3, sc3), (tb3, tc3)) = (raw(11, 4, 80, a320), raw(12, 4, 80, a320));
    for (temp, half) in [(4.0, false), (1.0, false), (4.0, true), (1.0, true)] {
        let cfg = DistillConfig { temperature: temp, ..DistillConfig::new("t") };
        let conv = |t: &Tensor| if half { t.to_dtype(DType::F16).unwrap() } else { t.clone() };
        let (tb_h, tc_h) = (conv(&tb3), conv(&tc3));
        let fused = term(dev, true, [&sb3, &sc3], [&tb_h, &tc_h], &cfg);
        same_term(&fused, &term(dev, false, [&sb3, &sc3], [&tb_h, &tc_h], &cfg), 1e-5, "fused vs gpu");
        same_term(
            &fused,
            &term(Device::Cpu, false, [&sb3, &sc3], [&tb_h, &tc_h], &cfg),
            1e-5,
            "fused vs cpu",
        );
    }

    let (b, nc, al) = (2, 3, 300);
    let ((sbl, scl), (_, tcl)) = (raw(31, b, nc, al), raw(32, b, nc, al));
    for (off, dt, temp) in [(2048.0, DType::F16, 4.0), (16_777_216.0, DType::F32, 3.0)] {
        let pat = |o: f32| {
            Tensor::from_vec(
                (0..b * 4 * R * al).map(|i| o - ((i / al + i) % 3) as f32).collect(),
                [b, 4 * R, al],
            )
            .unwrap()
            .to_dtype(dt)
            .unwrap()
        };
        let (tcd, cfg) =
            (tcl.to_dtype(dt).unwrap(), DistillConfig { temperature: temp, ..DistillConfig::new("t") });
        same_term(
            &term(dev, true, [&sbl, &scl], [&pat(off), &tcd], &cfg),
            &term(Device::Cpu, false, [&sbl, &scl], [&pat(0.0), &tcd], &cfg),
            1e-5,
            "large offset",
        );
    }

    let ((sbw, scw), (tbw, tcw)) = (raw(51, 256, 256, 84), raw(52, 256, 256, 84));
    same_term(
        &term(dev, true, [&sbw, &scw], [&tbw, &tcw], &DistillConfig::new("t")),
        &term(dev, false, [&sbw, &scw], [&tbw, &tcw], &DistillConfig::new("t")),
        1e-5,
        "256x256",
    );
}

#[test]
fn gpu_distill_edge_cases_f16_seed_validation_and_amp_teacher_run() {
    let (dev, tc, _g) = gpu_kd!();
    let cfg = DistillConfig::new("t");

    // 1. Non-finite propagation parity
    let ((sb, sc), (tb, tc_t)) = (raw(21, 2, 3, 200), raw(22, 2, 3, 200));
    let side0: Vec<usize> = (0..R).map(|r| r * 200 + 17).collect();
    let base = [&sb, &sc, &tb, &tc_t];
    for half in if tc { &[false, true][..] } else { &[false][..] } {
        for (which, at, val, finite) in [
            (0, vec![17], f32::NAN, false),
            (0, vec![17], f32::INFINITY, false),
            (1, vec![17], f32::NAN, false),
            (2, vec![17], f32::NEG_INFINITY, true),
            (2, side0.clone(), f32::NEG_INFINITY, false),
            (3, vec![17], f32::INFINITY, true),
            (3, vec![17], f32::NAN, false),
        ] {
            let mut v = base.map(f32s);
            at.iter().for_each(|&i| v[which][i] = val);
            let t: Vec<_> = v
                .into_iter()
                .zip(base)
                .enumerate()
                .map(|(idx, (v, t))| {
                    let ten = Tensor::from_vec(v, t.dims()).unwrap();
                    if *half && idx >= 2 { ten.to_dtype(DType::F16).unwrap() } else { ten }
                })
                .collect();
            check_finite_pair(dev, [&t[0], &t[1]], [&t[2], &t[3]], &cfg, (finite, 1e-5, true), "nonfinite");
        }
    }

    // 2. f32 extremes & gain overflow scaling
    let ((sbe, sce), (tbe, tce)) = (raw(61, 1, 3, 64), raw(62, 1, 3, 64));
    let s0 = |f: &dyn Fn(usize) -> f32| -> Vec<(usize, f32)> { (0..R).map(|r| (r * 64 + 5, f(r))).collect() };
    for (temp, gain, se, te, finite, rel) in [
        (0.5, 1.5, vec![], s0(&|_| 2e38), false, 1e-5),
        (4.0, 1.5, vec![], s0(&|_| -3.2e38), true, 1e-5),
        (4.0, 1.5, vec![(5, 2e38), (69, -2e38)], vec![(5, 0.0), (69, -160.0)], true, 1e-5),
        (1.0, 1.5, vec![(5, 2e38), (69, -2e38)], vec![(5, 0.0), (69, 0.0)], false, 1e-5),
        (8e37, 1.2e-38, vec![], vec![(5, 2e38), (69, -2e38)], true, 1e-3),
    ] {
        let edit = |t: &Tensor, e: &[(usize, f32)]| {
            let mut v = f32s(t);
            e.iter().for_each(|&(i, x)| v[i] = x);
            Tensor::from_vec(v, t.dims()).unwrap()
        };
        check_finite_pair(
            dev,
            [&edit(&sbe, &se), &sce],
            [&edit(&tbe, &te), &tce],
            &DistillConfig { temperature: temp, dfl_gain: gain, ..DistillConfig::new("t") },
            (finite, rel, false),
            "f32 edge",
        );
    }
    let ((sb4, sc4), (tb4, tc4)) = (raw(71, 4, 1, 8), raw(72, 4, 1, 8));
    let near = sb4.add(&tb4.mul_scalar(0.25).unwrap()).unwrap();
    for (c, s, t) in [
        (
            DistillConfig { cls_gain: 1e38, ..DistillConfig::new("t") },
            [&sb4, &Tensor::zeros([4, 1, 8])],
            [&tb4, &Tensor::full([4, 1, 8], 1.0)],
        ),
        (
            DistillConfig { dfl_gain: 1e38, temperature: 1.0, ..DistillConfig::new("t") },
            [&sb4, &sc4],
            [&near, &tc4],
        ),
    ] {
        same_term(&term(dev, true, s, t, &c), &term(dev, false, s, t, &c), 1e-5, "1e38 scale");
    }

    // 3. f32 & f16 backward seed (cls + box) + modified teacher (cls + box) refusal + bad inputs
    let (z, x, gtb, gtc) = (
        on_dev(&sb, dev).requires_grad_(),
        on_dev(&sc, dev).requires_grad_(),
        on_dev(&tb, dev),
        on_dev(&tc_t, dev),
    );
    let out = distill_loss_fused(&z, &x, &gtb, &gtc, 7.5, &cfg).unwrap();
    let g1 = out.total.backward().unwrap();
    let want_x: Vec<f32> = f32s(g1.get(&x).unwrap()).iter().map(|g| -2.5 * g).collect();
    let want_z: Vec<f32> = f32s(g1.get(&z).unwrap()).iter().map(|g| -2.5 * g).collect();
    for dt in [DType::F32, DType::F16] {
        let gs = out.total.backward_with(&Tensor::full_with([0usize; 0], -2.5, dt, dev).unwrap()).unwrap();
        close_scale(&f32s(gs.get(&x).unwrap()), &want_x, 0.0, 1e-6, true, "seed cls");
        close_scale(&f32s(gs.get(&z).unwrap()), &want_z, 0.0, 1e-6, true, "seed box");
    }
    gtc.copy_from(&gtc.add_scalar(1.0).unwrap()).unwrap();
    assert!(out.total.backward().is_err());
    let out_tb = distill_loss_fused(&z, &x, &gtb, &on_dev(&tc_t, dev), 7.5, &cfg).unwrap();
    gtb.copy_from(&gtb.add_scalar(1.0).unwrap()).unwrap();
    assert!(out_tb.total.backward().is_err());
    assert!(distill_loss_fused(&sb, &sc, &tb, &tc_t, 2.0, &cfg).is_err());
    assert!(
        distill_loss_fused(
            &z.detach(),
            &x.detach(),
            &on_dev(&tb.to_dtype(DType::F16).unwrap(), dev),
            &gtc,
            2.0,
            &cfg
        )
        .is_err()
    );

    // 4. AMP training run with f16 teacher
    if !tc {
        return;
    }
    let dir = TestDir::new("gpu-distill");
    let mut m =
        folo_vision::FoloModel::with_rng(folo_nn::io::ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(7))
            .unwrap();
    m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    let teacher = dir.join("teacher.folo");
    m.save(&teacher).unwrap();
    let log: Arc<Mutex<Vec<RunEvent>>> = Arc::default();
    let mut t = Trainer::new(
        TrainConfig {
            distill: Some(DistillConfig::new(teacher.to_string_lossy())),
            ..gpu_train_cfg(1, 4, 4, true)
        },
        synth_data(20, 4, 128, 5, 3),
        stopping_opts(None, Some(Arc::clone(&log))),
    )
    .unwrap();
    assert!(t.run().unwrap().epochs.iter().all(|e| e.train_loss.total.is_finite()));
    let logs = log_messages(&log);
    assert!(
        logs.iter().any(|l| l.contains("distilling from") && l.contains("f16"))
            && logs.iter().any(|l| l.contains("distillation cls"))
            && !logs.iter().any(|l| l.contains("non-finite"))
    );
}
