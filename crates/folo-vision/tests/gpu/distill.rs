//! Distillation (`docs/MODEL.md` §8.9) on the GPU against the CPU reference: teacher targets, fused-vs-tensor
//! parity & numerical edge cases, and an AMP run with an f16 teacher.

use std::sync::{Arc, Mutex};

use crate::common::gpu::{
    close_scale, f32s, gpu_train_cfg, gpu_with_tc, log_messages, on_dev, stopping_opts, synth_data,
};
use folo_api::RunEvent;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_nn::Module;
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
    (Tensor::randn([b, 4 * R, a], 0.0, 2.0, &mut rng), Tensor::rand_uniform([b, nc, a], -6.0, 3.0, &mut rng))
}

fn term_on(dev: Device, amp: bool, temp: f32) -> (f32, f32, Vec<Vec<f32>>) {
    let a = make_anchors(64, 96, &[8, 16, 32], 0.5).len();
    let ((sb, sc), (tb, tc)) = (raw(1, 2, 5, a), raw(2, 2, 5, a));
    let (z, x) = (on_dev(&sb, dev).requires_grad_(), on_dev(&sc, dev).requires_grad_());
    let _a = amp.then(folo_core::autocast);
    let view = TeacherView::new(&on_dev(&tb, dev), &on_dev(&tc, dev), R, temp).unwrap();
    let t = DistillTargets::new(&view).unwrap();
    let cfg = DistillConfig { temperature: temp, ..DistillConfig::new("t") };
    let out = distill_loss(&z, &x, &t, 3.5, &cfg).unwrap();
    let g = out.total.backward().unwrap();
    (
        out.cls,
        out.dfl,
        vec![f32s(g.get(&x).unwrap()), f32s(g.get(&z).unwrap()), f32s(&t.cls_entropy), f32s(&t.box_weight)],
    )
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

fn fused_or_not(dev: Device, fused: bool, half: bool, cfg: &DistillConfig, seed: u64) -> Term {
    let a = make_anchors(320, 320, &[8, 16, 32], 0.5).len();
    let ((sb, sc), (tb, tc)) = (raw(seed, 4, 80, a), raw(seed + 1, 4, 80, a));
    let conv = |t: &Tensor| if half { t.to_dtype(DType::F16).unwrap() } else { t.clone() };
    term(dev, fused, [&sb, &sc], [&conv(&tb), &conv(&tc)], cfg)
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
    let ok = |v: &[f32; 3]| v[0].is_finite() && v[1].is_finite();
    assert_eq!((ok(&want.0), ok(&got.0)), (finite, finite), "{what}");
    if finite {
        same_term(&got, &want, rel, what);
    } else if check_nan {
        assert!(got.0.iter().all(|v| v.is_nan()), "{what}: fused NaN");
    }
}

#[test]
fn term_and_gradients_match_the_cpu() {
    let (dev, _, _g) = gpu_kd!();
    for temp in [1.0, 2.0] {
        let (c0, d0, g0) = term_on(Device::Cpu, false, temp);
        assert!(c0 > 1e-2 && d0 > 1e-2);
        for amp in [false, true] {
            let (c, d, g) = term_on(dev, amp, temp);
            let what = format!("T {temp} amp {amp}");
            assert!((c - c0).abs() <= 1e-5 * c0 && (d - d0).abs() <= 1e-5 * d0, "{what}");
            for (k, name) in ["cls grad", "box grad", "cls entropy", "box weight"].iter().enumerate() {
                close_scale(&g[k], &g0[k], 1e-6, 1e-4, false, &format!("{what} {name}"));
            }
        }
    }
}

#[test]
fn f16_teacher_outputs_match_the_cpu() {
    let (dev, _, _g) = gpu_kd!();
    let (tb, tc) = raw(3, 1, 3, 126);
    let (hb, hc) = (tb.to_dtype(DType::F16).unwrap(), tc.to_dtype(DType::F16).unwrap());
    let (cpu, gpu) = (
        TeacherView::new(&hb, &hc, R, 1.0).unwrap(),
        TeacherView::new(&on_dev(&hb, dev), &on_dev(&hc, dev), R, 1.0).unwrap(),
    );
    assert_eq!(gpu.cls_prob.dtype(), DType::F32);
    close_scale(&f32s(&gpu.cls_prob), &f32s(&cpu.cls_prob), 1e-6, 1e-4, false, "cls");
    close_scale(&f32s(&gpu.box_prob), &f32s(&cpu.box_prob), 1e-6, 1e-4, false, "box");
}

#[test]
fn fused_term_matches_the_tensor_path() {
    let (dev, _, _g) = gpu_kd!();
    let (_, c) = raw(1, 1, 3, 10);
    let on_gpu = on_dev(&c, dev);
    assert!(fused_supported(&on_gpu, R) && !fused_supported(&on_gpu, 1) && !fused_supported(&c, R));
    assert!(!folo_gpu::distill::supports(1usize << (usize::BITS - 2), 4, 1, 2));
    for (temp, half) in [(4.0, false), (1.0, false), (4.0, true), (1.0, true)] {
        let cfg = DistillConfig { temperature: temp, ..DistillConfig::new("t") };
        let fused = fused_or_not(dev, true, half, &cfg, 11);
        for (dev0, name) in [(dev, "gpu"), (Device::Cpu, "cpu")] {
            let want = fused_or_not(dev0, false, half, &cfg, 11);
            assert!(want.0[0] > 1e-2 && want.0[1] > 1e-2);
            same_term(&fused, &want, 1e-5, &format!("T {temp} f16 {half} vs {name}"));
        }
    }
}

#[test]
fn fused_term_keeps_precision_at_large_teacher_logits() {
    let (dev, _, _g) = gpu_kd!();
    let (b, nc, a) = (2, 3, 300);
    let ((sb, sc), (_, tc)) = (raw(31, b, nc, a), raw(32, b, nc, a));
    for (offset, dt, temp) in [
        (2048.0, DType::F16, 1.0),
        (2048.0, DType::F16, 4.0),
        (16_777_216.0, DType::F32, 1.0),
        (16_777_216.0, DType::F32, 3.0),
    ] {
        let pat = |off: f32| {
            let tb: Vec<f32> = (0..b * 4 * R * a).map(|i| off - ((i / a + i) % 3) as f32).collect();
            Tensor::from_vec(tb, [b, 4 * R, a]).unwrap().to_dtype(dt).unwrap()
        };
        let (tc, cfg) =
            (tc.to_dtype(dt).unwrap(), DistillConfig { temperature: temp, ..DistillConfig::new("t") });
        let what = format!("off {offset} {dt} T {temp}");
        let got = term(dev, true, [&sb, &sc], [&pat(offset), &tc], &cfg);
        same_term(&got, &term(Device::Cpu, false, [&sb, &sc], [&pat(0.0), &tc], &cfg), 1e-5, &what);
        if temp == 1.0 {
            same_term(&got, &term(Device::Cpu, false, [&sb, &sc], [&pat(offset), &tc], &cfg), 1e-5, &what);
        }
    }
}

#[test]
fn fused_term_is_non_finite_exactly_when_the_tensor_path_is() {
    let (dev, _, _g) = gpu_kd!();
    let (cfg, (b, nc, a)) = (DistillConfig::new("t"), (2, 3, 200));
    let ((sb, sc), (tb, tc)) = (raw(21, b, nc, a), raw(22, b, nc, a));
    let side0: Vec<usize> = (0..R).map(|r| r * a + 17).collect();
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let cases = [
        (0, vec![17], nan, false),
        (0, vec![17], inf, false),
        (0, vec![17], -inf, false),
        (1, vec![17], nan, false),
        (1, vec![17], inf, false),
        (1, vec![17], -inf, false),
        (2, vec![17], nan, false),
        (2, vec![17], inf, false),
        (2, vec![17], -inf, true),
        (2, side0, -inf, false),
        (3, vec![17], nan, false),
        (3, vec![17], inf, true),
        (3, vec![17], -inf, true),
    ];
    let base = [&sb, &sc, &tb, &tc];
    for half in [false, true] {
        for (which, at, val, finite) in &cases {
            let mut v = base.map(f32s);
            at.iter().for_each(|&i| v[*which][i] = *val);
            let t: Vec<_> =
                v.into_iter().zip(base).map(|(v, t)| Tensor::from_vec(v, t.dims()).unwrap()).collect();
            let conv = |t: &Tensor| if half { t.to_dtype(DType::F16).unwrap() } else { t.clone() };
            let (t0, t1) = (conv(&t[2]), conv(&t[3]));
            check_finite_pair(
                dev,
                [&t[0], &t[1]],
                [&t0, &t1],
                &cfg,
                (*finite, 1e-5, true),
                &format!("in {which} = {val} f16 {half}"),
            );
        }
    }
}

#[test]
fn fused_term_follows_the_tensor_path_at_the_edge_of_f32() {
    let (dev, _, _g) = gpu_kd!();
    let (b, nc, a) = (1, 3, 64);
    let ((sb, sc), (tb, tc)) = (raw(61, b, nc, a), raw(62, b, nc, a));
    type Edits = Vec<(usize, f32)>;
    let s0 = |f: &dyn Fn(usize) -> f32| -> Edits { (0..R).map(|r| (r * a + 5, f(r))).collect() };
    let all_s = |f: &dyn Fn(usize) -> f32| -> Edits { (0..4 * R).map(|j| (j * a + 5, f(j % R))).collect() };
    let cases: Vec<(f32, f32, Edits, Edits, Edits, bool, f32)> = vec![
        (0.5, 1.5, vec![], s0(&|_| 2e38), vec![], false, 1e-5),
        (4.0, 1.5, vec![], s0(&|_| -3.2e38), vec![], true, 1e-5),
        (4.0, 1.5, vec![], s0(&|r| if r == 0 { 0.0 } else { -3.2e38 }), vec![], true, 1e-5),
        (0.5, 1.5, vec![], s0(&|r| if r == 0 { 0.0 } else { -2e38 }), vec![], true, 1e-5),
        (4.0, 1.5, vec![(5, 2e38), (a + 5, -2e38)], vec![(5, 0.0), (a + 5, -160.0)], vec![], true, 1e-5),
        (
            1.0,
            1.5,
            vec![(5, 2e38), (a + 5, -2e38)],
            vec![(5, 0.0), (a + 5, f32::NEG_INFINITY)],
            vec![],
            false,
            1e-5,
        ),
        (1.0, 1.5, vec![(5, 2e38), (a + 5, -2e38)], vec![(5, 0.0), (a + 5, 0.0)], vec![], false, 1e-5),
        (
            1.0,
            1.5,
            all_s(&|r| if r == 0 { 0.0 } else { -2e38 }),
            all_s(&|r| if r == 0 { -200.0 } else { 0.0 }),
            (0..nc).map(|c| (c * a + 5, -50.0)).collect(),
            true,
            1e-5,
        ),
        (8e37, 1.2e-38, vec![], vec![(5, 2e38), (a + 5, -2e38)], vec![], true, 1e-3),
    ];
    for (temp, dfl_gain, s_e, t_e, c_e, finite, rel) in cases {
        let edit = |t: &Tensor, e: &Edits| {
            let mut v = f32s(t);
            e.iter().for_each(|&(i, x)| v[i] = x);
            Tensor::from_vec(v, t.dims()).unwrap()
        };
        let (sb, tb, tc) = (edit(&sb, &s_e), edit(&tb, &t_e), edit(&tc, &c_e));
        let cfg = DistillConfig { temperature: temp, dfl_gain, ..DistillConfig::new("t") };
        check_finite_pair(dev, [&sb, &sc], [&tb, &tc], &cfg, (finite, rel, false), &format!("T {temp}"));
    }
}

#[test]
fn fused_backward_scales_do_not_overflow_before_dividing() {
    let (dev, _, _g) = gpu_kd!();
    let (b, nc, a) = (4, 1, 8);
    let ((sb, sc), (tb, tc)) = (raw(71, b, nc, a), raw(72, b, nc, a));
    let (zeros, ones) = (Tensor::zeros([b, nc, a]), Tensor::full([b, nc, a], 1.0));
    let near = sb.add(&tb.mul_scalar(0.25).unwrap()).unwrap();
    for (what, cfg, s, t) in [
        (
            "cls 1e38",
            DistillConfig { cls_gain: 1e38, ..DistillConfig::new("t") },
            [&sb, &zeros],
            [&tb, &ones],
        ),
        (
            "dfl 1e38",
            DistillConfig { dfl_gain: 1e38, temperature: 1.0, ..DistillConfig::new("t") },
            [&sb, &sc],
            [&near, &tc],
        ),
    ] {
        let (want, got) = (term(dev, false, s, t, &cfg), term(dev, true, s, t, &cfg));
        assert!(want.0.iter().all(|v| v.is_finite()) && !want.1.is_empty());
        same_term(&got, &want, 1e-5, what);
    }
}

#[test]
fn fused_backward_takes_an_f16_seed_and_refuses_a_modified_teacher() {
    let (dev, _, _g) = gpu_kd!();
    let cfg = DistillConfig::new("t");
    let ((sb, sc), (tb, tc)) = (raw(41, 2, 3, 200), raw(42, 2, 3, 200));
    let (z, x) = (on_dev(&sb, dev).detach().requires_grad_(), on_dev(&sc, dev).detach().requires_grad_());
    let (tb, tc) = (on_dev(&tb, dev), on_dev(&tc, dev));
    let out = distill_loss_fused(&z, &x, &tb, &tc, 7.5, &cfg).unwrap();
    let seed = |dt| Tensor::full_with([0usize; 0], -2.5, dt, dev).unwrap();
    let (g1, g32, g16) = (
        out.total.backward().unwrap(),
        out.total.backward_with(&seed(DType::F32)).unwrap(),
        out.total.backward_with(&seed(DType::F16)).unwrap(),
    );
    for v in [&x, &z] {
        let want: Vec<f32> = f32s(g1.get(v).unwrap()).iter().map(|g| -2.5 * g).collect();
        close_scale(&f32s(g32.get(v).unwrap()), &want, 0.0, 1e-6, true, "f32 seed");
        close_scale(&f32s(g16.get(v).unwrap()), &want, 0.0, 1e-6, true, "f16 seed");
    }
    tc.copy_from(&tc.add_scalar(1.0).unwrap()).unwrap();
    assert!(out.total.backward().is_err());
    let out = distill_loss_fused(&z, &x, &tb, &tc, 7.5, &cfg).unwrap();
    tb.copy_from(&tb.add_scalar(1.0).unwrap()).unwrap();
    assert!(out.total.backward().is_err());
}

#[test]
fn fused_term_takes_more_rows_than_one_dispatch_dimension() {
    let (dev, _, _g) = gpu_kd!();
    let cfg = DistillConfig::new("t");
    let ((sb, sc), (tb, tc)) = (raw(51, 256, 256, 84), raw(52, 256, 256, 84));
    assert!(fused_supported(&on_dev(&sc, dev), R));
    same_term(
        &term(dev, true, [&sb, &sc], [&tb, &tc], &cfg),
        &term(dev, false, [&sb, &sc], [&tb, &tc], &cfg),
        1e-5,
        "256x256",
    );
}

#[test]
fn fused_term_rejects_bad_inputs() {
    let (dev, _, _g) = gpu_kd!();
    let cfg = DistillConfig::new("t");
    let ((sb, sc), (tb, tc)) = (raw(21, 2, 3, 200), raw(22, 2, 3, 200));
    let (gsb, gsc, gtb, gtc) = (on_dev(&sb, dev), on_dev(&sc, dev), on_dev(&tb, dev), on_dev(&tc, dev));
    let half = |t: &Tensor| on_dev(&t.to_dtype(DType::F16).unwrap(), dev);
    let gtb2 = on_dev(&raw(22, 2, 3, 199).0, dev);
    assert!(distill_loss_fused(&gsb, &gsc, &gtb, &gtc, 2.0, &cfg).unwrap().is_finite());
    assert!(distill_loss_fused(&gsb, &gsc, &gtb2, &gtc, 2.0, &cfg).is_err());
    assert!(distill_loss_fused(&sb, &sc, &tb, &tc, 2.0, &cfg).is_err());
    assert!(distill_loss_fused(&gsb, &gsc, &half(&tb), &gtc, 2.0, &cfg).is_err());
    assert!(distill_loss_fused(&gsb, &half(&sc), &gtb, &gtc, 2.0, &cfg).is_err());
    assert!(distill_loss_fused(&gsb, &gsc, &half(&tb), &half(&tc), 2.0, &cfg).is_ok());
    let s = folo_gpu::distill::KdSettings {
        reg_max: usize::MAX,
        cls_gain: 0.5,
        dfl_gain: 0.5,
        temperature: 2.0,
        normaliser: 1.0,
        bckd_gamma: 0.0,
    };
    assert!(folo_gpu::distill::distill_loss(&gsb, &gsc, &gtb, &gtc, &s).is_err());
}

#[test]
fn amp_run_with_an_f16_teacher() {
    let (_, tc, _g) = gpu_kd!();
    if !tc {
        return eprintln!("note: skipping mixed-precision run: no tensor cores");
    }
    let dir = TestDir::new("gpu-distill");
    let mut m =
        folo_vision::FoloModel::with_rng(folo_nn::io::ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(7))
            .unwrap();
    m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    let teacher = dir.join("teacher.folo");
    m.save(&teacher).unwrap();
    let cfg = TrainConfig {
        distill: Some(DistillConfig::new(teacher.to_string_lossy())),
        ..gpu_train_cfg(1, 4, 4, true)
    };
    let log: Arc<Mutex<Vec<RunEvent>>> = Arc::default();
    let mut t =
        Trainer::new(cfg, synth_data(20, 4, 128, 5, 3), stopping_opts(None, Some(Arc::clone(&log)))).unwrap();
    assert!(t.run().unwrap().epochs.iter().all(|e| e.train_loss.total.is_finite()));
    let logs = log_messages(&log);
    assert!(logs.iter().any(|l| l.contains("distilling from") && l.contains("f16")), "{logs:?}");
    assert!(
        logs.iter().any(|l| l.contains("distillation cls")) && !logs.iter().any(|l| l.contains("non-finite")),
        "{logs:?}"
    );
    assert!(
        t.model()
            .named_tensors()
            .iter()
            .filter_map(|n| n.tensor.to_vec::<f32>().ok())
            .flatten()
            .all(|v| v.is_finite())
    );
}
