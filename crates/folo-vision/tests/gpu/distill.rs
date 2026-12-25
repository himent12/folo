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

#[test]
fn gpu_dual_scale_vfm_p4_p5_f32_and_amp_v1_v2_parity() {
    use folo_data::{Dataset, ImageFormat, Split};
    use folo_nn::Module;
    use folo_vision::loss::{DistillAdapters, vfm_p4_cosine_loss, vfm_p5_cosine_loss};

    let (dev, tc, _g) = gpu_kd!();

    // 1. CPU vs GPU F32 numerical parity for projected P4 and P5 cosine losses + adapter/input grads.
    let mut rng = Rng::seed(901);
    let (b, c4, c5, cv) = (2, 12, 16, 8);
    let p4_cpu = Tensor::randn([b, c4, 4, 4], 0.0, 1.0, &mut rng);
    let p5_cpu = Tensor::randn([b, c5, 2, 2], 0.0, 1.0, &mut rng);
    let t4_cpu = Tensor::randn([b, cv, 4, 4], 0.0, 1.0, &mut rng);
    let t5_cpu = Tensor::randn([b, cv, 2, 2], 0.0, 1.0, &mut rng);
    let m4_cpu =
        Tensor::from_vec((0..b * 16).map(|i| if i % 5 == 0 { 0.0 } else { 1.0 }).collect(), [b, 1, 4, 4])
            .unwrap();
    let m5_cpu =
        Tensor::from_vec((0..b * 4).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect(), [b, 1, 2, 2])
            .unwrap();

    let ad_cpu = DistillAdapters::from_seed_with_vfm_scales(None, None, Some((c5, cv)), Some((c4, cv)), 902)
        .unwrap()
        .unwrap();
    let mut ad_gpu =
        DistillAdapters::from_seed_with_vfm_scales(None, None, Some((c5, cv)), Some((c4, cv)), 902)
            .unwrap()
            .unwrap();
    ad_gpu.to_device(dev).unwrap();

    let (p4c, p5c) = (p4_cpu.detach().requires_grad_(), p5_cpu.detach().requires_grad_());
    let l_cpu = vfm_p5_cosine_loss(&p5c, ad_cpu.vfm_p5.as_ref().unwrap(), &t5_cpu, &m5_cpu, 1.0)
        .unwrap()
        .add(&vfm_p4_cosine_loss(&p4c, ad_cpu.vfm_p4.as_ref().unwrap(), &t4_cpu, &m4_cpu, 0.5).unwrap())
        .unwrap();
    let v_cpu = l_cpu.item::<f32>().unwrap();
    let g_cpu = l_cpu.backward().unwrap();

    let (p4g, p5g) =
        (on_dev(&p4_cpu, dev).detach().requires_grad_(), on_dev(&p5_cpu, dev).detach().requires_grad_());
    let l_gpu = vfm_p5_cosine_loss(
        &p5g,
        ad_gpu.vfm_p5.as_ref().unwrap(),
        &on_dev(&t5_cpu, dev),
        &on_dev(&m5_cpu, dev),
        1.0,
    )
    .unwrap()
    .add(
        &vfm_p4_cosine_loss(
            &p4g,
            ad_gpu.vfm_p4.as_ref().unwrap(),
            &on_dev(&t4_cpu, dev),
            &on_dev(&m4_cpu, dev),
            0.5,
        )
        .unwrap(),
    )
    .unwrap();
    let v_gpu = l_gpu.item::<f32>().unwrap();
    let g_gpu = l_gpu.backward().unwrap();
    assert!((v_gpu - v_cpu).abs() < 1e-4, "dual VFM GPU value mismatch: {v_gpu} vs {v_cpu}");
    close_scale(
        &f32s(g_gpu.get(&p4g).unwrap()),
        &f32s(g_cpu.get(&p4c).unwrap()),
        1e-4,
        1e-3,
        false,
        "p4 grad",
    );
    close_scale(
        &f32s(g_gpu.get(&p5g).unwrap()),
        &f32s(g_cpu.get(&p5c).unwrap()),
        1e-4,
        1e-3,
        false,
        "p5 grad",
    );
    close_scale(
        &f32s(g_gpu.get(&ad_gpu.vfm_p4.as_ref().unwrap().weight).unwrap()),
        &f32s(g_cpu.get(&ad_cpu.vfm_p4.as_ref().unwrap().weight).unwrap()),
        1e-4,
        1e-3,
        false,
        "vfm_p4 weight grad",
    );

    // 2. End-to-end GPU training for both `folo-n` (v1) and `folo2-n` (v2) in F32 and AMP (when TC available).
    let dir = TestDir::new("gpu-vfm-p4-p5");
    let ds_dir = dir.join("ds");
    folo_data::synthetic::write_yolo(
        &crate::common::shapes_cfg(4, 2, 128, 51, &["circle", "square"]),
        &ds_dir,
        ImageFormat::Png,
    )
    .unwrap();
    let loaded = folo_data::open(&ds_dir).unwrap();
    let train_split = Arc::new(loaded.split(Split::Train).clone());
    let val_split = Arc::new(loaded.split(Split::Val).clone());
    let data = folo_vision::TrainData {
        train: train_split.clone(),
        val: val_split,
        classes: loaded.classes.clone(),
    };

    let vfm_dir = dir.join("vfm");
    std::fs::create_dir_all(&vfm_dir).unwrap();
    let files: Vec<String> = (0..train_split.len())
        .map(|i| train_split.image_path(i).unwrap().file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let (gh, gw, ch) = (4usize, 4usize, 16usize);
    let rec_bytes = 4 + gh * gw * ch;
    let scale = 1.0f32 / 64.0;
    let mut bin = Vec::with_capacity(files.len() * rec_bytes);
    for (slot, _) in files.iter().enumerate() {
        bin.extend_from_slice(&scale.to_le_bytes());
        for i in 0..gh * gw * ch {
            let v = (((slot + 1) * 11 + i * 17) % 101) as f32 / 100.0 - 0.5;
            bin.push(((v / scale).round().clamp(-127.0, 127.0) as i8) as u8);
        }
    }
    let meta = serde_json::json!({
        "version": 1, "model": "dinov2-test", "license": "Apache-2.0",
        "grid_h": gh, "grid_w": gw, "channels": ch, "dtype": "i8", "layout": "hwc",
        "count": files.len(), "record_bytes": rec_bytes, "files": files,
    });
    std::fs::write(vfm_dir.join("meta.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    std::fs::write(vfm_dir.join("features.bin"), bin).unwrap();
    let vfm_spec = vfm_dir.to_string_lossy().into_owned();

    let modes: &[bool] = if tc { &[false, true] } else { &[false] };
    for &amp in modes {
        let epochs = if amp { 4 } else { 1 };
        for arch in ["folo-n", "folo2-n"] {
            let log: Arc<Mutex<Vec<RunEvent>>> = Arc::default();
            let cfg = TrainConfig {
                arch: arch.into(),
                imgsz: 128,
                distill: Some(DistillConfig::new_vfm_dual(vfm_spec.clone(), 1.0, 0.5)),
                ..gpu_train_cfg(epochs, 2, 2, amp)
            };
            let mut t = Trainer::new(cfg, data.clone(), stopping_opts(None, Some(Arc::clone(&log)))).unwrap();
            let before_p4 = f32s(&t.distill_adapters().unwrap().vfm_p4.as_ref().unwrap().weight);
            let before_p5 = f32s(&t.distill_adapters().unwrap().vfm_p5.as_ref().unwrap().weight);
            let summary = t.run().unwrap();
            assert!(summary.epochs.iter().all(|e| e.train_loss.total.is_finite()), "{arch} amp={amp}");
            let logs = log_messages(&log);
            assert!(
                logs.iter().any(|l| l.starts_with("epoch 1: distillation vfm ") && l.contains(" vfm_p4 ")),
                "{arch} amp={amp}: {logs:?}"
            );
            assert!(!logs.iter().any(|l| l.contains("non-finite")), "{arch} amp={amp}: {logs:?}");
            assert_ne!(
                f32s(&t.distill_adapters().unwrap().vfm_p4.as_ref().unwrap().weight),
                before_p4,
                "{arch} amp={amp}: vfm_p4 adapter must update on GPU; logs={logs:?}"
            );
            assert_ne!(
                f32s(&t.distill_adapters().unwrap().vfm_p5.as_ref().unwrap().weight),
                before_p5,
                "{arch} amp={amp}: vfm_p5 adapter must update on GPU; logs={logs:?}"
            );
        }
    }
}

#[test]
fn gpu_cwd_and_vfm_loss_route_to_fused_kernels_in_f32_and_f16() {
    use folo_vision::loss::distill::{cwd_loss, vfm_cosine_loss};

    let Some((dev, ctx, _g)) = gpu_with_tc(false) else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let mut rng = Rng::seed(2026);
    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dts {
        let dims = [[2, 8, 8, 8], [2, 12, 5, 5], [2, 16, 4, 4]];
        let s_cpu = [
            Tensor::randn(dims[0], 0.0, 1.5, &mut rng),
            Tensor::randn(dims[1], 0.0, 1.5, &mut rng),
            Tensor::randn(dims[2], 0.0, 1.5, &mut rng),
        ];
        let t_cpu = [
            Tensor::randn(dims[0], 0.0, 1.5, &mut rng),
            Tensor::randn(dims[1], 0.0, 1.5, &mut rng),
            Tensor::randn(dims[2], 0.0, 1.5, &mut rng),
        ];
        let q = |x: &Tensor| {
            if dt == DType::F16 {
                x.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()
            } else {
                x.clone()
            }
        };
        let cs =
            [q(&s_cpu[0]).requires_grad_(), q(&s_cpu[1]).requires_grad_(), q(&s_cpu[2]).requires_grad_()];
        let ct = [q(&t_cpu[0]), q(&t_cpu[1]), q(&t_cpu[2])];
        let l_cpu = cwd_loss(&cs, &ct, 4.0, 0.75).unwrap();
        let g_cpu = l_cpu.backward().unwrap();

        let to_g = |x: &Tensor| {
            let y = on_dev(x, dev);
            if dt == DType::F16 { y.to_dtype(DType::F16).unwrap() } else { y }
        };
        let gs = [
            to_g(&s_cpu[0]).detach().requires_grad_(),
            to_g(&s_cpu[1]).detach().requires_grad_(),
            to_g(&s_cpu[2]).detach().requires_grad_(),
        ];
        let gt = [to_g(&t_cpu[0]), to_g(&t_cpu[1]), to_g(&t_cpu[2])];
        ctx.trace_begin();
        let l_gpu = cwd_loss(&gs, &gt, 4.0, 0.75).unwrap();
        let cwd_fwd_ops = ctx.trace_end();
        assert_eq!(
            cwd_fwd_ops.iter().map(|o| o.name).collect::<Vec<_>>(),
            vec!["cwd_fwd", "cwd_fwd", "cwd_fwd", "cwd_combine"]
        );
        let tol = if dt == DType::F16 { 3e-3 } else { 1e-4 };
        assert!((l_gpu.item::<f32>().unwrap() - l_cpu.item::<f32>().unwrap()).abs() < tol);
        let seed = Tensor::full_with([], 1.0, DType::F32, dev).unwrap();
        ctx.trace_begin();
        let g_gpu = l_gpu.backward_with(&seed).unwrap();
        let cwd_bwd_ops = ctx.trace_end();
        assert_eq!(cwd_bwd_ops.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["cwd_bwd"; 3]);
        for l in 0..3 {
            let gg = g_gpu.get(&gs[l]).unwrap();
            assert_eq!(gg.dtype(), dt);
            close_scale(
                &f32s(&gg.to_dtype(DType::F32).unwrap()),
                &f32s(g_cpu.get(&cs[l]).unwrap()),
                tol,
                tol,
                false,
                "vision cwd",
            );
        }

        // VFM cosine routing & parity.
        let vp_cpu = Tensor::randn([2, 32, 6, 8], 0.0, 1.2, &mut rng);
        let vt_cpu = Tensor::randn([2, 32, 6, 8], 0.0, 1.2, &mut rng);
        let vm_cpu =
            Tensor::from_vec((0..2 * 48).map(|i| if i % 4 == 0 { 0.0 } else { 1.0 }).collect(), [2, 1, 6, 8])
                .unwrap();
        let vpc = q(&vp_cpu).requires_grad_();
        let vl_cpu = vfm_cosine_loss(&vpc, &q(&vt_cpu), &q(&vm_cpu), 1.0).unwrap();
        let vg_cpu = vl_cpu.backward().unwrap();

        let vpg = to_g(&vp_cpu).detach().requires_grad_();
        let vtg = to_g(&vt_cpu);
        let vmg = to_g(&vm_cpu);
        ctx.trace_begin();
        let vl_gpu = vfm_cosine_loss(&vpg, &vtg, &vmg, 1.0).unwrap();
        let vfm_fwd_ops = ctx.trace_end();
        assert_eq!(vfm_fwd_ops.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["vfm_fwd", "vfm_combine"]);
        assert!((vl_gpu.item::<f32>().unwrap() - vl_cpu.item::<f32>().unwrap()).abs() < tol);
        ctx.trace_begin();
        let vg_gpu = vl_gpu.backward_with(&seed).unwrap();
        let vfm_bwd_ops = ctx.trace_end();
        assert_eq!(vfm_bwd_ops.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["vfm_bwd"]);
        let vgg = vg_gpu.get(&vpg).unwrap();
        assert_eq!(vgg.dtype(), dt);
        close_scale(
            &f32s(&vgg.to_dtype(DType::F32).unwrap()),
            &f32s(vg_cpu.get(&vpc).unwrap()),
            tol,
            tol,
            false,
            "vision vfm",
        );
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
