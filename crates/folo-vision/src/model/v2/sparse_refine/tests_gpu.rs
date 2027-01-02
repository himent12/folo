//! GPU parity, finite-difference, edge-case, O2O-detach, 16-replay determinism, and two-update
//! CNN/ViT bit-exact checkpoint-resume tests for [`SparseQueryRefiner`] compact GPU gather.

use std::collections::HashSet;
use std::path::Path;

use folo_api::RunStatus;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Error as CoreError, Tensor, with_autocast, with_no_grad};
use folo_nn::Module;
use folo_nn::io::{ModelFile, Namespace};
use folo_test_support::TestDir;

use super::sample::{sample_9pt_level, sample_9pt_level_unfused};
use super::tests::{
    StopAfterEpoch, assert_close_triple, assert_grads_close, assert_module_grads_close, bits_of, cdn_ctx,
    leaf_on, mk_layer_pair, rand_xyxy, randomize_sparse, sparse_of, sparse_v2_cfg, sq_mean_loss,
    tiny_train_data, tiny_v2_train_cfg, v2_model,
};
use super::*;
use crate::boxes::Xyxy;
use crate::loss::{ImageTargets, LossConfig};
use crate::model::HeadMode;
use crate::test_util::{assert_tensors_close, copy_matching_state, f32v, hardware_gpu};
use crate::train::{ResumeOverrides, TrainOptions, Trainer};

fn hash_bits(bits: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bits {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn ckpt_all_bytes(path: &Path) -> Vec<(String, Vec<u8>)> {
    let f = ModelFile::open(path).unwrap();
    let mut names: Vec<String> = [Namespace::Model, Namespace::Ema, Namespace::Optim, Namespace::Sched]
        .into_iter()
        .flat_map(|ns| f.names(ns).into_iter().map(str::to_string))
        .collect();
    names.sort();
    names
        .into_iter()
        .map(|n| {
            let t = f.tensor(&n).unwrap();
            let bytes = match t.dtype() {
                DType::I64 => t.to_vec::<i64>().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect(),
                _ => f32v(&t).iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            (n, bytes)
        })
        .collect()
}

fn sparse_pair(
    chs: [usize; 3],
    k: usize,
    layers: usize,
    d_q: usize,
    nc: usize,
    seed: u64,
    dev: Device,
) -> (SparseQueryRefiner, SparseQueryRefiner) {
    let mk = || {
        let mut rng = Rng::seed(seed);
        let mut init = Init::new(&mut rng);
        SparseQueryRefiner::new(chs, [8, 16, 32], k, layers, d_q, 2, 4, nc, true, &mut init).unwrap()
    };
    let (cpu, mut gpu) = (mk(), mk());
    randomize_sparse(&cpu, &mut Rng::seed(seed + 1));
    copy_matching_state(&cpu, &gpu);
    gpu.to_device(dev).unwrap();
    (cpu, gpu)
}

fn make_topk_leaves(
    b: usize,
    chs: [usize; 3],
    (h, w): (usize, usize),
    nc: usize,
    k_cfg: usize,
    dev: Device,
    rng: &mut Rng,
) -> (Vec<Tensor>, Vec<Tensor>) {
    let (h3, w3, h4, w4, h5, w5) = (h / 8, w / 8, h / 16, w / 16, h / 32, w / 32);
    let a = h3 * w3 + h4 * w4 + h5 * w5;
    let p3 = Tensor::rand_uniform([b, chs[0], h3, w3], -0.6, 0.6, rng);
    let p4 = Tensor::rand_uniform([b, chs[1], h4, w4], -0.6, 0.6, rng);
    let p5 = Tensor::rand_uniform([b, chs[2], h5, w5], -0.6, 0.6, rng);
    let bx = Tensor::rand_uniform([b, 16, a], -0.5, 0.5, rng);
    // Clear top-K margin so GPU/CPU select identical anchor sets.
    let k_eff = k_cfg.min(a);
    let mut cls_d = vec![-2.0f32; b * nc * a];
    for bi in 0..b {
        for ai in 0..a {
            cls_d[(bi * nc) * a + ai] =
                if ai < k_eff { 2.0 + 0.02 * ai as f32 } else { -2.0 - 0.02 * ai as f32 };
        }
    }
    let cx = Tensor::from_vec(cls_d, [b, nc, a]).unwrap();
    let ix = Tensor::rand_uniform([b, 1, a], -0.5, 0.5, rng);
    let lc: Vec<_> =
        [&p3, &p4, &p5, &bx, &cx, &ix].into_iter().map(|t| t.detach().requires_grad_()).collect();
    let lg: Vec<_> = lc.iter().map(|t| t.to_device(dev).unwrap().detach().requires_grad_()).collect();
    (lc, lg)
}

fn interior_coords(
    b: usize,
    h_l: usize,
    w_l: usize,
    stride: u32,
    k: usize,
    rng: &mut Rng,
) -> (Tensor, Tensor) {
    let (mut px_v, mut py_v) = (Vec::with_capacity(b * k * 9), Vec::with_capacity(b * k * 9));
    for _ in 0..b * k * 9 {
        let (ix, iy) =
            ((rng.next_u64() as usize % (w_l - 2)) as f32, (rng.next_u64() as usize % (h_l - 2)) as f32);
        px_v.push((ix + rng.uniform(0.2, 0.8) + 0.5) * stride as f32);
        py_v.push((iy + rng.uniform(0.2, 0.8) + 0.5) * stride as f32);
    }
    (Tensor::from_vec(px_v, [b, k * 9]).unwrap(), Tensor::from_vec(py_v, [b, k * 9]).unwrap())
}

#[allow(clippy::too_many_arguments)]
fn check_9pt_vs_unfused(
    f_c: &Tensor,
    px_c: &Tensor,
    py_c: &Tensor,
    up_c: &Tensor,
    stride: u32,
    k: usize,
    gpu: Option<Device>,
    tag: &str,
) {
    let [fu, pxu, pyu] = [f_c, px_c, py_c].map(|t| leaf_on(t, Device::Cpu, true));
    let yu = sample_9pt_level_unfused(&fu, &pxu, &pyu, stride, k).unwrap();
    let gu = yu.backward_with(up_c).unwrap();
    for (dev_tag, dev) in [("cpu", Device::Cpu)].into_iter().chain(gpu.map(|d| ("gpu", d))) {
        let [f, px, py] = [f_c, px_c, py_c].map(|t| leaf_on(t, dev, true));
        let y = sample_9pt_level(&f, &px, &py, stride, k).unwrap();
        let up = if dev.is_cpu() { up_c.clone() } else { up_c.to_device(dev).unwrap() };
        let g = y.backward_with(&up).unwrap();
        assert_tensors_close(&y, &yu, 1e-5, &format!("{tag} {dev_tag} fwd"));
        let pairs = [("df", &f, &fu), ("dpx", &px, &pxu), ("dpy", &py, &pyu)];
        assert_grads_close(&g, &gu, &pairs, 1e-4, &format!("{tag} {dev_tag}"));
    }
}

#[test]
fn sparse_refine_sample_9pt_gpu_parity_fd_and_edge_cases() {
    let Some((dev, ctx)) = hardware_gpu() else { return };
    let mut rng = Rng::seed(8101);

    for &(b, d_s, h_l, w_l, stride, k, strided_up) in &[
        (1, 4, 1, 1, 32, 16, false),
        (2, 16, 4, 6, 16, 17, false),
        (3, 8, 9, 5, 8, 33, false),
        (2, 16, 20, 20, 32, 512, false),
        (1, 16, 40, 40, 16, 128, false),
        (2, 16, 8, 12, 8, 25, true),
    ] {
        let feat_c = Tensor::rand_uniform([b, d_s, h_l, w_l], -1.0, 1.0, &mut rng);
        let (max_px, max_py) = ((w_l * stride as usize) as f32, (h_l * stride as usize) as f32);
        let (px_v, py_v): (Vec<_>, Vec<_>) = (0..b * k * 9)
            .map(|i| match i % 11 {
                0 => (-4.0, -4.0),
                1 => (max_px + 8.0, max_py + 8.0),
                2 => (0.0, max_py),
                3 => (max_px, 0.0),
                _ => (rng.uniform(-2.0, max_px + 2.0), rng.uniform(-2.0, max_py + 2.0)),
            })
            .unzip();
        let px_c = Tensor::from_vec(px_v, [b, k * 9]).unwrap();
        let py_c = Tensor::from_vec(py_v, [b, k * 9]).unwrap();
        let up_c = Tensor::randn([b, k, 9 * d_s], 0.0, 0.5, &mut rng);

        let [fc, pxc, pyc] = [&feat_c, &px_c, &py_c].map(|t| leaf_on(t, Device::Cpu, true));
        let yc = sample_9pt_level(&fc, &pxc, &pyc, stride, k).unwrap();
        let gc = yc.backward_with(&up_c).unwrap();
        let [fg, pxg, pyg] = [&feat_c, &px_c, &py_c].map(|t| leaf_on(t, dev, true));
        let yg = sample_9pt_level(&fg, &pxg, &pyg, stride, k).unwrap();
        let ug = if strided_up {
            up_c.transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
                .to_device(dev)
                .unwrap()
                .transpose(1, 2)
                .unwrap()
        } else {
            up_c.to_device(dev).unwrap()
        };
        let gg = yg.backward_with(&ug).unwrap();
        let tag = format!("b={b} d={d_s} {h_l}x{w_l} k={k} strided={strided_up}");
        assert_tensors_close(&yg, &yc, 2e-5, &format!("{tag} fwd"));
        assert_grads_close(
            &gg,
            &gc,
            &[("df", &fg, &fc), ("dpx", &pxg, &pxc), ("dpy", &pyg, &pyc)],
            2e-4,
            &tag,
        );
    }

    {
        let (b, d_s, h_l, w_l, stride, k) = (2usize, 4usize, 12usize, 12usize, 8u32, 3usize);
        let feat_g = Tensor::rand_uniform([b, d_s, h_l, w_l], -0.8, 0.8, &mut rng).to_device(dev).unwrap();
        let (px_c, py_c) = interior_coords(b, h_l, w_l, stride, k, &mut rng);
        let (px_g, py_g) = (px_c.to_device(dev).unwrap(), py_c.to_device(dev).unwrap());
        let w_g = Tensor::randn([b, k, 9 * d_s], 0.0, 0.4, &mut rng).to_device(dev).unwrap();
        let [fl, pxl, pyl] = [&feat_g, &px_g, &py_g].map(|t| t.detach().requires_grad_());
        let loss =
            sample_9pt_level(&fl, &pxl, &pyl, stride, k).unwrap().mul(&w_g).unwrap().sum_all().unwrap();
        let gs = loss.backward().unwrap();
        for (leaf, which, eps, tol) in [(&fl, 0, 5e-3, 3e-3), (&pxl, 1, 2e-2, 5e-3), (&pyl, 2, 2e-2, 5e-3)] {
            let (ana, base, shape) =
                (f32v(gs.get(leaf).unwrap()), f32v(&leaf.detach()), leaf.dims().to_vec());
            for s in 0..24.min(base.len()) {
                let j = (s * 17) % base.len();
                let eval = |val: f32| -> f64 {
                    let mut v = base.clone();
                    v[j] = val;
                    let t = Tensor::from_vec(v, shape.as_slice()).unwrap().to_device(dev).unwrap();
                    let (f, px, py) = match which {
                        0 => (t, px_g.detach(), py_g.detach()),
                        1 => (feat_g.detach(), t, py_g.detach()),
                        _ => (feat_g.detach(), px_g.detach(), t),
                    };
                    with_no_grad(|| {
                        let s = sample_9pt_level(&f, &px, &py, stride, k).unwrap();
                        s.mul(&w_g).unwrap().sum_all().unwrap().item::<f32>().unwrap() as f64
                    })
                };
                let num = (eval(base[j] + eps) - eval(base[j] - eps)) / (2.0 * eps as f64);
                assert!(ana[j].is_finite() && (ana[j] as f64 - num).abs() <= tol * (1.0 + num.abs()));
            }
        }
    }

    {
        let (b, d_s, h_l, w_l, stride, k) = (2usize, 8usize, 6usize, 8usize, 8u32, 16usize);
        let feat_c = Tensor::rand_uniform([b, d_s, h_l, w_l], -1.0, 1.0, &mut rng);
        let px_c = Tensor::rand_uniform([b, k * 9], 0.0, 64.0, &mut rng);
        let py_c = Tensor::rand_uniform([b, k * 9], 0.0, 48.0, &mut rng);
        let up_c = Tensor::randn([b, k, 9 * d_s], 0.0, 0.5, &mut rng);
        let up_g = up_c.to_device(dev).unwrap();
        for (tag, fg, xyg) in [("frozen feat", false, true), ("frozen coords", true, false)] {
            let mk = |d| (leaf_on(&feat_c, d, fg), leaf_on(&px_c, d, xyg), leaf_on(&py_c, d, xyg));
            let ((fc, pxc, pyc), (f, px, py)) = (mk(Device::Cpu), mk(dev));
            let gc = sample_9pt_level(&fc, &pxc, &pyc, stride, k).unwrap().backward_with(&up_c).unwrap();
            let gg = sample_9pt_level(&f, &px, &py, stride, k).unwrap().backward_with(&up_g).unwrap();
            for (nm, gl, cl, req) in [("df", &f, &fc, fg), ("dpx", &px, &pxc, xyg), ("dpy", &py, &pyc, xyg)] {
                if req {
                    assert_tensors_close(
                        gg.get(gl).unwrap(),
                        gc.get(cl).unwrap(),
                        2e-4,
                        &format!("{tag} {nm}"),
                    );
                } else {
                    assert!(gg.get(gl).is_none());
                }
            }
        }
        let [ff, pxf, pyf] = [&feat_c, &px_c, &py_c].map(|t| leaf_on(t, dev, false));
        let y_all_frozen = sample_9pt_level(&ff, &pxf, &pyf, stride, k).unwrap();
        assert!(!y_all_frozen.requires_grad());
        let y_ref = with_no_grad(|| sample_9pt_level(&feat_c, &px_c, &py_c, stride, k).unwrap());
        assert_tensors_close(&y_all_frozen, &y_ref, 2e-5, "all frozen fwd");
    }

    for &(h, w, k_cfg) in &[(32usize, 32usize, 300usize), (64, 96, 33)] {
        let (sp_cpu, sp_gpu) = sparse_pair([8, 12, 16], k_cfg, 1, 16, 3, 8111, dev);
        let (lc, lg) = make_topk_leaves(2, [8, 12, 16], (h, w), 3, k_cfg, dev, &mut rng);
        let (rb_c, rc_c, ri_c) =
            sp_cpu.refine([&lc[0], &lc[1], &lc[2]], &lc[3], &lc[4], Some(&lc[5]), h, w).unwrap();
        let (rb_g, rc_g, ri_g) =
            sp_gpu.refine([&lg[0], &lg[1], &lg[2]], &lg[3], &lg[4], Some(&lg[5]), h, w).unwrap();
        let a = (&rb_g, &rc_g, ri_g.as_ref());
        let b = (&rb_c, &rc_c, ri_c.as_ref());
        assert_close_triple(a, b, 2e-3, &format!("{h}x{w}"));
        let (gc, gg) = (
            sq_mean_loss(&rb_c, &rc_c, ri_c.as_ref()).backward().unwrap(),
            sq_mean_loss(&rb_g, &rc_g, ri_g.as_ref()).backward().unwrap(),
        );
        for i in 0..6 {
            let msg = format!("grad[{i}] {h}x{w}");
            assert_tensors_close(gg.get(&lg[i]).unwrap(), gc.get(&lc[i]).unwrap(), 3e-3, &msg);
        }
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn sparse_refine_gpu_o2o_detach_f32_amp_and_16_replay_determinism() {
    let Some((dev, ctx)) = hardware_gpu() else { return };
    let mut rng = Rng::seed(8201);

    let modes: &[(&str, bool)] =
        if ctx.caps().shader_f16 { &[("F32", false), ("AMP", true)] } else { &[("F32", false)] };
    for &(tag, amp) in modes {
        for o2o_detach in [true, false] {
            let cfg = sparse_v2_cfg("n", 4, 32, 1).with_head(HeadMode::O2o).with_iou_head(true);
            let mut m = v2_model(cfg, 8210);
            randomize_sparse(sparse_of(&m), &mut Rng::seed(8211));
            m.head.o2o_detach = o2o_detach;
            m.to_device(dev).unwrap();
            m.train();
            let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
            let gs = with_autocast(amp, || {
                let out = m.forward(&x).unwrap();
                let (ob, oc) = out.o2o.as_ref().expect("o2o branch");
                sq_mean_loss(ob, oc, None).backward().unwrap()
            });
            let stem_w = &m.backbone.as_cnn().unwrap().stem.conv.conv.weight;
            if o2o_detach {
                assert!(gs.get(stem_w).is_none(), "{tag} o2o_detach=true leaked grad");
            } else {
                let sv = f32v(gs.get(stem_w).expect("o2o_detach=false backbone grad"));
                assert!(sv.iter().all(|v| v.is_finite()) && sv.iter().any(|v| v.abs() > 1e-10));
            }
            for (name, p) in sparse_of(&m)
                .named_parameters()
                .into_iter()
                .filter(|(n, _)| n != "delta_iou.weight" && n != "delta_iou.bias")
            {
                let gv = f32v(gs.get(&p).unwrap_or_else(|| panic!("{tag} missing {name}")));
                assert!(
                    gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 1e-10),
                    "{tag} {name}"
                );
            }
        }
    }

    let cfg_det = sparse_v2_cfg("n", 4, 300, 1).with_head(HeadMode::O2o).with_iou_head(true);
    let mut m_gpu = v2_model(cfg_det, 8220);
    randomize_sparse(sparse_of(&m_gpu), &mut Rng::seed(8221));
    m_gpu.to_device(dev).unwrap();
    m_gpu.eval();
    let x_det = Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let (pyr_base, bx_base, cx_base, ix_base) = with_no_grad(|| {
        let pyr = m_gpu.forward_features(&x_det).unwrap();
        let (bx, cx, ix) = m_gpu.head.forward([&pyr[0], &pyr[1], &pyr[2]]).unwrap();
        (pyr, bx, cx, ix.unwrap())
    });
    let sp_gpu = sparse_of(&m_gpu);
    for &(tag, amp) in modes {
        let mut hashes = HashSet::new();
        for _ in 0..16 {
            let [p3, p4, p5, bx, cx, ix] =
                [&pyr_base[0], &pyr_base[1], &pyr_base[2], &bx_base, &cx_base, &ix_base]
                    .map(|t| t.detach().requires_grad_());
            let gs = with_autocast(amp, || {
                let (rb, rc, ri) = sp_gpu.refine([&p3, &p4, &p5], &bx, &cx, Some(&ix), 128, 128).unwrap();
                sq_mean_loss(&rb, &rc, ri.as_ref()).backward().unwrap()
            });
            let all_bits: Vec<u32> = [&p3, &p4, &p5, &bx, &cx, &ix]
                .into_iter()
                .flat_map(|t| bits_of(gs.get(t).unwrap()))
                .chain(sp_gpu.named_parameters().into_iter().flat_map(|(_, p)| bits_of(gs.get(&p).unwrap())))
                .collect();
            hashes.insert(hash_bits(&all_bits));
        }
        assert_eq!(hashes.len(), 1, "SparseQueryRefiner {tag}: {}", hashes.len());
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn sparse_refine_gpu_cnn_and_vit_two_update_resume_bit_exact() {
    let Some((dev, ctx)) = hardware_gpu() else { return };
    let tmp = TestDir::new("folo-sparse-gpu-resume");

    // AMP Trainer runs require `request_tensor_cores()` + `gpu_lock()` and are covered alongside
    // the F32 runs here in `tests/gpu/train_amp.rs::gpu_amp_sparse_refine_cnn_and_vit_two_update_resume_bit_exact`.
    let runs: [(&str, Option<&str>, bool); 2] = [("cnn-f32", None, false), ("vit-f32", Some("vit_t"), false)];

    for (tag, vit_bb, amp) in runs {
        let td = tiny_train_data(4, 2, 91);
        let mut cfg = tiny_v2_train_cfg();
        (cfg.epochs, cfg.nbs, cfg.seed, cfg.device, cfg.amp, cfg.head) =
            (2, 2, 42, "gpu:0".into(), amp, HeadMode::O2o);
        cfg.v2_iou_head = Some(true);
        cfg.v2_sparse_refine_k = Some(32);
        cfg.v2_sparse_refine_layers = Some(1);
        cfg.v2_vit_backbone = vit_bb.map(String::from);
        (cfg.warmup_epochs, cfg.lr0) = (0.0, 0.002);

        let (dir_cont, dir_part) = (tmp.join(format!("{tag}-cont")), tmp.join(format!("{tag}-part")));
        let (path_cont, ckpt1, path_res) = (
            dir_cont.join("weights/final_cont.folo"),
            dir_part.join("weights/epoch1.folo"),
            dir_part.join("weights/final_res.folo"),
        );
        let run_save = |mut tr: Trainer, want_st: RunStatus, want_ep: u32, out: &Path, lbl: &str| {
            assert_eq!(tr.device(), dev);
            let s = tr.run().unwrap();
            assert_eq!((s.status, s.epochs_completed), (want_st, want_ep), "{tag} {lbl}");
            tr.save_checkpoint(out).unwrap();
            tr
        };
        let cont = run_save(
            Trainer::new(
                cfg.clone(),
                td.clone(),
                TrainOptions { run_dir: Some(dir_cont), ..Default::default() },
            )
            .unwrap(),
            RunStatus::Completed,
            2,
            &path_cont,
            "cont",
        );
        assert!(cont.schedule().step() >= 2, "{tag}: expected >= 2 optimizer updates");
        run_save(
            Trainer::new(
                cfg,
                td.clone(),
                TrainOptions {
                    run_dir: Some(dir_part),
                    after_epoch: Some(Box::new(StopAfterEpoch(1))),
                    ..Default::default()
                },
            )
            .unwrap(),
            RunStatus::Stopped,
            1,
            &ckpt1,
            "part",
        );
        let res = Trainer::resume(
            &ckpt1,
            td,
            TrainOptions::default(),
            ResumeOverrides { device: Some("gpu:0".into()), ..Default::default() },
        )
        .unwrap();
        assert_eq!(res.epochs_completed(), 1);
        run_save(res, RunStatus::Completed, 2, &path_res, "resumed");

        let (bytes_cont, bytes_res) = (ckpt_all_bytes(&path_cont), ckpt_all_bytes(&path_res));
        assert_eq!(bytes_cont.len(), bytes_res.len(), "{tag}: tensor count");
        for ((na, va), (nb, vb)) in bytes_cont.iter().zip(&bytes_res) {
            assert_eq!((na, va), (nb, vb), "{tag}: tensor `{na}` drifted");
        }
    }

    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn sample_9pt_level_unfused_parity_cpu_fd_and_full_cdn_gpu_parity() {
    let mut rng = Rng::seed(8301);

    // 1. CPU finite-difference gradient check for feat, px, and py.
    {
        let (b, d_s, h_l, w_l, stride, k) = (2usize, 4usize, 6usize, 7usize, 8u32, 3usize);
        let feat = Tensor::rand_uniform([b, d_s, h_l, w_l], -0.8, 0.8, &mut rng);
        let (px, py) = interior_coords(b, h_l, w_l, stride, k, &mut rng);
        let wt = Tensor::randn([b, k, 9 * d_s], 0.0, 0.4, &mut rng);
        let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 48, seed: 8302 };
        grad_check_with(
            |v| {
                sample_9pt_level(&v[0], &v[1], &v[2], stride, k)
                    .map_err(|e| CoreError::Autograd(e.to_string()))?
                    .mul(&wt)?
                    .mean_all()
            },
            &[feat, px, py],
            &opts,
        )
        .unwrap();
    }

    // 2. Exact parity against `sample_9pt_level_unfused` for B=2, K=32, d_s=48 (folo2-l width)
    //    across P3/P4/P5 strides on CPU and GPU.
    let gpu = hardware_gpu();
    for &(h_l, w_l, stride) in &[(16usize, 16usize, 8u32), (8, 8, 16), (4, 4, 32)] {
        let (b, k, d_s) = (2usize, 32usize, 48usize);
        let feat_c = Tensor::rand_uniform([b, d_s, h_l, w_l], -1.2, 1.2, &mut rng);
        let max_px = (w_l * stride as usize) as f32;
        let max_py = (h_l * stride as usize) as f32;
        let px_c = Tensor::rand_uniform([b, k * 9], -4.0, max_px + 4.0, &mut rng);
        let py_c = Tensor::rand_uniform([b, k * 9], -4.0, max_py + 4.0, &mut rng);
        let up_c = Tensor::randn([b, k, 9 * d_s], 0.0, 0.5, &mut rng);

        let tag = format!("unfused parity {h_l}x{w_l} s={stride}");
        check_9pt_vs_unfused(&feat_c, &px_c, &py_c, &up_c, stride, k, gpu.as_ref().map(|(d, _)| *d), &tag);
    }

    // 2b. NaN coordinate 4-way exact parity (CPU + GPU vs unfused), shared-storage px==py CPU lock safety,
    //     F16 unfused fallback promotion, and mismatched-k error parity across CPU and GPU.
    {
        let f_c = Tensor::rand_uniform([1, 4, 4, 4], -1.0, 1.0, &mut rng);
        let mut px_v = vec![12.0f32; 9];
        let mut py_v = vec![10.0f32; 9];
        (px_v[1], py_v[2], px_v[3], py_v[3]) = (f32::NAN, f32::NAN, f32::NAN, f32::NAN);
        let (px_c, py_c) = (Tensor::from_vec(px_v, [1, 9]).unwrap(), Tensor::from_vec(py_v, [1, 9]).unwrap());
        let up_c = Tensor::rand_uniform([1, 1, 36], -0.8, 0.8, &mut rng);
        check_9pt_vs_unfused(&f_c, &px_c, &py_c, &up_c, 8, 1, gpu.as_ref().map(|(d, _)| *d), "nan");

        let (shared, f_sh) = (px_c.detach().requires_grad_(), f_c.detach().requires_grad_());
        let g_sh = sample_9pt_level(&f_sh, &shared, &shared, 8, 1).unwrap().backward_with(&up_c).unwrap();
        assert!(g_sh.get(&shared).is_some());

        let f16 = f_c.to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let y16_u = sample_9pt_level_unfused(&f16, &px_c, &py_c, 8, 1).unwrap();
        assert_eq!(y16_u.dtype(), DType::F32);
        assert_eq!(y16_u.backward_with(&up_c).unwrap().get(&f16).unwrap().dtype(), DType::F16);

        assert!(sample_9pt_level(&f_c, &px_c, &py_c, 8, 2).is_err());
        if let Some((dev, _)) = &gpu {
            let [fg, pxg, pyg] = [&f_c, &px_c, &py_c].map(|t| t.to_device(*dev).unwrap());
            assert!(sample_9pt_level(&fg, &pxg, &pyg, 8, 2).is_err());
        }
    }

    let Some((dev, ctx)) = gpu else { return };
    let (sp_cpu, sp_gpu) = sparse_pair([16, 24, 32], 32, 2, 32, 4, 8310, dev);
    let (lc, lg) = make_topk_leaves(2, [16, 24, 32], (64, 64), 4, 32, dev, &mut rng);
    let targets = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(6.0, 8.0, 28.0, 30.0), Xyxy::new(32.0, 24.0, 58.0, 56.0)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(10.0, 12.0, 44.0, 48.0)], labels: vec![1], weights: None },
    ];
    let loss_cfg = LossConfig::default();
    let train_ctx = cdn_ctx(&targets, 3, &loss_cfg, 0.5, 0.5, sparse_cdn_seed(42, 0, 1, 0), true);
    let out_c = sp_cpu
        .refine_with_train([&lc[0], &lc[1], &lc[2]], &lc[3], &lc[4], Some(&lc[5]), 64, 64, Some(&train_ctx))
        .unwrap();
    let out_g = sp_gpu
        .refine_with_train([&lg[0], &lg[1], &lg[2]], &lg[3], &lg[4], Some(&lg[5]), 64, 64, Some(&train_ctx))
        .unwrap();
    assert_close_triple(
        (&out_g.box_raw, &out_g.cls_raw, out_g.iou_raw.as_ref()),
        (&out_c.box_raw, &out_c.cls_raw, out_c.iou_raw.as_ref()),
        2e-3,
        "cdn refiner",
    );
    let (cl, gl) = (out_c.train.cdn_loss.as_ref().unwrap(), out_g.train.cdn_loss.as_ref().unwrap());
    assert_tensors_close(gl, cl, 3e-3, "cdn loss");

    let total_loss = |o: &SparseRefineOutput| {
        sq_mean_loss(&o.box_raw, &o.cls_raw, o.iou_raw.as_ref())
            .add(o.train.cdn_loss.as_ref().unwrap())
            .unwrap()
    };
    let (gc, gg) = (total_loss(&out_c).backward().unwrap(), total_loss(&out_g).backward().unwrap());
    for i in 0..6 {
        assert_tensors_close(gg.get(&lg[i]).unwrap(), gc.get(&lc[i]).unwrap(), 5e-3, &format!("cdn in[{i}]"));
    }
    assert_module_grads_close(&sp_gpu, &gg, &sp_cpu, &gc, 5e-3, "cdn param");
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn sparse_refine_layer_fused_geo_bias_gpu_parity_and_dispatch_collapse() {
    let Ok(ctx) = folo_gpu::GpuContext::new() else { return };
    if ctx.summary().device_type == "Cpu" {
        return;
    }
    let dev = Device::Gpu(25);
    folo_gpu::register(ctx.clone(), dev).unwrap();
    let mut rng = Rng::seed(8401);

    for &(d_q, heads, with_mask) in &[(64usize, 4usize, false), (192, 6, true)] {
        let (b, n) = (2usize, 18usize);
        let (blk_cpu, blk_gpu) = mk_layer_pair(d_q, heads, 8410, dev, false);
        let (q_c, bx_c) =
            (Tensor::rand_uniform([b, n, d_q], -0.8, 0.8, &mut rng), rand_xyxy(b, n, 9, &mut rng));
        let mask_c = with_mask.then(|| {
            let m: Vec<f32> = (0..b * n * n)
                .map(|k| if ((k / n) % n) / 6 == (k % n) / 6 { 0.0 } else { CDN_ATTN_MASK_VALUE })
                .collect();
            Tensor::from_vec(m, [b, 1, n, n]).unwrap()
        });
        let up_c = Tensor::randn([b, n, d_q], 0.0, 0.4, &mut rng);

        let (qc, bxc) = (leaf_on(&q_c, Device::Cpu, true), leaf_on(&bx_c, Device::Cpu, true));
        let yc = blk_cpu.forward_with_boxes_and_mask(&qc, &bxc, mask_c.as_ref()).unwrap();
        let gc = yc.backward_with(&up_c).unwrap();

        let (qg, bxg) = (leaf_on(&q_c, dev, true), leaf_on(&bx_c, dev, true));
        let mask_g = mask_c.as_ref().map(|m| m.to_device(dev).unwrap());
        let yg = blk_gpu.forward_with_boxes_and_mask(&qg, &bxg, mask_g.as_ref()).unwrap();
        let gg = yg.backward_with(&up_c.to_device(dev).unwrap()).unwrap();

        let tag = format!("dq={d_q} h={heads} mask={with_mask}");
        assert_tensors_close(&yg, &yc, 5e-4, &format!("{tag} fwd"));
        assert_grads_close(&gg, &gc, &[("dq", &qg, &qc), ("dbox", &bxg, &bxc)], 1e-3, &tag);
        assert_module_grads_close(&blk_gpu, &gg, &blk_cpu, &gc, 2e-3, &tag);
    }

    let mut blk_g = SparseRefineLayer::new(128, 4, &mut Init::new(&mut Rng::seed(8420))).unwrap();
    blk_g.to_device(dev).unwrap();
    let bx_big = leaf_on(&Tensor::rand_uniform([2, 300, 4], 10.0, 500.0, &mut rng), dev, true);
    ctx.trace_begin();
    let y_fus = blk_g.try_geo_bias_from_boxes(&bx_big).unwrap().expect("fused GPU geo bias");
    assert_eq!(ctx.trace_end().iter().map(|o| o.name).collect::<Vec<_>>(), ["sparse_geo_bias_fwd"]);
    let up_big = Tensor::full_with([2, 4, 300, 300], 0.01, DType::F32, dev).unwrap();
    ctx.trace_begin();
    let _g_fus = y_fus.backward_with_consuming(&up_big).unwrap();
    assert_eq!(
        ctx.trace_end().iter().map(|o| o.name).collect::<Vec<_>>(),
        ["sparse_geo_bias_bwd_boxes", "sparse_geo_bias_bwd_params_part", "sparse_geo_bias_bwd_params_reduce",]
    );
    assert!(ctx.kernels_without_registry().is_empty());
}
