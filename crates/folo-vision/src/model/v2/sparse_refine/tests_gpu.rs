//! GPU parity, finite-difference, edge-case, O2O-detach, 16-replay determinism, and two-update
//! CNN/ViT bit-exact checkpoint-resume tests for [`SparseQueryRefiner`] compact GPU gather.

use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::RunStatus;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Error as CoreError, Tensor, no_grad, with_autocast, with_no_grad};
use folo_nn::Module;
use folo_nn::io::{ModelFile, Namespace};
use folo_test_support::TestDir;

use super::sample::{sample_9pt_level, sample_9pt_level_unfused};
use super::*;
use crate::boxes::Xyxy;
use crate::loss::{ImageTargets, LossConfig};
use crate::model::HeadMode;
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::test_util::{
    assert_tensors_close, copy_matching_state, copy_uniform, f32v, hardware_gpu, randomize_linear,
    tiny_synth_dataset,
};
use crate::train::{EpochHook, ResumeOverrides, TrainConfig, TrainData, TrainOptions, Trainer};

fn randomize_sparse(sp: &SparseQueryRefiner, rng: &mut Rng) {
    let _g = no_grad();
    for blk in sp.layers.items() {
        copy_uniform(&blk.gamma1, -0.25, 0.25, rng);
        copy_uniform(&blk.gamma2, -0.25, 0.25, rng);
    }
    randomize_linear(&sp.delta_box, 0.08, 0.05, rng);
    randomize_linear(&sp.delta_cls, 0.08, 0.05, rng);
    if let Some(di) = &sp.delta_iou {
        randomize_linear(di, 0.08, 0.05, rng);
    }
}

fn bits_of(t: &Tensor) -> Vec<u32> {
    f32v(t).into_iter().map(f32::to_bits).collect()
}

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

struct StopAfterEpoch(u32);
impl EpochHook for StopAfterEpoch {
    fn pauses(&mut self, epoch: u32) -> bool {
        epoch == self.0
    }
    fn pause(&mut self, _epoch: u32, stop: &AtomicBool) {
        stop.store(true, Ordering::Relaxed);
    }
}

#[test]
fn sparse_refine_sample_9pt_gpu_parity_fd_and_edge_cases() {
    let Some((dev, ctx)) = hardware_gpu() else { return };
    let mut rng = Rng::seed(8101);

    // 1. Direct `sample_9pt_level` CPU vs GPU parity across 1x1, edges, odd K, K=512,
    //    multi-image rectangular grids, and strided upstream grad.
    let cases: &[(usize, usize, usize, usize, u32, usize, bool)] = &[
        (1, 4, 1, 1, 32, 16, false),     // 1x1 grid (all taps collide at pixel 0)
        (2, 16, 4, 6, 16, 17, false),    // multi-image rectangular + odd K=17
        (3, 8, 9, 5, 8, 33, false),      // multi-image rectangular + odd K=33
        (2, 16, 20, 20, 32, 512, false), // K=512 P5 heavy collisions (DIRECT R=400)
        (1, 16, 40, 40, 16, 128, false), // P4 40x40 (HW=1600 > 512 -> bucketed R=128)
        (2, 16, 8, 12, 8, 25, true),     // strided upstream grad + edge/OOB coords
    ];
    for &(b, d_s, h_l, w_l, stride, k, strided_up) in cases {
        let feat_c = Tensor::rand_uniform([b, d_s, h_l, w_l], -1.0, 1.0, &mut rng);
        let max_px = (w_l * stride as usize) as f32;
        let max_py = (h_l * stride as usize) as f32;
        // Include negative / past-edge coordinates to exercise clamping & boundary collisions.
        let mut px_v = Vec::with_capacity(b * k * 9);
        let mut py_v = Vec::with_capacity(b * k * 9);
        for i in 0..b * k * 9 {
            let (x, y) = match i % 11 {
                0 => (-4.0, -4.0),
                1 => (max_px + 8.0, max_py + 8.0),
                2 => (0.0, max_py),
                3 => (max_px, 0.0),
                _ => (rng.uniform(-2.0, max_px + 2.0), rng.uniform(-2.0, max_py + 2.0)),
            };
            px_v.push(x);
            py_v.push(y);
        }
        let px_c = Tensor::from_vec(px_v, [b, k * 9]).unwrap();
        let py_c = Tensor::from_vec(py_v, [b, k * 9]).unwrap();
        let up_c = Tensor::randn([b, k, 9 * d_s], 0.0, 0.5, &mut rng);

        let (fc, pxc, pyc) = (
            feat_c.detach().requires_grad_(),
            px_c.detach().requires_grad_(),
            py_c.detach().requires_grad_(),
        );
        let yc = sample_9pt_level(&fc, &pxc, &pyc, stride, k).unwrap();
        let gc = yc.backward_with(&up_c).unwrap();

        let (fg, pxg, pyg) = (
            feat_c.to_device(dev).unwrap().detach().requires_grad_(),
            px_c.to_device(dev).unwrap().detach().requires_grad_(),
            py_c.to_device(dev).unwrap().detach().requires_grad_(),
        );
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
        assert_tensors_close(gg.get(&fg).unwrap(), gc.get(&fc).unwrap(), 2e-4, &format!("{tag} d_feat"));
        assert_tensors_close(gg.get(&pxg).unwrap(), gc.get(&pxc).unwrap(), 2e-4, &format!("{tag} d_px"));
        assert_tensors_close(gg.get(&pyg).unwrap(), gc.get(&pyc).unwrap(), 2e-4, &format!("{tag} d_py"));
    }

    // 2. GPU finite-difference gradient check on `sample_9pt_level` (interior non-integer coords so
    //    floor() stays fixed under eps perturbation; tests both d_feat and coordinate derivatives d_px/d_py).
    {
        let (b, d_s, h_l, w_l, stride, k) = (2usize, 4usize, 12usize, 12usize, 8u32, 3usize);
        let feat_g = Tensor::rand_uniform([b, d_s, h_l, w_l], -0.8, 0.8, &mut rng).to_device(dev).unwrap();
        let mut px_v = Vec::with_capacity(b * k * 9);
        let mut py_v = Vec::with_capacity(b * k * 9);
        for _ in 0..b * k * 9 {
            let ix = (rng.next_u64() as usize % (w_l - 2)) as f32;
            let iy = (rng.next_u64() as usize % (h_l - 2)) as f32;
            let fx = rng.uniform(0.2, 0.8);
            let fy = rng.uniform(0.2, 0.8);
            px_v.push((ix + fx + 0.5) * stride as f32);
            py_v.push((iy + fy + 0.5) * stride as f32);
        }
        let px_g = Tensor::from_vec(px_v, [b, k * 9]).unwrap().to_device(dev).unwrap();
        let py_g = Tensor::from_vec(py_v, [b, k * 9]).unwrap().to_device(dev).unwrap();
        let w_g = Tensor::randn([b, k, 9 * d_s], 0.0, 0.4, &mut rng).to_device(dev).unwrap();

        let (fl, pxl, pyl) = (
            feat_g.detach().requires_grad_(),
            px_g.detach().requires_grad_(),
            py_g.detach().requires_grad_(),
        );
        let y = sample_9pt_level(&fl, &pxl, &pyl, stride, k).unwrap();
        let gs = y.mul(&w_g).unwrap().sum_all().unwrap().backward().unwrap();

        let check_fd = |leaf: &Tensor, which: usize, eps: f32, tol: f32| {
            let ana = f32v(gs.get(leaf).unwrap());
            let base = f32v(&leaf.detach());
            let shape = leaf.dims().to_vec();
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
                        sample_9pt_level(&f, &px, &py, stride, k)
                            .unwrap()
                            .mul(&w_g)
                            .unwrap()
                            .sum_all()
                            .unwrap()
                            .item::<f32>()
                            .unwrap() as f64
                    })
                };
                let num = (eval(base[j] + eps) - eval(base[j] - eps)) / (2.0 * eps as f64);
                let lim = tol as f64 * (1.0 + num.abs());
                assert!(
                    ana[j].is_finite() && (ana[j] as f64 - num).abs() <= lim,
                    "sample_9pt FD in={which}[{j}]: ana={} num={num}",
                    ana[j]
                );
            }
        };
        check_fd(&fl, 0, 5e-3, 3e-3);
        check_fd(&pxl, 1, 2e-2, 5e-3);
        check_fd(&pyl, 2, 2e-2, 5e-3);
    }

    // 3. Frozen input combinations under `is_grad_enabled()`:
    //    (a) feat frozen, px/py require grad; (b) px/py frozen, feat requires grad; (c) all frozen.
    {
        let (b, d_s, h_l, w_l, stride, k) = (2usize, 8usize, 6usize, 8usize, 8u32, 16usize);
        let feat_c = Tensor::rand_uniform([b, d_s, h_l, w_l], -1.0, 1.0, &mut rng);
        let px_c = Tensor::rand_uniform([b, k * 9], 0.0, 64.0, &mut rng);
        let py_c = Tensor::rand_uniform([b, k * 9], 0.0, 48.0, &mut rng);
        let up_c = Tensor::randn([b, k, 9 * d_s], 0.0, 0.5, &mut rng);

        // (a) feat frozen
        let (fc, pxc, pyc) =
            (feat_c.detach(), px_c.detach().requires_grad_(), py_c.detach().requires_grad_());
        let gc_a = sample_9pt_level(&fc, &pxc, &pyc, stride, k).unwrap().backward_with(&up_c).unwrap();
        let (fg, pxg, pyg) = (
            feat_c.to_device(dev).unwrap().detach(),
            px_c.to_device(dev).unwrap().detach().requires_grad_(),
            py_c.to_device(dev).unwrap().detach().requires_grad_(),
        );
        let gg_a = sample_9pt_level(&fg, &pxg, &pyg, stride, k)
            .unwrap()
            .backward_with(&up_c.to_device(dev).unwrap())
            .unwrap();
        assert!(gg_a.get(&fg).is_none());
        assert_tensors_close(gg_a.get(&pxg).unwrap(), gc_a.get(&pxc).unwrap(), 2e-4, "frozen feat d_px");
        assert_tensors_close(gg_a.get(&pyg).unwrap(), gc_a.get(&pyc).unwrap(), 2e-4, "frozen feat d_py");

        // (b) coords frozen
        let fc_b = feat_c.detach().requires_grad_();
        let gc_b = sample_9pt_level(&fc_b, &px_c.detach(), &py_c.detach(), stride, k)
            .unwrap()
            .backward_with(&up_c)
            .unwrap();
        let fg_b = feat_c.to_device(dev).unwrap().detach().requires_grad_();
        let pxg_b = px_c.to_device(dev).unwrap().detach();
        let pyg_b = py_c.to_device(dev).unwrap().detach();
        let gg_b = sample_9pt_level(&fg_b, &pxg_b, &pyg_b, stride, k)
            .unwrap()
            .backward_with(&up_c.to_device(dev).unwrap())
            .unwrap();
        assert!(gg_b.get(&pxg_b).is_none() && gg_b.get(&pyg_b).is_none());
        assert_tensors_close(
            gg_b.get(&fg_b).unwrap(),
            gc_b.get(&fc_b).unwrap(),
            2e-4,
            "frozen coords d_feat",
        );

        // (c) all frozen
        let y_all_frozen = sample_9pt_level(&fg, &pxg_b, &pyg_b, stride, k).unwrap();
        assert!(!y_all_frozen.requires_grad());
        let y_ref = with_no_grad(|| sample_9pt_level(&fc, &px_c, &py_c, stride, k).unwrap());
        assert_tensors_close(&y_all_frozen, &y_ref, 2e-5, "all frozen fwd");
    }

    // 4. K > A clamping (k = 300 on 32x32 image where A = 21) AND rectangular image (64x96) on full SparseQueryRefiner.
    for &(h, w, k_cfg) in &[(32usize, 32usize, 300usize), (64, 96, 33)] {
        let sp_cpu = SparseQueryRefiner::new(
            [8, 12, 16],
            [8, 16, 32],
            k_cfg,
            1,
            16,
            2,
            4,
            3,
            true,
            &mut Init::new(&mut Rng::seed(8111)),
        )
        .unwrap();
        randomize_sparse(&sp_cpu, &mut Rng::seed(8112));
        let mut sp_gpu = SparseQueryRefiner::new(
            [8, 12, 16],
            [8, 16, 32],
            k_cfg,
            1,
            16,
            2,
            4,
            3,
            true,
            &mut Init::new(&mut Rng::seed(8111)),
        )
        .unwrap();
        copy_matching_state(&sp_cpu, &sp_gpu);
        sp_gpu.to_device(dev).unwrap();

        let (h3, w3, h4, w4, h5, w5) = (h / 8, w / 8, h / 16, w / 16, h / 32, w / 32);
        let a = h3 * w3 + h4 * w4 + h5 * w5;
        let p3 = Tensor::rand_uniform([2, 8, h3, w3], -0.6, 0.6, &mut rng);
        let p4 = Tensor::rand_uniform([2, 12, h4, w4], -0.6, 0.6, &mut rng);
        let p5 = Tensor::rand_uniform([2, 16, h5, w5], -0.6, 0.6, &mut rng);
        let bx = Tensor::rand_uniform([2, 16, a], -0.5, 0.5, &mut rng);
        // Clear top-K margin so GPU/CPU select identical anchor sets.
        let k_eff = k_cfg.min(a);
        let mut cls_d = vec![-2.0f32; 2 * 3 * a];
        for bi in 0..2 {
            for ai in 0..a {
                let score = if ai < k_eff { 2.0 + 0.02 * ai as f32 } else { -2.0 - 0.02 * ai as f32 };
                cls_d[(bi * 3) * a + ai] = score;
            }
        }
        let cx = Tensor::from_vec(cls_d, [2, 3, a]).unwrap();
        let ix = Tensor::rand_uniform([2, 1, a], -0.5, 0.5, &mut rng);

        let lc: Vec<_> =
            [&p3, &p4, &p5, &bx, &cx, &ix].into_iter().map(|t| t.detach().requires_grad_()).collect();
        let lg: Vec<_> = lc.iter().map(|t| t.to_device(dev).unwrap().detach().requires_grad_()).collect();

        let (rb_c, rc_c, ri_c) =
            sp_cpu.refine([&lc[0], &lc[1], &lc[2]], &lc[3], &lc[4], Some(&lc[5]), h, w).unwrap();
        let (rb_g, rc_g, ri_g) =
            sp_gpu.refine([&lg[0], &lg[1], &lg[2]], &lg[3], &lg[4], Some(&lg[5]), h, w).unwrap();
        assert_tensors_close(&rb_g, &rb_c, 2e-3, &format!("refiner {h}x{w} k={k_cfg} box"));
        assert_tensors_close(&rc_g, &rc_c, 2e-3, &format!("refiner {h}x{w} k={k_cfg} cls"));
        assert_tensors_close(ri_g.as_ref().unwrap(), ri_c.as_ref().unwrap(), 2e-3, "refiner iou");

        let loss_of = |b_t: &Tensor, c_t: &Tensor, i_t: &Tensor| {
            b_t.square()
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&c_t.square().unwrap().mean_all().unwrap())
                .unwrap()
                .add(&i_t.square().unwrap().mean_all().unwrap())
                .unwrap()
        };
        let gc = loss_of(&rb_c, &rc_c, ri_c.as_ref().unwrap()).backward().unwrap();
        let gg = loss_of(&rb_g, &rc_g, ri_g.as_ref().unwrap()).backward().unwrap();
        for i in 0..6 {
            assert_tensors_close(
                gg.get(&lg[i]).unwrap(),
                gc.get(&lc[i]).unwrap(),
                3e-3,
                &format!("grad[{i}] {h}x{w}"),
            );
        }
    }

    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn sparse_refine_gpu_o2o_detach_f32_amp_and_16_replay_determinism() {
    let Some((dev, ctx)) = hardware_gpu() else { return };
    let mut rng = Rng::seed(8201);

    // 1. Verify O2O detach semantics on GPU (o2o_detach = true vs false) in F32 & AMP.
    let mut modes = vec![("F32", false)];
    if ctx.caps().shader_f16 {
        modes.push(("AMP", true));
    }
    for (tag, amp) in modes {
        for o2o_detach in [true, false] {
            let cfg = FoloV2Config::new("n", 4)
                .unwrap()
                .with_head(HeadMode::O2o)
                .with_iou_head(true)
                .with_sparse_refine_k(32)
                .with_sparse_refine_layers(1);
            let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(8210)).unwrap();
            randomize_sparse(m.head.sparse.as_ref().unwrap(), &mut Rng::seed(8211));
            m.head.o2o_detach = o2o_detach;
            m.to_device(dev).unwrap();
            m.train();
            let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
            let gs = with_autocast(amp, || {
                let out = m.forward(&x).unwrap();
                let (ob, oc) = out.o2o.as_ref().expect("o2o branch");
                let loss = ob
                    .to_dtype(DType::F32)
                    .unwrap()
                    .square()
                    .unwrap()
                    .mean_all()
                    .unwrap()
                    .add(&oc.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
                    .unwrap();
                loss.backward().unwrap()
            });
            let stem_w = &m.backbone.as_cnn().unwrap().stem.conv.conv.weight;
            let sp = m.head.sparse.as_ref().unwrap();
            if o2o_detach {
                assert!(gs.get(stem_w).is_none(), "{tag} o2o_detach=true leaked grad into backbone stem");
            } else {
                let sv = f32v(gs.get(stem_w).expect("o2o_detach=false backbone grad"));
                assert!(sv.iter().all(|v| v.is_finite()) && sv.iter().any(|v| v.abs() > 1e-10));
            }
            // Sparse refiner's own projections & delta heads ALWAYS get gradients from O2O.
            for (name, p) in sp.named_parameters() {
                if name.starts_with("delta_iou") {
                    continue;
                }
                let gv = f32v(gs.get(&p).unwrap_or_else(|| panic!("{tag} missing {name}")));
                assert!(
                    gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 1e-10),
                    "{tag} {name}"
                );
            }
        }
    }

    // 2. 16-replay bitwise determinism of `SparseQueryRefiner` backward on RTX (F32 & AMP)
    //    with heavy bilinear tap collisions (K=300 on 128x128: P5 is 4x4, P4 is 8x8, P3 is 16x16).
    let cfg_sp = FoloV2Config::new("n", 4)
        .unwrap()
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_sparse_refine_k(300)
        .with_sparse_refine_layers(1);
    let mut m_gpu = FoloV2Model::with_rng(cfg_sp, &mut Rng::seed(8220)).unwrap();
    randomize_sparse(m_gpu.head.sparse.as_ref().unwrap(), &mut Rng::seed(8221));
    m_gpu.to_device(dev).unwrap();
    m_gpu.eval();
    let x_det = Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let (pyr_base, bx_base, cx_base, ix_base) = with_no_grad(|| {
        let pyr = m_gpu.forward_features(&x_det).unwrap();
        let (bx, cx, ix) = m_gpu.head.forward([&pyr[0], &pyr[1], &pyr[2]]).unwrap();
        (pyr, bx, cx, ix.unwrap())
    });
    let sp_gpu = m_gpu.head.sparse.as_ref().unwrap();
    for &(tag, amp) in
        if ctx.caps().shader_f16 { &[("F32", false), ("AMP", true)][..] } else { &[("F32", false)] }
    {
        let mut hashes = HashSet::new();
        for _ in 0..16 {
            let p3 = pyr_base[0].detach().requires_grad_();
            let p4 = pyr_base[1].detach().requires_grad_();
            let p5 = pyr_base[2].detach().requires_grad_();
            let bx = bx_base.detach().requires_grad_();
            let cx = cx_base.detach().requires_grad_();
            let ix = ix_base.detach().requires_grad_();
            let gs = with_autocast(amp, || {
                let (rb, rc, ri) = sp_gpu.refine([&p3, &p4, &p5], &bx, &cx, Some(&ix), 128, 128).unwrap();
                let loss = rb
                    .to_dtype(DType::F32)
                    .unwrap()
                    .square()
                    .unwrap()
                    .mean_all()
                    .unwrap()
                    .add(&rc.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
                    .unwrap()
                    .add(&ri.unwrap().to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
                    .unwrap();
                loss.backward().unwrap()
            });
            let mut all_bits = Vec::new();
            for t in [&p3, &p4, &p5, &bx, &cx, &ix] {
                all_bits.extend(bits_of(gs.get(t).unwrap()));
            }
            for (_, p) in sp_gpu.named_parameters() {
                all_bits.extend(bits_of(gs.get(&p).unwrap()));
            }
            hashes.insert(hash_bits(&all_bits));
        }
        assert_eq!(hashes.len(), 1, "SparseQueryRefiner {tag}: expected 1/16 hashes, got {}", hashes.len());
    }

    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn sparse_refine_gpu_cnn_and_vit_two_update_resume_bit_exact() {
    let Some((dev, ctx)) = hardware_gpu() else { return };
    let tmp = TestDir::new("folo-sparse-gpu-resume");
    let classes = ["circle", "square"];

    // AMP Trainer runs require `request_tensor_cores()` + `gpu_lock()` and are covered alongside
    // the F32 runs here in `tests/gpu/train_amp.rs::gpu_amp_sparse_refine_cnn_and_vit_two_update_resume_bit_exact`.
    let runs: [(&str, Option<&str>, bool); 2] = [("cnn-f32", None, false), ("vit-f32", Some("vit_t"), false)];

    for (tag, vit_bb, amp) in runs {
        let train_ds = tiny_synth_dataset(4, &classes, 64, 91);
        let val_ds = tiny_synth_dataset(2, &classes, 64, 92);
        let td =
            TrainData { train: train_ds, val: val_ds, classes: classes.iter().map(|&s| s.into()).collect() };
        let mut cfg = TrainConfig::for_arch("folo2-n");
        cfg.epochs = 2;
        cfg.batch = 2;
        cfg.nbs = 2;
        cfg.imgsz = 64;
        cfg.workers = 0;
        cfg.seed = 42;
        cfg.device = "gpu:0".into();
        cfg.amp = amp;
        cfg.head = HeadMode::O2o;
        cfg.v2_iou_head = Some(true);
        cfg.v2_sparse_refine_k = Some(32);
        cfg.v2_sparse_refine_layers = Some(1);
        cfg.v2_vit_backbone = vit_bb.map(String::from);
        cfg.warmup_epochs = 0.0;
        cfg.lr0 = 0.002;
        cfg.augment = folo_data::augment::AugmentConfig::none();

        let dir_cont = tmp.join(format!("{tag}-cont"));
        let mut cont = Trainer::new(
            cfg.clone(),
            td.clone(),
            TrainOptions { run_dir: Some(dir_cont.clone()), ..TrainOptions::default() },
        )
        .unwrap();
        assert_eq!(cont.device(), dev);
        let sc = cont.run().unwrap();
        assert_eq!((sc.status, sc.epochs_completed), (RunStatus::Completed, 2), "{tag} cont");
        assert!(cont.schedule().step() >= 2, "{tag}: expected >= 2 optimizer updates");
        let path_cont = dir_cont.join("weights/final_cont.folo");
        cont.save_checkpoint(&path_cont).unwrap();

        let dir_part = tmp.join(format!("{tag}-part"));
        let mut part = Trainer::new(
            cfg,
            td.clone(),
            TrainOptions {
                run_dir: Some(dir_part.clone()),
                after_epoch: Some(Box::new(StopAfterEpoch(1))),
                ..TrainOptions::default()
            },
        )
        .unwrap();
        let sp = part.run().unwrap();
        assert_eq!((sp.status, sp.epochs_completed), (RunStatus::Stopped, 1), "{tag} part");
        let ckpt1 = dir_part.join("weights/epoch1.folo");
        part.save_checkpoint(&ckpt1).unwrap();

        let mut res = Trainer::resume(
            &ckpt1,
            td,
            TrainOptions::default(),
            ResumeOverrides { device: Some("gpu:0".into()), ..Default::default() },
        )
        .unwrap();
        assert_eq!((res.device(), res.epochs_completed()), (dev, 1));
        assert_eq!(res.run().unwrap().epochs_completed, 2, "{tag} resumed");
        let path_res = dir_part.join("weights/final_res.folo");
        res.save_checkpoint(&path_res).unwrap();

        let (bytes_cont, bytes_res) = (ckpt_all_bytes(&path_cont), ckpt_all_bytes(&path_res));
        assert_eq!(bytes_cont.len(), bytes_res.len(), "{tag}: tensor count");
        for ((na, va), (nb, vb)) in bytes_cont.iter().zip(&bytes_res) {
            assert_eq!(na, nb, "{tag}: tensor name mismatch");
            assert_eq!(
                va, vb,
                "{tag}: tensor `{na}` drifted between uninterrupted and resumed 2-update GPU run"
            );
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
        let mut px_v = Vec::with_capacity(b * k * 9);
        let mut py_v = Vec::with_capacity(b * k * 9);
        for _ in 0..b * k * 9 {
            let ix = (rng.next_u64() as usize % (w_l - 2)) as f32;
            let iy = (rng.next_u64() as usize % (h_l - 2)) as f32;
            px_v.push((ix + rng.uniform(0.2, 0.8) + 0.5) * stride as f32);
            py_v.push((iy + rng.uniform(0.2, 0.8) + 0.5) * stride as f32);
        }
        let px = Tensor::from_vec(px_v, [b, k * 9]).unwrap();
        let py = Tensor::from_vec(py_v, [b, k * 9]).unwrap();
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

        let (fu, pxu, pyu) = (
            feat_c.detach().requires_grad_(),
            px_c.detach().requires_grad_(),
            py_c.detach().requires_grad_(),
        );
        let yu = sample_9pt_level_unfused(&fu, &pxu, &pyu, stride, k).unwrap();
        let gu = yu.backward_with(&up_c).unwrap();

        let (fc, pxc, pyc) = (
            feat_c.detach().requires_grad_(),
            px_c.detach().requires_grad_(),
            py_c.detach().requires_grad_(),
        );
        let yc = sample_9pt_level(&fc, &pxc, &pyc, stride, k).unwrap();
        let gc = yc.backward_with(&up_c).unwrap();

        let tag = format!("unfused parity {h_l}x{w_l} s={stride}");
        assert_tensors_close(&yc, &yu, 1e-5, &format!("{tag} cpu fwd"));
        assert_tensors_close(gc.get(&fc).unwrap(), gu.get(&fu).unwrap(), 1e-4, &format!("{tag} cpu df"));
        assert_tensors_close(gc.get(&pxc).unwrap(), gu.get(&pxu).unwrap(), 1e-4, &format!("{tag} cpu dpx"));
        assert_tensors_close(gc.get(&pyc).unwrap(), gu.get(&pyu).unwrap(), 1e-4, &format!("{tag} cpu dpy"));

        if let Some((dev, _)) = &gpu {
            let (fg, pxg, pyg) = (
                feat_c.to_device(*dev).unwrap().detach().requires_grad_(),
                px_c.to_device(*dev).unwrap().detach().requires_grad_(),
                py_c.to_device(*dev).unwrap().detach().requires_grad_(),
            );
            let yg = sample_9pt_level(&fg, &pxg, &pyg, stride, k).unwrap();
            let gg = yg.backward_with(&up_c.to_device(*dev).unwrap()).unwrap();
            assert_tensors_close(&yg, &yu, 1e-5, &format!("{tag} gpu fwd"));
            assert_tensors_close(gg.get(&fg).unwrap(), gu.get(&fu).unwrap(), 1e-4, &format!("{tag} gpu df"));
            assert_tensors_close(
                gg.get(&pxg).unwrap(),
                gu.get(&pxu).unwrap(),
                1e-4,
                &format!("{tag} gpu dpx"),
            );
            assert_tensors_close(
                gg.get(&pyg).unwrap(),
                gu.get(&pyu).unwrap(),
                1e-4,
                &format!("{tag} gpu dpy"),
            );
        }
    }

    // 2b. NaN coordinate 4-way exact parity (CPU + GPU vs unfused), shared-storage px==py CPU lock safety,
    //     F16 unfused fallback promotion, and mismatched-k error parity across CPU and GPU.
    {
        let f_c = Tensor::rand_uniform([1, 4, 4, 4], -1.0, 1.0, &mut rng);
        let mut px_v = vec![12.0f32; 9];
        let mut py_v = vec![10.0f32; 9];
        px_v[1] = f32::NAN;
        py_v[2] = f32::NAN;
        px_v[3] = f32::NAN;
        py_v[3] = f32::NAN;
        let px_c = Tensor::from_vec(px_v, [1, 9]).unwrap();
        let py_c = Tensor::from_vec(py_v, [1, 9]).unwrap();
        let up_c = Tensor::rand_uniform([1, 1, 36], -0.8, 0.8, &mut rng);

        let (fu, pxu, pyu) =
            (f_c.detach().requires_grad_(), px_c.detach().requires_grad_(), py_c.detach().requires_grad_());
        let yu = sample_9pt_level_unfused(&fu, &pxu, &pyu, 8, 1).unwrap();
        let gu = yu.backward_with(&up_c).unwrap();
        let (fc, pxc, pyc) =
            (f_c.detach().requires_grad_(), px_c.detach().requires_grad_(), py_c.detach().requires_grad_());
        let yc = sample_9pt_level(&fc, &pxc, &pyc, 8, 1).unwrap();
        let gc = yc.backward_with(&up_c).unwrap();
        assert_tensors_close(&yc, &yu, 1e-5, "cpu nan fwd");
        assert_tensors_close(gc.get(&fc).unwrap(), gu.get(&fu).unwrap(), 1e-4, "cpu nan df");
        assert_tensors_close(gc.get(&pxc).unwrap(), gu.get(&pxu).unwrap(), 1e-4, "cpu nan dpx");
        assert_tensors_close(gc.get(&pyc).unwrap(), gu.get(&pyu).unwrap(), 1e-4, "cpu nan dpy");
        if let Some((dev, _)) = &gpu {
            let (fg, pxg, pyg) = (
                f_c.to_device(*dev).unwrap().detach().requires_grad_(),
                px_c.to_device(*dev).unwrap().detach().requires_grad_(),
                py_c.to_device(*dev).unwrap().detach().requires_grad_(),
            );
            let yg = sample_9pt_level(&fg, &pxg, &pyg, 8, 1).unwrap();
            let gg = yg.backward_with(&up_c.to_device(*dev).unwrap()).unwrap();
            assert_tensors_close(&yg, &yu, 1e-5, "gpu nan fwd");
            assert_tensors_close(gg.get(&fg).unwrap(), gu.get(&fu).unwrap(), 1e-4, "gpu nan df");
            assert_tensors_close(gg.get(&pxg).unwrap(), gu.get(&pxu).unwrap(), 1e-4, "gpu nan dpx");
            assert_tensors_close(gg.get(&pyg).unwrap(), gu.get(&pyu).unwrap(), 1e-4, "gpu nan dpy");
        }

        // Shared StorageCell (px and py aliased to the same tensor) must not deadlock CPU lock path.
        let shared = px_c.detach().requires_grad_();
        let f_sh = f_c.detach().requires_grad_();
        let g_sh = sample_9pt_level(&f_sh, &shared, &shared, 8, 1).unwrap().backward_with(&up_c).unwrap();
        assert!(g_sh.get(&shared).is_some());

        // F16 unfused fallback promotes feat to F32 without DTypeMismatch.
        let f16 = f_c.to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let y16_u = sample_9pt_level_unfused(&f16, &px_c, &py_c, 8, 1).unwrap();
        assert_eq!(y16_u.dtype(), DType::F32);
        let g16_u = y16_u.backward_with(&up_c).unwrap();
        assert_eq!(g16_u.get(&f16).unwrap().dtype(), DType::F16);

        // Mismatched k fails on both CPU and GPU.
        assert!(sample_9pt_level(&f_c, &px_c, &py_c, 8, 2).is_err());
        if let Some((dev, _)) = &gpu {
            assert!(
                sample_9pt_level(
                    &f_c.to_device(*dev).unwrap(),
                    &px_c.to_device(*dev).unwrap(),
                    &py_c.to_device(*dev).unwrap(),
                    8,
                    2,
                )
                .is_err()
            );
        }
    }

    // 3. Full SparseQueryRefiner + CDN forward & backward GPU vs CPU parity.
    let Some((dev, ctx)) = gpu else { return };
    let sp_cpu = SparseQueryRefiner::new(
        [16, 24, 32],
        [8, 16, 32],
        32,
        2,
        32,
        2,
        4,
        4,
        true,
        &mut Init::new(&mut Rng::seed(8310)),
    )
    .unwrap();
    randomize_sparse(&sp_cpu, &mut Rng::seed(8311));
    let mut sp_gpu = SparseQueryRefiner::new(
        [16, 24, 32],
        [8, 16, 32],
        32,
        2,
        32,
        2,
        4,
        4,
        true,
        &mut Init::new(&mut Rng::seed(8310)),
    )
    .unwrap();
    copy_matching_state(&sp_cpu, &sp_gpu);
    sp_gpu.to_device(dev).unwrap();

    let (b, h, w) = (2usize, 64usize, 64usize);
    let a = 8 * 8 + 4 * 4 + 2 * 2;
    let p3 = Tensor::rand_uniform([b, 16, 8, 8], -0.6, 0.6, &mut rng);
    let p4 = Tensor::rand_uniform([b, 24, 4, 4], -0.6, 0.6, &mut rng);
    let p5 = Tensor::rand_uniform([b, 32, 2, 2], -0.6, 0.6, &mut rng);
    let bx = Tensor::rand_uniform([b, 16, a], -0.5, 0.5, &mut rng);
    let mut cls_d = vec![-2.0f32; b * 4 * a];
    for bi in 0..b {
        for ai in 0..a {
            cls_d[(bi * 4) * a + ai] = if ai < 32 { 2.0 + 0.02 * ai as f32 } else { -2.0 - 0.02 * ai as f32 };
        }
    }
    let cx = Tensor::from_vec(cls_d, [b, 4, a]).unwrap();
    let ix = Tensor::rand_uniform([b, 1, a], -0.5, 0.5, &mut rng);

    let targets = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(6.0, 8.0, 28.0, 30.0), Xyxy::new(32.0, 24.0, 58.0, 56.0)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(10.0, 12.0, 44.0, 48.0)], labels: vec![1], weights: None },
    ];
    let loss_cfg = LossConfig::default();
    let train_ctx = SparseTrainContext {
        want_aux_layers: true,
        cdn: Some(SparseCdnInput {
            targets: &targets,
            cdn_cfg: CdnConfig::with_groups(3),
            loss_cfg: &loss_cfg,
            iou_loss_gain: 0.5,
            cdn_gain: 0.5,
            seed: sparse_cdn_seed(42, 0, 1, 0),
        }),
    };

    let lc: Vec<_> =
        [&p3, &p4, &p5, &bx, &cx, &ix].into_iter().map(|t| t.detach().requires_grad_()).collect();
    let lg: Vec<_> = lc.iter().map(|t| t.to_device(dev).unwrap().detach().requires_grad_()).collect();

    let out_c = sp_cpu
        .refine_with_train([&lc[0], &lc[1], &lc[2]], &lc[3], &lc[4], Some(&lc[5]), h, w, Some(&train_ctx))
        .unwrap();
    let out_g = sp_gpu
        .refine_with_train([&lg[0], &lg[1], &lg[2]], &lg[3], &lg[4], Some(&lg[5]), h, w, Some(&train_ctx))
        .unwrap();

    assert_tensors_close(&out_g.box_raw, &out_c.box_raw, 2e-3, "cdn refiner box");
    assert_tensors_close(&out_g.cls_raw, &out_c.cls_raw, 2e-3, "cdn refiner cls");
    assert_tensors_close(
        out_g.iou_raw.as_ref().unwrap(),
        out_c.iou_raw.as_ref().unwrap(),
        2e-3,
        "cdn refiner iou",
    );
    let cdn_c = out_c.train.cdn_loss.as_ref().expect("cpu cdn_loss");
    let cdn_g = out_g.train.cdn_loss.as_ref().expect("gpu cdn_loss");
    assert_tensors_close(cdn_g, cdn_c, 3e-3, "cdn loss");

    let total_loss = |o: &SparseRefineOutput| {
        o.box_raw
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&o.cls_raw.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&o.iou_raw.as_ref().unwrap().square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(o.train.cdn_loss.as_ref().unwrap())
            .unwrap()
    };
    let gc = total_loss(&out_c).backward().unwrap();
    let gg = total_loss(&out_g).backward().unwrap();
    for i in 0..6 {
        assert_tensors_close(gg.get(&lg[i]).unwrap(), gc.get(&lc[i]).unwrap(), 5e-3, &format!("cdn in[{i}]"));
    }
    for ((name, pc), (_, pg)) in sp_cpu.named_parameters().into_iter().zip(sp_gpu.named_parameters()) {
        assert_tensors_close(gg.get(&pg).unwrap(), gc.get(&pc).unwrap(), 5e-3, &format!("cdn param.{name}"));
    }
    assert!(ctx.kernels_without_registry().is_empty());
}

#[test]
fn sparse_refine_layer_fused_geo_bias_gpu_parity_and_dispatch_collapse() {
    // A private context, so the dispatch traces below do not record tests running on the shared one.
    let Ok(ctx) = folo_gpu::GpuContext::new() else { return };
    if ctx.summary().device_type == "Cpu" {
        return;
    }
    let dev = Device::Gpu(25);
    folo_gpu::register(ctx.clone(), dev).unwrap();
    let mut rng = Rng::seed(8401);

    // 1. Direct `SparseRefineLayer::forward_with_boxes_and_mask` GPU vs unfused CPU parity
    //    across `heads = 4` (`folo2-m`) and `heads = 6` (`folo2-l`), with and without CDN mask.
    for &(d_q, heads, with_mask) in &[(64usize, 4usize, false), (192, 6, true)] {
        let (b, n) = (2usize, 18usize);
        let blk_cpu = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(8410))).unwrap();
        with_no_grad(|| {
            copy_uniform(&blk_cpu.gamma1, -0.25, 0.25, &mut rng);
            copy_uniform(&blk_cpu.gamma2, -0.25, 0.25, &mut rng);
        });
        let mut blk_gpu = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(8410))).unwrap();
        copy_matching_state(&blk_cpu, &blk_gpu);
        blk_gpu.to_device(dev).unwrap();

        let q_c = Tensor::rand_uniform([b, n, d_q], -0.8, 0.8, &mut rng);
        let mut bv = Vec::with_capacity(b * n * 4);
        for k in 0..b * n {
            let x1 = rng.uniform(0.0, 480.0);
            let y1 = rng.uniform(0.0, 480.0);
            let (x2, y2) = if k % 9 == 0 {
                (x1, y1) // degenerate zero-size box
            } else {
                (x1 + rng.uniform(4.0, 120.0), y1 + rng.uniform(4.0, 120.0))
            };
            bv.extend_from_slice(&[x1, y1, x2, y2]);
        }
        let bx_c = Tensor::from_vec(bv, [b, n, 4]).unwrap();
        let mask_c = with_mask.then(|| {
            let mut m = vec![CDN_ATTN_MASK_VALUE; b * n * n];
            for bi in 0..b {
                for i in 0..n {
                    for j in 0..n {
                        if (i / 6) == (j / 6) {
                            m[(bi * n + i) * n + j] = 0.0;
                        }
                    }
                }
            }
            Tensor::from_vec(m, [b, 1, n, n]).unwrap()
        });
        let up_c = Tensor::randn([b, n, d_q], 0.0, 0.4, &mut rng);

        let (qc, bxc) = (q_c.detach().requires_grad_(), bx_c.detach().requires_grad_());
        let yc = blk_cpu.forward_with_boxes_and_mask(&qc, &bxc, mask_c.as_ref()).unwrap();
        let gc = yc.backward_with(&up_c).unwrap();

        let (qg, bxg) = (
            q_c.to_device(dev).unwrap().detach().requires_grad_(),
            bx_c.to_device(dev).unwrap().detach().requires_grad_(),
        );
        let mask_g = mask_c.as_ref().map(|m| m.to_device(dev).unwrap());
        let yg = blk_gpu.forward_with_boxes_and_mask(&qg, &bxg, mask_g.as_ref()).unwrap();
        let gg = yg.backward_with(&up_c.to_device(dev).unwrap()).unwrap();

        let tag = format!("dq={d_q} h={heads} mask={with_mask}");
        assert_tensors_close(&yg, &yc, 5e-4, &format!("{tag} fwd"));
        assert_tensors_close(gg.get(&qg).unwrap(), gc.get(&qc).unwrap(), 1e-3, &format!("{tag} dq"));
        assert_tensors_close(gg.get(&bxg).unwrap(), gc.get(&bxc).unwrap(), 1e-3, &format!("{tag} dbox"));
        for ((name, pc), (_, pg)) in blk_cpu.named_parameters().into_iter().zip(blk_gpu.named_parameters()) {
            assert_tensors_close(gg.get(&pg).unwrap(), gc.get(&pc).unwrap(), 2e-3, &format!("{tag} {name}"));
        }
    }

    // 2. Dispatch-count collapse at B=2, N=300 (exceeds GEO_MLP_MAX_ROWS = 65_520):
    //    fused `try_geo_bias_from_boxes` runs in 1 dispatch vs >= 30 unfused dispatches.
    let mut blk_g = SparseRefineLayer::new(128, 4, &mut Init::new(&mut Rng::seed(8420))).unwrap();
    blk_g.to_device(dev).unwrap();
    let bx_big =
        Tensor::rand_uniform([2, 300, 4], 10.0, 500.0, &mut rng).to_device(dev).unwrap().requires_grad_();
    ctx.trace_begin();
    let y_fus = blk_g.try_geo_bias_from_boxes(&bx_big).unwrap().expect("fused GPU geo bias");
    let fus_ops = ctx.trace_end();
    assert_eq!(
        fus_ops.iter().map(|o| o.name).collect::<Vec<_>>(),
        vec!["sparse_geo_bias_fwd"],
        "expected single fused forward dispatch"
    );
    let up_big = Tensor::full_with([2, 4, 300, 300], 0.01, DType::F32, dev).unwrap();
    ctx.trace_begin();
    let _g_fus = y_fus.backward_with_consuming(&up_big).unwrap();
    let bwd_ops = ctx.trace_end();
    assert_eq!(
        bwd_ops.iter().map(|o| o.name).collect::<Vec<_>>(),
        vec![
            "sparse_geo_bias_bwd_boxes",
            "sparse_geo_bias_bwd_params_part",
            "sparse_geo_bias_bwd_params_reduce",
        ],
        "expected 3 fused backward dispatches"
    );
    assert!(ctx.kernels_without_registry().is_empty());
}
