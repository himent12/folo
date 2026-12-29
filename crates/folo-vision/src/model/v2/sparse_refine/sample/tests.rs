//! Bounded concurrency, FIFO Rayon queued-writer, saved-generation integrity, and AB-BA lock-order
//! regression tests for CPU [`super::sample_9pt_level`].

use std::sync::mpsc;
use std::time::Duration;

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, no_grad};

use super::cpu::PAR_ELEMS_THRESHOLD;
use super::sample_9pt_level;

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()
}

fn deep_copy(t: &Tensor) -> Tensor {
    Tensor::from_vec(t.to_vec::<f32>().unwrap(), t.shape().clone()).unwrap()
}

#[test]
fn sample_9pt_cpu_fifo_queued_writer_concurrent_and_reverse_scale_many_no_deadlock() {
    let mut rng = Rng::seed(8411);
    // B=2, d_s=32, K=64 -> 2 * 64 * 9 * 32 = 36,864 >= PAR_ELEMS_THRESHOLD (hits parallel fwd & bwd).
    let (b, d_s, h, w, k, stride) = (2usize, 32usize, 4usize, 4usize, 64usize, 8u32);
    assert!(b * k * 9 * d_s >= PAR_ELEMS_THRESHOLD);
    let feat_0 = Tensor::rand_uniform([b, d_s, h, w], -1.0, 1.0, &mut rng);
    let px_0 = Tensor::rand_uniform([b, k * 9], -2.0, 34.0, &mut rng);
    let py_0 = Tensor::rand_uniform([b, k * 9], -2.0, 34.0, &mut rng);
    let up_0 = Tensor::rand_uniform([b, k, 9 * d_s], -0.8, 0.8, &mut rng);

    let feat_after = feat_0.mul_scalar(-2.0).unwrap();
    let up_after = up_0.mul_scalar(-2.0).unwrap();
    let (y_before, y_after) = folo_core::with_no_grad(|| {
        (
            bits(&sample_9pt_level(&feat_0, &px_0, &py_0, stride, k).unwrap()),
            bits(&sample_9pt_level(&feat_after, &px_0, &py_0, stride, k).unwrap()),
        )
    });
    assert_ne!(y_before, y_after);

    let grad_bits = |up: &Tensor| {
        let (f, px, py) = (
            deep_copy(&feat_0).requires_grad_(),
            deep_copy(&px_0).requires_grad_(),
            deep_copy(&py_0).requires_grad_(),
        );
        let gs = sample_9pt_level(&f, &px, &py, stride, k).unwrap().backward_with(up).unwrap();
        (bits(gs.get(&f).unwrap()), bits(gs.get(&px).unwrap()), bits(gs.get(&py).unwrap()))
    };
    let (gb_before, gb_after) = (grad_bits(&up_0), grad_bits(&up_after));
    assert_ne!(gb_before, gb_after);

    // 1. 1-worker breadth-first FIFO Rayon pool with queued writers:
    //    (a) F32 forward; (b) large F16 [2, 32, 32, 32] (65,536 >= 32,768 elems) forward + copy_from;
    //    (c) backward with upstream-only mutation (tear-free retry permitted).
    let f16_large = Tensor::rand_uniform([b, d_s, 32, 32], -1.0, 1.0, &mut rng).to_dtype(DType::F16).unwrap();
    let f16_large_after =
        f16_large.to_dtype(DType::F32).unwrap().mul_scalar(-2.0).unwrap().to_dtype(DType::F16).unwrap();
    let (y16_before, y16_after) = folo_core::with_no_grad(|| {
        (
            bits(&sample_9pt_level(&f16_large, &px_0, &py_0, stride, k).unwrap()),
            bits(&sample_9pt_level(&f16_large_after, &px_0, &py_0, stride, k).unwrap()),
        )
    });
    assert_ne!(y16_before, y16_after);

    #[allow(deprecated)]
    let fifo = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
    let (tx_f, rx_f) = mpsc::channel();
    let (f_fifo, fb_fifo, px_fifo, py_fifo, up_fifo) =
        (deep_copy(&feat_0), deep_copy(&feat_0), deep_copy(&px_0), deep_copy(&py_0), deep_copy(&up_0));
    fifo.spawn(move || {
        let (y_got, _) = rayon::join(
            || folo_core::with_no_grad(|| sample_9pt_level(&f_fifo, &px_fifo, &py_fifo, stride, k).unwrap()),
            || {
                let _g = no_grad();
                f_fifo.mul_scalar_assign(-2.0).unwrap();
            },
        );
        let (y16_got, _) = rayon::join(
            || {
                folo_core::with_no_grad(|| {
                    sample_9pt_level(&f16_large, &px_fifo, &py_fifo, stride, k).unwrap()
                })
            },
            || {
                let _g = no_grad();
                f16_large.copy_from(&f16_large_after).unwrap();
            },
        );
        let (fb, pxb, pyb) = (
            fb_fifo.requires_grad_(),
            deep_copy(&px_fifo).requires_grad_(),
            deep_copy(&py_fifo).requires_grad_(),
        );
        let y_bwd = sample_9pt_level(&fb, &pxb, &pyb, stride, k).unwrap();
        let (g_got, _) = rayon::join(
            || {
                let gs = y_bwd.backward_with(&up_fifo).unwrap();
                (bits(gs.get(&fb).unwrap()), bits(gs.get(&pxb).unwrap()), bits(gs.get(&pyb).unwrap()))
            },
            || {
                let _g = no_grad();
                up_fifo.mul_scalar_assign(-2.0).unwrap();
            },
        );
        let _ = tx_f.send((bits(&y_got), bits(&y16_got), g_got));
    });
    let (fifo_y, fifo_y16, fifo_g) =
        rx_f.recv_timeout(Duration::from_secs(5)).expect("1-worker FIFO Rayon pool deadlocked");
    assert!(fifo_y == y_before || fifo_y == y_after, "FIFO F32 forward produced a torn snapshot");
    assert!(
        fifo_y16 == y16_before || fifo_y16 == y16_after,
        "FIFO F16 [2,32,32,32] produced a torn snapshot"
    );
    assert!(fifo_g == gb_before || fifo_g == gb_after, "FIFO backward produced a torn/double-counted grad");

    // 2. Saved-input mutations MUST fail with ModifiedInPlace under our backward guard (even when an
    //    unversioned write like `scale_many_` bypasses core's pre-check): F32 parallel, F16 parallel,
    //    zero-dim K=0, and small serial paths, plus concurrent OS-thread `px.fill_assign(12.0)`.
    {
        let (s1, s2) = (Tensor::full([1], 1.0), Tensor::full([1], 1.0));
        // (a) F32 parallel (outside Rayon), (b) F16 parallel, (c) K=0 zero-dim, (d) small serial.
        for &(tag, f_dt, h_c, w_c, k_c) in &[
            ("f32_par", DType::F32, 4usize, 4usize, k),
            ("f16_par", DType::F16, 32, 32, k),
            ("zero_k", DType::F32, 4, 4, 0),
            ("small_serial", DType::F32, 4, 4, 2),
        ] {
            let f_raw = Tensor::rand_uniform([b, d_s, h_c, w_c], -1.0, 1.0, &mut rng);
            let f_t = if f_dt == DType::F32 {
                f_raw.requires_grad_()
            } else {
                f_raw.to_dtype(DType::F16).unwrap().requires_grad_()
            };
            let px_t = Tensor::full([b, k_c * 9], 4.0).requires_grad_();
            let py_t = Tensor::full([b, k_c * 9], 4.0).requires_grad_();
            let up_t = Tensor::full([b, k_c, 9 * d_s], 1.0);
            let y_t = sample_9pt_level(&f_t, &px_t, &py_t, stride, k_c).unwrap();
            folo_core::with_no_grad(|| {
                let target = if k_c > 0 { px_t.detach() } else { f_t.detach() };
                if f_dt == DType::F32 || k_c > 0 {
                    let _ = Tensor::scale_many_(&[&target], &s1, &s2).unwrap();
                }
            });
            let res = y_t.backward_with(&up_t);
            assert!(
                matches!(res, Err(CoreError::ModifiedInPlace { .. })),
                "{tag}: unversioned write to saved input must fail with ModifiedInPlace, got {res:?}"
            );
        }

        // (e) Concurrent OS-thread `pxb.fill_assign(12.0)` racing with parallel backward (outside Rayon):
        //     must never silently accumulate `d_feat` into column 1.
        let fb_m = deep_copy(&feat_0).requires_grad_();
        let pxb_m = Tensor::full([b, k * 9], 4.0).requires_grad_();
        let pyb_m = Tensor::full([b, k * 9], 4.0).requires_grad_();
        let up_ones = Tensor::full([b, k, 9 * d_s], 1.0);
        let y_m = sample_9pt_level(&fb_m, &pxb_m, &pyb_m, stride, k).unwrap();
        let px_w = pxb_m.detach();
        let writer = std::thread::spawn(move || {
            let _g = no_grad();
            px_w.fill_assign(12.0).unwrap();
        });
        let res = y_m.backward_with(&up_ones);
        writer.join().unwrap();
        match res {
            Ok(gs) => {
                let df = gs.get(&fb_m).unwrap().to_vec::<f32>().unwrap();
                assert_eq!(df[1], 0.0, "parallel backward leaked mutated column 1 gradient");
            }
            Err(CoreError::ModifiedInPlace { .. }) => {}
            Err(e) => panic!("unexpected concurrent saved-mutation error: {e:?}"),
        }
    }

    // 3. Reversed writer-first nested FIFO join: `up_fifo.mul_scalar_assign(-2.0)` holds the write
    //    lock across Rayon; nested backward must return a clean bounded contention error (no hang).
    let (tx_rev, rx_rev) = mpsc::channel();
    let fb_r = deep_copy(&feat_0).requires_grad_();
    let pxb_r = deep_copy(&px_0).requires_grad_();
    let pyb_r = deep_copy(&py_0).requires_grad_();
    let y_r = sample_9pt_level(&fb_r, &pxb_r, &pyb_r, stride, k).unwrap();
    let up_r = deep_copy(&up_0);
    #[allow(deprecated)]
    let fifo_rev = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
    fifo_rev.spawn(move || {
        let (_, res) = rayon::join(
            || {
                let _g = no_grad();
                up_r.mul_scalar_assign(-2.0).unwrap();
            },
            || y_r.backward_with(&up_r),
        );
        let _ = tx_rev.send(res.map(|_| ()));
    });
    let rev_res = rx_rev.recv_timeout(Duration::from_secs(5)).expect("reversed writer-first FIFO deadlocked");
    assert!(
        matches!(rev_res, Err(CoreError::Backend { backend: "cpu", .. })),
        "reversed writer-first nested FIFO join must return clean Backend timeout error, got {rev_res:?}"
    );

    // 4. Concurrent writer above PAR_ELEMS_THRESHOLD: parallel forward on 2-worker Rayon pool, and
    //    real parallel backward from a non-Rayon OS thread (tear-free upstream-only retry).
    let pool2 = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let (f2, px2, py2, up2) = (deep_copy(&feat_0), deep_copy(&px_0), deep_copy(&py_0), deep_copy(&up_0));
    let y2 = pool2.install(|| {
        let (y_res, _) = rayon::join(
            || folo_core::with_no_grad(|| sample_9pt_level(&f2, &px2, &py2, stride, k).unwrap()),
            || {
                let _g = no_grad();
                f2.mul_scalar_assign(-2.0).unwrap();
            },
        );
        bits(&y_res)
    });
    assert!(y2 == y_before || y2 == y_after, "2-worker forward produced a torn snapshot");

    let (fb2, pxb2, pyb2) = (
        deep_copy(&feat_0).requires_grad_(),
        deep_copy(&px2).requires_grad_(),
        deep_copy(&py2).requires_grad_(),
    );
    let yb2 = sample_9pt_level(&fb2, &pxb2, &pyb2, stride, k).unwrap();
    let up2_w = up2.clone();
    let up_writer = std::thread::spawn(move || {
        let _g = no_grad();
        up2_w.mul_scalar_assign(-2.0).unwrap();
    });
    let gs2 = yb2.backward_with(&up2).unwrap();
    up_writer.join().unwrap();
    let g2 = (bits(gs2.get(&fb2).unwrap()), bits(gs2.get(&pxb2).unwrap()), bits(gs2.get(&pyb2).unwrap()));
    assert!(g2 == gb_before || g2 == gb_after, "parallel backward produced a torn/double-counted grad");

    // 5. Reverse-order AB-BA `Tensor::scale_many_` writer against parallel CPU fwd & bwd.
    let (tx_ab, rx_ab) = mpsc::channel();
    let (f_ab, px_ab, py_ab, up_ab) =
        (deep_copy(&feat_0), deep_copy(&px_0), deep_copy(&py_0), deep_copy(&up_0));
    std::thread::spawn(move || {
        let (fw, pxw, pyw, upw) = (f_ab.clone(), px_ab.clone(), py_ab.clone(), up_ab.clone());
        let (s1, s2) = (Tensor::full([1], 1.0), Tensor::full([1], 1.0));
        let writer = std::thread::spawn(move || {
            let _g = no_grad();
            for _ in 0..30 {
                let _ = Tensor::scale_many_(&[&pyw, &pxw, &fw], &s1, &s2).unwrap();
                let _ = Tensor::scale_many_(&[&fw, &pyw, &pxw, &upw], &s1, &s2).unwrap();
            }
        });
        let (fl, pxl, pyl) = (f_ab.requires_grad_(), px_ab.requires_grad_(), py_ab.requires_grad_());
        for _ in 0..20 {
            let y = sample_9pt_level(&fl, &pxl, &pyl, stride, k).unwrap();
            match y.backward_with(&up_ab) {
                Ok(gs) => {
                    assert!(gs.get(&fl).is_some() && gs.get(&pxl).is_some() && gs.get(&pyl).is_some());
                }
                Err(CoreError::ModifiedInPlace { .. }) => {}
                Err(e) => panic!("unexpected CPU AB-BA backward error: {e:?}"),
            }
        }
        writer.join().unwrap();
        let _ = tx_ab.send(());
    });
    rx_ab.recv_timeout(Duration::from_secs(5)).expect("CPU AB-BA deadlock against reverse scale_many_");
}

#[test]
fn sample_9pt_cpu_fifo_does_not_leak_no_grad_to_sibling_task() {
    let mut rng = Rng::seed(8422);
    // B=2, d_s=32, K=64 -> 36,864 >= PAR_ELEMS_THRESHOLD (enters Rayon forward loop).
    let (b, d_s, h, w, k, stride) = (2usize, 32usize, 4usize, 4usize, 64usize, 8u32);
    assert!(b * k * 9 * d_s >= PAR_ELEMS_THRESHOLD);
    let feat = Tensor::rand_uniform([b, d_s, h, w], -1.0, 1.0, &mut rng).requires_grad_();
    let feat_f16 = Tensor::rand_uniform([b, d_s, 32, 32], -1.0, 1.0, &mut rng)
        .to_dtype(DType::F16)
        .unwrap()
        .requires_grad_();
    let px = Tensor::rand_uniform([b, k * 9], -2.0, 34.0, &mut rng).requires_grad_();
    let py = Tensor::rand_uniform([b, k * 9], -2.0, 34.0, &mut rng).requires_grad_();
    let x_sib = Tensor::from_vec(vec![1.5f32, -2.5, 3.0, 4.0], [4]).unwrap().requires_grad_();
    let x_sib16 = Tensor::from_vec(vec![-1.0f32, 2.0, -3.5, 0.5], [4]).unwrap().requires_grad_();

    #[allow(deprecated)]
    let fifo = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
    let (tx, rx) = mpsc::channel();
    fifo.spawn(move || {
        let (sample_out, sib_out) =
            rayon::join(|| sample_9pt_level(&feat, &px, &py, stride, k).unwrap(), || x_sib.square().unwrap());
        let (sample16_out, sib16_out) = rayon::join(
            || sample_9pt_level(&feat_f16, &px, &py, stride, k).unwrap(),
            || x_sib16.square().unwrap(),
        );
        assert!(sample_out.requires_grad() && sample16_out.requires_grad());
        let check = |out: &Tensor, leaf: &Tensor| {
            let req = out.requires_grad();
            let grad = req.then(|| {
                out.sum_all().unwrap().backward().unwrap().get(leaf).unwrap().to_vec::<f32>().unwrap()
            });
            (req, grad)
        };
        let _ = tx.send((check(&sib_out, &x_sib), check(&sib16_out, &x_sib16)));
    });
    let ((sib_req, sib_grad), (sib16_req, sib16_grad)) =
        rx.recv_timeout(Duration::from_secs(5)).expect("FIFO sibling test timed out");
    assert!(sib_req, "queued FIFO sibling (F32) lost its autograd graph");
    assert_eq!(sib_grad.unwrap(), vec![3.0f32, -5.0, 6.0, 8.0]);
    assert!(sib16_req, "queued FIFO sibling (F16) lost its autograd graph");
    assert_eq!(sib16_grad.unwrap(), vec![-2.0f32, 4.0, -7.0, 1.0]);

    // Backward FIFO sibling autograd retention: F32, F16, and zero-dim K=0 with warm >64K pool buffer.
    let fb_f32 = Tensor::rand_uniform([b, d_s, h, w], -1.0, 1.0, &mut rng).requires_grad_();
    let pxb_f32 = Tensor::rand_uniform([b, k * 9], -2.0, 34.0, &mut rng).requires_grad_();
    let pyb_f32 = Tensor::rand_uniform([b, k * 9], -2.0, 34.0, &mut rng).requires_grad_();
    let up_f32 = Tensor::rand_uniform([b, k, 9 * d_s], -0.5, 0.5, &mut rng);
    let y_bwd_f32 = sample_9pt_level(&fb_f32, &pxb_f32, &pyb_f32, stride, k).unwrap();

    let fb_f16 = Tensor::rand_uniform([b, d_s, 32, 32], -1.0, 1.0, &mut rng)
        .to_dtype(DType::F16)
        .unwrap()
        .requires_grad_();
    let pxb_f16 = Tensor::rand_uniform([b, k * 9], -2.0, 200.0, &mut rng).requires_grad_();
    let pyb_f16 = Tensor::rand_uniform([b, k * 9], -2.0, 200.0, &mut rng).requires_grad_();
    let y_bwd_f16 = sample_9pt_level(&fb_f16, &pxb_f16, &pyb_f16, stride, k).unwrap();

    let fb_zero = Tensor::rand_uniform([2, 32, 32, 64], -1.0, 1.0, &mut rng).requires_grad_();
    let px_zero = Tensor::from_vec(Vec::<f32>::new(), [2, 0]).unwrap().requires_grad_();
    let py_zero = Tensor::from_vec(Vec::<f32>::new(), [2, 0]).unwrap().requires_grad_();
    let up_zero = Tensor::from_vec(Vec::<f32>::new(), [2, 0, 9 * 32]).unwrap();
    let y_bwd_zero = sample_9pt_level(&fb_zero, &px_zero, &py_zero, stride, 0).unwrap();

    let xb_sib = Tensor::from_vec(vec![1.5f32, -2.5, 3.0, 4.0], [4]).unwrap().requires_grad_();
    let xb_sib16 = Tensor::from_vec(vec![-1.0f32, 2.0, -3.5, 0.5], [4]).unwrap().requires_grad_();
    let xb_sib0 = Tensor::from_vec(vec![2.0f32, -1.5, 0.5, -3.0], [4]).unwrap().requires_grad_();

    #[allow(deprecated)]
    let fifo_bwd = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
    let (tx_b, rx_b) = mpsc::channel();
    fifo_bwd.spawn(move || {
        let (gs_f32, sib_b) =
            rayon::join(|| y_bwd_f32.backward_with(&up_f32).unwrap(), || xb_sib.square().unwrap());
        let (gs_f16, sib_b16) =
            rayon::join(|| y_bwd_f16.backward_with(&up_f32).unwrap(), || xb_sib16.square().unwrap());
        // Warm this worker's TLS CPU buffer pool with a 131,072-float (> 65,536) buffer right before
        // the zero-size join so `Tensor::zeros` would hit `alloc_filled`'s Rayon `par_chunks_mut`.
        {
            let warm = Tensor::from_vec(vec![1.0f32; 2 * 32 * 32 * 64], [2, 32, 32, 64]).unwrap();
            drop(warm);
        }
        let (gs_zero, sib_b0) =
            rayon::join(|| y_bwd_zero.backward_with(&up_zero).unwrap(), || xb_sib0.square().unwrap());
        assert!(
            gs_f32.get(&fb_f32).is_some() && gs_f16.get(&fb_f16).is_some() && gs_zero.get(&fb_zero).is_some()
        );
        let check = |out: &Tensor, leaf: &Tensor| {
            let req = out.requires_grad();
            let grad = req.then(|| {
                out.sum_all().unwrap().backward().unwrap().get(leaf).unwrap().to_vec::<f32>().unwrap()
            });
            (req, grad)
        };
        let _ = tx_b.send((check(&sib_b, &xb_sib), check(&sib_b16, &xb_sib16), check(&sib_b0, &xb_sib0)));
    });
    let ((b_req, b_grad), (b16_req, b16_grad), (b0_req, b0_grad)) =
        rx_b.recv_timeout(Duration::from_secs(5)).expect("FIFO backward sibling test timed out");
    assert!(b_req, "queued FIFO backward sibling (F32) lost its autograd graph");
    assert_eq!(b_grad.unwrap(), vec![3.0f32, -5.0, 6.0, 8.0]);
    assert!(b16_req, "queued FIFO backward sibling (F16) lost its autograd graph");
    assert_eq!(b16_grad.unwrap(), vec![-2.0f32, 4.0, -7.0, 1.0]);
    assert!(b0_req, "queued FIFO backward sibling (K=0 zero-dim) lost its autograd graph");
    assert_eq!(b0_grad.unwrap(), vec![4.0f32, -3.0, 1.0, -6.0]);
}
