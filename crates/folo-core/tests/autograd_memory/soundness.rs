//! Soundness and edge-case tests for storage-free `GraphEdge` and `backward_consuming`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::backend::register_backend;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Error, Result, Tensor, autocast, is_grad_enabled, with_no_grad};

use super::{TrackingBackend, UnaryCase, assert_bit_exact};

#[test]
fn modified_in_place_remains_sound_for_all_saved_ops() -> Result<()> {
    let expect_mod = |label: &str, r: Result<folo_core::Grads>| {
        assert!(
            matches!(r, Err(Error::ModifiedInPlace { .. })),
            "{label}: expected ModifiedInPlace, got {r:?}"
        );
    };
    let mut rng = Rng::seed(1002);

    let (a, b) = (
        Tensor::randn([4], 1.0, 0.5, &mut rng).requires_grad_(),
        Tensor::randn([4], 1.0, 0.5, &mut rng).requires_grad_(),
    );
    let y = a.mul(&b)?.sum_all()?;
    with_no_grad(|| b.fill_assign(9.0))?;
    expect_mod("mul backward", y.backward());
    expect_mod("mul backward_consuming", y.backward_consuming());

    let (a, c) = (Tensor::randn([4], 1.0, 0.5, &mut rng).requires_grad_(), Tensor::full([4], 2.0));
    let y = a.mul(&c)?.sum_all()?;
    with_no_grad(|| c.fill_assign(5.0))?;
    expect_mod("mul frozen rhs", y.backward());

    let (a, b) = (Tensor::full([4], 2.0).requires_grad_(), Tensor::full([4], 3.0).requires_grad_());
    let y = a.div(&b)?.sum_all()?;
    with_no_grad(|| a.fill_assign(5.0))?;
    expect_mod("div lhs mutated", y.backward());
    let (a2, b2) = (Tensor::full([4], 2.0).requires_grad_(), Tensor::full([4], 3.0));
    let y2 = a2.div(&b2)?.sum_all()?;
    with_no_grad(|| b2.fill_assign(4.0))?;
    expect_mod("div rhs mutated", y2.backward());

    let nonlinear: [UnaryCase; 6] = [
        ("silu", Tensor::silu),
        ("gelu", Tensor::gelu),
        ("relu", Tensor::relu),
        ("square", Tensor::square),
        ("exp", Tensor::exp),
        ("tanh", Tensor::tanh),
    ];
    for (label, f) in nonlinear {
        let x = Tensor::randn([4], 0.5, 0.5, &mut rng).requires_grad_();
        let loss = f(&x)?.sum_all()?;
        with_no_grad(|| x.fill_assign(7.0))?;
        expect_mod(label, loss.backward());
    }

    // Softmax / log_softmax check output `y`, not input `x`.
    let x = Tensor::randn([2, 4], 0.0, 1.0, &mut rng).requires_grad_();
    let s = x.softmax(-1)?;
    let loss_s = s.mul(&Tensor::ones([2, 4]))?.sum_all()?;
    with_no_grad(|| x.fill_assign(3.0))?;
    assert!(loss_s.backward().is_ok());
    with_no_grad(|| s.detach().fill_assign(0.0))?;
    expect_mod("softmax output", loss_s.backward());

    let ls = Tensor::randn([2, 4], 0.0, 1.0, &mut rng).requires_grad_().log_softmax(-1)?;
    let loss_ls = ls.sum_all()?;
    with_no_grad(|| ls.detach().fill_assign(0.0))?;
    expect_mod("log_softmax output", loss_ls.backward_consuming());

    // MatMul, Conv2d, and untouched external ops (LayerNorm, GroupNorm, SwiGLU, RoPE2d).
    let (mx, mw) = (
        Tensor::randn([2, 4], 0.0, 1.0, &mut rng).requires_grad_(),
        Tensor::randn([4, 3], 0.0, 1.0, &mut rng).requires_grad_(),
    );
    let loss_mm = mx.matmul(&mw)?.sum_all()?;
    with_no_grad(|| mw.fill_assign(1.0))?;
    expect_mod("matmul w", loss_mm.backward());

    let (cx, cw) = (
        Tensor::randn([1, 2, 4, 4], 0.0, 1.0, &mut rng).requires_grad_(),
        Tensor::randn([2, 2, 3, 3], 0.0, 0.2, &mut rng).requires_grad_(),
    );
    let loss_cv = cx.conv2d(&cw, None, 1, 1, 1, 1)?.sum_all()?;
    with_no_grad(|| cx.fill_assign(1.0))?;
    expect_mod("conv2d x", loss_cv.backward());

    let (lx, lw) =
        (Tensor::randn([2, 8], 0.0, 1.0, &mut rng).requires_grad_(), Tensor::ones([8]).requires_grad_());
    let loss_ln = lx.layer_norm(Some(&lw), None, 1e-5)?.sum_all()?;
    with_no_grad(|| lw.fill_assign(2.0))?;
    expect_mod("layer_norm w", loss_ln.backward());

    let gx = Tensor::randn([1, 4, 4, 4], 0.0, 1.0, &mut rng).requires_grad_();
    let loss_gn = gx.group_norm(2, None, None, 1e-5)?.sum_all()?;
    with_no_grad(|| gx.fill_assign(2.0))?;
    expect_mod("group_norm x", loss_gn.backward());

    let (sg, su) = (
        Tensor::randn([2, 8], 0.0, 1.0, &mut rng).requires_grad_(),
        Tensor::randn([2, 8], 0.0, 1.0, &mut rng).requires_grad_(),
    );
    let loss_sw = sg.swiglu(&su)?.sum_all()?;
    with_no_grad(|| sg.fill_assign(2.0))?;
    expect_mod("swiglu gate", loss_sw.backward());

    let rx = Tensor::randn([1, 2, 4, 8], 0.0, 1.0, &mut rng).requires_grad_();
    let (ch, sh, cw, sw) =
        (Tensor::ones([2, 2]), Tensor::zeros([2, 2]), Tensor::ones([2, 2]), Tensor::zeros([2, 2]));
    let loss_rp = rx.rope2d(&ch, &sh, &cw, &sw)?.sum_all()?;
    with_no_grad(|| ch.fill_assign(0.5))?;
    expect_mod("rope2d cos_h", loss_rp.backward());
    Ok(())
}

#[test]
fn leaf_requires_grad_toggles_are_sound() -> Result<()> {
    // Disabling a live grad leaf after forward suppresses its gradient on both backward modes.
    let x = Tensor::from_slice(&[2.0f32, 3.0], [2])?.requires_grad_();
    let w = Tensor::from_slice(&[4.0f32, 5.0], [2])?.requires_grad_();
    let loss = x.mul(&w)?.add_scalar(1.0)?.sum_all()?;
    x.set_requires_grad(false);

    let g_keep = loss.backward()?;
    assert!(g_keep.get(&x).is_none());
    assert_eq!(g_keep.get(&w).unwrap().to_vec::<f32>()?, [2.0, 3.0]);

    // Re-enabling a leaf that started `initial_req == true` still produces its full gradient.
    x.set_requires_grad(true);
    let g_re = loss.backward()?;
    assert_eq!(g_re.get(&x).unwrap().to_vec::<f32>()?, [4.0, 5.0]);
    x.set_requires_grad(false);

    let g_cons = loss.backward_consuming()?;
    assert!(g_cons.get(&x).is_none());
    assert_eq!(g_cons.get(&w).unwrap().to_vec::<f32>()?, [2.0, 3.0]);

    // Single-leaf graph disabled after forward yields empty Grads on both backward modes.
    let solo = Tensor::from_slice(&[1.0f32, 2.0], [2])?.requires_grad_();
    let solo_loss = solo.add_scalar(1.0)?.sum_all()?;
    solo.set_requires_grad(false);
    assert!(solo_loss.backward()?.is_empty());
    assert!(solo_loss.backward_consuming()?.is_empty());

    // Enabling `requires_grad` on a non-grad leaf after forward must NOT produce silent partial
    // gradients, even in a graph mixing dead-capture-stripped `mul` with untouched `swiglu`/`custom_op`.
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [2, 2])?.requires_grad_();
    let b = Tensor::from_slice(&[0.5f32, -1.0, 1.5, 2.0], [2, 2])?;
    let build_mixed = |lhs: &Tensor, rhs: &Tensor| -> Result<Tensor> {
        let m = lhs.mul(rhs)?;
        let s = lhs.swiglu(rhs)?;
        let c_out = with_no_grad(|| lhs.add(rhs))?;
        let c = Tensor::custom_op("add_both", &[lhs, rhs], c_out, |g| {
            Ok(vec![Some(g.clone()), Some(g.clone())])
        })?;
        m.add(&s)?.add(&c)?.sum_all()
    };
    let ref_loss = build_mixed(&a, &b)?;
    let g_ref = ref_loss.backward()?;
    assert!(g_ref.get(&b).is_none());

    let mixed_loss = build_mixed(&a, &b)?;
    b.set_requires_grad(true);
    let g_after = mixed_loss.backward()?;
    assert!(g_after.get(&b).is_none(), "false->true toggle produced silent partial grad");
    assert_bit_exact("mixed a (backward)", g_ref.get(&a).unwrap(), g_after.get(&a).unwrap())?;

    let g_after_cons = mixed_loss.backward_consuming()?;
    assert!(g_after_cons.get(&b).is_none(), "false->true toggle produced silent partial grad (consuming)");
    assert_bit_exact("mixed a (consuming)", g_ref.get(&a).unwrap(), g_after_cons.get(&a).unwrap())?;
    Ok(())
}

#[test]
fn live_leaf_inplace_dtype_and_device_mutation_rejected() -> Result<()> {
    // Post-forward `to_dtype_(F16)` on live leaves of storage-free ops fails with `Error::Autograd`.
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4])?.requires_grad_();
    let y_scalar = x.add_scalar(1.0)?.sum_all()?;
    let y_view = x.reshape([2, 2])?.add_scalar(1.0)?.sum_all()?;
    x.to_dtype_(DType::F16)?;
    assert!(matches!(y_scalar.backward(), Err(Error::Autograd(_))));
    assert!(matches!(y_scalar.backward_consuming(), Err(Error::Autograd(_))));
    assert!(matches!(y_view.backward(), Err(Error::Autograd(_))));
    assert!(matches!(y_view.backward_consuming(), Err(Error::Autograd(_))));

    let a = Tensor::from_slice(&[1.0f32, 2.0], [2])?.requires_grad_();
    let b = Tensor::from_slice(&[3.0f32, 4.0], [2])?.requires_grad_();
    let y_add = a.add(&b)?.sum_all()?;
    b.to_dtype_(DType::F16)?;
    assert!(matches!(y_add.backward(), Err(Error::Autograd(_))));
    assert!(matches!(y_add.backward_consuming(), Err(Error::Autograd(_))));

    // Post-forward `to_device_(mock_dev)` on live leaves of storage-free ops fails with `Error::Autograd`.
    let dev = Device::Gpu(58);
    let (be, _stats) = TrackingBackend::new(dev, false);
    register_backend(dev, be)?;

    let x_dev = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4])?.requires_grad_();
    let y_dev_scalar = x_dev.add_scalar(2.0)?.sum_all()?;
    x_dev.to_device_(dev)?;
    assert!(matches!(y_dev_scalar.backward(), Err(Error::Autograd(_))));
    assert!(matches!(y_dev_scalar.backward_consuming(), Err(Error::Autograd(_))));

    let a_dev = Tensor::from_slice(&[1.0f32, 2.0], [2])?.requires_grad_();
    let b_dev = Tensor::from_slice(&[3.0f32, 4.0], [2])?.requires_grad_();
    let y_dev_add = a_dev.add(&b_dev)?.sum_all()?;
    a_dev.to_device_(dev)?;
    assert!(matches!(y_dev_add.backward(), Err(Error::Autograd(_))));
    assert!(matches!(y_dev_add.backward_consuming(), Err(Error::Autograd(_))));
    Ok(())
}

#[test]
fn panicking_custom_op_recovers_without_deadlock_or_poison() -> Result<()> {
    // 1. Non-consuming backward panic: grad mode restores and subsequent calls succeed without poison/deadlock.
    let x = Tensor::from_slice(&[2.0f32, 3.0], [2])?.requires_grad_();
    let should_panic = Arc::new(AtomicBool::new(true));
    let flag = should_panic.clone();
    let out = with_no_grad(|| x.mul_scalar(3.0))?;
    let y = Tensor::custom_op("panic_once", &[&x], out, move |g| {
        if flag.swap(false, Ordering::SeqCst) {
            panic!("intentional custom_op backward panic");
        }
        Ok(vec![Some(g.mul_scalar(3.0)?)])
    })?
    .sum_all()?;

    assert!(catch_unwind(AssertUnwindSafe(|| y.backward())).is_err());
    assert!(is_grad_enabled(), "no_grad guard must unwind cleanly");
    assert_eq!(y.backward()?.get(&x).unwrap().to_vec::<f32>()?, [3.0, 3.0]);
    assert_eq!(y.backward_consuming()?.get(&x).unwrap().to_vec::<f32>()?, [3.0, 3.0]);

    // 2. Consuming backward panic: consumed node rejects re-entry without poison, unvisited upstream survives.
    let shared = x.mul_scalar(5.0)?;
    let out2 = shared.detach();
    let top = Tensor::custom_op("panic_consuming", &[&shared], out2, |_g| {
        panic!("intentional consuming backward panic");
    })?
    .sum_all()?;
    let top_clone = top.clone();

    assert!(catch_unwind(AssertUnwindSafe(|| top.backward_consuming())).is_err());
    assert!(is_grad_enabled(), "no_grad guard must unwind cleanly");
    assert!(matches!(top_clone.backward(), Err(Error::Autograd(_))));
    assert!(matches!(top_clone.backward_consuming(), Err(Error::Autograd(_))));
    assert_eq!(shared.sum_all()?.backward()?.get(&x).unwrap().to_vec::<f32>()?, [5.0, 5.0]);
    Ok(())
}

#[test]
fn dead_branch_shared_node_survives_backward_consuming() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f32, 3.0], [2])?.requires_grad_();
    let w = Tensor::from_slice(&[5.0f32, -1.5], [2])?.requires_grad_();
    let shared = x.mul(&w)?.silu()?;
    let live = x.mul_scalar(4.0)?;

    let out = with_no_grad(|| live.add(&shared))?;
    let root1 =
        Tensor::custom_op("drop_second_grad", &[&live, &shared], out, |g| Ok(vec![Some(g.clone()), None]))?
            .sum_all()?;
    let root2 = shared.sum_all()?;

    let g1 = root1.backward_consuming()?;
    assert_eq!(g1.get(&x).unwrap().to_vec::<f32>()?, [4.0, 4.0]);
    assert!(g1.get(&w).is_none());

    // `shared` received `None` on `root1`'s walk, so its nodes were never consumed and `root2` succeeds.
    let g2 = root2.backward()?;
    let g2_cons = root2.backward_consuming()?;
    assert_bit_exact("shared x", g2.get(&x).unwrap(), g2_cons.get(&x).unwrap())?;
    assert_bit_exact("shared w", g2.get(&w).unwrap(), g2_cons.get(&w).unwrap())?;
    Ok(())
}

#[test]
fn mid_backward_err_and_leaf_or_detached_backward_consuming() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f32, 3.0], [2])?.requires_grad_();
    let w = Tensor::from_slice(&[4.0f32, 5.0], [2])?.requires_grad_();
    let shared = x.mul(&w)?;

    let out = shared.detach();
    let failing = Tensor::custom_op("fail_mid", &[&shared], out, |_g| {
        Err(Error::Autograd("mid-chain failure".into()))
    })?;
    let top = failing.mul_scalar(2.0)?.sum_all()?;
    let top_clone = top.clone();
    let shared_root = shared.sum_all()?;

    // Mid-backward error aborts consuming walk; already-consumed nodes reject re-entry safely,
    // while the unvisited upstream `shared` branch remains completely intact.
    assert!(matches!(top.backward_consuming(), Err(Error::Autograd(_))));
    assert!(matches!(top_clone.backward(), Err(Error::Autograd(_))));
    assert!(matches!(top_clone.backward_consuming(), Err(Error::Autograd(_))));
    let gs = shared_root.backward()?;
    assert_eq!(gs.get(&x).unwrap().to_vec::<f32>()?, [4.0, 5.0]);
    assert_eq!(gs.get(&w).unwrap().to_vec::<f32>()?, [2.0, 3.0]);

    // `backward_consuming` / `backward_with_consuming` on leaves (single- and multi-element).
    let leaf1 = Tensor::from_slice(&[3.0f32], [1])?.requires_grad_();
    let g_l1 = leaf1.clone().backward_consuming()?;
    assert_eq!((g_l1.len(), g_l1.get(&leaf1).unwrap().item::<f32>()?), (1, 1.0));
    assert_eq!(leaf1.backward()?.get(&leaf1).unwrap().item::<f32>()?, 1.0);

    let leaf3 = Tensor::from_slice(&[1.0f32, 2.0, 3.0], [3])?.requires_grad_();
    let seed = Tensor::from_slice(&[4.0f32, 5.0, 6.0], [3])?;
    assert!(matches!(leaf3.clone().backward_consuming(), Err(Error::Autograd(_))));
    let g_l3 = leaf3.clone().backward_with_consuming(&seed)?;
    assert_eq!(g_l3.get(&leaf3).unwrap().to_vec::<f32>()?, [4.0, 5.0, 6.0]);

    // `backward_consuming` / `backward_with_consuming` on a detached tensor fail cleanly.
    let y = leaf1.mul_scalar(7.0)?;
    let d = y.detach();
    assert!(matches!(d.clone().backward_consuming(), Err(Error::Autograd(_))));
    assert!(matches!(d.backward_with_consuming(&Tensor::ones([1])), Err(Error::Autograd(_))));
    assert_eq!(y.backward_consuming()?.get(&leaf1).unwrap().item::<f32>()?, 7.0);
    Ok(())
}

#[test]
fn autocast_matmul_non_leaf_f16_detaches_captures() -> Result<()> {
    let dev = Device::Gpu(59);
    let (be, stats) = TrackingBackend::new(dev, true);
    register_backend(dev, be)?;

    let mut rng = Rng::seed(1007);
    let x = Tensor::randn([2, 8], 0.0, 1.0, &mut rng).to_device(dev)?.detach().requires_grad_();
    let w_rhs = Tensor::randn([8, 6], 0.0, 0.2, &mut rng).to_device(dev)?.detach().requires_grad_();
    let w_lhs = Tensor::randn([4, 2], 0.0, 0.2, &mut rng).to_device(dev)?.detach().requires_grad_();
    Tensor::prewarm_f16_caches(&[&w_rhs, &w_lhs])?;
    let base_live = stats.live();

    let build = || -> Result<Tensor> {
        let _ac = autocast();
        let b16 = x.add_scalar(0.25)?.silu()?.to_dtype(DType::F16)?;
        let left = b16.matmul(&w_rhs)?;
        let right = w_lhs.matmul(&b16)?;
        left.to_dtype(DType::F32)?.sum_all()?.add(&right.to_dtype(DType::F32)?.sum_all()?)
    };

    {
        let g_ref = build()?.backward()?;
        let g_cons = build()?.backward_consuming()?;
        for (name, p) in [("x", &x), ("w_rhs", &w_rhs), ("w_lhs", &w_lhs)] {
            assert_bit_exact(name, g_ref.get(p).unwrap(), g_cons.get(p).unwrap())?;
        }
    }
    assert_eq!(stats.live(), base_live, "all temporary activations must be released");
    Ok(())
}
