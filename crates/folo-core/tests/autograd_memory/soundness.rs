//! Soundness and edge-case tests for storage-free `GraphEdge` and `backward_consuming`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use folo_core::backend::register_backend;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Error, Result, Tensor, autocast, checkpoint, is_grad_enabled, with_no_grad};

use super::{TrackingBackend, assert_bit_exact, assert_both_bwd_err};

#[test]
fn modified_in_place_remains_sound_for_all_saved_ops() -> Result<()> {
    let expect_mod = |label: &str, r: Result<folo_core::Grads>| {
        assert!(matches!(r, Err(Error::ModifiedInPlace { .. })), "{label}: got {r:?}");
    };
    let check_saved = |label: &str, output: Tensor, saved: &Tensor, value| -> Result<()> {
        let loss = output.sum_all()?;
        drop(output);
        with_no_grad(|| saved.fill_assign(value))?;
        expect_mod(label, loss.backward());
        Ok(())
    };
    let mut rng = Rng::seed(1002);
    let rg = |sh: &[usize], m: f32, s: f32, r: &mut Rng| Tensor::randn(sh, m, s, r).requires_grad_();
    let (a, b) = (rg(&[4], 1.0, 0.5, &mut rng), rg(&[4], 1.0, 0.5, &mut rng));
    let y = a.mul(&b)?.sum_all()?;
    with_no_grad(|| b.fill_assign(9.0))?;
    expect_mod("mul backward", y.backward());
    expect_mod("mul backward_consuming", y.backward_consuming());

    let (a, c) = (rg(&[4], 1.0, 0.5, &mut rng), Tensor::full([4], 2.0));
    check_saved("mul frozen rhs", a.mul(&c)?, &c, 5.0)?;

    for mutate_lhs in [true, false] {
        let a = Tensor::full([4], 2.0).requires_grad_();
        let b = if mutate_lhs { Tensor::full([4], 3.0).requires_grad_() } else { Tensor::full([4], 3.0) };
        let y = a.div(&b)?.sum_all()?;
        with_no_grad(|| if mutate_lhs { a.fill_assign(5.0) } else { b.fill_assign(4.0) })?;
        expect_mod(if mutate_lhs { "div lhs" } else { "div rhs" }, y.backward());
    }

    for (label, f) in [
        ("silu", Tensor::silu as fn(&Tensor) -> Result<Tensor>),
        ("gelu", Tensor::gelu),
        ("relu", Tensor::relu),
        ("square", Tensor::square),
        ("exp", Tensor::exp),
        ("tanh", Tensor::tanh),
    ] {
        let x = rg(&[4], 0.5, 0.5, &mut rng);
        check_saved(label, f(&x)?, &x, 7.0)?;
    }

    // Softmax / log_softmax check output `y`, not input `x`.
    let x = rg(&[2, 4], 0.0, 1.0, &mut rng);
    let s = x.softmax(-1)?;
    let loss_s = s.mul(&Tensor::ones([2, 4]))?.sum_all()?;
    with_no_grad(|| x.fill_assign(3.0))?;
    assert!(loss_s.backward().is_ok());
    with_no_grad(|| s.detach().fill_assign(0.0))?;
    expect_mod("softmax output", loss_s.backward());

    let ls = rg(&[2, 4], 0.0, 1.0, &mut rng).log_softmax(-1)?;
    let loss_ls = ls.sum_all()?;
    with_no_grad(|| ls.detach().fill_assign(0.0))?;
    expect_mod("log_softmax output", loss_ls.backward_consuming());

    let (mx, mw) = (rg(&[2, 4], 0.0, 1.0, &mut rng), rg(&[4, 3], 0.0, 1.0, &mut rng));
    check_saved("matmul w", mx.matmul(&mw)?, &mw, 1.0)?;
    let (cx, cw) = (rg(&[1, 2, 4, 4], 0.0, 1.0, &mut rng), rg(&[2, 2, 3, 3], 0.0, 0.2, &mut rng));
    check_saved("conv2d x", cx.conv2d(&cw, None, 1, 1, 1, 1)?, &cx, 1.0)?;
    let (lx, lw) = (rg(&[2, 8], 0.0, 1.0, &mut rng), Tensor::ones([8]).requires_grad_());
    check_saved("layer_norm w", lx.layer_norm(Some(&lw), None, 1e-5)?, &lw, 2.0)?;
    let gx = rg(&[1, 4, 4, 4], 0.0, 1.0, &mut rng);
    check_saved("group_norm x", gx.group_norm(2, None, None, 1e-5)?, &gx, 2.0)?;
    let (sg, su) = (rg(&[2, 8], 0.0, 1.0, &mut rng), rg(&[2, 8], 0.0, 1.0, &mut rng));
    check_saved("swiglu gate", sg.swiglu(&su)?, &sg, 2.0)?;
    let rx = rg(&[1, 2, 4, 8], 0.0, 1.0, &mut rng);
    let (ch, sh, cw, sw) =
        (Tensor::ones([2, 2]), Tensor::zeros([2, 2]), Tensor::ones([2, 2]), Tensor::zeros([2, 2]));
    check_saved("rope2d cos_h", rx.rope2d(&ch, &sh, &cw, &sw)?, &ch, 0.5)?;
    Ok(())
}

#[test]
fn leaf_requires_grad_toggles_are_sound() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f32, 3.0], [2])?.requires_grad_();
    let w = Tensor::from_slice(&[4.0f32, 5.0], [2])?.requires_grad_();
    let loss = x.mul(&w)?.add_scalar(1.0)?.sum_all()?;
    x.set_requires_grad(false);
    let g_keep = loss.backward()?;
    assert!(g_keep.get(&x).is_none() && g_keep.get(&w).unwrap().to_vec::<f32>()? == [2.0, 3.0]);

    x.set_requires_grad(true);
    assert_eq!(loss.backward()?.get(&x).unwrap().to_vec::<f32>()?, [4.0, 5.0]);
    x.set_requires_grad(false);
    let g_cons = loss.backward_consuming()?;
    assert!(g_cons.get(&x).is_none() && g_cons.get(&w).unwrap().to_vec::<f32>()? == [2.0, 3.0]);

    let solo = Tensor::from_slice(&[1.0f32, 2.0], [2])?.requires_grad_();
    let solo_loss = solo.add_scalar(1.0)?.sum_all()?;
    solo.set_requires_grad(false);
    assert!(solo_loss.backward()?.is_empty() && solo_loss.backward_consuming()?.is_empty());

    // Enabling `requires_grad` on a non-grad leaf after forward must NOT produce silent partial gradients.
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [2, 2])?.requires_grad_();
    let b = Tensor::from_slice(&[0.5f32, -1.0, 1.5, 2.0], [2, 2])?;
    let build_mixed = |lhs: &Tensor, rhs: &Tensor| -> Result<Tensor> {
        let c_out = with_no_grad(|| lhs.add(rhs))?;
        let c = Tensor::custom_op("add_both", &[lhs, rhs], c_out, |g| {
            Ok(vec![Some(g.clone()), Some(g.clone())])
        })?;
        lhs.mul(rhs)?.add(&lhs.swiglu(rhs)?)?.add(&c)?.sum_all()
    };
    let g_ref = build_mixed(&a, &b)?.backward()?;
    assert!(g_ref.get(&b).is_none());

    let mixed_loss = build_mixed(&a, &b)?;
    b.set_requires_grad(true);
    for (tag, g) in [("backward", mixed_loss.backward()?), ("consuming", mixed_loss.backward_consuming()?)] {
        assert!(g.get(&b).is_none(), "{tag}: false->true toggle produced silent partial grad");
        assert_bit_exact(tag, g_ref.get(&a).unwrap(), g.get(&a).unwrap())?;
    }
    Ok(())
}

#[test]
fn live_leaf_inplace_dtype_and_device_mutation_rejected() -> Result<()> {
    let dev = Device::Gpu(58);
    register_backend(dev, TrackingBackend::new(dev, false).0)?;
    let leaf =
        |vals: &[f32]| -> Result<Tensor> { Ok(Tensor::from_slice(vals, [vals.len()])?.requires_grad_()) };
    for to_dev in [false, true] {
        let mut_t = |t: &Tensor| if to_dev { t.to_device_(dev) } else { t.to_dtype_(DType::F16) };
        let x = leaf(&[1.0, 2.0, 3.0, 4.0])?;
        let (ys, yv) = (x.add_scalar(1.0)?.sum_all()?, x.reshape([2, 2])?.add_scalar(1.0)?.sum_all()?);
        mut_t(&x)?;
        assert_both_bwd_err(&ys);
        assert_both_bwd_err(&yv);
        let (a, b) = (leaf(&[1.0, 2.0])?, leaf(&[3.0, 4.0])?);
        let y_add = a.add(&b)?.sum_all()?;
        mut_t(if to_dev { &a } else { &b })?;
        assert_both_bwd_err(&y_add);
    }
    Ok(())
}

#[test]
fn panicking_custom_op_recovers_without_deadlock_or_poison() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f32, 3.0], [2])?.requires_grad_();
    let flag = Arc::new(AtomicBool::new(true));
    let out = with_no_grad(|| x.mul_scalar(3.0))?;
    let y = Tensor::custom_op("panic_once", &[&x], out, move |g| {
        if flag.swap(false, Ordering::SeqCst) {
            panic!("intentional custom_op backward panic");
        }
        Ok(vec![Some(g.mul_scalar(3.0)?)])
    })?
    .sum_all()?;

    assert!(catch_unwind(AssertUnwindSafe(|| y.backward())).is_err() && is_grad_enabled());
    assert_eq!(y.backward()?.get(&x).unwrap().to_vec::<f32>()?, [3.0, 3.0]);
    assert_eq!(y.backward_consuming()?.get(&x).unwrap().to_vec::<f32>()?, [3.0, 3.0]);

    let shared = x.mul_scalar(5.0)?;
    let top = Tensor::custom_op("panic_consuming", &[&shared], shared.detach(), |_| {
        panic!("intentional consuming backward panic");
    })?
    .sum_all()?;
    let top_clone = top.clone();
    assert!(catch_unwind(AssertUnwindSafe(|| top.backward_consuming())).is_err() && is_grad_enabled());
    assert_both_bwd_err(&top_clone);
    assert_eq!(shared.sum_all()?.backward()?.get(&x).unwrap().to_vec::<f32>()?, [5.0, 5.0]);
    Ok(())
}

#[test]
fn dead_branch_mid_err_and_leaf_or_detached_backward_consuming() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f32, 3.0], [2])?.requires_grad_();
    let w = Tensor::from_slice(&[5.0f32, -1.5], [2])?.requires_grad_();
    let (shared, live) = (x.mul(&w)?.silu()?, x.mul_scalar(4.0)?);
    let out = with_no_grad(|| live.add(&shared))?;
    let root1 =
        Tensor::custom_op("drop_second_grad", &[&live, &shared], out, |g| Ok(vec![Some(g.clone()), None]))?
            .sum_all()?;
    let root2 = shared.sum_all()?;

    let g1 = root1.backward_consuming()?;
    assert!(g1.get(&x).unwrap().to_vec::<f32>()? == [4.0, 4.0] && g1.get(&w).is_none());
    let (g2, g2_cons) = (root2.backward()?, root2.backward_consuming()?);
    assert_bit_exact("shared x", g2.get(&x).unwrap(), g2_cons.get(&x).unwrap())?;
    assert_bit_exact("shared w", g2.get(&w).unwrap(), g2_cons.get(&w).unwrap())?;

    // Mid-backward error aborts consuming walk while unvisited upstream branch stays intact.
    let shared2 = x.mul(&w)?;
    let failing = Tensor::custom_op("fail_mid", &[&shared2], shared2.detach(), |_| {
        Err(Error::Autograd("mid-chain failure".into()))
    })?;
    let top = failing.mul_scalar(2.0)?.sum_all()?;
    let top_clone = top.clone();
    let shared_root = shared2.sum_all()?;
    assert!(matches!(top.backward_consuming(), Err(Error::Autograd(_))));
    assert_both_bwd_err(&top_clone);
    let gs = shared_root.backward()?;
    assert_eq!(
        (gs.get(&x).unwrap().to_vec::<f32>()?, gs.get(&w).unwrap().to_vec::<f32>()?),
        (vec![5.0, -1.5], vec![2.0, 3.0])
    );

    // Leaves and detached tensors.
    let leaf1 = Tensor::from_slice(&[3.0f32], [1])?.requires_grad_();
    let g_l1 = leaf1.clone().backward_consuming()?;
    assert_eq!(
        (
            g_l1.len(),
            g_l1.get(&leaf1).unwrap().item::<f32>()?,
            leaf1.backward()?.get(&leaf1).unwrap().item::<f32>()?
        ),
        (1, 1.0, 1.0)
    );
    let leaf3 = Tensor::from_slice(&[1.0f32, 2.0, 3.0], [3])?.requires_grad_();
    assert!(matches!(leaf3.clone().backward_consuming(), Err(Error::Autograd(_))));
    assert_eq!(
        leaf3
            .clone()
            .backward_with_consuming(&Tensor::from_slice(&[4.0f32, 5.0, 6.0], [3])?)?
            .get(&leaf3)
            .unwrap()
            .to_vec::<f32>()?,
        [4.0, 5.0, 6.0]
    );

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
    let on_dev = |t: Tensor| -> Result<Tensor> { Ok(t.to_device(dev)?.detach().requires_grad_()) };
    let x = on_dev(Tensor::randn([2, 8], 0.0, 1.0, &mut rng))?;
    let w_rhs = on_dev(Tensor::randn([8, 6], 0.0, 0.2, &mut rng))?;
    let w_lhs = on_dev(Tensor::randn([4, 2], 0.0, 0.2, &mut rng))?;
    Tensor::prewarm_f16_caches(&[&w_rhs, &w_lhs])?;
    let base_live = stats.live();

    let build = || -> Result<Tensor> {
        let _ac = autocast();
        let b16 = x.add_scalar(0.25)?.silu()?.to_dtype(DType::F16)?;
        b16.matmul(&w_rhs)?
            .to_dtype(DType::F32)?
            .sum_all()?
            .add(&w_lhs.matmul(&b16)?.to_dtype(DType::F32)?.sum_all()?)
    };
    {
        let (g_ref, g_cons) = (build()?.backward()?, build()?.backward_consuming()?);
        for (name, p) in [("x", &x), ("w_rhs", &w_rhs), ("w_lhs", &w_lhs)] {
            assert_bit_exact(name, g_ref.get(p).unwrap(), g_cons.get(p).unwrap())?;
        }
    }
    assert_eq!(stats.live(), base_live, "all temporary activations must be released");
    Ok(())
}

#[test]
fn checkpoint_replay_frees_activations_as_it_walks() -> Result<()> {
    let dev = Device::Gpu(60);
    let (be, stats) = TrackingBackend::new(dev, false);
    register_backend(dev, be)?;
    let (n, layers) = (4096usize, 8usize);
    let x = Tensor::randn([n], 0.0, 1.0, &mut Rng::seed(1008)).to_device(dev)?.detach().requires_grad_();

    let samples = Arc::new(Mutex::new(Vec::new()));
    let (probe, live) = (samples.clone(), stats.clone());
    let y = checkpoint(&[&x], &[], move |xs| {
        let mut h = xs[0].clone();
        for _ in 0..layers {
            let (out, probe, live) = (h.silu()?, probe.clone(), live.clone());
            // `square` saves its input, so each layer holds two activations until its gradient is done.
            h = Tensor::custom_op_no_saved("mem_probe", &[&out], out.detach(), move |g| {
                probe.lock().unwrap().push(live.live());
                Ok(vec![Some(g.clone())])
            })?
            .square()?;
        }
        Ok(h)
    })?;
    let base = stats.live();
    // Kept graphs replay too: the outer walk may run again, the replayed segment never does.
    for _ in 0..2 {
        let grads = y.backward_with(&y.detach())?;
        assert_eq!(grads.get(&x).unwrap().dims(), [n]);
        drop(grads);
        assert_eq!(stats.live(), base);
        let seen = std::mem::take(&mut *samples.lock().unwrap());
        assert_eq!(seen.len(), layers);
        let per_layer = 2 * n * DType::F32.size_in_bytes();
        assert!(seen.windows(2).all(|w| w[0] - w[1] >= per_layer), "live bytes per layer: {seen:?}");
    }
    Ok(())
}

#[test]
fn checkpoint_replay_keeps_a_captured_outer_graph() -> Result<()> {
    let mut rng = Rng::seed(1009);
    let x = Tensor::randn([4, 4], 0.0, 1.0, &mut rng).requires_grad_();
    let w = Tensor::randn([4, 4], 0.0, 1.0, &mut rng).requires_grad_();
    // `h` is recorded outside the segment: replays reach its nodes through the closure and must not consume them.
    let h = w.square()?.silu()?;
    let segment = |xs: &[Tensor], h: &Tensor| xs[0].matmul(h)?.silu()?.mul(h);
    let captured = h.clone();
    let y = checkpoint(&[&x], std::slice::from_ref(&w), move |xs| segment(xs, &captured))?;
    let want = segment(std::slice::from_ref(&x), &h)?.sum_all()?.backward()?;
    let loss = y.sum_all()?;
    for _ in 0..3 {
        let got = loss.backward()?;
        for (name, p) in [("x", &x), ("w", &w)] {
            assert_bit_exact(name, got.get(p).unwrap(), want.get(p).unwrap())?;
        }
    }
    // The captured graph itself still works, on its own and next to the segment.
    assert_eq!(h.sum_all()?.backward()?.len(), 1);
    assert_eq!(loss.add(&h.sum_all()?)?.backward()?.len(), 2);

    // A consuming outer walk that passes the captured nodes first leaves nothing for the replay.
    let err = loss.add(&h.sum_all()?)?.backward_consuming().unwrap_err();
    assert!(err.to_string().contains("already consumed"), "{err}");
    Ok(())
}
