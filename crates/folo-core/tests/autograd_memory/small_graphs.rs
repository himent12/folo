//! Graphs of many small ops: reused handles and nodes, fan-out, one-node reductions, graphs shared by threads.

use std::cell::RefCell;

use folo_core::backend::{Conv2dParams, NormAct, UnaryOp, register_backend};
use folo_core::rng::Rng;
use folo_core::{AllDims, DType, Device, Error, Grads, Result, Tensor};

use super::{TrackingBackend, assert_bit_exact};

/// Four `[3, 4]` leaves, of which the last does not require grad.
fn leaves(rng: &mut Rng) -> Vec<Tensor> {
    let ts: Vec<Tensor> = (0..4).map(|_| Tensor::randn([3, 4], 0.0, 1.0, rng)).collect();
    ts[..3].iter().for_each(|t| t.set_requires_grad(true));
    ts
}

/// A random graph of `n` steps that keeps going back to earlier results: its loss, and handles to three results that
/// stay outside.
fn random_graph(rng: &mut Rng, leaves: &[Tensor], n: usize) -> Result<(Tensor, Vec<Tensor>)> {
    let mut pool = leaves.to_vec();
    let any = |rng: &mut Rng, from: &[Tensor]| from[rng.below(from.len() as u64) as usize].clone();
    for _ in 0..n {
        let (a, b) = (any(rng, &pool), any(rng, &pool));
        pool.push(match rng.below(10) {
            0 => a.add(&b)?,
            1 => a.sub(&b.mean(1, true)?)?,
            2 => a.mul(&b)?.mul_scalar(0.5)?,
            3 => a.tanh()?,
            4 => a.t()?.reshape([4, 3])?.t()?,
            5 => Tensor::cat(&[a.narrow(0, 1, 2)?, b.narrow(0, 0, 1)?], 0)?,
            6 => a.matmul(&b.t()?)?.softmax(-1)?.matmul(&a)?,
            7 => a.add(&b.sum(0, true)?.mul_scalar(0.1)?)?,
            8 => a.maximum(&b)?.square()?.add_scalar(1.0)?.sqrt()?,
            _ => a.mul(&a.detach())?.sub(&b.var(AllDims, false, false)?)?.sigmoid()?,
        });
    }
    let mut loss = Tensor::scalar(0.0);
    for t in &pool[pool.len() - 3..] {
        loss = loss.add(&t.mean_all()?)?;
    }
    let kept = (0..3).map(|_| any(rng, &pool[leaves.len()..])).collect();
    Ok((loss, kept))
}

fn assert_same_grads(name: &str, leaves: &[Tensor], a: &Grads, b: &Grads) -> Result<()> {
    assert_eq!(a.len(), b.len(), "{name}");
    for (i, x) in leaves.iter().enumerate() {
        match (a.get(x), b.get(x)) {
            (Some(p), Some(q)) => assert_bit_exact(&format!("{name}, leaf {i}"), p, q)?,
            (p, q) => assert!(p.is_none() && q.is_none(), "{name}, leaf {i}"),
        }
    }
    Ok(())
}

/// The consuming walk moves node handles along instead of cloning them. Outside handles to nodes in the middle of the
/// graph must not change its result, and must find those nodes consumed.
#[test]
fn random_graphs_have_the_same_gradients_consumed_or_kept() -> Result<()> {
    let (mut untouched, mut consumed) = (0, 0);
    for seed in 0..60 {
        let mut rng = Rng::seed(seed);
        let xs = leaves(&mut rng);
        let (loss, mut kept) = random_graph(&mut rng, &xs, 25)?;
        kept.retain(Tensor::requires_grad);
        let want = loss.backward()?;
        assert_same_grads("repeated", &xs, &want, &loss.backward()?)?;

        let apart = |t: &Tensor| t.sum_all()?.backward();
        let before = kept.iter().map(apart).collect::<Result<Vec<Grads>>>()?;
        let again = loss.clone();
        assert_same_grads("consumed", &xs, &want, &loss.backward_consuming()?)?;
        assert!(matches!(again.backward(), Err(Error::Autograd(_))), "seed {seed}");
        for (t, before) in kept.iter().zip(before) {
            match apart(t) {
                Ok(g) => {
                    assert_same_grads("not reached", &xs, &before, &g)?;
                    untouched += 1;
                }
                Err(e) => {
                    assert!(matches!(e, Error::Autograd(_)), "seed {seed}: {e}");
                    consumed += 1;
                }
            }
        }
    }
    assert!(untouched > 0 && consumed > 0, "{untouched} kept results outside the graph, {consumed} inside");
    Ok(())
}

/// Every tensor, storage and node of a graph is freed with it, whichever way it goes.
#[test]
fn small_graphs_free_all_their_buffers() -> Result<()> {
    let dev = Device::Gpu(71);
    let (backend, stats) = TrackingBackend::new(dev, false);
    register_backend(dev, backend)?;
    let x = Tensor::randn([3, 4], 0.0, 1.0, &mut Rng::seed(5)).to_device(dev)?.requires_grad_();
    let base = stats.live();
    let forward = || -> Result<Tensor> {
        let mut h = x.clone();
        for _ in 0..8 {
            let m = h.mean(1, true)?;
            h = h.sub(&m)?.mul(&h)?.exp()?.softmax(-1)?.add(&h.max(0, true)?)?;
        }
        h.square()?.mean_all()
    };
    drop(forward()?);
    assert_eq!(stats.live(), base, "dropped");
    drop(forward()?.backward()?);
    assert_eq!(stats.live(), base, "backward");
    drop(forward()?.backward_consuming()?);
    assert_eq!(stats.live(), base, "backward_consuming");
    let err = forward()?.backward_with_consuming(&Tensor::zeros([2]));
    assert!(err.is_err());
    drop(err);
    assert_eq!(stats.live(), base, "failed backward");
    Ok(())
}

/// `mean` records one node with the bits of `sum`, `mul_scalar` and the casts around them, on any layout.
#[test]
fn mean_is_one_node_with_the_bits_of_a_scaled_sum() -> Result<()> {
    let dev = Device::Gpu(72);
    register_backend(dev, TrackingBackend::new(dev, true).0)?;
    let mut rng = Rng::seed(9);
    let base = Tensor::randn([5, 4, 6, 3], 0.0, 3.0, &mut rng);
    let none: &[usize] = &[];
    let mut cases = 0;
    for (dtype, device) in [(DType::F32, Device::Cpu), (DType::F32, dev), (DType::F16, dev)] {
        let whole = base.to_device(device)?.to_dtype(dtype)?;
        let layouts = [
            whole.clone(),
            whole.narrow(0, 1, 3)?,
            whole.permute([3, 1, 0, 2])?,
            whole.narrow(2, 2, 3)?.transpose(0, 1)?,
            whole.narrow(1, 1, 1)?.broadcast_to([5, 4, 6, 3])?,
            whole.narrow(3, 0, 0)?,
        ];
        for (li, x) in layouts.into_iter().enumerate() {
            let x = x.detach().requires_grad_();
            for dims in [none, &[0], &[3], &[1, 2], &[0, 2], &[0, 3], &[0, 1, 2, 3]] {
                for keepdim in [false, true] {
                    let name = format!("{dtype} {device} layout {li} dims {dims:?} keepdim {keepdim}");
                    let n: usize = dims.iter().map(|&d| x.dims()[d]).product();
                    let got = x.mean(dims, keepdim)?;
                    assert_eq!(got.grad_fn_name(), Some("mean"), "{name}");
                    let sum = x.reduce_sum_as(dims, keepdim, DType::F32)?;
                    let want = sum.mul_scalar(1.0 / n.max(1) as f32)?.to_dtype(dtype)?;
                    let f32s = |t: &Tensor| t.to_dtype(DType::F32);
                    assert_bit_exact(&name, &f32s(&got)?, &f32s(&want)?)?;
                    let copy = x.detach().contiguous()?;
                    assert_bit_exact(
                        &name,
                        &f32s(&sum)?,
                        &f32s(&copy.reduce_sum_as(dims, keepdim, DType::F32)?)?,
                    )?;
                    let seed =
                        Tensor::randn(got.shape(), 0.0, 1.0, &mut rng).to_device(device)?.to_dtype(dtype)?;
                    let (a, b) = (got.backward_with(&seed)?, want.backward_with(&seed)?);
                    let (a, b) = (a.get(&x).expect("gradient"), b.get(&x).expect("gradient"));
                    assert_eq!(a.dtype(), dtype, "{name}");
                    assert_bit_exact(&name, &f32s(a)?, &f32s(b)?)?;
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 3 * 6 * 7 * 2);
    assert!(Tensor::arange_i64(0, 4).mean_all().is_err());
    Ok(())
}

/// `mean` takes and refuses the same seed dtypes as the scaled sum it stands for.
#[test]
fn mean_takes_the_seeds_a_scaled_sum_takes() -> Result<()> {
    let dev = Device::Gpu(73);
    register_backend(dev, TrackingBackend::new(dev, true).0)?;
    let (mut taken, mut refused) = (0, 0);
    for (dtype, device) in [(DType::F32, Device::Cpu), (DType::F32, dev), (DType::F16, dev)] {
        let x = Tensor::randn([3, 4], 0.0, 1.0, &mut Rng::seed(6)).to_device(device)?.to_dtype(dtype)?;
        let x = x.requires_grad_();
        let mean = x.mean(1, false)?;
        let sum = x.reduce_sum_as(1, false, DType::F32)?.mul_scalar(0.25)?.to_dtype(dtype)?;
        for seed in [DType::F32, DType::F16, DType::U8, DType::U32, DType::I64] {
            let name = format!("{dtype} on {device}, seed {seed}");
            let seed = Tensor::ones([3]).to_dtype(seed)?.to_device(device)?;
            match (mean.backward_with(&seed), sum.backward_with(&seed)) {
                (Ok(a), Ok(b)) => {
                    let f32s = |g: &Grads| g.get(&x).expect("gradient").to_dtype(DType::F32);
                    assert_bit_exact(&name, &f32s(&a)?, &f32s(&b)?)?;
                    taken += 1;
                }
                (Err(_), Err(_)) => refused += 1,
                (a, b) => panic!("{name}: mean {:?}, sum {:?}", a.err(), b.err()),
            }
        }
    }
    assert!(taken >= 3 && refused >= 8, "{taken} taken, {refused} refused");
    Ok(())
}

/// A closure that saves a leaf must not keep the leaf's own handle: a leaf switched off and then dropped gets its
/// gradient after all (see `EdgeTarget::Leaf`), one that is still there does not.
#[test]
fn a_saved_leaf_is_seen_to_be_dropped() -> Result<()> {
    type Op = fn(&Tensor) -> Result<Tensor>;
    let ops: [(&str, Op); 5] = [
        ("square", |x| x.square()),
        ("mul", |x| x.mul(x)),
        ("matmul", |x| x.matmul(&x.t()?)),
        ("max", |x| x.max(1, false)),
        ("var", |x| x.var(1, true, false)),
    ];
    for (name, op) in ops {
        let x = Tensor::randn([3, 3], 0.0, 1.0, &mut Rng::seed(3)).requires_grad_();
        let (id, loss) = (x.id(), op(&x)?.sum_all()?);
        x.set_requires_grad(false);
        assert!(loss.backward()?.is_empty(), "{name}: switched off");
        drop(x);
        for g in [loss.backward()?, loss.backward_consuming()?] {
            assert!(g.iter().any(|(i, _)| i == id), "{name}: dropped");
        }
    }
    Ok(())
}

/// The same for a leaf that did not require grad yet when an earlier op saved it.
#[test]
fn a_leaf_saved_before_it_required_grad_is_seen_to_be_dropped() -> Result<()> {
    let mut rng = Rng::seed(4);
    let w = Tensor::randn([3, 3], 0.0, 1.0, &mut rng).requires_grad_();
    let x = Tensor::randn([3, 3], 0.0, 1.0, &mut rng);
    let early = w.mul(&x)?;
    x.set_requires_grad(true);
    let (id, loss) = (x.id(), x.square()?.sum_all()?);
    x.set_requires_grad(false);
    assert!(loss.backward()?.is_empty(), "switched off");
    drop(x);
    for g in [loss.backward()?, loss.backward_consuming()?] {
        assert!(g.iter().any(|(i, _)| i == id), "dropped");
    }
    assert_eq!(early.sum_all()?.backward()?.len(), 1);
    Ok(())
}

/// Every op with several inputs, for each of them: switched off it gets no gradient, and once it is dropped it gets the
/// one it had before.
#[test]
fn any_input_is_seen_to_be_dropped() -> Result<()> {
    type Op = fn(&[Tensor]) -> Result<Tensor>;
    const CONV: Conv2dParams = Conv2dParams { stride: [1; 2], padding: [1; 2], dilation: [1; 2], groups: 1 };
    let ops: [(&str, &[&[usize]], Op); 25] = [
        ("add", &[&[3, 4], &[4]], |x| x[0].add(&x[1])),
        ("div", &[&[3, 4], &[4]], |x| x[0].div(&x[1])),
        ("maximum", &[&[3, 4], &[3, 4]], |x| x[0].maximum(&x[1])),
        ("where_cond", &[&[3, 4], &[3, 4]], |x| x[0].detach().gt_scalar(0.0)?.where_cond(&x[0], &x[1])),
        ("cat", &[&[3, 4], &[2, 4]], |x| Tensor::cat(x, 0)),
        ("matmul", &[&[3, 4], &[4, 5]], |x| x[0].matmul(&x[1])),
        ("matmul_scaled_as", &[&[3, 4], &[4, 5]], |x| x[0].matmul_scaled_as(&x[1], 0.5, DType::F32)),
        ("conv2d", &[&[2, 3, 6, 6], &[4, 3, 3, 3], &[4]], |x| x[0].conv2d_with(&x[1], Some(&x[2]), &CONV)),
        ("conv2d_act", &[&[2, 3, 6, 6], &[4, 3, 3, 3], &[4]], |x| {
            x[0].conv2d_act(&x[1], Some(&x[2]), &CONV, Some(UnaryOp::Silu))
        }),
        ("conv2d_act_cat", &[&[2, 1, 6, 6], &[2, 2, 6, 6], &[4, 3, 3, 3], &[4]], |x| {
            Tensor::conv2d_act_cat(&[&x[0], &x[1]], &x[2], Some(&x[3]), &CONV, Some(UnaryOp::Silu))
        }),
        ("conv2d_add", &[&[2, 3, 6, 6], &[4, 3, 3, 3], &[4], &[2, 4, 6, 6]], |x| {
            x[0].conv2d_add(&x[1], Some(&x[2]), &x[3], &CONV)
        }),
        ("conv2d_up2x", &[&[2, 3, 6, 6], &[4, 3, 3, 3], &[4]], |x| x[0].conv2d_up2x(&x[1], Some(&x[2]))),
        ("flash_attn", &[&[1, 2, 5, 8], &[1, 2, 7, 8], &[1, 2, 7, 8]], |x| {
            Tensor::flash_attn(&x[0], &x[1], &x[2], 0.4, false)
        }),
        ("fused_qkv_flash_attn", &[&[1, 6, 48], &[8], &[8]], |x| {
            x[0].fused_qkv_flash_attn(2, true, Some(&x[1]), Some(&x[2]), 1e-6, 1e-6, None, 0.4, false, false)
        }),
        ("rope2d", &[&[1, 2, 6, 8], &[2, 2], &[2, 2], &[3, 2], &[3, 2]], |x| {
            x[0].rope2d(&x[1], &x[2], &x[3], &x[4])
        }),
        ("swiglu", &[&[3, 8], &[3, 8]], |x| x[0].swiglu(&x[1])),
        ("peak_suppress", &[&[2, 3, 5, 5], &[3], &[2, 1, 5, 5]], |x| x[0].peak_suppress(&x[1], &x[2])),
        ("rms_norm", &[&[3, 8], &[8]], |x| x[0].rms_norm(Some(&x[1]), 1e-5)),
        ("layer_norm", &[&[3, 8], &[8], &[8]], |x| x[0].layer_norm(Some(&x[1]), Some(&x[2]), 1e-5)),
        ("group_norm", &[&[2, 8, 3, 3], &[8], &[8]], |x| x[0].group_norm(4, Some(&x[1]), Some(&x[2]), 1e-5)),
        ("layer_norm_adaln, plain", &[&[2, 5, 8], &[2, 8], &[2, 8]], |x| {
            x[0].layer_norm_adaln(None, None, Some(&x[1]), Some(&x[2]), 1e-5)
        }),
        ("layer_norm_adaln", &[&[2, 5, 8], &[8], &[8], &[2, 8], &[2, 8]], |x| {
            x[0].layer_norm_adaln(Some(&x[1]), Some(&x[2]), Some(&x[3]), Some(&x[4]), 1e-5)
        }),
        ("group_norm_act", &[&[2, 8, 3, 3], &[8], &[8]], |x| {
            x[0].group_norm_act(4, Some(&x[1]), Some(&x[2]), 1e-5, NormAct::Silu)
        }),
        ("group_norm_film_act, gelu", &[&[2, 8, 3, 3], &[8], &[8], &[2, 8], &[2, 8]], |x| {
            let film = (Some(&x[3]), Some(&x[4]));
            x[0].group_norm_film_act(4, Some(&x[1]), Some(&x[2]), film.0, film.1, 1e-5, NormAct::Gelu)
        }),
        ("group_norm_film_act, silu", &[&[2, 8, 3, 3], &[8], &[8], &[2, 8], &[2, 8]], |x| {
            let film = (Some(&x[3]), Some(&x[4]));
            x[0].group_norm_film_act(4, Some(&x[1]), Some(&x[2]), film.0, film.1, 1e-5, NormAct::Silu)
        }),
    ];
    let mut lost = vec![];
    for (name, shapes, op) in ops {
        for i in 0..shapes.len() {
            let mut rng = Rng::seed(5);
            let mut x: Vec<Tensor> =
                shapes.iter().map(|&s| Tensor::randn(s, 0.0, 1.0, &mut rng).requires_grad_()).collect();
            let loss = op(&x)?.square()?.sum_all()?;
            let want = loss.backward()?;
            assert_eq!(want.len(), x.len(), "{name}");
            x[i].set_requires_grad(false);
            let id = x[i].id();
            let off = loss.backward()?;
            assert!(off.len() == x.len() - 1 && off.get(&x[i]).is_none(), "{name}: input {i} switched off");
            let find = |g: &Grads| g.iter().find(|(k, _)| *k == id).map(|(_, g)| g.clone());
            let want = find(&want).expect("checked above");
            drop(x.remove(i));
            for g in [loss.backward()?, loss.backward_consuming()?] {
                match find(&g) {
                    Some(g) => assert_bit_exact(&format!("{name}, input {i}"), &g, &want)?,
                    None => lost.push(format!("{name} {i}")),
                }
            }
        }
    }
    assert!(lost.is_empty(), "no gradient for the dropped inputs {lost:?}");
    Ok(())
}

/// Nodes and tensors made on one thread are walked, dropped and reused on others, also while a thread shuts down.
#[test]
fn graphs_cross_threads() -> Result<()> {
    const ROUNDS: usize = if cfg!(miri) { 1 } else { 10 };
    thread_local! {
        static LAST: RefCell<Vec<Tensor>> = const { RefCell::new(Vec::new()) };
    }
    let mut rng = Rng::seed(21);
    let xs = leaves(&mut rng);
    let seeds: Vec<u64> = (0..if cfg!(miri) { 2 } else { 6 }).collect();
    let want: Vec<Grads> = seeds
        .iter()
        .map(|&s| random_graph(&mut Rng::seed(s), &xs, 20)?.0.backward())
        .collect::<Result<_>>()?;
    let xs = &xs;
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = std::sync::mpsc::channel::<(usize, Tensor)>();
        let builders: Vec<_> = (0..3)
            .map(|_| {
                let (tx, seeds) = (tx.clone(), &seeds);
                scope.spawn(move || -> Result<()> {
                    for round in 0..ROUNDS {
                        for (i, &s) in seeds.iter().enumerate() {
                            let (loss, kept) = random_graph(&mut Rng::seed(s), xs, 20)?;
                            if round + 1 == ROUNDS {
                                LAST.with(|l| l.borrow_mut().extend(kept));
                            }
                            tx.send((i, loss)).expect("the receiver outlives the builders");
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        drop(tx);
        for (n, (i, loss)) in rx.into_iter().enumerate() {
            let other = (n % 3 == 0).then(|| loss.clone());
            let g = if other.is_some() { loss.backward()? } else { loss.backward_consuming()? };
            assert_same_grads("across threads", xs, &want[i], &g)?;
        }
        builders.into_iter().try_for_each(|b| b.join().expect("builder"))
    })
}
