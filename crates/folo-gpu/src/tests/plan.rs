//! [`crate::ForwardPlans`] on small calls: replay isolation, nested recordings, unplannable calls, panics,
//! lost devices, dynamic bind reuse, head-start flush jump, weight mutation invalidation, and static liveness
//! aliasing of non-overlapping internal buffers.

use std::cell::RefCell;

use folo_core::{DType, Device, Result, Tensor, no_grad};

use super::{alloc_private_dev, gpu, on_dev, register_private_dev};
use crate::ForwardPlans;

struct PlanFix {
    x: Tensor,
    w: Tensor,
    b: Tensor,
    want: Vec<f32>,
}
impl PlanFix {
    fn new(d: Device) -> Self {
        let mk = |s: &[f32]| dev_slice(d, s, &[4]);
        let (x, w, b) =
            (mk(&[-2.0, -1.0, 0.5, 3.0]), mk(&[1.0, -2.0, 4.0, 0.5]), mk(&[0.5, 0.25, -1.0, 1.0]));
        Self { x, w, b, want: vec![0.0, 2.25, 1.0, 2.5] }
    }
    fn call(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        Ok(vec![x.mul(&self.w)?.add(&self.b)?.relu()?])
    }
    fn list(&self, f: &mut dyn FnMut(&Tensor)) {
        [&self.w, &self.b].into_iter().for_each(f);
    }
    fn run(&self, p: &ForwardPlans, key: &[u64], x: &Tensor) -> Result<Vec<Tensor>> {
        p.run(key, x, &|f| self.list(f), |x| self.call(x))
    }
}

fn dev_slice(d: Device, s: &[f32], shape: &[usize]) -> Tensor {
    on_dev(Tensor::from_slice(s, shape).unwrap(), d)
}
fn dev_gen(d: Device, n: usize, f: impl Fn(usize) -> f32) -> Tensor {
    dev_slice(d, &(0..n).map(f).collect::<Vec<_>>(), &[n])
}
fn vals(t: &[Tensor]) -> Vec<f32> {
    t[0].to_vec::<f32>().unwrap()
}
fn bits(ts: &[Tensor]) -> Vec<Vec<u32>> {
    ts.iter().map(|t| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()).collect()
}
fn buf_id(t: &Tensor) -> u64 {
    crate::context::buffer_id(&crate::dense_buffer(t).unwrap())
}
fn run_w(
    p: &ForwardPlans,
    k: u64,
    x: &Tensor,
    w: &Tensor,
    f: impl Fn(&Tensor) -> Result<Vec<Tensor>>,
) -> Vec<Tensor> {
    p.run(&[k], x, &|v| v(w), f).unwrap()
}

type TensorLister<'a> = &'a dyn Fn(&mut dyn FnMut(&Tensor));

#[track_caller]
fn verify_plan_replay_isolation(
    key: u64,
    (x1, x2): (&Tensor, &Tensor),
    list: TensorLister<'_>,
    f: impl Fn(&Tensor) -> Result<Vec<Tensor>>,
) {
    let (want1, want2, plans) = (bits(&f(x1).unwrap()), bits(&f(x2).unwrap()), ForwardPlans::new());
    let held: Vec<_> = (0..4).map(|_| plans.run(&[key], x1, list, &f).unwrap()).collect();
    assert!(plans.replays() == 2 && held.iter().all(|o| bits(o) == want1));
    let out2 = plans.run(&[key], x2, list, &f).unwrap();
    assert!(plans.replays() == 3 && bits(&out2) == want2 && held.iter().all(|o| bits(o) == want1));
}

#[track_caller]
fn record_trimmed(
    ctx: &crate::GpuContext,
    key: u64,
    (x1, w): (&Tensor, &Tensor),
    want1: &[Vec<u32>],
    f: impl Fn(&Tensor) -> Result<Vec<Tensor>>,
) -> (ForwardPlans, Vec<Tensor>, u64, u64) {
    let plans = ForwardPlans::new();
    assert_eq!(bits(&run_w(&plans, key, x1, w, &f)), want1);
    ctx.trim_pool();
    let m0 = ctx.pool_stats().misses;
    let rec = run_w(&plans, key, x1, w, &f);
    let (misses, cached) = (ctx.pool_stats().misses - m0, ctx.pool_stats().cached_bytes);
    assert_eq!(bits(&rec), want1);
    (plans, rec, misses, cached)
}

#[test]
fn a_pure_call_replays_and_its_results_are_its_own() {
    let ((_ctx, _g), fx, plans) =
        ((gpu!(), no_grad()), PlanFix::new(crate::init().unwrap()), ForwardPlans::new());
    let held: Vec<_> = (0..5).map(|_| fx.run(&plans, &[0], &fx.x).unwrap()).collect();
    assert!(plans.replays() == 3 && held.iter().all(|o| vals(o) == fx.want));
    let out = fx.run(&plans, &[0], &fx.x.mul_scalar(-1.0).unwrap()).unwrap();
    assert_eq!((plans.replays(), vals(&out)), (4, vec![2.5, 0.0, 0.0, 0.0]));
    assert!(held.iter().all(|o| vals(o) == fx.want));
}

#[test]
fn a_call_inside_a_recording_runs_as_part_of_it() {
    let ((_ctx, _g), fx, inner, outer) =
        ((gpu!(), no_grad()), PlanFix::new(crate::init().unwrap()), ForwardPlans::new(), ForwardPlans::new());
    (0..3).for_each(|_| _ = fx.run(&inner, &[0], &fx.x).unwrap());
    assert_eq!(inner.replays(), 1);
    let twice =
        |x: &Tensor| -> Result<Vec<Tensor>> { Ok(vec![fx.run(&inner, &[0], x)?[0].mul_scalar(2.0)?]) };
    let want2: Vec<f32> = fx.want.iter().map(|v| v * 2.0).collect();
    (0..4).for_each(|_| assert_eq!(vals(&outer.run(&[0], &fx.x, &|f| fx.list(f), twice).unwrap()), want2));
    let neg_x = fx.x.mul_scalar(-1.0).unwrap();
    assert_eq!(outer.replays(), 2);
    assert_eq!(vals(&outer.run(&[0], &neg_x, &|f| fx.list(f), twice).unwrap()), [5.0, 0.0, 0.0, 0.0]);
    assert_eq!(outer.replays(), 3);
}

#[test]
fn uploads_and_unlisted_tensors_make_a_call_unplannable() {
    let ((_ctx, _g), fx) = ((gpu!(), no_grad()), PlanFix::new(crate::init().unwrap()));
    let (both, only_w) = (|f: &mut dyn FnMut(&Tensor)| fx.list(f), |f: &mut dyn FnMut(&Tensor)| f(&fx.w));
    type CallFn<'a> = &'a dyn Fn(&Tensor) -> Result<Vec<Tensor>>;
    let check = |list: TensorLister<'_>, want: &[f32], refusal: Option<&str>, f: CallFn<'_>| {
        let plans = ForwardPlans::new();
        (0..4).for_each(|_| assert_eq!(vals(&plans.run(&[0], &fx.x, list, f).unwrap()), want));
        assert_eq!(plans.replays(), 0);
        if let Some(sub) = refusal {
            assert!(plans.refusal().is_some_and(|r| r.contains(sub)), "{:?}", plans.refusal());
        }
        plans
    };
    check(&both, &fx.want, Some("upload"), &|x| {
        let b = Tensor::from_slice(&[0.5f32, 0.25, -1.0, 1.0], [4])?.to_device(x.device())?;
        Ok(vec![x.mul(&fx.w)?.add(&b)?.relu()?])
    });
    check(&only_w, &fx.want, Some("not listed"), &|x| fx.call(x));
    check(&both, &fx.want[1..3], None, &|x| Ok(vec![fx.call(x)?[0].narrow(0, 1, 2)?]));
    check(&both, &fx.want, Some("readback"), &|x| {
        let _ = x.to_vec::<f32>()?;
        fx.call(x)
    });
    let plans = {
        let _a = folo_core::autocast();
        check(&both, &fx.want, None, &|x| fx.call(x))
    };
    assert_eq!(plans.refusal(), None);
}

#[test]
fn a_panic_while_recording_leaves_the_owner_usable() {
    let (_ctx, _g, d) = (gpu!(), no_grad(), crate::init().unwrap());
    let (fx, plans) = (PlanFix::new(d), ForwardPlans::new());
    fx.run(&plans, &[0], &fx.x).unwrap();
    let boom = |x: &Tensor| -> Result<Vec<Tensor>> {
        let _ = x.mul(&fx.w)?;
        panic!("recorded")
    };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        plans.run(&[0], &fx.x, &|f| fx.list(f), boom)
    }));
    assert!(r.is_err() && !crate::context_for(d).unwrap().recording());
    (0..3).for_each(|_| assert_eq!(vals(&fx.run(&plans, &[0], &fx.x).unwrap()), fx.want));
    assert_eq!(plans.replays(), 1);
}

#[test]
fn a_lost_device_is_an_error_not_a_replay() {
    let Some((ctx, d)) = register_private_dev(5) else { return };
    let (_g, fx, plans) = (no_grad(), PlanFix::new(d), ForwardPlans::new());
    (0..3).for_each(|_| assert_eq!(vals(&fx.run(&plans, &[0], &fx.x).unwrap()), fx.want));
    assert_eq!(plans.replays(), 1);
    ctx.destroy_device();
    let read = fx.run(&plans, &[0], &fx.x).and_then(|o| o[0].to_vec::<f32>());
    assert!(read.as_ref().is_err_and(crate::is_device_lost), "{read:?}");
    let replays = plans.replays();
    assert!(fx.run(&plans, &[0], &fx.x).and_then(|o| o[0].to_vec::<f32>()).is_err());
    assert_eq!(plans.replays(), replays);
}

#[test]
fn plan_replays_long_keys_many_outputs_and_reuses_dynamic_binds() {
    let Some((ctx, d)) = register_private_dev(6) else { return };
    let (_g, fx, plans) = (no_grad(), PlanFix::new(d), ForwardPlans::new());
    let many_out = |x: &Tensor| -> Result<Vec<Tensor>> {
        let base = x.mul(&fx.w)?.add(&fx.b)?.relu()?;
        (0..10).map(|i| base.add_scalar(i as f32)).collect()
    };
    for _ in 0..4 {
        let outs = plans.run(&[11u64; 20], &fx.x, &|f| fx.list(f), many_out).unwrap();
        assert_eq!(outs.len(), 10);
        for (i, t) in outs.iter().enumerate() {
            assert_eq!(t.to_vec::<f32>().unwrap(), fx.want.iter().map(|v| v + i as f32).collect::<Vec<_>>());
        }
    }
    assert_eq!(plans.replays(), 2);

    let simple = ForwardPlans::new();
    (0..3).for_each(|_| assert_eq!(vals(&fx.run(&simple, &[42], &fx.x).unwrap()), fx.want));
    assert_eq!(simple.replays(), 1);
    ctx.sync().unwrap();
    let before = ctx.work_stats().bind_groups;
    (0..5).for_each(|_| assert_eq!(vals(&fx.run(&simple, &[42], &fx.x).unwrap()), fx.want));
    assert_eq!((ctx.work_stats().bind_groups - before, simple.replays()), (0, 6));
}

#[test]
fn plan_replay_starts_the_gpu_early_and_detects_mutations() {
    let Some((ctx, d)) = register_private_dev(13) else { return };
    let _g = no_grad();
    let (x, w, w2, plans) = (
        dev_slice(d, &[1.0, 2.0, 3.0, 4.0], &[4]),
        dev_slice(d, &[1.0; 4], &[4]),
        dev_slice(d, &[2.0; 4], &[4]),
        ForwardPlans::new(),
    );
    let chain = |x: &Tensor, wt: &Tensor| -> Result<Vec<Tensor>> {
        (0..89).try_fold(x.mul(wt)?, |t, _| t.add_scalar(1.0)).map(|t| vec![t])
    };
    let run = |key: u64, wt: &Tensor| vals(&run_w(&plans, key, &x, wt, |x| chain(x, wt)));
    (0..3).for_each(|_| assert_eq!(run(1, &w), [90.0, 91.0, 92.0, 93.0]));
    assert_eq!(plans.replays(), 1);
    // 90 dispatches after a wait: 16, 32, then the rest with the readback. An interval caps the pieces.
    for (interval, expect_subs) in [(None, 3u64), (Some(24), 5), (Some(1024), 3)] {
        if let Some(n) = interval {
            ctx.set_flush_interval(n);
        }
        ctx.sync().unwrap();
        let before = ctx.work_stats().submissions;
        assert_eq!(run(1, &w), [90.0, 91.0, 92.0, 93.0]);
        assert_eq!(ctx.work_stats().submissions - before, expect_subs);
    }
    let before = plans.replays();
    assert_eq!((run(1, &w2), plans.replays()), (vec![91.0, 93.0, 95.0, 97.0], before));
    (0..3).for_each(|_| _ = run(2, &w));
    let before = plans.replays();
    w.fill_assign(3.0).unwrap();
    assert_eq!((run(2, &w), plans.replays()), (vec![92.0, 95.0, 98.0, 101.0], before));
}

#[test]
fn run_many_records_replays_and_distinguishes_multi_input_signatures() {
    let Some((ctx, d)) = register_private_dev(15) else { return };
    let _g = no_grad();
    let mk = |s: &[f32], sh: &[usize]| dev_slice(d, s, sh);
    let (a, b, c) = (mk(&[1.0, 2.0, 3.0, 4.0], &[4]), mk(&[10.0, 20.0, 30.0, 40.0], &[4]), mk(&[2.0], &[1]));
    let (w, plans) = (mk(&[0.5, 1.0, 1.5, 2.0], &[4]), ForwardPlans::new());
    let call3 =
        |xs: &[&Tensor]| -> Result<Vec<Tensor>> { Ok(vec![xs[0].mul(&w)?.add(xs[1])?.mul(xs[2])?.gelu()?]) };
    let run3 = |xs: &[&Tensor]| plans.run_many(&[7], xs, &|f| f(&w), call3).unwrap();
    let want = |xs: &[&Tensor]| vals(&call3(xs).unwrap());

    let expected = want(&[&a, &b, &c]);
    let held: Vec<_> = (0..4).map(|_| run3(&[&a, &b, &c])).collect();
    assert!(plans.replays() == 2 && held.iter().all(|o| vals(o) == expected));

    let (a2, b2, c2) =
        (mk(&[-2.0, 0.5, 1.0, -1.0], &[4]), mk(&[1.0, -1.0, 2.0, 0.5], &[4]), mk(&[0.5], &[1]));
    assert_eq!((vals(&run3(&[&a2, &b2, &c2])), plans.replays()), (want(&[&a2, &b2, &c2]), 3));
    assert!(held.iter().all(|o| vals(o) == expected));

    assert_eq!(vals(&run3(&[&a, &b, &c])), expected);
    ctx.sync().unwrap();
    let before = ctx.work_stats().bind_groups;
    (0..4).for_each(|_| assert_eq!(vals(&run3(&[&a, &b, &c])), expected));
    assert_eq!(ctx.work_stats().bind_groups - before, 0);

    // Distinct rank splits, aliased inputs, and listed-external overlap checks.
    let (x23, x4, x2, x34) =
        (mk(&[1.0; 6], &[2, 3]), mk(&[2.0; 4], &[4]), mk(&[3.0; 2], &[2]), mk(&[4.0; 12], &[3, 4]));
    let sum2 = |xs: &[&Tensor]| -> Result<Vec<Tensor>> { Ok(vec![xs[0].sum_all()?.add(&xs[1].sum_all()?)?]) };
    let p_sig = ForwardPlans::new();
    (0..3)
        .for_each(|_| assert_eq!(vals(&p_sig.run_many(&[1], &[&x23, &x4], &|_| {}, sum2).unwrap()), [14.0]));
    assert_eq!(
        (p_sig.replays(), vals(&p_sig.run_many(&[1], &[&x2, &x34], &|_| {}, sum2).unwrap()), p_sig.replays()),
        (1, vec![54.0], 1)
    );

    let p_alias = ForwardPlans::new();
    let branch_alias = |xs: &[&Tensor]| -> Result<Vec<Tensor>> {
        Ok(vec![if xs[0].same_storage(xs[1]) { xs[0].mul_scalar(10.0)? } else { xs[0].add(xs[1])? }])
    };
    (0..3).for_each(|_| {
        assert_eq!(
            vals(&p_alias.run_many(&[0], &[&a, &b], &|_| {}, branch_alias).unwrap()),
            [11.0, 22.0, 33.0, 44.0]
        )
    });
    let al_out = vals(&p_alias.run_many(&[0], &[&a, &a], &|_| {}, branch_alias).unwrap());
    assert_eq!((p_alias.replays(), al_out), (1, vec![10.0, 20.0, 30.0, 40.0]));

    let p_ext = ForwardPlans::new();
    let add_w = |xs: &[&Tensor]| -> Result<Vec<Tensor>> { Ok(vec![xs[0].add(xs[1])?.add(&w)?]) };
    let (want_aw, want_ab) = (vals(&add_w(&[&a, &w]).unwrap()), vals(&add_w(&[&a, &b]).unwrap()));
    (0..3).for_each(|_| {
        assert_eq!(vals(&p_ext.run_many(&[0], &[&a, &w], &|f| f(&w), add_w).unwrap()), want_aw)
    });
    assert!(p_ext.replays() == 0 && p_ext.refusal().is_some_and(|r| r.contains("external")));
    assert_eq!(
        (vals(&p_ext.run_many(&[0], &[&a, &b], &|f| f(&w), add_w).unwrap()), p_ext.replays()),
        (want_ab.clone(), 0)
    );

    let p_warm = ForwardPlans::new();
    let branch_ext = |xs: &[&Tensor]| -> Result<Vec<Tensor>> {
        Ok(vec![if xs[1].same_storage(&w) { xs[0].mul_scalar(100.0)? } else { xs[0].add(xs[1])?.add(&w)? }])
    };
    (0..3).for_each(|_| {
        assert_eq!(vals(&p_warm.run_many(&[0], &[&a, &b], &|f| f(&w), branch_ext).unwrap()), want_ab)
    });
    let w_out = vals(&p_warm.run_many(&[0], &[&a, &w], &|f| f(&w), branch_ext).unwrap());
    assert_eq!((p_warm.replays(), w_out), (1, vec![100.0, 200.0, 300.0, 400.0]));

    let before = plans.replays();
    w.fill_assign(2.0).unwrap();
    assert_eq!((vals(&run3(&[&a, &b, &c])), plans.replays()), (want(&[&a, &b, &c]), before));
}

#[test]
fn liveness_aliasing_reuses_non_overlapping_internal_buffers_bit_identically() {
    let Some((ctx, d)) = register_private_dev(16) else { return };
    let _g = no_grad();

    // 1. Deep sequential chain: 20 stages x 3 ops = 61 dispatches over 64 KiB intermediates.
    {
        let n = 16_384usize;
        let x1 = dev_gen(d, n, |i| ((i % 29) as f32 - 14.0) * 0.05);
        let x2 = dev_gen(d, n, |i| ((i % 31) as f32 - 15.0) * 0.04);
        let w = dev_gen(d, n, |i| 0.25 + (i % 7) as f32 * 0.05);
        let chain = |x: &Tensor| -> Result<Vec<Tensor>> {
            let mut kept = Vec::with_capacity(61);
            let mut t = x.add(&w)?;
            kept.push(t.clone());
            for _ in 0..20 {
                t = t.mul_scalar(0.97)?;
                kept.push(t.clone());
                t = t.add(&w)?;
                kept.push(t.clone());
                t = t.relu()?;
                kept.push(t.clone());
            }
            Ok(vec![t])
        };
        let (want1, want2) = (bits(&chain(&x1).unwrap()), bits(&chain(&x2).unwrap()));
        let (plans, rec_out, misses, _) = record_trimmed(&ctx, 1, (&x1, &w), &want1, chain);
        assert!(misses >= 50);
        let held: Vec<_> = (0..2).map(|_| run_w(&plans, 1, &x1, &w, chain)).collect();
        assert!(plans.replays() == 2 && held.iter().all(|o| bits(o) == want1));
        assert!(ctx.plan_internal_buffers() == 2 && ctx.memory_usage().plan_bytes < 4 * (n * 4) as u64);
        let out2 = run_w(&plans, 1, &x2, &w, chain);
        assert!(
            plans.replays() == 3
                && bits(&out2) == want2
                && held.iter().all(|o| bits(o) == want1)
                && bits(&rec_out) == want1
        );
    }
    assert_eq!(ctx.plan_internal_buffers(), 0);

    // 2. Skip / residual connection + overlapping branches + multi-output where out1 feeds out2.
    {
        let n = 1024usize;
        let (x1, x2) =
            (dev_gen(d, n, |i| (i as f32 * 0.013).sin()), dev_gen(d, n, |i| (i as f32 * 0.019).cos()));
        let w1 = dev_gen(d, n, |i| 0.5 + (i % 11) as f32 * 0.07);
        let w2 = dev_gen(d, n, |i| -0.4 + (i % 13) as f32 * 0.06);
        let b1 = dev_gen(d, n, |i| ((i % 5) as f32 - 2.0) * 0.1);
        let dag = |x: &Tensor| -> Result<Vec<Tensor>> {
            let s0 = x.mul(&w1)?;
            let h = (0..8).try_fold(s0.add(&b1)?, |h, s| h.mul_scalar(0.95)?.add_scalar(0.05 * s as f32))?;
            let (ba, bb) = (h.add(&s0)?.relu()?, h.mul(&w2)?.add(&b1)?);
            let out1 = ba.add(&bb)?;
            Ok(vec![out1.clone(), out1.mul(&s0)?.add(&bb)?])
        };
        verify_plan_replay_isolation(2, (&x1, &x2), &|f| [&w1, &w2, &b1].into_iter().for_each(f), dag);
    }

    // 3. Clear (zeros) + Copy (cat) + mixed buffer sizes (1024 B, 2048 B, 256 B).
    {
        let n = 256usize;
        let (x1, x2) = (dev_gen(d, n, |i| 1.0 + i as f32 * 0.01), dev_gen(d, n, |i| -2.0 + i as f32 * 0.02));
        verify_plan_replay_isolation(3, (&x1, &x2), &|_| {}, |x| {
            let scaled = x.mul_scalar(1000.0)?.add_scalar(777.0)?.mul_scalar(0.001)?;
            let a = Tensor::zeros_with([n], DType::F32, d)?.add(&scaled)?;
            let b = a.add_scalar(1.5)?;
            let cat2 = Tensor::cat(&[&a, &b], 0)?.mul_scalar(0.5)?.add_scalar(0.25)?;
            Ok(vec![cat2.clone(), cat2.sum_all()?])
        });
    }
}

#[test]
fn liveness_aliasing_handles_pool_recycled_spans_and_protects_externals() {
    let Some((ctx, d)) = register_private_dev(17) else { return };
    let _g = no_grad();
    let (x1, x2) =
        (dev_gen(d, 512, |i| (i as f32 - 256.0) * 0.01), dev_gen(d, 512, |i| (256.0 - i as f32) * 0.02));
    let w = dev_gen(d, 512, |i| 0.5 + (i % 9) as f32 * 0.1);
    let orig_bits = bits(&[x1.clone(), x2.clone(), w.clone()]);

    let recycled = |x: &Tensor| -> Result<Vec<Tensor>> {
        let t1 = x.add(&w)?.mul_scalar(2.0)?;
        let t2 = {
            let tmp = t1.add_scalar(3.0)?;
            drop(t1);
            tmp
        };
        let t3 = {
            let tmp = t2.mul(&w)?;
            drop(t2);
            tmp
        };
        Ok(vec![t3.add_scalar(5.0)?])
    };
    let (want1, want2) = (bits(&recycled(&x1).unwrap()), bits(&recycled(&x2).unwrap()));
    let (plans, rec_out, misses, _) = record_trimmed(&ctx, 10, (&x1, &w), &want1, recycled);
    assert!(misses <= 2 && plans.refusal().is_none() && ctx.plan_internal_buffers() == 2);

    let rep1 = run_w(&plans, 10, &x1, &w, recycled);
    assert!(plans.replays() == 1 && bits(&rep1) == want1);
    (0..4).for_each(|_| assert_eq!(bits(&run_w(&plans, 10, &x2, &w, recycled)), want2));
    assert!(plans.replays() == 5 && bits(&rep1) == want1 && bits(&rec_out) == want1);
    assert_eq!(bits(&[x1.clone(), x2.clone(), w.clone()]), orig_bits);

    {
        let same_op = |x: &Tensor| -> Result<Vec<Tensor>> {
            let t0 = x.add(&w)?;
            (0..2).for_each(|_| drop(ctx.alloc(512 * 4).unwrap()));
            Ok(vec![t0.mul_scalar(2.0)?])
        };
        let (ws1, ws2, p) = (bits(&same_op(&x1).unwrap()), bits(&same_op(&x2).unwrap()), ForwardPlans::new());
        (0..3).for_each(|_| assert_eq!(bits(&run_w(&p, 12, &x1, &w, same_op)), ws1));
        assert!(p.refusal().is_none() && p.replays() == 1);
        assert_eq!((bits(&run_w(&p, 12, &x2, &w, same_op)), p.replays()), (ws2, 2));
    }
    {
        let mk_pre = || dev_gen(d, 512, |i| 0.25 + i as f32 * 0.001);
        let (pre, p_pre) = (RefCell::new(Some(mk_pre())), ForwardPlans::new());
        let run_pre = |x: &Tensor| -> Result<Vec<Tensor>> {
            let t0 = x.add(pre.borrow().as_ref().unwrap())?;
            *pre.borrow_mut() = None;
            Ok(vec![t0.mul_scalar(2.0)?])
        };
        let _ = p_pre.run(&[13], &x1, &|_| {}, run_pre).unwrap();
        *pre.borrow_mut() = Some(mk_pre());
        ctx.trim_pool();
        let hits0 = ctx.pool_stats().hits;
        let _ = p_pre.run(&[13], &x1, &|_| {}, run_pre).unwrap();
        assert!(
            ctx.pool_stats().hits > hits0
                && p_pre.replays() == 0
                && p_pre.refusal().is_some_and(|r| r.contains("not listed"))
        );
    }

    let (state, impure) = (RefCell::new(w.clone()), ForwardPlans::new());
    let want_imp = bits(&[x1.add_scalar(1.0).unwrap().mul_scalar(2.0).unwrap()]);
    for _ in 0..3 {
        let out = impure
            .run(&[11], &x1, &|f| f(&state.borrow()), |x| -> Result<Vec<Tensor>> {
                let fresh = x.add_scalar(1.0)?;
                *state.borrow_mut() = fresh.clone();
                Ok(vec![fresh.mul_scalar(2.0)?])
            })
            .unwrap();
        assert_eq!(bits(&out), want_imp);
    }
    assert!(impure.replays() == 0 && impure.refusal().is_some_and(|r| r.contains("external")));
}

#[test]
fn liveness_aliasing_bucket_adoption_and_unused_eviction() {
    let Some((ctx, d)) = register_private_dev(18) else { return };
    // The buffer counts below are those of the recorded order.
    ctx.set_plan_levels(false);
    let _g = no_grad();
    let (x1, x2) =
        (dev_gen(d, 512, |i| (i as f32 - 256.0) * 0.01), dev_gen(d, 512, |i| (256.0 - i as f32) * 0.02));
    let w = dev_gen(d, 512, |i| 0.5 + (i % 7) as f32 * 0.1);

    {
        let cross = |x: &Tensor| -> Result<Vec<Tensor>> {
            let a0 = x.add(&w)?;
            let (c0, b) = (a0.mul_scalar(2.0)?, x.mul(&w)?);
            let out0 = c0.add(&b)?;
            drop((a0, c0));
            let a1 = b.add_scalar(1.0)?;
            drop(b);
            Ok(vec![out0, a1.add_scalar(2.0)?])
        };
        let (want1, want2) = (bits(&cross(&x1).unwrap()), bits(&cross(&x2).unwrap()));
        let (plans, rec_out, misses, cached) = record_trimmed(&ctx, 20, (&x1, &w), &want1, cross);
        assert_eq!((misses, cached, ctx.plan_internal_buffers()), (4, 0, 2));
        assert!(plans.refusal().is_none());
        let (rep1, rep2) = (run_w(&plans, 20, &x1, &w, cross), run_w(&plans, 20, &x2, &w, cross));
        assert!(
            plans.replays() == 2 && bits(&rep1) == want1 && bits(&rep2) == want2 && bits(&rec_out) == want1
        );
    }
    {
        let (chunk_bytes, delta_bytes) = (4u64 << 20, RefCell::new(None::<u64>));
        let trim = |x: &Tensor| -> Result<Vec<Tensor>> {
            ctx.trim_pool();
            let before = ctx.device_memory().map(|(alloc, _)| alloc);
            for _ in 0..8 {
                drop(ctx.alloc(chunk_bytes).unwrap());
                ctx.trim_pool();
            }
            if let (Some(b), Some(a)) = (before, ctx.device_memory().map(|(alloc, _)| alloc)) {
                *delta_bytes.borrow_mut() = Some(a.saturating_sub(b));
            }
            assert_eq!(ctx.pool_stats().cached_bytes, 0);
            Ok(vec![x.add(&w)?.relu()?])
        };
        let (want1, want2) =
            (bits(&[x1.add(&w).unwrap().relu().unwrap()]), bits(&[x2.add(&w).unwrap().relu().unwrap()]));
        let plans = ForwardPlans::new();
        assert_eq!(bits(&run_w(&plans, 21, &x1, &w, trim)), want1);
        *delta_bytes.borrow_mut() = None;
        assert_eq!(bits(&run_w(&plans, 21, &x1, &w, trim)), want1);
        assert!(plans.refusal().is_none() && delta_bytes.borrow().is_none_or(|d| d < 2 * chunk_bytes));
        assert_eq!((bits(&run_w(&plans, 21, &x2, &w, trim)), plans.replays()), (want2, 1));
    }
}

#[test]
fn plan_n_way_dynamic_binds_eager_head_start_and_vram_scaled_limits() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    for (vram, discrete, want) in [
        (0, true, (GIB, 256 * MIB)),
        (0, false, (GIB, 256 * MIB)),
        (16 * GIB, false, (GIB, 256 * MIB)),
        (2 * GIB, true, (GIB, 256 * MIB)),
        (4 * GIB, true, (GIB, 512 * MIB)),
        (8 * GIB, true, (2 * GIB, GIB)),
        (16 * GIB, true, (4 * GIB, GIB)),
        (24 * GIB, true, (4 * GIB, GIB)),
    ] {
        assert_eq!(crate::context::plan_byte_limits_for_test(vram, discrete), want);
    }

    let Some((ctx, d)) = super::alloc_private_dev() else { return };
    let _g = no_grad();
    let vram = ctx.vram_stats().dedicated_bytes;
    assert_eq!(
        ctx.plan_byte_limits(),
        crate::context::plan_byte_limits_for_test(vram, ctx.summary().device_type == "DiscreteGpu")
    );

    // 2. N-way (8-entry) dynamic bind cache across 6 rotating input buffers.
    let w = dev_slice(d, &[2.0; 4], &[4]);
    let xs: Vec<_> = (0..6)
        .map(|i| dev_slice(d, &[i as f32, i as f32 + 1.0, i as f32 + 2.0, i as f32 + 3.0], &[4]))
        .collect();
    let call = |x: &Tensor| -> Result<Vec<Tensor>> { Ok(vec![x.mul(&w)?.add_scalar(1.0)?]) };
    let wants: Vec<Vec<f32>> = xs.iter().map(|x| vals(&call(x).unwrap())).collect();
    let plans = ForwardPlans::new();
    (0..3).for_each(|_| _ = run_w(&plans, 1, &xs[0], &w, call));
    assert_eq!(plans.replays(), 1);
    xs.iter().zip(&wants).for_each(|(x, want)| assert_eq!(&vals(&run_w(&plans, 1, x, &w, call)), want));
    ctx.sync().unwrap();
    let bg0 = ctx.work_stats().bind_groups;
    for _ in 0..3 {
        xs.iter().zip(&wants).for_each(|(x, want)| assert_eq!(&vals(&run_w(&plans, 1, x, &w, call)), want));
    }
    assert_eq!((ctx.work_stats().bind_groups - bg0, ctx.plan_stats().1), (0, ctx.memory_usage().plan_bytes));

    // 4. `trim_pool()` clears dynamic bind caches without dropping the cached plan.
    let x0_id = buf_id(&xs[0]);
    assert!(ctx.plan_dynamic_bind_entries() >= 6 && ctx.plan_dynamic_bind_holds_id(x0_id));
    ctx.trim_pool();
    assert!(ctx.plan_dynamic_bind_entries() == 0 && !ctx.plan_dynamic_bind_holds_id(x0_id));
    let (bg_trim, r0) = (ctx.work_stats().bind_groups, plans.replays());
    let out = run_w(&plans, 1, &xs[0], &w, call);
    assert!(
        plans.replays() == r0 + 1
            && ctx.work_stats().bind_groups > bg_trim
            && ctx.plan_dynamic_bind_holds_id(x0_id)
            && vals(&out) == wants[0]
    );

    // 5. Eager mode's 16-dispatch head-start is preserved after default plan replay.
    ctx.sync().unwrap();
    let subs0 = ctx.work_stats().submissions;
    let t = (0..16).fold(xs[0].clone(), |acc, _| acc.add_scalar(1.0).unwrap());
    assert_eq!(ctx.work_stats().submissions - subs0, 1);
    drop(t);

    // 6. `MAX_PLANS = 32` holds > 8 distinct shapes concurrently without LRU eviction.
    let multi = ForwardPlans::new();
    let shapes: Vec<_> = (0..12).map(|i| on_dev(Tensor::full([1, 4, 8 + i * 2, 8], 1.0f32), d)).collect();
    let simple = |x: &Tensor| -> Result<Vec<Tensor>> { Ok(vec![x.mul_scalar(2.0)?.add_scalar(1.0)?]) };
    (0..3).for_each(|_| shapes.iter().for_each(|x| _ = multi.run(&[100], x, &|_| {}, simple).unwrap()));
    assert!(ctx.plan_stats().0 >= 12);
    let r0 = multi.replays();
    shapes.iter().for_each(|x| assert_eq!(vals(&multi.run(&[100], x, &|_| {}, simple).unwrap())[0], 3.0));
    assert_eq!(multi.replays() - r0, 12);

    // 7. Automatic pool pressure trim & discarded-buffer sweep retire evicted IDs from DynamicBindCache.
    let (big_w, big_x, p_press) = (
        on_dev(Tensor::full([(MIB / 4) as usize], 2.0f32), d),
        on_dev(Tensor::full([(MIB / 4) as usize], 3.0f32), d),
        ForwardPlans::new(),
    );
    let big_call = |x: &Tensor| -> Result<Vec<Tensor>> { Ok(vec![x.mul(&big_w)?.add_scalar(1.0)?]) };
    (0..3).for_each(|_| assert_eq!(vals(&run_w(&p_press, 200, &big_x, &big_w, big_call))[0], 7.0));
    assert_eq!(p_press.replays(), 1);
    ctx.sync().unwrap();
    let bg_s = ctx.work_stats().bind_groups;
    let out_s = run_w(&p_press, 200, &big_x, &big_w, big_call);
    let out_s_id = buf_id(&out_s[0]);
    assert!(
        vals(&out_s)[0] == 7.0
            && ctx.work_stats().bind_groups == bg_s
            && ctx.plan_dynamic_bind_holds_id(out_s_id)
    );
    drop(out_s);

    let trims0 = ctx.vram_stats().pressure_trims;
    ctx.set_vram_soft_limit(Some(ctx.vram_stats().live_bytes.saturating_add(2 * MIB)));
    let spike = ctx.alloc(4 * MIB).unwrap();
    let after = ctx.vram_stats();
    assert!(
        after.pressure_trims > trims0 && after.pooled_bytes == 0 && !ctx.plan_dynamic_bind_holds_id(out_s_id)
    );
    drop(spike);
    ctx.set_vram_soft_limit(None);

    let bg_a = ctx.work_stats().bind_groups;
    let out_a = run_w(&p_press, 200, &big_x, &big_w, big_call);
    assert!(
        vals(&out_a)[0] == 7.0
            && ctx.work_stats().bind_groups > bg_a
            && ctx.plan_dynamic_bind_holds_id(buf_id(&out_a[0]))
    );
    ctx.trim_pool();
    let out_d = run_w(&p_press, 200, &big_x, &big_w, big_call);
    let disc_id = buf_id(&out_d[0]);
    assert!(ctx.plan_dynamic_bind_holds_id(disc_id));
    ctx.set_vram_soft_limit(Some(1));
    drop((out_a, out_d));
    assert_eq!(ctx.vram_stats().pooled_bytes, 0);
    ctx.set_vram_soft_limit(None);
    let _fresh = ctx.alloc(2 * MIB).unwrap();
    assert!(!ctx.plan_dynamic_bind_holds_id(disc_id));
    drop((_fresh, p_press, big_x, big_w));

    // 8. Crossing a submission boundary inside a replay preserves `b.limit`.
    ctx.set_flush_interval(64);
    let p_lim = ForwardPlans::new();
    let chain17 = |x: &Tensor| -> Result<Vec<Tensor>> {
        (0..16).try_fold(x.mul(&w)?, |acc, _| acc.add_scalar(1.0)).map(|t| vec![t])
    };
    (0..3).for_each(|_| assert_eq!(vals(&run_w(&p_lim, 300, &xs[0], &w, chain17))[0], 16.0));
    assert_eq!(p_lim.replays(), 1);
    ctx.sync().unwrap();
    let subs0 = ctx.work_stats().submissions;
    let _no_sync = run_w(&p_lim, 300, &xs[0], &w, chain17);
    assert_eq!(ctx.work_stats().submissions - subs0, 1);
    let eager = (0..15).fold(xs[0].clone(), |acc, _| acc.add_scalar(1.0).unwrap());
    assert_eq!(ctx.work_stats().submissions - subs0, 2);
    drop(eager);
}

#[test]
fn forward_plans_owner_cap_bounds_multiscale_memory_with_lru_eviction() {
    let Some((ctx, d)) = register_private_dev(19) else { return };
    let _g = no_grad();
    ctx.release_memory().unwrap();

    let plans = ForwardPlans::new();
    assert_eq!(plans.max_plans(), None);
    plans.set_max_plans(Some(4));
    assert_eq!(plans.max_plans(), Some(4));

    let shapes: Vec<_> =
        (0..10).map(|i| on_dev(Tensor::full([1, 4, 16 + i * 4, 16 + i * 4], 1.0f32), d)).collect();
    let call = |x: &Tensor| -> Result<Vec<Tensor>> { Ok(vec![x.mul_scalar(2.0)?.add_scalar(1.0)?]) };
    let mut peak_bytes = 0u64;
    for x in &shapes {
        (0..3).for_each(|_| assert_eq!(vals(&plans.run(&[500], x, &|_| {}, call).unwrap())[0], 3.0));
        let (count, bytes) = ctx.plan_stats();
        assert!(count <= 4);
        peak_bytes = peak_bytes.max(bytes);
    }
    assert_eq!(ctx.plan_stats().0, 4);

    let r0 = plans.replays();
    shapes[6..10]
        .iter()
        .for_each(|x| assert_eq!(vals(&plans.run(&[500], x, &|_| {}, call).unwrap())[0], 3.0));
    assert_eq!(plans.replays() - r0, 4);

    let bytes_at_4 = ctx.plan_stats().1;
    plans.set_max_plans(Some(2));
    assert!(ctx.plan_stats().0 == 2 && ctx.plan_stats().1 < bytes_at_4 && peak_bytes > 0);

    plans.set_max_plans(Some(0));
    assert_eq!(ctx.plan_stats().0, 0);
    let r1 = plans.replays();
    (0..3).for_each(|_| assert_eq!(vals(&plans.run(&[500], &shapes[9], &|_| {}, call).unwrap())[0], 3.0));
    assert_eq!((ctx.plan_stats().0, plans.replays()), (0, r1));
}

/// Two branches of many steps with a shared start, updates in place and a join. Whatever the batch size, levels encode
/// every recorded step and give the bits of the recorded order, also when a batch ends exactly where the plan submits.
#[test]
fn independent_steps_side_by_side_keep_every_step_and_bit() {
    // A context of its own: other tests would count into the shared one.
    let Some((ctx, d)) = alloc_private_dev() else { return };
    let _g = no_grad();
    let w = dev_gen(d, 4096, |i| 0.5 + (i % 13) as f32 * 0.03);
    let call = |x: &Tensor| -> Result<Vec<Tensor>> {
        let start = x.mul(&w)?;
        let (mut a, mut b) = (start.add_scalar(1.0)?, start.relu()?);
        for i in 0..40 {
            a = a.mul(&w)?.add_scalar(i as f32 * 0.01)?.add_into_unique(&start)?;
            b = b.add(&w)?.sigmoid()?;
        }
        Ok(vec![a.add(&b)?, b])
    };
    let xs: Vec<Tensor> =
        (0..3).map(|k| dev_gen(d, 4096, |i| ((i * 7 + k * 31) % 97) as f32 * 0.02 - 1.0)).collect();
    let want: Vec<_> = xs.iter().map(|x| bits(&call(x).unwrap())).collect();
    for flush in [1, 3, 16, 17, 64, 1000] {
        ctx.set_flush_interval(flush);
        let steps = [false, true].map(|on| {
            ctx.set_plan_levels(on);
            let plans = ForwardPlans::new();
            let list = |v: &mut dyn FnMut(&Tensor)| v(&w);
            (0..2).for_each(|_| assert_eq!(bits(&plans.run(&[0], &xs[0], &list, call).unwrap()), want[0]));
            let before = ctx.work_stats().dispatches;
            let held: Vec<_> = (0..6).map(|i| plans.run(&[0], &xs[i % 3], &list, call).unwrap()).collect();
            let steps = ctx.work_stats().dispatches - before;
            assert_eq!((plans.replays(), plans.refusal()), (6, None));
            held.iter()
                .enumerate()
                .for_each(|(i, o)| assert_eq!(bits(o), want[i % 3], "levels {on}, flush {flush}"));
            steps
        });
        assert_eq!(steps[0], steps[1], "flush {flush}");
        assert!(steps[0] > 6 * 64, "the plan is longer than a batch");
    }
}

/// A level counts on buffers that are unused in its pass, so each replay opens its own.
#[test]
fn side_by_side_replays_of_one_batch_start_their_own_pass() {
    let Some((ctx, d)) = alloc_private_dev() else { return };
    let _g = no_grad();
    ctx.set_flush_interval(1000);
    let x = dev_gen(d, 4096, |i| i as f32 * 0.01);
    let call = |x: &Tensor| -> Result<Vec<Tensor>> { Ok(vec![x.sigmoid()?]) };
    for (on, sets) in [(false, 1), (true, 2)] {
        ctx.set_plan_levels(on);
        let plans = ForwardPlans::new();
        let run = || plans.run(&[0], &x, &|_| {}, call).unwrap();
        (0..2).for_each(|_| drop(run()));
        ctx.sync().unwrap();
        let (before, batches) = (ctx.pipeline_sets(), ctx.work_stats().submissions);
        let held = [run(), run()];
        assert_eq!(
            (ctx.pipeline_sets() - before, ctx.work_stats().submissions - batches),
            (sets, 0),
            "levels {on}"
        );
        assert_eq!(bits(&held[0]), bits(&held[1]));
        assert_eq!(plans.replays(), 2);
    }
}

/// A plan shorter than a batch never submits by itself. Replayed in a loop, it still starts the GPU as often as before.
#[test]
fn short_plans_in_a_loop_do_not_pile_up_in_one_batch() {
    let Some((ctx, d)) = alloc_private_dev() else { return };
    let _g = no_grad();
    let x = dev_gen(d, 64, |i| i as f32);
    let call = |x: &Tensor| -> Result<Vec<Tensor>> {
        (0..4).try_fold(x.add_scalar(1.0)?, |acc, _| acc.add_scalar(1.0)).map(|t| vec![t])
    };
    let submissions = [false, true].map(|on| {
        ctx.set_plan_levels(on);
        let plans = ForwardPlans::new();
        let run = || plans.run(&[0], &x, &|_| {}, call).unwrap();
        (0..2).for_each(|_| drop(run()));
        ctx.sync().unwrap();
        let before = ctx.work_stats().submissions;
        let mut last = run();
        for _ in 1..200 {
            last = run();
        }
        let submissions = ctx.work_stats().submissions - before;
        assert_eq!((vals(&last)[1], plans.replays()), (6.0, 200), "levels {on}");
        submissions
    });
    assert!(submissions[1] * 4 >= submissions[0] * 3 && submissions[0] > 10, "{submissions:?}");
}

/// Plans of several sizes, called in turns without a wait and fed with each other's results, give the bits of the eager
/// calls, also when their buffers hold NaN from before.
#[test]
fn side_by_side_plans_keep_their_bits_across_sizes_chains_and_old_contents() {
    let Some((ctx, d)) = alloc_private_dev() else { return };
    let _g = no_grad();
    let sizes = [(1, 12), (2, 12), (1, 20), (2, 20)];
    let w = dev_gen(d, 8 * 6 * 9, |i| ((i * 37) % 101) as f32 * 0.004 - 0.2).reshape([8, 6, 3, 3]).unwrap();
    let back = dev_gen(d, 6 * 8, |i| ((i * 29) % 83) as f32 * 0.02 - 0.8).reshape([6, 8, 1, 1]).unwrap();
    let call = |x: &Tensor| -> Result<Vec<Tensor>> {
        let y = x.conv2d(&w, None, 1, 1, 1, 1)?;
        let (a, b) = (y.relu()?.conv2d(&back, None, 1, 0, 1, 1)?, y.sigmoid()?.mean([2, 3], true)?);
        let c = y.mul(&b.tanh()?)?.conv2d(&back, None, 1, 0, 1, 1)?;
        Ok(vec![a.add(&c)?.tanh()?, c])
    };
    let xs: Vec<Tensor> = sizes
        .iter()
        .map(|&(n, s)| dev_gen(d, n * 6 * s * s, |i| ((i * 13) % 89) as f32 * 0.02 - 0.9))
        .zip(&sizes)
        .map(|(x, &(n, s))| x.reshape([n, 6, s, s]).unwrap())
        .collect();
    let chain = |f: &dyn Fn(&Tensor) -> Vec<Tensor>| {
        let mut now = xs.clone();
        let mut out = Vec::new();
        for round in 0..6 {
            for x in &mut now {
                let y = f(x);
                *x = y[0].clone();
                out.push(y);
            }
            if round == 3 {
                ctx.fill_plan_buffers(0xff);
            }
        }
        out.iter().map(|y| bits(y)).collect::<Vec<_>>()
    };
    let want = chain(&|x| call(x).unwrap());
    let different: std::collections::HashSet<u32> = want.iter().flatten().flatten().copied().collect();
    assert!(different.len() > 2000, "the results tell little: {} values", different.len());
    for on in [false, true] {
        ctx.set_plan_levels(on);
        let plans = ForwardPlans::new();
        let list = |v: &mut dyn FnMut(&Tensor)| [&w, &back].into_iter().for_each(v);
        assert!(chain(&|x| plans.run(&[0], x, &list, call).unwrap()) == want, "levels {on}");
        assert_eq!((plans.replays(), plans.refusal()), (16, None), "levels {on}");
    }
}

/// When the memory for levels can't be had, the plan is built in the recorded order with the buffers that order needs,
/// also when only the last byte is missing. The parameters, which both orders need, come first.
#[test]
fn a_plan_falls_back_to_the_recorded_order_when_memory_is_short() {
    let Some((ctx, d)) = alloc_private_dev() else { return };
    let _g = no_grad();
    let x = dev_gen(d, 4096, |i| (i % 97) as f32 * 0.02 - 1.0);
    let call = |x: &Tensor| -> Result<Vec<Tensor>> {
        let (mut a, mut b) = (x.add_scalar(1.0)?, x.relu()?);
        for _ in 0..6 {
            (a, b) = (a.sigmoid()?, b.add_scalar(0.5)?);
        }
        Ok(vec![a.add(&b)?])
    };
    let want = bits(&call(&x).unwrap());
    // Buffers, bytes and new bytes of the plan that is built when its new buffers may take `room` bytes.
    let build = |on: bool, room: u64| {
        ctx.release_memory().unwrap();
        ctx.set_plan_levels(on);
        let plans = ForwardPlans::new();
        let run = || bits(&plans.run(&[0], &x, &|_| {}, call).unwrap());
        assert_eq!(run(), want);
        ctx.set_plan_room(room);
        assert_eq!(run(), want);
        let used = room - ctx.set_plan_room(u64::MAX);
        (0..2).for_each(|_| assert_eq!(run(), want));
        let built = plans.refusal().is_none();
        assert_eq!(plans.replays(), if built { 2 } else { 0 }, "levels {on}, room {room}");
        built.then(|| (ctx.plan_internal_buffers(), ctx.plan_stats().1, used))
    };
    let recorded = build(false, u64::MAX).unwrap();
    let levels = build(true, u64::MAX).unwrap();
    assert!(
        levels.0 > recorded.0 && levels.2 > recorded.2 && recorded.2 > 0,
        "{levels:?} against {recorded:?}"
    );
    assert_eq!(build(true, levels.2), Some(levels), "exactly enough for levels");
    for room in [levels.2 - 1, recorded.2] {
        let (buffers, bytes, _) = build(true, room).expect("the recorded order fits");
        assert_eq!((buffers, bytes), (recorded.0, recorded.1), "room {room}");
    }
    assert_eq!(build(true, recorded.2 - 1), None, "not even the recorded order fits");
}
