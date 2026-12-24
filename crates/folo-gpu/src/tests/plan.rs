//! [`crate::ForwardPlans`] on small calls: replay isolation, nested recordings, unplannable calls, panics,
//! lost devices, dynamic bind reuse, head-start flush jump, weight mutation invalidation, and static liveness
//! aliasing of non-overlapping internal buffers.

use std::cell::RefCell;

use folo_core::{DType, Device, Result, Tensor, no_grad};

use super::{gpu, on_dev, register_private_dev};
use crate::ForwardPlans;

struct PlanFix {
    x: Tensor,
    w: Tensor,
    b: Tensor,
    want: Vec<f32>,
}
impl PlanFix {
    fn new(d: Device) -> Self {
        let mk = |s: &[f32]| on_dev(Tensor::from_slice(s, [4]).unwrap(), d);
        let (x, w, b) =
            (mk(&[-2.0, -1.0, 0.5, 3.0]), mk(&[1.0, -2.0, 4.0, 0.5]), mk(&[0.5, 0.25, -1.0, 1.0]));
        Self { x, w, b, want: vec![0.0, 2.25, 1.0, 2.5] }
    }
    fn call(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        Ok(vec![x.mul(&self.w)?.add(&self.b)?.relu()?])
    }
    fn list(&self, f: &mut dyn FnMut(&Tensor)) {
        f(&self.w);
        f(&self.b);
    }
    fn run(&self, p: &ForwardPlans, key: &[u64], x: &Tensor) -> Result<Vec<Tensor>> {
        p.run(key, x, &|f| self.list(f), |x| self.call(x))
    }
}

fn vals(t: &[Tensor]) -> Vec<f32> {
    t[0].to_vec::<f32>().unwrap()
}

fn bits(ts: &[Tensor]) -> Vec<Vec<u32>> {
    ts.iter().map(|t| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()).collect()
}

type TensorLister<'a> = &'a dyn Fn(&mut dyn FnMut(&Tensor));

fn verify_plan_replay_isolation(
    key: u64,
    (x1, x2): (&Tensor, &Tensor),
    list: TensorLister<'_>,
    f: impl Fn(&Tensor) -> Result<Vec<Tensor>>,
) {
    let (want1, want2, plans) = (bits(&f(x1).unwrap()), bits(&f(x2).unwrap()), ForwardPlans::new());
    let held: Vec<_> = (0..4).map(|_| plans.run(&[key], x1, list, &f).unwrap()).collect();
    assert_eq!(plans.replays(), 2);
    assert!(held.iter().all(|o| bits(o) == want1));
    let out2 = plans.run(&[key], x2, list, &f).unwrap();
    assert_eq!(plans.replays(), 3);
    assert_eq!(bits(&out2), want2);
    assert!(held.iter().all(|o| bits(o) == want1));
}

#[test]
fn a_pure_call_replays_and_its_results_are_its_own() {
    let (_ctx, _g) = (gpu!(), no_grad());
    let (fx, plans) = (PlanFix::new(crate::init().unwrap()), ForwardPlans::new());
    let held: Vec<_> = (0..5).map(|_| fx.run(&plans, &[0], &fx.x).unwrap()).collect();
    assert!(plans.replays() == 3 && held.iter().all(|o| vals(o) == fx.want));
    let out = fx.run(&plans, &[0], &fx.x.mul_scalar(-1.0).unwrap()).unwrap();
    assert_eq!((plans.replays(), vals(&out)), (4, vec![2.5, 0.0, 0.0, 0.0]));
    assert!(held.iter().all(|o| vals(o) == fx.want));
}

#[test]
fn a_call_inside_a_recording_runs_as_part_of_it() {
    let (_ctx, _g) = (gpu!(), no_grad());
    let (fx, inner, outer) = (PlanFix::new(crate::init().unwrap()), ForwardPlans::new(), ForwardPlans::new());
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
    let (_ctx, _g) = (gpu!(), no_grad());
    let fx = PlanFix::new(crate::init().unwrap());
    let (both, only_w) = (|f: &mut dyn FnMut(&Tensor)| fx.list(f), |f: &mut dyn FnMut(&Tensor)| f(&fx.w));
    type TList<'a> = &'a dyn Fn(&mut dyn FnMut(&Tensor));
    type CallFn<'a> = &'a dyn Fn(&Tensor) -> Result<Vec<Tensor>>;
    let check = |list: TList<'_>, want: &[f32], refusal: Option<&str>, f: CallFn<'_>| {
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
    let (_ctx, _g) = (gpu!(), no_grad());
    let d = crate::init().unwrap();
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
fn plan_replay_single_submit_and_detects_mutations() {
    let Some((ctx, d)) = register_private_dev(13) else { return };
    let _g = no_grad();
    let mk = |s: &[f32]| on_dev(Tensor::from_slice(s, [4]).unwrap(), d);
    let (x, w, w2, plans) = (mk(&[1.0, 2.0, 3.0, 4.0]), mk(&[1.0; 4]), mk(&[2.0; 4]), ForwardPlans::new());
    let chain = |x: &Tensor, wt: &Tensor| -> Result<Vec<Tensor>> {
        (0..89).try_fold(x.mul(wt)?, |t, _| t.add_scalar(1.0)).map(|t| vec![t])
    };
    let run_w = |key: &[u64], wt: &Tensor| vals(&plans.run(key, &x, &|f| f(wt), |x| chain(x, wt)).unwrap());
    (0..3).for_each(|_| assert_eq!(run_w(&[1], &w), [90.0, 91.0, 92.0, 93.0]));
    assert_eq!(plans.replays(), 1);
    // Default plan replay encodes all 90 dispatches in one batch (1 submit at readback, no 16-dispatch split);
    // explicit `set_flush_interval(64)` still honors the override (16 + 64 + 10 = 3 submits).
    for (interval, expect_subs) in [(None, 1u64), (Some(64), 3)] {
        if let Some(n) = interval {
            ctx.set_flush_interval(n);
        }
        ctx.sync().unwrap();
        let before = ctx.work_stats().submissions;
        assert_eq!(run_w(&[1], &w), [90.0, 91.0, 92.0, 93.0]);
        assert_eq!(ctx.work_stats().submissions - before, expect_subs);
    }
    let before = plans.replays();
    assert_eq!((run_w(&[1], &w2), plans.replays()), (vec![91.0, 93.0, 95.0, 97.0], before));
    (0..3).for_each(|_| _ = run_w(&[2], &w));
    let before = plans.replays();
    w.fill_assign(3.0).unwrap();
    assert_eq!((run_w(&[2], &w), plans.replays()), (vec![92.0, 95.0, 98.0, 101.0], before));
}

#[test]
fn run_many_records_replays_and_distinguishes_multi_input_signatures() {
    let Some((ctx, d)) = register_private_dev(15) else { return };
    let _g = no_grad();
    let mk = |s: &[f32], shape: &[usize]| on_dev(Tensor::from_slice(s, shape).unwrap(), d);
    let (a, b, c) = (mk(&[1.0, 2.0, 3.0, 4.0], &[4]), mk(&[10.0, 20.0, 30.0, 40.0], &[4]), mk(&[2.0], &[1]));
    let w = mk(&[0.5, 1.0, 1.5, 2.0], &[4]);
    let plans = ForwardPlans::new();

    let call3 =
        |xs: &[&Tensor]| -> Result<Vec<Tensor>> { Ok(vec![xs[0].mul(&w)?.add(xs[1])?.mul(xs[2])?.gelu()?]) };
    let want = |x0: &Tensor, x1: &Tensor, x2: &Tensor| vals(&call3(&[x0, x1, x2]).unwrap());

    let expected = want(&a, &b, &c);
    let held: Vec<_> =
        (0..4).map(|_| plans.run_many(&[7], &[&a, &b, &c], &|f| f(&w), call3).unwrap()).collect();
    assert!(plans.replays() == 2 && held.iter().all(|o| vals(o) == expected));

    let (a2, b2, c2) =
        (mk(&[-2.0, 0.5, 1.0, -1.0], &[4]), mk(&[1.0, -1.0, 2.0, 0.5], &[4]), mk(&[0.5], &[1]));
    let out2 = plans.run_many(&[7], &[&a2, &b2, &c2], &|f| f(&w), call3).unwrap();
    assert_eq!((plans.replays(), vals(&out2)), (3, want(&a2, &b2, &c2)));
    assert!(held.iter().all(|o| vals(o) == expected));

    // Dynamic bind reuse when re-running with same input buffers.
    assert_eq!(vals(&plans.run_many(&[7], &[&a, &b, &c], &|f| f(&w), call3).unwrap()), expected);
    ctx.sync().unwrap();
    let before = ctx.work_stats().bind_groups;
    (0..4).for_each(|_| {
        assert_eq!(vals(&plans.run_many(&[7], &[&a, &b, &c], &|f| f(&w), call3).unwrap()), expected)
    });
    assert_eq!(ctx.work_stats().bind_groups - before, 0);

    // Distinct rank splits ([2, 3], [4] vs [2], [3, 4]) must not collide on signature.
    let p_sig = ForwardPlans::new();
    let (x23, x4, x2, x34) =
        (mk(&[1.0; 6], &[2, 3]), mk(&[2.0; 4], &[4]), mk(&[3.0; 2], &[2]), mk(&[4.0; 12], &[3, 4]));
    let sum2 = |xs: &[&Tensor]| -> Result<Vec<Tensor>> { Ok(vec![xs[0].sum_all()?.add(&xs[1].sum_all()?)?]) };
    (0..3)
        .for_each(|_| assert_eq!(vals(&p_sig.run_many(&[1], &[&x23, &x4], &|_| {}, sum2).unwrap()), [14.0]));
    assert_eq!(p_sig.replays(), 1);
    assert_eq!(vals(&p_sig.run_many(&[1], &[&x2, &x34], &|_| {}, sum2).unwrap()), [54.0]);
    assert_eq!(p_sig.replays(), 1);

    // Aliased inputs bypass planning both before and after warming a distinct-input plan.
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
    assert_eq!(p_alias.replays(), 1);
    assert_eq!(
        vals(&p_alias.run_many(&[0], &[&a, &a], &|_| {}, branch_alias).unwrap()),
        [10.0, 20.0, 30.0, 40.0]
    );
    assert_eq!(p_alias.replays(), 1);

    // Input overlapping a listed external must be refused during recording.
    let p_ext = ForwardPlans::new();
    let add_with_w = |xs: &[&Tensor]| -> Result<Vec<Tensor>> { Ok(vec![xs[0].add(xs[1])?.add(&w)?]) };
    let (want_aw, want_ab) = (vals(&add_with_w(&[&a, &w]).unwrap()), vals(&add_with_w(&[&a, &b]).unwrap()));
    (0..3).for_each(|_| {
        assert_eq!(vals(&p_ext.run_many(&[0], &[&a, &w], &|f| f(&w), add_with_w).unwrap()), want_aw)
    });
    assert!(
        p_ext.replays() == 0 && p_ext.refusal().is_some_and(|r| r.contains("external")),
        "{:?}",
        p_ext.refusal()
    );
    assert_eq!(
        (vals(&p_ext.run_many(&[0], &[&a, &b], &|f| f(&w), add_with_w).unwrap()), p_ext.replays()),
        (want_ab.clone(), 0)
    );

    // Warm distinct-input plan must also bypass replay when later called with an input aliasing a listed external.
    let p_warm_ext = ForwardPlans::new();
    let branch_ext = |xs: &[&Tensor]| -> Result<Vec<Tensor>> {
        Ok(vec![if xs[1].same_storage(&w) { xs[0].mul_scalar(100.0)? } else { xs[0].add(xs[1])?.add(&w)? }])
    };
    (0..3).for_each(|_| {
        assert_eq!(vals(&p_warm_ext.run_many(&[0], &[&a, &b], &|f| f(&w), branch_ext).unwrap()), want_ab)
    });
    assert_eq!(p_warm_ext.replays(), 1);
    assert_eq!(
        vals(&p_warm_ext.run_many(&[0], &[&a, &w], &|f| f(&w), branch_ext).unwrap()),
        [100.0, 200.0, 300.0, 400.0]
    );
    assert_eq!(p_warm_ext.replays(), 1);

    // External weight mutation invalidates multi-input plan.
    let before = plans.replays();
    w.fill_assign(2.0).unwrap();
    let out_mut = plans.run_many(&[7], &[&a, &b, &c], &|f| f(&w), call3).unwrap();
    assert_eq!((plans.replays(), vals(&out_mut)), (before, want(&a, &b, &c)));
}

#[test]
fn liveness_aliasing_reuses_non_overlapping_internal_buffers_bit_identically() {
    let Some((ctx, d)) = register_private_dev(16) else { return };
    let _g = no_grad();
    let mk = |v: Vec<f32>, shape: &[usize]| on_dev(Tensor::from_slice(&v, shape).unwrap(), d);

    // 1. Deep sequential chain: 20 stages x 3 ops = 61 dispatches over 64 KiB intermediates.
    {
        let n = 16_384usize;
        let x1 = mk((0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect(), &[n]);
        let x2 = mk((0..n).map(|i| ((i % 31) as f32 - 15.0) * 0.04).collect(), &[n]);
        let w = mk((0..n).map(|i| 0.25 + (i % 7) as f32 * 0.05).collect(), &[n]);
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
        let (want1, want2, plans) =
            (bits(&chain(&x1).unwrap()), bits(&chain(&x2).unwrap()), ForwardPlans::new());
        assert_eq!(bits(&plans.run(&[1], &x1, &|f| f(&w), chain).unwrap()), want1);
        ctx.trim_pool();
        let misses_before = ctx.pool_stats().misses;
        let rec_out = plans.run(&[1], &x1, &|f| f(&w), chain).unwrap();
        assert!(ctx.pool_stats().misses - misses_before >= 50);
        assert_eq!(bits(&rec_out), want1);
        let held: Vec<_> = (0..2).map(|_| plans.run(&[1], &x1, &|f| f(&w), chain).unwrap()).collect();
        assert!(plans.replays() == 2 && held.iter().all(|o| bits(o) == want1));
        assert_eq!(ctx.plan_internal_buffers(), 2);
        assert!(ctx.memory_usage().plan_bytes < 4 * (n * 4) as u64);

        let out2 = plans.run(&[1], &x2, &|f| f(&w), chain).unwrap();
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
        let x1 = mk((0..n).map(|i| (i as f32 * 0.013).sin()).collect(), &[n]);
        let x2 = mk((0..n).map(|i| (i as f32 * 0.019).cos()).collect(), &[n]);
        let w1 = mk((0..n).map(|i| 0.5 + (i % 11) as f32 * 0.07).collect(), &[n]);
        let w2 = mk((0..n).map(|i| -0.4 + (i % 13) as f32 * 0.06).collect(), &[n]);
        let b1 = mk((0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.1).collect(), &[n]);
        let dag = |x: &Tensor| -> Result<Vec<Tensor>> {
            let s0 = x.mul(&w1)?;
            let mut h = s0.add(&b1)?;
            for step in 0..8 {
                h = h.mul_scalar(0.95)?.add_scalar(0.05 * step as f32)?;
            }
            let (branch_a, branch_b) = (h.add(&s0)?.relu()?, h.mul(&w2)?.add(&b1)?);
            let out1 = branch_a.add(&branch_b)?;
            Ok(vec![out1.clone(), out1.mul(&s0)?.add(&branch_b)?])
        };
        verify_plan_replay_isolation(
            2,
            (&x1, &x2),
            &|f| {
                f(&w1);
                f(&w2);
                f(&b1);
            },
            dag,
        );
    }

    // 3. Clear (zeros) + Copy (cat) + mixed buffer sizes (1024 B, 2048 B, 256 B).
    {
        let n = 256usize;
        let x1 = mk((0..n).map(|i| 1.0 + i as f32 * 0.01).collect(), &[n]);
        let x2 = mk((0..n).map(|i| -2.0 + i as f32 * 0.02).collect(), &[n]);
        verify_plan_replay_isolation(3, (&x1, &x2), &|_| {}, |x| {
            let scaled = x.mul_scalar(1000.0)?.add_scalar(777.0)?.mul_scalar(0.001)?;
            let a = Tensor::zeros_with([n], DType::F32, d)?.add(&scaled)?;
            let b = a.add_scalar(1.5)?;
            let cat2 = Tensor::cat(&[&a, &b], 0)?.mul_scalar(0.5)?.add_scalar(0.25)?;
            let s = cat2.sum_all()?;
            Ok(vec![cat2, s])
        });
    }
}

#[test]
fn liveness_aliasing_handles_pool_recycled_spans_and_protects_externals() {
    let Some((ctx, d)) = register_private_dev(17) else { return };
    let _g = no_grad();
    let mk = |v: Vec<f32>| on_dev(Tensor::from_slice(&v, [512]).unwrap(), d);

    let x1 = mk((0..512).map(|i| (i as f32 - 256.0) * 0.01).collect());
    let x2 = mk((0..512).map(|i| (256.0 - i as f32) * 0.02).collect());
    let w = mk((0..512).map(|i| 0.5 + (i % 9) as f32 * 0.1).collect());
    let (x1_bits, x2_bits, w_bits) =
        (bits(std::slice::from_ref(&x1)), bits(std::slice::from_ref(&x2)), bits(std::slice::from_ref(&w)));

    let recycled = |x: &Tensor| -> Result<Vec<Tensor>> {
        let t1 = {
            let t0 = x.add(&w)?;
            t0.mul_scalar(2.0)?
        };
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
        let out = t3.add_scalar(5.0)?;
        Ok(vec![out])
    };
    let (want1, want2, plans) =
        (bits(&recycled(&x1).unwrap()), bits(&recycled(&x2).unwrap()), ForwardPlans::new());
    assert_eq!(bits(&plans.run(&[10], &x1, &|f| f(&w), recycled).unwrap()), want1);
    ctx.trim_pool();
    let misses_before = ctx.pool_stats().misses;
    let rec_out = plans.run(&[10], &x1, &|f| f(&w), recycled).unwrap();
    let misses_during = ctx.pool_stats().misses - misses_before;
    assert_eq!(bits(&rec_out), want1);
    assert!(misses_during <= 2, "expected <= 2 misses, got {misses_during}");
    assert!(plans.refusal().is_none() && ctx.plan_internal_buffers() == 2);

    let rep1 = plans.run(&[10], &x1, &|f| f(&w), recycled).unwrap();
    assert!(plans.replays() == 1 && bits(&rep1) == want1);
    (0..4).for_each(|_| assert_eq!(bits(&plans.run(&[10], &x2, &|f| f(&w), recycled).unwrap()), want2));
    assert!(plans.replays() == 5 && bits(&rep1) == want1 && bits(&rec_out) == want1);
    assert_eq!(
        (bits(std::slice::from_ref(&x1)), bits(std::slice::from_ref(&x2)), bits(std::slice::from_ref(&w))),
        (x1_bits, x2_bits, w_bits)
    );

    // Same-op-index retake.
    {
        let same_op_retake = |x: &Tensor| -> Result<Vec<Tensor>> {
            let t0 = x.add(&w)?;
            drop(ctx.alloc(512 * 4).unwrap());
            drop(ctx.alloc(512 * 4).unwrap());
            Ok(vec![t0.mul_scalar(2.0)?])
        };
        let (ws1, ws2, p_same) =
            (bits(&same_op_retake(&x1).unwrap()), bits(&same_op_retake(&x2).unwrap()), ForwardPlans::new());
        (0..3).for_each(|_| {
            assert_eq!(bits(&p_same.run(&[12], &x1, &|f| f(&w), same_op_retake).unwrap()), ws1)
        });
        assert!(p_same.refusal().is_none() && p_same.replays() == 1);
        assert_eq!(
            (bits(&p_same.run(&[12], &x2, &|f| f(&w), same_op_retake).unwrap()), p_same.replays()),
            (ws2, 2)
        );
    }

    // Pre-recording use before first recorded take (gen_count == 0) must be refused as unlisted external.
    {
        let pre = RefCell::new(Some(mk((0..512).map(|i| 0.25 + i as f32 * 0.001).collect())));
        let p_pre = ForwardPlans::new();
        let run_pre = |x: &Tensor| -> Result<Vec<Tensor>> {
            let t0 = x.add(pre.borrow().as_ref().unwrap())?;
            *pre.borrow_mut() = None;
            Ok(vec![t0.mul_scalar(2.0)?])
        };
        let _ = p_pre.run(&[13], &x1, &|_| {}, run_pre).unwrap();
        *pre.borrow_mut() = Some(mk((0..512).map(|i| 0.25 + i as f32 * 0.001).collect()));
        ctx.trim_pool();
        let hits_before = ctx.pool_stats().hits;
        let _ = p_pre.run(&[13], &x1, &|_| {}, run_pre).unwrap();
        assert!(ctx.pool_stats().hits > hits_before && p_pre.replays() == 0);
        assert!(p_pre.refusal().is_some_and(|r| r.contains("not listed")), "{:?}", p_pre.refusal());
    }

    // Refusal check: a closure that allocates a listed external tensor during recording must be refused.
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
    assert!(
        impure.replays() == 0 && impure.refusal().is_some_and(|r| r.contains("external")),
        "{:?}",
        impure.refusal()
    );
}

#[test]
fn liveness_aliasing_bucket_adoption_and_unused_eviction() {
    let Some((ctx, d)) = register_private_dev(18) else { return };
    let _g = no_grad();
    let mk = |v: Vec<f32>| on_dev(Tensor::from_slice(&v, [512]).unwrap(), d);

    let x1 = mk((0..512).map(|i| (i as f32 - 256.0) * 0.01).collect());
    let x2 = mk((0..512).map(|i| (256.0 - i as f32) * 0.02).collect());
    let w = mk((0..512).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect());

    // 1. Cross-slot bucket adoption: slots {A0, B} and {C0, A1} adopt free A and B, leaving 0 cached bytes.
    {
        let cross_adopt = |x: &Tensor| -> Result<Vec<Tensor>> {
            let a0 = x.add(&w)?;
            let c0 = a0.mul_scalar(2.0)?;
            let b = x.mul(&w)?;
            let out0 = c0.add(&b)?;
            drop((a0, c0));
            let a1 = b.add_scalar(1.0)?;
            drop(b);
            Ok(vec![out0, a1.add_scalar(2.0)?])
        };
        let (want1, want2, plans) =
            (bits(&cross_adopt(&x1).unwrap()), bits(&cross_adopt(&x2).unwrap()), ForwardPlans::new());
        assert_eq!(bits(&plans.run(&[20], &x1, &|f| f(&w), cross_adopt).unwrap()), want1);
        ctx.trim_pool();
        let misses_before = ctx.pool_stats().misses;
        let rec_out = plans.run(&[20], &x1, &|f| f(&w), cross_adopt).unwrap();
        assert_eq!((ctx.pool_stats().misses - misses_before, ctx.pool_stats().cached_bytes), (4, 0));
        assert!(plans.refusal().is_none() && ctx.plan_internal_buffers() == 2 && bits(&rec_out) == want1);
        let (rep1, rep2) = (
            plans.run(&[20], &x1, &|f| f(&w), cross_adopt).unwrap(),
            plans.run(&[20], &x2, &|f| f(&w), cross_adopt).unwrap(),
        );
        assert!(
            plans.replays() == 2 && bits(&rep1) == want1 && bits(&rep2) == want2 && bits(&rec_out) == want1
        );
    }

    // 2. Unused allocations evicted via trim_pool() during recording must not stay pinned by Recorder::taken.
    {
        let (chunk_bytes, delta_bytes) = (4u64 << 20, RefCell::new(None::<u64>));
        let trim_unused = |x: &Tensor| -> Result<Vec<Tensor>> {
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
        assert_eq!(bits(&plans.run(&[21], &x1, &|f| f(&w), trim_unused).unwrap()), want1);
        *delta_bytes.borrow_mut() = None;
        assert_eq!(bits(&plans.run(&[21], &x1, &|f| f(&w), trim_unused).unwrap()), want1);
        assert_eq!(plans.refusal(), None);
        if let Some(delta) = *delta_bytes.borrow() {
            assert!(delta < 2 * chunk_bytes, "unused trimmed buffers stayed pinned (delta={delta})");
        }
        assert_eq!(
            (bits(&plans.run(&[21], &x2, &|f| f(&w), trim_unused).unwrap()), plans.replays()),
            (want2, 1)
        );
    }
}

#[test]
fn plan_n_way_dynamic_binds_eager_head_start_and_vram_scaled_limits() {
    // 1. VRAM-scaled plan byte limit formula across unknown/WebGPU, integrated, and discrete GPUs.
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    assert_eq!(crate::context::plan_byte_limits_for_test(0, true), (GIB, 256 * MIB));
    assert_eq!(crate::context::plan_byte_limits_for_test(0, false), (GIB, 256 * MIB));
    assert_eq!(crate::context::plan_byte_limits_for_test(16 * GIB, false), (GIB, 256 * MIB));
    assert_eq!(crate::context::plan_byte_limits_for_test(2 * GIB, true), (GIB, 256 * MIB));
    assert_eq!(crate::context::plan_byte_limits_for_test(4 * GIB, true), (GIB, 512 * MIB));
    assert_eq!(crate::context::plan_byte_limits_for_test(8 * GIB, true), (2 * GIB, GIB));
    assert_eq!(crate::context::plan_byte_limits_for_test(16 * GIB, true), (4 * GIB, GIB));
    assert_eq!(crate::context::plan_byte_limits_for_test(24 * GIB, true), (4 * GIB, GIB));

    let Some((ctx, d)) = super::alloc_private_dev() else { return };
    let _g = no_grad();
    assert_eq!(
        ctx.plan_byte_limits(),
        crate::context::plan_byte_limits_for_test(
            ctx.vram_stats().dedicated_bytes,
            ctx.summary().device_type == "DiscreteGpu",
        )
    );

    // 2. N-way (8-entry) dynamic bind cache eliminates bind-group thrashing when rotating across 6 input buffers.
    let w = on_dev(Tensor::from_slice(&[2.0f32; 4], [4]).unwrap(), d);
    let xs: Vec<Tensor> = (0..6)
        .map(|i| {
            on_dev(
                Tensor::from_slice(&[i as f32, i as f32 + 1.0, i as f32 + 2.0, i as f32 + 3.0], [4]).unwrap(),
                d,
            )
        })
        .collect();
    let call = |x: &Tensor| -> Result<Vec<Tensor>> { Ok(vec![x.mul(&w)?.add_scalar(1.0)?]) };
    let wants: Vec<Vec<f32>> = xs.iter().map(|x| call(x).unwrap()[0].to_vec::<f32>().unwrap()).collect();
    let plans = ForwardPlans::new();
    // Warm & record on xs[0], then populate dynamic bind cache across all 6 distinct input buffers.
    for _ in 0..3 {
        let _ = plans.run(&[1], &xs[0], &|f| f(&w), call).unwrap();
    }
    assert_eq!(plans.replays(), 1);
    for (x, want) in xs.iter().zip(&wants) {
        let out = plans.run(&[1], x, &|f| f(&w), call).unwrap();
        assert_eq!(&out[0].to_vec::<f32>().unwrap(), want);
    }
    ctx.sync().unwrap();
    let bg_before = ctx.work_stats().bind_groups;
    for _ in 0..3 {
        for (x, want) in xs.iter().zip(&wants) {
            let out = plans.run(&[1], x, &|f| f(&w), call).unwrap();
            assert_eq!(&out[0].to_vec::<f32>().unwrap(), want);
        }
    }
    assert_eq!(
        ctx.work_stats().bind_groups - bg_before,
        0,
        "rotating across 6 input buffers must hit 8-way dynamic bind cache with 0 recreations"
    );

    // 3. `pinned` bytes in `plan_stats()` excludes caller-owned input and freshly-allocated output buffers.
    assert_eq!(ctx.plan_stats().1, ctx.memory_usage().plan_bytes);

    // 4. `trim_pool()` clears dynamic bind caches without dropping the cached plan.
    let x0_id = crate::context::buffer_id(&crate::dense_buffer(&xs[0]).unwrap());
    assert!(ctx.plan_dynamic_bind_entries() >= 6 && ctx.plan_dynamic_bind_holds_id(x0_id));
    ctx.trim_pool();
    assert_eq!(ctx.plan_dynamic_bind_entries(), 0, "trim_pool() must empty every plan's DynamicBindCache");
    assert!(!ctx.plan_dynamic_bind_holds_id(x0_id), "trim_pool() must evict cached buffer IDs immediately");
    let bg_trim = ctx.work_stats().bind_groups;
    let r_before = plans.replays();
    let out = plans.run(&[1], &xs[0], &|f| f(&w), call).unwrap();
    assert_eq!(plans.replays(), r_before + 1);
    assert!(
        ctx.work_stats().bind_groups > bg_trim,
        "trim_pool() must clear dynamic bind cache so next replay recreates bind groups"
    );
    assert!(ctx.plan_dynamic_bind_holds_id(x0_id));
    assert_eq!(&out[0].to_vec::<f32>().unwrap(), &wants[0]);

    // 5. Eager mode's 16-dispatch head-start is preserved after default plan replay.
    ctx.sync().unwrap();
    let subs0 = ctx.work_stats().submissions;
    let mut t = xs[0].clone();
    for _ in 0..16 {
        t = t.add_scalar(1.0).unwrap();
    }
    assert_eq!(
        ctx.work_stats().submissions - subs0,
        1,
        "eager mode must still auto-submit at 16 dispatches from idle"
    );
    drop(t);

    // 6. `MAX_PLANS = 32` holds > 8 distinct shapes concurrently without LRU eviction.
    let multi = ForwardPlans::new();
    let shapes: Vec<Tensor> =
        (0..12).map(|i| on_dev(Tensor::full([1, 4, 8 + i * 2, 8], 1.0f32), d)).collect();
    let simple = |x: &Tensor| -> Result<Vec<Tensor>> { Ok(vec![x.mul_scalar(2.0)?.add_scalar(1.0)?]) };
    for _ in 0..3 {
        for x in &shapes {
            let _ = multi.run(&[100], x, &|_| {}, simple).unwrap();
        }
    }
    assert!(ctx.plan_stats().0 >= 12, "expected >= 12 plans cached, got {}", ctx.plan_stats().0);
    let r0 = multi.replays();
    for x in &shapes {
        let out = multi.run(&[100], x, &|_| {}, simple).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap()[0], 3.0);
    }
    assert_eq!(multi.replays() - r0, 12, "all 12 distinct shapes must replay without LRU thrashing");

    // 7. Automatic pool pressure trim (`soft_limit`) retires evicted buffers from `DynamicBindCache`.
    let big_n = (MIB / 4) as usize; // 1 MiB F32 tensor
    let big_w = on_dev(Tensor::full([big_n], 2.0f32), d);
    let big_x = on_dev(Tensor::full([big_n], 3.0f32), d);
    let big_call = |x: &Tensor| -> Result<Vec<Tensor>> { Ok(vec![x.mul(&big_w)?.add_scalar(1.0)?]) };
    let p_press = ForwardPlans::new();
    for _ in 0..3 {
        let out = p_press.run(&[200], &big_x, &|f| f(&big_w), big_call).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap()[0], 7.0);
    }
    assert_eq!(p_press.replays(), 1);
    ctx.sync().unwrap();
    let bg_steady = ctx.work_stats().bind_groups;
    let out_steady = p_press.run(&[200], &big_x, &|f| f(&big_w), big_call).unwrap();
    assert_eq!(out_steady[0].to_vec::<f32>().unwrap()[0], 7.0);
    assert_eq!(ctx.work_stats().bind_groups, bg_steady, "steady replay hits dynamic bind cache");
    let out_steady_id = crate::context::buffer_id(&crate::dense_buffer(&out_steady[0]).unwrap());
    assert!(ctx.plan_dynamic_bind_holds_id(out_steady_id));
    drop(out_steady); // Return 1 MiB output buffer to idle pool while still referenced by `DynamicBindCache`.

    let trims_before = ctx.vram_stats().pressure_trims;
    let soft = ctx.vram_stats().live_bytes.saturating_add(2 * MIB);
    ctx.set_vram_soft_limit(Some(soft));
    // Trigger a pool miss > 2 MiB that forces `trim_pool_for_pressure` to evict the idle 1 MiB output buffer.
    let spike = ctx.alloc(4 * MIB).unwrap();
    let after_trim = ctx.vram_stats();
    assert!(after_trim.pressure_trims > trims_before, "expected pressure trim");
    assert_eq!(after_trim.pooled_bytes, 0, "expected idle pool buffers evicted under pressure");
    assert!(
        !ctx.plan_dynamic_bind_holds_id(out_steady_id),
        "pressure trim must immediately retire evicted output buffer ID from DynamicBindCache"
    );
    drop(spike);
    ctx.set_vram_soft_limit(None);

    let bg_after_trim = ctx.work_stats().bind_groups;
    let out_after = p_press.run(&[200], &big_x, &|f| f(&big_w), big_call).unwrap();
    assert_eq!(out_after[0].to_vec::<f32>().unwrap()[0], 7.0);
    assert!(
        ctx.work_stats().bind_groups > bg_after_trim,
        "pressure-evicted output buffer must have been retired from DynamicBindCache"
    );

    // 7b. A discarded buffer on `give()` (leaving pool empty so `prepare_miss() == 0`) is still swept
    // from `DynamicBindCache` before a fresh driver allocation in `alloc_usage()`.
    let out_after_id = crate::context::buffer_id(&crate::dense_buffer(&out_after[0]).unwrap());
    assert!(ctx.plan_dynamic_bind_holds_id(out_after_id));
    ctx.trim_pool();
    let out_disc = p_press.run(&[200], &big_x, &|f| f(&big_w), big_call).unwrap();
    let disc_id = crate::context::buffer_id(&crate::dense_buffer(&out_disc[0]).unwrap());
    assert!(ctx.plan_dynamic_bind_holds_id(disc_id));
    ctx.set_vram_soft_limit(Some(1));
    drop((out_after, out_disc)); // `cache_cap() == 0`: `give()` discards `disc_id` while leaving pool empty.
    assert_eq!(ctx.vram_stats().pooled_bytes, 0);
    ctx.set_vram_soft_limit(None);
    let _fresh = ctx.alloc(2 * MIB).unwrap();
    assert!(
        !ctx.plan_dynamic_bind_holds_id(disc_id),
        "alloc_usage() must sweep pending retirements even when prepare_miss() returns 0"
    );
    drop((_fresh, p_press, big_x, big_w));

    // 8. Crossing a submission boundary inside replay with explicit `set_flush_interval(64)` does not mutate `b.limit`.
    ctx.set_flush_interval(64);
    let p_lim = ForwardPlans::new();
    let chain17 = |x: &Tensor| -> Result<Vec<Tensor>> {
        (0..16).try_fold(x.mul(&w)?, |acc, _| acc.add_scalar(1.0)).map(|t| vec![t])
    };
    for _ in 0..3 {
        let out = p_lim.run(&[300], &xs[0], &|f| f(&w), chain17).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap()[0], 16.0);
    }
    assert_eq!(p_lim.replays(), 1);
    ctx.sync().unwrap(); // resets `b.limit = 16`, `b.dispatches = 0`.
    let subs_before = ctx.work_stats().submissions;
    let _no_sync_out = p_lim.run(&[300], &xs[0], &|f| f(&w), chain17).unwrap();
    // 17 dispatches under override(64) from idle: submits #1 at dispatch 16, leaving `b.dispatches == 1` and `b.limit == 16`.
    assert_eq!(ctx.work_stats().submissions - subs_before, 1);
    let mut eager = xs[0].clone();
    for _ in 0..15 {
        eager = eager.add_scalar(1.0).unwrap();
    }
    assert_eq!(
        ctx.work_stats().submissions - subs_before,
        2,
        "replay crossing a submit boundary must leave eager `b.limit` at 16 (1 + 15 eager dispatches triggers submit #2)"
    );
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

    let shapes: Vec<Tensor> =
        (0..10).map(|i| on_dev(Tensor::full([1, 4, 16 + i * 4, 16 + i * 4], 1.0f32), d)).collect();
    let call = |x: &Tensor| -> Result<Vec<Tensor>> { Ok(vec![x.mul_scalar(2.0)?.add_scalar(1.0)?]) };

    let mut peak_bytes = 0u64;
    for x in &shapes {
        // Two sightings record the plan; third replays it.
        for _ in 0..3 {
            let out = plans.run(&[500], x, &|_| {}, call).unwrap();
            assert_eq!(out[0].to_vec::<f32>().unwrap()[0], 3.0);
        }
        let (count, bytes) = ctx.plan_stats();
        assert!(count <= 4, "per-owner cap must keep cached plans <= 4, got {count}");
        peak_bytes = peak_bytes.max(bytes);
    }
    assert_eq!(ctx.plan_stats().0, 4);

    // The 4 most recently used shapes (`shapes[6..10]`) must still replay immediately.
    let r0 = plans.replays();
    for x in &shapes[6..10] {
        let out = plans.run(&[500], x, &|_| {}, call).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap()[0], 3.0);
    }
    assert_eq!(plans.replays() - r0, 4, "the 4 hot shapes must remain cached");

    // Lowering the cap immediately evicts LRU plans and reduces pinned bytes.
    let bytes_at_4 = ctx.plan_stats().1;
    plans.set_max_plans(Some(2));
    assert_eq!(ctx.plan_stats().0, 2);
    assert!(ctx.plan_stats().1 < bytes_at_4 && peak_bytes > 0);

    // Cap 0 disables caching and drops all remaining owner plans.
    plans.set_max_plans(Some(0));
    assert_eq!(ctx.plan_stats().0, 0);
    let r1 = plans.replays();
    for _ in 0..3 {
        let out = plans.run(&[500], &shapes[9], &|_| {}, call).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap()[0], 3.0);
    }
    assert_eq!((ctx.plan_stats().0, plans.replays()), (0, r1));
}
