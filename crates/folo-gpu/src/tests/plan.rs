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
    let both = |f: &mut dyn FnMut(&Tensor)| fx.list(f);
    let only_w = |f: &mut dyn FnMut(&Tensor)| f(&fx.w);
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
fn plan_replay_jumps_head_start_to_128_and_detects_mutations() {
    let Some((ctx, d)) = register_private_dev(13) else { return };
    let _g = no_grad();
    let mk = |s: &[f32]| on_dev(Tensor::from_slice(s, [4]).unwrap(), d);
    let (x, w, w2, plans) = (mk(&[1.0, 2.0, 3.0, 4.0]), mk(&[1.0; 4]), mk(&[2.0; 4]), ForwardPlans::new());
    let chain = |x: &Tensor, weight: &Tensor| -> Result<Vec<Tensor>> {
        (0..89).try_fold(x.mul(weight)?, |t, _| t.add_scalar(1.0)).map(|t| vec![t])
    };
    let run_w = |key: &[u64], wt: &Tensor| vals(&plans.run(key, &x, &|f| f(wt), |x| chain(x, wt)).unwrap());
    (0..3).for_each(|_| assert_eq!(run_w(&[1], &w), [90.0, 91.0, 92.0, 93.0]));
    assert_eq!(plans.replays(), 1);
    for (interval, expect_subs) in [(None, 2u64), (Some(64), 3)] {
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

    let call3 = |xs: &[&Tensor]| -> Result<Vec<Tensor>> {
        let y = xs[0].mul(&w)?.add(xs[1])?.mul(xs[2])?.gelu()?;
        Ok(vec![y])
    };
    let want = |x0: &Tensor, x1: &Tensor, x2: &Tensor| {
        x0.mul(&w).unwrap().add(x1).unwrap().mul(x2).unwrap().gelu().unwrap().to_vec::<f32>().unwrap()
    };

    let expected = want(&a, &b, &c);
    let held: Vec<_> =
        (0..4).map(|_| plans.run_many(&[7], &[&a, &b, &c], &|f| f(&w), call3).unwrap()).collect();
    assert_eq!(plans.replays(), 2);
    assert!(held.iter().all(|o| vals(o) == expected));

    // Dynamic replay with new values for all 3 inputs.
    let (a2, b2, c2) =
        (mk(&[-2.0, 0.5, 1.0, -1.0], &[4]), mk(&[1.0, -1.0, 2.0, 0.5], &[4]), mk(&[0.5], &[1]));
    let out2 = plans.run_many(&[7], &[&a2, &b2, &c2], &|f| f(&w), call3).unwrap();
    assert_eq!(plans.replays(), 3);
    assert_eq!(vals(&out2), want(&a2, &b2, &c2));
    // Previously returned buffers remain isolated.
    assert!(held.iter().all(|o| vals(o) == expected));

    // Dynamic bind reuse when re-running with same input buffers (warm one replay after switching back from a2/b2/c2).
    assert_eq!(vals(&plans.run_many(&[7], &[&a, &b, &c], &|f| f(&w), call3).unwrap()), expected);
    ctx.sync().unwrap();
    let before = ctx.work_stats().bind_groups;
    (0..4).for_each(|_| {
        assert_eq!(vals(&plans.run_many(&[7], &[&a, &b, &c], &|f| f(&w), call3).unwrap()), expected)
    });
    assert_eq!(ctx.work_stats().bind_groups - before, 0);

    // Distinct rank splits ([2, 3], [4] vs [2], [3, 4]) must not collide on signature.
    let p_sig = ForwardPlans::new();
    let (x23, x4) = (mk(&[1.0; 6], &[2, 3]), mk(&[2.0; 4], &[4]));
    let (x2, x34) = (mk(&[3.0; 2], &[2]), mk(&[4.0; 12], &[3, 4]));
    let sum2 = |xs: &[&Tensor]| -> Result<Vec<Tensor>> { Ok(vec![xs[0].sum_all()?.add(&xs[1].sum_all()?)?]) };
    (0..3)
        .for_each(|_| assert_eq!(vals(&p_sig.run_many(&[1], &[&x23, &x4], &|_| {}, sum2).unwrap()), [14.0]));
    assert_eq!(p_sig.replays(), 1);
    assert_eq!(vals(&p_sig.run_many(&[1], &[&x2, &x34], &|_| {}, sum2).unwrap()), [54.0]);
    assert_eq!(p_sig.replays(), 1);

    // Aliased inputs bypass planning both before and after warming a distinct-input plan, so a closure
    // that branches on `same_storage` never replays the distinct-input plan on `[&a, &a]`.
    let p_alias = ForwardPlans::new();
    let branch_alias = |xs: &[&Tensor]| -> Result<Vec<Tensor>> {
        if xs[0].same_storage(xs[1]) {
            Ok(vec![xs[0].mul_scalar(10.0)?])
        } else {
            Ok(vec![xs[0].add(xs[1])?])
        }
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

    // Input overlapping a listed external must be refused during recording so subsequent substitution
    // with distinct inputs computes `a + b + w` (not `a + 2 * b`).
    let p_ext = ForwardPlans::new();
    let add_with_w = |xs: &[&Tensor]| -> Result<Vec<Tensor>> { Ok(vec![xs[0].add(xs[1])?.add(&w)?]) };
    let want_aw = a.add(&w).unwrap().add(&w).unwrap().to_vec::<f32>().unwrap();
    let want_ab = a.add(&b).unwrap().add(&w).unwrap().to_vec::<f32>().unwrap();
    (0..3).for_each(|_| {
        assert_eq!(vals(&p_ext.run_many(&[0], &[&a, &w], &|f| f(&w), add_with_w).unwrap()), want_aw)
    });
    assert_eq!(p_ext.replays(), 0);
    assert!(p_ext.refusal().is_some_and(|r| r.contains("external")), "{:?}", p_ext.refusal());
    assert_eq!(vals(&p_ext.run_many(&[0], &[&a, &b], &|f| f(&w), add_with_w).unwrap()), want_ab);
    assert_eq!(p_ext.replays(), 0);

    // Warm distinct-input plan must also bypass replay when later called with an input aliasing a listed external.
    let p_warm_ext = ForwardPlans::new();
    let branch_ext = |xs: &[&Tensor]| -> Result<Vec<Tensor>> {
        if xs[1].same_storage(&w) {
            Ok(vec![xs[0].mul_scalar(100.0)?])
        } else {
            Ok(vec![xs[0].add(xs[1])?.add(&w)?])
        }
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
    assert_eq!(plans.replays(), before);
    assert_eq!(vals(&out_mut), want(&a, &b, &c));
}

fn bits(ts: &[Tensor]) -> Vec<Vec<u32>> {
    ts.iter().map(|t| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()).collect()
}

#[test]
fn liveness_aliasing_reuses_non_overlapping_internal_buffers_bit_identically() {
    let Some((ctx, d)) = register_private_dev(16) else { return };
    let _g = no_grad();
    let mk = |v: Vec<f32>, shape: &[usize]| on_dev(Tensor::from_slice(&v, shape).unwrap(), d);

    // 1. Deep sequential chain: 20 stages x 3 ops = 61 dispatches over 64 KiB intermediates.
    // Keep every intermediate alive until the closure returns so the pool cannot recycle them during
    // recording; static liveness aliasing must still collapse ~60 distinct buffers into exactly 2 slots.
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
        let want1 = bits(&chain(&x1).unwrap());
        let want2 = bits(&chain(&x2).unwrap());
        let plans = ForwardPlans::new();
        // Sighting 1 warms second_sighting; trim before sighting 2 so misses prove distinct buffers.
        let out0 = plans.run(&[1], &x1, &|f| f(&w), chain).unwrap();
        assert_eq!(bits(&out0), want1);
        ctx.trim_pool();
        let misses_before = ctx.pool_stats().misses;
        let rec_out = plans.run(&[1], &x1, &|f| f(&w), chain).unwrap();
        let misses_during = ctx.pool_stats().misses - misses_before;
        assert!(
            misses_during >= 50,
            "expected recording to allocate >= 50 distinct buffers while intermediates stayed live, got {misses_during}"
        );
        assert_eq!(bits(&rec_out), want1);
        let held: Vec<_> = (0..2).map(|_| plans.run(&[1], &x1, &|f| f(&w), chain).unwrap()).collect();
        assert_eq!(plans.replays(), 2);
        assert!(held.iter().all(|o| bits(o) == want1));
        assert_eq!(
            ctx.plan_internal_buffers(),
            2,
            "expected exactly 2 aliased internal slots for sequential chain, got {}",
            ctx.plan_internal_buffers()
        );
        let buf_bytes = (n * 4) as u64;
        assert!(
            ctx.memory_usage().plan_bytes < 4 * buf_bytes,
            "aliased plan_bytes ({}) should stay well below un-aliased chain ({})",
            ctx.memory_usage().plan_bytes,
            60 * buf_bytes
        );

        let out2 = plans.run(&[1], &x2, &|f| f(&w), chain).unwrap();
        assert_eq!(plans.replays(), 3);
        assert_eq!(bits(&out2), want2);
        assert!(held.iter().all(|o| bits(o) == want1));
        assert_eq!(bits(&rec_out), want1);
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
            let s0 = x.mul(&w1)?; // long-lived residual across 8 same-sized ops
            let mut h = s0.add(&b1)?;
            for step in 0..8 {
                h = h.mul_scalar(0.95)?.add_scalar(0.05 * step as f32)?;
            }
            let branch_a = h.add(&s0)?.relu()?;
            let branch_b = h.mul(&w2)?.add(&b1)?;
            let out1 = branch_a.add(&branch_b)?;
            let out2 = out1.mul(&s0)?.add(&branch_b)?;
            Ok(vec![out1, out2])
        };
        let list = |f: &mut dyn FnMut(&Tensor)| {
            f(&w1);
            f(&w2);
            f(&b1);
        };
        let want1 = bits(&dag(&x1).unwrap());
        let want2 = bits(&dag(&x2).unwrap());
        let plans = ForwardPlans::new();
        let held1 = (0..4).map(|_| plans.run(&[2], &x1, &list, dag).unwrap()).collect::<Vec<_>>();
        assert_eq!(plans.replays(), 2);
        assert!(held1.iter().all(|o| bits(o) == want1));
        let out2 = plans.run(&[2], &x2, &list, dag).unwrap();
        assert_eq!(plans.replays(), 3);
        assert_eq!(bits(&out2), want2);
        assert!(held1.iter().all(|o| bits(o) == want1));
    }

    // 3. Clear (zeros) + Copy (cat) + mixed buffer sizes (1024 B, 2048 B, 256 B).
    {
        let n = 256usize; // 1024 bytes
        let x1 = mk((0..n).map(|i| 1.0 + i as f32 * 0.01).collect(), &[n]);
        let x2 = mk((0..n).map(|i| -2.0 + i as f32 * 0.02).collect(), &[n]);
        let mixed = |x: &Tensor| -> Result<Vec<Tensor>> {
            // Dirty a 1024 B internal buffer with large non-zero values, then let it die before `zeros`.
            let scaled = {
                let dirty = x.mul_scalar(1000.0)?.add_scalar(777.0)?;
                dirty.mul_scalar(0.001)?
            };
            // `zeros_with` encodes `Step::Clear` on a 1024 B internal buffer that can alias the dead dirty slot.
            let z = Tensor::zeros_with([n], DType::F32, d)?;
            let a = z.add(&scaled)?;
            let b = a.add_scalar(1.5)?;
            // `cat` encodes `Step::Copy` into a 2048 B internal buffer (distinct size bucket from 1024 B).
            let cat = Tensor::cat(&[&a, &b], 0)?;
            let cat2 = cat.mul_scalar(0.5)?.add_scalar(0.25)?;
            // Reduction into a 256 B size-class buffer (distinct size bucket again).
            let s = cat2.sum_all()?;
            Ok(vec![cat2, s])
        };
        let want1 = bits(&mixed(&x1).unwrap());
        let want2 = bits(&mixed(&x2).unwrap());
        let plans = ForwardPlans::new();
        let held: Vec<_> = (0..4).map(|_| plans.run(&[3], &x1, &|_| {}, mixed).unwrap()).collect();
        assert_eq!(plans.replays(), 2);
        assert!(held.iter().all(|o| bits(o) == want1));
        let out2 = plans.run(&[3], &x2, &|_| {}, mixed).unwrap();
        assert_eq!(plans.replays(), 3);
        assert_eq!(bits(&out2), want2);
        assert!(held.iter().all(|o| bits(o) == want1));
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
    let x1_bits = bits(std::slice::from_ref(&x1));
    let x2_bits = bits(std::slice::from_ref(&x2));
    let w_bits = bits(std::slice::from_ref(&w));

    // Force pool reuse across non-adjacent spans AND into the returned output buffer during recording.
    // Dropping each predecessor immediately after its consumer runs makes BufferPool recycle the same
    // two 2 KiB buffers across 5 allocations (including the final returned output).
    let recycled = |x: &Tensor| -> Result<Vec<Tensor>> {
        let t1 = {
            let t0 = x.add(&w)?; // alloc 1 -> B0
            t0.mul_scalar(2.0)? // alloc 2 -> B1; t0 drops -> B0 returns to pool
        };
        let t2 = {
            let tmp = t1.add_scalar(3.0)?; // alloc 3 -> reuses B0; t1 drops -> B1 returns to pool
            drop(t1);
            tmp
        };
        let t3 = {
            let tmp = t2.mul(&w)?; // alloc 4 -> reuses B1; t2 drops -> B0 returns to pool
            drop(t2);
            tmp
        };
        let out = t3.add_scalar(5.0)?; // alloc 5 -> reuses B0 as outputs[0]
        Ok(vec![out])
    };
    let want1 = bits(&recycled(&x1).unwrap());
    let want2 = bits(&recycled(&x2).unwrap());

    let plans = ForwardPlans::new();
    // Sighting 1 (warms second_sighting without recording).
    assert_eq!(bits(&plans.run(&[10], &x1, &|f| f(&w), recycled).unwrap()), want1);
    // Trim the pool right before sighting 2 (the recording pass) so pool misses prove B0/B1 reuse.
    ctx.trim_pool();
    let misses_before = ctx.pool_stats().misses;
    let rec_out = plans.run(&[10], &x1, &|f| f(&w), recycled).unwrap();
    let misses_during = ctx.pool_stats().misses - misses_before;
    assert_eq!(bits(&rec_out), want1);
    assert!(
        misses_during <= 2,
        "expected <= 2 pool misses across 5 sequential allocations (proving pool reuse into output), got {misses_during}"
    );
    assert_eq!(plans.refusal(), None);
    // Earlier generations of B0 (t0=[0,1], t2=[2,3]) must stay internal alongside B1 (t1=[1,2], t3=[3,4]),
    // yielding exactly 2 internal slots. If generation splitting failed and mapped all B0 uses to
    // Buf::Output(0), only the disjoint B1 spans would remain internal (1 slot instead of 2).
    assert_eq!(
        ctx.plan_internal_buffers(),
        2,
        "expected exactly 2 internal slots (proving earlier B0 generations stayed distinct from Output(0)), got {}",
        ctx.plan_internal_buffers()
    );

    // Replay on x1, hold the result, then replay on x2: earlier internal generations of B0 must NOT
    // alias onto Buf::Output(0) or clobber held results.
    let rep1 = plans.run(&[10], &x1, &|f| f(&w), recycled).unwrap();
    assert_eq!(plans.replays(), 1);
    assert_eq!(bits(&rep1), want1);
    for _ in 0..4 {
        let rep2 = plans.run(&[10], &x2, &|f| f(&w), recycled).unwrap();
        assert_eq!(bits(&rep2), want2);
    }
    assert_eq!(plans.replays(), 5);
    assert_eq!(bits(&rep1), want1);
    assert_eq!(bits(&rec_out), want1);

    // Inputs and external weights (same size and usage as intermediates) are never corrupted.
    assert_eq!(bits(std::slice::from_ref(&x1)), x1_bits);
    assert_eq!(bits(std::slice::from_ref(&x2)), x2_bits);
    assert_eq!(bits(std::slice::from_ref(&w)), w_bits);

    // Same-op-index retake: returning and retaking the same buffer twice at one op_idx before using it
    // must still record cleanly and replay bit-identically.
    {
        let same_op_retake = |x: &Tensor| -> Result<Vec<Tensor>> {
            let t0 = x.add(&w)?;
            drop(ctx.alloc(512 * 4).unwrap());
            drop(ctx.alloc(512 * 4).unwrap());
            let out = t0.mul_scalar(2.0)?;
            Ok(vec![out])
        };
        let want_s1 = bits(&same_op_retake(&x1).unwrap());
        let want_s2 = bits(&same_op_retake(&x2).unwrap());
        let p_same = ForwardPlans::new();
        for _ in 0..3 {
            assert_eq!(bits(&p_same.run(&[12], &x1, &|f| f(&w), same_op_retake).unwrap()), want_s1);
        }
        assert_eq!(p_same.refusal(), None);
        assert_eq!(p_same.replays(), 1);
        assert_eq!(bits(&p_same.run(&[12], &x2, &|f| f(&w), same_op_retake).unwrap()), want_s2);
        assert_eq!(p_same.replays(), 2);
    }

    // Pre-recording use before first recorded take (gen_count == 0): read an unlisted pre-recording tensor
    // at op 0, drop it so it returns to the pool, then recycle that exact buffer handle at op 1.
    // The plan must be refused as reading an unlisted external rather than attributing op 0 to op 1's take.
    {
        let pre = RefCell::new(Some(mk((0..512).map(|i| 0.25 + i as f32 * 0.001).collect())));
        let p_pre = ForwardPlans::new();
        let run_pre = |x: &Tensor| -> Result<Vec<Tensor>> {
            let t0 = x.add(pre.borrow().as_ref().unwrap())?;
            *pre.borrow_mut() = None; // returns pre's buffer to the pool
            let out = t0.mul_scalar(2.0)?; // recycles pre's exact buffer handle at op 1
            Ok(vec![out])
        };
        // Sighting 1 (warms second_sighting).
        let _ = p_pre.run(&[13], &x1, &|_| {}, run_pre).unwrap();
        // Sighting 2 (recording): recreate pre, trim pool so op 1 must hit pre's just-dropped buffer.
        *pre.borrow_mut() = Some(mk((0..512).map(|i| 0.25 + i as f32 * 0.001).collect()));
        ctx.trim_pool();
        let hits_before = ctx.pool_stats().hits;
        let _ = p_pre.run(&[13], &x1, &|_| {}, run_pre).unwrap();
        assert!(
            ctx.pool_stats().hits > hits_before,
            "expected op 1 to recycle pre-recording buffer from the pool"
        );
        assert_eq!(p_pre.replays(), 0);
        assert!(p_pre.refusal().is_some_and(|r| r.contains("not listed")), "{:?}", p_pre.refusal());
    }

    // Refusal check: a closure that allocates a listed external tensor during recording must be refused.
    let state = RefCell::new(w.clone());
    let impure_plans = ForwardPlans::new();
    for _ in 0..3 {
        let out = impure_plans
            .run(&[11], &x1, &|f| f(&state.borrow()), |x| -> Result<Vec<Tensor>> {
                let fresh = x.add_scalar(1.0)?;
                *state.borrow_mut() = fresh.clone();
                Ok(vec![fresh.mul_scalar(2.0)?])
            })
            .unwrap();
        assert_eq!(bits(&out), bits(&[x1.add_scalar(1.0).unwrap().mul_scalar(2.0).unwrap()]));
    }
    assert_eq!(impure_plans.replays(), 0);
    assert!(impure_plans.refusal().is_some_and(|r| r.contains("external")), "{:?}", impure_plans.refusal());
}

#[test]
fn liveness_aliasing_bucket_adoption_and_unused_eviction() {
    let Some((ctx, d)) = register_private_dev(18) else { return };
    let _g = no_grad();
    let mk = |v: Vec<f32>| on_dev(Tensor::from_slice(&v, [512]).unwrap(), d);

    let x1 = mk((0..512).map(|i| (i as f32 - 256.0) * 0.01).collect());
    let x2 = mk((0..512).map(|i| (256.0 - i as f32) * 0.02).collect());
    let w = mk((0..512).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect());

    // 1. Cross-slot bucket adoption: A0=[0,1], C0=[1,3], B=[2,4], A1=[4,5], with C held as outputs[1].
    // Slots are {A0, B} and {C0, A1}. Slot 0 adopts A; Slot 1 skips held C and adopted A, then falls
    // back to the bucket and adopts free B instead of allocating a new buffer.
    {
        let cross_adopt = |x: &Tensor| -> Result<Vec<Tensor>> {
            let a0 = x.add(&w)?; // alloc A (#0), [0,1]
            let c0 = a0.mul_scalar(2.0)?; // alloc C (#1), [1,3]
            let b = x.mul(&w)?; // alloc B (#2), [2,4]
            let out0 = c0.add(&b)?; // alloc D (#3), outputs[0]
            drop(a0);
            drop(c0);
            let a1 = b.add_scalar(1.0)?; // pops A (#0), [4,5]
            drop(b);
            let out1 = a1.add_scalar(2.0)?; // pops C (#1), outputs[1]
            Ok(vec![out0, out1])
        };
        let want1 = bits(&cross_adopt(&x1).unwrap());
        let want2 = bits(&cross_adopt(&x2).unwrap());
        let plans = ForwardPlans::new();
        assert_eq!(bits(&plans.run(&[20], &x1, &|f| f(&w), cross_adopt).unwrap()), want1);
        ctx.trim_pool();
        let misses_before = ctx.pool_stats().misses;
        let rec_out = plans.run(&[20], &x1, &|f| f(&w), cross_adopt).unwrap();
        let misses_during = ctx.pool_stats().misses - misses_before;
        let cached_after = ctx.pool_stats().cached_bytes;
        assert_eq!(misses_during, 4);
        assert_eq!(plans.refusal(), None);
        assert_eq!(ctx.plan_internal_buffers(), 2);
        // Both free buffers (A and B) were adopted into the 2 slots; none left idle in the pool.
        assert_eq!(cached_after, 0);
        assert_eq!(bits(&rec_out), want1);
        let rep1 = plans.run(&[20], &x1, &|f| f(&w), cross_adopt).unwrap();
        let rep2 = plans.run(&[20], &x2, &|f| f(&w), cross_adopt).unwrap();
        assert_eq!(plans.replays(), 2);
        assert_eq!(bits(&rep1), want1);
        assert_eq!(bits(&rep2), want2);
        assert_eq!(bits(&rec_out), want1);
    }

    // 2. Unused allocations evicted via trim_pool() during recording must not stay pinned by Recorder::taken.
    {
        let chunk_bytes = 4u64 << 20;
        let delta_bytes = RefCell::new(None::<u64>);
        let trim_unused = |x: &Tensor| -> Result<Vec<Tensor>> {
            ctx.trim_pool();
            let before = ctx.device_memory().map(|(alloc, _)| alloc);
            for _ in 0..8 {
                drop(ctx.alloc(chunk_bytes).unwrap());
                ctx.trim_pool();
            }
            let after = ctx.device_memory().map(|(alloc, _)| alloc);
            if let (Some(b), Some(a)) = (before, after) {
                *delta_bytes.borrow_mut() = Some(a.saturating_sub(b));
            }
            assert_eq!(ctx.pool_stats().cached_bytes, 0);
            Ok(vec![x.add(&w)?.relu()?])
        };
        let want1 = bits(&[x1.add(&w).unwrap().relu().unwrap()]);
        let want2 = bits(&[x2.add(&w).unwrap().relu().unwrap()]);
        let plans = ForwardPlans::new();
        assert_eq!(bits(&plans.run(&[21], &x1, &|f| f(&w), trim_unused).unwrap()), want1);
        *delta_bytes.borrow_mut() = None;
        assert_eq!(bits(&plans.run(&[21], &x1, &|f| f(&w), trim_unused).unwrap()), want1);
        assert_eq!(plans.refusal(), None);
        if let Some(delta) = *delta_bytes.borrow() {
            assert!(
                delta < 2 * chunk_bytes,
                "unused trimmed buffers stayed pinned during recording (device delta = {delta} bytes)"
            );
        }
        assert_eq!(bits(&plans.run(&[21], &x2, &|f| f(&w), trim_unused).unwrap()), want2);
        assert_eq!(plans.replays(), 1);
    }
}
