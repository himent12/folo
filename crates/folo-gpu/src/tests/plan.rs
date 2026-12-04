//! [`crate::ForwardPlans`] on small calls: replay isolation, nested recordings, unplannable calls, panics,
//! lost devices, dynamic bind reuse, head-start flush jump, and weight mutation invalidation.

use folo_core::{Device, Result, Tensor, no_grad};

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
