//! Exact analytical, numerical, contract-serde, and determinism tests for:
//! - [`DecayKind::Polynomial`] and [`DecayKind::OneCycle`] (Smith & Topin 2019), and
//! - Adaptive Gradient Clipping (`clip_grad_agc`).

use folo_core::{Tensor, rng::Rng};
use folo_nn::optim::{
    AGC_DEFAULT_CLIP_FACTOR, AGC_DEFAULT_EPS, GradAccumulator, Optimizer, ParamGroup, Sgd, StandardGroups,
};
use folo_nn::{
    Conv2d, Conv2dConfig, DEFAULT_ONE_CYCLE_DIV_FACTOR, DEFAULT_ONE_CYCLE_PCT_START, DecayKind, Forward,
    LrSchedule, Module, SchedContract,
};

fn sched(kind: DecayKind, epochs: u64, lrf: f64, warmup_mom: f64) -> LrSchedule {
    LrSchedule::with_warmup_iters(kind, epochs, 1, lrf, 0, 0.0, warmup_mom).unwrap()
}

fn assert_contract_round_trip(s: &LrSchedule, needles: &[&str]) {
    let json = serde_json::to_string(s.contract()).unwrap();
    for needle in needles {
        assert!(json.contains(needle), "missing {needle} in {json}");
    }
    assert_eq!(LrSchedule::from_contract(serde_json::from_str::<SchedContract>(&json).unwrap()).unwrap(), *s);
}

#[test]
fn polynomial_schedule_identities_monotonicity_and_serde() {
    let lrf = 0.01;
    let lin = LrSchedule::new(DecayKind::Linear, 10, 13, lrf, 2.0, 0.1, 0.8).unwrap();
    let poly1 = LrSchedule::new(DecayKind::Polynomial, 10, 13, lrf, 2.0, 0.1, 0.8).unwrap();
    let group = ParamGroup::new("decay", vec![("w".into(), Tensor::zeros([1]))]).lr(0.01).momentum(0.9);
    for t in 0..=130 {
        assert!((poly1.lf(t) - lin.lf(t)).abs() < 1e-15, "poly(p=1) vs linear at t={t}");
        assert!((poly1.lr_at(t, &group) - lin.lr_at(t, &group)).abs() < 1e-15);
    }

    for p in [0.5f64, 2.0, 3.5] {
        let s = sched(DecayKind::Polynomial, 101, lrf, 0.8).with_poly_power(p).unwrap();
        assert_eq!(s.lf(0), 1.0);
        assert!((s.lf(50) - (lrf + (1.0 - lrf) * 0.5f64.powf(p))).abs() < 1e-15, "p={p} midpoint");
        assert!((s.lf(100) - lrf).abs() < 1e-15 && s.lf(101) == lrf, "p={p} end");
        let mut prev = s.lf(0);
        for t in 1..=101 {
            let cur = s.lf(t);
            assert!(cur <= prev + 1e-15, "p={p} non-monotonic at t={t}");
            prev = cur;
        }
    }

    let s_lo = sched(DecayKind::Polynomial, 101, lrf, 0.8).with_poly_power(0.5).unwrap();
    let s_hi = sched(DecayKind::Polynomial, 101, lrf, 0.8).with_poly_power(2.0).unwrap();
    assert!(s_hi.lf(50) < 0.505 && s_lo.lf(50) > 0.505);

    assert_eq!(sched(DecayKind::Polynomial, 1, lrf, 0.8).with_poly_power(2.0).unwrap().lf(0), 1.0);
    let two = sched(DecayKind::Polynomial, 2, lrf, 0.8).with_poly_power(2.0).unwrap();
    assert_eq!((two.lf(0), two.lf(1)), (1.0, lrf));
    for extreme_lrf in [0.0f64, 1.0, 2.0, 1e17, f64::MAX] {
        let ex = sched(DecayKind::Polynomial, 10, extreme_lrf, 0.8).with_poly_power(2.0).unwrap();
        assert_eq!((ex.lf(0), ex.lf(9)), (1.0, extreme_lrf), "lrf={extreme_lrf}");
    }

    assert_contract_round_trip(&s_hi, &[r#""type":"polynomial""#, r#""poly_power":2.0"#]);
    let lin_json = serde_json::to_string(lin.contract()).unwrap();
    assert!(!lin_json.contains("poly_power") && !lin_json.contains("one_cycle"));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(poly1.clone().with_poly_power(bad).is_err());
    }
    assert!(lin.with_poly_power(2.0).is_err());
}

#[test]
fn one_cycle_schedule_phases_inverse_momentum_and_serde() {
    let lrf = 1e-4;
    let s = sched(DecayKind::OneCycle, 101, lrf, 0.85);
    let group = ParamGroup::new("decay", vec![("w".into(), Tensor::zeros([1]))]).lr(0.1).momentum(0.95);
    let init_f = 1.0 / DEFAULT_ONE_CYCLE_DIV_FACTOR;

    assert!((s.lf(0) - init_f).abs() < 1e-15 && (s.lf(30) - 1.0).abs() < 1e-15);
    assert!((s.lf(100) - lrf).abs() < 1e-15 && s.lf(101) == s.lf(100));
    assert!((1..=30).all(|t| s.lf(t) > s.lf(t - 1)));
    assert!((31..=100).all(|t| s.lf(t) < s.lf(t - 1)));
    assert!((s.lf(15) - 0.5 * (init_f + 1.0)).abs() < 1e-14 && (s.lf(65) - 0.5 * (1.0 + lrf)).abs() < 1e-14);

    for (t, want, tol) in
        [(0, 0.95, 1e-15), (15, 0.90, 1e-14), (30, 0.85, 1e-15), (65, 0.90, 1e-14), (100, 0.95, 1e-15)]
    {
        assert!((s.momentum_at(t, &group) - want).abs() < tol, "t={t}");
    }
    assert_eq!(s.momentum_at(101, &group), s.momentum_at(100, &group));

    let custom = s.clone().with_one_cycle(0.25, 10.0).unwrap();
    assert!(
        (custom.lf(0) - 0.1).abs() < 1e-15
            && (custom.lf(25) - 1.0).abs() < 1e-15
            && (custom.lf(100) - lrf).abs() < 1e-15
    );
    assert_contract_round_trip(
        &custom,
        &[r#""type":"one_cycle""#, r#""one_cycle_pct_start":0.25"#, r#""one_cycle_div_factor":10.0"#],
    );

    let one = sched(DecayKind::OneCycle, 1, lrf, 0.85);
    assert_eq!((one.lf(0), one.momentum_at(0, &group)), (1.0, 0.95));
    let two = sched(DecayKind::OneCycle, 2, lrf, 0.85);
    assert!((two.lf(0) - init_f).abs() < 1e-15 && (two.lf(1) - lrf).abs() < 1e-15);

    assert!(LrSchedule::with_warmup_iters(DecayKind::OneCycle, 100, 1, lrf, 10, 0.0, 0.85).is_err());
    assert!(LrSchedule::new(DecayKind::OneCycle, 10, 10, lrf, 1.0, 0.0, 0.85).is_err());
    assert!(LrSchedule::with_warmup_iters(DecayKind::OneCycle, 100, 1, -0.01, 0, 0.0, 0.85).is_err());
    assert!(LrSchedule::with_warmup_iters(DecayKind::OneCycle, 100, 1, 1.5, 0, 0.0, 0.85).is_err());
    for (pct, div) in [
        (0.0, 10.0),
        (1.0, 10.0),
        (f64::NAN, 10.0),
        (DEFAULT_ONE_CYCLE_PCT_START, 0.5),
        (DEFAULT_ONE_CYCLE_PCT_START, f64::INFINITY),
    ] {
        assert!(s.clone().with_one_cycle(pct, div).is_err());
    }
    assert!(s.with_poly_power(2.0).is_err());
    assert!(
        LrSchedule::new(DecayKind::Cosine, 10, 5, 0.01, 0.0, 0.0, 0.8)
            .unwrap()
            .with_one_cycle(0.3, 25.0)
            .is_err()
    );
}

#[test]
fn agc_and_one_cycle_training_loop_determinism() {
    let run_once = || -> Vec<f32> {
        let mut rng = Rng::seed(2026);
        let conv = Conv2d::new(Conv2dConfig::new(3, 6, 3).padding(1), &mut rng);
        let mut opt = Sgd::new(StandardGroups::from_module(&conv).into_groups(0.05, 0.95, 1e-4)).unwrap();
        let mut sched = sched(DecayKind::OneCycle, 6, 1e-3, 0.85);
        let mut acc = GradAccumulator::new(&conv.parameters());

        for _ in 0..6 {
            let x = Tensor::rand_uniform([2, 3, 8, 8], -1.0, 1.0, &mut rng);
            let loss = conv.forward(&x).unwrap().square().unwrap().mean_all().unwrap();
            acc.add(&loss.backward().unwrap()).unwrap();
            sched.apply(&mut opt);
            let stats = acc.clip_grad_agc(AGC_DEFAULT_CLIP_FACTOR, AGC_DEFAULT_EPS, true).unwrap();
            assert!(stats.total_units == 6 && stats.max_ratio.is_finite());
            opt.step(&acc).unwrap();
            sched.advance();
            acc.zero();
        }
        conv.weight.to_vec::<f32>().unwrap()
    };

    let (a, b) = (run_once(), run_once());
    assert_eq!(a, b, "AGC + OneCycle training loop must be bitwise deterministic");
    assert!(a.iter().all(|v| v.is_finite()));
}
