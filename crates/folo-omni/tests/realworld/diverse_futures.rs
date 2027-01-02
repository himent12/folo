//! Integration tests for variance-reduced diverse multi-future flow sampling
//! (`folo_omni::engine::diverse_rollout`).

use crate::common::{prelude::*, *};

fn noise_on(
    [k, c, h, w]: [usize; 4],
    strat: DiverseNoiseStrategy,
    seed: u64,
    dev: Device,
    dt: DType,
) -> Tensor {
    sample_diverse_noise(k, c, h, w, strat, &mut Rng::seed(seed), dev, dt).unwrap()
}

fn df_cfg(k: usize, h: usize, strategy: DiverseNoiseStrategy, seed: u64) -> DiverseFutureConfig {
    DiverseFutureConfig::default().with_num_futures(k).with_horizon(h).with_strategy(strategy).with_seed(seed)
}

fn row_norm(vals: &[f32], row: usize, d: usize) -> f64 {
    vals[row * d..(row + 1) * d].iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt()
}

fn row_cosine(vals: &[f32], i: usize, j: usize, d: usize) -> f64 {
    vals[i * d..(i + 1) * d]
        .iter()
        .zip(&vals[j * d..(j + 1) * d])
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum::<f64>()
        / (row_norm(vals, i, d) * row_norm(vals, j, d))
}

#[test]
fn diverse_noise_invariants_and_variance_reduction_proof() {
    // 1. Antithetic, Orthogonal, and AntitheticOrthogonal exact invariants (including odd K and D < K blocks).
    let (c, h, w, d) = (3, 4, 4, 48);
    let ant =
        to_cpu_f32(&noise_on([8, c, h, w], DiverseNoiseStrategy::Antithetic, 101, Device::Cpu, DType::F32));
    for p in 0..4 {
        for j in 0..d {
            assert_eq!(ant[(2 * p + 1) * d + j], -ant[(2 * p) * d + j]);
        }
    }
    let ind =
        to_cpu_f32(&noise_on([8, 2, 4, 4], DiverseNoiseStrategy::Independent, 404, Device::Cpu, DType::F32));
    let ort =
        to_cpu_f32(&noise_on([8, 2, 4, 4], DiverseNoiseStrategy::Orthogonal, 404, Device::Cpu, DType::F32));
    for i in 0..8 {
        assert!((row_norm(&ort, i, 32) - row_norm(&ind, i, 32)).abs() < 1e-4);
        for j in (i + 1)..8 {
            assert!(row_cosine(&ort, i, j, 32).abs() < 1e-5);
        }
    }
    let ao = to_cpu_f32(&noise_on(
        [5, c, h, w],
        DiverseNoiseStrategy::AntitheticOrthogonal,
        808,
        Device::Cpu,
        DType::F32,
    ));
    for i in 0..5 {
        for j in (i + 1)..5 {
            let cos = row_cosine(&ao, i, j, d);
            assert!(if i / 2 == j / 2 && j < 4 { (cos + 1.0).abs() < 1e-5 } else { cos.abs() < 1e-5 });
        }
    }
    assert_all_finite(
        &noise_on([4, 1, 1, 1], DiverseNoiseStrategy::Orthogonal, 606, Device::Cpu, DType::F32),
        "D=1",
    );
    assert_all_finite(
        &noise_on([4, 3, 4, 4], DiverseNoiseStrategy::AntitheticOrthogonal, 1811, Device::Cpu, DType::F16),
        "F16",
    );

    // 2. Monte-Carlo variance reduction proof across 100 trials at K=4.
    let (k, dim, trials, mut rng) = (4usize, 32usize, 100usize, Rng::seed(909));
    let mut unit = || -> Vec<f64> {
        let mut raw = vec![0.0f32; dim];
        rng.fill_normal(&mut raw, 0.0, 1.0);
        let n = raw.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        raw.into_iter().map(|x| f64::from(x) / n).collect()
    };
    let (w_lin, w_odd, w_quad) = (unit(), unit(), unit());
    let dot = |r: &[f32], u: &[f64]| r.iter().zip(u).map(|(&a, &b)| f64::from(a) * b).sum::<f64>();
    let var = |xs: &[f64]| {
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64
    };
    let eval = |s: DiverseNoiseStrategy| {
        let (lin, nl): (Vec<_>, Vec<_>) = (0..trials)
            .map(|t| {
                let v = to_cpu_f32(&noise_on([k, 2, 4, 4], s, 14_000 + t as u64, Device::Cpu, DType::F32));
                let (sl, sn) = (0..k).fold((0.0, 0.0), |(al, an), i| {
                    let r = &v[i * dim..(i + 1) * dim];
                    let (p, q, qd) = (dot(r, &w_lin), dot(r, &w_odd), dot(r, &w_quad));
                    (al + p + 0.15 * q.powi(3), an + 1.2 * p + 0.25 * qd.powi(2) + 0.1 * q.powi(3))
                });
                (sl / k as f64, sn / k as f64)
            })
            .unzip();
        (var(&lin), var(&nl))
    };
    let ((vi_l, vi_n), (va_l, va_n), (vo_l, vo_n), (vao_l, vao_n)) = (
        eval(DiverseNoiseStrategy::Independent),
        eval(DiverseNoiseStrategy::Antithetic),
        eval(DiverseNoiseStrategy::Orthogonal),
        eval(DiverseNoiseStrategy::AntitheticOrthogonal),
    );
    assert!(
        va_l * 100.0 < vi_l
            && vao_l * 100.0 < vi_l
            && va_n * 5.0 < vi_n
            && vao_n * 5.0 < vi_n
            && vo_l < vi_l
            && vo_n < vi_n
    );
}

#[test]
fn diverse_futures_end_to_end_pixel_latent_guards_and_gpu_parity() {
    let model = make_tiny_model(disc_act(4), 2, 8, false, 1101);
    let (frames, acts, sc, nms) = (
        test_images(32, 32, &[1, 2]),
        disc_acts(&[1, 3]),
        SampleConfig::new(OdeSolver::Euler, 2),
        nms_conf(0.05),
    );

    // 1. Discrete passive/conditioned, cosine reduction, determinism, CFG passive bypass & invalid guards.
    let cfg_ind = df_cfg(4, 2, DiverseNoiseStrategy::Independent, 42).with_decode_frames(false);
    let res_ind = sample_diverse_futures(&model, &frames, None, &cfg_ind, &sc, &nms, 0.5).unwrap();
    let res_ort = sample_diverse_futures(
        &model,
        &frames,
        None,
        &cfg_ind.clone().with_strategy(DiverseNoiseStrategy::Orthogonal),
        &sc,
        &nms,
        0.5,
    )
    .unwrap();
    assert!(
        res_ind.branch_detections.len() == 4
            && res_ind.branch_frames.is_none()
            && res_ort.metrics.mean_noise_abs_cosine < 1e-5
    );
    assert!(
        sample_diverse_futures(
            &model,
            &frames,
            None,
            &cfg_ind.clone().with_strategy(DiverseNoiseStrategy::Antithetic),
            &sc.with_antithetic_mean(true),
            &nms,
            0.5
        )
        .is_err()
    );

    let cfg_ao = df_cfg(4, 2, DiverseNoiseStrategy::AntitheticOrthogonal, 99).with_decode_frames(true);
    let (ra, rb) = (
        sample_diverse_futures(&model, &frames, Some(&acts), &cfg_ao, &sc, &nms, 0.5).unwrap(),
        sample_diverse_futures(&model, &frames, Some(&acts), &cfg_ao, &sc, &nms, 0.5).unwrap(),
    );
    assert_eq!(
        (&ra.metrics, &ra.branch_detections, &ra.branch_rewards),
        (&rb.metrics, &rb.branch_detections, &rb.branch_rewards)
    );
    assert!(
        (ra.metrics.mean_noise_abs_cosine - 1.0 / 3.0).abs() < 1e-5
            && ra.branch_frames.as_ref().unwrap().len() == 4
    );

    let sc_cfg = SampleConfig { cfg_scale: 2.5, cfg_rescale: 0.7, ..sc };
    let bad_m = make_tiny_model(disc_act(4), 2, 8, false, 1808);
    let bp = find_param(&bad_m, "dynamics.out_conv.bias");
    copy_no_grad(&bp, &Tensor::full(bp.dims(), f32::NAN));
    assert!(
        sample_diverse_futures(&model, &frames, None, &cfg_ind, &sc_cfg, &nms, 0.5).unwrap().metrics
            == res_ind.metrics
            && sample_diverse_futures(&model, &[], None, &cfg_ind, &sc, &nms, 0.5).is_err()
            && sample_diverse_futures(
                &bad_m,
                &frames[..1],
                None,
                &df_cfg(1, 2, DiverseNoiseStrategy::Independent, 1).with_decode_frames(true),
                &SampleConfig::new(OdeSolver::Euler, 1),
                &nms,
                0.5
            )
            .is_err()
    );

    // 2. Continuous + LatentOmniModel end-to-end.
    let cont_m = make_tiny_model(cont_act(2), 2, 0, false, 1202);
    let cacts = [Action::Continuous(vec![0.4, -0.3]), Action::Continuous(vec![-0.2, 0.6])];
    assert!(
        sample_diverse_futures(
            &cont_m,
            &frames[..1],
            Some(&cacts),
            &df_cfg(4, 2, DiverseNoiseStrategy::Antithetic, 17),
            &SampleConfig::new(OdeSolver::Midpoint, 1),
            &nms,
            0.5
        )
        .unwrap()
        .metrics
        .mean_pairwise_l2
            > 0.0
    );

    let latent = make_tiny_latent_model(1404);
    let lres = sample_diverse_futures(
        &latent,
        &test_images(128, 128, &[2, 4]),
        Some(&disc_acts(&[0, 2])),
        &df_cfg(4, 2, DiverseNoiseStrategy::Orthogonal, 77).with_decode_frames(true),
        &SampleConfig::new(OdeSolver::Heun, 1),
        &nms,
        0.5,
    )
    .unwrap();
    assert!(lres.metrics.mean_noise_abs_cosine < 1e-5 && lres.branch_frames.as_ref().unwrap().len() == 4);

    // 3. GPU F32 + F16 parity.
    let Some(gdev) = gpu() else { return };
    assert_eq!(
        to_cpu_f32(&noise_on(
            [4, 3, 8, 8],
            DiverseNoiseStrategy::AntitheticOrthogonal,
            1606,
            Device::Cpu,
            DType::F32
        )),
        to_cpu_f32(&noise_on(
            [4, 3, 8, 8],
            DiverseNoiseStrategy::AntitheticOrthogonal,
            1606,
            gdev,
            DType::F32
        ))
    );
    let gcfg = df_cfg(4, 2, DiverseNoiseStrategy::Orthogonal, 55).with_decode_frames(true);
    let r_cpu = sample_diverse_futures(&model, &frames, Some(&acts), &gcfg, &sc, &nms, 0.5).unwrap();
    for dt in gpu_dtypes(gdev) {
        let r = sample_diverse_futures(
            &clone_eval_on(&model, gdev, dt),
            &frames,
            Some(&acts),
            &gcfg,
            &sc,
            &nms,
            0.5,
        )
        .unwrap();
        if dt == DType::F32 {
            assert!((r_cpu.metrics.mean_pairwise_l2 - r.metrics.mean_pairwise_l2).abs() < 1e-2);
        } else {
            assert!(r.metrics.mean_pairwise_l2.is_finite() && r.metrics.mean_pairwise_l2 > 0.0);
        }
    }
}
