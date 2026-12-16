//! Integration tests for variance-reduced diverse multi-future flow sampling
//! (`folo_omni::engine::diverse_rollout`).

use crate::common;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldVae, WorldVaeConfig};

use folo_omni::{
    DiverseFutureConfig, DiverseNoiseStrategy, FoloOmniModel, LatentOmniModel, OmniModelConfig, OmniScale,
    sample_diverse_futures, sample_diverse_noise,
};

use common::{
    clone_eval_on, gpu, make_test_image, make_tiny_latent_model, make_tiny_model, perturb_zero_inits,
    to_cpu_f32,
};

fn row_norm(vals: &[f32], row: usize, d: usize) -> f64 {
    vals[row * d..(row + 1) * d].iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt()
}

fn row_cosine(vals: &[f32], i: usize, j: usize, d: usize) -> f64 {
    let ri = &vals[i * d..(i + 1) * d];
    let rj = &vals[j * d..(j + 1) * d];
    let dot: f64 = ri.iter().zip(rj).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
    let ni = row_norm(vals, i, d);
    let nj = row_norm(vals, j, d);
    dot / (ni * nj)
}

#[test]
fn antithetic_noise_invariants_even_and_odd_k() {
    let (c, h, w) = (3, 4, 4);
    let d = c * h * w;

    // Even K: exact negation pairs and exact zero mean across branches.
    let k_even = 8;
    let mut rng = Rng::seed(101);
    let z = sample_diverse_noise(
        k_even,
        c,
        h,
        w,
        DiverseNoiseStrategy::Antithetic,
        &mut rng,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    assert_eq!(z.dims(), [k_even, c, h, w]);
    let vals = to_cpu_f32(&z);
    assert!(vals.iter().all(|v| v.is_finite()));

    for p in 0..(k_even / 2) {
        let a = &vals[(2 * p) * d..(2 * p + 1) * d];
        let b = &vals[(2 * p + 1) * d..(2 * p + 2) * d];
        for (idx, (&va, &vb)) in a.iter().zip(b).enumerate() {
            assert_eq!(vb, -va, "antithetic pair {p} elem {idx}: {vb} != -{va}");
        }
    }
    for j in 0..d {
        let mean: f64 = (0..k_even).map(|i| f64::from(vals[i * d + j])).sum::<f64>() / k_even as f64;
        assert!(mean.abs() < 1e-6, "elem {j}: mean={mean} not zero");
    }

    // Marginal variance across a large sample matches N(0, 1).
    let mut rng_var = Rng::seed(202);
    let big = sample_diverse_noise(
        64,
        4,
        16,
        16,
        DiverseNoiseStrategy::Antithetic,
        &mut rng_var,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let big_vals = to_cpu_f32(&big);
    let var = big_vals.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / big_vals.len() as f64;
    assert!((var - 1.0).abs() < 0.05, "antithetic marginal variance={var}, expected ~1.0");

    // Odd K: leading pairs are exact negations and final branch is independent finite Gaussian.
    let k_odd = 5;
    let mut rng_odd = Rng::seed(303);
    let z_odd = sample_diverse_noise(
        k_odd,
        c,
        h,
        w,
        DiverseNoiseStrategy::Antithetic,
        &mut rng_odd,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let odd_vals = to_cpu_f32(&z_odd);
    assert!(odd_vals.iter().all(|v| v.is_finite()));
    for p in 0..2 {
        for j in 0..d {
            assert_eq!(odd_vals[(2 * p + 1) * d + j], -odd_vals[(2 * p) * d + j]);
        }
    }
    assert!(row_norm(&odd_vals, 4, d) > 0.5);
}

#[test]
fn orthogonal_noise_invariants_radial_preservation_and_block_partitioning() {
    let (c, h, w) = (2, 4, 4);
    let d = c * h * w;
    let k = 8;

    // Same seed on Independent gives the exact raw Gaussian vectors g_k whose norms Orthogonal preserves.
    let mut rng_ind = Rng::seed(404);
    let z_ind = sample_diverse_noise(
        k,
        c,
        h,
        w,
        DiverseNoiseStrategy::Independent,
        &mut rng_ind,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let ind_vals = to_cpu_f32(&z_ind);

    let mut rng_ort = Rng::seed(404);
    let z_ort = sample_diverse_noise(
        k,
        c,
        h,
        w,
        DiverseNoiseStrategy::Orthogonal,
        &mut rng_ort,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let ort_vals = to_cpu_f32(&z_ort);
    assert!(ort_vals.iter().all(|v| v.is_finite()));

    // Pairwise orthogonality across all K <= D branches.
    let mut max_abs_cos = 0.0f64;
    for i in 0..k {
        for j in (i + 1)..k {
            max_abs_cos = max_abs_cos.max(row_cosine(&ort_vals, i, j, d).abs());
        }
    }
    assert!(max_abs_cos < 1e-5, "orthogonal max |cos| = {max_abs_cos}");

    // Radial norm preservation: ||z_k||_2 == ||g_k||_2.
    for i in 0..k {
        let r_ind = row_norm(&ind_vals, i, d);
        let r_ort = row_norm(&ort_vals, i, d);
        assert!(
            (r_ort - r_ind).abs() < 1e-4,
            "branch {i}: orthogonal radius {r_ort} != original Gaussian radius {r_ind}"
        );
    }

    // K > D block partitioning (D = 4, K = 10 -> blocks of sizes 4, 4, 2): zero NaN/panic and
    // strict orthogonality inside every block.
    let mut rng_blk = Rng::seed(505);
    let z_blk = sample_diverse_noise(
        10,
        1,
        2,
        2,
        DiverseNoiseStrategy::Orthogonal,
        &mut rng_blk,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let blk_vals = to_cpu_f32(&z_blk);
    assert!(blk_vals.iter().all(|v| v.is_finite()));
    for &(start, end) in &[(0usize, 4usize), (4, 8), (8, 10)] {
        for i in start..end {
            for j in (i + 1)..end {
                let cos = row_cosine(&blk_vals, i, j, 4).abs();
                assert!(cos < 1e-5, "block [{start}..{end}] pair ({i},{j}) |cos|={cos}");
            }
        }
    }

    // Degenerate D == 1 with K > 1 stays finite and non-panicking.
    let mut rng_d1 = Rng::seed(606);
    let z_d1 = sample_diverse_noise(
        4,
        1,
        1,
        1,
        DiverseNoiseStrategy::Orthogonal,
        &mut rng_d1,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    assert!(to_cpu_f32(&z_d1).iter().all(|v| v.is_finite()));
}

#[test]
fn antithetic_orthogonal_invariants_and_determinism() {
    let (c, h, w) = (3, 4, 4);
    let d = c * h * w;
    let k = 8;

    let mut rng1 = Rng::seed(707);
    let z1 = sample_diverse_noise(
        k,
        c,
        h,
        w,
        DiverseNoiseStrategy::AntitheticOrthogonal,
        &mut rng1,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let mut rng2 = Rng::seed(707);
    let z2 = sample_diverse_noise(
        k,
        c,
        h,
        w,
        DiverseNoiseStrategy::AntitheticOrthogonal,
        &mut rng2,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let v1 = to_cpu_f32(&z1);
    let v2 = to_cpu_f32(&z2);
    assert_eq!(
        v1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        v2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "AntitheticOrthogonal must be bit-identical across repeated seeds"
    );

    // Exact zero mean for even K.
    for j in 0..d {
        let mean: f64 = (0..k).map(|i| f64::from(v1[i * d + j])).sum::<f64>() / k as f64;
        assert!(mean.abs() < 1e-6, "elem {j}: mean={mean} != 0");
    }

    // Opposite pairs satisfy z_{2p+1} == -z_{2p}; all non-opposite pairs are strictly orthogonal.
    for i in 0..k {
        for j in (i + 1)..k {
            let cos = row_cosine(&v1, i, j, d);
            if i / 2 == j / 2 {
                assert!((cos + 1.0).abs() < 1e-5, "opposite pair ({i},{j}) cos={cos}");
            } else {
                assert!(cos.abs() < 1e-5, "cross pair ({i},{j}) |cos|={}", cos.abs());
            }
        }
    }

    // Odd K = 5: 2 antithetic pairs + 1 unpaired vector, all 3 base directions mutually orthogonal.
    let mut rng_odd = Rng::seed(808);
    let z_odd = sample_diverse_noise(
        5,
        c,
        h,
        w,
        DiverseNoiseStrategy::AntitheticOrthogonal,
        &mut rng_odd,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let vo = to_cpu_f32(&z_odd);
    for i in 0..5 {
        for j in (i + 1)..5 {
            let cos = row_cosine(&vo, i, j, d);
            if i / 2 == j / 2 && j < 4 {
                assert!((cos + 1.0).abs() < 1e-5, "odd opposite pair ({i},{j}) cos={cos}");
            } else {
                assert!(cos.abs() < 1e-5, "odd cross pair ({i},{j}) |cos|={}", cos.abs());
            }
        }
    }
}

#[test]
fn variance_reduction_proof_across_200_trials_at_k4_and_k8() {
    let (c, h, w) = (2, 4, 4);
    let d = c * h * w;
    let trials = 200usize;

    // Fixed unit test directions in R^d.
    let mut dir_rng = Rng::seed(909);
    let make_unit = |r: &mut Rng| -> Vec<f64> {
        let mut raw = vec![0.0f32; d];
        r.fill_normal(&mut raw, 0.0, 1.0);
        let norm = raw.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        raw.into_iter().map(|x| f64::from(x) / norm).collect()
    };
    let w_lin = make_unit(&mut dir_rng);
    let w_odd = make_unit(&mut dir_rng);
    let w_quad = make_unit(&mut dir_rng);

    let dot = |row: &[f32], u: &[f64]| -> f64 { row.iter().zip(u).map(|(&a, &b)| f64::from(a) * b).sum() };

    let sample_var = |xs: &[f64]| -> f64 {
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (xs.len() - 1) as f64
    };

    for &k in &[4usize, 8usize] {
        let eval_strategy = |strategy: DiverseNoiseStrategy| -> (f64, f64) {
            let mut lin_est = Vec::with_capacity(trials);
            let mut nonlin_est = Vec::with_capacity(trials);
            for t in 0..trials {
                let mut rng = Rng::seed(10_000 + (k as u64) * 1000 + t as u64);
                let z =
                    sample_diverse_noise(k, c, h, w, strategy, &mut rng, Device::Cpu, DType::F32).unwrap();
                let vals = to_cpu_f32(&z);
                let mut sum_lin = 0.0f64;
                let mut sum_nonlin = 0.0f64;
                for i in 0..k {
                    let row = &vals[i * d..(i + 1) * d];
                    let p = dot(row, &w_lin);
                    let q = dot(row, &w_odd);
                    let r = dot(row, &w_quad);
                    // Odd/linear functional: exact cancellation under antithetic pairing.
                    sum_lin += p + 0.15 * q * q * q;
                    // Smooth general nonlinear functional (linear + quadratic + cubic).
                    sum_nonlin += 1.2 * p + 0.25 * r * r + 0.1 * q * q * q;
                }
                lin_est.push(sum_lin / k as f64);
                nonlin_est.push(sum_nonlin / k as f64);
            }
            (sample_var(&lin_est), sample_var(&nonlin_est))
        };

        let (var_ind_lin, var_ind_nl) = eval_strategy(DiverseNoiseStrategy::Independent);
        let (var_ant_lin, var_ant_nl) = eval_strategy(DiverseNoiseStrategy::Antithetic);
        let (var_ort_lin, var_ort_nl) = eval_strategy(DiverseNoiseStrategy::Orthogonal);
        let (var_ao_lin, var_ao_nl) = eval_strategy(DiverseNoiseStrategy::AntitheticOrthogonal);

        // Empirical demonstration on selected linear/odd/smooth nonlinear functionals at K=4 and K=8.
        assert!(
            var_ant_lin * 100.0 < var_ind_lin && var_ao_lin * 100.0 < var_ind_lin,
            "K={k}: expected >100x linear/odd variance reduction (ind={var_ind_lin}, ant={var_ant_lin}, ao={var_ao_lin})"
        );
        assert!(
            var_ant_nl * 5.0 < var_ind_nl && var_ao_nl * 5.0 < var_ind_nl,
            "K={k}: expected >5x nonlinear variance reduction (ind={var_ind_nl}, ant={var_ant_nl}, ao={var_ao_nl})"
        );
        assert!(
            var_ort_lin < var_ind_lin && var_ort_nl < var_ind_nl,
            "K={k}: expected Orthogonal variance < Independent (lin: {var_ort_lin} vs {var_ind_lin}; nl: {var_ort_nl} vs {var_ind_nl})"
        );
    }
}

#[test]
fn diverse_futures_end_to_end_discrete_passive_conditioned_and_frames() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1101);
    let frames = [make_test_image(32, 32, 1), make_test_image(32, 32, 2)];
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2);
    let nms = NmsConfig { conf: 0.05, ..NmsConfig::default() };

    // Passive rollout (actions: None), decode_frames = false.
    let cfg_ind = DiverseFutureConfig::default()
        .with_num_futures(4)
        .with_horizon(2)
        .with_strategy(DiverseNoiseStrategy::Independent)
        .with_seed(42)
        .with_decode_frames(false);
    for strategy in [DiverseNoiseStrategy::Antithetic, DiverseNoiseStrategy::AntitheticOrthogonal] {
        let cfg = cfg_ind.clone().with_strategy(strategy);
        let pair = sample_cfg.with_antithetic_mean(true);
        assert!(sample_diverse_futures(&model, &frames, None, &cfg, &pair, &nms, 0.5).is_err());
    }
    let res_ind = sample_diverse_futures(&model, &frames, None, &cfg_ind, &sample_cfg, &nms, 0.5).unwrap();
    assert_eq!(res_ind.strategy, DiverseNoiseStrategy::Independent);
    assert_eq!(res_ind.branch_detections.len(), 4);
    assert!(res_ind.branch_detections.iter().all(|h| h.len() == 2));
    assert!(res_ind.branch_frames.is_none());
    let rews = res_ind.branch_rewards.as_ref().expect("rewards present");
    let dones = res_ind.branch_done_probs.as_ref().expect("done_probs present");
    assert_eq!(rews.len(), 4);
    assert_eq!(dones.len(), 4);
    for b in 0..4 {
        assert_eq!(rews[b].len(), 2);
        assert_eq!(dones[b].len(), 2);
        assert!(rews[b].iter().all(|r| r.is_finite()));
        assert!(dones[b].iter().all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)));
    }
    assert!(res_ind.metrics.mean_pairwise_l2.is_finite() && res_ind.metrics.mean_pairwise_l2 > 0.0);
    assert!(
        res_ind.metrics.mean_noise_abs_cosine.is_finite() && res_ind.metrics.mean_noise_abs_cosine > 1e-4
    );
    assert!(
        res_ind.metrics.box_centroid_dispersion.is_finite() && res_ind.metrics.box_centroid_dispersion >= 0.0
    );

    // Orthogonal achieves near-zero mean_noise_abs_cosine vs Independent.
    let cfg_ort = cfg_ind.clone().with_strategy(DiverseNoiseStrategy::Orthogonal);
    let res_ort = sample_diverse_futures(&model, &frames, None, &cfg_ort, &sample_cfg, &nms, 0.5).unwrap();
    assert!(
        res_ort.metrics.mean_noise_abs_cosine < 1e-5,
        "Orthogonal mean_noise_abs_cosine={} expected < 1e-5",
        res_ort.metrics.mean_noise_abs_cosine
    );
    assert!(res_ort.metrics.mean_noise_abs_cosine < res_ind.metrics.mean_noise_abs_cosine);

    // Conditioned rollout (actions: Some) + AntitheticOrthogonal + decode_frames = true + determinism.
    let acts = [Action::Discrete(1), Action::Discrete(3)];
    let cfg_ao = DiverseFutureConfig::default()
        .with_num_futures(4)
        .with_horizon(2)
        .with_strategy(DiverseNoiseStrategy::AntitheticOrthogonal)
        .with_seed(99)
        .with_decode_frames(true);
    let res_a =
        sample_diverse_futures(&model, &frames, Some(&acts), &cfg_ao, &sample_cfg, &nms, 0.5).unwrap();
    let res_b =
        sample_diverse_futures(&model, &frames, Some(&acts), &cfg_ao, &sample_cfg, &nms, 0.5).unwrap();
    assert_eq!(res_a.metrics, res_b.metrics);
    assert_eq!(res_a.branch_detections, res_b.branch_detections);
    assert_eq!(res_a.branch_rewards, res_b.branch_rewards);
    assert_eq!(res_a.branch_done_probs, res_b.branch_done_probs);

    // For AntitheticOrthogonal K=4: 2 exact (-1) pairs and 4 exact orthogonal (0) pairs -> mean |cos| = 2/6 = 1/3.
    let expected_ao_cos = 1.0f32 / 3.0;
    assert!(
        (res_a.metrics.mean_noise_abs_cosine - expected_ao_cos).abs() < 1e-5,
        "AntitheticOrthogonal K=4 mean_noise_abs_cosine={}, expected {expected_ao_cos}",
        res_a.metrics.mean_noise_abs_cosine
    );

    let decoded = res_a.branch_frames.as_ref().expect("decoded frames present");
    let decoded_b = res_b.branch_frames.as_ref().expect("decoded frames B present");
    assert_eq!(decoded.len(), 4);
    for (br_a, br_b) in decoded.iter().zip(decoded_b) {
        assert_eq!(br_a.len(), 2);
        for (img_a, img_b) in br_a.iter().zip(br_b) {
            assert_eq!((img_a.width, img_a.height), (32, 32));
            assert_eq!(img_a.data, img_b.data);
        }
    }
}

#[test]
fn diverse_futures_continuous_stateless_and_single_branch() {
    let model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 0, false, 1202);
    let frames = [make_test_image(32, 32, 5)];
    let acts = [Action::Continuous(vec![0.4, -0.3]), Action::Continuous(vec![-0.2, 0.6])];
    let sample_cfg = SampleConfig::new(OdeSolver::Midpoint, 1);
    let nms = NmsConfig { conf: 0.05, ..NmsConfig::default() };

    // Passive continuous rollout (actions: None).
    let cfg = DiverseFutureConfig::default()
        .with_num_futures(4)
        .with_horizon(2)
        .with_strategy(DiverseNoiseStrategy::Antithetic)
        .with_seed(17);
    let passive = sample_diverse_futures(&model, &frames, None, &cfg, &sample_cfg, &nms, 0.5).unwrap();
    assert_eq!(passive.branch_detections.len(), 4);
    assert!(passive.metrics.mean_pairwise_l2.is_finite() && passive.metrics.mean_pairwise_l2 > 0.0);

    // Conditioned continuous rollout.
    let cond = sample_diverse_futures(&model, &frames, Some(&acts), &cfg, &sample_cfg, &nms, 0.5).unwrap();
    assert_eq!(cond.branch_detections.len(), 4);
    assert!(cond.metrics.mean_pairwise_l2.is_finite() && cond.metrics.mean_pairwise_l2 > 0.0);

    // Model without reward/done head and K = 1 yields None rewards/dones and zero dispersion metrics.
    let mut rng = Rng::seed(1303);
    let cfg_no_rd =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 1, WorldActionConfig::Continuous { dim: 2 })
            .with_reward_done(false)
            .with_memory_channels(0);
    let no_rd_model = FoloOmniModel::new(cfg_no_rd, &mut rng).unwrap();
    perturb_zero_inits(&no_rd_model, &mut rng);
    no_rd_model.eval();

    let cfg_k1 = DiverseFutureConfig::default()
        .with_num_futures(1)
        .with_horizon(1)
        .with_strategy(DiverseNoiseStrategy::AntitheticOrthogonal)
        .with_seed(3);
    let r1 = sample_diverse_futures(&no_rd_model, &frames, None, &cfg_k1, &sample_cfg, &nms, 0.5).unwrap();
    assert!(r1.branch_rewards.is_none());
    assert!(r1.branch_done_probs.is_none());
    assert_eq!(r1.metrics.mean_pairwise_l2, 0.0);
    assert_eq!(r1.metrics.mean_noise_abs_cosine, 0.0);
    assert_eq!(r1.metrics.box_centroid_dispersion, 0.0);
}

#[test]
fn diverse_futures_latent_omni_model_with_world_vae() {
    let latent = make_tiny_latent_model(1404);
    let frames = [make_test_image(128, 128, 2), make_test_image(128, 128, 4)];
    let acts = [Action::Discrete(0), Action::Discrete(2)];
    let sample_cfg = SampleConfig::new(OdeSolver::Heun, 1);
    let nms = NmsConfig { conf: 0.05, ..NmsConfig::default() };

    let cfg_no_img = DiverseFutureConfig::default()
        .with_num_futures(4)
        .with_horizon(2)
        .with_strategy(DiverseNoiseStrategy::Orthogonal)
        .with_seed(77)
        .with_decode_frames(false);
    let res_no_img =
        sample_diverse_futures(&latent, &frames, Some(&acts), &cfg_no_img, &sample_cfg, &nms, 0.5).unwrap();
    assert!(res_no_img.branch_frames.is_none());
    assert_eq!(res_no_img.branch_detections.len(), 4);
    assert!(res_no_img.metrics.mean_noise_abs_cosine < 1e-5);
    assert!(res_no_img.metrics.mean_pairwise_l2.is_finite() && res_no_img.metrics.mean_pairwise_l2 > 0.0);

    let cfg_img = cfg_no_img.with_decode_frames(true);
    let res_img =
        sample_diverse_futures(&latent, &frames, Some(&acts), &cfg_img, &sample_cfg, &nms, 0.5).unwrap();
    let branch_frames = res_img.branch_frames.as_ref().expect("latent decoded RGB frames");
    assert_eq!(branch_frames.len(), 4);
    for br in branch_frames {
        assert_eq!(br.len(), 2);
        assert_eq!((br[1].width, br[1].height), (128, 128));
    }
    assert_eq!(res_no_img.metrics, res_img.metrics);
}

#[test]
fn diverse_futures_rejects_invalid_configs_and_inputs() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1505);
    let frames = [make_test_image(32, 32, 1)];
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let nms = NmsConfig::default();

    for bad_k in [0usize, 65] {
        let cfg = DiverseFutureConfig::default().with_num_futures(bad_k);
        assert!(cfg.validate().is_err());
        assert!(sample_diverse_futures(&model, &frames, None, &cfg, &sample_cfg, &nms, 0.5).is_err());
    }
    for bad_h in [0usize, 65] {
        let cfg = DiverseFutureConfig::default().with_horizon(bad_h);
        assert!(cfg.validate().is_err());
        assert!(sample_diverse_futures(&model, &frames, None, &cfg, &sample_cfg, &nms, 0.5).is_err());
    }
    let valid_cfg = DiverseFutureConfig::default().with_num_futures(2).with_horizon(2);
    // Empty context frames.
    assert!(sample_diverse_futures(&model, &[], None, &valid_cfg, &sample_cfg, &nms, 0.5).is_err());
    // Mismatched actions.len() != horizon.
    assert!(
        sample_diverse_futures(
            &model,
            &frames,
            Some(&[Action::Discrete(0)]),
            &valid_cfg,
            &sample_cfg,
            &nms,
            0.5
        )
        .is_err()
    );
    // Out-of-range discrete action.
    assert!(
        sample_diverse_futures(
            &model,
            &frames,
            Some(&[Action::Discrete(0), Action::Discrete(9)]),
            &valid_cfg,
            &sample_cfg,
            &nms,
            0.5,
        )
        .is_err()
    );
    // Wrong action variant.
    assert!(
        sample_diverse_futures(
            &model,
            &frames,
            Some(&[Action::Continuous(vec![0.0]), Action::Continuous(vec![0.0])]),
            &valid_cfg,
            &sample_cfg,
            &nms,
            0.5,
        )
        .is_err()
    );
    // Invalid iou_alpha.
    assert!(sample_diverse_futures(&model, &frames, None, &valid_cfg, &sample_cfg, &nms, -0.1).is_err());
    assert!(sample_diverse_futures(&model, &frames, None, &valid_cfg, &sample_cfg, &nms, f32::NAN).is_err());
}

#[test]
fn diverse_futures_gpu_parity() {
    let Some(gdev) = gpu() else {
        return;
    };
    // Verify sample_diverse_noise uploads bit-exact F32 tensors to GPU.
    let mut rng_cpu = Rng::seed(1606);
    let mut rng_gpu = Rng::seed(1606);
    let z_cpu = sample_diverse_noise(
        4,
        3,
        8,
        8,
        DiverseNoiseStrategy::AntitheticOrthogonal,
        &mut rng_cpu,
        Device::Cpu,
        DType::F32,
    )
    .unwrap();
    let z_gpu = sample_diverse_noise(
        4,
        3,
        8,
        8,
        DiverseNoiseStrategy::AntitheticOrthogonal,
        &mut rng_gpu,
        gdev,
        DType::F32,
    )
    .unwrap();
    assert_eq!(z_gpu.device(), gdev);
    assert_eq!(to_cpu_f32(&z_cpu), to_cpu_f32(&z_gpu));

    // End-to-end CPU vs GPU F32 parity for sample_diverse_futures.
    let cpu_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1707);
    let gpu_model = clone_eval_on(&cpu_model, gdev, DType::F32);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 7)];
    let acts = [Action::Discrete(1), Action::Discrete(2)];
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2);
    let nms = NmsConfig { conf: 0.05, ..NmsConfig::default() };
    let cfg = DiverseFutureConfig::default()
        .with_num_futures(4)
        .with_horizon(2)
        .with_strategy(DiverseNoiseStrategy::Orthogonal)
        .with_seed(55)
        .with_decode_frames(true);

    let r_cpu =
        sample_diverse_futures(&cpu_model, &frames, Some(&acts), &cfg, &sample_cfg, &nms, 0.5).unwrap();
    let r_gpu =
        sample_diverse_futures(&gpu_model, &frames, Some(&acts), &cfg, &sample_cfg, &nms, 0.5).unwrap();

    assert_eq!(r_cpu.metrics.mean_noise_abs_cosine, r_gpu.metrics.mean_noise_abs_cosine);
    assert!(
        (r_cpu.metrics.mean_pairwise_l2 - r_gpu.metrics.mean_pairwise_l2).abs() < 1e-2,
        "GPU vs CPU mean_pairwise_l2 drift: {} vs {}",
        r_gpu.metrics.mean_pairwise_l2,
        r_cpu.metrics.mean_pairwise_l2
    );
    let rew_c = r_cpu.branch_rewards.as_ref().unwrap();
    let rew_g = r_gpu.branch_rewards.as_ref().unwrap();
    for b in 0..4 {
        for h in 0..2 {
            assert!(
                (rew_c[b][h] - rew_g[b][h]).abs() < 1e-2,
                "GPU vs CPU reward[{b}][{h}]: {} vs {}",
                rew_g[b][h],
                rew_c[b][h]
            );
        }
    }
    assert_eq!(r_gpu.branch_frames.as_ref().unwrap().len(), 4);

    // GPU F16 parity.
    let gpu_f16 = clone_eval_on(&cpu_model, gdev, DType::F16);
    let r_f16 = sample_diverse_futures(&gpu_f16, &frames, Some(&acts), &cfg, &sample_cfg, &nms, 0.5).unwrap();
    assert!(r_f16.metrics.mean_pairwise_l2.is_finite() && r_f16.metrics.mean_pairwise_l2 > 0.0);
    assert_eq!(r_f16.branch_detections.len(), 4);
    assert_eq!(r_f16.branch_frames.as_ref().unwrap().len(), 4);
}

#[test]
fn diverse_futures_nonfinite_raw_frame_passive_cfg_bypass_nms_and_edge_cases() {
    // 1. Clamped pixel overflow (+Inf / NaN in dynamics.out_conv.bias) must fail for BOTH K=4 and K=1.
    for &(bad_val, k) in &[(f32::INFINITY, 4usize), (f32::NAN, 1usize)] {
        let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1808);
        {
            let _ng = no_grad();
            for (name, p) in model.named_parameters() {
                if name == "dynamics.out_conv.bias" {
                    p.copy_from(&Tensor::full(p.dims(), bad_val)).unwrap();
                }
            }
        }
        let frames = [make_test_image(32, 32, 1)];
        let cfg = DiverseFutureConfig::default().with_num_futures(k).with_horizon(2).with_decode_frames(true);
        let sample_cfg = SampleConfig { clamp_output: true, ..SampleConfig::new(OdeSolver::Euler, 1) };
        let nms = NmsConfig::default();
        assert!(
            sample_diverse_futures(&model, &frames, None, &cfg, &sample_cfg, &nms, 0.5).is_err(),
            "bad_val={bad_val}, k={k} must be rejected even with clamp_output=true"
        );
    }

    // 2. Passive rollout (actions=None) is bit-identical regardless of valid CFG settings,
    //    and conditioned rollout works with cfg_scale > 1.0.
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1809);
    let frames = [make_test_image(32, 32, 2), make_test_image(32, 32, 3)];
    let cfg = DiverseFutureConfig::default().with_num_futures(4).with_horizon(2).with_seed(12);
    let sc_plain = SampleConfig::new(OdeSolver::Euler, 2);
    let sc_cfg = SampleConfig { cfg_scale: 2.5, cfg_rescale: 0.7, ..sc_plain };
    let nms = NmsConfig { conf: 0.05, ..NmsConfig::default() };
    let r_plain = sample_diverse_futures(&model, &frames, None, &cfg, &sc_plain, &nms, 0.5).unwrap();
    let r_cfg = sample_diverse_futures(&model, &frames, None, &cfg, &sc_cfg, &nms, 0.5).unwrap();
    assert_eq!(r_plain.metrics, r_cfg.metrics);
    assert_eq!(r_plain.branch_detections, r_cfg.branch_detections);
    assert_eq!(r_plain.branch_rewards, r_cfg.branch_rewards);
    let acts = [Action::Discrete(1), Action::Discrete(2)];
    let r_cond_cfg = sample_diverse_futures(&model, &frames, Some(&acts), &cfg, &sc_cfg, &nms, 0.5).unwrap();
    assert!(r_cond_cfg.metrics.mean_pairwise_l2.is_finite());

    // 3. Invalid NMS thresholds fail upfront.
    for bad_nms in [
        NmsConfig { conf: f32::NAN, ..NmsConfig::default() },
        NmsConfig { iou: f32::NAN, ..NmsConfig::default() },
        NmsConfig { fusion_iou: -0.1, ..NmsConfig::default() },
        NmsConfig::default().with_per_class_conf([(0u32, f32::NAN)].into_iter().collect()),
    ] {
        assert!(sample_diverse_futures(&model, &frames, None, &cfg, &sc_plain, &bad_nms, 0.5).is_err());
    }

    // 4. Unwrapped latent-space FoloOmniModel is rejected.
    let mut rng = Rng::seed(1810);
    let raw_lat_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_latent(4, 4);
    let raw_lat = FoloOmniModel::new(raw_lat_cfg, &mut rng).unwrap();
    assert!(sample_diverse_futures(&raw_lat, &frames, None, &cfg, &sc_plain, &nms, 0.5).is_err());

    // 5. AntitheticOrthogonal edge cases (K > 2*D, D=1, K=1) and DType::F16.
    for &(k, c, h, w, dt) in &[
        (6usize, 1usize, 1usize, 2usize, DType::F32),
        (7, 1, 1, 2, DType::F32),
        (4, 1, 1, 1, DType::F32),
        (1, 3, 2, 2, DType::F32),
        (4, 3, 4, 4, DType::F16),
    ] {
        let mut r = Rng::seed(1811);
        let z = sample_diverse_noise(
            k,
            c,
            h,
            w,
            DiverseNoiseStrategy::AntitheticOrthogonal,
            &mut r,
            Device::Cpu,
            dt,
        )
        .unwrap();
        assert_eq!(z.dims(), [k, c, h, w]);
        assert_eq!(z.dtype(), dt);
        assert!(to_cpu_f32(&z).iter().all(|v| v.is_finite()));
    }

    // 6. Non-unit WorldVae latent_scale (0.18215) with decode_frames=true.
    let mut vrng = Rng::seed(1812);
    let mut vcfg = WorldVaeConfig::new(4, 4);
    vcfg.base_channels = 8;
    vcfg.groups = 4;
    vcfg.latent_scale = 0.18215;
    let vae = WorldVae::new(vcfg, &mut vrng).unwrap();
    vae.eval();
    let lcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_latent(4, 4);
    let lmodel = FoloOmniModel::new(lcfg, &mut vrng).unwrap();
    perturb_zero_inits(&lmodel, &mut vrng);
    lmodel.eval();
    let wrapped = LatentOmniModel::new(lmodel, vae).unwrap();
    let lframes = [make_test_image(128, 128, 1), make_test_image(128, 128, 2)];
    let lres = sample_diverse_futures(
        &wrapped,
        &lframes,
        Some(&acts),
        &cfg.clone().with_decode_frames(true),
        &sc_plain,
        &nms,
        0.5,
    )
    .unwrap();
    assert!(lres.metrics.mean_pairwise_l2.is_finite() && lres.metrics.mean_pairwise_l2 > 0.0);
    assert_eq!(lres.branch_frames.as_ref().unwrap().len(), 4);
}
