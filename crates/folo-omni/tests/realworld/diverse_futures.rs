//! Integration tests for variance-reduced diverse multi-future flow sampling
//! (`folo_omni::engine::diverse_rollout`).

use crate::common::*;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldVae, WorldVaeConfig};

use folo_omni::{
    DiverseFutureConfig, DiverseNoiseStrategy, LatentOmniModel, OmniModelConfig, OmniScale,
    sample_diverse_futures, sample_diverse_noise,
};

fn cpu_noise([k, c, h, w]: [usize; 4], strategy: DiverseNoiseStrategy, seed: u64) -> Tensor {
    sample_diverse_noise(k, c, h, w, strategy, &mut Rng::seed(seed), Device::Cpu, DType::F32).unwrap()
}

fn row_norm(vals: &[f32], row: usize, d: usize) -> f64 {
    vals[row * d..(row + 1) * d].iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt()
}

fn row_cosine(vals: &[f32], i: usize, j: usize, d: usize) -> f64 {
    let dot: f64 = vals[i * d..(i + 1) * d]
        .iter()
        .zip(&vals[j * d..(j + 1) * d])
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    dot / (row_norm(vals, i, d) * row_norm(vals, j, d))
}

#[test]
fn antithetic_noise_invariants_even_and_odd_k() {
    let (c, h, w, d) = (3, 4, 4, 48);
    let k_even = 8;
    let z = cpu_noise([k_even, c, h, w], DiverseNoiseStrategy::Antithetic, 101);
    assert_eq!(z.dims(), [k_even, c, h, w]);
    let vals = to_cpu_f32(&z);
    assert!(vals.iter().all(|v| v.is_finite()));
    for p in 0..(k_even / 2) {
        for j in 0..d {
            assert_eq!(vals[(2 * p + 1) * d + j], -vals[(2 * p) * d + j]);
        }
    }
    for j in 0..d {
        let mean: f64 = (0..k_even).map(|i| f64::from(vals[i * d + j])).sum::<f64>() / k_even as f64;
        assert!(mean.abs() < 1e-6);
    }

    let big_vals = to_cpu_f32(&cpu_noise([64, 4, 16, 16], DiverseNoiseStrategy::Antithetic, 202));
    let var = big_vals.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / big_vals.len() as f64;
    assert!((var - 1.0).abs() < 0.05);

    let odd_vals = to_cpu_f32(&cpu_noise([5, c, h, w], DiverseNoiseStrategy::Antithetic, 303));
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
    let (k, c, h, w, d) = (8, 2, 4, 4, 32);
    let ind_vals = to_cpu_f32(&cpu_noise([k, c, h, w], DiverseNoiseStrategy::Independent, 404));
    let ort_vals = to_cpu_f32(&cpu_noise([k, c, h, w], DiverseNoiseStrategy::Orthogonal, 404));
    assert!(ort_vals.iter().all(|v| v.is_finite()));

    for i in 0..k {
        assert!((row_norm(&ort_vals, i, d) - row_norm(&ind_vals, i, d)).abs() < 1e-4);
        for j in (i + 1)..k {
            assert!(row_cosine(&ort_vals, i, j, d).abs() < 1e-5);
        }
    }

    let blk_vals = to_cpu_f32(&cpu_noise([10, 1, 2, 2], DiverseNoiseStrategy::Orthogonal, 505));
    assert!(blk_vals.iter().all(|v| v.is_finite()));
    for (start, end) in [(0usize, 4usize), (4, 8), (8, 10)] {
        for i in start..end {
            for j in (i + 1)..end {
                assert!(row_cosine(&blk_vals, i, j, 4).abs() < 1e-5);
            }
        }
    }
    assert_all_finite(&cpu_noise([4, 1, 1, 1], DiverseNoiseStrategy::Orthogonal, 606), "D=1");
}

#[test]
fn antithetic_orthogonal_invariants_and_determinism() {
    let (k, c, h, w, d) = (8, 3, 4, 4, 48);
    let z1 = cpu_noise([k, c, h, w], DiverseNoiseStrategy::AntitheticOrthogonal, 707);
    let z2 = cpu_noise([k, c, h, w], DiverseNoiseStrategy::AntitheticOrthogonal, 707);
    assert_bits_eq(&z1, &z2, "AntitheticOrthogonal determinism");
    let v1 = to_cpu_f32(&z1);
    for j in 0..d {
        let mean: f64 = (0..k).map(|i| f64::from(v1[i * d + j])).sum::<f64>() / k as f64;
        assert!(mean.abs() < 1e-6);
    }
    for i in 0..k {
        for j in (i + 1)..k {
            let cos = row_cosine(&v1, i, j, d);
            assert!(if i / 2 == j / 2 { (cos + 1.0).abs() < 1e-5 } else { cos.abs() < 1e-5 });
        }
    }

    let vo = to_cpu_f32(&cpu_noise([5, c, h, w], DiverseNoiseStrategy::AntitheticOrthogonal, 808));
    for i in 0..5 {
        for j in (i + 1)..5 {
            let cos = row_cosine(&vo, i, j, d);
            assert!(if i / 2 == j / 2 && j < 4 { (cos + 1.0).abs() < 1e-5 } else { cos.abs() < 1e-5 });
        }
    }
}

#[test]
fn variance_reduction_proof_across_200_trials_at_k4_and_k8() {
    let (c, h, w, d, trials) = (2, 4, 4, 32, 200usize);
    let mut dir_rng = Rng::seed(909);
    let make_unit = |r: &mut Rng| -> Vec<f64> {
        let mut raw = vec![0.0f32; d];
        r.fill_normal(&mut raw, 0.0, 1.0);
        let norm = raw.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        raw.into_iter().map(|x| f64::from(x) / norm).collect()
    };
    let (w_lin, w_odd, w_quad) = (make_unit(&mut dir_rng), make_unit(&mut dir_rng), make_unit(&mut dir_rng));
    let dot = |row: &[f32], u: &[f64]| -> f64 { row.iter().zip(u).map(|(&a, &b)| f64::from(a) * b).sum() };
    let sample_var = |xs: &[f64]| -> f64 {
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (xs.len() - 1) as f64
    };

    for &k in &[4usize, 8] {
        let eval = |strategy: DiverseNoiseStrategy| -> (f64, f64) {
            let (mut lin, mut nl) = (Vec::with_capacity(trials), Vec::with_capacity(trials));
            for t in 0..trials {
                let vals =
                    to_cpu_f32(&cpu_noise([k, c, h, w], strategy, 10_000 + (k as u64) * 1000 + t as u64));
                let (mut sl, mut sn) = (0.0f64, 0.0f64);
                for i in 0..k {
                    let row = &vals[i * d..(i + 1) * d];
                    let (p, q, r) = (dot(row, &w_lin), dot(row, &w_odd), dot(row, &w_quad));
                    sl += p + 0.15 * q * q * q;
                    sn += 1.2 * p + 0.25 * r * r + 0.1 * q * q * q;
                }
                lin.push(sl / k as f64);
                nl.push(sn / k as f64);
            }
            (sample_var(&lin), sample_var(&nl))
        };
        let (v_ind_l, v_ind_n) = eval(DiverseNoiseStrategy::Independent);
        let (v_ant_l, v_ant_n) = eval(DiverseNoiseStrategy::Antithetic);
        let (v_ort_l, v_ort_n) = eval(DiverseNoiseStrategy::Orthogonal);
        let (v_ao_l, v_ao_n) = eval(DiverseNoiseStrategy::AntitheticOrthogonal);
        assert!(v_ant_l * 100.0 < v_ind_l && v_ao_l * 100.0 < v_ind_l);
        assert!(v_ant_n * 5.0 < v_ind_n && v_ao_n * 5.0 < v_ind_n);
        assert!(v_ort_l < v_ind_l && v_ort_n < v_ind_n);
    }
}

#[test]
fn diverse_futures_end_to_end_discrete_passive_conditioned_and_frames() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1101);
    let frames = test_images(32, 32, &[1, 2]);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2);
    let nms = nms_conf(0.05);

    let cfg_ind = DiverseFutureConfig::default()
        .with_num_futures(4)
        .with_horizon(2)
        .with_strategy(DiverseNoiseStrategy::Independent)
        .with_seed(42)
        .with_decode_frames(false);
    for strategy in [DiverseNoiseStrategy::Antithetic, DiverseNoiseStrategy::AntitheticOrthogonal] {
        assert!(
            sample_diverse_futures(
                &model,
                &frames,
                None,
                &cfg_ind.clone().with_strategy(strategy),
                &sample_cfg.with_antithetic_mean(true),
                &nms,
                0.5
            )
            .is_err()
        );
    }
    let res_ind = sample_diverse_futures(&model, &frames, None, &cfg_ind, &sample_cfg, &nms, 0.5).unwrap();
    assert_eq!(res_ind.strategy, DiverseNoiseStrategy::Independent);
    assert!(
        res_ind.branch_detections.len() == 4
            && res_ind.branch_detections.iter().all(|h| h.len() == 2)
            && res_ind.branch_frames.is_none()
    );
    let (rews, dones) =
        (res_ind.branch_rewards.as_ref().unwrap(), res_ind.branch_done_probs.as_ref().unwrap());
    assert_eq!((rews.len(), dones.len()), (4, 4));
    for b in 0..4 {
        assert!(rews[b].len() == 2 && rews[b].iter().all(|r| r.is_finite()));
        assert!(dones[b].len() == 2 && dones[b].iter().all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)));
    }
    assert!(
        res_ind.metrics.mean_pairwise_l2.is_finite()
            && res_ind.metrics.mean_pairwise_l2 > 0.0
            && res_ind.metrics.mean_noise_abs_cosine.is_finite()
            && res_ind.metrics.mean_noise_abs_cosine > 1e-4
            && res_ind.metrics.box_centroid_dispersion.is_finite()
            && res_ind.metrics.box_centroid_dispersion >= 0.0
    );

    let res_ort = sample_diverse_futures(
        &model,
        &frames,
        None,
        &cfg_ind.with_strategy(DiverseNoiseStrategy::Orthogonal),
        &sample_cfg,
        &nms,
        0.5,
    )
    .unwrap();
    assert!(
        res_ort.metrics.mean_noise_abs_cosine < 1e-5
            && res_ort.metrics.mean_noise_abs_cosine < res_ind.metrics.mean_noise_abs_cosine
    );

    let acts = disc_acts(&[1, 3]);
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
    assert_eq!(
        (&res_a.metrics, &res_a.branch_detections, &res_a.branch_rewards, &res_a.branch_done_probs),
        (&res_b.metrics, &res_b.branch_detections, &res_b.branch_rewards, &res_b.branch_done_probs)
    );
    assert!((res_a.metrics.mean_noise_abs_cosine - 1.0 / 3.0).abs() < 1e-5);
    let (dec_a, dec_b) = (res_a.branch_frames.as_ref().unwrap(), res_b.branch_frames.as_ref().unwrap());
    assert_eq!(dec_a.len(), 4);
    for (ba, bb) in dec_a.iter().zip(dec_b) {
        assert_eq!(ba.len(), 2);
        assert!(ba.iter().zip(bb).all(|(ia, ib)| (ia.width, ia.height) == (32, 32) && ia.data == ib.data));
    }
}

#[test]
fn diverse_futures_continuous_stateless_and_single_branch() {
    let model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 0, false, 1202);
    let frames = [make_test_image(32, 32, 5)];
    let acts = [Action::Continuous(vec![0.4, -0.3]), Action::Continuous(vec![-0.2, 0.6])];
    let sample_cfg = SampleConfig::new(OdeSolver::Midpoint, 1);
    let nms = nms_conf(0.05);
    let cfg = DiverseFutureConfig::default()
        .with_num_futures(4)
        .with_horizon(2)
        .with_strategy(DiverseNoiseStrategy::Antithetic)
        .with_seed(17);

    for opt_acts in [None, Some(&acts[..])] {
        let res = sample_diverse_futures(&model, &frames, opt_acts, &cfg, &sample_cfg, &nms, 0.5).unwrap();
        assert!(
            res.branch_detections.len() == 4
                && res.metrics.mean_pairwise_l2.is_finite()
                && res.metrics.mean_pairwise_l2 > 0.0
        );
    }

    let no_rd_model = new_perturbed_model(
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 1, WorldActionConfig::Continuous { dim: 2 })
            .with_reward_done(false)
            .with_memory_channels(0),
        1303,
    );
    no_rd_model.eval();
    let cfg_k1 = DiverseFutureConfig::default()
        .with_num_futures(1)
        .with_horizon(1)
        .with_strategy(DiverseNoiseStrategy::AntitheticOrthogonal)
        .with_seed(3);
    let r1 = sample_diverse_futures(&no_rd_model, &frames, None, &cfg_k1, &sample_cfg, &nms, 0.5).unwrap();
    assert!(r1.branch_rewards.is_none() && r1.branch_done_probs.is_none());
    assert_eq!(
        (r1.metrics.mean_pairwise_l2, r1.metrics.mean_noise_abs_cosine, r1.metrics.box_centroid_dispersion),
        (0.0, 0.0, 0.0)
    );
}

#[test]
fn diverse_futures_latent_omni_model_with_world_vae() {
    let latent = make_tiny_latent_model(1404);
    let frames = test_images(128, 128, &[2, 4]);
    let acts = disc_acts(&[0, 2]);
    let sample_cfg = SampleConfig::new(OdeSolver::Heun, 1);
    let nms = nms_conf(0.05);

    let cfg_no_img = DiverseFutureConfig::default()
        .with_num_futures(4)
        .with_horizon(2)
        .with_strategy(DiverseNoiseStrategy::Orthogonal)
        .with_seed(77)
        .with_decode_frames(false);
    let res_no =
        sample_diverse_futures(&latent, &frames, Some(&acts), &cfg_no_img, &sample_cfg, &nms, 0.5).unwrap();
    assert!(
        res_no.branch_frames.is_none()
            && res_no.branch_detections.len() == 4
            && res_no.metrics.mean_noise_abs_cosine < 1e-5
            && res_no.metrics.mean_pairwise_l2.is_finite()
            && res_no.metrics.mean_pairwise_l2 > 0.0
    );

    let res_img = sample_diverse_futures(
        &latent,
        &frames,
        Some(&acts),
        &cfg_no_img.with_decode_frames(true),
        &sample_cfg,
        &nms,
        0.5,
    )
    .unwrap();
    let bf = res_img.branch_frames.as_ref().unwrap();
    assert!(bf.len() == 4 && bf.iter().all(|br| br.len() == 2 && (br[1].width, br[1].height) == (128, 128)));
    assert_eq!(res_no.metrics, res_img.metrics);
}

#[test]
fn diverse_futures_rejects_invalid_configs_and_inputs() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1505);
    let frames = [make_test_image(32, 32, 1)];
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let nms = NmsConfig::default();

    for cfg in [
        DiverseFutureConfig::default().with_num_futures(0),
        DiverseFutureConfig::default().with_num_futures(65),
        DiverseFutureConfig::default().with_horizon(0),
        DiverseFutureConfig::default().with_horizon(65),
    ] {
        assert!(
            cfg.validate().is_err()
                && sample_diverse_futures(&model, &frames, None, &cfg, &sample_cfg, &nms, 0.5).is_err()
        );
    }
    let valid_cfg = DiverseFutureConfig::default().with_num_futures(2).with_horizon(2);
    assert!(sample_diverse_futures(&model, &[], None, &valid_cfg, &sample_cfg, &nms, 0.5).is_err());
    for actions in [
        vec![Action::Discrete(0)],
        vec![Action::Discrete(0), Action::Discrete(9)],
        vec![Action::Continuous(vec![0.0]), Action::Continuous(vec![0.0])],
    ] {
        assert!(
            sample_diverse_futures(&model, &frames, Some(&actions), &valid_cfg, &sample_cfg, &nms, 0.5)
                .is_err()
        );
    }
    for bad_alpha in [-0.1, f32::NAN] {
        assert!(
            sample_diverse_futures(&model, &frames, None, &valid_cfg, &sample_cfg, &nms, bad_alpha).is_err()
        );
    }
}

#[test]
fn diverse_futures_gpu_parity() {
    let Some(gdev) = gpu() else { return };
    let z_cpu = sample_diverse_noise(
        4,
        3,
        8,
        8,
        DiverseNoiseStrategy::AntitheticOrthogonal,
        &mut Rng::seed(1606),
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
        &mut Rng::seed(1606),
        gdev,
        DType::F32,
    )
    .unwrap();
    assert_eq!((z_gpu.device(), to_cpu_f32(&z_cpu)), (gdev, to_cpu_f32(&z_gpu)));

    let cpu_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1707);
    let frames = test_images(32, 32, &[3, 7]);
    let acts = disc_acts(&[1, 2]);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2);
    let nms = nms_conf(0.05);
    let cfg = DiverseFutureConfig::default()
        .with_num_futures(4)
        .with_horizon(2)
        .with_strategy(DiverseNoiseStrategy::Orthogonal)
        .with_seed(55)
        .with_decode_frames(true);

    let r_cpu =
        sample_diverse_futures(&cpu_model, &frames, Some(&acts), &cfg, &sample_cfg, &nms, 0.5).unwrap();
    let r_gpu = sample_diverse_futures(
        &clone_eval_on(&cpu_model, gdev, DType::F32),
        &frames,
        Some(&acts),
        &cfg,
        &sample_cfg,
        &nms,
        0.5,
    )
    .unwrap();
    assert_eq!(r_cpu.metrics.mean_noise_abs_cosine, r_gpu.metrics.mean_noise_abs_cosine);
    assert!((r_cpu.metrics.mean_pairwise_l2 - r_gpu.metrics.mean_pairwise_l2).abs() < 1e-2);
    for (rc, rg) in r_cpu.branch_rewards.as_ref().unwrap().iter().zip(r_gpu.branch_rewards.as_ref().unwrap())
    {
        assert!(rc.iter().zip(rg).all(|(a, b)| (a - b).abs() < 1e-2));
    }
    assert_eq!(r_gpu.branch_frames.as_ref().unwrap().len(), 4);

    let r_f16 = sample_diverse_futures(
        &clone_eval_on(&cpu_model, gdev, DType::F16),
        &frames,
        Some(&acts),
        &cfg,
        &sample_cfg,
        &nms,
        0.5,
    )
    .unwrap();
    assert!(r_f16.metrics.mean_pairwise_l2.is_finite() && r_f16.metrics.mean_pairwise_l2 > 0.0);
    assert_eq!((r_f16.branch_detections.len(), r_f16.branch_frames.as_ref().unwrap().len()), (4, 4));
}

#[test]
fn diverse_futures_nonfinite_raw_frame_passive_cfg_bypass_nms_and_edge_cases() {
    let frames1 = [make_test_image(32, 32, 1)];
    for (bad_val, k) in [(f32::INFINITY, 4usize), (f32::NAN, 1usize)] {
        let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1808);
        {
            let _ng = no_grad();
            let p = find_param(&model, "dynamics.out_conv.bias");
            p.copy_from(&Tensor::full(p.dims(), bad_val)).unwrap();
        }
        let cfg = DiverseFutureConfig::default().with_num_futures(k).with_horizon(2).with_decode_frames(true);
        let sc = SampleConfig { clamp_output: true, ..SampleConfig::new(OdeSolver::Euler, 1) };
        assert!(
            sample_diverse_futures(&model, &frames1, None, &cfg, &sc, &NmsConfig::default(), 0.5).is_err()
        );
    }

    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1809);
    let frames = test_images(32, 32, &[2, 3]);
    let cfg = DiverseFutureConfig::default().with_num_futures(4).with_horizon(2).with_seed(12);
    let sc_plain = SampleConfig::new(OdeSolver::Euler, 2);
    let sc_cfg = SampleConfig { cfg_scale: 2.5, cfg_rescale: 0.7, ..sc_plain };
    let nms = nms_conf(0.05);
    let r_plain = sample_diverse_futures(&model, &frames, None, &cfg, &sc_plain, &nms, 0.5).unwrap();
    let r_cfg = sample_diverse_futures(&model, &frames, None, &cfg, &sc_cfg, &nms, 0.5).unwrap();
    assert_eq!(
        (&r_plain.metrics, &r_plain.branch_detections, &r_plain.branch_rewards),
        (&r_cfg.metrics, &r_cfg.branch_detections, &r_cfg.branch_rewards)
    );
    let acts = disc_acts(&[1, 2]);
    assert!(
        sample_diverse_futures(&model, &frames, Some(&acts), &cfg, &sc_cfg, &nms, 0.5)
            .unwrap()
            .metrics
            .mean_pairwise_l2
            .is_finite()
    );

    for bad_nms in [
        NmsConfig { conf: f32::NAN, ..NmsConfig::default() },
        NmsConfig { iou: f32::NAN, ..NmsConfig::default() },
        NmsConfig { fusion_iou: -0.1, ..NmsConfig::default() },
        NmsConfig::default().with_per_class_conf([(0u32, f32::NAN)].into_iter().collect()),
    ] {
        assert!(sample_diverse_futures(&model, &frames, None, &cfg, &sc_plain, &bad_nms, 0.5).is_err());
    }

    let raw_lat = new_model(tiny_disc_cfg([128, 128], 2, 2, 4).with_latent(4, 4), 1810);
    assert!(sample_diverse_futures(&raw_lat, &frames, None, &cfg, &sc_plain, &nms, 0.5).is_err());

    for (k, c, h, w, dt) in [
        (6usize, 1usize, 1usize, 2usize, DType::F32),
        (7, 1, 1, 2, DType::F32),
        (4, 1, 1, 1, DType::F32),
        (1, 3, 2, 2, DType::F32),
        (4, 3, 4, 4, DType::F16),
    ] {
        let z = sample_diverse_noise(
            k,
            c,
            h,
            w,
            DiverseNoiseStrategy::AntitheticOrthogonal,
            &mut Rng::seed(1811),
            Device::Cpu,
            dt,
        )
        .unwrap();
        assert_eq!((z.dims(), z.dtype()), (&[k, c, h, w][..], dt));
        assert_all_finite(&z, "ao edge");
    }

    let mut vrng = Rng::seed(1812);
    let mut vcfg = WorldVaeConfig::new(4, 4);
    vcfg.base_channels = 8;
    vcfg.groups = 4;
    vcfg.latent_scale = 0.18215;
    let vae = WorldVae::new(vcfg, &mut vrng).unwrap();
    vae.eval();
    let lmodel = perturbed_model(tiny_disc_cfg([128, 128], 2, 2, 4).with_latent(4, 4), &mut vrng);
    lmodel.eval();
    let wrapped = LatentOmniModel::new(lmodel, vae).unwrap();
    let lres = sample_diverse_futures(
        &wrapped,
        &test_images(128, 128, &[1, 2]),
        Some(&acts),
        &cfg.with_decode_frames(true),
        &sc_plain,
        &nms,
        0.5,
    )
    .unwrap();
    assert!(lres.metrics.mean_pairwise_l2.is_finite() && lres.metrics.mean_pairwise_l2 > 0.0);
    assert_eq!(lres.branch_frames.as_ref().unwrap().len(), 4);
}
