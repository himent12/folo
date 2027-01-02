//! Bit-exact parity and regression tests for optimized RL feature extraction (`rl/features.rs`)
//! and single-pass `OmniRlTrainer::collect_env_episodes` across pixel/latent models, discrete and
//! continuous action spaces, all feature modes, grad flow, single-encode codec counts, and error
//! guards.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use folo_core::is_grad_enabled;
use folo_data::world::Environment;
use folo_omni::rl::{
    extract_rl_features_from_batched_state_mode, extract_rl_features_from_ctx_mode,
    extract_rl_features_from_future_mode, extract_rl_features_from_state_mode,
};
use folo_vision::model::HeadMode;
use folo_world::{SpatialCodec, WorldVae, WorldVaeConfig};

use super::*;

#[test]
fn feature_extraction_modes_match_full_perception_context_bit_for_bit_and_keep_grads() {
    let frames = test_images(32, 32, &[1, 5, 11, 19]);
    let modes =
        [OmniRlFeatureMode::LegacyPool, OmniRlFeatureMode::GeoSpatial, OmniRlFeatureMode::ObjectRelations];

    for (ctx_len, mem_ch, object_prior) in [(1, 0, true), (4, 8, true), (4, 8, false)] {
        let model = make_tiny_model(disc_act(4), ctx_len, mem_ch, 501 + ctx_len as u64);
        let model = if object_prior {
            model
        } else {
            let cfg = model.config().clone().with_object_prior(false);
            let m = new_perturbed_model(cfg, 502 + ctx_len as u64);
            m.eval();
            m
        };
        let eng = rollout_reset(model.clone_weights().unwrap(), &frames[..ctx_len], 1, true, 7);
        let st = eng.fork_state();
        let ref_ctx = model.extract_perception_context(&st.context).unwrap();

        let mut bat = batched_eng(model.clone_weights().unwrap(), 4, 1, true, 7);
        bat.reset_broadcast(&frames[..ctx_len], &[], Some(7)).unwrap();
        let bst = bat.fork_state();
        let ref_bctx = model.extract_perception_context(&bst.context).unwrap();

        for mode in modes {
            let got = extract_rl_features_from_state_mode(&model, &st, mode).unwrap();
            let want = extract_rl_features_from_ctx_mode(&ref_ctx, st.memory.as_ref(), mode).unwrap();
            assert_bits_eq(
                got.as_tensor(),
                want.as_tensor(),
                &format!("state {mode:?} L={ctx_len} op={object_prior}"),
            );

            let got_b = extract_rl_features_from_batched_state_mode(&model, &bst, Some(4), mode).unwrap();
            let want_b = extract_rl_features_from_ctx_mode(&ref_bctx, bst.memory.as_ref(), mode).unwrap();
            assert_bits_eq(got_b.as_tensor(), want_b.as_tensor(), &format!("batched {mode:?} L={ctx_len}"));

            let got_sub = extract_rl_features_from_batched_state_mode(&model, &bst, Some(2), mode).unwrap();
            assert_bits_eq(
                got_sub.as_tensor(),
                &want_b.as_tensor().narrow(0, 0, 2).unwrap(),
                &format!("batched_sub {mode:?} L={ctx_len}"),
            );
        }

        // Guard: malformed zero-spatial memory tensor is still rejected in every mode.
        if mem_ch > 0 {
            let mut bad_st = st.clone();
            bad_st.memory = Some(Tensor::zeros([1, mem_ch, 0, 4]));
            for mode in modes {
                assert_err_invalid(extract_rl_features_from_state_mode(&model, &bad_st, mode));
            }
        }

        // Guard: invalid prev_n3 shape is still rejected in extract_rl_features_from_future_mode
        // for ObjectRelations when context_len >= 2.
        if ctx_len >= 2 {
            let fp = FuturePyramid { f3: ref_ctx.n3.clone(), f4: ref_ctx.n4.clone(), f5: ref_ctx.n5.clone() };
            let bad_prev = Tensor::zeros([1, ref_ctx.n3.dims()[1] + 1, 4, 4]);
            assert_err_invalid(extract_rl_features_from_future_mode(
                &model,
                &fp,
                Some(&bad_prev),
                st.memory.as_ref(),
                OmniRlFeatureMode::ObjectRelations,
            ));
        }
    }

    // Differentiability: caller grad mode is preserved through extract_rl_features_from_state_mode.
    let grad_m = make_tiny_model(disc_act(4), 2, 0, 611);
    let eng = rollout_reset(grad_m.clone_weights().unwrap(), &frames[..2], 1, true, 9);
    for mode in modes {
        let mut st = eng.fork_state();
        st.context = st.context.detach().requires_grad_();
        let f = extract_rl_features_from_state_mode(&grad_m, &st, mode).unwrap();
        assert!(f.as_tensor().requires_grad(), "{mode:?}: output lost grad");
        let grads = f.as_tensor().square().unwrap().mean_all().unwrap().backward().unwrap();
        let gx = grads.get(&st.context).expect("input grad present");
        let vals = to_cpu_f32(gx);
        assert!(vals.iter().all(|v| v.is_finite()) && vals.iter().any(|&v| v != 0.0), "{mode:?}: bad grad");
    }
}

/// Transparent wrapper with a counting codec (intentionally leaving `encode_neg_one` at its
/// default trait impl) verifying each unique frame in `collect_env_episodes` is encoded once via
/// `encode(&pixels_01)` under `no_grad()` with exact `U8_TO_ZERO_ONE_LUT` inputs (zero rounding
/// drift from `[-1, 1] -> [0, 1]` conversion).
struct CountingCodec {
    inner: WorldVae,
    encode_calls: Arc<AtomicUsize>,
    encode_frames: Arc<AtomicUsize>,
    saw_grad_enabled: Arc<AtomicBool>,
    saw_non_lut01_pixel: Arc<AtomicBool>,
}

impl SpatialCodec for CountingCodec {
    fn latent_channels(&self) -> usize {
        self.inner.latent_channels()
    }
    fn spatial_downsample(&self) -> usize {
        self.inner.spatial_downsample()
    }
    fn encode(&self, pixels: &Tensor) -> folo_world::Result<Tensor> {
        self.encode_calls.fetch_add(1, Ordering::SeqCst);
        self.encode_frames.fetch_add(pixels.dims()[0], Ordering::SeqCst);
        if is_grad_enabled() {
            self.saw_grad_enabled.store(true, Ordering::SeqCst);
        }
        let exact_lut: [u32; 256] =
            std::array::from_fn(|i| (if i == 255 { 1.0f32 } else { (i as f32) * (1.0 / 255.0) }).to_bits());
        if pixels.to_vec::<f32>()?.iter().any(|v| !exact_lut.contains(&v.to_bits())) {
            self.saw_non_lut01_pixel.store(true, Ordering::SeqCst);
        }
        self.inner.encode(pixels)
    }
    fn decode(&self, latents: &Tensor) -> folo_world::Result<Tensor> {
        self.inner.decode(latents)
    }
}

struct CountingLatentModel {
    omni: FoloOmniModel,
    codec: CountingCodec,
}

impl Module for CountingLatentModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("omni", &self.omni);
        f("vae", &self.codec.inner);
    }
}
delegate_omni_model!(CountingLatentModel, omni, codec = codec);

fn collect_ref_episodes(
    env: &mut dyn Environment,
    seeds: &[u64],
    max_steps: usize,
    frame_shape: [usize; 3],
    mut pick_action: impl FnMut(u64, &[Image]) -> Action,
    mut encode_frames: impl FnMut(&[Image]) -> Vec<f32>,
) -> Vec<OmniRlEpisode> {
    seeds
        .iter()
        .map(|&ep_seed| {
            let mut raw = vec![env.reset(ep_seed).frame];
            let (mut acts_d, mut acts_c, mut rews, mut dns) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for _ in 0..max_steps {
                let act = pick_action(ep_seed, &raw);
                let out = env.step(&act);
                raw.push(out.frame);
                match &act {
                    Action::Discrete(i) => acts_d.push(*i),
                    Action::Continuous(v) => acts_c.extend_from_slice(v),
                }
                rews.push(out.reward);
                dns.push(out.done);
                if out.done != DoneFlag::Running {
                    break;
                }
            }
            OmniRlEpisode {
                num_frames: raw.len(),
                frame_shape,
                frames: encode_frames(&raw),
                actions_discrete: acts_d,
                actions_continuous: acts_c,
                rewards: Some(rews),
                dones: dns,
            }
        })
        .collect()
}

#[test]
fn collect_env_episodes_single_pass_parity_discrete_continuous_early_term_and_errors() {
    // 1. Discrete (greedy & stochastic) + Continuous (greedy & stochastic) across all feature modes,
    //    including step-0 and mid-episode termination, checking exact action trajectories and
    //    post-collection training state against an independent full-window reference.
    for (env_name, continuous, mode, greedy, ctx_len, mem_ch, use_o2o, force_done_step) in [
        ("arena", false, OmniRlFeatureMode::LegacyPool, true, 4, 4, false, None),
        ("arena", false, OmniRlFeatureMode::GeoSpatial, false, 4, 4, false, Some(2)),
        ("arena", false, OmniRlFeatureMode::GeoSpatial, true, 3, 0, true, Some(0)),
        ("arena", false, OmniRlFeatureMode::ObjectRelations, false, 4, 4, false, None),
        ("drive", true, OmniRlFeatureMode::GeoSpatial, true, 4, 4, false, Some(2)),
        ("drive", true, OmniRlFeatureMode::ObjectRelations, false, 2, 0, false, None),
    ] {
        let mk_rec = || {
            let mut e = RecordingEnv::new(make_env(env_name, 32, 12, continuous));
            e.force_done_step = force_done_step;
            e
        };
        let mut env = mk_rec();
        let space = env.action_space();
        let act_cfg = WorldActionConfig::from_action_space(&space).unwrap();
        let classes = vec!["player".into(), "star".into(), "bouncer".into(), "wall".into()];
        let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], classes.len(), ctx_len, act_cfg)
            .with_class_names(classes)
            .with_memory_channels(mem_ch)
            .with_o2o_head(use_o2o);
        let mut model = new_perturbed_model(mcfg.clone(), 1201 + ctx_len as u64);
        if use_o2o {
            model.set_head_mode(HeadMode::O2o).unwrap();
        }
        let ac = new_ac(small_mode_ac_cfg(&mcfg, mode, 24, 2), 1202);
        let seed_ep = seed_rl_episode([3, 32, 32], 0.1, continuous.then_some(space.size()));
        let tcfg = OmniRlTrainConfig::default()
            .with_batch_size(2)
            .with_imagination_horizon(2)
            .with_offline_critic_weight(0.5)
            .with_bc_weight(0.1)
            .with_objectives(vec![
                OmniPlanObjective::NeuralReward { weight: 1.0 },
                OmniPlanObjective::KeepVisible { class_name: "star".into(), bonus: 0.5 },
            ])
            .with_sample(sample_1_det())
            .with_nms(nms_conf(0.05))
            .with_seed(909);

        let mut tr = OmniRlTrainer::from_episodes(
            model.clone_weights().unwrap(),
            ac.clone_weights().unwrap(),
            space.clone(),
            tcfg.clone(),
            vec![seed_ep.clone()],
        )
        .unwrap();
        let rep = tr.collect_env_episodes(&mut env, 2, 5, greedy, None).unwrap();
        assert_eq!(rep.episodes_collected, 2);
        assert_eq!(rep.total_pool_episodes, 3);
        if let Some(d_step) = force_done_step {
            assert_eq!(
                rep.transitions_collected,
                2 * (d_step + 1),
                "early-term at step {d_step} should collect {} steps/ep",
                d_step + 1
            );
        } else {
            assert!(rep.transitions_collected >= 2);
        }
        assert_eq!(env.actions.len(), rep.transitions_collected);

        // Verify both greedy AND stochastic action trajectories match an independent full-window
        // OmniRolloutEngine::reset_frames + select_action reference (using the same trainer RNG
        // seed stream), and for greedy rollouts (where trainer RNG is untouched) verify exact
        // post-collection training parity against from_episodes / build_cached_episode.
        let mut ref_env = mk_rec();
        let mut ref_rng = Rng::seed(folo_data::mix_seed(&[tcfg.seed, 0x524C_5452]));
        let mut ref_eps = vec![seed_ep.clone()];
        ref_eps.extend(collect_ref_episodes(
            &mut ref_env,
            &env.seeds,
            5,
            [3, 32, 32],
            |ep_seed, raw| {
                let win = &raw[raw.len().saturating_sub(ctx_len)..];
                let eng = rollout_reset(model.clone_weights().unwrap(), win, 1, true, ep_seed);
                ac.select_action(&model, &eng.fork_state(), &space, greedy, &mut ref_rng).unwrap()
            },
            |raw| raw.iter().flat_map(|img| planar_rgb_f32(img, true)).collect(),
        ));
        assert_eq!(
            env.actions, ref_env.actions,
            "actions diverged from full-window reference on {env_name} {mode:?} greedy={greedy}"
        );
        let train1 = tr.train_iterations(2).unwrap();
        assert_finite_training(&train1, 2);
        if greedy {
            let mut tr_ref = OmniRlTrainer::from_episodes(
                model.clone_weights().unwrap(),
                ac.clone_weights().unwrap(),
                space.clone(),
                tcfg.clone(),
                ref_eps,
            )
            .unwrap();
            let train_ref = tr_ref.train_iterations(2).unwrap();
            assert_eq!(
                train1, train_ref,
                "post-collect training diverged from build_cached_episode on {env_name} {mode:?}"
            );
        }
    }

    // 2. Error guards: NaN reward, NaN continuous policy action (caught before env.step!), and
    //    pixel_perception=true must fail cleanly without mutating the replay pool.
    let mcfg = tiny_arena_model_cfg(2, 0);
    let mut nan_env = RecordingEnv::new(super::arena_env(32, 4));
    nan_env.force_nan_reward = true;
    let mut tr = OmniRlTrainer::from_episodes(
        new_perturbed_model(mcfg.clone(), 1301),
        new_ac(small_ac_cfg(&mcfg, 16, 1, 1, 21), 1302),
        nan_env.action_space(),
        rl_cfg(1, 2, 1, 1303),
        vec![make_synthetic_episode(2, 9, 0.0)],
    )
    .unwrap();
    let err = tr.collect_env_episodes(&mut nan_env, 1, 2, true, None).unwrap_err();
    assert!(matches!(err, OmniError::Invalid(ref m) if m.contains("non-finite")), "unexpected err: {err:?}");
    assert_eq!(nan_env.actions.len(), 2, "NaN reward is validated after episode completion");
    assert_eq!(tr.num_episodes(), 1, "failed collect must not mutate replay pool");

    // NaN continuous policy output must be caught before calling env.step.
    let mut nan_cont_env = RecordingEnv::new(make_env("drive", 32, 6, true));
    let cspace = nan_cont_env.action_space();
    let ccfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        4,
        4,
        WorldActionConfig::from_action_space(&cspace).unwrap(),
    )
    .with_class_names(common::arena_classes());
    let nan_ac = new_ac(small_mode_ac_cfg(&ccfg, OmniRlFeatureMode::GeoSpatial, 16, 1), 1305);
    for nt in nan_ac.actor.named_tensors() {
        copy_no_grad(&nt.tensor, &Tensor::full(nt.tensor.dims(), f32::NAN));
    }
    let cseed = seed_rl_episode([3, 32, 32], 0.0, Some(cspace.size()));
    let mut ctr = OmniRlTrainer::from_episodes(
        new_perturbed_model(ccfg, 1304),
        nan_ac,
        cspace,
        rl_cfg(1, 2, 1, 1306),
        vec![cseed],
    )
    .unwrap();
    let cerr = ctr.collect_env_episodes(&mut nan_cont_env, 1, 4, true, None).unwrap_err();
    assert!(
        matches!(cerr, OmniError::Invalid(ref m) if m.contains("non-finite")),
        "unexpected err: {cerr:?}"
    );
    assert!(nan_cont_env.actions.is_empty() && ctr.num_episodes() == 1);

    // pixel_perception=true error guard before stepping (latent_channels=3 at 128x128 -> 32x32
    // allows constructing the trainer from seed latent frames, then collect_env_episodes rejects
    // pixel_perception=true before calling env.reset/step).
    let vae = WorldVae::new(WorldVaeConfig::new(3, 4).with_base_channels(8), &mut Rng::seed(1310)).unwrap();
    let pcfg = tiny_disc_cfg([128, 128], 4, 2, 9)
        .with_class_names(common::arena_classes())
        .with_latent(3, 4)
        .with_pixel_perception(true);
    let mut penv = RecordingEnv::new(super::arena_env(128, 4));
    let mut ptr = OmniRlTrainer::from_episodes(
        LatentOmniModel::new(new_perturbed_model(pcfg.clone(), 1311), vae).unwrap(),
        new_ac(small_ac_cfg(&pcfg, 16, 1, 1, 21), 1312),
        penv.action_space(),
        rl_cfg(1, 2, 1, 1313),
        vec![seed_rl_episode([3, 32, 32], 0.0, None)],
    )
    .unwrap();
    let perr = ptr.collect_env_episodes(&mut penv, 1, 2, true, None).unwrap_err();
    assert!(
        matches!(perr, OmniError::Invalid(ref m) if m.contains("pixel_perception")),
        "unexpected err: {perr:?}"
    );
    assert!(penv.actions.is_empty() && ptr.num_episodes() == 1);
}

#[test]
fn collect_env_episodes_encodes_each_latent_frame_exactly_once_under_no_grad() {
    let classes = common::arena_classes();
    let mk_vae =
        || WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut Rng::seed(1401)).unwrap();
    let mcfg = tiny_disc_cfg([128, 128], classes.len(), 4, 9).with_class_names(classes).with_latent(4, 4);
    let omni = new_perturbed_model(mcfg.clone(), 1402);
    let (encode_calls, encode_frames) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (saw_grad_enabled, saw_non_lut01_pixel) =
        (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let vae_ref = mk_vae();
    let model = CountingLatentModel {
        omni: omni.clone_weights().unwrap(),
        codec: CountingCodec {
            inner: mk_vae(),
            encode_calls: encode_calls.clone(),
            encode_frames: encode_frames.clone(),
            saw_grad_enabled: saw_grad_enabled.clone(),
            saw_non_lut01_pixel: saw_non_lut01_pixel.clone(),
        },
    };
    let ac = new_ac(small_mode_ac_cfg(&mcfg, OmniRlFeatureMode::GeoSpatial, 16, 1), 1403);
    let seed_ep = seed_rl_episode([4, 32, 32], 0.0, None);
    let mut env = RecordingEnv::new(super::arena_env(128, 10));
    let tcfg = rl_cfg(1, 2, 1, 1404);
    let mut tr = OmniRlTrainer::from_episodes(
        model,
        ac.clone_weights().unwrap(),
        env.action_space(),
        tcfg.clone(),
        vec![seed_ep.clone()],
    )
    .unwrap();

    let rep = tr.collect_env_episodes(&mut env, 2, 4, true, None).unwrap();
    let expected_unique_frames = rep.transitions_collected + rep.episodes_collected;
    assert_eq!(encode_calls.load(Ordering::SeqCst), expected_unique_frames);
    assert_eq!(encode_frames.load(Ordering::SeqCst), expected_unique_frames);
    assert!(!saw_grad_enabled.load(Ordering::SeqCst), "codec.encode must run under no_grad()");
    assert!(
        !saw_non_lut01_pixel.load(Ordering::SeqCst),
        "custom codec.encode must receive exact U8_TO_ZERO_ONE_LUT [0, 1] inputs"
    );
    let train_collected = tr.train_iterations(1).unwrap();
    assert_finite_training(&train_collected, 1);

    // Cross-check bit-exact training parity against an independent LatentOmniModel trainer seeded
    // with the exact same episodes encoded via vae_ref.encode(&pixels_01) -> build_cached_episode.
    let mut ref_env = super::arena_env(128, 10);
    let mut ref_eps = vec![seed_ep];
    let mut act_cursor = 0usize;
    ref_eps.extend(collect_ref_episodes(
        ref_env.as_mut(),
        &env.seeds,
        4,
        [4, 32, 32],
        |_, _| {
            let act = env.actions[act_cursor].clone();
            act_cursor += 1;
            act
        },
        |raw| {
            let _ng = no_grad();
            raw.iter()
                .flat_map(|img| {
                    let t = Tensor::from_vec(planar_rgb_f32(img, false), [1, 3, 128, 128]).unwrap();
                    vae_ref.encode(&t).unwrap().to_vec::<f32>().unwrap()
                })
                .collect()
        },
    ));
    let mut tr_ref = OmniRlTrainer::from_episodes(
        LatentOmniModel::new(omni, vae_ref).unwrap(),
        ac,
        ref_env.action_space(),
        tcfg,
        ref_eps,
    )
    .unwrap();
    assert_eq!(
        train_collected,
        tr_ref.train_iterations(1).unwrap(),
        "LatentOmniModel collect_env_episodes diverged from build_cached_episode"
    );
}
