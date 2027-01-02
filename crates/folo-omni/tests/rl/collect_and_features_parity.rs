//! Bit-exact parity and regression tests for optimized RL feature extraction (`rl/features.rs`)
//! and single-pass `OmniRlTrainer::collect_env_episodes` across pixel/latent models, discrete and
//! continuous action spaces, all feature modes, grad flow, single-encode codec counts, and guards.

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

    for (ctx_len, mem_ch, object_prior) in [(1, 0, true), (4, 8, false)] {
        let model = if object_prior {
            make_tiny_model(disc_act(4), ctx_len, mem_ch, 501 + ctx_len as u64)
        } else {
            to_dev_eval(
                new_perturbed_model(
                    tiny_disc_cfg([32, 32], 3, ctx_len, 4)
                        .with_memory_channels(mem_ch)
                        .with_object_prior(false),
                    502 + ctx_len as u64,
                ),
                Device::Cpu,
            )
        };
        let st = rollout_reset(clone_w(&model), &frames[..ctx_len], 1, true, 7).fork_state();
        let ref_ctx = model.extract_perception_context(&st.context).unwrap();
        let mut bat = batched_eng(clone_w(&model), 4, 1, true, 7);
        bat.reset_broadcast(&frames[..ctx_len], &[], Some(7)).unwrap();
        let bst = bat.fork_state();
        let ref_bctx = model.extract_perception_context(&bst.context).unwrap();

        for mode in modes {
            assert_bits_eq(
                extract_rl_features_from_state_mode(&model, &st, mode).unwrap().as_tensor(),
                extract_rl_features_from_ctx_mode(&ref_ctx, st.memory.as_ref(), mode).unwrap().as_tensor(),
                "state",
            );
            let want_b = extract_rl_features_from_ctx_mode(&ref_bctx, bst.memory.as_ref(), mode).unwrap();
            assert_bits_eq(
                extract_rl_features_from_batched_state_mode(&model, &bst, Some(2), mode).unwrap().as_tensor(),
                &want_b.as_tensor().narrow(0, 0, 2).unwrap(),
                "batched",
            );
        }
        if mem_ch > 0 {
            let mut bad_st = st.clone();
            bad_st.memory = Some(Tensor::zeros([1, mem_ch, 0, 4]));
            assert_err_invalid(extract_rl_features_from_state_mode(
                &model,
                &bad_st,
                OmniRlFeatureMode::GeoSpatial,
            ));
        }
        if ctx_len >= 2 {
            let fp = FuturePyramid { f3: ref_ctx.n3.clone(), f4: ref_ctx.n4.clone(), f5: ref_ctx.n5.clone() };
            assert_err_invalid(extract_rl_features_from_future_mode(
                &model,
                &fp,
                Some(&Tensor::zeros([1, ref_ctx.n3.dims()[1] + 1, 4, 4])),
                st.memory.as_ref(),
                OmniRlFeatureMode::ObjectRelations,
            ));
        }
    }

    let grad_m = make_tiny_model(disc_act(4), 2, 0, 611);
    let eng = rollout_reset(clone_w(&grad_m), &frames[..2], 1, true, 9);
    for mode in modes {
        let mut st = eng.fork_state();
        st.context = st.context.detach().requires_grad_();
        let f = extract_rl_features_from_state_mode(&grad_m, &st, mode).unwrap();
        let vals = to_cpu_f32(
            f.as_tensor().square().unwrap().mean_all().unwrap().backward().unwrap().get(&st.context).unwrap(),
        );
        assert!(
            f.as_tensor().requires_grad()
                && vals.iter().all(|v| v.is_finite())
                && vals.iter().any(|&v| v != 0.0)
        );
    }
}

struct CountingCodec {
    inner: WorldVae,
    calls: Arc<AtomicUsize>,
    frames: Arc<AtomicUsize>,
    saw_grad: Arc<AtomicBool>,
    saw_bad_lut: Arc<AtomicBool>,
}
impl SpatialCodec for CountingCodec {
    fn latent_channels(&self) -> usize {
        self.inner.latent_channels()
    }
    fn spatial_downsample(&self) -> usize {
        self.inner.spatial_downsample()
    }
    fn encode(&self, pixels: &Tensor) -> folo_world::Result<Tensor> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.frames.fetch_add(pixels.dims()[0], Ordering::SeqCst);
        if is_grad_enabled() {
            self.saw_grad.store(true, Ordering::SeqCst);
        }
        let lut: [u32; 256] =
            std::array::from_fn(|i| (if i == 255 { 1.0f32 } else { i as f32 * (1.0 / 255.0) }).to_bits());
        if pixels.to_vec::<f32>()?.iter().any(|v| !lut.contains(&v.to_bits())) {
            self.saw_bad_lut.store(true, Ordering::SeqCst);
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

fn collect_ref(
    env: &mut dyn Environment,
    seeds: &[u64],
    max_steps: usize,
    shape: [usize; 3],
    mut act_fn: impl FnMut(u64, &[Image]) -> Action,
    mut enc: impl FnMut(&[Image]) -> Vec<f32>,
) -> Vec<OmniRlEpisode> {
    seeds
        .iter()
        .map(|&s| {
            let mut raw = vec![env.reset(s).frame];
            let (mut ad, mut ac, mut rew, mut dn) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for _ in 0..max_steps {
                let a = act_fn(s, &raw);
                let o = env.step(&a);
                raw.push(o.frame);
                match &a {
                    Action::Discrete(i) => ad.push(*i),
                    Action::Continuous(v) => ac.extend_from_slice(v),
                }
                rew.push(o.reward);
                dn.push(o.done);
                if o.done != DoneFlag::Running {
                    break;
                }
            }
            OmniRlEpisode {
                num_frames: raw.len(),
                frame_shape: shape,
                frames: enc(&raw),
                actions_discrete: ad,
                actions_continuous: ac,
                rewards: Some(rew),
                dones: dn,
            }
        })
        .collect()
}

#[test]
fn collect_env_episodes_single_pass_parity_codec_count_and_guards() {
    // 1. Discrete & continuous single-pass trajectory + training parity against full-window reference.
    for (env_name, continuous, mode, greedy, ctx_len, mem_ch, use_o2o, force_done) in [
        ("arena", false, OmniRlFeatureMode::GeoSpatial, true, 3, 4, true, Some(0)),
        ("drive", true, OmniRlFeatureMode::ObjectRelations, true, 4, 4, false, Some(2)),
        ("drive", true, OmniRlFeatureMode::LegacyPool, false, 2, 0, false, None),
    ] {
        let mk_rec = || {
            let mut e = RecordingEnv::new(make_env(env_name, 32, 12, continuous));
            e.force_done_step = force_done;
            e
        };
        let mut env = mk_rec();
        let space = env.action_space();
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            4,
            ctx_len,
            WorldActionConfig::from_action_space(&space).unwrap(),
        )
        .with_class_names(["player", "star", "bouncer", "wall"].map(Into::into).to_vec())
        .with_memory_channels(mem_ch)
        .with_o2o_head(use_o2o);
        let mut model = new_perturbed_model(mcfg.clone(), 1201 + ctx_len as u64);
        if use_o2o {
            model.set_head_mode(HeadMode::O2o).unwrap();
        }
        let ac = new_ac(small_mode_ac_cfg(&mcfg, mode, 24, 2), 1202);
        let seed_ep = seed_rl_episode([3, 32, 32], 0.1, continuous.then_some(space.size()));
        let tcfg = rl_cfg(2, 2, 2, 909)
            .with_offline_critic_weight(0.5)
            .with_bc_weight(0.1)
            .with_objectives(vec![
                OmniPlanObjective::NeuralReward { weight: 1.0 },
                OmniPlanObjective::KeepVisible { class_name: "star".into(), bonus: 0.5 },
            ])
            .with_nms(nms_conf(0.05));
        let mut tr = OmniRlTrainer::from_episodes(
            clone_w(&model),
            ac.clone_weights().unwrap(),
            space.clone(),
            tcfg.clone(),
            vec![seed_ep.clone()],
        )
        .unwrap();
        let rep = tr.collect_env_episodes(&mut env, 2, 5, greedy, None).unwrap();
        assert_eq!((rep.episodes_collected, env.actions.len()), (2, rep.transitions_collected));

        let mut ref_env = mk_rec();
        let mut ref_rng = Rng::seed(folo_data::mix_seed(&[tcfg.seed, 0x524C_5452]));
        let mut ref_eps = vec![seed_ep];
        ref_eps.extend(collect_ref(
            &mut ref_env,
            &env.seeds,
            5,
            [3, 32, 32],
            |s, raw| {
                let eng =
                    rollout_reset(clone_w(&model), &raw[raw.len().saturating_sub(ctx_len)..], 1, true, s);
                ac.select_action(&model, &eng.fork_state(), &space, greedy, &mut ref_rng).unwrap()
            },
            |raw| raw.iter().flat_map(|img| planar_rgb_f32(img, true)).collect(),
        ));
        assert_eq!(env.actions, ref_env.actions);
        let t1 = tr.train_iterations(2).unwrap();
        assert_finite_training(&t1, 2);
        if greedy {
            assert_eq!(
                t1,
                OmniRlTrainer::from_episodes(clone_w(&model), ac, space, tcfg, ref_eps)
                    .unwrap()
                    .train_iterations(2)
                    .unwrap()
            );
        }
    }

    // 2. Latent single-encode under no_grad + exact LUT parity.
    let mk_vae =
        || WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut Rng::seed(1401)).unwrap();
    let lmcfg =
        tiny_disc_cfg([128, 128], 4, 4, 9).with_class_names(common::arena_classes()).with_latent(4, 4);
    let omni = new_perturbed_model(lmcfg.clone(), 1402);
    let (calls, frames_c, saw_g, saw_l) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let mut lenv = RecordingEnv::new(super::arena_env(128, 10));
    let mut ltr = OmniRlTrainer::from_episodes(
        CountingLatentModel {
            omni,
            codec: CountingCodec {
                inner: mk_vae(),
                calls: calls.clone(),
                frames: frames_c.clone(),
                saw_grad: saw_g.clone(),
                saw_bad_lut: saw_l.clone(),
            },
        },
        new_ac(small_mode_ac_cfg(&lmcfg, OmniRlFeatureMode::GeoSpatial, 16, 1), 1403),
        lenv.action_space(),
        rl_cfg(1, 2, 1, 1404),
        vec![seed_rl_episode([4, 32, 32], 0.0, None)],
    )
    .unwrap();
    let lrep = ltr.collect_env_episodes(&mut lenv, 2, 4, true, None).unwrap();
    let exp_f = lrep.transitions_collected + lrep.episodes_collected;
    assert_eq!(
        (
            calls.load(Ordering::SeqCst),
            frames_c.load(Ordering::SeqCst),
            saw_g.load(Ordering::SeqCst),
            saw_l.load(Ordering::SeqCst)
        ),
        (exp_f, exp_f, false, false)
    );

    // 3. Error guards: NaN reward & pixel_perception=true leave replay pool untouched.
    let mcfg = tiny_arena_model_cfg(2, 0);
    let mut nan_env = RecordingEnv::new(super::arena_env(32, 4));
    nan_env.force_nan_reward = true;
    let mut ntr = OmniRlTrainer::from_episodes(
        new_perturbed_model(mcfg.clone(), 1301),
        new_ac(small_ac_cfg(&mcfg, 16, 1, 1, 21), 1302),
        nan_env.action_space(),
        rl_cfg(1, 2, 1, 1303),
        vec![make_synthetic_episode(2, 9, 0.0)],
    )
    .unwrap();
    assert!(ntr.collect_env_episodes(&mut nan_env, 1, 2, true, None).is_err() && ntr.num_episodes() == 1);

    let pcfg = tiny_disc_cfg([128, 128], 4, 2, 9)
        .with_class_names(common::arena_classes())
        .with_latent(3, 4)
        .with_pixel_perception(true);
    let mut penv = RecordingEnv::new(super::arena_env(128, 4));
    let mut ptr = OmniRlTrainer::from_episodes(
        LatentOmniModel::new(
            new_perturbed_model(pcfg.clone(), 1311),
            WorldVae::new(WorldVaeConfig::new(3, 4).with_base_channels(8), &mut Rng::seed(1310)).unwrap(),
        )
        .unwrap(),
        new_ac(small_ac_cfg(&pcfg, 16, 1, 1, 21), 1312),
        penv.action_space(),
        rl_cfg(1, 2, 1, 1313),
        vec![seed_rl_episode([3, 32, 32], 0.0, None)],
    )
    .unwrap();
    assert!(ptr.collect_env_episodes(&mut penv, 1, 2, true, None).is_err() && penv.actions.is_empty());
}
