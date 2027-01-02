//! CPU-only pixel experiment. The simulator generates train episodes, then stays out of
//! policy optimization. Evaluation takes actions from RGB observations alone.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use folo_api::{
    OmniTrainMode, WorldRlConfig, WorldRlFrame, WorldRlPhase as Phase, WorldRlPoint, WorldRlReport,
};
use folo_core::{DType, Device, no_grad, rng::Rng as ModelRng};
use folo_data::world::{
    EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind, ScriptedPolicy,
    create_env, env_entity_classes,
};
use folo_data::{Rng, Split, mix_seed};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniActorCriticConfig, OmniModelConfig, OmniPolicyDist, OmniRlTrainConfig, OmniRlTrainer,
    OmniScale, OmniTrainConfig, OmniTrainer,
};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, images_to_context_tensor};

use super::{Job, Trial};
use crate::world::encode_png;

const TRAIN_EPISODES: u32 = 4;
// A Breakout serve must travel to the bricks and back before paddle control matters.
const TRAIN_STEPS: u32 = EVAL_STEPS;
const EVAL_STEPS: u32 = 32;
const SIZE: usize = 32;

crate::util::delegate_methods! {
    fn settings(steps: u32) -> EnvConfig => EnvConfig { resolution: [SIZE as u32; 2], fps: 15., max_steps: steps, continuous: Some(false) };
    pub(super) fn run(job: &Job, config: WorldRlConfig) -> Trial<WorldRlReport> => run_trial(job, config, 10, 3);
}

fn collect(job: &Job, config: WorldRlConfig) -> Trial<InMemoryWorldDataset> {
    let game = config.environment.as_str();
    let opts = settings(TRAIN_STEPS);
    let mut env = create_env(game, opts.clone()).map_err(|_| "Could not start the training simulator.")?;
    let space = env.action_space();
    let mut episodes = Vec::new();
    for i in 0..TRAIN_EPISODES {
        job.update(|s| s.progress = 0.05 * i as f32 / TRAIN_EPISODES as f32)?;
        // Include a tracked paddle and uncontrolled play as well as mixed exploration.
        let mut policy = ScriptedPolicy::new(match i {
            0 => PolicyKind::Expert,
            3 => PolicyKind::Random { sticky_prob: 0. },
            _ => PolicyKind::default(),
        });
        let seed = mix_seed(&[config.seed as u64, 1, i as u64]);
        let mut rng = Rng::derive(&[seed, 2]);
        let mut obs = env.reset(seed);
        let mut frames = vec![obs.frame];
        let (mut actions, mut rewards, mut dones) = (vec![], vec![], vec![]);
        for _ in 0..TRAIN_STEPS {
            let action = policy.act(game, &space, &obs.info, &mut rng);
            actions.push(action.as_discrete().ok_or("Expected a discrete action.")?);
            obs = env.step(&action);
            frames.push(obs.frame);
            rewards.push(obs.reward);
            dones.push(obs.done);
            if obs.done.is_done() {
                break;
            }
        }
        episodes.push(InMemoryEpisode {
            id: format!("training-{i}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: actions,
                actions_continuous: vec![],
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    Ok(InMemoryWorldDataset {
        split: Split::Train,
        action_space: space,
        fps: opts.fps,
        resolution: opts.resolution,
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

fn fit_world(
    job: &Job,
    config: WorldRlConfig,
    data: Arc<InMemoryWorldDataset>,
    world_updates: u64,
) -> Trial<FoloOmniModel> {
    job.update(|s| {
        s.phase = Phase::WorldTraining;
        s.progress = 0.05;
    })?;
    let seed = mix_seed(&[config.seed as u64, 3]);
    let classes = env_entity_classes(config.environment.as_str()).ok_or("Unknown simulator classes.")?;
    let action = WorldActionConfig::Discrete { num_actions: data.action_space.names().len() };
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [SIZE; 2], classes.len(), 2, action)
        .with_class_names(classes.iter().map(|c| c.to_string()).collect())
        .with_reward_done(true);
    let model =
        FoloOmniModel::new(cfg, &mut ModelRng::seed(seed)).map_err(|_| "Could not initialize Omni.")?;
    let train = OmniTrainConfig {
        mode: OmniTrainMode::WorldSelfSupervised,
        seed: mix_seed(&[config.seed as u64, 7]),
        epochs: 1,
        batch_size: 4,
        warmup_epochs: 0.,
        use_ema: false,
        self_forcing_prob: 0.,
        terminal_oversample: 1,
        ..Default::default()
    };
    let mut trainer = OmniTrainer::new_world(model, data, None, train, None)
        .map_err(|_| "Could not prepare the training episodes.")?;
    let stop = AtomicBool::new(false);
    let result = trainer
        .run_steps(
            world_updates,
            Some(&stop),
            Some(&mut |_, _, applied, loss| {
                if !applied
                    || !loss.total.is_finite()
                    || job
                        .update(|s| {
                            s.world_losses.push(loss.total);
                            s.progress = 0.05 + 0.30 * s.world_losses.len() as f32 / world_updates as f32;
                        })
                        .is_err()
                {
                    stop.store(true, Ordering::Release);
                }
            }),
        )
        .map_err(|_| "Omni world training failed.")?;
    if stop.load(Ordering::Acquire) || result.steps_completed != world_updates {
        return Err("World training stopped before all optimizer steps were applied.");
    }
    Ok(trainer.into_model())
}

type Trainer = OmniRlTrainer<FoloOmniModel>;

#[derive(Clone, Copy, PartialEq)]
enum Controller {
    Random,
    Baseline,
    Trained,
}

fn evaluate(
    job: &Job,
    config: WorldRlConfig,
    trainer: &Trainer,
    controller: Controller,
    eval_episodes: u32,
    replay: &mut Vec<WorldRlFrame>,
) -> Trial<f32> {
    let game = config.environment.as_str();
    let mut env = create_env(game, settings(EVAL_STEPS)).map_err(|_| "Could not start evaluation.")?;
    let space = env.action_space();
    let _guard = no_grad();
    let actor = trainer.actor_critic();
    let mut sum = 0.;
    for i in 0..eval_episodes {
        let mut previous = None;
        let mut random = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0. });
        // Separate from the collection stream. All controllers observe exactly the same starts.
        let seed = mix_seed(&[config.seed as u64, 4, i as u64]);
        let mut obs = env.reset(seed);
        let mut rng = Rng::derive(&[seed, 5]);
        for step in 0..EVAL_STEPS {
            job.update(|s| {
                let frac = (i * EVAL_STEPS + step) as f32 / (eval_episodes * EVAL_STEPS) as f32;
                s.progress = match controller {
                    Controller::Random => 0.35 + frac * 0.01,
                    Controller::Baseline => 0.36 + frac * 0.09,
                    Controller::Trained => 0.88 + frac * 0.12,
                };
            })?;
            let action = if controller == Controller::Random {
                random.act(game, &space, &obs.info, &mut rng)
            } else {
                // The first frame pads its own history. Later steps use the cached features
                // from the previous observation, with no detection decoding or simulator hints.
                let pixels = images_to_context_tensor(
                    std::slice::from_ref(&obs.frame),
                    2,
                    [SIZE as u32; 2],
                    Device::Cpu,
                    DType::F32,
                )
                .map_err(|_| "Could not encode the observation.")?;
                let context = trainer
                    .world_model()
                    .extract_perception_context_with_prev_n3(&pixels, previous.as_ref())
                    .map_err(|_| "Could not encode the policy context.")?;
                let policy = actor
                    .extract_features_from_ctx(&context, None)
                    .and_then(|features| actor.forward_actor(features.as_tensor()))
                    .map_err(|_| "Policy inference failed.")?;
                previous = Some(context.n3);
                let OmniPolicyDist::Discrete { logits, .. } = &policy else {
                    return Err("Expected discrete policy scores.");
                };
                if !logits.to_vec::<f32>().is_ok_and(|v| v.iter().all(|x| x.is_finite())) {
                    return Err("Invalid policy scores.");
                }
                policy
                    .greedy_actions(&space)
                    .map_err(|_| "Invalid policy action.")?
                    .pop()
                    .ok_or("Missing policy action.")?
            };
            obs = env.step(&action);
            sum += obs.reward;
            if i == 0 && controller == Controller::Trained {
                let index = action.as_discrete().ok_or("Expected a discrete action.")? as usize;
                replay.push(WorldRlFrame {
                    png_base64: STANDARD
                        .encode(encode_png(&obs.frame).map_err(|_| "Replay encoding failed.")?),
                    action: space.names()[index].clone(),
                    reward: obs.reward,
                    done: obs.done.is_done(),
                });
            }
            if obs.done.is_done() {
                break;
            }
        }
    }
    bail_if!(!sum.is_finite(), "Evaluation returned a non-finite reward.");
    Ok(sum / eval_episodes as f32)
}

// Tests can shorten the fit and hold-out set without changing the training
// data, the full paddle-return window or the action selection code.
pub(super) fn run_trial(
    job: &Job,
    config: WorldRlConfig,
    world_updates: u64,
    eval_episodes: u32,
) -> Trial<WorldRlReport> {
    let data = Arc::new(collect(job, config)?);
    let world = fit_world(job, config, data.clone(), world_updates)?;
    job.update(|s| s.phase = Phase::Baseline)?;
    let ac = OmniActorCriticConfig::sota_for_model(world.config()).with_hidden_dim(64);
    let train = OmniRlTrainConfig {
        iterations: config.iterations as usize,
        // Small actor updates keep state-dependent logits distinguishable in a
        // short run. The discrete critic still learns at the normal SOTA rate.
        actor_lr: 1e-4,
        ppo_epochs: 1,
        batch_size: 8,
        imagination_horizon: 2,
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        seed: mix_seed(&[config.seed as u64, 6]),
        ..OmniRlTrainConfig::sota()
    };
    let mut trainer = OmniRlTrainer::new_with_calibrated_actor(world, ac, train, data.as_ref())
        .map_err(|_| "Could not initialize the actor and critic.")?;
    let mut replay = Vec::new();
    trainer.actor_critic_mut().actor.eval();
    let random_return = evaluate(job, config, &trainer, Controller::Random, eval_episodes, &mut replay)?;
    let baseline_return = evaluate(job, config, &trainer, Controller::Baseline, eval_episodes, &mut replay)?;
    job.update(|s| {
        s.phase = Phase::ActorTraining;
        s.progress = 0.45;
    })?;
    trainer.actor_critic_mut().actor.train();
    let (mut actor_steps, mut critic_steps) = (0, 0);
    for iteration in 1..=config.iterations {
        let step = trainer.train_iterations(1).map_err(|_| "Actor-critic training failed.")?;
        let point = WorldRlPoint {
            iteration,
            imagined_return: step.mean_imagined_returns[0],
            actor_loss: step.actor_losses[0],
            critic_loss: step.critic_losses[0],
            entropy: step.entropies[0],
        };
        if ![point.imagined_return, point.actor_loss, point.critic_loss, point.entropy]
            .iter()
            .all(|v| v.is_finite())
            || step.actor_steps <= actor_steps
            || step.critic_steps <= critic_steps
        {
            return Err("The actor or critic could not apply a finite update.");
        }
        (actor_steps, critic_steps) = (step.actor_steps, step.critic_steps);
        job.update(|s| {
            s.curve.push(point);
            s.progress = 0.45 + 0.43 * iteration as f32 / config.iterations as f32;
        })?;
    }
    job.update(|s| s.phase = Phase::Evaluating)?;
    trainer.actor_critic_mut().actor.eval();
    let trained_return = evaluate(job, config, &trainer, Controller::Trained, eval_episodes, &mut replay)?;
    Ok(WorldRlReport {
        world_steps: world_updates as u32,
        actor_steps: actor_steps as u32,
        critic_steps: critic_steps as u32,
        episodes: eval_episodes,
        max_steps: EVAL_STEPS,
        random_return,
        baseline_return,
        trained_return,
        replay,
    })
}

#[cfg(test)]
#[test]
fn breakout_collection_reaches_the_paddle_and_records_misses() {
    use folo_api::WorldRlEnvironment;
    let config = WorldRlConfig { environment: WorldRlEnvironment::Breakout, seed: 42, iterations: 1 };
    let lab = super::Lab::default();
    let job = lab.submit(config, None, |job| Ok(job.clone())).unwrap();
    let data = collect(&job, config).unwrap();
    let episodes = &data.episodes;
    assert!(episodes.iter().any(|e| e.transitions.actions_discrete.len() == TRAIN_STEPS as usize));
    assert!(episodes.iter().any(|e| e.transitions.rewards.as_ref().unwrap().iter().any(|&r| r < 0.)));
}
