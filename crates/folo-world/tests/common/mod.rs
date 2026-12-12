//! Shared compact fixtures, tensor comparison helpers, GPU adapter helper, and dataset/model
//! builders reused across `crates/folo-world/tests/*`.
#![allow(dead_code)]

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{
    ActionSpace, DoneFlag, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy,
    PolicyKind, ScriptedPolicy, create_env,
};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    DiTWorldModel, FlowWorldModel, LatentFlowWorldModel, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldScale, WorldVae, WorldVaeConfig,
};

pub fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

pub fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
}

pub fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

pub fn assert_slice_close(got: &[f32], want: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch ({} vs {})", got.len(), want.len());
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
        );
    }
}

pub fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    assert_slice_close(&f32s(got), &f32s(want), atol, rtol, label);
}

pub fn assert_tight_dense(t: &Tensor, label: &str) {
    assert!(t.is_contiguous(), "{label}: expected contiguous");
    assert_eq!(t.layout().offset(), 0, "{label}: expected zero offset");
    assert_eq!(t.with_view(|v| v.storage.len()), t.numel(), "{label}: expected tight storage");
}

pub fn copy_module_tensors(dst: &impl Module, src: &impl Module) {
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        let s_cpu = s.tensor.to_device(Device::Cpu).unwrap();
        let src_aligned = if s_cpu.device() == d.tensor.device() {
            s_cpu
        } else {
            s_cpu.to_device(d.tensor.device()).unwrap()
        };
        let src_aligned = if src_aligned.dtype() == d.tensor.dtype() {
            src_aligned
        } else {
            src_aligned.to_dtype(d.tensor.dtype()).unwrap()
        };
        d.tensor.copy_from(&src_aligned).unwrap();
    }
}

pub fn clone_flow_model(src: &FlowWorldModel, dev: Device) -> FlowWorldModel {
    let mut dst = FlowWorldModel::new(src.config().clone(), &mut Rng::seed(999)).unwrap();
    copy_module_tensors(&dst, src);
    if !dev.is_cpu() {
        dst.to_device(dev).unwrap();
    }
    dst
}

pub fn clone_dit_model(src: &DiTWorldModel, dev: Device) -> DiTWorldModel {
    let mut dst = DiTWorldModel::new(src.dit_config().clone(), &mut Rng::seed(999)).unwrap();
    copy_module_tensors(&dst, src);
    if !dev.is_cpu() {
        dst.to_device(dev).unwrap();
    }
    dst
}

pub fn clone_latent_model(src: &LatentFlowWorldModel, dev: Device) -> LatentFlowWorldModel {
    let flow = clone_flow_model(src.flow(), Device::Cpu);
    let vae = src.vae().clone_weights().unwrap();
    let mut dst = LatentFlowWorldModel::new(flow, vae).unwrap();
    if !dev.is_cpu() {
        dst.to_device(dev).unwrap();
    }
    dst
}

pub fn perturb_layers(model: &impl Module, seed: u64, std: f32, patterns: &[&str]) {
    let mut rng = Rng::seed(seed);
    let _g = no_grad();
    for (name, p) in model.named_parameters() {
        if patterns.iter().any(|pat| name.contains(pat)) {
            let init = Tensor::randn(p.dims(), 0.0, std, &mut rng)
                .to_dtype(p.dtype())
                .unwrap()
                .to_device(p.device())
                .unwrap();
            p.copy_from(&init).unwrap();
        }
    }
}

pub fn randomize_zero_init_layers(model: &impl Module, seed: u64, std: f32) {
    perturb_layers(
        model,
        seed,
        std,
        &["out_conv.", "film.proj.", "fuse_out.", "reward_head.", "done_head.", "final_proj.", "adaln.proj."],
    );
}

pub fn tiny_cfg(size: u32, ctx_len: usize, num_actions: usize) -> WorldModelConfig {
    WorldModelConfig::new(
        WorldScale::TinyTest,
        [size, size],
        ctx_len,
        WorldActionConfig::Discrete { num_actions },
    )
}

pub fn tiny_vae(downsample: usize, latent_ch: usize, seed: u64) -> WorldVae {
    let cfg = WorldVaeConfig::new(downsample, latent_ch).with_base_channels(8).with_groups(4);
    WorldVae::new(cfg, &mut Rng::seed(seed)).unwrap()
}

pub fn synth_image(w: u32, h: u32, salt: u8) -> Image {
    let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * (w as usize) + x) * 3;
            data[idx] = ((x * 7 + y * 3 + salt as usize * 19) & 0xFF) as u8;
            data[idx + 1] = ((x * 5 + y * 11 + salt as usize * 31) & 0xFF) as u8;
            data[idx + 2] = ((x * 13 + y * 2 + salt as usize * 47) & 0xFF) as u8;
        }
    }
    Image { width: w, height: h, data }
}

pub fn record_env_dataset(
    env_name: &str,
    size: u32,
    num_episodes: usize,
    steps_per_ep: usize,
    seed: u64,
    split: Split,
) -> Arc<InMemoryWorldDataset> {
    let env_cfg =
        EnvConfig { resolution: [size, size], max_steps: steps_per_ep as u32, ..EnvConfig::default() };
    let mut episodes = Vec::with_capacity(num_episodes);
    let mut space = ActionSpace::Discrete { names: vec!["a0".into()] };
    for ep in 0..num_episodes {
        let mut env = create_env(env_name, env_cfg.clone()).unwrap();
        space = env.action_space();
        let mut pol = ScriptedPolicy::new(PolicyKind::default());
        pol.reset();
        let mut rng = folo_data::Rng::new(seed + ep as u64);
        let init = env.reset(seed * 31 + ep as u64);
        let mut frames = vec![init.frame];
        let mut info = init.info;
        let mut actions_discrete = Vec::new();
        let mut actions_continuous = Vec::new();
        let mut rewards = Vec::with_capacity(steps_per_ep);
        let mut dones = Vec::with_capacity(steps_per_ep);
        for _ in 0..steps_per_ep {
            let a = pol.act(env_name, &space, &info, &mut rng);
            match &a {
                folo_data::world::Action::Discrete(i) => actions_discrete.push(*i),
                folo_data::world::Action::Continuous(v) => actions_continuous.extend_from_slice(v),
            }
            let out = env.step(&a);
            frames.push(out.frame);
            rewards.push(out.reward);
            dones.push(out.done);
            info = out.info;
            if !matches!(out.done, DoneFlag::Running) {
                break;
            }
        }
        episodes.push(InMemoryEpisode {
            id: format!("ep_{ep}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete,
                actions_continuous,
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    Arc::new(InMemoryWorldDataset {
        split,
        action_space: space,
        fps: 15.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

pub fn make_solid_dataset(
    size: u32,
    num_episodes: usize,
    steps: usize,
    num_actions: usize,
    split: Split,
) -> Arc<InMemoryWorldDataset> {
    let mut episodes = Vec::with_capacity(num_episodes);
    for ep in 0..num_episodes {
        let mut frames = Vec::with_capacity(steps + 1);
        let mut actions = Vec::with_capacity(steps);
        let mut rewards = Vec::with_capacity(steps);
        let mut dones = Vec::with_capacity(steps);
        for s in 0..=steps {
            let v = ((ep * 37 + s * 29) % 256) as u8;
            frames.push(Image::new(size, size, [v, v.wrapping_add(50), v.wrapping_add(100)]));
            if s < steps {
                actions.push(((ep + s) % num_actions) as u32);
                rewards.push(if s + 1 == steps { 1.0 } else { 0.0 });
                dones.push(if s + 1 == steps { DoneFlag::Terminated } else { DoneFlag::Running });
            }
        }
        episodes.push(InMemoryEpisode {
            id: format!("ep_{ep}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: actions,
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    Arc::new(InMemoryWorldDataset {
        split,
        action_space: ActionSpace::Discrete { names: (0..num_actions).map(|i| format!("a{i}")).collect() },
        fps: 15.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}
