//! Deterministic model, dataset, VAE, world, and Omni fixtures for `folo-cli` integration tests.

use std::collections::BTreeMap;
use std::path::Path;

use folo_data::ImageFormat;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{ActionSpace, EnvConfig, create_env, env_entity_classes};
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, save_omni_weights};
use folo_world::{OdeSolver, WorldActionConfig};
use serde_json::Value;

pub fn save_tiny_model(path: &Path, classes: &[&str], imgsz: Option<u32>, seed: u64) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    tiny_model(classes, imgsz, seed).save(path).unwrap();
}

/// A deterministic model for tests that need to edit weights before saving.
pub fn tiny_model(classes: &[&str], imgsz: Option<u32>, seed: u64) -> folo_vision::FoloModel {
    let cfg = folo_nn::io::ModelConfig::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    if let Some(sz) = imgsz {
        m.set_imgsz(sz);
    }
    m
}

/// Save a seeded 80-class COCO-named nano detector (optionally `coco_fit`, `o2o`, or fused).
pub fn save_coco_model(
    path: &Path,
    head: folo_vision::model::HeadMode,
    imgsz: u32,
    seed: u64,
    coco_fit: bool,
    fuse: bool,
) {
    use folo_nn::Module;
    let mut cfg = folo_nn::io::ModelConfig::new("n", 80).unwrap();
    cfg.head = head.as_str().into();
    let mut m = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(folo_vision::preset::COCO_CLASSES.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.set_coco_fit(coco_fit);
    if fuse {
        m.eval();
        m.fuse().unwrap();
    }
    m.save(path).unwrap();
}

pub fn write_synth_yolo(dir: &Path, images: usize, imgsz: u32, classes: &[&str], seed: u64, val_frac: f32) {
    let classes = classes.iter().map(|c| (*c).into()).collect();
    let cfg = SyntheticConfig {
        images,
        classes,
        imgsz,
        seed,
        vary_aspect: false,
        val_fraction: val_frac,
        ..SyntheticConfig::default()
    };
    write_yolo(&cfg, dir, ImageFormat::Png).unwrap();
}

pub fn parse_folo_header(bytes: &[u8]) -> (usize, Value) {
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    (8 + n, serde_json::from_slice(&bytes[8..8 + n]).unwrap())
}

pub fn edit_folo_meta(path: &Path, f: impl FnOnce(&mut serde_json::Map<String, Value>)) {
    let bytes = std::fs::read(path).unwrap();
    let (end, mut header) = parse_folo_header(&bytes);
    f(header["__metadata__"].as_object_mut().unwrap());
    let mut h = serde_json::to_vec(&header).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&bytes[end..]);
    std::fs::write(path, out).unwrap();
}

/// Insert or replace string metadata entries in a test checkpoint.
pub fn insert_meta_keys(path: &Path, pairs: &[(&str, &str)]) {
    edit_folo_meta(path, |m| {
        for &(k, v) in pairs {
            m.insert(k.into(), Value::String(v.into()));
        }
    });
}

/// Read all string entries from a `.folo` file's `__metadata__` header.
pub fn read_folo_meta(path: &Path) -> BTreeMap<String, String> {
    let (_, header) = parse_folo_header(&std::fs::read(path).unwrap());
    header["__metadata__"]
        .as_object()
        .unwrap()
        .iter()
        .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
        .collect()
}

/// Save a two-frame, discrete-action Omni checkpoint with the environment's class names.
pub fn tiny_omni(path: &Path, env: &str, seed: u64) -> (OmniModelConfig, ActionSpace) {
    save_tiny_omni(path, env, seed, OmniOptions::default())
}

fn write_omni(path: &Path, cfg: OmniModelConfig, space: Option<ActionSpace>, seed: u64) -> OmniModelConfig {
    let model =
        FoloOmniModel::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).expect("construct tiny omni");
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, space).expect("omni meta");
    save_omni_weights(path, &model, &meta, None).expect("save tiny omni");
    meta.model
}

fn environment(
    name: &str,
    size: usize,
    continuous: Option<bool>,
    class_names: Option<Vec<String>>,
) -> (ActionSpace, WorldActionConfig, Vec<String>) {
    let config = EnvConfig { resolution: [size as u32; 2], max_steps: 16, continuous, ..Default::default() };
    let space = create_env(name, config).expect("built-in env").action_space();
    let action = WorldActionConfig::from_action_space(&space).expect("action config");
    let classes = class_names.unwrap_or_else(|| {
        env_entity_classes(name).expect("env classes").iter().map(|c| (*c).to_string()).collect()
    });
    (space, action, classes)
}

/// Save a seeded Omni fixture with a custom class count and optional names.
pub fn save_custom_tiny_omni(path: &Path, class_names: &[&str], num_classes: usize, seed: u64) {
    let action = WorldActionConfig::Discrete { num_actions: 4 };
    let mut cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], num_classes, 2, action);
    if !class_names.is_empty() {
        cfg = cfg.with_class_names(class_names.iter().map(|s| (*s).to_string()).collect());
    }
    write_omni(path, cfg, None, seed);
}

/// Save a seeded V2 nano detector with the supplied classes and canvas size.
pub fn save_tiny_v2_model(path: &Path, classes: &[&str], imgsz: u32, seed: u64) {
    let cfg = folo_vision::FoloV2Config::new("n", classes.len()).unwrap();
    let mut m = folo_vision::FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(classes.iter().map(|c| (*c).into()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.save(path).unwrap();
}

/// Save matching 128px latent Omni and four-channel VAE checkpoints.
pub fn save_tiny_latent_omni_and_vae(
    omni_path: &Path,
    vae_path: &Path,
    env_name: Option<&str>,
    class_names: Option<Vec<String>>,
    seed: u64,
) {
    let vae = save_tiny_vae(vae_path, seed + 100, 0.5);
    let vc = vae.config();
    let size = 32 * vc.downsample;
    let (space, action, classes) = match env_name {
        Some(name) => {
            let (sp, act, cls) = environment(name, size, None, class_names);
            (Some(sp), act, cls)
        }
        None => (None, WorldActionConfig::Discrete { num_actions: 4 }, class_names.unwrap_or_default()),
    };
    let mut cfg = OmniModelConfig::new(OmniScale::TinyTest, [size; 2], classes.len().max(1), 2, action)
        .with_latent(vc.latent_channels, vc.downsample)
        .with_class_names(classes);
    if space.is_some() {
        cfg = cfg.with_reward_done(true);
    }
    write_omni(omni_path, cfg, space, seed);
    let fp = folo_omni::vae_fingerprint(&vae).unwrap().to_string();
    insert_meta_keys(omni_path, &[("folo.omni.vae_latent_scale", "0.5"), ("folo.omni.vae_fingerprint", &fp)]);
}

/// Differences from the default seeded Omni checkpoint.
#[derive(Default)]
pub struct OmniOptions {
    pub continuous: bool,
    pub omit_action_space: bool,
    pub object_prior: bool,
    pub classes: Option<Vec<String>>,
}

/// Save a two-frame Omni checkpoint, returning the actual action space even for legacy metadata.
pub fn save_tiny_omni(
    path: &Path,
    env: &str,
    seed: u64,
    opts: OmniOptions,
) -> (OmniModelConfig, ActionSpace) {
    let (space, action, classes) = environment(env, 32, Some(opts.continuous), opts.classes);
    let mut cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], classes.len(), 2, action)
        .with_class_names(classes)
        .with_reward_done(true);
    if opts.object_prior {
        cfg = cfg.with_object_prior(true);
    }
    let cfg = write_omni(path, cfg, (!opts.omit_action_space).then(|| space.clone()), seed);
    (cfg, space)
}

/// Save a seeded tiny Omni actor-critic policy matching `mcfg` and `space`.
pub fn save_tiny_policy(path: &Path, mcfg: &OmniModelConfig, space: &ActionSpace, seed: u64) {
    let ac_cfg = folo_omni::OmniActorCriticConfig::for_model(mcfg).with_hidden_dim(16).with_num_critics(1);
    let ac =
        folo_omni::OmniActorCritic::new(ac_cfg, &mut folo_core::rng::Rng::seed(seed)).expect("tiny policy");
    folo_omni::save_omni_actor_critic(path, &ac, space, None).expect("save tiny policy");
}

/// Save the standard four-channel VAE for latent tests.
pub fn save_tiny_vae(path: &Path, seed: u64, latent_scale: f32) -> folo_world::WorldVae {
    save_vae(path, seed, latent_scale, 4, 4)
}

/// Save a deterministic VAE, retaining the model for fingerprint checks.
pub fn save_vae(
    path: &Path,
    seed: u64,
    latent_scale: f32,
    channels: usize,
    downsample: usize,
) -> folo_world::WorldVae {
    let cfg = folo_world::WorldVaeConfig::new(channels, downsample)
        .with_base_channels(8)
        .with_groups(4)
        .with_latent_scale(latent_scale);
    let vae =
        folo_world::WorldVae::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).expect("tiny WorldVae");
    folo_world::save_world_vae(path, &vae, &folo_world::WorldVaeMeta::new(cfg).unwrap(), None)
        .expect("save WorldVae");
    vae
}

pub fn save_tiny_world(
    path: &Path,
    env_name: &str,
    continuous: bool,
    latent_channels: Option<usize>,
    reward_done: bool,
    seed: u64,
) {
    use folo_nn::Module;
    let (space, act, _) = environment(env_name, 32, Some(continuous), Some(vec![]));
    let mut cfg = folo_world::WorldModelConfig::new(folo_world::WorldScale::TinyTest, [32, 32], 2, act)
        .with_reward_done(reward_done);
    if let Some(ch) = latent_channels {
        cfg = cfg.with_latent_channels(ch);
    }
    let model = folo_world::FlowWorldModel::new(cfg.clone(), &mut folo_core::rng::Rng::seed(seed)).unwrap();
    let mut rng = folo_core::rng::Rng::seed(seed.wrapping_add(73));
    {
        let _g = folo_core::no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("reward_done_head.") {
                p.copy_from(&folo_core::Tensor::randn(p.dims(), 0.0, 0.12, &mut rng)).unwrap();
            }
        }
    }
    let meta = folo_world::WorldWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
    folo_world::save_world_weights(path, &model, &meta, None).unwrap();
}
