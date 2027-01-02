//! Shared model, config, image, detection, pyramid, RL actor-critic, and `.folo` IO fixtures.

use std::collections::BTreeMap;
use std::path::Path;

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace, DoneFlag, FrameBox, env_entity_classes};
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, safetensors, write_weights_any};
use folo_nn::{Module, TensorKind};
use folo_omni::{
    FoloOmniModel, FuturePyramid, LatentOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig,
    OmniObjectiveConfig, OmniPerceptionContext, OmniRlEpisode, OmniRlFeatureMode, OmniScale, OmniWeightsMeta,
    load_omni_weights_from_bytes, omni_task_kind, save_omni_weights, write_omni_weights_to_bytes,
};
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, SymlogTwoHot, WorldActionConfig, WorldVae, WorldVaeConfig};

use super::{to_dev_eval, with_named_params};

pub fn tiny_cfg(w: usize, h: usize, nc: usize, ctx_len: usize) -> OmniModelConfig {
    tiny_disc_cfg([w, h], nc, ctx_len, 5)
}

pub fn tiny_disc_cfg(hw: [usize; 2], nc: usize, ctx_len: usize, num_actions: usize) -> OmniModelConfig {
    OmniModelConfig::new(OmniScale::TinyTest, hw, nc, ctx_len, WorldActionConfig::Discrete { num_actions })
}

pub fn arena_classes() -> Vec<String> {
    env_entity_classes("arena").expect("arena classes").iter().map(|s| (*s).to_string()).collect()
}

pub fn tiny_arena_model_cfg(context_len: usize, memory_channels: usize) -> OmniModelConfig {
    let classes = arena_classes();
    tiny_disc_cfg([32, 32], classes.len(), context_len, 9)
        .with_class_names(classes)
        .with_memory_channels(memory_channels)
}

pub fn tiny_latent_arena_cfg() -> OmniModelConfig {
    let classes = arena_classes();
    tiny_disc_cfg([128, 128], classes.len(), 2, 9)
        .with_class_names(classes)
        .with_latent(4, 4)
        .with_reward_done(true)
}

pub fn disc_act(num_actions: usize) -> WorldActionConfig {
    WorldActionConfig::Discrete { num_actions }
}

pub fn cont_act(dim: usize) -> WorldActionConfig {
    WorldActionConfig::Continuous { dim }
}

pub fn disc_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

pub fn cont_space(dim: usize, lo: f32, hi: f32) -> ActionSpace {
    ActionSpace::Continuous {
        dim,
        low: vec![lo; dim],
        high: vec![hi; dim],
        names: (0..dim).map(|i| format!("c{i}")).collect(),
    }
}

pub fn disc_acts(ids: &[u32]) -> Vec<Action> {
    ids.iter().copied().map(Action::Discrete).collect()
}

pub fn neural_obj() -> Vec<OmniPlanObjective> {
    vec![OmniPlanObjective::NeuralReward { weight: 1.0 }]
}

pub fn sample_euler(steps: usize, det: bool) -> SampleConfig {
    SampleConfig::new(OdeSolver::Euler, steps).with_deterministic_init(det)
}

pub fn nms_conf(conf: f32) -> NmsConfig {
    NmsConfig { conf, ..NmsConfig::default() }
}

pub fn nms_conf_iou(conf: f32, iou: f32) -> NmsConfig {
    NmsConfig { conf, iou, ..NmsConfig::default() }
}

pub fn nms_conf_iou_max(conf: f32, iou: f32, max_det: usize) -> NmsConfig {
    NmsConfig { conf, iou, max_det, ..NmsConfig::default() }
}

pub fn permissive_nms() -> NmsConfig {
    NmsConfig { conf: 0.01, iou: 0.5, max_det: 32, ..NmsConfig::default() }
}

pub fn det_xyxy(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
    Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
}

pub fn det_center(class: u32, score: f32, cx: f32, cy: f32, half: f32) -> Detection {
    det_xyxy(cx - half, cy - half, cx + half, cy + half, score, class)
}

pub fn mk_box(class_id: u32, cx: f32, cy: f32, w: f32, h: f32) -> FrameBox {
    FrameBox { class_id, cx, cy, w, h }
}

pub fn new_model(cfg: OmniModelConfig, seed: u64) -> FoloOmniModel {
    FoloOmniModel::new(cfg, &mut Rng::seed(seed)).unwrap()
}

pub fn perturb_zero_inits(model: &FoloOmniModel, rng: &mut Rng) {
    perturb_zero_inits_std(model, 0.15, true, rng);
}

fn perturb_zero_inits_std(model: &FoloOmniModel, std: f32, with_gate: bool, rng: &mut Rng) {
    with_named_params(model, |name, p| {
        if ["spatial_proj.", "cond_fc2.", "out_conv.", "film.proj."].iter().any(|k| name.contains(k))
            || (with_gate && (name.contains("fuse_out.") || name.ends_with(".gamma")))
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, std, rng)).unwrap();
        }
    });
}

/// Keep model initialization and perturbation on the same RNG stream as the test inputs.
pub fn perturbed_model(cfg: OmniModelConfig, rng: &mut Rng) -> FoloOmniModel {
    let model = FoloOmniModel::new(cfg, rng).unwrap();
    perturb_zero_inits(&model, rng);
    model
}

pub fn new_perturbed_model(cfg: OmniModelConfig, seed: u64) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    perturbed_model(cfg, &mut rng)
}

/// Clone a `FoloOmniModel`'s weights.
pub fn clone_w(base: &FoloOmniModel) -> FoloOmniModel {
    base.clone_weights().unwrap()
}

pub fn clone_eval_on(base: &FoloOmniModel, dev: Device, dt: DType) -> FoloOmniModel {
    let mut m = clone_w(base);
    if dt != DType::F32 {
        m.to_dtype(dt).unwrap();
    }
    to_dev_eval(m, dev)
}

pub fn clone_latent_on(omni: &FoloOmniModel, vae: &WorldVae, dev: Device, dt: DType) -> LatentOmniModel {
    let mut v = vae.clone_weights().unwrap();
    if dt != DType::F32 {
        v.to_dtype(dt).unwrap();
    }
    LatentOmniModel::new(clone_eval_on(omni, dev, dt), to_dev_eval(v, dev)).unwrap()
}

pub fn seed_rl_episode(shape: [usize; 3], fill: f32, continuous_dim: Option<usize>) -> OmniRlEpisode {
    let elems = 2 * shape[0] * shape[1] * shape[2];
    OmniRlEpisode {
        num_frames: 2,
        frame_shape: shape,
        frames: vec![fill; elems],
        actions_discrete: if continuous_dim.is_some() { Vec::new() } else { vec![0] },
        actions_continuous: continuous_dim.map_or_else(Vec::new, |d| vec![0.0; d]),
        rewards: Some(vec![0.0]),
        dones: vec![DoneFlag::Running],
    }
}

pub fn planar_rgb_f32(img: &Image, to_neg_one: bool) -> Vec<f32> {
    let plane = (img.width * img.height) as usize;
    let mut out = vec![0.0f32; 3 * plane];
    for c in 0..3 {
        for p in 0..plane {
            let b = img.data[p * 3 + c];
            out[c * plane + p] = if to_neg_one {
                if b == 255 { 1.0 } else { f32::from(b) * (2.0 / 255.0) - 1.0 }
            } else if b == 255 {
                1.0
            } else {
                f32::from(b) * (1.0 / 255.0)
            };
        }
    }
    out
}

pub fn freeze_model(model: &dyn Module) {
    for p in model.parameters() {
        p.set_requires_grad(false);
    }
}

pub fn zero_params(m: &dyn Module, pred: impl Fn(&str) -> bool) {
    with_named_params(m, |n, p| {
        if pred(n) {
            p.copy_from(&Tensor::zeros(p.dims())).unwrap();
        }
    });
}

pub fn clean_obj_cfg() -> OmniObjectiveConfig {
    OmniObjectiveConfig { context_noise_prob: 0.0, cfg_drop_prob: 0.0, ..OmniObjectiveConfig::default() }
}

pub fn zero_aux_obj_cfg() -> OmniObjectiveConfig {
    OmniObjectiveConfig {
        det_loss_weight: 0.0,
        future_feat_weight: 0.0,
        future_det_weight: 0.0,
        temporal_det_weight: 0.0,
        ..clean_obj_cfg()
    }
}

pub fn save_omni_euler(path: impl AsRef<Path>, model: &FoloOmniModel, steps: usize) {
    let meta = OmniWeightsMeta::new(model.config().clone(), OdeSolver::Euler, steps, None).unwrap();
    save_omni_weights(path, model, &meta, None).unwrap();
}

pub fn boost_cls_bias(model: &FoloOmniModel, val: f32) {
    with_named_params(model, |name, p| {
        if name.contains("detect_head.cls.") && name.ends_with(".out.bias") {
            folo_nn::init::constant_(p, val).unwrap();
        }
    });
}

pub fn corrupt_tensor_nan(model: &FoloOmniModel, pred: impl Fn(&str) -> bool) {
    let _ng = no_grad();
    let w = model.named_tensors().into_iter().find(|nt| pred(&nt.name)).expect("matching tensor").tensor;
    let nan_t = Tensor::full_with(w.dims(), f64::NAN, w.dtype(), w.device()).unwrap();
    w.copy_from(&nan_t).unwrap();
}

pub fn perturb_bn_and_gamma(m: &dyn Module, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _ng = no_grad();
    for nt in m.named_tensors() {
        let n = nt.name.as_str();
        let f: fn(usize, &mut Rng) -> f32 = if n.ends_with(".bn.weight") {
            |i, r| if i % 2 == 0 { 0.7 } else { -1.2 } + 0.1 * r.next_f32()
        } else if n.ends_with(".bn.bias") {
            |_, r| 0.2 + (r.next_f32() - 0.5) * 0.8
        } else if n.ends_with(".bn.running_mean") {
            |_, r| (r.next_f32() - 0.5) * 1.1
        } else if n.ends_with(".bn.running_var") {
            |_, r| 0.25 + r.next_f32() * 2.0
        } else if n.ends_with(".gamma_id") {
            |i, _| 0.4 + (i % 4) as f32 * 0.3
        } else {
            continue;
        };
        let v: Vec<f32> = (0..nt.tensor.numel()).map(|i| f(i, &mut rng)).collect();
        nt.tensor.copy_from(&Tensor::from_vec(v, nt.tensor.dims()).unwrap()).unwrap();
    }
}

fn tiny_3cls_cfg(action: WorldActionConfig, context_len: usize, memory_channels: usize) -> OmniModelConfig {
    OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, context_len, action)
        .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
        .with_memory_channels(memory_channels)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true)
}

pub fn make_tiny_model(
    action: WorldActionConfig,
    context_len: usize,
    memory_channels: usize,
    o2o_head: bool,
    seed: u64,
) -> FoloOmniModel {
    let model = new_perturbed_model(
        tiny_3cls_cfg(action, context_len, memory_channels).with_o2o_head(o2o_head),
        seed,
    );
    model.eval();
    model
}

pub fn tiny_d4_vae(seed: u64) -> WorldVae {
    WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4), &mut Rng::seed(seed))
        .expect("tiny d4 WorldVae")
}

pub fn make_tiny_latent_model(seed: u64) -> LatentOmniModel {
    let mut rng = Rng::seed(seed);
    let vae = WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8), &mut rng).unwrap();
    let cfg = tiny_disc_cfg([128, 128], 3, 2, 4)
        .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
        .with_latent(4, 4)
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true);
    let omni = perturbed_model(cfg, &mut rng);
    let latent = LatentOmniModel::new(omni, vae).unwrap();
    latent.eval();
    latent
}

pub fn make_tiny_arena_model(seed: u64, context_len: usize) -> FoloOmniModel {
    let cfg = tiny_arena_model_cfg(context_len, 0)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = new_model(cfg, seed);
    perturb_zero_inits(&model, &mut Rng::seed(seed ^ 0x55AA));
    model
}

pub fn make_test_image(w: u32, h: u32, phase: u8) -> Image {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push(((x * 7 + phase as u32 * 19) & 0xFF) as u8);
            data.push(((y * 11 + phase as u32 * 31) & 0xFF) as u8);
            data.push((((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8);
        }
    }
    Image { width: w, height: h, data }
}

pub fn test_images(w: u32, h: u32, phases: &[u8]) -> Vec<Image> {
    phases.iter().map(|&p| make_test_image(w, h, p)).collect()
}

pub fn test_frames(w: u32, h: u32, count: u8) -> Vec<Image> {
    (0..count).map(|p| make_test_image(w, h, p)).collect()
}

pub fn black_image(w: u32, h: u32) -> Image {
    Image { width: w, height: h, data: vec![0u8; (w * h * 3) as usize] }
}

pub fn invalid_test_images(side: u32) -> [Image; 3] {
    [
        Image { width: 0, height: side, data: Vec::new() },
        Image { width: side, height: 0, data: Vec::new() },
        Image { width: side, height: side, data: vec![0u8; 10] },
    ]
}

pub fn make_calibrated_model(
    action: WorldActionConfig,
    ctx_len: usize,
    mem_ch: usize,
    seed: u64,
) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let model = FoloOmniModel::new(tiny_3cls_cfg(action, ctx_len, mem_ch), &mut rng).unwrap();
    perturb_zero_inits_std(&model, 0.015, false, &mut rng);
    model.eval();
    model
}

pub fn make_mem_gated_model(action: WorldActionConfig, seed: u64) -> FoloOmniModel {
    let model = new_perturbed_model(tiny_3cls_cfg(action, 2, 8).with_memory_object_gating(true), seed);
    model.eval();
    model
}

pub fn make_future_pyramid(b: usize, h_px: usize, w_px: usize, std: f32, rng: &mut Rng) -> FuturePyramid {
    let spec = OmniScale::TinyTest.spec();
    let mk = |c: usize, s: usize, r: &mut Rng| {
        if std == 0.0 {
            Tensor::zeros([b, c, h_px / s, w_px / s])
        } else {
            Tensor::randn([b, c, h_px / s, w_px / s], 0.0, std, r)
        }
    };
    FuturePyramid {
        f3: mk(spec.neck[0], 8, rng),
        f4: mk(spec.neck[1], 16, rng),
        f5: mk(spec.neck[2], 32, rng),
    }
}

pub fn fp_to_device(fp: &FuturePyramid, dev: Device, dt: DType) -> FuturePyramid {
    let mv = |t: &Tensor| t.to_dtype(dt).unwrap().to_device(dev).unwrap();
    FuturePyramid { f3: mv(&fp.f3), f4: mv(&fp.f4), f5: mv(&fp.f5) }
}

pub fn make_synthetic_ctx(cfg: &OmniModelConfig, batch: usize, rng: &mut Rng) -> OmniPerceptionContext {
    let spec = cfg.scale.spec();
    OmniPerceptionContext {
        n3: Tensor::randn([batch, spec.neck[0], 4, 4], 0.0, 0.4, rng),
        n4: Tensor::randn([batch, spec.neck[1], 2, 2], 0.0, 0.4, rng),
        n5: Tensor::randn([batch, spec.neck[2], 1, 1], 0.0, 0.4, rng),
        s3: Tensor::rand_uniform([batch, cfg.num_classes, 4, 4], 0.1, 0.9, rng),
        s4: Tensor::rand_uniform([batch, cfg.num_classes, 2, 2], 0.1, 0.9, rng),
        s5: Tensor::rand_uniform([batch, cfg.num_classes, 1, 1], 0.1, 0.9, rng),
        delta_n3: Tensor::randn([batch, spec.neck[0], 4, 4], 0.0, 0.3, rng),
        scene_vec: Tensor::randn([batch, 2 * spec.encoder[5]], 0.0, 0.4, rng),
    }
}

pub fn synthetic_ctx(n3: Tensor, s3: Tensor, delta_n3: Tensor, n5: Tensor) -> OmniPerceptionContext {
    let b = n3.dims()[0];
    OmniPerceptionContext {
        n4: n3.clone(),
        s4: s3.clone(),
        s5: s3.clone(),
        scene_vec: Tensor::zeros([b, 4]),
        n3,
        n5,
        s3,
        delta_n3,
    }
}

fn sized_ac_cfg(
    base: OmniActorCriticConfig,
    hidden: usize,
    layers: usize,
    critics: usize,
    bins: usize,
) -> OmniActorCriticConfig {
    base.with_hidden_dim(hidden)
        .with_num_layers(layers)
        .with_num_critics(critics)
        .with_twohot(SymlogTwoHot::new(bins, 10.0).unwrap())
}

pub fn small_ac_cfg(
    mcfg: &OmniModelConfig,
    hidden: usize,
    layers: usize,
    critics: usize,
    bins: usize,
) -> OmniActorCriticConfig {
    sized_ac_cfg(OmniActorCriticConfig::for_model(mcfg), hidden, layers, critics, bins)
}

pub fn small_sota_ac_cfg(
    mcfg: &OmniModelConfig,
    hidden: usize,
    layers: usize,
    critics: usize,
    bins: usize,
) -> OmniActorCriticConfig {
    sized_ac_cfg(OmniActorCriticConfig::sota_for_model(mcfg), hidden, layers, critics, bins)
}

pub fn small_mode_ac_cfg(
    mcfg: &OmniModelConfig,
    mode: OmniRlFeatureMode,
    hidden: usize,
    critics: usize,
) -> OmniActorCriticConfig {
    OmniActorCriticConfig::for_model_mode(mcfg, mode)
        .with_hidden_dim(hidden)
        .with_num_layers(1)
        .with_num_critics(critics)
}

pub fn new_ac(cfg: OmniActorCriticConfig, seed: u64) -> OmniActorCritic {
    OmniActorCritic::new(cfg, &mut Rng::seed(seed)).unwrap()
}

pub fn set_critic_bias_ends(m: &dyn Module, bins: usize, val: f32, split_first_lo: bool) {
    let _ng = no_grad();
    for nt in m.named_tensors() {
        if nt.name.ends_with(".out.bias") {
            let mut b = vec![0.0f32; nt.tensor.numel()];
            for ch in b.chunks_mut(bins) {
                if split_first_lo && nt.name.starts_with('1') {
                    ch[0] = val;
                } else {
                    *ch.last_mut().unwrap() = val;
                }
            }
            nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
        }
    }
}

pub fn make_perturbed_actor_critic(model: &FoloOmniModel, seed: u64, bias_val: f32) -> OmniActorCritic {
    let ac = new_ac(small_ac_cfg(model.config(), 24, 1, 2, 21), seed);
    set_critic_bias_ends(&ac.critics, 21, bias_val, false);
    ac.eval();
    ac
}

pub fn perturb_critic_out_weights(m: &dyn Module, std: f32, rng: &mut Rng) {
    let _ng = no_grad();
    for nt in m.named_tensors() {
        if nt.name.ends_with(".out.weight") {
            nt.tensor.copy_from(&Tensor::randn(nt.tensor.dims(), 0.0, std, rng)).unwrap();
        }
    }
}

struct DummyMapModule(Vec<(String, Tensor)>);
impl Module for DummyMapModule {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (name, tensor) in &self.0 {
            f(name, tensor, TensorKind::Parameter);
        }
    }
}

/// Write deliberately incomplete or malformed test weights without constructing a model.
pub fn write_raw_omni_bytes(meta: &OmniWeightsMeta, tensors: Vec<(String, Tensor)>) -> Vec<u8> {
    let fm = FileMetadata::from(
        CustomMetadata::new(omni_task_kind(), FileKind::Weights, meta.model.scale.as_str(), meta).unwrap(),
    );
    let mut buf = Vec::new();
    write_weights_any(&mut buf, &fm, &DummyMapModule(tensors)).unwrap();
    buf
}

pub fn roundtrip_omni_bytes(
    model: &FoloOmniModel,
    solver: OdeSolver,
    steps: usize,
    space: Option<ActionSpace>,
) -> (FoloOmniModel, OmniWeightsMeta) {
    let meta = OmniWeightsMeta::new(model.config().clone(), solver, steps, space).unwrap();
    let bytes = write_omni_weights_to_bytes(model, &meta, None).unwrap();
    load_omni_weights_from_bytes(bytes).unwrap()
}

pub fn unpack_safetensors(bytes: &[u8]) -> (BTreeMap<String, String>, Vec<(String, Tensor)>) {
    let file = safetensors::Container::parse(bytes).unwrap();
    let tensors = file
        .tensors
        .iter()
        .map(|ti| (ti.name.clone(), safetensors::decode(ti, file.data(bytes, ti)).unwrap()))
        .collect();
    (file.metadata.unwrap(), tensors)
}

pub fn pack_safetensors(md: &BTreeMap<String, String>, ts: &[(String, Tensor)]) -> Vec<u8> {
    let mut buf = Vec::new();
    safetensors::write(&mut buf, Some(md), ts).unwrap();
    buf
}

/// Build clamped `[-1, 1]` `(x1, ctx, act, mem)` 32x32 test tensors for joint/objective steps.
pub fn step_inputs(
    b: usize,
    ctx_len: usize,
    mem_ch: usize,
    rng: &mut Rng,
) -> (Tensor, Tensor, Tensor, Option<Tensor>) {
    let x1 = super::randn_clamped([b, 3, 32, 32], 0.5, rng);
    let ctx = super::randn_clamped([b, 3 * ctx_len, 32, 32], 0.5, rng);
    let act = super::t_u32(&(0..(b * ctx_len) as u32).collect::<Vec<_>>(), [b, ctx_len]);
    let mem = (mem_ch > 0).then(|| super::randn([b, mem_ch, 4, 4], 0.3, rng));
    (x1, ctx, act, mem)
}

/// Build one-box-per-lane normalized `FrameBox` lists from `(class_id, cx, cy, w, h)` tuples.
pub fn tiny_boxes(specs: &[(u32, f32, f32, f32, f32)]) -> Vec<Vec<folo_data::world::FrameBox>> {
    specs.iter().map(|&(c, cx, cy, w, h)| vec![super::mk_box(c, cx, cy, w, h)]).collect()
}
