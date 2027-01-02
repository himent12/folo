//! Delayed cue recall, 2-step BPTT finite-diff checks, and GPU memory rollout fixtures for
//! ConvGRU and DeltaNet.
#![allow(dead_code)]

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{
    Action, ActionSpace, EpisodeTransitions, FrameNormalize, InMemoryEpisode, InMemoryWorldDataset,
    SequenceLoader, SequenceLoaderConfig,
};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig,
    WorldModelConfig, WorldOptimizerChoice, WorldTrainConfig, WorldTrainer,
    sample_next_frame_from_noise_with_memory,
};

use crate::common::{
    assert_all_grads_finite, assert_close, assert_finite_diff_1d, copy_module_tensors, f32s,
    flow_without_cfg_dropout, t_u32, tiny_train_cfg, to_dev,
};

#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn assert_cell_2step_bptt_fd<M: Module>(
    cell: &M,
    feat_shape: [usize; 4],
    feat_std: f32,
    state_shape: [usize; 4],
    state_label: &str,
    label: &str,
    rng: &mut Rng,
    forward: impl Fn(&Tensor, &Tensor) -> (Tensor, Tensor),
) {
    let (f1, f2, s_in, wf, ws) = (
        Tensor::randn(feat_shape, 0.0, feat_std, rng).requires_grad_(),
        Tensor::randn(feat_shape, 0.0, feat_std, rng).requires_grad_(),
        Tensor::randn(state_shape, 0.0, 0.4, rng).requires_grad_(),
        Tensor::randn(feat_shape, 0.0, 0.5, rng),
        Tensor::randn(state_shape, 0.0, 0.5, rng),
    );
    let eval = |a: &Tensor, b: &Tensor, s: &Tensor| {
        let (y1, s1) = forward(a, s);
        let (y2, s2) = forward(b, &s1);
        y1.mul(&wf)
            .unwrap()
            .sum_all()
            .unwrap()
            .add(&y2.mul(&wf).unwrap().sum_all().unwrap())
            .unwrap()
            .add(&s2.mul(&ws).unwrap().sum_all().unwrap())
            .unwrap()
    };
    let grads = eval(&f1, &f2, &s_in).backward().unwrap();
    assert_all_grads_finite(cell, &grads, Some(1e-6), label);
    for (tag, target, is_s) in [(state_label, &s_in, true), ("f1", &f1, false)] {
        assert_finite_diff_1d(
            &f32s(target),
            &f32s(grads.get(target).unwrap()),
            1e-3,
            5e-3,
            2e-2,
            8,
            tag,
            |v| {
                let t = Tensor::from_vec(v, target.dims()).unwrap();
                (if is_s {
                    eval(&f1.detach(), &f2.detach(), &t)
                } else {
                    eval(&t, &f2.detach(), &s_in.detach())
                })
                .item::<f32>()
                .unwrap()
            },
        );
    }
}

pub fn delayed_cue_dataset(
    size: u32,
    second_action: &str,
) -> (Arc<InMemoryWorldDataset>, Image, Image, Image) {
    let (red, blue, gray) = (
        Image::new(size, size, [230, 30, 30]),
        Image::new(size, size, [30, 30, 230]),
        Image::new(size, size, [128, 128, 128]),
    );
    let mk = |id: &str, cue: &Image| InMemoryEpisode {
        id: id.into(),
        frames: [0, 1, 1, 1, 1, 1, 1, 0, 1, 1]
            .into_iter()
            .map(|k| if k == 0 { cue.clone() } else { gray.clone() })
            .collect(),
        transitions: EpisodeTransitions {
            actions_discrete: vec![0, 0, 0, 0, 0, 0, 1, 0, 0],
            actions_continuous: Vec::new(),
            rewards: None,
            dones: None,
        },
        meta_json: None,
    };
    let ds = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["step".into(), second_action.into()] },
        fps: 10.0,
        resolution: [size, size],
        has_rewards: false,
        has_dones: false,
        episodes: vec![mk("red_0", &red), mk("blue_0", &blue)],
    });
    (ds, red, blue, gray)
}

fn frame_mse(pred: &Image, target: &Image) -> f64 {
    pred.data.iter().zip(&target.data).map(|(&a, &b)| ((a as f64 - b as f64) / 255.0).powi(2)).sum::<f64>()
        / pred.data.len() as f64
}

fn rb_diff(img: &Image) -> f32 {
    let (r, b) = img
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .fold((0.0f32, 0.0f32), |(rs, bs), p| (rs + p[0] as f32, bs + p[2] as f32));
    (r - b) / (img.width * img.height) as f32
}

/// Noise draws each recall is averaged over: every step starts from pure noise.
const NOISE_DRAWS: u64 = 4;

/// Mean MSE of the revealed frame, its PSNR, and the mean red - blue gaps after a red and after a blue cue.
pub fn eval_delayed_cue(model: &FlowWorldModel, red: &Image, blue: &Image) -> (f64, f64, f32, f32) {
    let clone_m = model.clone_structure(1).unwrap();
    copy_module_tensors(&clone_m, model);
    let mut eng = RolloutEngine::new(clone_m, SampleConfig::new(OdeSolver::Euler, 1), 9001).unwrap();
    let (mut mse_sum, mut rb) = (0.0, [0.0f32; 2]);
    for (draw, (i, cue)) in (0..NOISE_DRAWS).flat_map(|d| [(d, (0, red)), (d, (1, blue))]) {
        eng.reset_frames(std::slice::from_ref(cue), Some(9001 + draw)).unwrap();
        let mut pred7 = None;
        for step in 0..7 {
            let out = eng.step(&Action::Discrete(if step == 6 { 1 } else { 0 })).unwrap();
            if step == 6 {
                pred7 = Some(out.frame_image().unwrap());
            }
        }
        let p = pred7.unwrap();
        mse_sum += frame_mse(&p, cue);
        rb[i] += rb_diff(&p) / NOISE_DRAWS as f32;
    }
    let mse = mse_sum / (2 * NOISE_DRAWS) as f64;
    (mse, if mse <= 1e-12 { 100.0 } else { -10.0 * mse.log10() }, rb[0], rb[1])
}

pub fn train_delayed_cue(
    ds: &Arc<InMemoryWorldDataset>,
    model: WorldModelConfig,
    epochs: u32,
) -> FlowWorldModel {
    let mut tr = delayed_cue_trainer(ds, model, epochs);
    tr.train().unwrap();
    tr.into_model()
}

/// Train a model with memory until it recalls the cue, both in a rollout and from its memory alone
/// ([`memory_swap`]), and fail if it does not within 250 epochs. `stateless` is [`eval_delayed_cue`] of a model
/// without memory, `shape` the memory's.
///
/// No fixed number of epochs would do. Without memory the best guess is the mean of both cues, and how long training
/// stays there depends on the last bit of the gradients: noise of 1 ULP moves the way out by dozens of epochs, and
/// for a while after it a step can still undo what was learned. The cue is not in the model's input when it is
/// revealed, so a model whose memory does not work cannot pass at any epoch.
#[track_caller]
pub fn assert_learns_recall(
    (ds, red, blue, gray): &(Arc<InMemoryWorldDataset>, Image, Image, Image),
    model: WorldModelConfig,
    stateless: (f64, f64, f32, f32),
    shape: [usize; 4],
) {
    const EPOCHS: u32 = 250;
    let mut tr = delayed_cue_trainer(ds, model, EPOCHS);
    let loader = SequenceLoader::new(
        ds.clone(),
        SequenceLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 9,
            size: [8, 8],
            u8_frames: false,
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            seed: 42,
            ..Default::default()
        },
    )
    .unwrap();
    let mut last = String::from("the loss never fell below 0.01");
    for batch in (0..EPOCHS).flat_map(|epoch| loader.epoch(epoch)) {
        tr.model().train();
        // A model that ignores its memory stays at 0.046.
        if tr.step_batch(&batch.unwrap()).unwrap().flow >= 0.01 {
            continue;
        }
        let (mse, psnr, r, b) = eval_delayed_cue(tr.model(), red, blue);
        last = format!("mse {mse} (stateless {}), red {r}, blue {b}", stateless.0);
        if mse < stateless.0 * 0.5 && psnr > stateless.1 + 3.0 && r > 60.0 && b < -60.0 {
            match memory_swap(tr.model(), red, blue, gray, shape) {
                Ok(()) => return,
                Err(swap) => last = format!("{last}; {swap}"),
            }
        }
    }
    panic!("no recall after {EPOCHS} epochs: {last}");
}

fn delayed_cue_trainer(ds: &Arc<InMemoryWorldDataset>, model: WorldModelConfig, epochs: u32) -> WorldTrainer {
    let cfg = WorldTrainConfig {
        model,
        flow: FlowObjectiveConfig {
            t_zero_prob: 1.0,
            x1_loss_weighting: true,
            l1_loss_weight: 0.0,
            edge_loss_weight: 0.0,
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            ..Default::default()
        },
        optimizer: WorldOptimizerChoice::MuSgd,
        epochs,
        batch_size: 2,
        lr0: 7e-2,
        lrf: 0.2,
        weight_decay: 0.0,
        warmup_iters: 2,
        bptt_steps: 9,
        use_ema: false,
        seed: 42,
        ..tiny_train_cfg(8, 2, 2, epochs)
    };
    WorldTrainer::new(cfg, ds.clone(), None).unwrap()
}

/// Whether the memory alone decides what is recalled: the same gray context, action and noise must give red with the
/// memory of a red cue, blue with that of a blue one, and neither without memory.
fn memory_swap(
    model: &FlowWorldModel,
    red: &Image,
    blue: &Image,
    gray: &Image,
    shape: [usize; 4],
) -> Result<(), String> {
    model.eval();
    let _ng = no_grad();
    let scfg = SampleConfig::new(OdeSolver::Euler, 1);
    let noise = |rng: &mut Rng| Tensor::randn([1, 3, 8, 8], 0.0, 1.0, rng);
    // No action precedes the first step: 2 is the null token, as in training and rollouts.
    let (a_first, a_cor, a_rev) = (t_u32(&[2, 0], [1, 2]), t_u32(&[0, 0], [1, 2]), t_u32(&[0, 1], [1, 2]));
    let to_ctx = |imgs: &[Image]| {
        folo_world::images_to_context_tensor(imgs, 2, [8, 8], Device::Cpu, DType::F32).unwrap()
    };
    let ctx_gg = to_ctx(&[gray.clone(), gray.clone()]);
    let harvest = |cue: &Image, rng: &mut Rng| {
        let (c0, c1) = (to_ctx(std::slice::from_ref(cue)), to_ctx(&[cue.clone(), gray.clone()]));
        let mut h = None;
        for step in 0..6 {
            let (ctx, act) = match step {
                0 => (&c0, &a_first),
                1 => (&c1, &a_cor),
                _ => (&ctx_gg, &a_cor),
            };
            h = sample_next_frame_from_noise_with_memory(model, ctx, act, &noise(rng), h.as_ref(), &scfg)
                .unwrap()
                .memory;
        }
        h.unwrap()
    };
    let eval_h = |h: &Tensor, z0: &Tensor| {
        let img = folo_world::neg_one_tensor_to_image(
            &sample_next_frame_from_noise_with_memory(model, &ctx_gg, &a_rev, z0, Some(h), &scfg)
                .unwrap()
                .frame,
        )
        .unwrap();
        let rb = rb_diff(&img);
        (img, rb)
    };
    // Red - blue gaps with the red and the blue memory, and the errors with them and without any.
    let (mut cr, mut cb, mut mse, mut mse_zero) = (0.0, 0.0, 0.0, 0.0);
    for draw in 0..NOISE_DRAWS {
        let rng = &mut Rng::seed(707 + draw);
        let (hr, hb, z0) = (harvest(red, rng), harvest(blue, rng), noise(rng));
        let ((ir, r), (ib, b), (iz, _)) =
            (eval_h(&hr, &z0), eval_h(&hb, &z0), eval_h(&Tensor::zeros(shape), &z0));
        cr += r / NOISE_DRAWS as f32;
        cb += b / NOISE_DRAWS as f32;
        mse += frame_mse(&ir, red) + frame_mse(&ib, blue);
        mse_zero += frame_mse(&iz, red) + frame_mse(&iz, blue);
    }
    if cr > 60.0 && cb < -60.0 && (cr - cb) > 140.0 && mse < 0.25 * mse_zero {
        return Ok(());
    }
    Err(format!("counterfactual swap: cr={cr}, cb={cb}, mse {mse} vs {mse_zero} without memory"))
}

pub struct BpttBatch {
    pub objective: FlowObjective,
    pub frames: [Tensor; 2],
    pub contexts: [Tensor; 2],
    pub actions: [Tensor; 2],
}

impl BpttBatch {
    pub fn new(size: usize, rng: &mut Rng, actions: [[u32; 4]; 2]) -> Self {
        Self {
            objective: flow_without_cfg_dropout(0.0),
            frames: std::array::from_fn(|_| Tensor::randn([2, 3, size, size], 0.0, 0.5, rng)),
            contexts: std::array::from_fn(|_| Tensor::randn([2, 6, size, size], 0.0, 0.5, rng)),
            actions: actions.map(|a| t_u32(&a, [2, 2])),
        }
    }

    pub fn backward(&self, model: &FlowWorldModel, dev: Device, seed: u64) -> (Tensor, folo_core::Grads) {
        let mut rng = Rng::seed(seed);
        let mut step = |i: usize, prev: Option<&Tensor>| {
            self.objective
                .compute_loss_with_memory(
                    model,
                    &to_dev(&self.frames[i], dev),
                    &to_dev(&self.contexts[i], dev),
                    &to_dev(&self.actions[i], dev),
                    None,
                    None,
                    prev,
                    &mut rng,
                )
                .unwrap()
        };
        let (l0, h0) = step(0, None);
        let (l1, h1) = step(1, h0.as_ref());
        (h1.unwrap(), l0.total.add(&l1.total).unwrap().mul_scalar(0.5).unwrap().backward().unwrap())
    }

    #[track_caller]
    pub fn assert_gpu_parity(
        &self,
        cpu: &FlowWorldModel,
        gpu: &FlowWorldModel,
        dev: Device,
        seed: u64,
        grad_tol: f32,
    ) {
        let (h1c, gc) = self.backward(cpu, Device::Cpu, seed);
        let (h1g, gg) = self.backward(gpu, dev, seed);
        assert_close(&h1g, &h1c, 3e-3, 3e-3, "gpu bptt h1");
        for ((n, pc), (_, pg)) in cpu.named_parameters().into_iter().zip(gpu.named_parameters()) {
            if n.starts_with("mid.memory.") {
                assert_close(gg.get(&pg).unwrap(), gc.get(&pc).unwrap(), grad_tol, grad_tol, &n);
            }
        }
    }
}

#[track_caller]
pub fn assert_gpu_memory_rollout(
    cpu: &mut RolloutEngine<FlowWorldModel>,
    gpu: &mut RolloutEngine<FlowWorldModel>,
    init_ctx: Tensor,
    seed: u64,
    actions: [u32; 4],
) {
    cpu.reset_tensor(init_ctx.clone(), Some(seed)).unwrap();
    gpu.reset_tensor(init_ctx, Some(seed)).unwrap();
    for a in actions {
        let (sc, sg) = (cpu.step(&Action::Discrete(a)).unwrap(), gpu.step(&Action::Discrete(a)).unwrap());
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, "gpu frame");
        assert_close(
            gpu.state().memory.as_ref().unwrap(),
            cpu.state().memory.as_ref().unwrap(),
            5e-3,
            5e-3,
            "gpu mem",
        );
    }
    assert!(gpu.plan_replays() >= 2, "refusal={:?}", gpu.plan_refusal());
}
