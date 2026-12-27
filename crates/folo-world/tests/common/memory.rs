//! Delayed cue recall, 2-step BPTT finite-diff checks, and GPU memory rollout fixtures for
//! ConvGRU and DeltaNet.
#![allow(dead_code)]

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig,
    WorldModelConfig, WorldOptimizerChoice, WorldTrainConfig, WorldTrainer,
    sample_next_frame_from_noise_with_memory,
};

use super::asserts::{assert_all_grads_finite, assert_close, assert_finite_diff_1d};
use super::builders::{copy_module_tensors, flow_without_cfg_dropout, t_u32};
use super::train::tiny_train_cfg;

/// Builds the 2-episode delayed-cue dataset (`red_0`, `blue_0`) with a 6-step gray corridor.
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

/// Evaluates delayed-cue recall MSE, PSNR, and red-minus-blue channel contrast for both cues.
pub fn eval_delayed_cue(model: &FlowWorldModel, red: &Image, blue: &Image) -> (f64, f64, f32, f32) {
    let clone_m = model.clone_structure(1).unwrap();
    copy_module_tensors(&clone_m, model);
    let mut eng = RolloutEngine::new(clone_m, SampleConfig::new(OdeSolver::Euler, 1), 9001).unwrap();
    let (mut mse_sum, mut rb) = (0.0, [0.0f32; 2]);
    for (i, cue) in [red, blue].iter().enumerate() {
        eng.reset_frames(std::slice::from_ref(*cue), Some(9001)).unwrap();
        let mut pred7 = None;
        for step in 0..7 {
            let out = eng.step(&Action::Discrete(if step == 6 { 1 } else { 0 })).unwrap();
            if step == 6 {
                pred7 = Some(out.frame_image().unwrap());
            }
        }
        let p = pred7.unwrap();
        mse_sum += frame_mse(&p, cue);
        rb[i] = rb_diff(&p);
    }
    let mse = mse_sum * 0.5;
    (mse, if mse <= 1e-12 { 100.0 } else { -10.0 * mse.log10() }, rb[0], rb[1])
}

/// Trains a `FlowWorldModel` on the delayed-cue task with `MuSgd` and `bptt_steps = 9`.
pub fn train_delayed_cue(
    ds: &Arc<InMemoryWorldDataset>,
    model: WorldModelConfig,
    epochs: u32,
) -> FlowWorldModel {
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
    let mut tr = WorldTrainer::new(cfg, ds.clone(), None).unwrap();
    tr.train().unwrap();
    tr.into_model()
}

/// Pure-memory counterfactual control: keeps context gray and swaps only the harvested recurrent state.
#[track_caller]
pub fn assert_memory_swap(
    model: &FlowWorldModel,
    red: &Image,
    blue: &Image,
    gray: &Image,
    shape: [usize; 4],
) {
    model.eval();
    let _ng = no_grad();
    let (scfg, z0) =
        (SampleConfig::new(OdeSolver::Euler, 1), Tensor::randn([1, 3, 8, 8], 0.0, 1.0, &mut Rng::seed(707)));
    let (a_cor, a_rev) = (t_u32(&[0, 0], [1, 2]), t_u32(&[0, 1], [1, 2]));
    let to_ctx = |imgs: &[Image]| {
        folo_world::images_to_context_tensor(imgs, 2, [8, 8], Device::Cpu, DType::F32).unwrap()
    };
    let ctx_gg = to_ctx(&[gray.clone(), gray.clone()]);
    let harvest = |cue: &Image| {
        let (c0, c1) = (to_ctx(std::slice::from_ref(cue)), to_ctx(&[cue.clone(), gray.clone()]));
        let mut h = None;
        for step in 0..6 {
            let ctx = match step {
                0 => &c0,
                1 => &c1,
                _ => &ctx_gg,
            };
            h = sample_next_frame_from_noise_with_memory(model, ctx, &a_cor, &z0, h.as_ref(), &scfg)
                .unwrap()
                .memory;
        }
        h.unwrap()
    };
    let eval_h = |h: &Tensor| {
        let img = folo_world::neg_one_tensor_to_image(
            &sample_next_frame_from_noise_with_memory(model, &ctx_gg, &a_rev, &z0, Some(h), &scfg)
                .unwrap()
                .frame,
        )
        .unwrap();
        let rb = rb_diff(&img);
        (img, rb)
    };
    let ((ir, cr), (ib, cb), (iz, _)) =
        (eval_h(&harvest(red)), eval_h(&harvest(blue)), eval_h(&Tensor::zeros(shape)));
    assert!(cr > 60.0 && cb < -60.0 && (cr - cb) > 140.0, "counterfactual swap: cr={cr}, cb={cb}");
    assert!(
        0.5 * (frame_mse(&ir, red) + frame_mse(&ib, blue))
            < 0.25 * 0.5 * (frame_mse(&iz, red) + frame_mse(&iz, blue))
    );
}

/// Runs a 2-step BPTT parameter gradient & central finite-difference input check on any recurrent cell.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn assert_memory_cell_bptt_grad_check<M: Module>(
    cell: &M,
    f_shape: [usize; 4],
    s_shape: [usize; 4],
    f_std: f32,
    rng: &mut Rng,
    state_label: &str,
    forward_fn: impl Fn(&M, &Tensor, &Tensor) -> (Tensor, Tensor),
) {
    let f1 = Tensor::randn(f_shape, 0.0, f_std, rng).requires_grad_();
    let f2 = Tensor::randn(f_shape, 0.0, f_std, rng).requires_grad_();
    let s_in = Tensor::randn(s_shape, 0.0, 0.4, rng).requires_grad_();
    let wf = Tensor::randn(f_shape, 0.0, 0.5, rng);
    let ws = Tensor::randn(s_shape, 0.0, 0.5, rng);
    let eval = |a: &Tensor, b: &Tensor, s: &Tensor| {
        let (y1, s1) = forward_fn(cell, a, s);
        let (y2, s2) = forward_fn(cell, b, &s1);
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
    assert_all_grads_finite(cell, &grads, true, state_label);
    for (label, target, is_state) in [(state_label, &s_in, true), ("f1", &f1, false)] {
        let ana = grads.get(target).unwrap().to_vec::<f32>().unwrap();
        let base = target.detach().to_vec::<f32>().unwrap();
        let dims = target.dims().to_vec();
        assert_finite_diff_1d(&base, &ana, 1e-3, 5e-3, 2e-2, 8, label, |vals| {
            let t = Tensor::from_vec(vals, dims.clone()).unwrap();
            if is_state {
                eval(&f1.detach(), &f2.detach(), &t).item::<f32>().unwrap()
            } else {
                eval(&t, &f2.detach(), &s_in.detach()).item::<f32>().unwrap()
            }
        });
    }
}

/// Two-step BPTT batch fixture whose frames/contexts share one RNG stream (both frames drawn first).
pub struct BpttBatch {
    /// Flow objective with CFG dropout disabled.
    pub objective: FlowObjective,
    /// Target frames `[t=0, t=1]`.
    pub frames: [Tensor; 2],
    /// Context stacks `[t=0, t=1]`.
    pub contexts: [Tensor; 2],
    /// Action histories `[t=0, t=1]`.
    pub actions: [Tensor; 2],
}

impl BpttBatch {
    /// Draws a deterministic 2-step batch of resolution `size x size`.
    pub fn new(size: usize, rng: &mut Rng, actions: [[u32; 4]; 2]) -> Self {
        Self {
            objective: flow_without_cfg_dropout(0.0),
            frames: std::array::from_fn(|_| Tensor::randn([2, 3, size, size], 0.0, 0.5, rng)),
            contexts: std::array::from_fn(|_| Tensor::randn([2, 6, size, size], 0.0, 0.5, rng)),
            actions: actions.map(|a| t_u32(&a, [2, 2])),
        }
    }

    /// Runs 2-step BPTT forward + backward on `dev` and returns `(h1, grads)`.
    pub fn backward(&self, model: &FlowWorldModel, dev: Device, seed: u64) -> (Tensor, folo_core::Grads) {
        let mut rng = Rng::seed(seed);
        let on_device = |t: &Tensor| if dev.is_cpu() { t.clone() } else { t.to_device(dev).unwrap() };
        let mut step = |i: usize, prev: Option<&Tensor>| {
            self.objective
                .compute_loss_with_memory(
                    model,
                    &on_device(&self.frames[i]),
                    &on_device(&self.contexts[i]),
                    &on_device(&self.actions[i]),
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

    /// Asserts CPU vs GPU parity for `h1` and all `mid.memory.*` parameter gradients.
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

/// Steps CPU and GPU recurrent `RolloutEngine`s over `actions` and asserts frame/memory parity + replays.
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
