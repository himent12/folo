//! Parallel loads and resumes: the same bits as one thread, tied tensors, and special values.

use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Grads, Tensor};
use folo_nn::io::*;
use folo_nn::optim::*;
use folo_nn::*;
use folo_test_support::TestDir;

use crate::common::in_threads;
use crate::{bits, classes, meta};

/// The size in bytes from which `folo-nn` copies in parallel (`PAR_BYTES` in `src/copy.rs`).
const PARALLEL_BYTES: usize = 1 << 20;

/// Named tensors.
struct Named(Vec<(String, Tensor)>);

impl Module for Named {
    fn visit_tensors(&self, visit: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.0.iter().for_each(|(n, t)| visit(n, t, TensorKind::Parameter));
    }
}

const SHAPES: [&[usize]; 8] =
    [&[64, 64, 3, 3], &[0, 3], &[1], &[31], &[300, 701], &[7, 1, 3], &[129], &[256, 257]];

fn filled(shape: &[usize], rng: &mut Rng) -> Tensor {
    let special =
        [-0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(1), f32::from_bits(0x7fc0_1234)];
    let mut v = Tensor::randn(shape, 0.0, 1.0, rng).to_vec::<f32>().unwrap();
    v.iter_mut().zip(special).for_each(|(v, s)| *v = s);
    Tensor::from_vec(v, shape).unwrap()
}

/// Tensors of [`SHAPES`], enough of them to be copied in parallel.
fn named(seed: Option<u64>) -> Named {
    let bytes: usize = SHAPES.iter().map(|s| 4 * s.iter().product::<usize>()).sum();
    assert!(bytes > PARALLEL_BYTES, "{bytes} bytes are loaded on one thread");
    let mut rng = Rng::seed(seed.unwrap_or(0));
    let tensor = |s: &[usize], rng: &mut Rng| if seed.is_some() { filled(s, rng) } else { Tensor::zeros(s) };
    Named(
        SHAPES
            .iter()
            .enumerate()
            .map(|(i, s)| (format!("m.{i}"), tensor(s, &mut rng).requires_grad_()))
            .collect(),
    )
}

fn all_bits(ts: &[(String, Tensor)]) -> Vec<(String, Vec<u32>)> {
    ts.iter().map(|(n, t)| (n.clone(), bits(t))).collect()
}

#[test]
fn parallel_load_matches_one_thread_and_the_source() {
    let src = named(Some(3));
    let mut file = Vec::new();
    write_weights(&mut file, &meta(FileKind::Weights, 3), &src).unwrap();
    let file = ModelFile::from_bytes(file).unwrap();
    let mut half = Vec::new();
    write_export(&mut half, &meta(FileKind::Weights, 3), src.0.clone(), FloatDType::F16).unwrap();
    let half = ModelFile::from_bytes(half).unwrap();
    let widened: Vec<_> = src
        .0
        .iter()
        .map(|(n, t)| (n.clone(), t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()))
        .collect();
    for threads in [1, 2, 5] {
        for (file, want) in [(&file, &src.0), (&half, &widened)] {
            let dst = named(None);
            let report =
                in_threads(threads, || file.load(&dst, &LoadOptions::strict(Purpose::Inference))).unwrap();
            assert_eq!(all_bits(&dst.0), all_bits(want), "{threads} threads");
            assert_eq!(report.loaded, src.0.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>());
            assert!(report.missing.is_empty() && report.skipped.is_empty());
        }
    }
}

#[test]
fn the_last_tied_tensor_wins_on_any_thread_count() {
    let mut rng = Rng::seed(5);
    let payload: Vec<(String, Tensor)> =
        (0..6).map(|i| (format!("m.{i}"), Tensor::randn([400, 500], 0.0, 1.0, &mut rng))).collect();
    let mut file = Vec::new();
    write_weights(&mut file, &meta(FileKind::Weights, 3), &Named(payload.clone())).unwrap();
    let file = ModelFile::from_bytes(file).unwrap();
    for threads in [1, 4] {
        let tied = Tensor::zeros([400, 500]);
        let dst = Named(payload.iter().map(|(n, _)| (n.clone(), tied.detach())).collect());
        in_threads(threads, || file.load(&dst, &LoadOptions::strict(Purpose::Training))).unwrap();
        assert_eq!(bits(&tied), bits(&payload[5].1), "{threads} threads");
    }
}

#[test]
fn parallel_resume_restores_every_state_tensor() {
    let groups =
        |m: &Named| vec![ParamGroup::new("decay", m.0.clone()).lr(1e-2).momentum(0.9).weight_decay(1e-3)];
    let optimizer = |kind: OptimKind, m: &Named| -> Box<dyn Optimizer> {
        match kind {
            OptimKind::Sgd => Box::new(Sgd::new(groups(m)).unwrap()),
            OptimKind::AdamW => Box::new(AdamW::new(groups(m)).unwrap()),
            OptimKind::MuSgd => Box::new(MuSgd::new(groups(m)).unwrap()),
        }
    };
    for kind in [OptimKind::Sgd, OptimKind::AdamW, OptimKind::MuSgd] {
        let model = named(Some(1));
        let ema = ModelEma::new(named(None), &model).unwrap();
        let mut opt = optimizer(kind, &model);
        // A throwaway step on zeros names the state tensors; then each gets its own values.
        let probe = named(None);
        let mut probe_opt = optimizer(kind, &probe);
        let mut grads = Grads::default();
        probe.0.iter().for_each(|(_, p)| grads.insert(p, Tensor::zeros(p.shape().clone())));
        probe_opt.step(&grads).unwrap();
        let mut rng = Rng::seed(9);
        let state: HashMap<String, Tensor> = probe_opt
            .state_tensors()
            .unwrap()
            .into_iter()
            .map(|(n, t)| (n, filled(t.dims(), &mut rng)))
            .collect();
        assert!(state.len() >= SHAPES.len(), "{kind:?} has no state for some parameters");
        opt.load_state(1, &state).unwrap();
        let mut schedule = LrSchedule::new(DecayKind::Linear, 2, 5, 0.1, 0.0, 0.0, 0.9).unwrap();
        schedule.advance();
        let (rng, train) = (RngState::default(), serde_json::json!({}));
        let (map, tensors) = checkpoint_contents(
            &meta(FileKind::Checkpoint, 3),
            &CheckpointParts {
                model: &model,
                ema: Some(&ema),
                optimizer: opt.as_ref(),
                schedule: &schedule,
                rng: &rng,
                epoch: 1,
                best: BestState::default(),
                train_config: &train,
            },
        )
        .unwrap();
        let mut bytes = Vec::new();
        safetensors::write(&mut bytes, Some(&map), &tensors).unwrap();
        let file = ModelFile::from_bytes(bytes).unwrap();
        for threads in [1, 4] {
            let m = named(None);
            let (mut o, mut e) = (optimizer(kind, &m), ModelEma::new(named(None), &m).unwrap());
            in_threads(threads, || file.resume(&m, o.as_mut(), Some(&mut e), Some(classes(3)))).unwrap();
            let label = format!("{kind:?}, {threads} threads");
            assert_eq!(all_bits(&m.0), all_bits(&model.0), "{label}: model");
            assert_eq!(all_bits(&e.module().0), all_bits(&ema.module().0), "{label}: ema");
            let restored = o.state_tensors().unwrap();
            assert_eq!(all_bits(&restored), all_bits(&opt.state_tensors().unwrap()), "{label}: state");
            restored.iter().for_each(|(n, t)| assert_eq!(bits(t), bits(&state[n]), "{label}: {n}"));
        }
    }
}

#[test]
fn ema_restore_from_its_own_tensors_does_not_block() {
    // Two EMA tensors restored from each other's storage: each copy reads what the other writes.
    let (a, b) = (Tensor::full([600, 600], 1.0), Tensor::full([600, 600], 2.0));
    let live = Named(vec![("a".into(), a), ("b".into(), b)]);
    let zeros = Named(["a", "b"].map(|n| (n.to_string(), Tensor::zeros([600, 600]))).into());
    let mut ema = ModelEma::new(zeros, &live).unwrap();
    let own: HashMap<String, Tensor> = ema.ema_tensors().into_iter().collect();
    let crossed = HashMap::from([("a".to_string(), own["b"].clone()), ("b".to_string(), own["a"].clone())]);
    let contract = EmaState::contract(&ema);
    in_threads(4, || ema.restore(&crossed, 3, contract)).unwrap();
    // In order: `a` takes `b`'s values, then `b` takes them back from `a`.
    for (n, t) in ema.ema_tensors() {
        assert_eq!((t.device(), t.to_vec::<f32>().unwrap()[0]), (Device::Cpu, 2.0), "{n}");
    }
}

#[test]
fn a_soup_has_the_same_bytes_on_any_thread_count() {
    let dir = TestDir::new("nn-parallel-soup");
    let inputs: Vec<_> = (0..3)
        .map(|i| {
            let mut rng = Rng::seed(i);
            let tensor = |s: &[usize], rng: &mut Rng| Tensor::randn(s, 0.0, 1.0, rng);
            let net = SHAPES.iter().enumerate().map(|(j, s)| (format!("m.{j}"), tensor(s, &mut rng)));
            let path = dir.join(format!("{i}.folo"));
            save_weights(&path, &meta(FileKind::Weights, 3), &Named(net.collect())).unwrap();
            (path, 1.0 + i as f32)
        })
        .collect();
    let soup = |threads| in_threads(threads, || soup_to_bytes(&inputs, &SoupOptions::default())).unwrap().0;
    assert!(soup(1) == soup(4), "the soup depends on the thread count");
}
