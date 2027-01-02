//! Parallel loads, resumes, tied tensors, self-aliasing EMA restore, and deterministic soups.

use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Grads, Tensor};
use folo_nn::io::*;
use folo_nn::optim::*;
use folo_nn::*;
use folo_test_support::TestDir;

use crate::common::in_threads;
use crate::{TensorModule, bits, classes, meta, mk_opt, rewrite, state_bits};

const PARALLEL_BYTES: usize = 1 << 20;
const SHAPES: [&[usize]; 8] =
    [&[64, 64, 3, 3], &[0, 3], &[1], &[31], &[300, 701], &[7, 1, 3], &[129], &[256, 257]];

fn filled(shape: &[usize], rng: &mut Rng) -> Tensor {
    let special =
        [-0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(1), f32::from_bits(0x7fc0_1234)];
    let mut v = Tensor::randn(shape, 0.0, 1.0, rng).to_vec::<f32>().unwrap();
    v.iter_mut().zip(special).for_each(|(v, s)| *v = s);
    Tensor::from_vec(v, shape).unwrap()
}

fn named(seed: Option<u64>) -> TensorModule {
    assert!(SHAPES.iter().map(|s| 4 * s.iter().product::<usize>()).sum::<usize>() > PARALLEL_BYTES);
    let mut rng = Rng::seed(seed.unwrap_or(0));
    let tensor = |s: &[usize], rng: &mut Rng| if seed.is_some() { filled(s, rng) } else { Tensor::zeros(s) };
    TensorModule::params(
        SHAPES.iter().enumerate().map(|(i, s)| (format!("m.{i}"), tensor(s, &mut rng).requires_grad_())),
    )
}

fn pair_bits(ts: &[(String, Tensor)]) -> Vec<(String, Vec<u32>)> {
    ts.iter().map(|(n, t)| (n.clone(), bits(t))).collect()
}

#[test]
fn parallel_load_tied_tensors_and_soup_determinism() {
    let src = named(Some(3));
    let (mut buf, mut half_buf) = (Vec::new(), Vec::new());
    write_weights(&mut buf, &meta(FileKind::Weights, 3), &src).unwrap();
    write_export(&mut half_buf, &meta(FileKind::Weights, 3), src.named_parameters(), FloatDType::F16)
        .unwrap();
    let (file, half) = (ModelFile::from_bytes(buf).unwrap(), ModelFile::from_bytes(half_buf).unwrap());
    let widened: Vec<_> = src
        .named_parameters()
        .into_iter()
        .map(|(n, t)| (n, t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()))
        .collect();
    for threads in [1, 2, 5] {
        for (f, want) in [(&file, state_bits(&src)), (&half, pair_bits(&widened))] {
            let dst = named(None);
            let report =
                in_threads(threads, || f.load(&dst, &LoadOptions::strict(Purpose::Inference))).unwrap();
            assert_eq!(state_bits(&dst), want, "{threads} threads");
            assert_eq!(report.loaded, src.0.iter().map(|(n, _, _)| n.clone()).collect::<Vec<_>>());
            assert!(report.missing.is_empty() && report.skipped.is_empty());
        }
    }

    // Last tied tensor wins on any thread count.
    let mut rng = Rng::seed(5);
    let payload: Vec<(String, Tensor)> =
        (0..6).map(|i| (format!("m.{i}"), Tensor::randn([400, 500], 0.0, 1.0, &mut rng))).collect();
    let mut tbuf = Vec::new();
    write_weights(&mut tbuf, &meta(FileKind::Weights, 3), &TensorModule::params(payload.clone())).unwrap();
    let tfile = ModelFile::from_bytes(tbuf).unwrap();
    for threads in [1, 4] {
        let tied = Tensor::zeros([400, 500]);
        let dst = TensorModule::params(payload.iter().map(|(n, _)| (n.clone(), tied.detach())));
        in_threads(threads, || tfile.load(&dst, &LoadOptions::strict(Purpose::Training))).unwrap();
        assert_eq!(bits(&tied), bits(&payload[5].1), "{threads} threads");
    }

    // Soup produces identical bytes across thread counts.
    let dir = TestDir::new("nn-parallel-soup");
    let inputs: Vec<_> = (0..3)
        .map(|i| {
            let mut r = Rng::seed(i);
            let net = TensorModule::params(
                SHAPES
                    .iter()
                    .enumerate()
                    .map(|(j, s)| (format!("m.{j}"), Tensor::randn(*s, 0.0, 1.0, &mut r))),
            );
            let path = dir.join(format!("{i}.folo"));
            save_weights(&path, &meta(FileKind::Weights, 3), &net).unwrap();
            (path, 1.0 + i as f32)
        })
        .collect();
    let soup = |t| in_threads(t, || soup_to_bytes(&inputs, &SoupOptions::default())).unwrap().0;
    assert!(soup(1) == soup(4));
}

#[test]
fn parallel_resume_and_cross_aliased_ema_restore() {
    let optimizer = |kind: OptimKind, m: &TensorModule| {
        mk_opt(
            kind,
            vec![ParamGroup::new("decay", m.named_parameters()).lr(1e-2).momentum(0.9).weight_decay(1e-3)],
        )
    };
    for kind in [OptimKind::Sgd, OptimKind::AdamW, OptimKind::MuSgd] {
        let (model, probe) = (named(Some(1)), named(None));
        let (ema, mut opt, mut probe_opt) =
            (ModelEma::new(named(None), &model).unwrap(), optimizer(kind, &model), optimizer(kind, &probe));
        let mut grads = Grads::default();
        probe.0.iter().for_each(|(_, p, _)| grads.insert(p, Tensor::zeros(p.shape().clone())));
        probe_opt.step(&grads).unwrap();
        let mut rng = Rng::seed(9);
        let state: HashMap<String, Tensor> = probe_opt
            .state_tensors()
            .unwrap()
            .into_iter()
            .map(|(n, t)| (n, filled(t.dims(), &mut rng)))
            .collect();
        assert!(state.len() >= SHAPES.len());
        opt.load_state(1, &state).unwrap();
        let mut schedule = LrSchedule::new(DecayKind::Linear, 2, 5, 0.1, 0.0, 0.0, 0.9).unwrap();
        schedule.advance();
        let (rng_s, train) = (RngState::default(), serde_json::json!({}));
        let (map, tensors) = checkpoint_contents(
            &meta(FileKind::Checkpoint, 3),
            &CheckpointParts {
                model: &model,
                ema: Some(&ema),
                optimizer: opt.as_ref(),
                schedule: &schedule,
                rng: &rng_s,
                epoch: 1,
                best: BestState::default(),
                train_config: &train,
            },
        )
        .unwrap();
        let file = rewrite(&map, &tensors).unwrap();
        for threads in [1, 4] {
            let m = named(None);
            let (mut o, mut e) = (optimizer(kind, &m), ModelEma::new(named(None), &m).unwrap());
            in_threads(threads, || file.resume(&m, o.as_mut(), Some(&mut e), Some(classes(3)))).unwrap();
            assert_eq!(state_bits(&m), state_bits(&model));
            assert_eq!(state_bits(e.module()), state_bits(ema.module()));
            let restored = o.state_tensors().unwrap();
            assert_eq!(pair_bits(&restored), pair_bits(&opt.state_tensors().unwrap()));
            restored.iter().for_each(|(n, t)| assert_eq!(bits(t), bits(&state[n])));
        }
    }

    // Cross-aliased EMA restore does not deadlock or corrupt.
    let live = TensorModule::params(vec![
        ("a", Tensor::full([600, 600], 1.0)),
        ("b", Tensor::full([600, 600], 2.0)),
    ]);
    let zeros =
        TensorModule::params(vec![("a", Tensor::zeros([600, 600])), ("b", Tensor::zeros([600, 600]))]);
    let mut ema = ModelEma::new(zeros, &live).unwrap();
    let own: HashMap<String, Tensor> = ema.ema_tensors().into_iter().collect();
    let crossed = HashMap::from([("a".to_string(), own["b"].clone()), ("b".to_string(), own["a"].clone())]);
    let contract = EmaState::contract(&ema);
    in_threads(4, || ema.restore(&crossed, 3, contract)).unwrap();
    for (n, t) in ema.ema_tensors() {
        assert_eq!((t.device(), t.to_vec::<f32>().unwrap()[0]), (Device::Cpu, 2.0), "{n}");
    }
}
