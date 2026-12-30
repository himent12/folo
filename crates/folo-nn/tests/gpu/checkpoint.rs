//! Checkpoints of a model on the GPU: the same file as from the CPU, and a resume that restores every bit.

use folo_nn::io::*;
use folo_test_support::TestDir;

use super::*;

/// Odd lengths, an empty tensor and a view, so batches start at every alignment.
struct Tensors(Vec<(String, Tensor, TensorKind)>);

impl Module for Tensors {
    fn visit_tensors(&self, visit: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.0.iter().for_each(|(n, t, k)| visit(n, t, *k));
    }
}

fn tensors(seed: u64, dev: Device) -> Tensors {
    let rng = &mut Rng::seed(seed);
    let mut out = Vec::new();
    for (i, shape) in [&[33, 5][..], &[1], &[0, 4], &[7, 3, 3, 3], &[129], &[64, 65]].into_iter().enumerate()
    {
        let mut v = Tensor::randn(shape, 0.0, 1.0, rng).to_vec::<f32>().unwrap();
        let special = [-0.0, f32::INFINITY, f32::from_bits(1), f32::from_bits(0x7fc0_1234)];
        v.iter_mut().zip(special).for_each(|(v, s)| *v = s);
        let t = to_dev(&Tensor::from_vec(v, shape).unwrap(), dev).requires_grad_();
        out.push((format!("m.{i}.weight"), t, TensorKind::Parameter));
    }
    let wide = to_dev(&Tensor::randn([6, 10], 0.0, 1.0, rng), dev);
    out.push(("m.view".into(), wide.narrow(1, 3, 5).unwrap(), TensorKind::Buffer));
    out.push(("m.index".into(), to_dev(&Tensor::arange_i64(-3, 4), dev), TensorKind::Buffer));
    Tensors(out)
}

struct Run {
    model: Tensors,
    ema: ModelEma<Tensors>,
    opt: AdamW,
    sched: LrSchedule,
}

fn run(seed: u64, dev: Device) -> Run {
    let model = tensors(seed, dev);
    let ema = ModelEma::new(tensors(seed + 1, dev), &model).unwrap();
    let opt = AdamW::new(vec![ParamGroup::new("decay", model.named_parameters()).lr(1e-3)]).unwrap();
    Run { model, ema, opt, sched: LrSchedule::new(DecayKind::Linear, 2, 5, 0.1, 0.0, 0.0, 0.9).unwrap() }
}

fn meta() -> Metadata {
    Metadata::new(FileKind::Checkpoint, ModelConfig::new("n", 1).unwrap(), vec!["a".into()], 64).unwrap()
}

fn save(r: &Run, path: &std::path::Path) -> Vec<u8> {
    let (rng, train) = (RngState::default(), serde_json::json!({}));
    let parts = CheckpointParts {
        model: &r.model,
        ema: Some(&r.ema),
        optimizer: &r.opt,
        schedule: &r.sched,
        rng: &rng,
        epoch: 1,
        best: BestState::default(),
        train_config: &train,
    };
    save_checkpoint(path, &meta(), &parts).unwrap();
    std::fs::read(path).unwrap()
}

#[test]
fn gpu_checkpoint_equals_the_cpu_file_and_resumes_exactly() {
    let dev = gpu!();
    let dir = TestDir::new("nn-gpu-checkpoint");
    let mut on_cpu = run(4, Device::Cpu);
    // Values of its own for every state tensor.
    let state = on_cpu.opt.state_tensors().unwrap().into_iter().enumerate();
    let state =
        state.map(|(i, (n, t))| (n, Tensor::randn(t.shape().clone(), 0.0, 1.0, &mut Rng::seed(i as u64))));
    let state = state.collect::<std::collections::HashMap<_, _>>();
    assert_eq!(state.len(), 12);
    on_cpu.opt.load_state(0, &state).unwrap();
    let mut on_gpu = run(4, dev);
    on_gpu.opt.load_state(0, &state).unwrap();

    let want = save(&on_cpu, &dir.join("cpu.folo"));
    assert!(save(&on_gpu, &dir.join("gpu.folo")) == want, "the GPU checkpoint differs from the CPU's");

    let mut fresh = run(50, dev);
    let file = ModelFile::open(dir.join("gpu.folo")).unwrap();
    file.resume(&fresh.model, &mut fresh.opt, Some(&mut fresh.ema), None).unwrap();
    drop(file);
    assert!(save(&fresh, &dir.join("again.folo")) == want, "a resumed GPU run saves another checkpoint");
}

#[test]
fn f16_weights_load_and_save_the_same_on_the_gpu() {
    let dev = gpu!();
    let half = |seed, dev| {
        let Tensors(t) = tensors(seed, dev);
        // Consecutive odd lengths, so F16 batches start halfway through a 32-bit word.
        let t = t.into_iter().filter(|(_, t, _)| t.dtype() == DType::F32);
        Tensors(t.map(|(n, t, k)| (n, t.detach().to_dtype(DType::F16).unwrap(), k)).collect())
    };
    let saved = |m: &Tensors| {
        let mut out = Vec::new();
        write_weights(&mut out, &meta(), m).unwrap();
        out
    };
    let want = saved(&half(4, Device::Cpu));
    let file = ModelFile::from_bytes(want.clone()).unwrap();
    let on_gpu = half(5, dev);
    file.load(&on_gpu, &LoadOptions::strict(Purpose::Inference)).unwrap();
    assert!(saved(&on_gpu) == want, "F16 weights change on their way through the GPU");
}
