//! Checkpoints of a run that trains adapters and a head (`lora.*`).

use folo_nn::io::*;
use folo_nn::lora::LoraAdapters;
use folo_nn::optim::*;
use folo_test_support::TestDir;

use super::*;

/// The adapters under the prefix of their namespace.
struct State(LoraAdapters);
impl Module for State {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("lora", &self.0);
    }
}

struct Run {
    net: Net,
    lora: State,
    opt: Box<dyn Optimizer>,
    sched: LrSchedule,
    ema: ModelEma<Net>,
    acc: GradAccumulator,
    data: Rng,
}

impl Run {
    fn new(seed: u64, adamw: bool) -> Self {
        let net = Net::new(seed, 4);
        freeze_all_but_head(&net);
        let cfg = LoraConfig::new(2).alpha(4.0);
        let lora =
            LoraAdapters::attach(&net, &cfg, &|p| !p.starts_with("head"), &mut Rng::seed(seed)).unwrap();
        let lora = State(lora);
        let mut decay = lora.named_parameters();
        decay.push(("head.weight".into(), net.head.weight.clone()));
        let bias = vec![("head.bias".into(), net.head.bias.clone().unwrap())];
        let groups = vec![
            ParamGroup::new("decay", decay).lr(0.02).momentum(0.9).weight_decay(1e-3),
            ParamGroup::new("bias", bias).lr(0.02).momentum(0.9),
        ];
        let params: Vec<Tensor> = groups.iter().flat_map(|g| &g.params).map(|(_, t)| t.clone()).collect();
        let opt: Box<dyn Optimizer> = if adamw {
            Box::new(AdamW::new(groups).unwrap())
        } else {
            Box::new(MuSgd::with_weights(groups, MuSgdWeights::default()).unwrap())
        };
        let ema = ModelEma::new(Net::new(seed, 4), &net).unwrap();
        let sched = LrSchedule::new(DecayKind::Linear, 2, 4, 0.01, 0.0, 0.0, 0.8).unwrap();
        Self { net, lora, opt, sched, ema, acc: GradAccumulator::new(&params), data: Rng::seed(9) }
    }

    fn step(&mut self, n: usize) {
        for _ in 0..n {
            let x = randn(&[2, 3, 6, 6], &mut self.data);
            let mut g =
                self.net.forward(&x).unwrap().square().unwrap().mean_all().unwrap().backward().unwrap();
            self.lora.0.project_grads(&mut g).unwrap();
            self.acc.zero();
            self.acc.add_owned(g).unwrap();
            self.sched.apply(self.opt.as_mut());
            self.opt.step(&self.acc).unwrap();
            self.lora.0.write_weights().unwrap();
            self.ema.update(&self.net).unwrap();
            self.sched.advance();
        }
    }

    fn contents(&self) -> Result<FileContents> {
        let rng = RngState { seed: 1, streams: [("data".to_string(), self.data.clone())].into() };
        let task = TaskKind::Other("tiny".into());
        let config = serde_json::json!({ "family": "tiny", "spec": 1 });
        let meta = CustomMetadata::new(task, FileKind::Weights, "tiny", config)?;
        let parts = CheckpointParts {
            model: &self.net,
            ema: Some(&self.ema),
            optimizer: self.opt.as_ref(),
            schedule: &self.sched,
            rng: &rng,
            epoch: 1,
            best: BestState::default(),
            train_config: &serde_json::json!({}),
        };
        checkpoint_contents_any_with_lora(&FileMetadata::Custom(meta), &parts, None, None, Some(&self.lora))
    }

    fn snap(&self) -> Vec<(String, Vec<u32>)> {
        let modules = [&self.net as &dyn Module, &self.lora, self.ema.module()];
        let mut out: Vec<_> =
            modules.iter().flat_map(|m| m.named_tensors()).map(|t| (t.name, bits(&t.tensor))).collect();
        out.extend(self.opt.state_tensors().unwrap().into_iter().map(|(n, t)| (n, bits(&t))));
        out
    }
}

fn write(dir: &TestDir, name: &str, c: &FileContents) -> Result<FoloFile> {
    safetensors::write_file(&dir.join(name), Some(&c.0), &c.1)?;
    FoloFile::open(dir.join(name))
}

#[test]
fn a_resumed_run_continues_bit_for_bit() {
    let dir = TestDir::new("lora-resume");
    for adamw in [false, true] {
        let mut a = Run::new(1, adamw);
        a.step(3);
        let file = write(&dir, &format!("{adamw}.folo"), &a.contents().unwrap()).unwrap();
        assert_eq!(file.names(Namespace::Lora).len(), 3 * 4);
        a.step(3);

        // Another seed, so everything must come from the file, also the frozen weights and their copies.
        let mut b = Run::new(77, adamw);
        let r = file.resume(&b.net, b.opt.as_mut(), Some(&mut b.ema)).unwrap();
        file.restore_lora(&b.lora).unwrap();
        (b.sched, b.data) = (r.schedule, r.rng.streams["data"].clone());
        b.step(3);
        for (x, y) in a.snap().iter().zip(b.snap()) {
            assert_eq!(*x, y, "{} (AdamW {adamw})", y.0);
        }
    }
}

#[test]
fn a_checkpoint_loads_as_the_merged_model() {
    let dir = TestDir::new("lora-merged");
    let mut run = Run::new(1, false);
    run.step(3);
    let file = write(&dir, "c.folo", &run.contents().unwrap()).unwrap();
    let net = Net::new(5, 4);
    file.load(&net, &LoadOptions::strict(Purpose::Training)).unwrap();
    let x = randn(&[2, 3, 6, 6], &mut Rng::seed(3));
    net.eval();
    assert_bits_eq(
        &net.forward(&x).unwrap(),
        &run.net.forward(&x).unwrap(),
        "strictly loaded, already merged",
    );
}

#[test]
fn only_frozen_and_adapted_parameters_may_be_ungrouped() {
    let run = Run::new(1, false);
    run.contents().unwrap();
    let gate = run.net.named_parameters().into_iter().find(|(n, _)| n == "neck.gate.proj.bias").unwrap().1;
    gate.set_requires_grad(true);
    let e = run.contents().unwrap_err().to_string();
    assert!(e.contains("ungrouped") && e.contains("neck.gate.proj.bias"), "{e}");
}

#[test]
fn damaged_lora_state_is_an_error() {
    let dir = TestDir::new("lora-damaged");
    let run = Run::new(1, false);
    let good = run.contents().unwrap();

    let mut c = good.clone();
    c.1.push(("lora.extra.lora_a".into(), Tensor::zeros([2, 2])));
    let e = write(&dir, "a.folo", &c).err().unwrap().to_string();
    assert!(e.contains("not in any optimizer group"), "{e}");

    let mut c = good.clone();
    c.0.insert("folo.kind".into(), "weights".into());
    let e = write(&dir, "b.folo", &c).err().unwrap().to_string();
    assert!(e.contains("lora."), "{e}");

    let mut c = good.clone();
    c.1.retain(|(n, _)| !n.ends_with("stem.conv.base"));
    let e = write(&dir, "c.folo", &c).unwrap().restore_lora(&run.lora).unwrap_err().to_string();
    assert!(e.contains("missing `lora.backbone.stem.conv.base`"), "{e}");
}
