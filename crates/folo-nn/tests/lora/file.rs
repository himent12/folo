//! Adapter files.

use std::collections::BTreeMap;

use folo_core::DType;
use folo_nn::io::{FoloFile, safetensors};
use folo_nn::lora::{
    LoraAdapters, LoraBaseCheck, LoraConv2d, LoraFile, LoraLinear, LoraPair, base_fingerprint, freeze_base,
    load_lora_adapters, save_lora_adapters,
};
use folo_test_support::TestDir;

use super::*;

fn cfg() -> LoraConfig {
    LoraConfig::new(2).alpha(5.0)
}
fn conv() -> Conv2d {
    Conv2d::new(Conv2dConfig::new(3, 5, 3), &mut Rng::seed(1))
}
fn plain() -> Sequential {
    Sequential::new().push_named("body.conv", conv()).push_named("bn", BatchNorm2d::new(5))
}
fn layered(seed: u64) -> Sequential {
    let lora = LoraConv2d::new(conv(), &cfg(), &mut Rng::seed(seed)).unwrap();
    Sequential::new().push_named("body.conv", lora).push_named("bn", BatchNorm2d::new(5))
}
fn tuned() -> Sequential {
    let net = layered(2);
    freeze_base(&net);
    randomize(&net.named_parameters(), &mut Rng::seed(3));
    net
}
fn file_names(path: &std::path::Path) -> Vec<String> {
    FoloFile::open(path).unwrap().tensor_infos().iter().map(|t| t.name.clone()).collect()
}

#[test]
fn adapter_files_round_trip_metadata_and_base_checks() {
    let dir = TestDir::new("lora-file");
    let (path, net) = (dir.join("a.folo"), tuned());
    save_lora_adapters(&path, &net, &cfg()).unwrap();
    assert_eq!(file_names(&path), ["body.conv.lora_a", "body.conv.lora_b"]);

    let x = randn(&[2, 3, 6, 6], &mut Rng::seed(4));
    net.eval();
    let want = net.forward(&x).unwrap();

    let base = plain();
    let report = load_lora_adapters(&path, &base).unwrap();
    assert_eq!((report.merged, report.loaded.len(), report.replaced.len()), (vec!["body.conv".into()], 0, 0));
    base.eval();
    close_tol(&base.forward(&x).unwrap(), &want, 2e-6, 2e-5, "merged into base");

    let other = layered(9);
    let report = load_lora_adapters(&path, &other).unwrap();
    assert_eq!((report.merged.len(), report.loaded), (0, vec!["body.conv".into()]));
    other.eval();
    assert_bits_eq(&other.forward(&x).unwrap(), &want, "loaded into LoRA");

    // Trained tensors travel with factors.
    let net_t = layered(2);
    randomize(&net_t.named_parameters()[..2], &mut Rng::seed(3));
    for t in net_t.named_tensors().iter().filter(|t| t.name.starts_with("bn.")) {
        init::constant_(&t.tensor, 1.5).unwrap();
    }
    let file_t = LoraFile::from_model(&net_t, &cfg()).unwrap();
    let names = param_names(&file_t.trained);
    assert_eq!(names, ["bn.weight", "bn.bias", "bn.running_mean", "bn.running_var"]);
    let base_t = plain();
    assert_eq!(file_t.apply(&base_t, LoraBaseCheck::Require).unwrap().replaced, names);
    assert!(state_bits(&base_t)[2..].iter().all(|(_, v)| v.iter().all(|v| *v == 1.5f32.to_bits())));

    // Metadata round-trip & missing/mismatched base fingerprint checks.
    let mut file = LoraFile::from_model(&tuned(), &cfg()).unwrap();
    file.config.target = patterns(&["body"]);
    file.model =
        BTreeMap::from([("folo.arch".into(), "tiny".into()), ("folo.classes".into(), "[\"é\"]".into())]);
    let mp = dir.join("meta.folo");
    file.save(&mp).unwrap();
    let back = LoraFile::open(&mp).unwrap();
    assert_eq!((&back.config, &back.base, &back.model), (&file.config, &file.base, &file.model));
    assert!(back.base.as_ref().unwrap().starts_with("fnv1a64:"));
    assert_eq!(FoloFile::open(&mp).unwrap().task().as_str(), "lora");

    let other_b = plain();
    let w = &other_b.named_parameters()[0].1;
    let mut v = f32s(w);
    v[7] += 1e-6;
    init::copy_(w, &Tensor::from_vec(v, w.shape().clone()).unwrap()).unwrap();
    assert_unchanged_err(&other_b, "not the one", || file.apply(&other_b, LoraBaseCheck::Require));
    file.apply(&other_b, LoraBaseCheck::Ignore).unwrap();

    let base2 = plain();
    file.apply(&base2, LoraBaseCheck::Require).unwrap();
    assert!(file.apply(&base2, LoraBaseCheck::Require).is_err());

    let no_base_p = dir.join("nobase.folo");
    file.base = None;
    file.save(&no_base_p).unwrap();
    let base3 = plain();
    let before = state_bits(&base3);
    assert_unchanged_err(&base3, "cannot be checked", || load_lora_adapters(&no_base_p, &base3));
    LoraFile::open(&no_base_p).unwrap().apply(&base3, LoraBaseCheck::Ignore).unwrap();
    assert!(state_bits(&base3) != before);

    // Mismatched model structures & from_model errors.
    let file = LoraFile::from_model(&tuned(), &cfg()).unwrap();
    let r = &mut Rng::seed(1);
    let with_bn = |s: Sequential| s.push_named("bn", BatchNorm2d::new(5));
    let wide = with_bn(Sequential::new().push_named("body.conv", Conv2d::new(Conv2dConfig::new(4, 5, 3), r)));
    let missing = with_bn(Sequential::new());
    let scaled = with_bn(
        Sequential::new().push_named("body.conv", LoraConv2d::new(conv(), &cfg().alpha(1.0), r).unwrap()),
    );
    let mut merged = LoraConv2d::new(conv(), &cfg(), r).unwrap();
    merged.merge_weights().unwrap();
    let merged = with_bn(Sequential::new().push_named("body.conv", merged));
    for (model, want) in [
        (&wide, "in the adapter"),
        (&missing, "no `body.conv.weight`"),
        (&scaled, "scale 0.5"),
        (&merged, "already merged"),
    ] {
        assert_unchanged_err(model, want, || file.apply(model, LoraBaseCheck::Ignore));
    }
    assert_err_contains(LoraFile::from_model(&merged, &cfg()), "unmerge");
    assert_err_contains(LoraFile::from_model(&tuned(), &cfg().alpha(1.0)), "scale");
    assert_err_contains(LoraFile::from_model(&plain(), &cfg()), "no LoRA layer");
}

#[test]
fn malformed_inconsistent_and_overflow_adapters() {
    let dir = TestDir::new("lora-bad");
    let file = || LoraFile::from_model(&tuned(), &cfg()).unwrap();
    let (map, tensors) = file().contents().unwrap();
    let write = |name: &str, m: &BTreeMap<String, String>, t: &[(String, Tensor)]| {
        safetensors::write_file(&dir.join(name), Some(m), t).unwrap();
        LoraFile::open(dir.join(name)).err().map(|e| e.to_string())
    };
    assert_eq!(write("ok.folo", &map, &tensors), None);
    assert!(write("a.folo", &map, &tensors[..1]).unwrap().contains("lora_b"));
    assert!(write("b.folo", &map, &tensors[1..]).unwrap().contains("lora_a"));
    let edit = |key: &str, from: &str, to: &str| {
        let mut m = map.clone();
        let v = m.get_mut(key).unwrap();
        assert!(v.contains(from), "{v}");
        *v = v.replace(from, to);
        m
    };
    for (name, m, want) in [
        ("task.folo", edit("folo.task", "lora", "other"), "not a LoRA adapter"),
        ("spec.folo", edit("folo.config", "\"spec\":1", "\"spec\":9"), "format 9"),
        ("rank.folo", edit("folo.config", "\"rank\":2", "\"rank\":0"), "rank"),
        ("field.folo", edit("folo.config", "\"rank\":2", "\"rang\":2"), "rang"),
        ("wide.folo", edit("folo.config", "\"rank\":2", "\"rank\":4"), "not of rank 4"),
        ("kind.folo", edit("folo.kind", "weights", "checkpoint"), "checkpoint"),
        ("family.folo", edit("folo.config", "\"family\":\"lora\"", "\"family\":\"other\""), "family `other`"),
    ] {
        assert!(write(name, &m, &tensors).unwrap().contains(want), "{name}");
    }

    // Inconsistent in-memory and on-disk adapters.
    fn zeros(dims: &[usize], dt: DType) -> Tensor {
        Tensor::zeros_with(dims, dt, folo_core::Device::Cpu).unwrap()
    }
    fn pair(layer: &str, a: &[usize], b: &[usize], dt: DType) -> LoraPair {
        LoraPair { layer: layer.into(), a: zeros(a, dt), b: zeros(b, dt) }
    }
    const F: DType = DType::F32;
    type DamageCase = (&'static str, fn(&mut LoraFile));
    let cases: [DamageCase; 10] = [
        ("no factors", |l| l.factors.0.clear()),
        ("not of rank 4", |l| l.config = LoraConfig::new(4)),
        ("not of rank 2", |l| l.factors.0.push(pair("fc", &[0, 3], &[5, 0], F))),
        ("not of rank 2", |l| l.factors.0.push(pair("fc", &[2, 3], &[5, 3], F))),
        ("not of rank 2", |l| l.factors.0.push(pair("fc", &[2, 3, 3, 3], &[5, 2], F))),
        ("not of rank 2", |l| l.factors.0.push(pair("fc", &[2], &[5, 2], F))),
        ("not a float", |l| l.factors.0.push(pair("fc", &[2, 3], &[5, 2], DType::I64))),
        ("not a float", |l| l.trained.push(("bn.bias".into(), zeros(&[5], DType::I64)))),
        ("the same weight", |l| l.trained.push(("body.conv.weight".into(), zeros(&[5, 3, 3, 3], F)))),
        ("the same weight", |l| l.factors.0.push(l.factors.0[0].clone())),
    ];
    for (want, damage) in cases {
        let mut l = file();
        damage(&mut l);
        let base = plain();
        for check in [LoraBaseCheck::Ignore, LoraBaseCheck::Require] {
            assert_unchanged_err(&base, want, || l.apply(&base, check));
        }
        assert_err_contains(l.save(dir.join("refused.folo")), want);
    }
    assert!(!dir.join("refused.folo").exists());
    for (ts, want) in [
        (vec![("bn.bias".into(), zeros(&[5], F))], "no factors"),
        ([&tensors[..], &[("body.conv.weight".into(), zeros(&[5, 3, 3, 3], F))]].concat(), "the same weight"),
        ([&tensors[..], &[("bn.count".into(), zeros(&[1], DType::I64))]].concat(), "not a float"),
    ] {
        assert!(write("incons.folo", &map, &ts).unwrap().contains(want));
    }

    // Non-finite values & F32/F16 overflow + rounding overflow.
    for bad in [f32::NAN, f32::INFINITY] {
        let mut f = file();
        f.trained.push(("bn.bias".into(), Tensor::from_vec(vec![0.0, 0.0, 0.0, bad, 0.0], [5]).unwrap()));
        let base = plain();
        assert_unchanged_err(&base, "`bn.bias` a NaN or infinite", || f.apply(&base, LoraBaseCheck::Ignore));
        f.save(dir.join("nf.folo")).unwrap();
        assert_err_contains(LoraFile::open(dir.join("nf.folo")), "`bn.bias` a NaN or infinite");
    }

    let fc = || Linear::new(4, 3, true, &mut Rng::seed(8));
    let lora = || LoraLinear::new(fc(), &cfg(), &mut Rng::seed(9)).unwrap();
    let t_seq = Sequential::new().push_named("a", lora()).push_named("z", lora());
    freeze_base(&t_seq);
    randomize(&t_seq.named_parameters(), &mut Rng::seed(3));
    let ov_file = |val: f32| {
        let mut f = LoraFile::from_model(&t_seq, &cfg()).unwrap();
        f.factors = f.factors.snapshot().unwrap();
        for t in [&f.factors.0[1].a, &f.factors.0[1].b] {
            init::constant_(t, val).unwrap();
        }
        f
    };
    let seq_p = || Sequential::new().push_named("a", fc()).push_named("z", fc());
    let seq_l = || Sequential::new().push_named("a", lora()).push_named("z", lora());
    let half = |mut m: Sequential| {
        m.to_dtype(DType::F16).unwrap();
        m
    };
    for (what, model, val, fits) in [
        ("plain", seq_p(), 1e30, false),
        ("layered", seq_l(), 1e30, false),
        ("plain F16", half(seq_p()), 200.0, false),
        ("layered F16", half(seq_l()), 200.0, false),
        ("plain ok", seq_p(), 200.0, true),
        ("plain F16 ok", half(seq_p()), 2.0, true),
    ] {
        let before = state_bits(&model);
        let res = ov_file(val).apply(&model, LoraBaseCheck::Ignore);
        assert_eq!(state_bits(&model) == before, !fits, "{what}");
        match res {
            Ok(_) => assert!(fits, "{what}"),
            Err(e) => assert!(!fits && e.to_string().contains("`z.weight` a NaN or infinite"), "{what}: {e}"),
        }
    }

    let c1 = LoraConfig::new(1);
    let layer1 =
        || LoraLinear::new(Linear::new(1, 1, false, &mut Rng::seed(4)), &c1, &mut Rng::seed(5)).unwrap();
    for (val, fits) in [(255.94, false), (255.0, true)] {
        let t1 = layer1();
        for t in [t1.factors().0, t1.factors().1] {
            init::constant_(t, val).unwrap();
        }
        let f1 = LoraFile::from_model(&t1, &c1).unwrap();
        let mut h = layer1();
        h.to_dtype(DType::F16).unwrap();
        let before = state_bits(&h);
        assert_eq!(f1.apply(&h, LoraBaseCheck::Ignore).is_ok(), fits, "{val}");
        assert_eq!(state_bits(&h) == before, !fits, "{val}");
        h.merge_weights().unwrap();
        assert!(f32s(&h.base().weight)[0].is_finite(), "{val}");
        let mut p1 = Linear::new(1, 1, false, &mut Rng::seed(4));
        p1.to_dtype(DType::F16).unwrap();
        f1.apply(&p1, LoraBaseCheck::Ignore).unwrap();
        assert!(f32s(&p1.weight)[0].is_finite(), "{val}");
    }
}

#[test]
fn root_layer_fingerprint_and_rebuild() {
    let dir = TestDir::new("lora-root");
    let r = &mut Rng::seed(1);
    let fc = || Linear::new(6, 4, true, &mut Rng::seed(8));
    type RootTriple = (Box<dyn Layer>, Box<dyn Layer>, Box<dyn Layer>, Tensor);
    let models: [RootTriple; 2] = [
        (
            Box::new(LoraLinear::new(fc(), &cfg(), r).unwrap()),
            Box::new(fc()),
            Box::new(LoraLinear::new(fc(), &cfg(), r).unwrap()),
            randn(&[2, 6], &mut Rng::seed(4)),
        ),
        (
            Box::new(LoraConv2d::new(conv(), &cfg(), r).unwrap()),
            Box::new(conv()),
            Box::new(LoraConv2d::new(conv(), &cfg(), r).unwrap()),
            randn(&[2, 3, 6, 6], &mut Rng::seed(4)),
        ),
    ];
    for (tuned, plain, other, x) in models {
        randomize(&tuned.named_parameters(), &mut Rng::seed(3));
        let want = tuned.forward(&x).unwrap();
        let path = dir.join("a.folo");
        save_lora_adapters(&path, &*tuned, &cfg()).unwrap();
        assert_eq!(file_names(&path), ["lora_a", "lora_b"]);
        assert_eq!(load_lora_adapters(&path, &*plain).unwrap().merged, [""]);
        close_tol(&plain.forward(&x).unwrap(), &want, 2e-6, 2e-5, "merged");
        assert_eq!(load_lora_adapters(&path, &*other).unwrap().loaded, [""]);
        assert_bits_eq(&other.forward(&x).unwrap(), &want, "loaded");
    }
    let l = LoraAdapters::attach(&fc(), &cfg().target(LoraTarget::AllLinear), &|_| true, r).unwrap();
    assert_eq!(
        l.named_tensors().into_iter().map(|t| t.name).collect::<Vec<_>>(),
        ["lora_a", "lora_b", "base"]
    );

    // Fingerprint sensitivity & order-invariance.
    let t = |v: &[f32]| Tensor::from_slice(v, [v.len()]).unwrap();
    let (a, b) = (("a".to_string(), t(&[1.0, 2.0])), ("b".to_string(), t(&[3.0, 4.0])));
    let fp = |v: &[(String, Tensor)]| base_fingerprint(v).unwrap();
    let want = fp(&[a.clone(), b.clone()]);
    assert_eq!(fp(&[b.clone(), a.clone()]), want);
    for v in [
        &[("a".into(), b.1.clone()), ("b".into(), a.1.clone())][..],
        &[("a".into(), a.1.reshape([1, 2]).unwrap()), b.clone()],
        &[("a".into(), t(&[2.0, 1.0])), b.clone()],
        &[a],
    ] {
        assert_ne!(fp(v), want);
    }

    // Merged-weight adapter rebuilds trained model bit-for-bit.
    let net = Net::new(1, 4);
    freeze_all_but_head(&net);
    let l = LoraAdapters::attach(&net, &cfg(), &|p| !p.starts_with("head"), &mut Rng::seed(5)).unwrap();
    randomize(&l.named_factors(), &mut Rng::seed(6));
    l.write_weights().unwrap();
    init::constant_(&net.head.weight, 0.25).unwrap();
    let trained = l.trained_tensors(&net);
    assert_eq!(param_names(&trained), ["head.weight", "head.bias"]);
    let file = LoraFile {
        config: l.config().clone(),
        factors: l.factors().clone(),
        base: Some(l.base_fingerprint(&net).unwrap()),
        trained,
        model: BTreeMap::new(),
    };
    let base = Net::new(1, 4);
    file.apply(&base, LoraBaseCheck::Require).unwrap();
    assert_eq!(state_bits(&base), state_bits(&net));
}
