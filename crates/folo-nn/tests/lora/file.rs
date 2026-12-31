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

fn snap(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors().into_iter().map(|t| (t.name, bits(&t.tensor))).collect()
}

#[test]
fn a_saved_adapter_fits_the_plain_base_and_the_lora_model() {
    let dir = TestDir::new("lora-file");
    let (path, net) = (dir.join("a.folo"), tuned());
    save_lora_adapters(&path, &net, &cfg()).unwrap();
    let names: Vec<String> =
        FoloFile::open(&path).unwrap().tensor_infos().iter().map(|t| t.name.clone()).collect();
    assert_eq!(names, ["body.conv.lora_a", "body.conv.lora_b"], "the file holds the adapter alone");

    let x = randn(&[2, 3, 6, 6], &mut Rng::seed(4));
    net.eval();
    let want = net.forward(&x).unwrap();

    let base = plain();
    let report = load_lora_adapters(&path, &base).unwrap();
    assert_eq!((report.merged, report.loaded.len(), report.replaced.len()), (vec!["body.conv".into()], 0, 0));
    base.eval();
    close_tol(&base.forward(&x).unwrap(), &want, 2e-6, 2e-5, "merged into the base");

    let other = layered(9);
    let report = load_lora_adapters(&path, &other).unwrap();
    assert_eq!((report.merged.len(), report.loaded), (0, vec!["body.conv".into()]));
    other.eval();
    assert_bits_eq(&other.forward(&x).unwrap(), &want, "loaded into LoRA layers");
}

#[test]
fn trained_tensors_travel_with_the_factors() {
    let net = layered(2);
    randomize(&net.named_parameters()[..2], &mut Rng::seed(3));
    for (_, t) in
        net.named_tensors().iter().filter(|t| t.name.starts_with("bn.")).map(|t| (&t.name, &t.tensor))
    {
        init::constant_(t, 1.5).unwrap();
    }
    let file = LoraFile::from_model(&net, &cfg()).unwrap();
    let names: Vec<&str> = file.trained.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["bn.weight", "bn.bias", "bn.running_mean", "bn.running_var"]);
    let base = plain();
    let report = file.apply(&base, LoraBaseCheck::Require).unwrap();
    assert_eq!(report.replaced, names);
    let bn = &snap(&base)[2..];
    assert!(bn.iter().all(|(_, v)| v.iter().all(|v| *v == 1.5f32.to_bits())));
}

#[test]
fn metadata_round_trips() {
    let dir = TestDir::new("lora-meta");
    let mut file = LoraFile::from_model(&tuned(), &cfg()).unwrap();
    file.config.target = patterns(&["body"]);
    file.model =
        BTreeMap::from([("folo.arch".into(), "tiny".into()), ("folo.classes".into(), "[\"é\"]".into())]);
    file.save(dir.join("a.folo")).unwrap();
    let back = LoraFile::open(dir.join("a.folo")).unwrap();
    assert_eq!((&back.config, &back.base, &back.model), (&file.config, &file.base, &file.model));
    assert!(back.base.as_ref().unwrap().starts_with("fnv1a64:"));
    assert_eq!(FoloFile::open(dir.join("a.folo")).unwrap().task().as_str(), "lora");
}

#[test]
fn a_different_base_is_refused_unless_asked_for() {
    let file = LoraFile::from_model(&tuned(), &cfg()).unwrap();
    let other = plain();
    let w = &other.named_parameters()[0].1;
    let mut v = f32s(w);
    v[7] += 1e-6;
    init::copy_(w, &Tensor::from_vec(v, w.shape().clone()).unwrap()).unwrap();
    let before = snap(&other);
    let e = file.apply(&other, LoraBaseCheck::Require).unwrap_err().to_string();
    assert!(e.contains("not the one"), "{e}");
    assert_eq!(snap(&other), before, "a refused adapter changes nothing");
    file.apply(&other, LoraBaseCheck::Ignore).unwrap();

    // Applying it twice would add the update twice.
    let base = plain();
    file.apply(&base, LoraBaseCheck::Require).unwrap();
    assert!(file.apply(&base, LoraBaseCheck::Require).is_err());
}

#[test]
fn an_adapter_that_does_not_fit_changes_nothing() {
    let file = LoraFile::from_model(&tuned(), &cfg()).unwrap();
    let r = &mut Rng::seed(1);
    let wide = Sequential::new()
        .push_named("body.conv", Conv2d::new(Conv2dConfig::new(4, 5, 3), r))
        .push_named("bn", BatchNorm2d::new(5));
    let missing = Sequential::new().push_named("bn", BatchNorm2d::new(5));
    let half = LoraConv2d::new(conv(), &cfg().alpha(1.0), r).unwrap();
    let scaled = Sequential::new().push_named("body.conv", half).push_named("bn", BatchNorm2d::new(5));
    let mut merged = LoraConv2d::new(conv(), &cfg(), r).unwrap();
    merged.merge_weights().unwrap();
    let merged = Sequential::new().push_named("body.conv", merged).push_named("bn", BatchNorm2d::new(5));
    for (model, want) in [
        (&wide, "in the adapter"),
        (&missing, "no `body.conv.weight`"),
        (&scaled, "scale 0.5"),
        (&merged, "already merged"),
    ] {
        let before = snap(model);
        let e = file.apply(model, LoraBaseCheck::Ignore).unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
        assert_eq!(snap(model), before);
    }
    let e = LoraFile::from_model(&merged, &cfg()).err().unwrap().to_string();
    assert!(e.contains("unmerge"), "{e}");
    let e = LoraFile::from_model(&tuned(), &cfg().alpha(1.0)).err().unwrap().to_string();
    assert!(e.contains("scale"), "{e}");
    let e = LoraFile::from_model(&plain(), &cfg()).err().unwrap().to_string();
    assert!(e.contains("no LoRA layer"), "{e}");
}

#[test]
fn malformed_files_are_errors() {
    let dir = TestDir::new("lora-bad");
    let (map, tensors) = LoraFile::from_model(&tuned(), &cfg()).unwrap().contents().unwrap();
    let write = |name: &str, map: &BTreeMap<String, String>, t: &[(String, Tensor)]| {
        safetensors::write_file(&dir.join(name), Some(map), t).unwrap();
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
    for (name, map, want) in [
        ("task.folo", edit("folo.task", "lora", "other"), "not a LoRA adapter"),
        ("spec.folo", edit("folo.config", "\"spec\":1", "\"spec\":9"), "format 9"),
        ("rank.folo", edit("folo.config", "\"rank\":2", "\"rank\":0"), "rank"),
        ("field.folo", edit("folo.config", "\"rank\":2", "\"rang\":2"), "rang"),
        ("wide.folo", edit("folo.config", "\"rank\":2", "\"rank\":4"), "not of rank 4"),
        ("kind.folo", edit("folo.kind", "weights", "checkpoint"), "checkpoint"),
        ("family.folo", edit("folo.config", "\"family\":\"lora\"", "\"family\":\"other\""), "family `other`"),
    ] {
        let e = write(name, &map, &tensors).unwrap();
        assert!(e.contains(want), "{name}: {e}");
    }
}

/// Files that are well formed but contradict themselves, from disk and in memory.
#[test]
fn inconsistent_adapters_are_refused_before_anything_changes() {
    let dir = TestDir::new("lora-inconsistent");
    let file = || LoraFile::from_model(&tuned(), &cfg()).unwrap();
    let (map, tensors) = file().contents().unwrap();
    let zeros = |dims: &[usize], dtype| Tensor::zeros_with(dims, dtype, folo_core::Device::Cpu).unwrap();
    let pair = |layer: &str, a: &[usize], b: &[usize], dtype| LoraPair {
        layer: layer.into(),
        a: zeros(a, dtype),
        b: zeros(b, dtype),
    };
    let f = DType::F32;
    type Break<'a> = &'a dyn Fn(&mut LoraFile);
    let cases: [(&str, Break<'_>); 10] = [
        ("no factors", &|l| l.factors.0.clear()),
        ("not of rank 4", &|l| l.config = LoraConfig::new(4)),
        ("not of rank 2", &|l| l.factors.0.push(pair("fc", &[0, 3], &[5, 0], f))),
        ("not of rank 2", &|l| l.factors.0.push(pair("fc", &[2, 3], &[5, 3], f))),
        ("not of rank 2", &|l| l.factors.0.push(pair("fc", &[2, 3, 3, 3], &[5, 2], f))),
        ("not of rank 2", &|l| l.factors.0.push(pair("fc", &[2], &[5, 2], f))),
        ("not a float", &|l| l.factors.0.push(pair("fc", &[2, 3], &[5, 2], DType::I64))),
        ("not a float", &|l| l.trained.push(("bn.bias".into(), zeros(&[5], DType::I64)))),
        ("the same weight", &|l| l.trained.push(("body.conv.weight".into(), zeros(&[5, 3, 3, 3], f)))),
        ("the same weight", &|l| l.factors.0.push(l.factors.0[0].clone())),
    ];
    for (want, damage) in cases {
        let mut l = file();
        damage(&mut l);
        let base = plain();
        let before = snap(&base);
        for check in [LoraBaseCheck::Ignore, LoraBaseCheck::Require] {
            let e = l.apply(&base, check).unwrap_err().to_string();
            assert!(e.contains(want), "{want}: {e}");
        }
        assert_eq!(snap(&base), before, "{want}");
        assert!(l.save(dir.join("refused.folo")).unwrap_err().to_string().contains(want), "{want}");
    }
    assert!(!dir.join("refused.folo").exists());

    let open = |tensors: &[(String, Tensor)]| {
        safetensors::write_file(&dir.join("a.folo"), Some(&map), tensors).unwrap();
        LoraFile::open(dir.join("a.folo")).err().map(|e| e.to_string()).unwrap()
    };
    let bn = ("bn.bias".to_string(), zeros(&[5], f));
    assert!(open(&[bn]).contains("no factors"));
    let weight = ("body.conv.weight".to_string(), zeros(&[5, 3, 3, 3], f));
    assert!(open(&[&tensors[..], &[weight]].concat()).contains("the same weight"));
    let count = ("bn.count".to_string(), zeros(&[1], DType::I64));
    assert!(open(&[&tensors[..], &[count]].concat()).contains("not a float"));
}

#[test]
fn values_that_are_not_finite_are_refused() {
    let dir = TestDir::new("lora-finite");
    for bad in [f32::NAN, f32::INFINITY] {
        let mut file = LoraFile::from_model(&tuned(), &cfg()).unwrap();
        file.trained.push(("bn.bias".into(), Tensor::from_vec(vec![0.0, 0.0, 0.0, bad, 0.0], [5]).unwrap()));
        let base = plain();
        let before = snap(&base);
        let e = file.apply(&base, LoraBaseCheck::Ignore).unwrap_err().to_string();
        assert!(e.contains("`bn.bias` a NaN or infinite"), "{e}");
        assert_eq!(snap(&base), before);
        // A run that went wrong can write its file, but nobody can read it.
        file.save(dir.join("a.folo")).unwrap();
        let e = LoraFile::open(dir.join("a.folo")).err().unwrap().to_string();
        assert!(e.contains("`bn.bias` a NaN or infinite"), "{e}");
    }
}

/// The product of finite factors can be infinite, and so can a finite value in `F16`.
#[test]
fn an_overflow_is_found_before_the_first_weight_changes() {
    let fc = || Linear::new(4, 3, true, &mut Rng::seed(8));
    let lora = || LoraLinear::new(fc(), &cfg(), &mut Rng::seed(9)).unwrap();
    let tuned = Sequential::new().push_named("a", lora()).push_named("z", lora());
    freeze_base(&tuned);
    randomize(&tuned.named_parameters(), &mut Rng::seed(3));
    let file = |value: f32| {
        let mut file = LoraFile::from_model(&tuned, &cfg()).unwrap();
        file.factors = file.factors.snapshot().unwrap();
        for t in [&file.factors.0[1].a, &file.factors.0[1].b] {
            init::constant_(t, value).unwrap();
        }
        file
    };
    let plain = || Sequential::new().push_named("a", fc()).push_named("z", fc());
    let layered = || Sequential::new().push_named("a", lora()).push_named("z", lora());
    let half = |mut m: Sequential| {
        m.to_dtype(DType::F16).unwrap();
        m
    };
    for (what, model, value, fits) in [
        ("plain", plain(), 1e30, false),
        ("layered", layered(), 1e30, false),
        ("plain F16", half(plain()), 200.0, false),
        ("layered F16", half(layered()), 200.0, false),
        ("plain, no overflow", plain(), 200.0, true),
        ("plain F16, no overflow", half(plain()), 2.0, true),
    ] {
        let before = snap(&model);
        let result = file(value).apply(&model, LoraBaseCheck::Ignore);
        assert_eq!(snap(&model) == before, !fits, "{what}");
        match result {
            Ok(_) => assert!(fits, "{what}"),
            Err(e) => assert!(!fits && e.to_string().contains("`z.weight` a NaN or infinite"), "{what}: {e}"),
        }
    }
}

/// `255.94² ≈ 65505` still fits in `F16`. As `F16` the factors are 256 each, and `256²` does not.
#[test]
fn an_overflow_from_rounding_the_factors_is_found() {
    let cfg = LoraConfig::new(1);
    let layer =
        || LoraLinear::new(Linear::new(1, 1, false, &mut Rng::seed(4)), &cfg, &mut Rng::seed(5)).unwrap();
    for (value, fits) in [(255.94, false), (255.0, true)] {
        let tuned = layer();
        for t in [tuned.factors().0, tuned.factors().1] {
            init::constant_(t, value).unwrap();
        }
        let file = LoraFile::from_model(&tuned, &cfg).unwrap();
        let mut half = layer();
        half.to_dtype(DType::F16).unwrap();
        let before = snap(&half);
        let result = file.apply(&half, LoraBaseCheck::Ignore);
        assert_eq!(result.is_ok(), fits, "{value}");
        assert_eq!(snap(&half) == before, !fits, "{value}");
        // What was accepted can be merged.
        half.merge_weights().unwrap();
        assert!(f32s(&half.base().weight)[0].is_finite(), "{value}");
        // The merged weight itself is not rounded twice, so a plain layer takes both.
        let mut plain = Linear::new(1, 1, false, &mut Rng::seed(4));
        plain.to_dtype(DType::F16).unwrap();
        file.apply(&plain, LoraBaseCheck::Ignore).unwrap();
        assert!(f32s(&plain.weight)[0].is_finite(), "{value}");
    }
}

#[test]
fn an_adapter_without_a_fingerprint_cannot_be_checked() {
    let dir = TestDir::new("lora-no-base");
    let mut file = LoraFile::from_model(&tuned(), &cfg()).unwrap();
    file.base = None;
    file.save(dir.join("a.folo")).unwrap();
    let base = plain();
    let before = snap(&base);
    let e = load_lora_adapters(dir.join("a.folo"), &base).unwrap_err().to_string();
    assert!(e.contains("cannot be checked"), "{e}");
    assert_eq!(snap(&base), before);
    LoraFile::open(dir.join("a.folo")).unwrap().apply(&base, LoraBaseCheck::Ignore).unwrap();
    assert!(snap(&base) != before);
}

#[test]
fn a_model_that_is_one_layer_has_names_without_a_path() {
    let dir = TestDir::new("lora-root");
    let r = &mut Rng::seed(1);
    let fc = || Linear::new(6, 4, true, &mut Rng::seed(8));
    type Model = Box<dyn Layer>;
    let models: [(Model, Model, Model, Tensor); 2] = [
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
        let names: Vec<String> =
            FoloFile::open(&path).unwrap().tensor_infos().iter().map(|t| t.name.clone()).collect();
        assert_eq!(names, ["lora_a", "lora_b"]);
        assert_eq!(load_lora_adapters(&path, &*plain).unwrap().merged, [""]);
        close_tol(&plain.forward(&x).unwrap(), &want, 2e-6, 2e-5, "merged");
        assert_eq!(load_lora_adapters(&path, &*other).unwrap().loaded, [""]);
        assert_bits_eq(&other.forward(&x).unwrap(), &want, "loaded");
    }

    let plain = fc();
    let l = LoraAdapters::attach(&plain, &cfg().target(LoraTarget::AllLinear), &|_| true, r).unwrap();
    let names: Vec<String> = l.named_tensors().into_iter().map(|t| t.name).collect();
    assert_eq!(names, ["lora_a", "lora_b", "base"]);
}

#[test]
fn fingerprints_depend_on_names_shapes_and_bits_but_not_on_order() {
    let t = |v: &[f32]| Tensor::from_slice(v, [v.len()]).unwrap();
    let a = ("a".to_string(), t(&[1.0, 2.0]));
    let b = ("b".to_string(), t(&[3.0, 4.0]));
    let fp = |v: &[(String, Tensor)]| base_fingerprint(v).unwrap();
    let want = fp(&[a.clone(), b.clone()]);
    assert_eq!(fp(&[b.clone(), a.clone()]), want);
    let swapped = [("a".to_string(), b.1.clone()), ("b".to_string(), a.1.clone())];
    let reshaped = [("a".to_string(), a.1.reshape([1, 2]).unwrap()), b.clone()];
    let flipped = [("a".to_string(), t(&[2.0, 1.0])), b.clone()];
    for (what, v) in [("names", &swapped[..]), ("shape", &reshaped), ("bits", &flipped), ("count", &[a])] {
        assert!(fp(v) != want, "{what}");
    }
}

/// The adapter of a run over merged weights gives back exactly what the run holds.
#[test]
fn base_and_adapter_rebuild_the_trained_model_exactly() {
    let net = Net::new(1, 4);
    freeze_all_but_head(&net);
    let l = LoraAdapters::attach(&net, &cfg(), &|p| !p.starts_with("head"), &mut Rng::seed(5)).unwrap();
    randomize(&l.named_factors(), &mut Rng::seed(6));
    l.write_weights().unwrap();
    init::constant_(&net.head.weight, 0.25).unwrap();
    let trained = l.trained_tensors(&net);
    assert_eq!(trained.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["head.weight", "head.bias"]);
    let file = LoraFile {
        config: l.config().clone(),
        factors: l.factors().clone(),
        base: Some(l.base_fingerprint(&net).unwrap()),
        trained,
        model: BTreeMap::new(),
    };
    let base = Net::new(1, 4);
    file.apply(&base, LoraBaseCheck::Require).unwrap();
    assert_eq!(snap(&base), snap(&net));
}
