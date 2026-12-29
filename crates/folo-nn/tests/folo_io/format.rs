//! Safetensors container compatibility, strict/partial loading rules, and Conv+BN fused export.

use std::collections::BTreeMap;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, f16};
use folo_nn::io::*;
use folo_nn::*;
use folo_test_support::TestDir;
use serde_json::Value;

use crate::{
    assert_max_diff, bits, classes, le_f32, m_forward, meta, net, net_fused, parse_independently, perturb,
    rewrite, state_bits, tmp,
};

#[test]
fn writer_output_parses_as_plain_safetensors() {
    let mut rng = Rng::seed(0);
    let model = net(3, &mut rng);
    perturb(&model, &mut rng);
    let path = tmp("weights.folo");
    save_weights(&path, &meta(FileKind::Weights, 3), &model).unwrap();
    let p = parse_independently(&std::fs::read(&path).unwrap());

    assert_eq!(((8 + p.header_len) % 8, p.raw_header[0]), (0, b'{'));
    let trimmed = p.raw_header.iter().rposition(|&b| b != b' ').unwrap();
    assert_eq!(p.raw_header[trimmed], b'}');

    let md = p.header["__metadata__"].as_object().unwrap();
    for (k, v) in
        [("folo.format", "1"), ("folo.kind", "weights"), ("folo.arch", "folo-n"), ("folo.imgsz", "64")]
    {
        assert_eq!(md[k], v);
    }
    let cfg: Value = serde_json::from_str(md["folo.config"].as_str().unwrap()).unwrap();
    assert_eq!((cfg["num_classes"].as_u64(), cfg["scale"].as_str()), (Some(3), Some("n")));
    assert_eq!(
        serde_json::from_str::<Vec<String>>(md["folo.classes"].as_str().unwrap()).unwrap(),
        classes(3)
    );
    assert!(md.values().all(Value::is_string));

    let entries: Vec<(&String, &Value)> = p.header.iter().filter(|(k, _)| *k != "__metadata__").collect();
    let names: Vec<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
    let mut sorted = names.clone();
    sorted.sort();
    assert_eq!(names, sorted);
    let mut cursor = 0;
    let by_name: BTreeMap<String, Tensor> =
        model.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    assert_eq!(entries.len(), by_name.len());
    for (name, e) in entries {
        assert_eq!(e["dtype"], "F32");
        let off: Vec<usize> =
            e["data_offsets"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let shape: Vec<usize> =
            e["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        assert_eq!((off[0], shape), (cursor, by_name[name].dims().to_vec()));
        assert_eq!(le_f32(&p.data[off[0]..off[1]]), by_name[name].to_vec::<f32>().unwrap(), "{name}");
        cursor = off[1];
    }
    assert_eq!(cursor, p.data.len());

    let back = net(3, &mut Rng::seed(99));
    let r = ModelFile::open(&path)
        .unwrap()
        .load(&back, &LoadOptions::strict(Purpose::Training).with_classes(classes(3)))
        .unwrap();
    assert!(r.loaded.len() == by_name.len() && r.skipped.is_empty() && r.missing.is_empty());
    assert_eq!(state_bits(&back), state_bits(&model));
}

#[test]
fn loading_weights_into_a_warm_linear_refreshes_its_projections() -> Result<()> {
    let (_ng, mut rng) = (folo_core::no_grad(), Rng::seed(213));
    let layer = Linear::new(128, 256, true, &mut rng);
    let x = Tensor::randn([1, 128], 0., 1., &mut rng);
    let project = |l: &Linear| bits(&l.forward(&x).unwrap());
    let mut last = project(&layer);
    assert_eq!(last, project(&layer));
    let id = layer.weight.id();
    for _ in 0..2 {
        let source = Linear::new(128, 256, true, &mut rng);
        let mut bytes = Vec::new();
        write_weights(&mut bytes, &meta(FileKind::Weights, 3), &source)?;
        ModelFile::from_bytes(bytes)?.load(&layer, &LoadOptions::strict(Purpose::Training))?;
        assert_eq!(layer.weight.id(), id);
        let expected = project(&source);
        assert_ne!(last, expected);
        for _ in 0..3 {
            assert_eq!(project(&layer), expected);
        }
        last = expected;
    }
    Ok(())
}

fn hand_built(with_meta: bool) -> Vec<u8> {
    let mut data = vec![7u8, 8, 9];
    for v in [2.0f32, 0.5, -1.25] {
        data.extend(f16::from_f32(v).to_bits().to_le_bytes());
    }
    let mut md = meta(FileKind::Weights, 1).to_map();
    md.extend([
        ("folo.dtype".into(), "F16".into()),
        ("folo.future_key".into(), "kept".into()),
        ("other.tool".into(), "ignored".into()),
    ]);
    let header = format!(
        r#"{{"c.weight":{{"dtype":"F16","shape":[1,2,1,1],"data_offsets":[5,9]}},{}"__note":{{"dtype":"U8","shape":[3],"data_offsets":[0,3]}},"c.bias":{{"dtype":"F16","shape":[1],"data_offsets":[3,5]}}}}"#,
        if with_meta {
            format!(r#""__metadata__":{},"#, serde_json::to_string(&md).unwrap())
        } else {
            String::new()
        }
    );
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    out
}

#[test]
fn calibration_edits_preserve_physical_order_data_and_unrelated_metadata() {
    let source = ModelFile::from_bytes(hand_built(true)).unwrap();
    assert_eq!(source.metadata().rank_table_json(), None);
    let mut bytes = Vec::new();
    source
        .write_with_metadata_edits(&mut bytes, |m| {
            m.insert(Metadata::RANK_TABLE.into(), "opaque rank".into());
            m.insert(Metadata::EDGE_TABLE.into(), "opaque edge".into());
        })
        .unwrap();
    let edited = ModelFile::from_bytes(bytes).unwrap();
    assert_eq!(source.tensor_infos(), edited.tensor_infos());
    assert_eq!(parse_independently(source.raw_bytes()).data, parse_independently(edited.raw_bytes()).data);
    assert_eq!(edited.metadata().rank_table_json(), Some("opaque rank"));
    assert_eq!(edited.metadata().edge_table_json(), Some("opaque edge"));
    for (key, value) in &source.metadata().extra {
        assert_eq!(&edited.metadata().extra[key], value);
    }
}

#[test]
fn reads_a_hand_built_safetensors_blob() {
    let tiny =
        || Sequential::new().push_named("c", Conv2d::new(Conv2dConfig::new(2, 1, 1), &mut Rng::seed(1)));
    let f = ModelFile::from_bytes(hand_built(true)).unwrap();
    assert_eq!(
        (
            f.metadata().dtype,
            f.metadata().extra.get("folo.future_key").map(String::as_str),
            f.warnings().len()
        ),
        (FloatDType::F16, Some("kept"), 1)
    );
    let m = tiny();
    let r = f.load_for_inference(&m).unwrap();
    assert_eq!((r.source, r.loaded.as_slice()), (Source::Model, &["c.weight".into(), "c.bias".into()][..]));
    let c = m.named_parameters();
    assert_eq!(
        (c[0].1.to_vec::<f32>().unwrap(), c[1].1.to_vec::<f32>().unwrap()),
        (vec![0.5, -1.25], vec![2.0])
    );

    let plain = hand_built(false);
    assert!(safetensors::Container::parse(&plain).is_ok());
    assert!(ModelFile::from_bytes(plain.clone()).err().unwrap().to_string().contains("import"));
    let mut md = meta(FileKind::Weights, 1);
    md.dtype = FloatDType::F16;
    let m = tiny();
    ModelFile::import(plain, md).unwrap().load_for_inference(&m).unwrap();
    assert_eq!(m.named_parameters()[0].1.to_vec::<f32>().unwrap(), [0.5, -1.25]);
}

#[test]
fn dense_load_matches_tensor_decode_in_views() {
    struct Target(Tensor);
    impl Module for Target {
        fn visit_tensors(&self, visit: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
            visit("weight", &self.0, TensorKind::Parameter);
        }
    }

    let halves: Vec<_> = (0..=u16::MAX).map(f16::from_bits).collect();
    let floats = vec![0., -0., f32::from_bits(1), f32::INFINITY, f32::from_bits(0xff80_4321), -1.25];
    for (dtype, tensor) in [
        (FloatDType::F16, Tensor::from_vec(halves, [256, 256]).unwrap()),
        (FloatDType::F32, Tensor::from_vec(floats, [2, 3]).unwrap()),
    ] {
        let mut md = meta(FileKind::Weights, 1);
        md.dtype = dtype;
        let [rows, cols] = [tensor.dims()[0], tensor.dims()[1]];
        let mut bytes = Vec::new();
        safetensors::write(&mut bytes, Some(&md.to_map()), &[("weight".into(), tensor)]).unwrap();
        let file = ModelFile::from_bytes(bytes).unwrap();
        let decoded = file.tensor("weight").unwrap();
        for dst in [DType::F32, DType::F16] {
            if dst == DType::F16 && dtype == FloatDType::F32 {
                continue;
            }
            let expected = decoded.to_dtype(dst).unwrap().to_cpu_storage().unwrap();
            let base = Tensor::ones([rows + 2, cols]).to_dtype(dst).unwrap().requires_grad_();
            let view = base.narrow(0, 1, rows).unwrap();
            let strided = Tensor::zeros([cols, rows]).to_dtype(dst).unwrap().t().unwrap();
            for target in [Target(view), Target(strided)] {
                let version = target.0.storage_version();
                file.load_for_inference(&target).unwrap();
                assert_eq!(target.0.storage_version(), version + 1);
                assert_eq!(target.0.to_cpu_storage().unwrap().as_bytes(), expected.as_bytes());
            }
            for row in [0, rows + 1] {
                let edge = base.narrow(0, row, 1).unwrap().to_dtype(DType::F32).unwrap();
                assert_eq!(edge.to_vec::<f32>().unwrap(), vec![1.; cols]);
            }
        }
    }
}

#[test]
fn strict_and_partial_loading() {
    let mut rng = Rng::seed(2);
    let src = net(3, &mut rng);
    perturb(&src, &mut rng);
    let path = tmp("strict.folo");
    save_weights(&path, &meta(FileKind::Weights, 3), &src).unwrap();
    let f = ModelFile::open(&path).unwrap();

    let other = net(5, &mut Rng::seed(3));
    let e = f.load(&other, &LoadOptions::strict(Purpose::Training)).unwrap_err().to_string();
    assert!(e.contains("head.cls.p3.out.weight") && e.contains("head.cls.p3.out.bias"), "{e}");

    let mut swapped = classes(3);
    swapped.swap(0, 1);
    let same = net(3, &mut Rng::seed(4));
    assert!(
        f.load(&same, &LoadOptions::strict(Purpose::Training).with_classes(swapped.clone()))
            .unwrap_err()
            .to_string()
            .contains("partial")
    );
    assert_ne!(state_bits(&same), state_bits(&src));

    let out_w = |m: &Sequential| {
        bits(&m.named_parameters().iter().find(|(n, _)| n == "head.cls.p3.out.weight").unwrap().1)
    };
    let before = out_w(&same);
    let r = f.load(&same, &LoadOptions::partial(Purpose::Training).with_classes(swapped)).unwrap();
    assert_eq!(
        r.skipped.iter().map(|s| (s.name.as_str(), &s.reason)).collect::<Vec<_>>(),
        [
            ("head.cls.p3.out.bias", &SkipReason::ClassMismatch),
            ("head.cls.p3.out.weight", &SkipReason::ClassMismatch)
        ]
    );
    assert_eq!(
        (r.missing.as_slice(), before, r.loaded.len()),
        (
            &["head.cls.p3.out.weight".into(), "head.cls.p3.out.bias".into()][..],
            out_w(&same),
            src.named_tensors().len() - 2
        )
    );

    let r = f.load(&other, &LoadOptions::partial(Purpose::Training)).unwrap();
    assert!(
        r.skipped.len() == 2
            && r.skipped.iter().all(|s| matches!(s.reason, SkipReason::ShapeMismatch { .. }))
    );

    let bigger = Sequential::new()
        .push_named(
            "backbone",
            Sequential::new().push_named("stem", ConvBnAct::new(3, 4, 3, 2, 1, Activation::Silu, &mut rng)),
        )
        .push_named("extra", Conv2d::new(Conv2dConfig::new(4, 4, 1), &mut rng));
    let e = f.load(&bigger, &LoadOptions::strict(Purpose::Training)).unwrap_err().to_string();
    assert!(
        e.contains("missing `extra.weight`") && e.contains("unexpected `head.cls.p3.pw0.conv.weight`"),
        "{e}"
    );
    let r = f.load(&bigger, &LoadOptions::partial(Purpose::Training)).unwrap();
    assert_eq!(r.missing, ["extra.weight", "extra.bias"]);
    assert!(r.skipped.iter().any(|s| s.name == "head.cls.p3.out.bias" && s.reason == SkipReason::NotInModel));
}

#[test]
fn export_fuses_and_matches_unfused_eval() {
    let mut rng = Rng::seed(5);
    let model = net(3, &mut rng);
    perturb(&model, &mut rng);
    model.eval();
    let x = Tensor::randn([2, 3, 8, 8], 0.0, 1.0, &mut rng);
    let want = m_forward(&model, &x).to_vec::<f32>().unwrap();

    let dir = TestDir::new("nn-tests-export");
    let ck = dir.join("export-src.folo");
    save_weights(&ck, &meta(FileKind::Weights, 3), &model).unwrap();
    let src = ModelFile::open(&ck).unwrap();
    for (dtype, tol) in [(FloatDType::F32, 1e-5f32), (FloatDType::F16, 2e-2)] {
        let out = dir.join(format!("export-{}.folo", dtype.as_str()));
        src.export(&out, dtype).unwrap();
        let f = ModelFile::open(&out).unwrap();
        assert!(f.metadata().fused && f.metadata().dtype == dtype && f.metadata().kind == FileKind::Weights);
        assert!(
            f.names(Namespace::Model).iter().all(|n| !n.contains(".bn."))
                && f.info("backbone.stem.conv.bias").is_some()
        );
        let fused = net_fused(3, &mut Rng::seed(6));
        fused.eval();
        assert!(
            f.load(&fused, &LoadOptions::strict(Purpose::Training))
                .unwrap_err()
                .to_string()
                .contains("inference")
        );
        f.load_for_inference(&fused).unwrap();
        assert_max_diff(&m_forward(&fused, &x).to_vec::<f32>().unwrap(), &want, tol, dtype.as_str());
    }
    let fused_t =
        fuse_bn_tensors(model.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect(), BN_EPS)
            .unwrap();
    let f = ModelFile::open(dir.join("export-F32.folo")).unwrap();
    for (n, t) in fused_t {
        assert_eq!(bits(&t), bits(&f.tensor(&n).unwrap()), "{n}");
    }

    // Root ConvBnAct block export + stray BN error.
    let blk = ConvBnAct::new(3, 4, 3, 1, 1, Activation::Silu, &mut rng);
    for _ in 0..2 {
        blk.forward(&Tensor::randn([2, 3, 6, 6], 0.5, 2.0, &mut rng)).unwrap();
    }
    blk.eval();
    let bx = Tensor::randn([1, 3, 6, 6], 0.0, 1.0, &mut rng);
    let bwant = blk.forward(&bx).unwrap().to_vec::<f32>().unwrap();
    let rpath = dir.join("root-block.folo");
    export_module(&rpath, &meta(FileKind::Weights, 3), &blk, FloatDType::F32).unwrap();
    let rf = ModelFile::open(&rpath).unwrap();
    assert_eq!(rf.names(Namespace::Model), ["conv.bias", "conv.weight"]);
    let bfused = ConvBnAct::new_fused(3, 4, 3, 1, 1, Activation::Silu, &mut Rng::seed(9));
    rf.load_for_inference(&bfused).unwrap();
    assert_max_diff(&bfused.forward(&bx).unwrap().to_vec::<f32>().unwrap(), &bwant, 1e-5, "root block");
    assert!(
        fuse_bn_tensors(
            vec![
                ("conv.weight".into(), Tensor::ones([1, 1, 1, 1])),
                ("bn.running_mean".into(), Tensor::zeros([1]))
            ],
            BN_EPS
        )
        .is_err()
    );
}

#[test]
fn weights_file_accepts_optional_unfused_ema_and_validates_strictly() {
    let dir = TestDir::new("nn-weights-ema");
    let model = net(3, &mut Rng::seed(42));
    let ema_model = net(3, &mut Rng::seed(99));
    let mut md = meta(FileKind::Weights, 3);
    md.extra.insert("folo.epoch".into(), "1".into());
    md.extra.insert("folo.step".into(), "4".into());
    let map = md.to_map();
    let mut tensors: Vec<(String, Tensor)> =
        model.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    tensors.extend(ema_model.named_tensors().into_iter().map(|t| (format!("ema.{}", t.name), t.tensor)));

    let path = dir.join("step.folo");
    safetensors::write_file(&path, Some(&map), &tensors).unwrap();
    let file = ModelFile::open(&path).unwrap();
    assert!(file.metadata().kind == FileKind::Weights && file.checkpoint().is_none() && file.has_ema());
    assert_eq!(file.metadata().extra.get("folo.step").map(String::as_str), Some("4"));

    for (purpose, want_src, want_m, seed) in
        [(Purpose::Inference, Source::Ema, &ema_model, 1), (Purpose::Training, Source::Model, &model, 2)]
    {
        let dst = net(3, &mut Rng::seed(seed));
        assert_eq!(file.load(&dst, &LoadOptions::strict(purpose)).unwrap().source, want_src);
        assert_eq!(state_bits(&dst), state_bits(want_m));
    }

    // Export strips ema.* and snapshot/checkpoint keys (`folo.epoch`, `folo.step`) and produces a clean fused weights file.
    let exported = dir.join("exported.folo");
    file.export(&exported, FloatDType::F32).unwrap();
    let ef = ModelFile::open(&exported).unwrap();
    assert!(!ef.has_ema() && ef.metadata().fused);
    assert!(
        !ef.metadata().extra.contains_key("folo.epoch") && !ef.metadata().extra.contains_key("folo.step")
    );

    // Reject fused weights with ema.*, ema.__updates, partial ema.*, shape mismatches, and dtype mismatches.
    let mut fused_map = map.clone();
    fused_map.insert("folo.fused".into(), "true".into());
    assert!(rewrite(&fused_map, &tensors).is_err());

    let mut with_counter = tensors.clone();
    with_counter
        .push(("ema.__updates".into(), Tensor::from_vec(vec![4i64], folo_core::Shape::scalar()).unwrap()));
    assert!(rewrite(&map, &with_counter).is_err());
    assert!(rewrite(&map, &tensors[..tensors.len() - 1]).is_err());

    let last = tensors.len() - 1;
    let n = tensors[last].1.numel();
    let shape = tensors[last].1.dims().to_vec();
    for replacement in [
        Tensor::zeros([1]),
        tensors[last].1.to_dtype(folo_core::DType::F16).unwrap(),
        Tensor::from_vec(vec![0u8; n], shape).unwrap(),
    ] {
        let mut bad = tensors.clone();
        bad[last].1 = replacement;
        assert!(rewrite(&map, &bad).is_err());
    }
}
