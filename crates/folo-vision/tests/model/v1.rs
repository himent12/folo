//! `docs/MODEL.md` §10.1 / §10.2: block and whole-model tests for the FOLO v1 detector family.

use std::path::PathBuf;

use folo_core::testing::grad_check;
use folo_nn::io::{FloatDType, LoadOptions, ModelFile, Purpose, SkipReason};
use folo_nn::{Forward, Layer, init};
use folo_test_support::TestFile;
use folo_vision::fusion::BoxFusion;
use folo_vision::model::LAYER_NAMES;
use folo_vision::model::blocks::{Attention, Bottleneck, C2Psa, C3k, C3k2, Init, PsaBlock, Sppf};
use folo_vision::nms::{non_max_suppression, non_max_suppression_with};
use folo_vision::predict::letterbox_on_host;

use crate::*;

const SCALES: [&str; 5] = ["n", "s", "m", "l", "x"];
#[rustfmt::skip]
const LAYER_PARAMS: [[usize; 24]; 5] = [
    [464, 4672, 6640, 36992, 26080, 147712, 87040, 295424, 346112, 164608, 249728, 0, 0, 111296, 0, 0, 32096, 36992, 0, 86720, 147712, 0, 378880, 464896],
    [928, 18560, 26080, 147712, 103360, 590336, 346112, 1180672, 1380352, 656896, 990976, 0, 0, 443776, 0, 0, 127680, 147712, 0, 345472, 590336, 0, 1511424, 850352],
    [1856, 73984, 111872, 590336, 444928, 2360320, 1380352, 2360320, 1380352, 656896, 990976, 0, 0, 1642496, 0, 0, 542720, 590336, 0, 1511424, 2360320, 0, 1642496, 1472688],
    [1856, 73984, 173824, 590336, 691712, 2360320, 2234368, 2360320, 2234368, 656896, 1455616, 0, 0, 2496512, 0, 0, 756736, 590336, 0, 2365440, 2360320, 0, 2496512, 1472688],
    [2784, 166272, 389760, 1327872, 1553664, 5309952, 5022720, 5309952, 5022720, 1476864, 3264768, 0, 0, 5612544, 0, 0, 1700352, 1327872, 0, 5317632, 5309952, 0, 5612544, 3237936],
];
#[rustfmt::skip]
const TOTALS: [[usize; 2]; 5] = [[2_624_064, 2_590_604], [9_458_736, 9_429_324], [20_114_672, 20_056_076], [25_372_144, 25_313_548], [56_966_160, 56_878_380]];
const NAMED: [(usize, usize); 5] = [(255, 162), (255, 162), (330, 212), (513, 334), (513, 334)];
#[rustfmt::skip]
const LAYER_CHANNELS: [[usize; 23]; 5] = [
    [16, 32, 64, 64, 128, 128, 128, 256, 256, 256, 256, 256, 384, 128, 128, 256, 64, 64, 192, 128, 128, 384, 256],
    [32, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 768, 256, 256, 512, 128, 128, 384, 256, 256, 768, 512],
    [64, 128, 256, 256, 512, 512, 512, 512, 512, 512, 512, 512, 1024, 512, 512, 1024, 256, 256, 768, 512, 512, 1024, 512],
    [64, 128, 256, 256, 512, 512, 512, 512, 512, 512, 512, 512, 1024, 512, 512, 1024, 256, 256, 768, 512, 512, 1024, 512],
    [96, 192, 384, 384, 768, 768, 768, 768, 768, 768, 768, 768, 1536, 768, 768, 1536, 384, 384, 1152, 768, 768, 1536, 768],
];
const LAYER_STRIDE: [usize; 23] =
    [2, 4, 4, 8, 8, 16, 16, 32, 32, 32, 32, 16, 16, 16, 8, 8, 8, 16, 16, 16, 32, 32, 32];

fn scratch(tag: &str) -> TestFile {
    TestFile::new(&format!("vision-model-{tag}"), "m.folo")
}

fn check_layer_shapes(k: usize, m: &FoloModel, b: usize, h: usize, w: usize) {
    let mut seen = 0;
    let out = m
        .forward_traced(&Tensor::zeros([b, 3, h, w]), &mut |l, y| {
            let s = LAYER_STRIDE[l];
            assert_eq!(y.dims(), [b, LAYER_CHANNELS[k][l], h / s, w / s]);
            seen += 1;
        })
        .unwrap();
    let a = (h / 8) * (w / 8) + (h / 16) * (w / 16) + (h / 32) * (w / 32);
    assert_eq!(
        (seen, out.box_raw.dims(), out.cls_raw.dims(), out.num_anchors()),
        (23, &[b, 64, a][..], &[b, m.num_classes(), a][..], a)
    );
}

#[test]
fn v1_compact_cls_channels_pyramid_kernels_and_decode_edges() {
    // 1. compact_box + cls_channels 365->80 transfer
    {
        let (_g, mut cfg) = (no_grad(), ModelConfig::new("n", 80).unwrap());
        cfg.compact_box = true;
        for mut other in [ModelConfig::new("s", 80).unwrap(), ModelConfig::new_v2("n", 80).unwrap()] {
            other.compact_box = true;
            assert!(other.validate().is_err());
        }
        let mut m = FoloModel::with_rng(cfg.clone(), &mut CoreRng::seed(2316)).unwrap();
        assert_eq!(m.num_parameters(), 2_366_352);
        m.eval();
        m.fuse().unwrap();
        assert_eq!(m.num_parameters(), 2_358_736);
        let p = scratch("compact-fused");
        m.save(&p).unwrap();
        let m = FoloModel::open(&p).unwrap();
        let x = rand_img_tensor(1, 192, 256, 2317);
        let dense = m.forward(&x).unwrap();
        let nms = NmsConfig {
            conf: 0.0001,
            fusion: BoxFusion::Sebf,
            score: folo_vision::fusion::ScoreRule::DflRank,
            ..Default::default()
        };
        let sp = m.predict_candidates(&x, &nms).unwrap();
        assert!(
            !sp[0].cands.is_empty()
                && m.finish_candidates(&sp[0], &nms) == dense.detections(&nms).unwrap()[0]
        );

        let mut src_cfg = ModelConfig::new("n", 365).unwrap();
        (src_cfg.compact_box, src_cfg.cls_channels) = (true, Some(80));
        let mut src = FoloModel::with_rng(src_cfg, &mut CoreRng::seed(2319)).unwrap();
        src.set_classes((0..365).map(|i| format!("c{i}")).collect()).unwrap();
        let sp365 = scratch("o365-cls80");
        src.save(&sp365).unwrap();
        let mut dst_cfg = ModelConfig::new("n", 80).unwrap();
        dst_cfg.compact_box = true;
        let mut dst = FoloModel::with_rng(dst_cfg, &mut CoreRng::seed(2320)).unwrap();
        dst.set_classes((0..80).map(|i| format!("c{i}")).collect()).unwrap();
        let (load, cm) =
            dst.transfer_from_with_options(&ModelFile::open(&sp365).unwrap(), false, true).unwrap();
        let cm = cm.expect("class match");
        assert!(
            load.skipped.iter().all(|s| s.name.ends_with(".out.weight") || s.name.ends_with(".out.bias"))
        );
        assert_eq!((cm.matched_classes, cm.target_classes, cm.tensors_sliced), (80, 80, 6));
    }

    // 2. Stride-2 downsample kernel & fused pyramid parity
    let (mn, xn) = (fused_v1("n", 3, HeadMode::O2m, 2318, true), rand_img_tensor(1, 384, 640, 2319));
    run_cpu_pool(4, || {
        let (mut stem, mut first) = (None, None);
        let traced = mn
            .forward_traced(&xn, &mut |i, y| {
                if i == 0 {
                    stem = Some(y.clone());
                } else if i == 1 {
                    first = Some(y.clone());
                }
            })
            .unwrap();
        let (conv, inp, out) = (&mn.backbone.down2.conv, stem.unwrap(), first.unwrap());
        if let Some(v) =
            folo_core::cpu::try_downsample_silu(&inp, &conv.weight, conv.bias.as_ref().unwrap()).unwrap()
        {
            assert_bits_eq(&out, &v, "stride-2");
        }
        assert!(
            f32s(&out)
                .iter()
                .zip(f32s(&mn.backbone.down2.forward(&inp).unwrap()))
                .all(|(a, b)| (a - b).abs() < 2e-4 + 1e-4 * b.abs())
        );
        let fast = mn.forward(&xn).unwrap();
        assert_bits_eq(&fast.box_raw, &traced.box_raw, "down2 box");
        assert_bits_eq(&fast.cls_raw, &traced.cls_raw, "down2 cls");
    });

    // 3. O2O fallback when removed + scalar box_raw rejection + signed DFL decode
    let mut mo = FoloModel::with_rng(v1_head_cfg("n", 3, "o2o"), &mut CoreRng::seed(441)).unwrap();
    mo.set_head_mode(HeadMode::O2o).unwrap();
    mo.eval();
    mo.head.o2o = None;
    let (_g, xz) = (no_grad(), Tensor::zeros([1, 3, 32, 32]));
    assert!(
        mo.forward(&xz).unwrap().mode == HeadMode::O2m
            && mo.forward_head(&xz, HeadMode::O2o).is_err()
            && mo.forward_with_pyramid(&xz).is_err()
    );

    let mut anchors = folo_vision::decode::make_anchors(8, 8, &[8], 0.5);
    assert!(
        folo_vision::model::HeadOutput {
            box_raw: Tensor::zeros([]),
            cls_raw: Tensor::zeros([1, 1, 1]),
            anchors: anchors.clone(),
            reg_max: 2,
            num_classes: 1,
            mode: HeadMode::O2m,
            o2o: None
        }
        .decode_images()
        .is_err()
    );
    anchors.dfl_margin = 4;
    let head = folo_vision::model::HeadOutput {
        box_raw: Tensor::from_slice(&[5., 3., 2., 6., 1., 7., 2., 6.].map(f32::ln), [1, 8, 1]).unwrap(),
        cls_raw: Tensor::zeros([1, 1, 1]),
        anchors,
        reg_max: 2,
        num_classes: 1,
        mode: HeadMode::O2m,
        o2o: None,
    };
    for bbox in [
        head.decode_images().unwrap()[0].0[0],
        head.decode_on_device().unwrap()[0].0[0],
        head.detections(&NmsConfig::default()).unwrap()[0][0].bbox,
    ] {
        assert!(bbox.to_array().into_iter().zip([5., 2., 7., 6.]).all(|(a, e)| (a - e).abs() < 1e-5));
    }
}

#[test]
fn v1_blocks_scales_params_golden_names_shapes_priors_and_gradients() {
    let mut grng = CoreRng::seed(3);
    let mut gi = Init::new(&mut grng);
    assert!(Attention::new(10, 3, &mut gi).is_err());
    let grad_blocks: Vec<(&str, Box<dyn Layer>, usize)> = vec![
        ("bottleneck", Box::new(Bottleneck::new(8, 8, 0.5, &mut gi)), 8),
        ("c3k", Box::new(C3k::new(8, 8, 2, 0.5, &mut gi)), 8),
        ("c3k2", Box::new(C3k2::new(8, 8, 1, false, 0.5, &mut gi)), 8),
        ("c3k2/c3k", Box::new(C3k2::new(8, 8, 1, true, 0.5, &mut gi)), 8),
        ("sppf", Box::new(Sppf::new(8, 8, 5, &mut gi)), 8),
        ("attention", Box::new(Attention::new(8, 1, &mut gi).unwrap()), 8),
        ("psa", Box::new(PsaBlock::new(8, &mut gi).unwrap()), 8),
        ("c2psa", Box::new(C2Psa::new(16, 1, &mut gi).unwrap()), 16),
    ];
    for (name, b, c) in grad_blocks {
        let x = Tensor::randn([2, c, 6, 6], 0.0, 1.0, &mut CoreRng::seed(7));
        grad_check(|xs| nn_err(b.forward(&xs[0])), &[x]).unwrap_or_else(|e| panic!("{name}: {e}"));
    }

    let _g = no_grad();
    for (k, scale) in SCALES.iter().enumerate() {
        for (j, nc) in [80, 4].into_iter().enumerate() {
            let m = v1_model(scale, nc);
            assert_eq!(
                (m.num_parameters(), m.named_parameters().len(), m.named_buffers().len()),
                (TOTALS[k][j], NAMED[k].0, NAMED[k].1)
            );
            let mut layers = [0; 24];
            for (n, t) in m.named_parameters() {
                let l = LAYER_NAMES
                    .iter()
                    .position(|p| !p.is_empty() && n.strip_prefix(p).is_some_and(|r| r.starts_with('.')))
                    .unwrap();
                layers[l] += t.numel();
            }
            assert!(layers[..23] == LAYER_PARAMS[k][..23] && (nc != 80 || layers[23] == LAYER_PARAMS[k][23]));
            if nc == 80 {
                m.eval();
                check_layer_shapes(k, &m, 1, 64, 96);
            }
        }
    }
    let mn = v1_model("n", 80);
    let got: String =
        mn.named_tensors().iter().map(|t| format!("{} {:?}\n", t.name, t.tensor.dims())).collect();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/folo-n-names.txt");
    if std::env::var_os("FOLO_BLESS").is_some() {
        std::fs::write(&path, &got).unwrap();
    }
    assert!(got == std::fs::read_to_string(&path).expect("golden").replace("\r\n", "\n"));
    mn.eval();
    for bad in [[1, 3, 100, 64], [1, 1, 64, 64], [0, 3, 64, 64]] {
        assert!(mn.forward(&Tensor::zeros(bad)).is_err());
    }

    // Class bias & DFL box priors
    let m4 = v1_model("n", 4);
    for l in &m4.head.levels {
        init::constant_(&l.box_branch.out.weight, 0.0).unwrap();
        init::constant_(&l.cls_branch.out.weight, 0.0).unwrap();
    }
    m4.eval();
    let out = m4.forward(&rand_img_tensor(1, 64, 64, 1)).unwrap();
    let (cls, a) = (f32s(&out.cls_raw), out.num_anchors());
    assert!((0..a).all(|idx| cls[idx] == init::cls_bias_prior(4, out.anchors.strides[idx] as u32)));
    assert!(out.decode_images().unwrap()[0].0.iter().enumerate().all(|(idx, b)| {
        let s = out.anchors.strides[idx];
        (b.width() - 15.0 * s).abs() < 1e-3 && (b.height() - 15.0 * s).abs() < 1e-3
    }));
    assert!((init::cls_bias_prior(80, 8) - -11.5366).abs() < 1e-4);
}

#[test]
fn fused_f16_uploads_each_tensor_once_without_changing_bits() -> folo_nn::Result<()> {
    use folo_core::backend::{Backend, View, register_backend};
    use folo_core::{CpuStorage, Device, DeviceStorage, Layout, Result, Storage, f16};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Uploads(Mutex<Vec<usize>>);
    impl Backend for Uploads {
        fn name(&self) -> &'static str {
            "uploads"
        }
        fn upload(&self, device: Device, data: &CpuStorage) -> Result<Storage> {
            self.0.lock().unwrap().push(data.as_bytes().len());
            Ok(Storage::Device(DeviceStorage::new(device, data.dtype(), data.len(), data.clone())))
        }
        fn download(&self, src: View<'_>) -> Result<CpuStorage> {
            let Storage::Device(buf) = src.storage else { unreachable!() };
            assert_eq!(src.layout.contiguous_range(), Some(0..buf.len()));
            Ok(buf.downcast_ref::<CpuStorage>().unwrap().clone())
        }
        fn full(&self, _: Device, _: DType, _: usize, _: f64) -> Result<Storage> {
            unreachable!()
        }
        fn copy_strided(&self, _: View<'_>) -> Result<Storage> {
            unreachable!()
        }
        fn copy_into(&self, _: &mut Storage, _: &Layout, _: View<'_>) -> Result<()> {
            panic!("unexpected copy")
        }
        fn cast(&self, _: View<'_>, _: DType) -> Result<Storage> {
            unreachable!()
        }
    }

    let mut model = v1_model("n", 3);
    model.fuse()?;
    model.to_dtype(DType::F16)?;
    model.set_coco_fit(true);
    let w = model.parameters().into_iter().find(|t| t.numel() >= 65_536).unwrap();
    init::copy_(
        &w,
        &Tensor::from_vec((0..=u16::MAX).cycle().take(w.numel()).map(f16::from_bits).collect(), w.dims())?,
    )?;
    let mut bytes = Vec::new();
    folo_nn::io::write_weights(&mut bytes, &model.metadata()?, &model)?;
    let (file, dev, backend) = (ModelFile::from_bytes(bytes)?, Device::Gpu(71), Arc::new(Uploads::default()));
    register_backend(dev, backend.clone())?;

    let mut empty = Vec::new();
    folo_nn::io::safetensors::write(&mut empty, Some(&file.metadata().to_map()), &[])?;
    let empty = ModelFile::from_bytes(empty)?;
    assert!(matches!(
        FoloModel::from_file_for_inference(&empty, Device::Gpu(72), DType::F16),
        Err(folo_nn::Error::Core(folo_core::Error::BackendNotRegistered(_)))
    ));
    assert!(
        matches!(FoloModel::from_file_for_inference(&empty, dev, DType::F16), Err(folo_nn::Error::Load(_)))
            && backend.0.lock().unwrap().is_empty()
    );

    let loaded = FoloModel::from_file_for_inference(&file, dev, DType::F16)?;
    assert!(loaded.is_fused() && !loaded.is_training() && loaded.coco_fit());
    let uploads = backend.0.lock().unwrap();
    assert_eq!(
        (uploads.len(), uploads.iter().sum::<usize>()),
        (file.tensor_infos().len(), file.tensor_infos().iter().map(|t| 2 * t.numel()).sum())
    );
    for (name, t) in loaded.state() {
        assert!(
            (t.device(), t.dtype()) == (dev, DType::F16)
                && t.to_cpu_storage()?.as_bytes() == file.tensor(&name)?.to_cpu_storage()?.as_bytes()
        );
    }
    Ok(())
}

#[test]
fn v1_backward_fuse_io_transfer_and_decode_parity() {
    let m_tr = v1_model("n", 80);
    let out = m_tr.forward(&rand_img_tensor(2, 128, 128, 2)).unwrap();
    let grads = mean_sq(&out.box_raw)
        .add(&out.cls_raw.sigmoid().unwrap().mean_all().unwrap())
        .unwrap()
        .backward()
        .unwrap();
    for (name, p) in m_tr.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("no grad `{name}`"));
        assert!(g.dims() == p.dims() && f32s(g).iter().all(|v| v.is_finite()), "{name}");
    }

    let mut cfg = ModelConfig::new("n", 3).unwrap();
    cfg.dfl_margin = 4;
    let mut m = FoloModel::with_rng(cfg, &mut CoreRng::seed(5)).unwrap();
    m.set_classes(["cat", "dog", "bird"].map(String::from).to_vec()).unwrap();
    randomize_bn_params(&m, 6, (0.8, 1.2), (-0.1, 0.1));
    let path = scratch("roundtrip");
    m.save(&path).unwrap();
    let file = ModelFile::open(&path).unwrap();
    let (back, rep) = FoloModel::from_file(&file, Purpose::Training).unwrap();
    assert!(
        rep.skipped.is_empty()
            && rep.missing.is_empty()
            && module_bits(&back) == module_bits(&m)
            && back.config().dfl_margin == 4
    );
    let mut dst = v1_model("n", 3);
    dst.set_classes(m.classes().to_vec()).unwrap();
    assert!(dst.load(&file, LoadOptions::strict(Purpose::Inference)).is_err());
    dst.transfer_from(&file).unwrap();
    assert!(same_values(&dst.backbone.stem.conv.weight, &m.backbone.stem.conv.weight));
    drop(file);

    m.eval();
    let (x, _g) = (rand_img_tensor(2, 128, 160, 4), no_grad());
    let (want_dec, opened) = (m.forward(&x).unwrap().decode().unwrap(), FoloModel::open(&path).unwrap());
    m.fuse().unwrap();
    assert!(m.is_fused() && m.named_buffers().is_empty());
    assert_rel_close(
        &f32s(&m.forward(&x).unwrap().decode().unwrap()),
        &f32s(&want_dec),
        1e-4,
        "fused decode",
    );

    let (fused_p, half_p) = (scratch("fused"), scratch("f16"));
    m.save(&fused_p).unwrap();
    assert!(
        FoloModel::open(&fused_p).unwrap().is_fused()
            && FoloModel::from_file(&ModelFile::open(&fused_p).unwrap(), Purpose::Training).is_err()
    );
    opened.export(&half_p, FloatDType::F16).unwrap();
    assert_rel_close(
        &f32s(&FoloModel::open(&half_p).unwrap().forward(&x).unwrap().decode().unwrap()),
        &f32s(&want_dec),
        2e-2,
        "f16 export",
    );

    let (src, tpath) = (v1_model("n", 80), scratch("transfer"));
    src.save(&tpath).unwrap();
    let dst4 = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut CoreRng::seed(9)).unwrap();
    let trep = dst4.transfer_from(&ModelFile::open(&tpath).unwrap()).unwrap();
    assert!(
        trep.skipped.iter().filter(|s| s.reason == SkipReason::ClassMismatch).count() == 6
            && same_values(&src.backbone.stage4.cv1.conv.weight, &dst4.backbone.stage4.cv1.conv.weight)
    );

    // Shared-storage decode & Vote/DFL fusion parity + letterbox_on_host validation
    let (rng, m7) = (&mut CoreRng::seed(11), v1_model("n", 7));
    let anchors = m7.anchors(96, 64);
    let out = folo_vision::model::HeadOutput {
        box_raw: Tensor::randn([2, 64, anchors.len()], 0., 2., rng),
        cls_raw: Tensor::randn([2, 7, anchors.len()], -2.5, 2., rng),
        anchors,
        reg_max: 16,
        num_classes: 7,
        mode: HeadMode::O2m,
        o2o: None,
    };
    let nms = NmsConfig { conf: 0.05, classes: Some(vec![0, 3, 6]), ..Default::default() };
    let decoded = out.decode_images().unwrap();
    let want: Vec<_> = decoded.iter().map(|(bx, sc)| non_max_suppression(bx, sc, 7, &nms)).collect();
    let joint = Tensor::cat(&[&out.box_raw, &out.cls_raw], 1).unwrap();
    let shared = folo_vision::model::HeadOutput {
        box_raw: joint.narrow(1, 0, 64).unwrap(),
        cls_raw: joint.narrow(1, 64, 7).unwrap(),
        ..out.clone()
    };
    assert!(shared.box_raw.same_storage(&shared.cls_raw) && shared.detections(&nms).unwrap() == want);
    let prec = out.side_precisions().unwrap();
    let fcfg = NmsConfig { fusion: BoxFusion::Dfl, fusion_iou: 0.5, ..nms };
    assert_eq!(
        out.detections(&fcfg).unwrap(),
        decoded
            .iter()
            .zip(&prec)
            .map(|((bx, sc), p)| non_max_suppression_with(bx, sc, Some(p), 7, &fcfg))
            .collect::<Vec<_>>()
    );

    let opts = folo_data::LetterboxOptions::default();
    let limgs = [folo_data::Image::new(40, 30, [1, 2, 3]), folo_data::Image::new(20, 50, [4, 5, 6])];
    let ok = limgs.each_ref().map(|im| folo_data::Letterbox::compute(im.width, im.height, 64, 64, &opts));
    assert!(
        letterbox_on_host(&limgs, &ok).unwrap().dims() == [2, 3, 64, 64]
            && letterbox_on_host(&[], &[]).is_err()
            && letterbox_on_host(&limgs, &[ok[1], ok[0]]).is_err()
    );
}
