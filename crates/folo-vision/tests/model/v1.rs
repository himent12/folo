//! docs/MODEL.md §10.1 / §10.2: block and whole-model tests for the FOLO v1 detector family.

use std::path::PathBuf;

use folo_core::testing::grad_check;
use folo_nn::io::{FloatDType, LoadOptions, ModelFile, Purpose, SkipReason};
use folo_nn::{Forward, Layer, init};
use folo_test_support::TestFile;
use folo_vision::fusion::BoxFusion;
use folo_vision::model::LAYER_NAMES;
use folo_vision::model::blocks::{Attention, Bottleneck, C2Psa, C3k, C3k2, Init, PsaBlock, Sppf};
use folo_vision::nms::{non_max_suppression, non_max_suppression_with};
use folo_vision::predict::{PredictConfig, Predictor, letterbox_on_host};

use crate::*;

#[test]
fn compact_box_preserves_bin_geometry_and_dense_candidate_parity() {
    let _guard = no_grad();
    let mut cfg = ModelConfig::new("n", 80).unwrap();
    assert!(!serde_json::to_string(&cfg).unwrap().contains("compact_box"));
    cfg.compact_box = true;
    for mut other in [ModelConfig::new("s", 80).unwrap(), ModelConfig::new_v2("n", 80).unwrap()] {
        other.compact_box = true;
        assert!(other.validate().unwrap_err().to_string().contains("compact_box"));
    }
    let mut m = FoloModel::with_rng(cfg.clone(), &mut CoreRng::seed(2316)).unwrap();
    assert_eq!(m.num_parameters(), 2_366_352);
    m.eval();
    m.fuse().unwrap();
    assert_eq!(m.num_parameters(), 2_358_736);
    let path = scratch("compact-fused");
    m.save(&path).unwrap();
    let m = FoloModel::open(&path).unwrap();
    assert_eq!(m.config(), &cfg);
    let x = rand_img_tensor(1, 192, 256, 2317);
    let dense = m.forward(&x).unwrap();
    assert_eq!(dense.box_raw.dims(), &[1, 64, 1008]);
    assert_eq!(dense.cls_raw.dims(), &[1, 80, 1008]);
    let nms = NmsConfig {
        conf: 0.0001,
        fusion: BoxFusion::Sebf,
        score: folo_vision::fusion::ScoreRule::DflRank,
        ..Default::default()
    };
    let sparse = m.predict_candidates(&x, &nms).unwrap();
    assert!(!sparse[0].cands.is_empty());
    assert_eq!(m.finish_candidates(&sparse[0], &nms), dense.detections(&nms).unwrap()[0]);
    cfg.head = "o2o".into();
    let dual = FoloModel::with_rng(cfg, &mut CoreRng::seed(2318)).unwrap();
    for level in dual.head.levels.iter().chain(dual.head.o2o.as_ref().unwrap()) {
        let branch = &level.box_branch;
        assert_eq!(branch.conv1.conv.weight.dims(), &[32, 24, 3, 3]);
        assert_eq!(branch.out.weight.dims(), &[64, 32, 1, 1]);
    }
}

#[test]
fn cls_channels_enables_full_head_365_to_80_nano_transfer() {
    let _guard = no_grad();
    let default_cfg = ModelConfig::new("n", 80).unwrap();
    assert!(!serde_json::to_string(&default_cfg).unwrap().contains("cls_channels"));
    for bad in [
        ModelConfig { cls_channels: Some(0), ..default_cfg.clone() },
        ModelConfig { cls_channels: Some(4097), ..default_cfg.clone() },
        ModelConfig { cls_channels: Some(80), ..ModelConfig::new_v2("n", 80).unwrap() },
    ] {
        assert!(bad.validate().unwrap_err().to_string().contains("cls_channels"));
    }

    // Pretrain 365-class compact folo-n with cls_channels=80 matching 80-class COCO's default c_cls=80.
    let mut src_cfg = ModelConfig::new("n", 365).unwrap();
    src_cfg.compact_box = true;
    src_cfg.cls_channels = Some(80);
    let mut src = FoloModel::with_rng(src_cfg.clone(), &mut CoreRng::seed(2319)).unwrap();
    let src_classes: Vec<String> = (0..365).map(|i| format!("c{i}")).collect();
    src.set_classes(src_classes).unwrap();
    let src_path = scratch("o365-cls80");
    src.save(&src_path).unwrap();
    let reopened = FoloModel::open(&src_path).unwrap();
    assert_eq!(reopened.config(), &src_cfg);
    assert_eq!(reopened.head.c_cls, 80);

    // Transfer into canonical 80-class compact folo-n (cls_channels=None): every cls conv + matched class row transfers.
    let mut dst_cfg = ModelConfig::new("n", 80).unwrap();
    dst_cfg.compact_box = true;
    let mut dst = FoloModel::with_rng(dst_cfg, &mut CoreRng::seed(2320)).unwrap();
    let dst_classes: Vec<String> = (0..80).map(|i| format!("c{i}")).collect();
    dst.set_classes(dst_classes).unwrap();
    let src_file = ModelFile::open(&src_path).unwrap();
    let (load, class_match) = dst.transfer_from_with_options(&src_file, false, true).unwrap();
    let cm = class_match.expect("semantic class match report");
    assert!(load.skipped.iter().all(|s| s.name.ends_with(".out.weight") || s.name.ends_with(".out.bias")));
    assert_eq!(cm.matched_classes, 80);
    assert_eq!(cm.target_classes, 80);
    assert_eq!(cm.tensors_sliced, 6);
    dst.eval();
    dst.fuse().unwrap();
    assert_eq!(dst.num_parameters(), 2_358_736);
}

#[test]
fn nano_downsampling_uses_the_same_kernel_when_traced() {
    let m = fused_v1("n", 3, HeadMode::O2m, 2318, true);
    let x = rand_img_tensor(1, 384, 640, 2319);
    run_cpu_pool(4, || {
        let mut stem = None;
        let mut first = None;
        let traced = m
            .forward_traced(&x, &mut |index, y| {
                if index == 0 {
                    stem = Some(y.clone())
                }
                if index == 1 {
                    first = Some(y.clone())
                }
            })
            .unwrap();
        let conv = &m.backbone.down2.conv;
        let input = stem.unwrap();
        let out = first.unwrap();
        if let Some(v) =
            folo_core::cpu::try_downsample_silu(&input, &conv.weight, conv.bias.as_ref().unwrap()).unwrap()
        {
            assert_bits_eq(&out, &v, "stride-two projection");
        }
        let direct = m.backbone.down2.forward(&input).unwrap();
        let values = |t: &Tensor| t.to_vec::<f32>().unwrap();
        assert!(values(&out).iter().zip(values(&direct)).all(|(x, y)| (x - y).abs() < 2e-4 + 1e-4 * y.abs()));
        let fast = m.forward(&x).unwrap();
        assert_bits_eq(&fast.box_raw, &traced.box_raw, "boxes with stride-two projection");
        assert_bits_eq(&fast.cls_raw, &traced.cls_raw, "classes with stride-two projection");
    });
}

#[test]
fn fused_nano_pyramid_matches_explicit_resize_concat_bit_for_bit() {
    check_pyramid("n", 1);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn fused_small_pyramid_matches_explicit_resize_concat_bit_for_bit() {
    check_pyramid("s", 1);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn batched_nano_pyramid_matches_explicit_resize_concat_bit_for_bit() {
    check_pyramid("n", 2);
}

fn check_pyramid(scale: &str, batch: usize) {
    // Warm up BatchNorm so the folded convolutions include nonzero biases.
    let m = fused_v1(scale, 3, HeadMode::O2m, 2316, true);
    let x = rand_img_tensor(batch, 256, 320, 2317);
    // Both projections clear the dispatch threshold in a four-worker pool.
    let y = run_cpu_pool(4, || m.forward(&x)).unwrap();
    let _guard = no_grad();
    // Tracing materializes both upsampled feature maps and both concatenations.
    let mut observed = Vec::new();
    let reference = m
        .forward_traced(&x, &mut |l, _| {
            if [11, 12, 14, 15].contains(&l) {
                observed.push(l);
            }
        })
        .unwrap();
    assert_eq!(observed, [11, 12, 14, 15]);
    assert_bits_eq(&y.box_raw, &reference.box_raw, "box logits");
    assert_bits_eq(&y.cls_raw, &reference.cls_raw, "class logits");
}

#[test]
fn default_forward_keeps_the_o2m_fallback_when_o2o_was_removed() {
    let mut cfg = ModelConfig::new("n", 3).unwrap();
    cfg.head = "o2o".into();
    let mut m = FoloModel::with_rng(cfg, &mut CoreRng::seed(441)).unwrap();
    m.set_head_mode(HeadMode::O2o).unwrap();
    m.eval();
    m.head.o2o = None;
    let _guard = no_grad();
    let x = Tensor::zeros([1, 3, 32, 32]);
    assert_eq!(m.forward(&x).unwrap().mode, HeadMode::O2m);
    assert!(m.forward_head(&x, HeadMode::O2o).is_err());
    assert!(m.forward_with_pyramid(&x).is_err());
}

#[test]
fn cpu_decode_rejects_scalar_box_logits() {
    let head = folo_vision::model::HeadOutput {
        box_raw: Tensor::zeros([]),
        cls_raw: Tensor::zeros([1, 1, 1]),
        anchors: folo_vision::decode::make_anchors(8, 8, &[8], 0.5),
        reg_max: 2,
        num_classes: 1,
        mode: HeadMode::O2m,
        o2o: None,
    };
    assert!(head.decode_images().is_err());
}

#[test]
fn signed_dfl_decodes_a_box_wholly_to_the_right_of_its_anchor() {
    let mut anchors = folo_vision::decode::make_anchors(8, 8, &[8], 0.5);
    anchors.dfl_margin = 4;
    // DFL expectations in pixels are [3,6,7,6]. Removing the margin gives
    // [-1,2,3,2] at (4,4), so even the left edge lies beyond the anchor.
    let logits = [5., 3., 2., 6., 1., 7., 2., 6.].map(f32::ln);
    let head = folo_vision::model::HeadOutput {
        box_raw: Tensor::from_slice(&logits, [1, 8, 1]).unwrap(),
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
        for (actual, expected) in bbox.to_array().into_iter().zip([5., 2., 7., 6.]) {
            assert!((actual - expected).abs() < 1e-5, "{bbox:?}");
        }
    }
}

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
const TOTALS: [[usize; 3]; 5] = [[2_624_064, 2_590_604, 2_590_019], [9_458_736, 9_429_324, 9_428_163], [20_114_672, 20_056_076, 20_053_763], [25_372_144, 25_313_548, 25_311_235], [56_966_160, 56_878_380, 56_874_915]];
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
fn v1_blocks_params_shapes_and_gradients() {
    let mut rng = CoreRng::seed(0);
    let mut i = Init::new(&mut rng);
    let conv = i.conv(3, 16, 3, 2);
    conv.eval();
    assert_eq!(
        (conv.num_parameters(), conv.forward(&Tensor::zeros([1, 3, 640, 640])).unwrap().dims()),
        (464, &[1, 16, 320, 320][..])
    );
    let blocks: Vec<(Box<dyn Layer>, usize, usize, usize)> = vec![
        (Box::new(Bottleneck::new(16, 16, 0.5, &mut i)), 16, 16, 2_352),
        (Box::new(Bottleneck::new(32, 32, 1.0, &mut i)), 32, 32, 18_560),
        (Box::new(C3k::new(64, 64, 2, 0.5, &mut i)), 64, 64, 45_568),
        (Box::new(C3k2::new(32, 64, 1, false, 0.25, &mut i)), 32, 64, 6_640),
        (Box::new(C3k2::new(64, 64, 2, false, 0.5, &mut i)), 64, 64, 31_168),
        (Box::new(C3k2::new(128, 128, 1, true, 0.5, &mut i)), 128, 128, 87_040),
        (Box::new(Sppf::new(256, 256, 5, &mut i)), 256, 256, 164_608),
        (Box::new(Attention::new(128, 2, &mut i).unwrap()), 128, 128, 51_328),
        (Box::new(C2Psa::new(256, 1, &mut i).unwrap()), 256, 256, 249_728),
        (Box::new(C2Psa::new(256, 2, &mut i).unwrap()), 256, 256, 367_360),
    ];
    for (k, (b, c1, c2, p)) in blocks.into_iter().enumerate() {
        b.eval();
        assert_eq!(
            (b.num_parameters(), b.forward(&Tensor::zeros([1, c1, 12, 12])).unwrap().dims()),
            (p, &[1, c2, 12, 12][..]),
            "case {k}"
        );
    }
    assert!(Attention::new(10, 3, &mut i).is_err());

    let mut grng = CoreRng::seed(3);
    let mut gi = Init::new(&mut grng);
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
        grad_check(|xs| b.forward(&xs[0]).map_err(|e| folo_core::Error::Autograd(e.to_string())), &[x])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn v1_all_scales_params_golden_names_shapes_and_priors() {
    let _g = no_grad();
    for (k, scale) in SCALES.iter().enumerate() {
        for (j, nc) in [80, 4, 1].into_iter().enumerate() {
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
            assert_eq!(&layers[..23], &LAYER_PARAMS[k][..23], "folo-{scale} nc={nc}");
            assert!(nc != 80 || layers[23] == LAYER_PARAMS[k][23], "folo-{scale} head");
            if nc == 80 {
                m.eval();
                check_layer_shapes(k, &m, 1, 64, 96);
            }
        }
    }

    // Golden names + 640x640 / 384x640 shapes + bad input rejection
    let mn = v1_model("n", 80);
    let got: String =
        mn.named_tensors().iter().map(|t| format!("{} {:?}\n", t.name, t.tensor.dims())).collect();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/folo-n-names.txt");
    if std::env::var_os("FOLO_BLESS").is_some() {
        std::fs::write(&path, &got).unwrap();
    }
    assert!(got == std::fs::read_to_string(&path).expect("golden").replace("\r\n", "\n"));
    mn.eval();
    check_layer_shapes(0, &mn, 1, 640, 640);
    let out384 = mn.forward(&Tensor::zeros([1, 3, 384, 640])).unwrap();
    assert_eq!(
        (out384.num_anchors(), out384.anchors.levels.iter().map(|l| (l.height, l.width)).collect::<Vec<_>>()),
        (5040, vec![(48, 80), (24, 40), (12, 20)])
    );
    for bad in [[1, 3, 100, 64], [1, 1, 64, 64], [0, 3, 64, 64]] {
        assert!(mn.forward(&Tensor::zeros(bad)).is_err());
    }

    // Head priors
    for nc in [80, 4] {
        let m = v1_model("n", nc);
        for l in &m.head.levels {
            init::constant_(&l.box_branch.out.weight, 0.0).unwrap();
            init::constant_(&l.cls_branch.out.weight, 0.0).unwrap();
        }
        m.eval();
        let out = m.forward(&rand_img_tensor(1, 64, 64, 1)).unwrap();
        let (cls, a) = (f32s(&out.cls_raw), out.num_anchors());
        for c in 0..nc {
            for i in 0..a {
                assert_eq!(cls[c * a + i], init::cls_bias_prior(nc, out.anchors.strides[i] as u32));
            }
        }
        for (i, b) in out.decode_images().unwrap()[0].0.iter().enumerate() {
            let s = out.anchors.strides[i];
            assert!((b.width() - 15.0 * s).abs() < 1e-3 && (b.height() - 15.0 * s).abs() < 1e-3);
        }
    }
    assert!((init::cls_bias_prior(80, 8) - -11.5366).abs() < 1e-4);
}

#[test]
fn fused_f16_uploads_each_tensor_once_without_changing_bits() -> folo_nn::Result<()> {
    use std::sync::{Arc, Mutex};

    use folo_core::backend::{Backend, View, register_backend};
    use folo_core::{CpuStorage, Device, DeviceStorage, Layout, Result, Storage, f16};

    // A storage-only device. Loading must need neither device copies nor compute.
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
            panic!("unexpected device copy while loading fused F16 weights")
        }
        fn cast(&self, _: View<'_>, _: DType) -> Result<Storage> {
            unreachable!()
        }
    }

    let mut model = v1_model("n", 3);
    model.fuse()?;
    model.to_dtype(DType::F16)?;
    model.set_coco_fit(true);
    // Include all binary16 encodings, including both zeros, subnormals and NaN payloads.
    let w = model.parameters().into_iter().find(|t| t.numel() >= 65_536).unwrap();
    let values = (0..=u16::MAX).cycle().take(w.numel()).map(f16::from_bits).collect();
    init::copy_(&w, &Tensor::from_vec(values, w.dims())?)?;
    let mut bytes = Vec::new();
    folo_nn::io::write_weights(&mut bytes, &model.metadata()?, &model)?;
    let file = ModelFile::from_bytes(bytes)?;
    let dev = Device::Gpu(71);
    let backend = Arc::new(Uploads::default());
    register_backend(dev, backend.clone())?;

    // An unregistered target still fails first. A strict load failure needs no uploads.
    let mut empty = Vec::new();
    folo_nn::io::safetensors::write(&mut empty, Some(&file.metadata().to_map()), &[])?;
    let empty = ModelFile::from_bytes(empty)?;
    let load = |d| FoloModel::from_file_for_inference(&empty, d, DType::F16);
    assert!(matches!(
        load(Device::Gpu(72)),
        Err(folo_nn::Error::Core(folo_core::Error::BackendNotRegistered(_)))
    ));
    assert!(matches!(load(dev), Err(folo_nn::Error::Load(msg)) if msg.contains("missing")));
    assert!(backend.0.lock().unwrap().is_empty());

    let loaded = FoloModel::from_file_for_inference(&file, dev, DType::F16)?;
    assert!(loaded.is_fused() && !loaded.is_training() && loaded.coco_fit());
    let uploads = backend.0.lock().unwrap();
    let expected_bytes: usize = file.tensor_infos().iter().map(|t| 2 * t.numel()).sum();
    assert_eq!((uploads.len(), uploads.iter().sum::<usize>()), (file.tensor_infos().len(), expected_bytes));
    for (name, t) in loaded.state() {
        assert_eq!((t.device(), t.dtype()), (dev, DType::F16));
        assert!(t.to_cpu_storage()?.as_bytes() == file.tensor(&name)?.to_cpu_storage()?.as_bytes(), "{name}");
    }
    Ok(())
}

#[test]
fn v1_backward_fuse_io_transfer_and_cpu_decode_batch_parity() {
    // Forward/backward smoke
    let m_tr = v1_model("n", 80);
    let out = m_tr.forward(&rand_img_tensor(2, 320, 320, 2)).unwrap();
    let grads = mean_sq(&out.box_raw)
        .add(&out.cls_raw.sigmoid().unwrap().mean_all().unwrap())
        .unwrap()
        .backward()
        .unwrap();
    for (name, p) in m_tr.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("no grad `{name}`"));
        assert!(g.dims() == p.dims() && f32s(g).iter().all(|v| v.is_finite()), "{name}");
    }
    assert!(f32s(&m_tr.backbone.stem.bn.as_ref().unwrap().running_mean).iter().any(|&v| v != 0.0));

    // Fuse parity + save/load/export round-trip
    let mut cfg = ModelConfig::new("n", 3).unwrap();
    cfg.dfl_margin = 4;
    let mut m = FoloModel::with_rng(cfg, &mut CoreRng::seed(5)).unwrap();
    m.set_classes(vec!["cat".into(), "dog".into(), "bird".into()]).unwrap();
    m.set_imgsz(320);
    randomize_bn_params(&m, 6, (0.8, 1.2), (-0.1, 0.1));
    let path = scratch("roundtrip");
    m.save(&path).unwrap();
    let file = ModelFile::open(&path).unwrap();
    let (back, rep) = FoloModel::from_file(&file, Purpose::Training).unwrap();
    assert!(
        rep.skipped.is_empty()
            && rep.missing.is_empty()
            && back.is_training()
            && module_bits(&back) == module_bits(&m)
            && (back.classes(), back.imgsz()) == (m.classes(), 320)
            && back.config().dfl_margin == 4
    );
    // Identical shapes and classes can still describe different box geometry.
    let mut dst = v1_model("n", 3);
    dst.set_classes(m.classes().to_vec()).unwrap();
    let stem = &dst.backbone.stem.conv.weight;
    let before = f32s(stem);
    let err = dst.load(&file, LoadOptions::strict(Purpose::Inference)).unwrap_err();
    assert!(err.to_string().contains("dfl_margin"));
    assert_eq!(f32s(stem), before);
    dst.transfer_from(&file).unwrap();
    assert!(same_values(stem, &m.backbone.stem.conv.weight));
    drop(file);

    m.eval();
    let (x, _g) = (rand_img_tensor(2, 128, 160, 4), no_grad());
    let want_dec = m.forward(&x).unwrap().decode().unwrap();
    let opened = FoloModel::open(&path).unwrap();
    assert!(same_values(&m.forward(&x).unwrap().box_raw, &opened.forward(&x).unwrap().box_raw));
    m.fuse().unwrap();
    assert!(m.is_fused() && m.named_buffers().is_empty());
    assert_rel_close(
        &f32s(&m.forward(&x).unwrap().decode().unwrap()),
        &f32s(&want_dec),
        1e-4,
        "fused decode",
    );

    let (fused_path, half_path) = (scratch("fused"), scratch("f16"));
    m.save(&fused_path).unwrap();
    let fused = FoloModel::open(&fused_path).unwrap();
    assert!(fused.is_fused() && module_bits(&fused) == module_bits(&m));
    assert!(FoloModel::from_file(&ModelFile::open(&fused_path).unwrap(), Purpose::Training).is_err());
    let unfused_mf = ModelFile::open(&path).unwrap();
    assert!(
        m.transfer_from(&unfused_mf).is_err()
            && m.load(&unfused_mf, LoadOptions::strict(Purpose::Training)).is_err()
    );
    drop(unfused_mf);
    opened.export(&half_path, FloatDType::F16).unwrap();
    let f16 = FoloModel::open(&half_path).unwrap();
    assert!(f16.is_fused() && f16.backbone.stem.conv.weight.dtype() == DType::F32);
    assert_rel_close(
        &f32s(&f16.forward(&x).unwrap().decode().unwrap()),
        &f32s(&want_dec),
        2e-2,
        "f16 export",
    );

    // Transfer to new class count
    let (src, tpath) = (v1_model("n", 80), scratch("transfer"));
    src.save(&tpath).unwrap();
    let tfile = ModelFile::open(&tpath).unwrap();
    let dst = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut CoreRng::seed(9)).unwrap();
    assert!(dst.load(&tfile, LoadOptions::strict(Purpose::Training)).is_err());
    let trep = dst.transfer_from(&tfile).unwrap();
    let cls_skips: Vec<_> = trep.skipped.iter().filter(|s| s.reason == SkipReason::ClassMismatch).collect();
    assert!(
        cls_skips.len() == 6
            && trep.loaded.contains(&"head.box.p5.out.bias".into())
            && same_values(&src.backbone.stage4.cv1.conv.weight, &dst.backbone.stage4.cv1.conv.weight)
    );
    assert!(
        f32s(dst.head.levels[0].cls_branch.out.bias.as_ref().unwrap())
            .iter()
            .all(|&b| b == init::cls_bias_prior(4, 8))
    );

    // CPU detections match full decode (including shared storage & fusion)
    let (rng, m7) = (&mut CoreRng::seed(11), v1_model("n", 7));
    for (dims, b, mean, cfg) in [
        ([96, 64], 2usize, -2.5f32, NmsConfig::default()),
        ([96, 64], 1, 0.0, NmsConfig { conf: 0.6, iou: 0.4, max_det: 9, ..Default::default() }),
        ([640, 384], 3, -4.0, NmsConfig { conf: 0.05, classes: Some(vec![0, 3, 6]), ..Default::default() }),
    ] {
        let anchors = m7.anchors(dims[0], dims[1]);
        let a = anchors.len();
        let out = folo_vision::model::HeadOutput {
            box_raw: Tensor::randn([b, 64, a], 0., 2., rng),
            cls_raw: Tensor::randn([b, 7, a], mean, 2., rng),
            anchors,
            reg_max: 16,
            num_classes: 7,
            mode: HeadMode::O2m,
            o2o: None,
        };
        let decoded = out.decode_images().unwrap();
        let want: Vec<_> = decoded.iter().map(|(bx, sc)| non_max_suppression(bx, sc, 7, &cfg)).collect();
        assert!(want.iter().any(|d| !d.is_empty()) && out.detections(&cfg).unwrap() == want);
        let joint = Tensor::cat(&[&out.box_raw, &out.cls_raw], 1).unwrap();
        let shared = folo_vision::model::HeadOutput {
            box_raw: joint.narrow(1, 0, 64).unwrap(),
            cls_raw: joint.narrow(1, 64, 7).unwrap(),
            ..out.clone()
        };
        assert!(shared.box_raw.same_storage(&shared.cls_raw) && shared.detections(&cfg).unwrap() == want);
        let prec = out.side_precisions().unwrap();
        for fusion in [BoxFusion::Vote, BoxFusion::Dfl] {
            let fcfg = NmsConfig { fusion, fusion_iou: 0.5, ..cfg.clone() };
            let fused: Vec<_> = decoded
                .iter()
                .zip(&prec)
                .map(|((bx, sc), p)| non_max_suppression_with(bx, sc, Some(p), 7, &fcfg))
                .collect();
            assert_eq!(out.detections(&fcfg).unwrap(), fused);
        }
    }

    // Letterbox geometry rejection + rect/square batch parity
    let (opts, limgs) = (
        folo_data::LetterboxOptions::default(),
        [folo_data::Image::new(40, 30, [1, 2, 3]), folo_data::Image::new(20, 50, [4, 5, 6])],
    );
    let lb = |im: &folo_data::Image, s: u32| folo_data::Letterbox::compute(im.width, im.height, s, s, &opts);
    let ok = [lb(&limgs[0], 64), lb(&limgs[1], 64)];
    assert!(
        letterbox_on_host(&limgs, &ok).unwrap().dims() == [2, 3, 64, 64]
            && letterbox_on_host(&[], &[]).is_err()
            && letterbox_on_host(&limgs, &[ok[1], ok[0]]).is_err()
    );

    let pcfg_rect = pcfg(128, 0.001, 300);
    let (p_rect, p_sq) = (
        Predictor::new(v1_model("n", 4), pcfg_rect.clone()).unwrap(),
        Predictor::new(v1_model("n", 4), PredictConfig { rect: false, ..pcfg_rect }).unwrap(),
    );
    let mk_imgs = |dims: [(u32, u32); 3], base: u64| -> Vec<_> {
        dims.iter().enumerate().map(|(i, &(w, h))| rand_image(w, h, base + i as u64)).collect()
    };
    let shared = mk_imgs([(160, 90), (150, 84), (120, 66)], 22);
    let (b_rect, b_sq) = (p_rect.predict_batch(&shared).unwrap(), p_sq.predict_batch(&shared).unwrap());
    assert!(shared.iter().zip(&b_rect).all(|(im, b)| b.detections == p_rect.predict(im).unwrap().detections && !b.detections.is_empty()));
    assert!(b_rect.iter().zip(&b_sq).any(|(a, b)| a.detections != b.detections));
    let mixed = mk_imgs([(160, 90), (90, 160), (120, 66)], 30);
    assert!(
        p_rect
            .predict_batch(&mixed)
            .unwrap()
            .iter()
            .zip(p_sq.predict_batch(&mixed).unwrap())
            .all(|(a, b)| a.detections == b.detections)
    );
}
