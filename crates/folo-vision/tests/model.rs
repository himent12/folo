//! docs/MODEL.md §10.1 / §10.2: block and whole-model tests for the FOLO detector family.

mod common;

use std::path::PathBuf;

use common::{
    assert_rel_close, assert_sorted_scores, f32s, module_bits, pcfg, rand_image, rand_img_tensor,
    randomize_bn_params,
};
use folo_core::rng::Rng;
use folo_core::testing::grad_check;
use folo_core::{DType, Tensor, no_grad};
use folo_nn::io::{FloatDType, LoadOptions, ModelFile, Purpose, SkipReason};
use folo_nn::{Forward, Layer, Module, init};
use folo_test_support::TestFile;
use folo_vision::model::blocks::{Attention, Bottleneck, C2Psa, C3k, C3k2, Init, PsaBlock, Sppf};
use folo_vision::model::{FoloModel, LAYER_NAMES, ModelConfig};
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{PredictConfig, Predictor};

const SCALES: [&str; 5] = ["n", "s", "m", "l", "x"];

const LAYER_PARAMS: [[usize; 24]; 5] = [
    [
        464, 4672, 6640, 36992, 26080, 147712, 87040, 295424, 346112, 164608, 249728, 0, 0, 111296, 0, 0,
        32096, 36992, 0, 86720, 147712, 0, 378880, 464896,
    ],
    [
        928, 18560, 26080, 147712, 103360, 590336, 346112, 1180672, 1380352, 656896, 990976, 0, 0, 443776, 0,
        0, 127680, 147712, 0, 345472, 590336, 0, 1511424, 850352,
    ],
    [
        1856, 73984, 111872, 590336, 444928, 2360320, 1380352, 2360320, 1380352, 656896, 990976, 0, 0,
        1642496, 0, 0, 542720, 590336, 0, 1511424, 2360320, 0, 1642496, 1472688,
    ],
    [
        1856, 73984, 173824, 590336, 691712, 2360320, 2234368, 2360320, 2234368, 656896, 1455616, 0, 0,
        2496512, 0, 0, 756736, 590336, 0, 2365440, 2360320, 0, 2496512, 1472688,
    ],
    [
        2784, 166272, 389760, 1327872, 1553664, 5309952, 5022720, 5309952, 5022720, 1476864, 3264768, 0, 0,
        5612544, 0, 0, 1700352, 1327872, 0, 5317632, 5309952, 0, 5612544, 3237936,
    ],
];
const TOTALS: [[usize; 3]; 5] = [
    [2_624_064, 2_590_604, 2_590_019],
    [9_458_736, 9_429_324, 9_428_163],
    [20_114_672, 20_056_076, 20_053_763],
    [25_372_144, 25_313_548, 25_311_235],
    [56_966_160, 56_878_380, 56_874_915],
];
const NAMED: [(usize, usize); 5] = [(255, 162), (255, 162), (330, 212), (513, 334), (513, 334)];
const LAYER_CHANNELS: [[usize; 23]; 5] = [
    [
        16, 32, 64, 64, 128, 128, 128, 256, 256, 256, 256, 256, 384, 128, 128, 256, 64, 64, 192, 128, 128,
        384, 256,
    ],
    [
        32, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 768, 256, 256, 512, 128, 128, 384, 256,
        256, 768, 512,
    ],
    [
        64, 128, 256, 256, 512, 512, 512, 512, 512, 512, 512, 512, 1024, 512, 512, 1024, 256, 256, 768, 512,
        512, 1024, 512,
    ],
    [
        64, 128, 256, 256, 512, 512, 512, 512, 512, 512, 512, 512, 1024, 512, 512, 1024, 256, 256, 768, 512,
        512, 1024, 512,
    ],
    [
        96, 192, 384, 384, 768, 768, 768, 768, 768, 768, 768, 768, 1536, 768, 768, 1536, 384, 384, 1152, 768,
        768, 1536, 768,
    ],
];
const LAYER_STRIDE: [usize; 23] =
    [2, 4, 4, 8, 8, 16, 16, 32, 32, 32, 32, 16, 16, 16, 8, 8, 8, 16, 16, 16, 32, 32, 32];

fn model(scale: &str, nc: usize) -> FoloModel {
    FoloModel::new(ModelConfig::new(scale, nc).unwrap()).unwrap()
}
fn scratch(tag: &str) -> TestFile {
    TestFile::new(&format!("vision-model-{tag}"), "m.folo")
}

fn per_layer_params(m: &FoloModel) -> [usize; 24] {
    let mut out = [0; 24];
    for (n, t) in m.named_parameters() {
        let l = LAYER_NAMES
            .iter()
            .position(|p| !p.is_empty() && n.strip_prefix(p).is_some_and(|r| r.starts_with('.')))
            .unwrap();
        out[l] += t.numel();
    }
    out
}

#[test]
fn block_parameter_counts_and_shapes() {
    let mut rng = Rng::seed(0);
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
    for (k, (b, c1, c2, params)) in blocks.into_iter().enumerate() {
        b.eval();
        assert_eq!(
            (b.num_parameters(), b.forward(&Tensor::zeros([1, c1, 12, 12])).unwrap().dims()),
            (params, &[1, c2, 12, 12][..]),
            "case {k}"
        );
    }
    assert!(Attention::new(10, 3, &mut i).is_err());
}

#[test]
fn block_names() {
    let mut rng = Rng::seed(0);
    let mut i = Init::new(&mut rng);
    let names = |m: &dyn Module| m.named_parameters().into_iter().map(|(n, _)| n).collect::<Vec<_>>();
    let c3k2 = names(&C3k2::new(16, 16, 1, true, 0.5, &mut i));
    assert!(
        c3k2.first().map(String::as_str) == Some("cv1.conv.weight")
            && c3k2.contains(&"block0.block1.cv2.bn.bias".into())
            && c3k2.contains(&"block0.cv3.conv.weight".into())
    );
    let psa = names(&C2Psa::new(16, 1, &mut i).unwrap());
    assert_eq!(
        &psa[..7],
        [
            "cv1.conv.weight",
            "cv1.bn.weight",
            "cv1.bn.bias",
            "cv2.conv.weight",
            "cv2.bn.weight",
            "cv2.bn.bias",
            "block0.attn.qkv.conv.weight"
        ]
    );
    assert_eq!(psa.last().map(String::as_str), Some("block0.ffn2.bn.bias"));
}

#[test]
fn block_gradients() {
    let mut rng = Rng::seed(3);
    let mut i = Init::new(&mut rng);
    let blocks: Vec<(&str, Box<dyn Layer>, usize)> = vec![
        ("bottleneck", Box::new(Bottleneck::new(8, 8, 0.5, &mut i)), 8),
        ("c3k", Box::new(C3k::new(8, 8, 2, 0.5, &mut i)), 8),
        ("c3k2", Box::new(C3k2::new(8, 8, 1, false, 0.5, &mut i)), 8),
        ("c3k2/c3k", Box::new(C3k2::new(8, 8, 1, true, 0.5, &mut i)), 8),
        ("sppf", Box::new(Sppf::new(8, 8, 5, &mut i)), 8),
        ("attention", Box::new(Attention::new(8, 1, &mut i).unwrap()), 8),
        ("psa", Box::new(PsaBlock::new(8, &mut i).unwrap()), 8),
        ("c2psa", Box::new(C2Psa::new(16, 1, &mut i).unwrap()), 16),
    ];
    for (name, b, c) in blocks {
        let x = Tensor::randn([2, c, 6, 6], 0.0, 1.0, &mut Rng::seed(7));
        grad_check(|xs| b.forward(&xs[0]).map_err(|e| folo_core::Error::Autograd(e.to_string())), &[x])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn parameter_counts_all_scales() {
    for (k, scale) in SCALES.iter().enumerate() {
        for (j, nc) in [80, 4, 1].into_iter().enumerate() {
            let m = model(scale, nc);
            assert_eq!(
                (m.num_parameters(), m.named_parameters().len(), m.named_buffers().len()),
                (TOTALS[k][j], NAMED[k].0, NAMED[k].1)
            );
            let layers = per_layer_params(&m);
            assert_eq!(&layers[..23], &LAYER_PARAMS[k][..23], "folo-{scale} nc={nc}");
            if nc == 80 {
                assert_eq!(layers[23], LAYER_PARAMS[k][23], "folo-{scale} head");
            }
            let names = m.named_tensors();
            assert_eq!(
                (names.first().unwrap().name.as_str(), names.last().unwrap().name.as_str()),
                ("backbone.stem.conv.weight", "head.cls.p5.out.bias")
            );
        }
    }
}

#[test]
fn golden_names_folo_n() {
    let m = model("n", 80);
    let got: String =
        m.named_tensors().iter().map(|t| format!("{} {:?}\n", t.name, t.tensor.dims())).collect();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/folo-n-names.txt");
    if std::env::var_os("FOLO_BLESS").is_some() {
        std::fs::write(&path, &got).unwrap();
    }
    assert!(got == std::fs::read_to_string(&path).expect("golden").replace("\r\n", "\n"));
    let shape =
        |n: &str| m.named_tensors().into_iter().find(|t| t.name == n).map(|t| t.tensor.dims().to_vec());
    for (n, s) in [
        ("backbone.stem.conv.weight", vec![16, 3, 3, 3]),
        ("backbone.stage2.block0.cv1.conv.weight", vec![8, 16, 3, 3]),
        ("backbone.stage4.block0.block1.cv2.bn.running_var", vec![32]),
        ("backbone.psa.block0.attn.pe.conv.weight", vec![128, 1, 3, 3]),
        ("head.cls.p5.out.bias", vec![80]),
    ] {
        assert_eq!(shape(n), Some(s));
    }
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
fn forward_shapes_folo_n() {
    let m = model("n", 80);
    m.eval();
    let _g = no_grad();
    check_layer_shapes(0, &m, 1, 640, 640);
    assert_eq!(m.forward(&Tensor::zeros([1, 3, 320, 320])).unwrap().num_anchors(), 2100);
    let out = m.forward(&Tensor::zeros([1, 3, 384, 640])).unwrap();
    assert_eq!(out.num_anchors(), 5040);
    assert_eq!(
        out.anchors.levels.iter().map(|l| (l.height, l.width)).collect::<Vec<_>>(),
        [(48, 80), (24, 40), (12, 20)]
    );
    for bad in [[1, 3, 100, 64], [1, 1, 64, 64], [0, 3, 64, 64]] {
        assert!(m.forward(&Tensor::zeros(bad)).is_err());
    }
}

#[test]
fn forward_shapes_all_scales_small() {
    for (k, scale) in SCALES.iter().enumerate() {
        let m = model(scale, 80);
        m.eval();
        let _g = no_grad();
        check_layer_shapes(k, &m, 1, 64, 96);
    }
}

#[test]
fn head_priors() {
    for nc in [80, 4] {
        let m = model("n", nc);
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
fn forward_backward_smoke_folo_n_320() {
    let m = model("n", 80);
    let out = m.forward(&rand_img_tensor(2, 320, 320, 2)).unwrap();
    assert_eq!(out.num_anchors(), 2100);
    let loss = out
        .box_raw
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .add(&out.cls_raw.sigmoid().unwrap().mean_all().unwrap())
        .unwrap();
    let grads = loss.backward().unwrap();
    for (name, p) in m.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("no grad `{name}`"));
        assert!(g.dims() == p.dims() && f32s(g).iter().all(|v| v.is_finite()), "{name}");
    }
    assert!(f32s(&m.backbone.stem.bn.as_ref().unwrap().running_mean).iter().any(|&v| v != 0.0));
}

#[test]
fn fused_matches_unfused() {
    let mut m = model("n", 80);
    randomize_bn_params(&m, 11, (0.8, 1.2), (-0.1, 0.1));
    m.eval();
    let (x, _g) = (rand_img_tensor(2, 128, 160, 4), no_grad());
    let want = m.forward(&x).unwrap().decode().unwrap();
    m.fuse().unwrap();
    assert!(
        m.is_fused()
            && m.named_tensors().iter().all(|t| !t.name.contains(".bn."))
            && m.named_buffers().is_empty()
    );
    let got = m.forward(&x).unwrap().decode().unwrap();
    assert_eq!(got.dims(), [2, 20 * 16 + 10 * 8 + 5 * 4, 84]);
    assert_rel_close(&f32s(&got), &f32s(&want), 1e-4, "fused decode");
}

#[test]
fn save_load_round_trip() {
    let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut Rng::seed(5)).unwrap();
    m.set_classes(vec!["cat".into(), "dog".into(), "bird".into()]).unwrap();
    m.set_imgsz(320);
    randomize_bn_params(&m, 6, (0.8, 1.2), (-0.1, 0.1));
    let path = scratch("roundtrip");
    m.save(&path).unwrap();

    let file = ModelFile::open(&path).unwrap();
    let meta = file.metadata();
    assert_eq!(
        (meta.arch.as_str(), meta.imgsz, meta.fused, &meta.config, meta.classes.as_slice()),
        ("folo-n", 320, false, m.config(), m.classes())
    );
    let (back, report) = FoloModel::from_file(&file, Purpose::Training).unwrap();
    assert!(report.skipped.is_empty() && report.missing.is_empty() && report.loaded.len() == 255 + 162);
    assert!(
        back.is_training()
            && module_bits(&back) == module_bits(&m)
            && (back.classes(), back.imgsz()) == (m.classes(), 320)
    );
    drop(file);

    m.eval();
    let opened = FoloModel::open(&path).unwrap();
    assert!(!opened.is_training());
    let (x, _g) = (rand_img_tensor(1, 64, 64, 8), no_grad());
    let (a, b) = (m.forward(&x).unwrap(), opened.forward(&x).unwrap());
    assert_eq!((f32s(&a.box_raw), f32s(&a.cls_raw)), (f32s(&b.box_raw), f32s(&b.cls_raw)));

    m.fuse().unwrap();
    let fused_path = scratch("fused");
    m.save(&fused_path).unwrap();
    let fused = FoloModel::open(&fused_path).unwrap();
    assert!(
        fused.is_fused()
            && module_bits(&fused) == module_bits(&m)
            && f32s(&m.forward(&x).unwrap().box_raw) == f32s(&fused.forward(&x).unwrap().box_raw)
    );
    assert!(
        FoloModel::from_file(&ModelFile::open(&fused_path).unwrap(), Purpose::Training)
            .err()
            .unwrap()
            .to_string()
            .contains("fused")
    );
    let (before, unfused) = (module_bits(&m), ModelFile::open(&path).unwrap());
    for res in [m.transfer_from(&unfused), m.load(&unfused, LoadOptions::strict(Purpose::Training))] {
        assert!(res.unwrap_err().to_string().contains("fused"));
    }
    assert!(module_bits(&m) == before);
    drop(unfused);

    let half = scratch("f16");
    opened.export(&half, FloatDType::F16).unwrap();
    let f16 = FoloModel::open(&half).unwrap();
    assert!(f16.is_fused() && f16.backbone.stem.conv.weight.dtype() == DType::F32);
    assert_rel_close(
        &f32s(&f16.forward(&x).unwrap().decode().unwrap()),
        &f32s(&opened.forward(&x).unwrap().decode().unwrap()),
        2e-2,
        "f16 export",
    );
}

#[test]
fn transfer_to_new_class_count() {
    let (src, path) = (model("n", 80), scratch("transfer"));
    src.save(&path).unwrap();
    let file = ModelFile::open(&path).unwrap();
    let dst = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(9)).unwrap();
    assert!(dst.load(&file, LoadOptions::strict(Purpose::Training)).is_err());
    let report = dst.transfer_from(&file).unwrap();
    let class_skips: Vec<_> = report
        .skipped
        .iter()
        .filter(|s| s.reason == SkipReason::ClassMismatch)
        .map(|s| s.name.as_str())
        .collect();
    assert!(
        class_skips.len() == 6
            && class_skips.iter().all(|n| n.starts_with("head.cls.") && n.contains(".out."))
    );
    assert!(
        report.skipped.iter().any(|s| s.name == "head.cls.p3.pw1.conv.weight"
            && matches!(s.reason, SkipReason::ShapeMismatch { .. }))
    );
    assert!(
        report.loaded.contains(&"head.cls.p3.dw0.conv.weight".into())
            && report.loaded.contains(&"head.box.p5.out.bias".into())
    );
    assert_eq!(report.loaded.len() + report.missing.len(), dst.named_tensors().len());
    assert!(
        f32s(dst.head.levels[0].cls_branch.out.bias.as_ref().unwrap())
            .iter()
            .all(|&b| b == init::cls_bias_prior(4, 8))
    );
    assert_eq!(f32s(&src.backbone.stage4.cv1.conv.weight), f32s(&dst.backbone.stage4.cv1.conv.weight));

    let mut renamed = model("n", 80);
    renamed.set_classes((0..80).map(|i| format!("c{i}")).collect()).unwrap();
    let r = renamed.transfer_from(&file).unwrap();
    assert!(r.skipped.len() == 6 && r.skipped.iter().all(|s| s.reason == SkipReason::ClassMismatch));
}

#[test]
fn predict_raw_decodes_and_suppresses() {
    let (m, x) = (model("n", 2), rand_img_tensor(2, 64, 64, 3));
    assert!(m.predict_raw(&x, &NmsConfig::default()).is_err());
    m.eval();
    let p = m.predict_raw(&x, &NmsConfig { conf: 0.0, max_det: 50, ..NmsConfig::default() }).unwrap();
    assert_eq!(p.images.len(), 2);
    let (decoded, a) = (f32s(&p.output.decode().unwrap()), p.output.num_anchors());
    for (b, img) in p.images.iter().enumerate() {
        let row = &decoded[(b * a) * 6..(b * a + 1) * 6];
        assert_eq!(
            (img.boxes.len(), img.scores.len(), img.boxes[0].to_array(), &img.scores[..2]),
            (a, 2 * a, [row[0], row[1], row[2], row[3]], &row[4..])
        );
        assert!(!img.detections.is_empty() && img.detections.len() <= 50);
        assert_sorted_scores(&img.detections);
    }
    assert!(m.predict_raw(&x, &NmsConfig::default()).unwrap().images.iter().all(|i| i.detections.is_empty()));
}

#[test]
fn config_serde_and_seeds() {
    let m = model("s", 7);
    let json = serde_json::to_string(m.config()).unwrap();
    assert!(json.contains("\"scale\":\"s\"") && json.contains("\"num_classes\":7") && m.arch() == "folo-s");
    assert_eq!(&serde_json::from_str::<ModelConfig>(&json).unwrap(), m.config());
    let seeded = |s| FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(s)).unwrap();
    assert!(
        module_bits(&seeded(1)) == module_bits(&seeded(1))
            && module_bits(&seeded(1)) != module_bits(&seeded(2))
    );
    assert!(model("n", 4).set_classes(vec!["a".into()]).is_err());
}

#[test]
fn cpu_detections_match_full_decode() {
    use folo_vision::fusion::BoxFusion;
    use folo_vision::nms::{non_max_suppression, non_max_suppression_with};
    let (rng, m) = (&mut Rng::seed(11), model("n", 7));
    let cases = [
        (2usize, 7usize, -2.5f32, NmsConfig::default()),
        (1, 7, 0.0, NmsConfig { conf: 0.6, iou: 0.4, max_det: 9, ..NmsConfig::default() }),
        (3, 7, -4.0, NmsConfig { conf: 0.05, classes: Some(vec![0, 3, 6]), ..NmsConfig::default() }),
    ];
    for [h, w] in [[96, 64], [640, 384]] {
        let anchors = m.anchors(h, w);
        let a = anchors.len();
        for (b, nc, mean, cfg) in &cases {
            let out = folo_vision::model::HeadOutput {
                box_raw: Tensor::randn([*b, 64, a], 0.0, 2.0, rng),
                cls_raw: Tensor::randn([*b, *nc, a], *mean, 2.0, rng),
                anchors: anchors.clone(),
                reg_max: 16,
                num_classes: *nc,
                mode: folo_vision::model::HeadMode::O2m,
                o2o: None,
            };
            let decoded = out.decode_images().unwrap();
            let want: Vec<_> = decoded.iter().map(|(bx, sc)| non_max_suppression(bx, sc, *nc, cfg)).collect();
            assert!(want.iter().any(|d| !d.is_empty()) && out.detections(cfg).unwrap() == want);

            let joint = Tensor::cat(&[&out.box_raw, &out.cls_raw], 1).unwrap();
            let shared = folo_vision::model::HeadOutput {
                box_raw: joint.narrow(1, 0, 64).unwrap(),
                cls_raw: joint.narrow(1, 64, *nc).unwrap(),
                ..out.clone()
            };
            assert!(shared.box_raw.same_storage(&shared.cls_raw) && shared.detections(cfg).unwrap() == want);

            let prec = out.side_precisions().unwrap();
            for fusion in [BoxFusion::Vote, BoxFusion::Dfl] {
                let fcfg = NmsConfig { fusion, fusion_iou: 0.5, ..cfg.clone() };
                let fused: Vec<_> = decoded
                    .iter()
                    .zip(&prec)
                    .map(|((bx, sc), p)| non_max_suppression_with(bx, sc, Some(p), *nc, &fcfg))
                    .collect();
                assert_eq!(out.detections(&fcfg).unwrap(), fused);
                assert_eq!(
                    fused.iter().map(Vec::len).collect::<Vec<_>>(),
                    want.iter().map(Vec::len).collect::<Vec<_>>()
                );
            }
        }
    }
}

#[test]
fn letterbox_helpers_reject_mismatched_geometry() {
    use folo_data::{Image, Letterbox, LetterboxOptions};
    use folo_vision::predict::letterbox_on_host;
    let opts = LetterboxOptions::default();
    let imgs = [Image::new(40, 30, [1, 2, 3]), Image::new(20, 50, [4, 5, 6])];
    let lb = |i: &Image, s: u32| Letterbox::compute(i.width, i.height, s, s, &opts);
    let ok = [lb(&imgs[0], 64), lb(&imgs[1], 64)];
    assert_eq!(letterbox_on_host(&imgs, &ok).unwrap().dims(), [2, 3, 64, 64]);
    assert!(letterbox_on_host(&imgs, &ok[..1]).is_err() && letterbox_on_host(&[], &[]).is_err());
    assert!(
        letterbox_on_host(&imgs, &[ok[1], ok[0]]).is_err()
            && letterbox_on_host(&imgs, &[ok[0], lb(&imgs[1], 32)]).is_err()
    );
}

#[test]
fn cpu_rect_batch_matches_predict() {
    let cfg = pcfg(128, 0.001, 300);
    let (p, square) = (
        Predictor::new(model("n", 4), cfg.clone()).unwrap(),
        Predictor::new(model("n", 4), PredictConfig { rect: false, ..cfg }).unwrap(),
    );
    let shared: Vec<_> = [(160, 90), (150, 84), (120, 66), (160, 90), (150, 84)]
        .iter()
        .enumerate()
        .map(|(i, &(w, h))| rand_image(w, h, 22 + i as u64))
        .collect();
    let (batch, padded) = (p.predict_batch(&shared).unwrap(), square.predict_batch(&shared).unwrap());
    assert_eq!((batch.len(), padded.len()), (shared.len(), shared.len()));
    let mut differs = false;
    for ((img, b), sq) in shared.iter().zip(&batch).zip(&padded) {
        let one = p.predict(img).unwrap();
        assert!(
            !one.detections.is_empty()
                && (&b.detections, b.width, b.height) == (&one.detections, img.width, img.height)
        );
        differs |= sq.detections != one.detections;
    }
    assert!(differs);

    let mixed: Vec<_> = [(160, 90), (150, 84), (90, 160), (84, 150), (120, 66)]
        .iter()
        .enumerate()
        .map(|(i, &(w, h))| rand_image(w, h, 30 + i as u64))
        .collect();
    let (batch, padded) = (p.predict_batch(&mixed).unwrap(), square.predict_batch(&mixed).unwrap());
    assert_eq!((batch.len(), padded.len()), (mixed.len(), mixed.len()));
    for (b, sq) in batch.iter().zip(&padded) {
        assert_eq!(b.detections, sq.detections);
    }
}

#[test]
fn cpu_predict_batch_matches_single_images() {
    let p = Predictor::new(model("n", 4), PredictConfig { rect: false, ..pcfg(96, 0.001, 300) }).unwrap();
    let imgs: Vec<_> = (0..5).map(|i| rand_image(80 + 8 * i, 96 - 4 * i, 21 + i as u64)).collect();
    let batch = p.predict_batch(&imgs).unwrap();
    assert_eq!(batch.len(), imgs.len());
    let mut any = false;
    for (img, b) in imgs.iter().zip(&batch) {
        let one = p.predict_batch(std::slice::from_ref(img)).unwrap().pop().unwrap();
        assert_eq!((&b.detections, b.width, b.height), (&one.detections, one.width, one.height));
        any |= !one.detections.is_empty();
    }
    assert!(any);
}
