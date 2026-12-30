//! Prediction from borrowed RGB and RGBA pixels against the same pixels in an owned `Image`, bit for bit.

use folo_data::Image;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::predict::ImageView;
use folo_vision::{Error, PredictConfig, Prediction, Predictor};

use crate::common::{fused_v1, gpu::noisy_image};
use crate::{batch_det_bits, build_v2_biased, q8_v1_pred};

fn cfg() -> PredictConfig {
    PredictConfig { imgsz: 64, conf: 0.0, max_det: 40, ..Default::default() }
}

fn rgba(img: &Image) -> Vec<u8> {
    img.data.as_chunks::<3>().0.iter().flat_map(|&[r, g, b]| [r, g, b, r ^ g]).collect()
}

fn bits(preds: Vec<Prediction>) -> Vec<Vec<[u32; 6]>> {
    batch_det_bits(&preds.into_iter().map(|p| p.detections).collect::<Vec<_>>())
}

#[track_caller]
fn assert_same(p: &Predictor, sizes: &[(u32, u32)], tag: &str) {
    let imgs: Vec<_> = sizes.iter().enumerate().map(|(i, &(w, h))| noisy_image(w, h, i as u32)).collect();
    let alpha: Vec<_> = imgs.iter().map(rgba).collect();
    for (img, alpha) in imgs.iter().zip(&alpha) {
        let (w, h) = (img.width, img.height);
        let want = p.predict(img).unwrap();
        assert!(!want.detections.is_empty(), "{tag} {w}x{h}: nothing to compare");
        let want = bits(vec![want]);
        for (kind, got) in [
            ("rgb", p.predict_rgb_bytes(w, h, &img.data)),
            ("rgba", p.predict_rgba_bytes(w, h, alpha)),
            ("image", p.predict_view(img.into())),
        ] {
            let got = got.unwrap();
            assert_eq!((got.width, got.height), (w, h));
            assert_eq!(bits(vec![got]), want, "{tag} {kind} {w}x{h}");
        }
    }
    // Every format in one batch.
    let views: Vec<ImageView<'_>> = imgs
        .iter()
        .zip(&alpha)
        .enumerate()
        .map(|(i, (img, alpha))| match i % 3 {
            0 => ImageView::rgba(img.width, img.height, alpha).unwrap(),
            1 => img.into(),
            _ => ImageView::rgb(img.width, img.height, &img.data).unwrap(),
        })
        .collect();
    let (got, want) = (p.predict_batch_views(&views).unwrap(), p.predict_batch(&imgs).unwrap());
    assert_eq!(bits(got), bits(want), "{tag} batch");
}

/// One size per kind of resize, then a batch of one canvas and a batch of several.
const SIZES: [(u32, u32); 6] = [(64, 48), (128, 96), (200, 131), (33, 57), (1, 1), (300, 7)];
const ONE_CANVAS: [(u32, u32); 3] = [(128, 96), (64, 48), (256, 192)];

#[test]
fn borrowed_pixels_predict_like_owned_images() {
    let v1 = |head| Predictor::new(fused_v1("n", 2, head, 3, true), cfg()).unwrap();
    let v2 = Predictor::new_v2(build_v2_biased(5, 2, HeadMode::O2m, false), cfg()).unwrap();
    for (tag, p) in [
        ("v1 o2m", v1(HeadMode::O2m)),
        ("v1 o2o", v1(HeadMode::O2o)),
        ("v2", v2),
        ("int8", q8_v1_pred(3, 4, true, cfg())),
    ] {
        assert_same(&p, &SIZES, tag);
        assert_same(&p, &ONE_CANVAS, tag);
    }
}

#[test]
fn borrowed_pixels_honor_the_settings_of_the_predictor() {
    let edges = PredictConfig { fusion: BoxFusion::Sebf, score: ScoreRule::DflRank, ..cfg() };
    let sizes = &SIZES[..3];
    for (tag, mut p) in [
        ("f32", Predictor::new(fused_v1("n", 2, HeadMode::O2m, 3, true), edges.clone()).unwrap()),
        ("int8", q8_v1_pred(3, 4, true, edges.clone())),
    ] {
        p.set_refine_edges(true).unwrap();
        assert_same(&p, sizes, &format!("{tag} edges"));
        p.set_config(PredictConfig { tta_hflip: true, rect: false, ..edges.clone() }).unwrap();
        assert_same(&p, sizes, &format!("{tag} edges, hflip"));
        p.set_refine_edges(false).unwrap();
        assert_same(&p, sizes, &format!("{tag} hflip"));
    }
}

#[test]
fn borrowed_pixels_keep_the_error_contract() {
    let p = Predictor::new(fused_v1("n", 2, HeadMode::O2m, 3, true), cfg()).unwrap();
    assert!(p.predict_batch_views(&[]).unwrap().is_empty());
    let empty = Image { width: 0, height: 3, data: Vec::new() };
    for err in [
        p.predict(&empty).unwrap_err(),
        p.predict_view((&empty).into()).unwrap_err(),
        p.predict_rgb_bytes(0, 3, &[]).unwrap_err(),
        p.predict_rgb_bytes(4, 4, &[0; 47]).unwrap_err(),
        p.predict_rgba_bytes(4, 4, &[0; 48]).unwrap_err(),
    ] {
        assert!(matches!(err, Error::Config(_)), "{err}");
    }
}

/// The fields of an `Image` are public, so its size and its bytes may disagree.
#[test]
fn malformed_images_in_a_batch_are_errors() {
    let pixels = [9u8; 64 * 64 * 3];
    let raw = ImageView::rgb(64, 64, &pixels).unwrap();
    for (tag, mut p) in [
        ("f32", Predictor::new(fused_v1("n", 2, HeadMode::O2m, 3, true), cfg()).unwrap()),
        ("int8", q8_v1_pred(3, 4, true, cfg())),
    ] {
        for tta_hflip in [false, true] {
            p.set_config(PredictConfig { tta_hflip, ..cfg() }).unwrap();
            for len in [1, pixels.len() - 1, pixels.len() + 1] {
                let bad = Image { width: 64, height: 64, data: vec![0; len] };
                for err in [
                    p.predict(&bad).unwrap_err(),
                    p.predict_batch_views(&[raw, (&bad).into()]).unwrap_err(),
                    p.prepare_views(&[raw, (&bad).into()], false).err().unwrap(),
                ] {
                    let message = err.to_string();
                    assert!(
                        matches!(err, Error::Config(_)) && message.contains("expected 64x64x3"),
                        "{tag} hflip {tta_hflip}, {len} bytes: {message}"
                    );
                }
            }
        }
    }
}
