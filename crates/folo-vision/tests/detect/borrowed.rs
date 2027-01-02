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
    let alphas: Vec<_> = imgs.iter().map(rgba).collect();
    for (img, alpha) in imgs.iter().zip(&alphas) {
        let (w, h) = (img.width, img.height);
        let want = bits(vec![p.predict(img).unwrap()]);
        assert!(!want[0].is_empty(), "{tag} {w}x{h}: empty");
        for got in [
            p.predict_rgb_bytes(w, h, &img.data),
            p.predict_rgba_bytes(w, h, alpha),
            p.predict_view(img.into()),
        ] {
            assert_eq!(bits(vec![got.unwrap()]), want, "{tag} {w}x{h}");
        }
    }
    let views: Vec<ImageView<'_>> = imgs
        .iter()
        .zip(&alphas)
        .enumerate()
        .map(|(i, (img, alpha))| match i % 3 {
            0 => ImageView::rgba(img.width, img.height, alpha).unwrap(),
            1 => img.into(),
            _ => ImageView::rgb(img.width, img.height, &img.data).unwrap(),
        })
        .collect();
    assert_eq!(bits(p.predict_batch_views(&views).unwrap()), bits(p.predict_batch(&imgs).unwrap()), "{tag}");
}

#[test]
fn borrowed_pixels_parity_and_error_contracts() {
    let sizes = [(64, 48), (200, 131), (1, 1), (300, 7)];
    let v1 = |head| Predictor::new(fused_v1("n", 2, head, 3, true), cfg()).unwrap();
    for (tag, p) in [
        ("v1 o2m", v1(HeadMode::O2m)),
        ("v1 o2o", v1(HeadMode::O2o)),
        ("v2", Predictor::new_v2(build_v2_biased(5, 2, HeadMode::O2m, false), cfg()).unwrap()),
        ("int8", q8_v1_pred(3, 4, true, cfg())),
    ] {
        assert_same(&p, &sizes, tag);
    }
    let edges = PredictConfig {
        fusion: BoxFusion::Sebf,
        score: ScoreRule::DflRank,
        tta_hflip: true,
        rect: false,
        ..cfg()
    };
    for (tag, mut p) in [
        ("f32", Predictor::new(fused_v1("n", 2, HeadMode::O2m, 3, true), edges.clone()).unwrap()),
        ("int8", q8_v1_pred(3, 4, true, edges)),
    ] {
        p.set_refine_edges(true).unwrap();
        assert_same(&p, &sizes[..2], &format!("{tag} edges+hflip"));
    }

    // Error & malformed-batch contracts
    let pixels = [9u8; 64 * 64 * 3];
    let raw = ImageView::rgb(64, 64, &pixels).unwrap();
    let mut p = v1(HeadMode::O2m);
    assert!(p.predict_batch_views(&[]).unwrap().is_empty());
    let empty = Image { width: 0, height: 3, data: Vec::new() };
    for err in [
        p.predict_view((&empty).into()).unwrap_err(),
        p.predict_rgb_bytes(4, 4, &[0; 47]).unwrap_err(),
        p.predict_rgba_bytes(4, 4, &[0; 48]).unwrap_err(),
    ] {
        assert!(matches!(err, Error::Config(_)), "{err}");
    }
    for tta_hflip in [false, true] {
        p.set_config(PredictConfig { tta_hflip, ..cfg() }).unwrap();
        let bad = Image { width: 64, height: 64, data: vec![0; pixels.len() - 1] };
        for err in [
            p.predict(&bad).unwrap_err(),
            p.predict_batch_views(&[raw, (&bad).into()]).unwrap_err(),
            p.prepare_views(&[raw, (&bad).into()], false).err().unwrap(),
        ] {
            assert!(matches!(err, Error::Config(_)) && err.to_string().contains("expected 64x64x3"));
        }
    }
}
