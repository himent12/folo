//! Borrowed RGB and RGBA frames on the GPU: the uploaded letterbox and the detections of owned images, bit for bit.

use folo_vision::model::HeadMode;
use folo_vision::predict::ImageView;
use folo_vision::{PredictConfig, Predictor};

use crate::common::{self, det_bits, fused_v1, gpu::noisy_image};
use crate::gpu;

#[test]
fn borrowed_frames_upload_and_predict_like_owned_images() {
    let (dev, _lock) = gpu!();
    let mut model = fused_v1("n", 2, HeadMode::O2m, 3, true);
    model.to_device(dev).unwrap();
    let cfg = PredictConfig { imgsz: 64, conf: 0.0, max_det: 40, ..Default::default() };
    let mut p = Predictor::new(model, cfg.clone()).unwrap();
    let other = noisy_image(90, 70, 5);
    // Same size, whole blocks, bilinear, and enough bytes for several parts of the upload.
    for (w, h) in [(64, 64), (128, 96), (201, 131), (400, 301)] {
        let img = noisy_image(w, h, w);
        let stride = w as usize * 4 + 8;
        let mut padded = vec![9u8; stride * h as usize];
        for (row, src) in padded.chunks_exact_mut(stride).zip(img.data.chunks_exact(w as usize * 3)) {
            for (o, p) in row.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<3>().0) {
                o[..3].copy_from_slice(p);
            }
        }
        let views = [
            ImageView::rgb(w, h, &img.data).unwrap(),
            ImageView::rgba_with_stride(w, h, &padded, stride).unwrap(),
        ];
        let want = p.prepare(&[img.clone(), img.clone()], true).unwrap().input;
        common::assert_bits_eq(&p.prepare_views(&views, true).unwrap().input, &want, "input");
        for (edges, tta_hflip) in [(false, false), (true, false), (false, true), (true, true)] {
            p.set_config(PredictConfig { tta_hflip, ..cfg.clone() }).unwrap();
            p.set_refine_edges(edges).unwrap();
            let want = p.predict(&img).unwrap().detections;
            assert!(!want.is_empty());
            for view in views {
                let got = p.predict_view(view).unwrap().detections;
                assert_eq!(det_bits(&got), det_bits(&want), "{w}x{h} edges {edges} hflip {tta_hflip}");
            }
            let want = p.predict_batch(&[img.clone(), other.clone(), img.clone()]).unwrap();
            let got = p.predict_batch_views(&[views[0], (&other).into(), views[1]]).unwrap();
            for (got, want) in got.iter().zip(&want) {
                let (got, want) = (det_bits(&got.detections), det_bits(&want.detections));
                assert_eq!(got, want, "{w}x{h} in a batch, edges {edges} hflip {tta_hflip}");
            }
        }
        p.set_config(cfg.clone()).unwrap();
        p.set_refine_edges(false).unwrap();
    }
}
