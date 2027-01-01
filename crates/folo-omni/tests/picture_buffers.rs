//! Dropping the tensor of a picture puts its buffer into the CPU buffer cache, so that buffer has to come from
//! there. Otherwise the cache grows with every picture, up to its limit of 1 GiB. This test is alone in its
//! file because the cache belongs to the whole process.

mod common;

use common::{prelude::*, *};
use folo_core::cpu::{buffer_cache_bytes, clear_buffer_cache};
use folo_world::{image_to_neg_one_tensor, images_to_context_tensor};

const SIDE: u32 = 64;
const PICTURE: usize = (SIDE * SIDE * 3) as usize;

fn picture(white: bool) -> Image {
    Image { width: SIDE, height: SIDE, data: vec![if white { 255 } else { 0 }; PICTURE] }
}

/// Calls `f` with 23 pictures, in turn black and white, and checks that the last 20 left less than 10 of them
/// in the cache.
#[track_caller]
fn stays_flat(what: &str, mut f: impl FnMut(&Image, bool)) {
    clear_buffer_cache();
    let mut early = 0;
    for i in 0..23 {
        let white = i % 2 == 1;
        f(&picture(white), white);
        if i == 2 {
            early = buffer_cache_bytes();
        }
    }
    let late = buffer_cache_bytes();
    assert!(early > 0 && late < early + 10 * PICTURE * size_of::<f32>(), "{what}: {early} -> {late} bytes");
}

/// A used buffer still has the values of the other picture, so all of it has to be written.
#[track_caller]
fn all_are(t: &Tensor, white: bool) {
    let want = if white { 1.0 } else { -1.0 };
    assert!(t.to_vec::<f32>().unwrap().iter().all(|v| (v - want).abs() < 1e-6));
}

/// On one thread, because every thread keeps free buffers of its own, and with several their sum varies.
#[test]
fn the_buffer_cache_does_not_grow_with_every_picture() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(check_all);
}

fn check_all() {
    stays_flat("one picture", |img, white| {
        all_are(&image_to_neg_one_tensor(img, Device::Cpu, DType::F32).unwrap(), white);
    });
    // Fewer frames than the context has: copies of the first one fill the front.
    stays_flat("context", |img, white| {
        let frames = [img.clone()];
        all_are(&images_to_context_tensor(&frames, 3, [SIDE; 2], Device::Cpu, DType::F32).unwrap(), white);
    });

    let model = new_perturbed_model(tiny_disc_cfg([SIDE as usize; 2], 3, 2, 4).with_iou_head(true), 7);
    boost_cls_bias(&model, 0.25);
    model.eval();
    let nms = NmsConfig { conf: 0.45, iou: 0.5, max_det: 40, ..NmsConfig::default() };
    // These tiles are wider than high, so each view has padding.
    let tiles = OmniTileConfig::new(48, 40).with_batch_tiles(2);
    let detect = |img: &Image| {
        let out = model.detect_image_tiled(img, &nms, 0.5, &tiles).unwrap();
        assert!(out.tile_count > 1 && !out.detections.is_empty());
        out.detections
    };
    let fresh = [false, true].map(|white| {
        clear_buffer_cache();
        detect(&picture(white))
    });
    assert_ne!(fresh[0], fresh[1]);
    stays_flat("tiled detection", |img, white| assert_eq!(detect(img), fresh[white as usize]));
}
