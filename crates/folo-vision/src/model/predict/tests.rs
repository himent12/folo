//! Unit tests for CPU single-label candidate borrowing and deadlock-free anchor transposes.

use super::*;
use crate::decode::make_anchors;
use crate::fusion::{BoxFusion, ScoreRule};

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn anchor_transpose_does_not_run_a_writer_under_its_read_lock() {
    // A 320px box map exceeds the parallel gather threshold. In a FIFO
    // pool a nested join would start the older writer on the reader's worker.
    let storage = Tensor::zeros([2, 64, 2100]);
    let boxes = storage.narrow(0, 0, 1).unwrap();
    let other = storage.narrow(0, 1, 1).unwrap();
    #[allow(deprecated)]
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    pool.spawn(move || {
        let (data, ()) =
            rayon::join(|| anchor_major(&boxes).unwrap(), || other.update_f32(|v| v.fill(1.)).unwrap());
        tx.send(data).unwrap();
    });
    let data = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("blocked tensor writer");
    assert_eq!(data, vec![0.; 64 * 2100]);
}

#[test]
fn single_label_requires_a_box_map() {
    let head = HeadOutput {
        box_raw: Tensor::scalar(0.0f32),
        cls_raw: Tensor::zeros([1, 1, 1]),
        mode: HeadMode::O2m,
        o2o: None,
        anchors: make_anchors(8, 8, &[8], 0.5),
        reg_max: 2,
        num_classes: 1,
    };
    assert!(head.detections(&NmsConfig::default()).is_err());
}

#[test]
fn shared_head_views_match_packed_candidates() {
    let anchors = make_anchors(256, 256, &[8, 16], 0.5);
    let a = anchors.len();
    let mut data = vec![-30.0f32; 2 * 16 * a];
    for (i, img) in data.chunks_exact_mut(16 * a).enumerate() {
        for (k, v) in img[a..13 * a].iter_mut().enumerate() {
            *v = ((k + i) % 31) as f32 * 0.125;
        }
        let cls = &mut img[13 * a..15 * a];
        cls[2] = f32::NAN;
        cls[a + 2] = 1.0;
        cls[1023] = 20.0;
        cls[a + 1023] = 30.0; // equal rounded scores, first class owns it
        cls[a + 1024 + i] = 0.25;
    }
    let joint = Tensor::from_vec(data, [2, 16, a]).unwrap();
    let padded = Tensor::cat(&[&joint, &Tensor::ones([2, 16, 1])], 2).unwrap().narrow(2, 0, a).unwrap();
    let strided = joint.transpose(1, 2).unwrap().contiguous().unwrap().transpose(1, 2).unwrap();
    let repeated = joint.narrow(0, 0, 1).unwrap().broadcast_to([2, 16, a]).unwrap();
    let nms = NmsConfig { fusion: BoxFusion::Sebf, score: ScoreRule::DflRank, ..NmsConfig::default() };
    // Offset channel slices, non-unit anchor stride, broadcast batches and overlapping views.
    for (t, start) in [(&joint, 1), (&padded, 1), (&strided, 1), (&repeated, 1), (&joint, 2)] {
        let head = HeadOutput {
            box_raw: t.narrow(1, start, 12).unwrap(),
            cls_raw: t.narrow(1, 13, 2).unwrap(),
            mode: HeadMode::O2m,
            o2o: None,
            anchors: anchors.clone(),
            reg_max: 3,
            num_classes: 2,
        };
        let packed = HeadOutput {
            box_raw: head.box_raw.contiguous().unwrap(),
            cls_raw: head.cls_raw.contiguous().unwrap(),
            ..head.clone()
        };
        let actual = head.candidates_on_cpu(&nms).unwrap().unwrap();
        assert_eq!(actual, packed.candidates_on_cpu(&nms).unwrap().unwrap());
        let owners: Vec<_> = actual[0].cands.iter().map(|c| (c.anchor, c.class, c.score.to_bits())).collect();
        assert_eq!(owners, [(1023, 0, 1f32.to_bits()), (1024, 1, sigmoid(0.25).to_bits())]);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn fifo_writer_can_run_between_blocks_without_splitting_the_batch() {
    // A nested join on a FIFO worker runs the older writer before the second image.
    #[allow(deprecated)]
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
    for disjoint in [true, false] {
        let storage = Tensor::full([3, 1, 1], -30.0);
        let head = HeadOutput {
            box_raw: Tensor::zeros([2, 8, 1]),
            cls_raw: storage.narrow(0, 0, 2).unwrap(),
            mode: HeadMode::O2m,
            o2o: None,
            anchors: make_anchors(8, 8, &[8], 0.5),
            reg_max: 2,
            num_classes: 1,
        };
        let dst = if disjoint { storage.narrow(0, 2, 1).unwrap() } else { storage };
        let (tx, rx) = std::sync::mpsc::channel();
        pool.spawn(move || {
            let (images, ()) = rayon::join(
                || head.detections(&NmsConfig::default()).unwrap(),
                || dst.update_f32(|v| v.fill(1.)).unwrap(),
            );
            tx.send(images).unwrap();
        });
        let images = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("blocked tensor writer");
        assert_eq!(images.len(), 2);
        assert_eq!(images[0], images[1]);
        if disjoint {
            assert!(images[0].is_empty());
        }
    }
}
