//! `cls_weights` and `auto_cls_weights`: a run gets the weights in every loss, resumes with them, and a run without
//! them, or with weights of 1, keeps its bits.

use super::*;

const CLASSES: [&str; 3] = ["circle", "square", "triangle"];

fn cfg() -> TrainConfig {
    small_cfg(OptimizerChoice::Adamw)
}

fn data() -> TrainData {
    synthetic_data(10, &CLASSES, 5, 0.2)
}

fn trained(cfg: TrainConfig) -> Vec<(String, Vec<u8>)> {
    let mut t = Trainer::new(cfg, data(), TrainOptions::default()).unwrap();
    t.run().unwrap();
    snap_bytes(t.detector(), "")
}

#[test]
fn weights_of_one_keep_the_bits_and_others_change_them() {
    let with = |w: [f32; 3]| trained(TrainConfig { cls_weights: Some(w.to_vec()), ..cfg() });
    let plain = trained(cfg());
    assert!(plain == with([1.0; 3]));
    assert!(plain != with([1.0, 1.0, 2.0]));
}

/// The one-to-one branch and the auxiliary head are losses of the same classes.
#[test]
fn every_detection_loss_of_a_step_takes_the_weights() {
    let two_heads =
        TrainConfig { head: crate::model::HeadMode::O2o, aux_head_gain: 0.25, epochs: 1, ..cfg() };
    let zero = |w: Option<Vec<f32>>| {
        let mut t = Trainer::new(
            TrainConfig { cls_weights: w, ..two_heads.clone() },
            data(),
            TrainOptions::default(),
        )
        .unwrap();
        let before = snap_cls_rows(&t, 2);
        t.run().unwrap();
        (before, snap_cls_rows(&t, 2))
    };
    // With a weight of 0 a class has no gradient, so the last bias of its output stays as it was (AdamW does not
    // decay a bias).
    let (before, after) = zero(Some(vec![1.0, 1.0, 0.0]));
    assert!(before.len() >= 9 && before == after, "{before:?} {after:?}");
    let (before, after) = zero(None);
    assert!(before.iter().zip(&after).all(|(b, a)| b != a), "{before:?} {after:?}");
}

/// The bias of class `c` in every classification output, those of the auxiliary head included.
fn snap_cls_rows(t: &Trainer, c: usize) -> Vec<f32> {
    let aux = t.aux_head.as_ref().unwrap().named_parameters();
    (t.model.named_parameters().into_iter().chain(aux))
        .filter(|(n, _)| super::super::optim::is_cls_head_param(n) && n.ends_with(".out.bias"))
        .map(|(_, p)| p.to_vec::<f32>().unwrap()[c])
        .collect()
}

#[test]
fn automatic_weights_come_from_the_training_boxes_and_a_resume_keeps_them() {
    let auto = TrainConfig { auto_cls_weights: 0.5, classes: Some(vec!["0".into(), "2".into()]), ..cfg() };
    let t = assert_bit_exact_resume(auto, data(), "class-weights-resume", |t| {
        let ckpt = folo_nn::io::ModelFile::open(t.last_saved.as_ref().unwrap().0.clone()).unwrap();
        assert_eq!(ckpt.checkpoint().unwrap().train["auto_cls_weights"], 0.5);
    });
    let mut counts = [0f64; 2];
    (0..t.data.train.len()).flat_map(|i| t.data.train.boxes(i)).for_each(|b| counts[b.class as usize] += 1.0);
    let w = t.class_weights.as_ref().unwrap().to_vec::<f32>().unwrap();
    assert!(counts[0] > 0.0 && counts[1] > 0.0 && counts[0] != counts[1], "{counts:?}");
    assert!((w[0] + w[1] - 2.0).abs() < 1e-6, "{w:?}");
    assert!((f64::from(w[0] / w[1]) - (counts[1] / counts[0]).sqrt()).abs() < 1e-5, "{w:?} {counts:?}");
}

#[test]
fn a_gpu_step_takes_the_weights_too() {
    let Some((_, _)) = crate::test_util::test_gpu_context() else { return };
    let run = |w: Option<Vec<f32>>| {
        let cfg = TrainConfig { device: "gpu".into(), epochs: 1, cls_weights: w, ..cfg() };
        let mut t = Trainer::new(cfg, data(), TrainOptions::default()).unwrap();
        t.run().unwrap();
        snap_bytes(t.detector(), "")
    };
    assert!(run(None) != run(Some(vec![4.0, 1.0, 0.25])));
}

#[test]
fn bad_weights_are_refused_and_the_defaults_leave_no_trace() {
    let refused =
        |cfg: TrainConfig| Trainer::new(cfg, data(), TrainOptions::default()).err().unwrap().to_string();
    let given = |w: &[f32]| TrainConfig { cls_weights: Some(w.to_vec()), ..cfg() };
    assert!(refused(given(&[1.0, 2.0])).contains("2 values, but the model has 3 classes"));
    // The weights are for the classes that are left.
    assert!(
        refused(TrainConfig { single_cls: true, ..given(&[1.0; 3]) }).contains("the model has 1 classes")
    );
    for bad in [&[0.0f32; 3][..], &[1.0, -1.0, 1.0], &[1.0, f32::NAN, 1.0], &[]] {
        assert!(given(bad).validate().unwrap_err().to_string().contains("cls_weights"), "{bad:?}");
    }
    for bad in [-0.1, 1.5, f64::NAN] {
        assert!(TrainConfig { auto_cls_weights: bad, ..cfg() }.validate().is_err(), "{bad}");
    }
    assert!(TrainConfig { auto_cls_weights: 1.0, ..given(&[1.0; 3]) }.validate().is_err());

    let json = serde_json::to_value(cfg()).unwrap();
    assert!(json.get("cls_weights").is_none() && json.get("auto_cls_weights").is_none());
    let back: TrainConfig = serde_json::from_value(json).unwrap();
    assert_eq!((back.cls_weights, back.auto_cls_weights), (None, 0.0));
}
