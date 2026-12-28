//! End-to-end CLI integration tests for `folo omni detect --temporal-confidence` on deterministic
//! CPU (`tiny-test`, `32x32`) fixtures.

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OmniWeightsMeta, save_omni_weights};
use folo_world::OdeSolver;
use serde_json::{Value, json};

use crate::common::{
    Cli, assert_match, assert_scores_desc, events_of, first_event, tiny_omni, varr, vf, write_frames,
    write_rgb,
};

#[test]
fn omni_detect_temporal_confidence_stream_and_default_unchanged() {
    let t = Cli::new("cli-omni-temporal-confidence");
    let model_p = t.join("tiny_omni_tc.folo");
    let (cfg, space) = tiny_omni(&model_p, "arena", 19);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(19)).unwrap();
    {
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("detect_head.cls.") && name.ends_with(".out.bias") {
                let len = p.dims()[0];
                let vals: Vec<f32> = (0..len).map(|i| 0.45 - 0.1 * (i as f32)).collect();
                p.copy_from(&Tensor::from_vec(vals, [len]).unwrap()).unwrap();
            }
        }
    }
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
    save_omni_weights(&model_p, &model, &meta, None).unwrap();

    write_frames(
        &t.join("frames"),
        6,
        32,
        32,
        |i| format!("{i:04}.png"),
        |i| [30 + i as u8 * 15, 90 + i as u8 * 10, 180 - i as u8 * 12],
    );

    // 1. Default (without --temporal-confidence): omits `temporal_confidence` and is deterministic.
    let spec = "omni detect --model @tiny_omni_tc.folo --frames @frames --conf 0.25 --iou 0.7 --no-anticipate --device cpu --seed 5";
    let (mut l_base1, mut l_base2) = (t.lines(spec), t.lines(spec));
    assert_match(l_base1.last().unwrap(), json!({"event": "done", "mode": "temporal", "frames": 6}));
    assert!(l_base1.last().unwrap().get("temporal_confidence").is_none());
    for (a, b) in l_base1.iter_mut().zip(&mut l_base2) {
        if a["event"] == "frame" {
            a.as_object_mut().unwrap().remove("step_ms");
            b.as_object_mut().unwrap().remove("step_ms");
            assert_eq!(a, b);
        }
    }

    // 2. With --temporal-confidence: emits flag, sorted >= 0.25 scores, alters stream scores.
    let l_tc = t.lines("omni detect --model @tiny_omni_tc.folo --frames @frames --conf 0.25 --iou 0.7 --no-anticipate --temporal-confidence --device cpu --seed 5");
    assert_match(
        l_tc.last().unwrap(),
        json!({"event": "done", "mode": "temporal", "frames": 6, "temporal_confidence": true}),
    );
    let (base_frames, tc_frames) = (events_of(&l_base1, "frame"), events_of(&l_tc, "frame"));
    assert_eq!(tc_frames.len(), 6);
    let mut any_diff = false;
    for (bf, tf) in base_frames.iter().zip(&tc_frames) {
        let dets = varr(&tf["detections"]);
        assert_scores_desc(dets);
        assert!(dets.iter().all(|d| (0.25..=1.0).contains(&vf(&d["score"]))));
        any_diff |= bf["detections"] != tf["detections"];
    }
    assert!(any_diff, "expected --temporal-confidence to alter streaming detection scores");

    // 3. Single `--image --temporal-confidence` routes through TemporalDetectEngine.
    let l_img = t.lines("omni detect --model @tiny_omni_tc.folo --image @frames/0000.png --conf 0.25 --iou 0.7 --no-anticipate --temporal-confidence --device cpu");
    assert_match(
        l_img.last().unwrap(),
        json!({"event": "done", "mode": "temporal", "source": "image", "frames": 1}),
    );
    assert_eq!(l_img.last().unwrap()["temporal_confidence"], true);

    // 4. Combined `--adaptive-crops 2 --temporal-confidence`.
    write_frames(
        &t.join("hi_frames"),
        5,
        96,
        64,
        |i| format!("{i:04}.png"),
        |i| [20 + i as u8 * 20, 60 + i as u8 * 15, 170 - i as u8 * 18],
    );
    let l_comb = t.lines("omni detect --model @tiny_omni_tc.folo --frames @hi_frames --conf 0.25 --iou 0.7 --max-det 4 --no-anticipate --adaptive-crops 2 --crop-size 32 --crop-classes 0 --temporal-confidence --device cpu --seed 5");
    assert_match(l_comb.last().unwrap(), json!({"event": "done", "mode": "temporal", "frames": 5}));
    assert_match(l_comb.last().unwrap(), json!({"temporal_confidence": true, "adaptive_crops_budget": 2}));
    let comb_frames = events_of(&l_comb, "frame");
    assert_eq!(comb_frames.len(), 5);
    for f in &comb_frames {
        let dets = varr(&f["detections"]);
        assert!(dets.len() <= 4 && dets.iter().all(|d| (0.25..=1.0).contains(&vf(&d["score"]))));
        assert_scores_desc(dets);
        assert!(f.get("adaptive_crops").is_some() && f["crop_stats"]["merged_detections"] == dets.len());
    }

    // 5. Provenance check: `--conf` governs overview while `--crop-conf` governs crops.
    let l_hc = t.lines("omni detect --model @tiny_omni_tc.folo --image @hi_frames/0000.png --conf 1.0 --crop-conf 0.0 --iou 0.7 --no-anticipate --adaptive-crops 1 --crop-size 32 --temporal-confidence --device cpu");
    let f_hc = first_event(&l_hc, "frame");
    let r = varr(&varr(&f_hc["adaptive_crops"])[0]["rect"]);
    let (cx1, cy1, cw, ch) = (vf(&r[0]), vf(&r[1]), vf(&r[2]), vf(&r[3]));
    let hc_dets = varr(&f_hc["detections"]);
    assert!(!hc_dets.is_empty() && f_hc["crop_stats"]["merged_detections"] == hc_dets.len());
    for d in hc_dets {
        assert!(vf(&d["x1"]) >= cx1 - 1e-3 && vf(&d["y1"]) >= cy1 - 1e-3);
        assert!(vf(&d["x2"]) <= cx1 + cw + 1e-3 && vf(&d["y2"]) <= cy1 + ch + 1e-3);
    }

    let l_hr = t.lines("omni detect --model @tiny_omni_tc.folo --image @hi_frames/0000.png --conf 0.25 --crop-conf 1.0 --iou 0.7 --no-anticipate --adaptive-crops 1 --crop-size 32 --temporal-confidence --device cpu");
    let f_hr = first_event(&l_hr, "frame");
    let kept = varr(&f_hr["detections"]);
    assert!(!kept.is_empty() && f_hr["crop_stats"]["merged_detections"] == kept.len());

    // 6. Standalone `--frames --temporal-confidence` resets across mixed-resolution frames.
    write_rgb(&t.join("frames_mixed/0000.png"), 64, 48, [120, 160, 200]);
    write_rgb(&t.join("frames_mixed/0001.png"), 64, 48, [120, 160, 200]);
    write_rgb(&t.join("frames_mixed/0002.png"), 96, 64, [120, 160, 200]);
    let l_mix = t.lines("omni detect --model @tiny_omni_tc.folo --frames @frames_mixed --conf 0.05 --iou 0.7 --predictive-fusion off --no-anticipate --temporal-confidence --device cpu");
    let mf = events_of(&l_mix, "frame");
    assert!(mf.len() == 3 && mf[0]["image"] == json!([64, 48]) && mf[2]["image"] == json!([96, 64]));
    let scores_of = |f: &Value| varr(&f["detections"]).iter().map(|d| vf(&d["score"])).collect::<Vec<_>>();
    let (s0, s1, s2) = (scores_of(mf[0]), scores_of(mf[1]), scores_of(mf[2]));
    assert!(!s0.is_empty() && s1 != s0 && s2 == s0);
    assert_eq!(first_event(&l_mix, "done")["temporal_confidence"], true);
}
