//! End-to-end CPU integration tests for `LatentOmniModel` (`--vae`) across
//! `folo omni detect`, `folo omni rollout`, `folo omni plan`, and `folo omni bench`,
//! plus error-path validation when `--vae` is omitted, mismatched, or passed for a pixel model.

use folo_api::OmniEvalReport;
use folo_omni::export_omni_f16;
use serde_json::json;

use super::common::{
    Cli, assert_files, assert_match, edit_folo_meta, save_tiny_latent_omni_and_vae, save_vae, tiny_omni,
    varr, write_rgb,
};

#[test]
fn omni_latent_vae_detect_rollout_plan_bench_and_guards() {
    let t = Cli::new("cli-omni-latent-infer");
    let lat_m = t.join("tiny_latent_omni.folo");
    save_tiny_latent_omni_and_vae(&lat_m, &t.join("tiny_vae_d4.folo"), Some("arena"), None, 41);
    tiny_omni(&t.join("tiny_pixel_omni.folo"), "arena", 42);
    save_vae(&t.join("wrong_vae_fp.folo"), 999, 0.5, 4, 4);
    save_vae(&t.join("wrong_vae_ch.folo"), 998, 0.5, 8, 4);
    save_vae(&t.join("wrong_vae_ds.folo"), 997, 0.5, 4, 8);

    write_rgb(&t.join("frame_128.png"), 128, 128, [40, 90, 140]);
    write_rgb(&t.join("frames_128/0000.png"), 128, 128, [40, 90, 140]);
    write_rgb(&t.join("frames_128/0001.png"), 128, 128, [50, 100, 150]);

    let d1 = t.ok("omni detect --model @tiny_latent_omni.folo --vae @tiny_vae_d4.folo --image @frame_128.png --conf 0.001 --device cpu");
    assert_match(&d1, json!({"event": "done", "mode": "single", "latent_space": true, "frames": 1}));
    assert!(d1["vae"].is_string());

    let det_lines = t.lines("omni detect --model @tiny_latent_omni.folo --vae @tiny_vae_d4.folo --frames @frames_128 --anticipate 2 --conf 0.001 --device cpu");
    assert_match(
        det_lines.last().unwrap(),
        json!({"event": "done", "mode": "temporal", "latent_space": true}),
    );
    assert_match(det_lines.last().unwrap(), json!({"frames": 2, "anticipate_horizon": 2}));

    let roll = t.ok("omni rollout --model @tiny_latent_omni.folo --vae @tiny_vae_d4.folo --image @frame_128.png --out-dir @latent_rollout_frames --actions 0,1 --horizon 2 --solver euler --denoise-steps 1 --device cpu");
    assert_match(&roll, json!({"event": "done", "latent_space": true, "horizon": 2}));
    assert_eq!(varr(&roll["saved_frames"]).len(), 2);
    assert_files(&t.join("latent_rollout_frames"), &["step_0001.png", "step_0002.png"]);

    let p1 = t.ok("omni plan --model @tiny_latent_omni.folo --vae @tiny_vae_d4.folo --env arena --strategy beam --horizon 1 --beam-width 2 --denoise-steps 1 --steps 1 --device cpu");
    assert_match(
        &p1,
        json!({"event": "done", "latent_space": true, "strategy": "beam", "steps_executed": 1}),
    );
    assert!(p1["best_action"].is_u64());
    let p2 = t.ok("omni plan --model @tiny_latent_omni.folo --vae @tiny_vae_d4.folo --image @frame_128.png --strategy cem --horizon 1 --samples 2 --iterations 1 --elites 1 --denoise-steps 1 --steps 1 --device cpu");
    assert_match(&p2, json!({"event": "done", "latent_space": true, "strategy": "cem"}));

    let raw = t.ok("omni bench --model @tiny_latent_omni.folo --vae @tiny_vae_d4.folo --out @latent_bench_report.json --env arena --episodes 1 --horizon 1 --stress none --counterfactual-pairs 0 --denoise-steps 1 --device cpu --seed 3");
    let r: OmniEvalReport = serde_json::from_value(raw).unwrap();
    assert!(r.env_name == "arena" && r.detection.num_frames > 0 && r.world.psnr_1.is_some());
    assert!(t.join("latent_bench_report.json").is_file());

    t.bads(&[
        "omni detect --model @tiny_latent_omni.folo --image @frame_128.png --device cpu",
        "omni rollout --model @tiny_latent_omni.folo --image @frame_128.png --horizon 1 --device cpu",
        "omni plan --model @tiny_latent_omni.folo --image @frame_128.png --horizon 1 --steps 1 --device cpu",
        "omni bench --model @tiny_latent_omni.folo --env arena --episodes 1 --horizon 1 --stress none --counterfactual-pairs 0 --device cpu",
        "omni detect --model @tiny_pixel_omni.folo --vae @tiny_vae_d4.folo --image @frame_128.png --device cpu",
        "omni rollout --model @tiny_pixel_omni.folo --vae @tiny_vae_d4.folo --image @frame_128.png --horizon 1 --device cpu",
        "omni plan --model @tiny_pixel_omni.folo --vae @tiny_vae_d4.folo --image @frame_128.png --horizon 1 --steps 1 --device cpu",
        "omni bench --model @tiny_pixel_omni.folo --vae @tiny_vae_d4.folo --env arena --episodes 1 --horizon 1 --stress none --counterfactual-pairs 0 --device cpu",
    ]);
    t.bad_msgs(&[
        ("--color-feedback requires an RGB pixel model", "omni rollout --model @tiny_latent_omni.folo --image @frame_128.png --color-feedback --horizon 1 --device cpu"),
        ("fingerprint", "omni detect --model @tiny_latent_omni.folo --vae @wrong_vae_fp.folo --image @frame_128.png --device cpu"),
        ("latent_channels", "omni detect --model @tiny_latent_omni.folo --vae @wrong_vae_ch.folo --image @frame_128.png --device cpu"),
        ("downsample", "omni detect --model @tiny_latent_omni.folo --vae @wrong_vae_ds.folo --image @frame_128.png --device cpu"),
    ]);

    let legacy = t.join("legacy_latent_omni.folo");
    std::fs::copy(&lat_m, &legacy).unwrap();
    edit_folo_meta(&legacy, |m| {
        m.remove("folo.omni.vae_fingerprint");
        m.remove("folo.omni.vae_latent_scale");
    });
    let ld = t.ok("omni detect --model @legacy_latent_omni.folo --vae @tiny_vae_d4.folo --image @frame_128.png --device cpu");
    assert_eq!(ld["latent_space"], true);
    t.bad_msgs(&[
        ("latent_channels", "omni detect --model @legacy_latent_omni.folo --vae @wrong_vae_ch.folo --image @frame_128.png --device cpu"),
        ("downsample", "omni detect --model @legacy_latent_omni.folo --vae @wrong_vae_ds.folo --image @frame_128.png --device cpu"),
    ]);

    let (loaded_lat, loaded_meta) = folo_omni::load_omni_weights(&lat_m).unwrap();
    export_omni_f16(t.join("tiny_latent_omni_f16.folo"), &loaded_lat, &loaded_meta, None).unwrap();
    let f16d = t.ok("omni detect --model @tiny_latent_omni_f16.folo --vae @tiny_vae_d4.folo --image @frame_128.png --device cpu");
    assert_eq!(f16d["latent_space"], true);
}
