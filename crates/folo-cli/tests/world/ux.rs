//! Deterministic integration tests for Tier 1+2 `folo world` UX:
//! `vae` (`train`/`inspect`/`export`), latent+memory+BPTT pipeline, `--cache ram`, `--flip-augment`,
//! `pack`/`split`/`import`, and SOTA ODE/self-forcing/shortcut/context-noise flags.

use crate::common::{
    Cli, assert_contains_all, assert_describe_has, assert_match, assert_near, events_of, folo_cmd, run_cmd,
    run_cmd_json, s, save_tiny_model, varr, vf, vs, vu, write_frames,
};
use serde_json::{Value, json};

#[test]
fn world_ux_describe_lists_new_subcommands() {
    assert_describe_has(&["world"], "subcommands", &["pack", "split", "import", "vae"]);
    assert_describe_has(&["world", "vae"], "subcommands", &["train", "export", "inspect"]);
}

#[test]
fn world_vae_train_inspect_export_and_latent_memory_bptt_pipeline() {
    let t = Cli::new("cli-world-ux-latent");
    t.ok("world synth --env arena --out @arena_ds --episodes 4 --steps 6 --size 32 --format packed --policy random --val-fraction 0.25 --seed 11");

    let vae_done = t.ok("world vae train --data @arena_ds --out @vae_run --downsample 4 --latent-channels 4 --base-channels 8 --groups 4 --size 32 --epochs 1 --batch 8 --lr 3e-4 --device cpu --seed 3");
    let w1 = json!({"event": "done", "status": "completed", "arch": "folo-world-vae-d4c4", "downsample": 4, "latent_channels": 4, "base_channels": 8, "groups": 4, "epochs_completed": 1});
    assert_match(&vae_done, w1);
    let vae_best = t.join("vae_run/weights/best.folo");
    assert!(vae_best.is_file() && t.join("vae_run/weights/last.folo").is_file());
    assert_eq!(vs(&vae_done["weights"]["best_path"]), s(&vae_best).replace('\\', "/"));

    let vi = t.ok("world vae inspect @vae_run/weights/best.folo");
    let wv = json!({"task": "world-vae", "arch": "folo-world-vae-d4c4", "downsample": 4, "latent_channels": 4, "base_channels": 8, "precision": "f32"});
    assert_match(&vi, wv);
    assert!(vf(&vi["latent_scale"]) > 0.0 && vu(&vi["params"]) > 0);

    for (src, dst, dt, fmt) in [
        ("@vae_run/weights/best.folo", "vae-f16.folo", "f16", "folo-f16"),
        ("@vae-f16.folo", "vae-f32.folo", "f32", "folo-f32"),
    ] {
        let exp = t.ok(&format!("world vae export --model {src} --out @{dst} --dtype {dt}"));
        assert_match(&exp, json!({"format": fmt, "dtype": dt}));
        assert!(t.join(dst).is_file());
        assert_match(&t.ok(&format!("world vae inspect @{dst}")), json!({"precision": dt, "downsample": 4}));
    }

    save_tiny_model(&t.join("detect.folo"), &["circle"], Some(64), 0);
    t.errs(&[
        (2, "usage", "world vae export --model @vae_run/weights/best.folo --out @vae_run/weights/best.folo --dtype f16"),
        (1, "output_exists", "world vae export --model @vae_run/weights/best.folo --out @vae-f16.folo --dtype f16"),
        (1, "invalid_weights", "world vae inspect @detect.folo"),
        (2, "invalid_config", "world vae train --data @arena_ds --downsample 6 --size 32 --device cpu"),
    ]);

    let wtr = t.ok("world train --data @arena_ds --vae @vae_run/weights/best.folo --out @world_latent_run --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --memory-channels 4 --bptt-steps 2 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --denoise-steps 2 --device cpu --seed 7");
    let wt = json!({"event": "done", "status": "completed", "latent_space": true, "latent_channels": 4, "memory_channels": 4, "bptt_steps": 2, "epochs_completed": 1});
    assert_match(&wtr, wt);
    assert!(
        t.join("world_latent_run/weights/best.folo").is_file()
            && t.join("world_latent_run/weights/last.folo").is_file()
    );
    let wi = t.ok("world inspect @world_latent_run/weights/best.folo");
    assert_match(&wi, json!({"latent_space": true, "latent_channels": 4, "memory_channels": 4}));

    t.bad("world train --data @arena_ds --resume @world_latent_run/weights/last.folo --out @world_latent_run --epochs 2 --device cpu");
    let wr = t.ok("world train --data @arena_ds --vae @vae_run/weights/best.folo --resume @world_latent_run/weights/last.folo --out @world_latent_run --epochs 2 --device cpu");
    assert_eq!(wr["epochs_completed"], 2);

    t.bad_msgs(&[
        ("--vae", "world eval --model @world_latent_run/weights/best.folo --data @arena_ds --split val --horizon 2 --episodes 1 --denoise-steps 2 --device cpu"),
        ("--color-feedback", "world eval --model @world_latent_run/weights/best.folo --data @arena_ds --device cpu --color-feedback"),
        ("--vae", "world rollout --model @world_latent_run/weights/best.folo --env arena --actions up,right --denoise-steps 2 --device cpu"),
    ]);
    let ev = t.ok("world eval --model @world_latent_run/weights/best.folo --vae @vae_run/weights/best.folo --data @arena_ds --split val --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42");
    assert_match(&ev, json!({"latent_space": true, "source": "dataset", "episodes": 1}));
    assert_eq!(varr(&ev["report"]["rollout"]).len(), 2);

    let rlines = t.lines("world rollout --model @world_latent_run/weights/best.folo --vae @vae_run/weights/best.folo --out @latent_strip.png --env arena --actions up,right --denoise-steps 2 --device cpu --seed 1");
    assert_eq!(events_of(&rlines, "step").len(), 2);
    assert_match(rlines.last().unwrap(), json!({"event": "done", "latent_space": true, "steps": 2}));
    assert_eq!(rlines.last().unwrap()["filmstrip_size"], json!([64, 64]));
    let img = image::open(t.join("latent_strip.png")).unwrap();
    assert_eq!((img.width(), img.height()), (64, 64));
}

#[test]
fn world_train_cache_ram_flip_augment_and_overrides() {
    let t = Cli::new("cli-world-ux-cache-flip");
    t.ok("world synth --env arena --out @arena_ds --episodes 3 --steps 6 --size 32 --format packed --policy random --val-fraction 0.0 --seed 5");
    let done = t.ok("world train --data @arena_ds --out @run --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --cache ram --flip-augment --self-forcing 0.1 --terminal-oversample 2 --denoise-steps 1 --device cpu --seed 9");
    let wd = json!({"event": "done", "status": "completed", "cache_ram": true, "flip_augment": true, "terminal_oversample": 2});
    assert_match(&done, wd);
    assert_near(&done["self_forcing_prob"], 0.1, 1e-6);

    write_frames(
        &t.join("raw_asymmetric"),
        5,
        32,
        32,
        |i| format!("frames/{i:04}.png"),
        |i| [20 * i as u8, 40, 80],
    );
    std::fs::write(t.join("raw_asymmetric/actions.csv"), "frame,action\n0,alpha\n1,beta\n2,alpha\n3,beta\n")
        .unwrap();
    let imp = t.ok("world import --src @raw_asymmetric --out @asym_ds --mode frames --val-fraction 0.0 --format packed --codec raw");
    assert!(imp["inferred_flip_action_map"].is_null());
    t.bad("world train --data @asym_ds --scale tiny --epochs 1 --batch 2 --size 32 --context 2 --no-val --flip-augment --device cpu");
}

#[test]
fn world_pack_split_and_import_frames_csv() {
    let t = Cli::new("cli-world-ux-prep");
    for ep in 0..4 {
        let ep_dir = t.join(format!("raw_recordings/ep_{ep:02}"));
        write_frames(
            &ep_dir,
            5,
            32,
            32,
            |f| format!("frames/frame_{f:04}.png"),
            |f| [(ep * 40 + f * 10) as u8, 120, 200],
        );
        let csv = "frame,action,reward,done\n0,left,0.0,0\n1,right,0.5,0\n2,noop,0.0,0\n3,left,1.0,1\n";
        std::fs::write(ep_dir.join("actions.csv"), csv).unwrap();
    }

    let imp = t.ok("world import --src @raw_recordings --out @imported_frames_ds --mode auto --fps 20 --size 32x32 --format frames --codec png --val-fraction 0.25 --seed 4");
    let wi = json!({"event": "done", "storage": "frames", "episodes": {"total": 4, "train": 3, "val": 1}, "frames": {"total": 20}, "transitions": {"total": 16}});
    assert_match(&imp, wi);
    assert!(imp["inferred_flip_action_map"].is_object());
    assert_match(&t.ok("world check @imported_frames_ds"), json!({"ok": true, "counts": {"error": 0}}));

    let pr = t.ok("world pack --data @imported_frames_ds --out @packed_raw_ds --codec raw");
    let wp =
        json!({"event": "done", "storage": "packed", "codec": "raw_rgb24", "shards": {"train": 1, "val": 1}});
    assert_match(&pr, wp);
    assert_match(&t.ok("world check @packed_raw_ds"), json!({"ok": true, "episodes_checked": 4}));
    let pj =
        t.ok("world pack --data @imported_frames_ds --out @packed_jpg_ds --codec jpeg --jpeg-quality 85");
    assert_eq!(pj["codec"], "jpeg");

    let sp = t.ok("world split --data @packed_raw_ds --out @resplit_ds --val-fraction 0.25 --test-fraction 0.25 --seed 13");
    assert_match(&sp, json!({"event": "done", "episodes": {"total": 4, "train": 2, "val": 1, "test": 1}}));
    assert_match(&t.ok("world stats @resplit_ds"), json!({"splits": {"train": 2, "val": 1, "test": 1}}));
    assert_eq!(t.ok("world check @resplit_ds")["ok"], true);

    assert_eq!(imp["steps_after_done"], json!([]));
    world_recordings_that_go_on_after_done(&t);

    std::fs::write(t.join("clip.mp4"), b"not a real mp4").unwrap();
    t.exists("world pack --data @imported_frames_ds --out @packed_raw_ds --codec raw");
    t.bad("world split --data @packed_raw_ds --out @bad_split --val-fraction 0.7 --test-fraction 0.5");
    t.usage("world import --src @clip.mp4 --out @vid_out --mode video");
}

#[test]
fn world_pixel_vae_mismatch_and_resume_flag_checks() {
    let t = Cli::new("cli-world-ux-resume-checks");
    t.ok("world synth --env arena --out @arena_ds --episodes 3 --steps 6 --size 32 --format packed --policy random --val-fraction 0.0 --seed 17");
    t.bad("world train --data @arena_ds --out @should_not_exist --scale folo-world-n --epochs 1 --batch 2 --size 32 --context 2 --memory-channels 12 --no-val --device cpu");
    assert!(!t.join("should_not_exist").exists());

    let p = t.ok("world train --data @arena_ds --out @pixel_run --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu --seed 19");
    assert_match(&p, json!({"latent_space": false, "cache_ram": false}));
    assert!(
        t.join("pixel_run/weights/best.folo").is_file() && t.join("pixel_run/weights/last.folo").is_file()
    );
    std::fs::write(t.join("unused_vae.folo"), b"not-opened-for-pixel-model").unwrap();

    t.bads(&[
        "world eval --model @pixel_run/weights/best.folo --vae @unused_vae.folo --env arena --horizon 2 --episodes 1 --denoise-steps 1 --device cpu",
        "world rollout --model @pixel_run/weights/best.folo --vae @unused_vae.folo --env arena --actions up --denoise-steps 1 --device cpu",
        "world train --data @arena_ds --resume @pixel_run/weights/last.folo --vae @unused_vae.folo --epochs 2 --no-val --device cpu",
        "world train --data @arena_ds --resume @pixel_run/weights/last.folo --out @pixel_run --epochs 2 --no-val --memory-channels 4 --device cpu",
        "world train --data @arena_ds --resume @pixel_run/weights/last.folo --out @pixel_run --epochs 2 --no-val --bptt-steps 2 --device cpu",
        "world train --data @arena_ds --resume @pixel_run/weights/last.folo --out @pixel_run --epochs 2 --no-val --flip-augment --device cpu",
    ]);
    let r = t.ok("world train --data @arena_ds --resume @pixel_run/weights/last.folo --out @pixel_run --epochs 2 --no-val --cache ram --device cpu");
    assert_match(&r, json!({"epochs_completed": 2, "cache_ram": true}));
}

/// All recordings but the last hold two games: a warning, three names in the text and all of them in the JSON.
fn world_recordings_that_go_on_after_done(t: &Cli) {
    for (src, mixed, more) in [
        ("games", 5, "2 more episodes go on after done"),
        ("few_games", 4, "1 more episode goes on after done"),
    ] {
        for ep in 0..=mixed {
            let dir = t.join(format!("{src}/ep_{ep}"));
            write_frames(
                &dir,
                5,
                32,
                32,
                |f| format!("frames/{f:04}.png"),
                |f| [(ep * 30 + f * 9) as u8, 90, 40],
            );
            let first = u8::from(ep != mixed);
            let csv = format!("frame,action,done\n0,left,0\n1,right,{first}\n2,left,0\n3,right,1\n");
            std::fs::write(dir.join("actions.csv"), csv).unwrap();
        }
        for (args, list) in [
            (
                format!("world import --json --src @{src} --out @{src}_ds --val-fraction 0.0"),
                "steps_after_done",
            ),
            (format!("world check --json @{src}_ds"), "issues"),
        ] {
            let (rc, lines, text) = run_cmd_json(folo_cmd().args(t.args(&args)));
            let found = lines.last().unwrap()[list].as_array().unwrap();
            assert_eq!((rc, found.len()), (0, mixed), "{text}");
            assert!(found.iter().all(|i| i["episode_id"] != format!("ep_{mixed}")), "{found:?}");
            assert_eq!(text.matches("goes on after done at step 1").count(), 3, "{text}");
            assert!(text.contains(more), "{text}");
            assert_eq!(text.matches("if these are separate games").count(), 1, "{text}");
        }
    }
}

#[test]
fn world_import_grouped_csv_cwd_isolation_and_validation() {
    let t = Cli::new("cli-world-ux-import-edge");
    for ep in ["ep_a", "ep_b"] {
        write_frames(
            &t.join("grouped_flat"),
            3,
            32,
            32,
            |f| format!("frames/{ep}_{f:02}.png"),
            |_| [60, 90, 140],
        );
    }
    std::fs::write(t.join("grouped_flat/grouped.csv"), "episode_id,frame,action\nep_a,ep_a_00.png,left\nep_a,ep_a_01.png,right\nep_a,ep_a_02.png,noop\nep_b,ep_b_00.png,right\nep_b,ep_b_01.png,left\nep_b,ep_b_02.png,noop\n").unwrap();
    let g = t.ok("world import --src @grouped_flat --out @grouped_ds --log grouped.csv --mode auto --val-fraction 0.0 --format packed --codec raw");
    let wg = json!({"event": "done", "mode": "episodes", "episodes": {"total": 2}, "frames": {"total": 6}, "transitions": {"total": 4}});
    assert_match(&g, wg);
    assert_eq!(t.ok("world check @grouped_ds")["ok"], true);

    let poison = t.join("poison_cwd");
    std::fs::create_dir_all(&poison).unwrap();
    std::fs::write(poison.join("custom.csv"), "not,valid,action,log\n@@@\n").unwrap();
    let ep0 = t.join("rec_with_custom_log/ep_00");
    write_frames(&ep0, 3, 32, 32, |f| format!("frames/{f:04}.png"), |_| [30, 120, 40]);
    std::fs::write(ep0.join("custom.csv"), "frame,action\n0,left\n1,right\n").unwrap();
    let args = t.args("world import --json --src @rec_with_custom_log --out @rec_ds --mode auto --log custom.csv --val-fraction 0.0");
    let (rc, lines, stderr) = run_cmd_json(folo_cmd().current_dir(&poison).args(args));
    assert_eq!(rc, 0, "{stderr}");
    assert_match(lines.last().unwrap(), json!({"mode": "frames", "episodes": {"total": 1}}));

    std::fs::write(t.join("not_a_dir.mp4"), b"bytes").unwrap();
    t.errs(&[
        (2, "usage", "world import --src @rec_with_custom_log --out @tmp_out --mode frames --chunk-overlap 0"),
        (2, "invalid_config", "world import --src @rec_with_custom_log --out @tmp_out --mode frames --episode-len 4 --chunk-overlap 0"),
        (2, "invalid_config", "world import --src @rec_with_custom_log --out @tmp_out --mode video"),
        (2, "invalid_config", "world import --src @not_a_dir.mp4 --out @tmp_out --mode frames"),
    ]);

    std::fs::create_dir_all(t.join("broken_episodes")).unwrap();
    std::fs::write(
        t.join("broken_episodes/episodes.jsonl"),
        r#"{"episode_id":"ep0","frames":["missing_0.png","missing_1.png"],"actions":[0]}"#,
    )
    .unwrap();
    let nf =
        t.err(3, "path_not_found", "world import --src @broken_episodes --out @broken_out --mode episodes");
    assert!(!vs(&nf["hint"]).contains("world.yaml"));
}

#[test]
fn world_vae_train_progress_events_calibrated_scale_and_cache_ram() {
    let t = Cli::new("cli-world-vae-scale-progress-cache");
    t.ok("world synth --env arena --out @arena_ds --episodes 4 --steps 4 --size 32 --format packed --policy random --val-fraction 0.25 --seed 19");

    let lines = t.lines("world vae train --data @arena_ds --out @vae_json --downsample 4 --latent-channels 4 --base-channels 8 --groups 4 --size 32 --epochs 2 --batch 8 --lr 1e-3 --cache ram --device cpu --seed 5");
    let ep_evs = events_of(&lines, "epoch");
    assert_eq!(ep_evs.len(), 2);
    for (idx, ev) in ep_evs.iter().enumerate() {
        assert_match(ev, json!({"epoch": idx + 1, "epochs": 2}));
        assert!(
            ["train_loss", "train_psnr", "val_psnr", "duration_s"]
                .iter()
                .all(|k| ev[k].as_f64().is_some_and(f64::is_finite))
        );
        assert!(vf(&ev["duration_s"]) >= 0.0);
    }
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "cache_ram": true}));
    let done_scale = vf(&done["latent_scale"]);
    assert!((0.05..=20.0).contains(&done_scale) && (done_scale - 1.0).abs() > 1e-3);
    assert_near(&t.ok("world vae inspect @vae_json/weights/best.folo")["latent_scale"], done_scale, 1e-6);

    let hargs = t.args("world vae train --data @arena_ds --out @vae_human --downsample 4 --latent-channels 4 --base-channels 8 --groups 4 --size 32 --epochs 1 --batch 8 --cache ram --device cpu --seed 5");
    let (hrc, hstdout, hstderr) = run_cmd(folo_cmd().args(hargs));
    assert_eq!(hrc, 0, "{hstderr}");
    assert_contains_all(&hstdout, &["epoch 1/1", "val_psnr=", "latent_scale "]);
}

#[test]
fn world_sota_flags_train_resume_eval_rollout_and_arcade_3d_envs() {
    let t = Cli::new("cli-world-sota-flags");
    let p = t.ok("world synth --env pong --out @pong_ds --episodes 4 --steps 8 --size 32 --format packed --policy random --val-fraction 0.25 --seed 3");
    assert_match(&p, json!({"environment": "pong", "episodes": {"train": 3, "val": 1}}));
    assert_eq!(t.ok("world synth --env fps3d --out @fps3d_ds --episodes 2 --steps 4 --size 32 --format packed --policy random --val-fraction 0.0 --seed 5")["environment"], "fps3d");
    t.bad("world synth --env snake --out @snake_cont --episodes 2 --steps 4 --size 32 --continuous");
    assert!(!t.join("snake_cont").exists());

    let td = t.ok("world train --data @pong_ds --out @sota_run --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --self-forcing 0.25 --self-forcing-steps 2 --self-forcing-ramp-epochs 2 --shortcut-weight 0.2 --shortcut-dt 0.5 --shortcut-fraction 0.5 --context-noise 0.05 --context-noise-prob 0.3 --schedule shifted:2.5 --cfg 1.5 --cfg-rescale 0.5 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --denoise-steps 2 --device cpu --seed 7");
    let check_sota = |v: &Value, epochs: u64| {
        assert_match(
            v,
            json!({"epochs_completed": epochs, "self_forcing_steps": 2, "self_forcing_ramp_epochs": 2}),
        );
        assert_eq!(v["schedule"], "shifted:2.5");
        for (k, want) in [
            ("shortcut_weight", 0.2),
            ("shortcut_dt", 0.5),
            ("shortcut_fraction", 0.5),
            ("context_noise_std", 0.05),
            ("context_noise_prob", 0.3),
            ("cfg", 1.5),
            ("cfg_rescale", 0.5),
        ] {
            assert_near(&v[k], want, 1e-6);
        }
    };
    assert_eq!(td["event"], "done");
    assert_near(&td["self_forcing_prob"], 0.25, 1e-6);
    check_sota(&td, 1);

    assert!(t.join("sota_run/weights/last.folo").is_file() && t.join("sota_run/weights/best.folo").is_file());
    check_sota(&t.ok("world train --data @pong_ds --resume @sota_run/weights/last.folo --out @sota_run --epochs 2 --no-val --device cpu"), 2);

    let ro = t.ok("world train --data @pong_ds --resume @sota_run/weights/last.folo --out @sota_run --epochs 3 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --schedule cosine --cfg 2.0 --cfg-rescale 0.75 --device cpu");
    assert_match(&ro, json!({"epochs_completed": 3, "schedule": "cosine"}));
    assert_near(&ro["cfg"], 2.0, 1e-6);
    assert_near(&ro["cfg_rescale"], 0.75, 1e-6);

    for bad in [
        "--self-forcing-steps 1",
        "--self-forcing-warmup-epochs 5",
        "--shortcut-weight 0.0",
        "--shortcut-dt 0.25",
        "--shortcut-fraction 0.25",
        "--context-noise 0.1",
        "--context-noise-prob 0.1",
    ] {
        t.bad(&format!("world train --data @pong_ds --resume @sota_run/weights/last.folo --out @sota_run --epochs 4 --no-val {bad} --device cpu"));
    }

    let ev_ds = t.ok("world eval --model @sota_run/weights/best.folo --data @pong_ds --split val --horizon 2 --episodes 2 --eval-batch-size 2 --denoise-steps 2 --schedule cosine --cfg 1.5 --cfg-rescale 0.5 --device cpu --seed 42");
    assert_match(&ev_ds, json!({"eval_batch_size": 2, "schedule": "cosine"}));
    assert_near(&ev_ds["cfg_rescale"], 0.5, 1e-6);
    let ev_p = t.ok("world eval --model @sota_run/weights/best.folo --env pong --horizon 2 --episodes 2 --eval-batch-size 2 --denoise-steps 2 --schedule shifted:2.0 --cfg 1.5 --cfg-rescale 0.4 --device cpu --seed 42");
    let wp = json!({"source": "env", "env": "pong", "eval_batch_size": 2, "schedule": "shifted:2"});
    assert_match(&ev_p, wp);
    assert_near(&ev_p["cfg_rescale"], 0.4, 1e-6);
    let roll = t.ok("world rollout --model @sota_run/weights/best.folo --env pong --steps 2 --denoise-steps 2 --schedule cosine --cfg 1.5 --cfg-rescale 0.6 --device cpu --seed 1");
    assert_match(&roll, json!({"event": "done", "env": "pong", "schedule": "cosine"}));
    assert_near(&roll["cfg_rescale"], 0.6, 1e-6);

    t.bads(&[
        "world train --data @pong_ds --scale tiny --context 2 --self-forcing-steps 3 --no-val --device cpu",
        "world eval --model @sota_run/weights/best.folo --env pong --eval-batch-size 0 --device cpu",
        "world eval --model @sota_run/weights/best.folo --env pong --schedule shifted:0 --device cpu",
        "world rollout --model @sota_run/weights/best.folo --env pong --cfg-rescale 1.5 --device cpu",
        "world bench --model @sota_run/weights/best.folo --envs pong --device cpu",
    ]);
}
