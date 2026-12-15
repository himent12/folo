//! Deterministic integration tests for Tier 1+2 `folo world` UX:
//! `vae` (`train`/`inspect`/`export`), latent+memory+BPTT pipeline, `--cache ram`, `--flip-augment`,
//! `pack`/`split`/`import`, and SOTA ODE/self-forcing/shortcut/context-noise flags.

mod common;

use common::{
    argv, assert_describe_has, assert_match, assert_near, cmd_err, cmd_json, cmd_ok, folo_cmd, run_cmd,
    run_cmd_json, s, save_tiny_model, varr, vs, write_rgb,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};

#[test]
fn world_ux_describe_lists_new_subcommands() {
    assert_describe_has(&["world"], "subcommands", &["pack", "split", "import", "vae"]);
    assert_describe_has(&["world", "vae"], "subcommands", &["train", "export", "inspect"]);
}

#[test]
fn world_vae_train_inspect_export_and_latent_memory_bptt_pipeline() {
    let dir = TestDir::new("cli-world-ux-latent");
    let (ds, vae_run, world_run) = (dir.join("arena_ds"), dir.join("vae_run"), dir.join("world_latent_run"));
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 4 --steps 6 --size 32 --format packed --policy random --val-fraction 0.25 --seed 11",
    );

    let vae_done = cmd_ok(
        &["world", "vae", "train", "--data", s(&ds), "--out", s(&vae_run)],
        "--downsample 4 --latent-channels 4 --base-channels 8 --groups 4 --size 32 --epochs 1 --batch 8 --lr 3e-4 --device cpu --seed 3",
    );
    assert_match(
        &vae_done,
        json!({"event": "done", "status": "completed", "arch": "folo-world-vae-d4c4", "downsample": 4, "latent_channels": 4, "base_channels": 8, "groups": 4, "epochs_completed": 1}),
    );
    let (vae_best, vae_last) = (vae_run.join("weights/best.folo"), vae_run.join("weights/last.folo"));
    assert!(vae_best.is_file() && vae_last.is_file());
    assert_eq!(vs(&vae_done["weights"]["best_path"]), s(&vae_best).replace('\\', "/"));

    let vae_insp = cmd_ok(&["world", "vae", "inspect", s(&vae_best)], "");
    assert_match(
        &vae_insp,
        json!({"task": "world-vae", "arch": "folo-world-vae-d4c4", "downsample": 4, "latent_channels": 4, "base_channels": 8, "precision": "f32"}),
    );
    assert!(vae_insp["latent_scale"].as_f64().unwrap() > 0.0 && vae_insp["params"].as_u64().unwrap() > 0);

    let (vae_f16, vae_f32) = (dir.join("vae-f16.folo"), dir.join("vae-f32.folo"));
    for (src, dst, dt, fmt) in
        [(&vae_best, &vae_f16, "f16", "folo-f16"), (&vae_f16, &vae_f32, "f32", "folo-f32")]
    {
        assert_match(
            &cmd_ok(
                &["world", "vae", "export", "--model", s(src), "--out", s(dst)],
                &format!("--dtype {dt}"),
            ),
            json!({"format": fmt, "dtype": dt}),
        );
        assert!(dst.is_file());
        assert_match(
            &cmd_ok(&["world", "vae", "inspect", s(dst)], ""),
            json!({"precision": dt, "downsample": 4}),
        );
    }

    let det_model = dir.join("detect.folo");
    save_tiny_model(&det_model, &["circle"], Some(64), 0);
    for (prefix, flags, exit, code) in [
        (
            &["world", "vae", "export", "--model", s(&vae_best), "--out", s(&vae_best)][..],
            "--dtype f16",
            2,
            "usage",
        ),
        (
            &["world", "vae", "export", "--model", s(&vae_best), "--out", s(&vae_f16)],
            "--dtype f16",
            1,
            "output_exists",
        ),
        (&["world", "vae", "inspect", s(&det_model)], "", 1, "invalid_weights"),
        (
            &["world", "vae", "train", "--data", s(&ds)],
            "--downsample 6 --size 32 --device cpu",
            2,
            "invalid_config",
        ),
    ] {
        cmd_err(prefix, flags, exit, code);
    }

    let train_done = cmd_ok(
        &["world", "train", "--data", s(&ds), "--vae", s(&vae_best), "--out", s(&world_run)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --memory-channels 4 --bptt-steps 2 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --denoise-steps 2 --device cpu --seed 7",
    );
    assert_match(
        &train_done,
        json!({"event": "done", "status": "completed", "latent_space": true, "latent_channels": 4, "memory_channels": 4, "bptt_steps": 2, "epochs_completed": 1}),
    );
    let (world_best, world_last) = (world_run.join("weights/best.folo"), world_run.join("weights/last.folo"));
    assert!(world_best.is_file() && world_last.is_file());
    assert_match(
        &cmd_ok(&["world", "inspect", s(&world_best)], ""),
        json!({"latent_space": true, "latent_channels": 4, "memory_channels": 4}),
    );

    cmd_err(
        &["world", "train", "--data", s(&ds), "--resume", s(&world_last), "--out", s(&world_run)],
        "--epochs 2 --device cpu",
        2,
        "invalid_config",
    );
    assert_eq!(
        cmd_ok(
            &[
                "world",
                "train",
                "--data",
                s(&ds),
                "--vae",
                s(&vae_best),
                "--resume",
                s(&world_last),
                "--out",
                s(&world_run),
            ],
            "--epochs 2 --device cpu",
        )["epochs_completed"],
        2
    );

    let ev_err = cmd_err(
        &["world", "eval", "--model", s(&world_best), "--data", s(&ds)],
        "--split val --horizon 2 --episodes 1 --denoise-steps 2 --device cpu",
        2,
        "invalid_config",
    );
    assert!(vs(&ev_err["message"]).contains("--vae"));
    let feedback_err = cmd_err(
        &["world", "eval", "--model", s(&world_best), "--data", s(&ds)],
        "--device cpu --color-feedback",
        2,
        "invalid_config",
    );
    assert!(vs(&feedback_err["message"]).contains("--color-feedback"));
    let ev_ok = cmd_ok(
        &["world", "eval", "--model", s(&world_best), "--vae", s(&vae_best), "--data", s(&ds)],
        "--split val --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42",
    );
    assert_match(&ev_ok, json!({"latent_space": true, "source": "dataset", "episodes": 1}));
    assert_eq!(varr(&ev_ok["report"]["rollout"]).len(), 2);

    let r_err = cmd_err(
        &["world", "rollout", "--model", s(&world_best)],
        "--env arena --actions up,right --denoise-steps 2 --device cpu",
        2,
        "invalid_config",
    );
    assert!(vs(&r_err["message"]).contains("--vae"));

    let strip = dir.join("latent_strip.png");
    let (rc, rlines, rerr) = cmd_json(
        &["world", "rollout", "--model", s(&world_best), "--vae", s(&vae_best), "--out", s(&strip)],
        "--env arena --actions up,right --denoise-steps 2 --device cpu --seed 1",
    );
    assert_eq!(rc, 0, "{rerr}");
    assert_eq!(rlines.iter().filter(|v| v["event"] == "step").count(), 2);
    assert_match(
        rlines.last().unwrap(),
        json!({"event": "done", "latent_space": true, "steps": 2, "filmstrip_size": [64, 64]}),
    );
    let img = image::open(&strip).unwrap();
    assert_eq!((img.width(), img.height()), (64, 64));
}

#[test]
fn world_train_cache_ram_flip_augment_and_overrides() {
    let dir = TestDir::new("cli-world-ux-cache-flip");
    let (ds, run_dir) = (dir.join("arena_ds"), dir.join("run"));
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 3 --steps 6 --size 32 --format packed --policy random --val-fraction 0.0 --seed 5",
    );
    let done = cmd_ok(
        &["world", "train", "--data", s(&ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --cache ram --flip-augment --self-forcing 0.1 --terminal-oversample 2 --denoise-steps 1 --device cpu --seed 9",
    );
    assert_match(
        &done,
        json!({"event": "done", "status": "completed", "cache_ram": true, "flip_augment": true, "terminal_oversample": 2}),
    );
    assert_near(&done["self_forcing_prob"], 0.1, 1e-6);

    let raw_ep = dir.join("raw_asymmetric");
    for i in 0..5 {
        write_rgb(&raw_ep.join(format!("frames/{i:04}.png")), 32, 32, [20 * i as u8, 40, 80]);
    }
    std::fs::write(raw_ep.join("actions.csv"), "frame,action\n0,alpha\n1,beta\n2,alpha\n3,beta\n").unwrap();
    let asym_ds = dir.join("asym_ds");
    let imp = cmd_ok(
        &["world", "import", "--src", s(&raw_ep), "--out", s(&asym_ds)],
        "--mode frames --val-fraction 0.0 --format packed --codec raw",
    );
    assert!(imp["inferred_flip_action_map"].is_null());
    cmd_err(
        &["world", "train", "--data", s(&asym_ds)],
        "--scale tiny --epochs 1 --batch 2 --size 32 --context 2 --no-val --flip-augment --device cpu",
        2,
        "invalid_config",
    );
}

#[test]
fn world_pack_split_and_import_frames_csv() {
    let dir = TestDir::new("cli-world-ux-prep");
    let raw_root = dir.join("raw_recordings");
    for ep in 0..4 {
        let ep_dir = raw_root.join(format!("ep_{ep:02}"));
        for f in 0..5 {
            write_rgb(
                &ep_dir.join(format!("frames/frame_{f:04}.png")),
                32,
                32,
                [(ep * 40 + f * 10) as u8, 120, 200],
            );
        }
        std::fs::write(
            ep_dir.join("actions.csv"),
            "frame,action,reward,done\n0,left,0.0,0\n1,right,0.5,0\n2,noop,0.0,0\n3,left,1.0,1\n",
        )
        .unwrap();
    }

    let imported_frames = dir.join("imported_frames_ds");
    let imp = cmd_ok(
        &["world", "import", "--src", s(&raw_root), "--out", s(&imported_frames)],
        "--mode auto --fps 20 --size 32x32 --format frames --codec png --val-fraction 0.25 --seed 4",
    );
    assert_match(
        &imp,
        json!({"event": "done", "storage": "frames", "episodes": {"total": 4, "train": 3, "val": 1}, "frames": {"total": 20}, "transitions": {"total": 16}}),
    );
    assert!(imp["inferred_flip_action_map"].is_object());
    assert_match(
        &cmd_ok(&["world", "check", s(&imported_frames)], ""),
        json!({"ok": true, "counts": {"error": 0}}),
    );

    let (packed_raw, packed_jpg) = (dir.join("packed_raw_ds"), dir.join("packed_jpg_ds"));
    assert_match(
        &cmd_ok(&["world", "pack", "--data", s(&imported_frames), "--out", s(&packed_raw)], "--codec raw"),
        json!({"event": "done", "storage": "packed", "codec": "raw_rgb24", "shards": {"train": 1, "val": 1}}),
    );
    assert_match(
        &cmd_ok(&["world", "check", s(&packed_raw)], ""),
        json!({"ok": true, "episodes_checked": 4}),
    );
    assert_eq!(
        cmd_ok(
            &["world", "pack", "--data", s(&imported_frames), "--out", s(&packed_jpg)],
            "--codec jpeg --jpeg-quality 85",
        )["codec"],
        "jpeg"
    );

    let resplit = dir.join("resplit_ds");
    assert_match(
        &cmd_ok(
            &["world", "split", "--data", s(&packed_raw), "--out", s(&resplit)],
            "--val-fraction 0.25 --test-fraction 0.25 --seed 13",
        ),
        json!({"event": "done", "episodes": {"total": 4, "train": 2, "val": 1, "test": 1}}),
    );
    assert_match(
        &cmd_ok(&["world", "stats", s(&resplit)], ""),
        json!({"splits": {"train": 2, "val": 1, "test": 1}}),
    );
    assert_eq!(cmd_ok(&["world", "check", s(&resplit)], "")["ok"], true);

    let fake_video = dir.join("clip.mp4");
    std::fs::write(&fake_video, b"not a real mp4").unwrap();
    for (prefix, flags, exit, code) in [
        (
            &["world", "pack", "--data", s(&imported_frames), "--out", s(&packed_raw)][..],
            "--codec raw",
            1,
            "output_exists",
        ),
        (
            &["world", "split", "--data", s(&packed_raw), "--out", s(&dir.join("bad_split"))],
            "--val-fraction 0.7 --test-fraction 0.5",
            2,
            "invalid_config",
        ),
        (
            &["world", "import", "--src", s(&fake_video), "--out", s(&dir.join("vid_out"))],
            "--mode video",
            2,
            "usage",
        ),
    ] {
        cmd_err(prefix, flags, exit, code);
    }
}

#[test]
fn world_pixel_vae_mismatch_and_resume_flag_checks() {
    let dir = TestDir::new("cli-world-ux-resume-checks");
    let (ds, run_dir, bad_out) = (dir.join("arena_ds"), dir.join("pixel_run"), dir.join("should_not_exist"));
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 3 --steps 6 --size 32 --format packed --policy random --val-fraction 0.0 --seed 17",
    );
    cmd_err(
        &["world", "train", "--data", s(&ds), "--out", s(&bad_out)],
        "--scale folo-world-n --epochs 1 --batch 2 --size 32 --context 2 --memory-channels 12 --no-val --device cpu",
        2,
        "invalid_config",
    );
    assert!(!bad_out.exists());

    let done = cmd_ok(
        &["world", "train", "--data", s(&ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu --seed 19",
    );
    assert_match(&done, json!({"latent_space": false, "cache_ram": false}));
    let (best, last, dummy_vae) =
        (run_dir.join("weights/best.folo"), run_dir.join("weights/last.folo"), dir.join("unused_vae.folo"));
    assert!(best.is_file() && last.is_file());
    std::fs::write(&dummy_vae, b"not-opened-for-pixel-model").unwrap();

    for (prefix, flags) in [
        (
            &["world", "eval", "--model", s(&best), "--vae", s(&dummy_vae)][..],
            "--env arena --horizon 2 --episodes 1 --denoise-steps 1 --device cpu",
        ),
        (
            &["world", "rollout", "--model", s(&best), "--vae", s(&dummy_vae)],
            "--env arena --actions up --denoise-steps 1 --device cpu",
        ),
        (
            &["world", "train", "--data", s(&ds), "--resume", s(&last), "--vae", s(&dummy_vae)],
            "--epochs 2 --no-val --device cpu",
        ),
    ] {
        cmd_err(prefix, flags, 2, "invalid_config");
    }

    let res_base = ["world", "train", "--data", s(&ds), "--resume", s(&last), "--out", s(&run_dir)];
    for bad in ["--memory-channels 4", "--bptt-steps 2", "--flip-augment"] {
        cmd_err(&res_base, &format!("--epochs 2 --no-val {bad} --device cpu"), 2, "invalid_config");
    }
    assert_match(
        &cmd_ok(&res_base, "--epochs 2 --no-val --cache ram --device cpu"),
        json!({"epochs_completed": 2, "cache_ram": true}),
    );
}

#[test]
fn world_import_grouped_csv_cwd_isolation_and_validation() {
    let dir = TestDir::new("cli-world-ux-import-edge");
    let grouped_src = dir.join("grouped_flat");
    for ep in ["ep_a", "ep_b"] {
        for f in 0..3 {
            write_rgb(&grouped_src.join(format!("frames/{ep}_{f:02}.png")), 32, 32, [60, 90, 140]);
        }
    }
    std::fs::write(
        grouped_src.join("grouped.csv"),
        "episode_id,frame,action\nep_a,ep_a_00.png,left\nep_a,ep_a_01.png,right\nep_a,ep_a_02.png,noop\nep_b,ep_b_00.png,right\nep_b,ep_b_01.png,left\nep_b,ep_b_02.png,noop\n",
    )
    .unwrap();
    let grouped_out = dir.join("grouped_ds");
    assert_match(
        &cmd_ok(
            &["world", "import", "--src", s(&grouped_src), "--out", s(&grouped_out), "--log", "grouped.csv"],
            "--mode auto --val-fraction 0.0 --format packed --codec raw",
        ),
        json!({"event": "done", "mode": "episodes", "episodes": {"total": 2}, "frames": {"total": 6}, "transitions": {"total": 4}}),
    );
    assert_eq!(cmd_ok(&["world", "check", s(&grouped_out)], "")["ok"], true);

    // Poison file in CWD must NOT hijack per-episode `--log custom.csv`.
    let (poison_cwd, rec_src, rec_out) =
        (dir.join("poison_cwd"), dir.join("rec_with_custom_log"), dir.join("rec_ds"));
    std::fs::create_dir_all(&poison_cwd).unwrap();
    std::fs::write(poison_cwd.join("custom.csv"), "not,valid,action,log\n@@@\n").unwrap();
    let ep0 = rec_src.join("ep_00");
    for f in 0..3 {
        write_rgb(&ep0.join(format!("frames/{f:04}.png")), 32, 32, [30, 120, 40]);
    }
    std::fs::write(ep0.join("custom.csv"), "frame,action\n0,left\n1,right\n").unwrap();
    let (rc, lines, stderr) = run_cmd_json(folo_cmd().current_dir(&poison_cwd).args(argv(
        &["world", "import", "--json", "--src", s(&rec_src), "--out", s(&rec_out)],
        "--mode auto --log custom.csv --val-fraction 0.0",
    )));
    assert_eq!(rc, 0, "{stderr}");
    assert_match(lines.last().unwrap(), json!({"mode": "frames", "episodes": {"total": 1}}));

    let fake_file = dir.join("not_a_dir.mp4");
    std::fs::write(&fake_file, b"bytes").unwrap();
    let out_tmp_p = dir.join("tmp_out");
    let out_tmp = s(&out_tmp_p);
    for (src, flags, exit, code) in [
        (s(&rec_src), "--mode frames --chunk-overlap 0", 2, "usage"),
        (s(&rec_src), "--mode frames --episode-len 4 --chunk-overlap 0", 2, "invalid_config"),
        (s(&rec_src), "--mode video", 2, "invalid_config"),
        (s(&fake_file), "--mode frames", 2, "invalid_config"),
    ] {
        cmd_err(&["world", "import", "--src", src, "--out", out_tmp], flags, exit, code);
    }

    let broken_ep = dir.join("broken_episodes");
    std::fs::create_dir_all(&broken_ep).unwrap();
    std::fs::write(
        broken_ep.join("episodes.jsonl"),
        r#"{"episode_id":"ep0","frames":["missing_0.png","missing_1.png"],"actions":[0]}"#,
    )
    .unwrap();
    let nf = cmd_err(
        &["world", "import", "--src", s(&broken_ep), "--out", s(&dir.join("broken_out"))],
        "--mode episodes",
        3,
        "path_not_found",
    );
    assert!(!vs(&nf["hint"]).contains("world.yaml"));
}

#[test]
fn world_vae_train_progress_events_calibrated_scale_and_cache_ram() {
    let dir = TestDir::new("cli-world-vae-scale-progress-cache");
    let (ds, run_json, run_human) = (dir.join("arena_ds"), dir.join("vae_json"), dir.join("vae_human"));
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 4 --steps 4 --size 32 --format packed --policy random --val-fraction 0.25 --seed 19",
    );

    let (rc, lines, stderr) = cmd_json(
        &["world", "vae", "train", "--data", s(&ds), "--out", s(&run_json)],
        "--downsample 4 --latent-channels 4 --base-channels 8 --groups 4 --size 32 --epochs 2 --batch 8 --lr 1e-3 --cache ram --device cpu --seed 5",
    );
    assert_eq!(rc, 0, "{stderr}");
    let ep_evs: Vec<&Value> = lines.iter().filter(|v| v["event"] == "epoch").collect();
    assert_eq!(ep_evs.len(), 2);
    for (idx, ev) in ep_evs.iter().enumerate() {
        assert_match(ev, json!({"epoch": (idx + 1) as u64, "epochs": 2}));
        for k in ["train_loss", "train_psnr", "val_psnr", "duration_s"] {
            assert!(ev[k].as_f64().is_some_and(f64::is_finite), "{k}: {ev}");
        }
        assert!(ev["duration_s"].as_f64().unwrap() >= 0.0, "{ev}");
    }
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "cache_ram": true}));
    let done_scale = done["latent_scale"].as_f64().unwrap();
    assert!((0.05..=20.0).contains(&done_scale) && (done_scale - 1.0).abs() > 1e-3);
    let insp = cmd_ok(&["world", "vae", "inspect", s(&run_json.join("weights/best.folo"))], "");
    assert_near(&insp["latent_scale"], done_scale, 1e-6);

    let (hrc, hstdout, hstderr) = run_cmd(folo_cmd().args(argv(
        &["world", "vae", "train", "--data", s(&ds), "--out", s(&run_human)],
        "--downsample 4 --latent-channels 4 --base-channels 8 --groups 4 --size 32 --epochs 1 --batch 8 --cache ram --device cpu --seed 5",
    )));
    assert!(
        hrc == 0
            && hstdout.contains("epoch 1/1")
            && hstdout.contains("val_psnr=")
            && hstdout.contains("latent_scale "),
        "rc={hrc}\nstdout={hstdout}\nstderr={hstderr}"
    );
}

#[test]
fn world_sota_flags_train_resume_eval_rollout_and_arcade_3d_envs() {
    let dir = TestDir::new("cli-world-sota-flags");
    let (pong_ds, fps_ds, bad_cont) = (dir.join("pong_ds"), dir.join("fps3d_ds"), dir.join("snake_cont"));
    assert_match(
        &cmd_ok(
            &["world", "synth", "--env", "pong", "--out", s(&pong_ds)],
            "--episodes 4 --steps 8 --size 32 --format packed --policy random --val-fraction 0.25 --seed 3",
        ),
        json!({"environment": "pong", "episodes": {"train": 3, "val": 1}}),
    );
    assert_eq!(
        cmd_ok(
            &["world", "synth", "--env", "fps3d", "--out", s(&fps_ds)],
            "--episodes 2 --steps 4 --size 32 --format packed --policy random --val-fraction 0.0 --seed 5",
        )["environment"],
        "fps3d"
    );
    cmd_err(
        &["world", "synth", "--env", "snake", "--out", s(&bad_cont)],
        "--episodes 2 --steps 4 --size 32 --continuous",
        2,
        "invalid_config",
    );
    assert!(!bad_cont.exists());

    let run_dir = dir.join("sota_run");
    let train_done = cmd_ok(
        &["world", "train", "--data", s(&pong_ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --self-forcing 0.25 --self-forcing-steps 2 --self-forcing-ramp-epochs 2 --shortcut-weight 0.2 --shortcut-dt 0.5 --shortcut-fraction 0.5 --context-noise 0.05 --context-noise-prob 0.3 --schedule shifted:2.5 --cfg 1.5 --cfg-rescale 0.5 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --denoise-steps 2 --device cpu --seed 7",
    );
    let check_sota = |v: &Value, epochs: u64| {
        assert_match(
            v,
            json!({"epochs_completed": epochs, "self_forcing_steps": 2, "self_forcing_ramp_epochs": 2, "schedule": "shifted:2.5"}),
        );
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
    assert_eq!(train_done["event"], "done");
    assert_near(&train_done["self_forcing_prob"], 0.25, 1e-6);
    check_sota(&train_done, 1);

    let (last_ckpt, best_wt) = (run_dir.join("weights/last.folo"), run_dir.join("weights/best.folo"));
    assert!(last_ckpt.is_file() && best_wt.is_file());

    let res_base = ["world", "train", "--data", s(&pong_ds), "--resume", s(&last_ckpt), "--out", s(&run_dir)];
    check_sota(&cmd_ok(&res_base, "--epochs 2 --no-val --device cpu"), 2);

    let res_ovr = cmd_ok(
        &res_base,
        "--epochs 3 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --schedule cosine --cfg 2.0 --cfg-rescale 0.75 --device cpu",
    );
    assert_match(&res_ovr, json!({"epochs_completed": 3, "schedule": "cosine"}));
    assert_near(&res_ovr["cfg"], 2.0, 1e-6);
    assert_near(&res_ovr["cfg_rescale"], 0.75, 1e-6);

    for bad in [
        "--self-forcing-steps 1",
        "--self-forcing-warmup-epochs 5",
        "--shortcut-weight 0.0",
        "--shortcut-dt 0.25",
        "--shortcut-fraction 0.25",
        "--context-noise 0.1",
        "--context-noise-prob 0.1",
    ] {
        cmd_err(&res_base, &format!("--epochs 4 --no-val {bad} --device cpu"), 2, "invalid_config");
    }

    let ev_ds = cmd_ok(
        &["world", "eval", "--model", s(&best_wt), "--data", s(&pong_ds)],
        "--split val --horizon 2 --episodes 2 --eval-batch-size 2 --denoise-steps 2 --schedule cosine --cfg 1.5 --cfg-rescale 0.5 --device cpu --seed 42",
    );
    assert_match(&ev_ds, json!({"eval_batch_size": 2, "schedule": "cosine"}));
    assert_near(&ev_ds["cfg_rescale"], 0.5, 1e-6);

    let ev_pong = cmd_ok(
        &["world", "eval", "--model", s(&best_wt)],
        "--env pong --horizon 2 --episodes 2 --eval-batch-size 2 --denoise-steps 2 --schedule shifted:2.0 --cfg 1.5 --cfg-rescale 0.4 --device cpu --seed 42",
    );
    assert_match(
        &ev_pong,
        json!({"source": "env", "env": "pong", "eval_batch_size": 2, "schedule": "shifted:2"}),
    );
    assert_near(&ev_pong["cfg_rescale"], 0.4, 1e-6);

    let roll = cmd_ok(
        &["world", "rollout", "--model", s(&best_wt)],
        "--env pong --steps 2 --denoise-steps 2 --schedule cosine --cfg 1.5 --cfg-rescale 0.6 --device cpu --seed 1",
    );
    assert_match(&roll, json!({"event": "done", "env": "pong", "schedule": "cosine"}));
    assert_near(&roll["cfg_rescale"], 0.6, 1e-6);

    let (pd, bw) = (s(&pong_ds), s(&best_wt));
    for (prefix, flags) in [
        (
            &["world", "train", "--data", pd][..],
            "--scale tiny --context 2 --self-forcing-steps 3 --no-val --device cpu",
        ),
        (&["world", "eval", "--model", bw, "--env", "pong"], "--eval-batch-size 0 --device cpu"),
        (&["world", "eval", "--model", bw, "--env", "pong"], "--schedule shifted:0 --device cpu"),
        (&["world", "rollout", "--model", bw, "--env", "pong"], "--cfg-rescale 1.5 --device cpu"),
        (&["world", "bench", "--model", bw], "--envs pong --device cpu"),
    ] {
        cmd_err(prefix, flags, 2, "invalid_config");
    }
}
