//! Fast deterministic integration tests for Tier 1+2 `folo world` UX:
//! - `folo world vae train`, `vae inspect`, `vae export`
//! - `folo world train --vae ... --memory-channels ... --bptt-steps ...` + `eval --vae` + `rollout --vae`
//! - `folo world train --cache ram --flip-augment --self-forcing ... --terminal-oversample ...`
//! - `folo world pack`, `folo world split`, and `folo world import`

mod common;

use folo_test_support::TestDir;
use serde_json::Value;

use common::{cmd_err, cmd_json, cmd_ok, folo_cmd, run_cmd_json, s, save_tiny_model, varr, vs, write_rgb};

#[test]
fn world_ux_describe_lists_new_subcommands() {
    let desc = cmd_ok(&["describe", "world"], "");
    let subs: Vec<&str> = varr(&desc["subcommands"]).iter().map(|c| vs(&c["name"])).collect();
    for want in ["pack", "split", "import", "vae"] {
        assert!(subs.contains(&want), "missing `folo world {want}` in {subs:?}");
    }

    let vae_desc = cmd_ok(&["describe", "world", "vae"], "");
    let vae_subs: Vec<&str> = varr(&vae_desc["subcommands"]).iter().map(|c| vs(&c["name"])).collect();
    for want in ["train", "export", "inspect"] {
        assert!(vae_subs.contains(&want), "missing `folo world vae {want}` in {vae_subs:?}");
    }
}

#[test]
fn world_vae_train_inspect_export_and_latent_memory_bptt_pipeline() {
    let dir = TestDir::new("cli-world-ux-latent");
    let ds = dir.join("arena_ds");
    let vae_run = dir.join("vae_run");
    let world_run = dir.join("world_latent_run");

    // 1. Generate compact 32x32 dataset (32 / downsample 4 = 8x8 latent grid, divisible by 8).
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 4 --steps 6 --size 32 --format packed --policy random --val-fraction 0.25 --seed 11",
    );

    // 2. Train compact WorldVae (downsample=4, latent=4, base=8, groups=4) -> weights/best.folo & last.folo.
    let vae_done = cmd_ok(
        &["world", "vae", "train", "--data", s(&ds), "--out", s(&vae_run)],
        "--downsample 4 --latent-channels 4 --base-channels 8 --groups 4 --size 32 --epochs 1 --batch 8 --lr 3e-4 --device cpu --seed 3",
    );
    assert_eq!(vae_done["event"], "done");
    assert_eq!(vae_done["status"], "completed");
    assert_eq!(vae_done["arch"], "folo-world-vae-d4c4");
    assert_eq!(vae_done["downsample"], 4);
    assert_eq!(vae_done["latent_channels"], 4);
    assert_eq!(vae_done["base_channels"], 8);
    assert_eq!(vae_done["groups"], 4);
    assert_eq!(vae_done["epochs_completed"], 1);

    let vae_best = vae_run.join("weights").join("best.folo");
    let vae_last = vae_run.join("weights").join("last.folo");
    assert!(vae_best.is_file(), "missing VAE weights/best.folo");
    assert!(vae_last.is_file(), "missing VAE weights/last.folo");
    assert_eq!(vs(&vae_done["weights"]["best_path"]), s(&vae_best).replace('\\', "/"));

    // 3. Inspect VAE weights.
    let vae_insp = cmd_ok(&["world", "vae", "inspect", s(&vae_best)], "");
    assert_eq!(vae_insp["task"], "world-vae");
    assert_eq!(vae_insp["arch"], "folo-world-vae-d4c4");
    assert_eq!(vae_insp["downsample"], 4);
    assert_eq!(vae_insp["latent_channels"], 4);
    assert_eq!(vae_insp["base_channels"], 8);
    assert_eq!(vae_insp["precision"], "f32");
    assert!(vae_insp["latent_scale"].as_f64().unwrap() > 0.0);
    assert!(vae_insp["params"].as_u64().unwrap() > 0);

    // 4. Export VAE weights to f16 and f32 and inspect both.
    let vae_f16 = dir.join("vae-f16.folo");
    let exp16 =
        cmd_ok(&["world", "vae", "export", "--model", s(&vae_best), "--out", s(&vae_f16)], "--dtype f16");
    assert_eq!(exp16["format"], "folo-f16");
    assert_eq!(exp16["dtype"], "f16");
    assert!(vae_f16.is_file());
    let insp16 = cmd_ok(&["world", "vae", "inspect", s(&vae_f16)], "");
    assert_eq!(insp16["precision"], "f16");
    assert_eq!(insp16["downsample"], 4);

    let vae_f32 = dir.join("vae-f32.folo");
    let exp32 =
        cmd_ok(&["world", "vae", "export", "--model", s(&vae_f16), "--out", s(&vae_f32)], "--dtype f32");
    assert_eq!(exp32["format"], "folo-f32");
    assert_eq!(exp32["dtype"], "f32");
    let insp32 = cmd_ok(&["world", "vae", "inspect", s(&vae_f32)], "");
    assert_eq!(insp32["precision"], "f32");

    // Refusing overwrite on existing VAE export target, rejecting `--out == --model`, and non-VAE weights.
    cmd_err(
        &["world", "vae", "export", "--model", s(&vae_best), "--out", s(&vae_best)],
        "--dtype f16",
        2,
        "usage",
    );
    cmd_err(
        &["world", "vae", "export", "--model", s(&vae_best), "--out", s(&vae_f16)],
        "--dtype f16",
        1,
        "output_exists",
    );
    let det_model = dir.join("detect.folo");
    save_tiny_model(&det_model, &["circle"], Some(64), 0);
    cmd_err(&["world", "vae", "inspect", s(&det_model)], "", 1, "invalid_weights");
    cmd_err(
        &["world", "vae", "train", "--data", s(&ds)],
        "--downsample 6 --size 32 --device cpu",
        2,
        "invalid_config",
    );

    // 5. Train latent-space FlowWorldModel with recurrent memory (4ch) and truncated BPTT (2 steps).
    let train_done = cmd_ok(
        &["world", "train", "--data", s(&ds), "--vae", s(&vae_best), "--out", s(&world_run)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --memory-channels 4 --bptt-steps 2 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --denoise-steps 2 --device cpu --seed 7",
    );
    assert_eq!(train_done["event"], "done");
    assert_eq!(train_done["status"], "completed");
    assert_eq!(train_done["latent_space"], true);
    assert_eq!(train_done["latent_channels"], 4);
    assert_eq!(train_done["memory_channels"], 4);
    assert_eq!(train_done["bptt_steps"], 2);
    assert_eq!(train_done["epochs_completed"], 1);

    let world_best = world_run.join("weights").join("best.folo");
    let world_last = world_run.join("weights").join("last.folo");
    assert!(world_best.is_file(), "missing latent world weights/best.folo");
    assert!(world_last.is_file(), "missing latent world weights/last.folo");

    // Inspect reports latent_space, latent_channels, and memory_channels.
    let w_insp = cmd_ok(&["world", "inspect", s(&world_best)], "");
    assert_eq!(w_insp["latent_space"], true);
    assert_eq!(w_insp["latent_channels"], 4);
    assert_eq!(w_insp["memory_channels"], 4);

    // Resuming latent checkpoint without `--vae` fails with `invalid_config`; with `--vae` succeeds.
    cmd_err(
        &["world", "train", "--data", s(&ds), "--resume", s(&world_last), "--out", s(&world_run)],
        "--epochs 2 --device cpu",
        2,
        "invalid_config",
    );
    let resumed = cmd_ok(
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
    );
    assert_eq!(resumed["epochs_completed"], 2);

    // 6. Eval latent model: omitting `--vae` fails cleanly; passing `--vae` succeeds.
    let ev_err = cmd_err(
        &["world", "eval", "--model", s(&world_best), "--data", s(&ds)],
        "--split val --horizon 2 --episodes 1 --denoise-steps 2 --device cpu",
        2,
        "invalid_config",
    );
    assert!(vs(&ev_err["message"]).contains("--vae"), "expected --vae hint in {ev_err}");

    let ev_ok = cmd_ok(
        &["world", "eval", "--model", s(&world_best), "--vae", s(&vae_best), "--data", s(&ds)],
        "--split val --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42",
    );
    assert_eq!(ev_ok["latent_space"], true);
    assert_eq!(ev_ok["source"], "dataset");
    assert_eq!(ev_ok["episodes"], 1);
    assert_eq!(varr(&ev_ok["report"]["rollout"]).len(), 2);

    // 7. Rollout latent model: omitting `--vae` fails cleanly; passing `--vae` succeeds and writes filmstrip.
    let r_err = cmd_err(
        &["world", "rollout", "--model", s(&world_best)],
        "--env arena --actions up,right --denoise-steps 2 --device cpu",
        2,
        "invalid_config",
    );
    assert!(vs(&r_err["message"]).contains("--vae"), "expected --vae hint in {r_err}");

    let strip = dir.join("latent_strip.png");
    let (rc, rlines, rerr) = cmd_json(
        &["world", "rollout", "--model", s(&world_best), "--vae", s(&vae_best), "--out", s(&strip)],
        "--env arena --actions up,right --denoise-steps 2 --device cpu --seed 1",
    );
    assert_eq!(rc, 0, "latent rollout failed: {rerr}");
    let step_events: Vec<&Value> = rlines.iter().filter(|v| v["event"] == "step").collect();
    assert_eq!(step_events.len(), 2);
    let rdone = rlines.last().unwrap();
    assert_eq!(rdone["event"], "done");
    assert_eq!(rdone["latent_space"], true);
    assert_eq!(rdone["steps"], 2);
    assert_eq!(rdone["filmstrip_size"], serde_json::json!([64, 64]));
    let img = image::open(&strip).expect("valid latent filmstrip PNG");
    assert_eq!((img.width(), img.height()), (64, 64));
}

#[test]
fn world_train_cache_ram_flip_augment_and_overrides() {
    let dir = TestDir::new("cli-world-ux-cache-flip");
    let ds = dir.join("arena_ds");
    let run_dir = dir.join("run");

    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 3 --steps 6 --size 32 --format packed --policy random --val-fraction 0.0 --seed 5",
    );

    let done = cmd_ok(
        &["world", "train", "--data", s(&ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --cache ram --flip-augment --self-forcing 0.1 --terminal-oversample 2 --denoise-steps 1 --device cpu --seed 9",
    );
    assert_eq!(done["event"], "done");
    assert_eq!(done["status"], "completed");
    assert_eq!(done["cache_ram"], true);
    assert_eq!(done["flip_augment"], true);
    assert!((done["self_forcing_prob"].as_f64().unwrap() - 0.1).abs() < 1e-6);
    assert_eq!(done["terminal_oversample"], 2);

    // Dataset with asymmetric action names cannot infer horizontal flip map -> `invalid_config` (exit 2).
    let raw_ep = dir.join("raw_asymmetric");
    let frames_dir = raw_ep.join("frames");
    for i in 0..5 {
        write_rgb(&frames_dir.join(format!("{i:04}.png")), 32, 32, [20 * i as u8, 40, 80]);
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

    // 1. `folo world import` from two loose episode directories with PNG frames + CSV action log.
    let raw_root = dir.join("raw_recordings");
    for ep in 0..4 {
        let ep_dir = raw_root.join(format!("ep_{ep:02}"));
        let fdir = ep_dir.join("frames");
        for f in 0..5 {
            write_rgb(&fdir.join(format!("frame_{f:04}.png")), 32, 32, [(ep * 40 + f * 10) as u8, 120, 200]);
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
    assert_eq!(imp["event"], "done");
    assert_eq!(imp["storage"], "frames");
    assert_eq!(imp["episodes"]["total"], 4);
    assert_eq!(imp["episodes"]["train"], 3);
    assert_eq!(imp["episodes"]["val"], 1);
    assert_eq!(imp["frames"]["total"], 20);
    assert_eq!(imp["transitions"]["total"], 16);
    assert!(imp["inferred_flip_action_map"].is_object());

    let imp_chk = cmd_ok(&["world", "check", s(&imported_frames)], "");
    assert_eq!(imp_chk["ok"], true);
    assert_eq!(imp_chk["counts"]["error"], 0);

    // 2. `folo world pack` converts the loose `frames` dataset into `.fep` binary shards (raw & jpeg).
    let packed_raw = dir.join("packed_raw_ds");
    let pk =
        cmd_ok(&["world", "pack", "--data", s(&imported_frames), "--out", s(&packed_raw)], "--codec raw");
    assert_eq!(pk["event"], "done");
    assert_eq!(pk["storage"], "packed");
    assert_eq!(pk["codec"], "raw_rgb24");
    assert_eq!(pk["shards"]["train"], 1);
    assert_eq!(pk["shards"]["val"], 1);

    let pk_chk = cmd_ok(&["world", "check", s(&packed_raw)], "");
    assert_eq!(pk_chk["ok"], true);
    assert_eq!(pk_chk["episodes_checked"], 4);

    let packed_jpg = dir.join("packed_jpg_ds");
    let pk_j = cmd_ok(
        &["world", "pack", "--data", s(&imported_frames), "--out", s(&packed_jpg)],
        "--codec jpeg --jpeg-quality 85",
    );
    assert_eq!(pk_j["codec"], "jpeg");

    // 3. `folo world split` re-splits into train / val / test deterministically.
    let resplit = dir.join("resplit_ds");
    let sp = cmd_ok(
        &["world", "split", "--data", s(&packed_raw), "--out", s(&resplit)],
        "--val-fraction 0.25 --test-fraction 0.25 --seed 13",
    );
    assert_eq!(sp["event"], "done");
    assert_eq!(sp["episodes"]["total"], 4);
    assert_eq!(sp["episodes"]["train"], 2);
    assert_eq!(sp["episodes"]["val"], 1);
    assert_eq!(sp["episodes"]["test"], 1);

    let sp_st = cmd_ok(&["world", "stats", s(&resplit)], "");
    assert_eq!(sp_st["splits"]["train"], 2);
    assert_eq!(sp_st["splits"]["val"], 1);
    assert_eq!(sp_st["splits"]["test"], 1);
    let sp_chk = cmd_ok(&["world", "check", s(&resplit)], "");
    assert_eq!(sp_chk["ok"], true);

    // 4. Error paths: non-empty output dir, invalid fractions, video without `--log`.
    cmd_err(
        &["world", "pack", "--data", s(&imported_frames), "--out", s(&packed_raw)],
        "--codec raw",
        1,
        "output_exists",
    );
    cmd_err(
        &["world", "split", "--data", s(&packed_raw), "--out", s(&dir.join("bad_split"))],
        "--val-fraction 0.7 --test-fraction 0.5",
        2,
        "invalid_config",
    );
    let fake_video = dir.join("clip.mp4");
    std::fs::write(&fake_video, b"not a real mp4").unwrap();
    cmd_err(
        &["world", "import", "--src", s(&fake_video), "--out", s(&dir.join("vid_out"))],
        "--mode video",
        2,
        "usage",
    );
}

#[test]
fn world_pixel_vae_mismatch_and_resume_flag_checks() {
    let dir = TestDir::new("cli-world-ux-resume-checks");
    let ds = dir.join("arena_ds");
    let run_dir = dir.join("pixel_run");

    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 3 --steps 6 --size 32 --format packed --policy random --val-fraction 0.0 --seed 17",
    );

    // Invalid `--memory-channels 12` for `folo-world-n` (groups=8) fails before creating `--out`.
    let bad_out = dir.join("should_not_exist");
    cmd_err(
        &["world", "train", "--data", s(&ds), "--out", s(&bad_out)],
        "--scale folo-world-n --epochs 1 --batch 2 --size 32 --context 2 --memory-channels 12 --no-val --device cpu",
        2,
        "invalid_config",
    );
    assert!(!bad_out.exists(), "invalid config must not create --out directory");

    // Train a minimal 1-epoch pixel-space model (memory_channels=0, bptt_steps=1, flip_augment=false).
    let done = cmd_ok(
        &["world", "train", "--data", s(&ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu --seed 19",
    );
    assert_eq!(done["latent_space"], false);
    assert_eq!(done["cache_ram"], false);

    let best = run_dir.join("weights").join("best.folo");
    let last = run_dir.join("weights").join("last.folo");
    assert!(best.is_file() && last.is_file());

    // Passing `--vae` with a pixel-space model is rejected on `eval`, `rollout`, and `train --resume`.
    let dummy_vae = dir.join("unused_vae.folo");
    std::fs::write(&dummy_vae, b"not-opened-for-pixel-model").unwrap();
    cmd_err(
        &["world", "eval", "--model", s(&best), "--vae", s(&dummy_vae)],
        "--env arena --horizon 2 --episodes 1 --denoise-steps 1 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["world", "rollout", "--model", s(&best), "--vae", s(&dummy_vae)],
        "--env arena --actions up --denoise-steps 1 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["world", "train", "--data", s(&ds), "--resume", s(&last), "--vae", s(&dummy_vae)],
        "--epochs 2 --no-val --device cpu",
        2,
        "invalid_config",
    );

    // Resuming rejects changed `--memory-channels`, `--bptt-steps`, and `--flip-augment`...
    for bad_flags in [
        "--epochs 2 --no-val --memory-channels 4 --device cpu",
        "--epochs 2 --no-val --bptt-steps 2 --device cpu",
        "--epochs 2 --no-val --flip-augment --device cpu",
    ] {
        cmd_err(
            &["world", "train", "--data", s(&ds), "--resume", s(&last), "--out", s(&run_dir)],
            bad_flags,
            2,
            "invalid_config",
        );
    }

    // ...while allowing runtime-only `--cache ram`.
    let resumed = cmd_ok(
        &["world", "train", "--data", s(&ds), "--resume", s(&last), "--out", s(&run_dir)],
        "--epochs 2 --no-val --cache ram --device cpu",
    );
    assert_eq!(resumed["epochs_completed"], 2);
    assert_eq!(resumed["cache_ram"], true);
}

#[test]
fn world_import_grouped_csv_cwd_isolation_and_validation() {
    let dir = TestDir::new("cli-world-ux-import-edge");

    // 1. `--mode auto --log <file>` on a grouped flat CSV with `episode_id` routes to `episodes`.
    let grouped_src = dir.join("grouped_flat");
    for ep in ["ep_a", "ep_b"] {
        for f in 0..3 {
            write_rgb(&grouped_src.join("frames").join(format!("{ep}_{f:02}.png")), 32, 32, [60, 90, 140]);
        }
    }
    std::fs::write(
        grouped_src.join("grouped.csv"),
        concat!(
            "episode_id,frame,action\n",
            "ep_a,ep_a_00.png,left\n",
            "ep_a,ep_a_01.png,right\n",
            "ep_a,ep_a_02.png,noop\n",
            "ep_b,ep_b_00.png,right\n",
            "ep_b,ep_b_01.png,left\n",
            "ep_b,ep_b_02.png,noop\n",
        ),
    )
    .unwrap();

    let grouped_out = dir.join("grouped_ds");
    let imp = cmd_ok(
        &["world", "import", "--src", s(&grouped_src), "--out", s(&grouped_out), "--log", "grouped.csv"],
        "--mode auto --val-fraction 0.0 --format packed --codec raw",
    );
    assert_eq!(imp["event"], "done");
    assert_eq!(imp["mode"], "episodes");
    assert_eq!(imp["episodes"]["total"], 2);
    assert_eq!(imp["frames"]["total"], 6);
    assert_eq!(imp["transitions"]["total"], 4);
    let chk = cmd_ok(&["world", "check", s(&grouped_out)], "");
    assert_eq!(chk["ok"], true);

    // 2. Unrelated file with the same name in CWD must NOT hijack per-episode `--log custom.csv`.
    let poison_cwd = dir.join("poison_cwd");
    std::fs::create_dir_all(&poison_cwd).unwrap();
    std::fs::write(poison_cwd.join("custom.csv"), "not,valid,action,log\n@@@\n").unwrap();

    let rec_src = dir.join("rec_with_custom_log");
    let ep0 = rec_src.join("ep_00");
    for f in 0..3 {
        write_rgb(&ep0.join("frames").join(format!("{f:04}.png")), 32, 32, [30, 120, 40]);
    }
    std::fs::write(ep0.join("custom.csv"), "frame,action\n0,left\n1,right\n").unwrap();

    let rec_out = dir.join("rec_ds");
    let (rc, lines, stderr) = run_cmd_json(folo_cmd().current_dir(&poison_cwd).args([
        "world",
        "import",
        "--json",
        "--src",
        s(&rec_src),
        "--out",
        s(&rec_out),
        "--mode",
        "auto",
        "--log",
        "custom.csv",
        "--val-fraction",
        "0.0",
    ]));
    assert_eq!(rc, 0, "CWD poison hijacked --log: {stderr}");
    let rec_done = lines.last().unwrap();
    assert_eq!(rec_done["mode"], "frames");
    assert_eq!(rec_done["episodes"]["total"], 1);

    // 3. Reject `--chunk-overlap 0` without `--episode-len` (usage) and on non-video mode (invalid_config).
    cmd_err(
        &["world", "import", "--src", s(&rec_src), "--out", s(&dir.join("ov_usage"))],
        "--mode frames --chunk-overlap 0",
        2,
        "usage",
    );
    cmd_err(
        &["world", "import", "--src", s(&rec_src), "--out", s(&dir.join("ov_nonvid"))],
        "--mode frames --episode-len 4 --chunk-overlap 0",
        2,
        "invalid_config",
    );

    // 4. Upfront file/dir checks and import-specific `path_not_found` error mapping.
    cmd_err(
        &["world", "import", "--src", s(&rec_src), "--out", s(&dir.join("vid_on_dir"))],
        "--mode video",
        2,
        "invalid_config",
    );
    let fake_file = dir.join("not_a_dir.mp4");
    std::fs::write(&fake_file, b"bytes").unwrap();
    cmd_err(
        &["world", "import", "--src", s(&fake_file), "--out", s(&dir.join("frames_on_file"))],
        "--mode frames",
        2,
        "invalid_config",
    );

    let broken_ep_dir = dir.join("broken_episodes");
    std::fs::create_dir_all(&broken_ep_dir).unwrap();
    std::fs::write(
        broken_ep_dir.join("episodes.jsonl"),
        r#"{"episode_id":"ep0","frames":["missing_0.png","missing_1.png"],"actions":[0]}"#,
    )
    .unwrap();
    let nf = cmd_err(
        &["world", "import", "--src", s(&broken_ep_dir), "--out", s(&dir.join("broken_out"))],
        "--mode episodes",
        3,
        "path_not_found",
    );
    let hint = vs(&nf["hint"]);
    assert!(!hint.contains("world.yaml"), "import error should not suggest world.yaml: {nf}");
}

#[test]
fn world_vae_train_progress_events_calibrated_scale_and_cache_ram() {
    let dir = TestDir::new("cli-world-vae-scale-progress-cache");
    let ds = dir.join("arena_ds");
    let run_json = dir.join("vae_json");
    let run_human = dir.join("vae_human");

    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 4 --steps 4 --size 32 --format packed --policy random --val-fraction 0.25 --seed 19",
    );

    // 1. `--json` emits one `epoch` NDJSON event per epoch before `done`, reports calibrated `latent_scale`
    //    matching `weights/best.folo`, and accepts `--cache ram`.
    let (rc, lines, stderr) = cmd_json(
        &["world", "vae", "train", "--data", s(&ds), "--out", s(&run_json)],
        "--downsample 4 --latent-channels 4 --base-channels 8 --groups 4 --size 32 --epochs 2 --batch 8 --lr 1e-3 --cache ram --device cpu --seed 5",
    );
    assert_eq!(rc, 0, "world vae train --cache ram failed: {stderr}");

    let epoch_events: Vec<&Value> = lines.iter().filter(|v| v["event"] == "epoch").collect();
    assert_eq!(epoch_events.len(), 2, "expected 2 epoch events, got {lines:?}");
    for (idx, ev) in epoch_events.iter().enumerate() {
        assert_eq!(ev["epoch"], (idx + 1) as u64);
        assert_eq!(ev["epochs"], 2);
        assert!(ev["train_loss"].as_f64().is_some_and(f64::is_finite));
        assert!(ev["train_psnr"].as_f64().is_some_and(f64::is_finite));
        assert!(ev["val_psnr"].as_f64().is_some_and(f64::is_finite));
        assert!(ev["duration_s"].as_f64().is_some_and(|d| d.is_finite() && d >= 0.0));
    }

    let done = lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["cache_ram"], true);
    let done_scale = done["latent_scale"].as_f64().unwrap();
    assert!((0.05..=20.0).contains(&done_scale), "calibrated latent_scale out of range: {done_scale}");
    assert!((done_scale - 1.0).abs() > 1e-3, "expected calibrated latent_scale != 1.0, got {done_scale}");

    let best_path = run_json.join("weights").join("best.folo");
    let insp = cmd_ok(&["world", "vae", "inspect", s(&best_path)], "");
    let insp_scale = insp["latent_scale"].as_f64().unwrap();
    assert!(
        (insp_scale - done_scale).abs() < 1e-6,
        "done latent_scale ({done_scale}) != inspect best.folo ({insp_scale})"
    );

    // 2. Human output logs concise per-epoch progress lines and final latent_scale.
    let (hrc, hstdout, hstderr) = common::run_cmd(folo_cmd().args([
        "world",
        "vae",
        "train",
        "--data",
        s(&ds),
        "--out",
        s(&run_human),
        "--downsample",
        "4",
        "--latent-channels",
        "4",
        "--base-channels",
        "8",
        "--groups",
        "4",
        "--size",
        "32",
        "--epochs",
        "1",
        "--batch",
        "8",
        "--cache",
        "ram",
        "--device",
        "cpu",
        "--seed",
        "5",
    ]));
    assert_eq!(hrc, 0, "human vae train failed: {hstderr}");
    assert!(hstdout.contains("epoch 1/1"), "missing human epoch line in:\n{hstdout}");
    assert!(hstdout.contains("val_psnr="), "missing human val_psnr in:\n{hstdout}");
    assert!(hstdout.contains("latent_scale "), "missing human latent_scale in:\n{hstdout}");
}

#[test]
fn world_sota_flags_train_resume_eval_rollout_and_arcade_3d_envs() {
    let dir = TestDir::new("cli-world-sota-flags");

    // 1. Built-in 2D arcade (`pong`) and 3D game (`fps3d`) environments work in `world synth`.
    let pong_ds = dir.join("pong_ds");
    let pong_done = cmd_ok(
        &["world", "synth", "--env", "pong", "--out", s(&pong_ds)],
        "--episodes 4 --steps 8 --size 32 --format packed --policy random --val-fraction 0.25 --seed 3",
    );
    assert_eq!(pong_done["environment"], "pong");
    assert_eq!(pong_done["episodes"]["train"], 3);
    assert_eq!(pong_done["episodes"]["val"], 1);

    let fps_ds = dir.join("fps3d_ds");
    let fps_done = cmd_ok(
        &["world", "synth", "--env", "fps3d", "--out", s(&fps_ds)],
        "--episodes 2 --steps 4 --size 32 --format packed --policy random --val-fraction 0.0 --seed 5",
    );
    assert_eq!(fps_done["environment"], "fps3d");

    // Discrete-only arcade environments reject `--continuous` upfront without creating `--out`.
    let bad_cont_dir = dir.join("snake_cont_rejected");
    cmd_err(
        &["world", "synth", "--env", "snake", "--out", s(&bad_cont_dir)],
        "--episodes 2 --steps 4 --size 32 --continuous",
        2,
        "invalid_config",
    );
    assert!(!bad_cont_dir.exists(), "invalid --continuous must not create --out directory");

    // 2. Train with all SOTA training + ODE sampling flags enabled on CPU (with `--cfg 1.5` so `--cfg-rescale` is active during validation).
    let run_dir = dir.join("sota_run");
    let train_done = cmd_ok(
        &["world", "train", "--data", s(&pong_ds), "--out", s(&run_dir)],
        concat!(
            "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 ",
            "--self-forcing 0.25 --self-forcing-steps 2 --self-forcing-ramp-epochs 2 ",
            "--shortcut-weight 0.2 --shortcut-dt 0.5 --shortcut-fraction 0.5 ",
            "--context-noise 0.05 --context-noise-prob 0.3 ",
            "--schedule shifted:2.5 --cfg 1.5 --cfg-rescale 0.5 ",
            "--eval-every 1 --eval-episodes 1 --eval-horizon 2 --denoise-steps 2 --device cpu --seed 7"
        ),
    );
    assert_eq!(train_done["event"], "done");
    assert_eq!(train_done["epochs_completed"], 1);
    assert!((train_done["self_forcing_prob"].as_f64().unwrap() - 0.25).abs() < 1e-6);
    assert_eq!(train_done["self_forcing_steps"], 2);
    assert_eq!(train_done["self_forcing_ramp_epochs"], 2);
    assert!((train_done["shortcut_weight"].as_f64().unwrap() - 0.2).abs() < 1e-6);
    assert!((train_done["shortcut_dt"].as_f64().unwrap() - 0.5).abs() < 1e-6);
    assert!((train_done["shortcut_fraction"].as_f64().unwrap() - 0.5).abs() < 1e-6);
    assert!((train_done["context_noise_std"].as_f64().unwrap() - 0.05).abs() < 1e-6);
    assert!((train_done["context_noise_prob"].as_f64().unwrap() - 0.3).abs() < 1e-6);
    assert_eq!(train_done["schedule"], "shifted:2.5");
    assert!((train_done["cfg"].as_f64().unwrap() - 1.5).abs() < 1e-6);
    assert!((train_done["cfg_rescale"].as_f64().unwrap() - 0.5).abs() < 1e-6);

    let last_ckpt = run_dir.join("weights").join("last.folo");
    let best_wt = run_dir.join("weights").join("best.folo");
    assert!(last_ckpt.is_file() && best_wt.is_file());

    // 3. Resume WITHOUT repeating SOTA flags preserves saved values; runtime schedule/cfg/cfg-rescale overrides work.
    let resumed = cmd_ok(
        &["world", "train", "--data", s(&pong_ds), "--resume", s(&last_ckpt), "--out", s(&run_dir)],
        "--epochs 2 --no-val --device cpu",
    );
    assert_eq!(resumed["epochs_completed"], 2);
    assert_eq!(resumed["self_forcing_steps"], 2);
    assert_eq!(resumed["self_forcing_ramp_epochs"], 2);
    assert!((resumed["shortcut_weight"].as_f64().unwrap() - 0.2).abs() < 1e-6);
    assert!((resumed["shortcut_dt"].as_f64().unwrap() - 0.5).abs() < 1e-6);
    assert!((resumed["shortcut_fraction"].as_f64().unwrap() - 0.5).abs() < 1e-6);
    assert!((resumed["context_noise_std"].as_f64().unwrap() - 0.05).abs() < 1e-6);
    assert!((resumed["context_noise_prob"].as_f64().unwrap() - 0.3).abs() < 1e-6);
    assert_eq!(resumed["schedule"], "shifted:2.5");
    assert!((resumed["cfg"].as_f64().unwrap() - 1.5).abs() < 1e-6);
    assert!((resumed["cfg_rescale"].as_f64().unwrap() - 0.5).abs() < 1e-6);

    let resumed_sample_override = cmd_ok(
        &["world", "train", "--data", s(&pong_ds), "--resume", s(&last_ckpt), "--out", s(&run_dir)],
        "--epochs 3 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --schedule cosine --cfg 2.0 --cfg-rescale 0.75 --device cpu",
    );
    assert_eq!(resumed_sample_override["epochs_completed"], 3);
    assert_eq!(resumed_sample_override["schedule"], "cosine");
    assert!((resumed_sample_override["cfg"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert!((resumed_sample_override["cfg_rescale"].as_f64().unwrap() - 0.75).abs() < 1e-6);

    // 4. Resume rejects mutated trajectory SOTA flags (including via visible aliases).
    for bad_resume in [
        "--epochs 4 --no-val --self-forcing-steps 1 --device cpu",
        "--epochs 4 --no-val --self-forcing-warmup-epochs 5 --device cpu",
        "--epochs 4 --no-val --shortcut-weight 0.0 --device cpu",
        "--epochs 4 --no-val --shortcut-dt 0.25 --device cpu",
        "--epochs 4 --no-val --shortcut-fraction 0.25 --device cpu",
        "--epochs 4 --no-val --context-noise 0.1 --device cpu",
        "--epochs 4 --no-val --context-noise-prob 0.1 --device cpu",
    ] {
        cmd_err(
            &["world", "train", "--data", s(&pong_ds), "--resume", s(&last_ckpt), "--out", s(&run_dir)],
            bad_resume,
            2,
            "invalid_config",
        );
    }

    // 5. `folo world eval` with `--eval-batch-size`, `--schedule`, `--cfg-rescale` on dataset and arcade `--env pong`.
    let ev_ds = cmd_ok(
        &["world", "eval", "--model", s(&best_wt), "--data", s(&pong_ds)],
        "--split val --horizon 2 --episodes 2 --eval-batch-size 2 --denoise-steps 2 --schedule cosine --cfg 1.5 --cfg-rescale 0.5 --device cpu --seed 42",
    );
    assert_eq!(ev_ds["eval_batch_size"], 2);
    assert_eq!(ev_ds["schedule"], "cosine");
    assert!((ev_ds["cfg_rescale"].as_f64().unwrap() - 0.5).abs() < 1e-6);

    let ev_pong = cmd_ok(
        &["world", "eval", "--model", s(&best_wt)],
        "--env pong --horizon 2 --episodes 2 --eval-batch-size 2 --denoise-steps 2 --schedule shifted:2.0 --cfg 1.5 --cfg-rescale 0.4 --device cpu --seed 42",
    );
    assert_eq!(ev_pong["source"], "env");
    assert_eq!(ev_pong["env"], "pong");
    assert_eq!(ev_pong["eval_batch_size"], 2);
    assert_eq!(ev_pong["schedule"], "shifted:2");
    assert!((ev_pong["cfg_rescale"].as_f64().unwrap() - 0.4).abs() < 1e-6);

    // 6. `folo world rollout` with `--schedule` and `--cfg-rescale` on arcade `--env pong`.
    let roll = cmd_ok(
        &["world", "rollout", "--model", s(&best_wt)],
        "--env pong --steps 2 --denoise-steps 2 --schedule cosine --cfg 1.5 --cfg-rescale 0.6 --device cpu --seed 1",
    );
    assert_eq!(roll["event"], "done");
    assert_eq!(roll["env"], "pong");
    assert_eq!(roll["schedule"], "cosine");
    assert!((roll["cfg_rescale"].as_f64().unwrap() - 0.6).abs() < 1e-6);

    // 7. Invalid bounds & non-benchmark env rejection.
    cmd_err(
        &["world", "train", "--data", s(&pong_ds)],
        "--scale tiny --context 2 --self-forcing-steps 3 --no-val --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["world", "eval", "--model", s(&best_wt), "--env", "pong"],
        "--eval-batch-size 0 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["world", "eval", "--model", s(&best_wt), "--env", "pong"],
        "--schedule shifted:0 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["world", "rollout", "--model", s(&best_wt), "--env", "pong"],
        "--cfg-rescale 1.5 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(&["world", "bench", "--model", s(&best_wt)], "--envs pong --device cpu", 2, "invalid_config");
}
