mod common;

use common::world::{assert_world_clean as assert_clean, cont, disc, synth_frame, write_frames};
use common::{assert_err_contains, save_img, write};
use folo_data::world::{
    ActionLogMapping, EnvConfig, EpisodeTransitions, FlipActionMap, FrameCodec, LoadedWorldDataset,
    ResizeMode, SequenceAugmentConfig, TimestampAlignMode, TimestampUnit, VideoImportConfig, WorldDataset,
    WorldImportConfig, WorldImportReport, WorldStorage, chunk_episode_ranges, create_env,
    import_episodes_jsonl, import_frames_with_log, import_video_passive, import_video_with_log,
    infer_flip_action_map, open_world,
};
use folo_data::{DataError, ImageFormat};
use folo_test_support::TestDir;
use std::path::{Path, PathBuf};

fn log_episode(
    dir: PathBuf,
    (count, [w, h], seed): (usize, [u32; 2], u8),
    file: &str,
    body: &str,
) -> PathBuf {
    write_frames(&dir.join("frames"), count, w, h, seed);
    write(&dir.join(file), body);
    dir
}

fn cfg0() -> WorldImportConfig {
    WorldImportConfig { val_fraction: 0.0, ..Default::default() }
}

fn import_ok(src: &Path, out: &Path, cfg: &WorldImportConfig) -> (WorldImportReport, LoadedWorldDataset) {
    let rep = import_frames_with_log(src, out, cfg).unwrap();
    assert_clean(out);
    (rep, open_world(out).unwrap())
}

fn tr0(ds: &LoadedWorldDataset) -> EpisodeTransitions {
    ds.train.get_transitions(0).unwrap()
}

#[cfg(windows)]
fn create_ffmpeg_stub(tmp: &TestDir, pre_frames: &Path) -> PathBuf {
    let stub = tmp.join("fake_ffmpeg.cmd");
    write(
        &stub,
        format!(
            "@echo off\r\nsetlocal enabledelayedexpansion\r\nfor %%A in (%*) do (\r\n\
             if \"%%~A\"==\"-version\" (echo ffmpeg version stub & exit /b 0)\r\nset \"LAST=%%~A\"\r\n)\r\n\
             for %%I in (\"!LAST!\") do set \"OUTDIR=%%~dpI\"\r\ncopy /Y \"{}\\*.png\" \"!OUTDIR!\" >nul\r\n",
            pre_frames.display()
        ),
    );
    stub
}

#[cfg(not(windows))]
fn create_ffmpeg_stub(tmp: &TestDir, pre_frames: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let stub = tmp.join("fake_ffmpeg.sh");
    write(
        &stub,
        format!(
            "#!/bin/sh\nfor arg in \"$@\"; do\nif [ \"$arg\" = \"-version\" ]; then echo \"ffmpeg version stub\"; exit 0; fi\nlast=\"$arg\"\ndone\ncp \"{}\"/*.png \"$(dirname \"$last\")/\"\n",
            pre_frames.display()
        ),
    );
    let mut p = std::fs::metadata(&stub).unwrap().permissions();
    p.set_mode(0o755);
    std::fs::set_permissions(&stub, p).unwrap();
    stub
}

#[test]
fn csv_jsonl_continuous_resize_timestamp_and_multi_episode_import() {
    let tmp = TestDir::new("wi-core");
    let cfg0 = cfg0();

    // CSV discrete + inferred flip map + meta.json + loose JPEG + Letterbox.
    let s1 = log_episode(
        tmp.join("ep1"),
        (5, [24, 16], 10),
        "actions.csv",
        "step,action,reward,done\n0,right,0.5,running\n1,left,1.0,0\n2,stay,-0.25,false\n3,left,2.0,terminated\n",
    );
    write(&s1.join("meta.json"), r#"{"source":"unit"}"#);
    let (r1, ds1) = import_ok(
        &s1,
        &tmp.join("o1"),
        &WorldImportConfig {
            storage: WorldStorage::Frames,
            codec: FrameCodec::Jpeg,
            target_size: Some([16, 16]),
            resize_mode: ResizeMode::Letterbox,
            ..cfg0.clone()
        },
    );
    assert_eq!(r1.manifest.action_space, disc(&["left", "right", "stay"]));
    assert_eq!(r1.inferred_flip_action_map, Some(FlipActionMap::Discrete { perm: vec![1, 0, 2] }));
    assert_eq!(tr0(&ds1).actions_discrete, vec![1, 0, 2, 0]);
    assert_eq!(ds1.train.get_meta_json(0).unwrap().as_deref(), Some(r#"{"source":"unit"}"#));

    // JSONL continuous + CenterCrop + CSV timestamp alignment (Nearest vs Previous).
    let s2 = log_episode(
        tmp.join("ep2"),
        (4, [28, 20], 70),
        "steps.jsonl",
        "{\"action\":[-0.75,0.25],\"reward\":0.1,\"done\":false}\n{\"action\":[0.0,0.8],\"reward\":0.2,\"done\":false}\n{\"action\":[0.5,-0.5],\"reward\":1.0,\"done\":\"truncated\"}\n",
    );
    let (_, ds2) = import_ok(
        &s2,
        &tmp.join("o2"),
        &WorldImportConfig {
            target_size: Some([16, 16]),
            resize_mode: ResizeMode::CenterCrop,
            ..cfg0.clone()
        },
    );
    assert_eq!(tr0(&ds2).actions_continuous, vec![-0.75, 0.25, 0.0, 0.8, 0.5, -0.5]);

    let s_ts = log_episode(
        tmp.join("ep_ts"),
        (5, [16, 16], 15),
        "actions.csv",
        "timestamp_ms,action\n0,left\n120,right\n310,stay\n",
    );
    let explicit = disc(&["left", "right", "stay"]);
    for (mode, tag, want) in [
        (TimestampAlignMode::Nearest, "near", vec![0, 1, 1, 2]),
        (TimestampAlignMode::Previous, "prev", vec![0, 0, 1, 1]),
    ] {
        let (_, ds) = import_ok(
            &s_ts,
            &tmp.join(tag),
            &WorldImportConfig {
                fps: 10.0,
                action_space: Some(explicit.clone()),
                mapping: ActionLogMapping {
                    timestamp_unit: TimestampUnit::Auto,
                    timestamp_align: mode,
                    ..Default::default()
                },
                ..cfg0.clone()
            },
        );
        assert_eq!(tr0(&ds).actions_discrete, want);
    }

    // Multi-episode split determinism + LeRobot grouped CSV + Gymnasium episodes.jsonl.
    let gym = tmp.join("gym");
    write_frames(&gym.join("frames/ep0"), 4, 20, 20, 11);
    write_frames(&gym.join("frames/ep1"), 4, 20, 20, 91);
    write(
        &gym.join("episodes.jsonl"),
        "{\"episode_id\":\"g0\",\"frames_dir\":\"frames/ep0\",\"actions\":[\"left\",\"right\",\"left\"],\"rewards\":[0,1,0],\"terminated\":[false,false,true],\"truncated\":[false,false,false]}\n{\"episode_id\":\"g1\",\"frames\":[\"frames/ep1/000000.png\",\"frames/ep1/000001.png\",\"frames/ep1/000002.png\",\"frames/ep1/000003.png\"],\"actions\":[\"right\",\"stay\",\"right\"],\"rewards\":[0.5,0.5,0.5],\"terminated\":[false,false,false],\"truncated\":[false,false,true]}\n",
    );
    let og = tmp.join("og");
    assert_eq!(import_episodes_jsonl(&gym, &og, &cfg0).unwrap().episodes, [2, 0, 0]);
    assert!(matches!(import_episodes_jsonl(&gym, &og, &cfg0).unwrap_err(), DataError::Io { .. }));

    let lr = tmp.join("lr");
    write_frames(&lr.join("frames"), 8, 16, 16, 5);
    write(
        &lr.join("meta/episodes.jsonl"),
        "{\"episode_index\":0,\"length\":4}\n{\"episode_index\":1,\"length\":4}\n",
    );
    write(
        &lr.join("actions.csv"),
        "episode_index,frame_path,steer_cmd,gas_cmd,rew,is_done\n0,frames/000000.png,-0.5,0.8,0.1,0\n0,frames/000001.png,0.0,0.9,0.2,0\n0,frames/000002.png,0.6,0.7,0.3,1\n0,frames/000003.png,0.0,0.0,0.0,1\n1,frames/000004.png,0.4,0.6,0.0,0\n1,frames/000005.png,-0.2,0.5,0.5,0\n1,frames/000006.png,-0.6,0.4,1.0,2\n1,frames/000007.png,0.0,0.0,0.0,2\n",
    );
    let rl = import_episodes_jsonl(
        &lr,
        &tmp.join("ol"),
        &WorldImportConfig {
            mapping: ActionLogMapping {
                action_columns: vec!["steer_cmd".into(), "gas_cmd".into()],
                reward_column: Some("rew".into()),
                done_column: Some("is_done".into()),
                ..Default::default()
            },
            ..cfg0
        },
    )
    .unwrap();
    assert_eq!(
        (rl.episodes, rl.transitions, rl.inferred_flip_action_map),
        ([2, 0, 0], [6, 0, 0], Some(FlipActionMap::ContinuousNegate { dims: vec![0] }))
    );
}

#[test]
fn video_import_flip_map_and_validation_regressions() {
    let tmp = TestDir::new("wi-vid");
    let cfg0 = cfg0();
    assert_eq!(chunk_episode_ranges(10, 4, 0).unwrap(), vec![(0, 4), (4, 8), (8, 10)]);
    assert_eq!(chunk_episode_ranges(10, 4, 1).unwrap(), vec![(0, 4), (3, 7), (6, 10)]);
    assert!(chunk_episode_ranges(1, 4, 0).is_err() && chunk_episode_ranges(10, 4, 3).is_err());

    let (vid, vlog, pre) = (tmp.join("rec.mp4"), tmp.join("vlog.csv"), tmp.join("pre"));
    write(&vid, b"stub");
    write(
        &vlog,
        "action,reward,done\nleft,0,0\nright,1,0\nstay,0.5,0\nleft,0,0\nright,1,0\nstay,0.5,0\nleft,0,0\nright,1,0\nleft,2,1\n",
    );
    write_frames(&pre, 10, 24, 18, 5);
    assert!(
        import_video_with_log(
            &vid,
            &vlog,
            &tmp.join("miss"),
            &VideoImportConfig { ffmpeg_bin: Some("nonexistent-ffmpeg-xyz".into()), ..Default::default() }
        )
        .is_err()
    );

    let mut config = VideoImportConfig {
        import: WorldImportConfig {
            fps: 10.0,
            target_size: Some([16, 16]),
            val_fraction: 0.34,
            seed: 7,
            ..Default::default()
        },
        ffmpeg_bin: Some(create_ffmpeg_stub(&tmp, &pre)),
        episode_len: Some(4),
        chunk_overlap: 0,
        episode_prefix: Some("rec".into()),
    };
    let (ov, ov_p) = (tmp.join("ov"), tmp.join("ov_p"));
    let logged = import_video_with_log(&vid, &vlog, &ov, &config).unwrap();
    config.episode_prefix = Some("passive".into());
    let passive = import_video_passive(&vid, &ov_p, &config).unwrap();
    assert_eq!((logged.episodes, passive.episodes), ([2, 1, 0], [2, 1, 0]));
    assert!(!ov.join(".folo-ffmpeg-frames").exists());
    assert_clean(&ov);
    assert_clean(&ov_p);
    let dp = open_world(&ov_p).unwrap();
    assert!(
        !dp.train.has_rewards() && dp.train.get_meta_json(0).unwrap().unwrap().contains("\"passive\":true")
    );

    // Flip map inference + validation regressions (mixed res, traversal, reordered continuous cols, NaN, case-colliding IDs).
    for (env_name, c, want) in [
        ("arena", false, FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3, 6, 5, 8, 7] }),
        ("drive", true, FlipActionMap::ContinuousNegate { dims: vec![0] }),
    ] {
        let sp = create_env(env_name, EnvConfig { continuous: Some(c), ..Default::default() })
            .unwrap()
            .action_space();
        let got = infer_flip_action_map(&sp).unwrap();
        assert_eq!(got, want);
        SequenceAugmentConfig { flip_lr: 0.5, flip_action_map: Some(got), ..Default::default() }
            .validate(&sp)
            .unwrap();
    }
    assert_eq!(infer_flip_action_map(&disc(&["noop", "left"])), None);
    assert_eq!(infer_flip_action_map(&cont(&["steer"], &[0.0], &[1.0])), None);

    let mx = tmp.join("mixed_res");
    for (i, w) in [(0, 16), (1, 24), (2, 16)] {
        save_img(&synth_frame(w, 16, i as u8 + 1), &mx.join(format!("frames/{i:06}.png")), ImageFormat::Png);
    }
    write(&mx.join("actions.csv"), "action\n0\n1\n");
    assert_err_contains(import_frames_with_log(&mx, &tmp.join("om_err"), &cfg0), "target_size");

    write_frames(&tmp.join("outside"), 2, 16, 16, 50);
    write(
        &tmp.join("tj/episodes.jsonl"),
        "{\"episode_id\":\"e0\",\"frames\":[\"../outside/000000.png\",\"../outside/000001.png\"],\"actions\":[0]}\n",
    );
    assert_err_contains(import_episodes_jsonl(&tmp.join("tj"), &tmp.join("otj"), &cfg0), "escapes");

    let sw = tmp.join("swap");
    log_episode(sw.join("ep_1"), (3, [16, 16], 10), "actions.csv", "steer,throttle\n-0.5,0.8\n0.5,0.4\n");
    log_episode(sw.join("ep_2"), (3, [16, 16], 60), "actions.csv", "throttle,steer\n0.9,-0.25\n0.2,0.5\n");
    let (_, dsw) = import_ok(&sw, &tmp.join("osw"), &cfg0);
    let i2 = (0..dsw.train.len()).find(|&i| dsw.train.episode_id(i) == "ep_2").unwrap();
    assert_eq!(dsw.train.get_transitions(i2).unwrap().actions_continuous, vec![-0.25, 0.9, 0.5, 0.2]);

    let d_nan = log_episode(tmp.join("nan"), (3, [16, 16], 10), "actions.csv", "action\nnan\n0.5\n");
    assert!(import_frames_with_log(&d_nan, &tmp.join("o_nan"), &cfg0).is_err());
    let d_cc = log_episode(
        tmp.join("cc"),
        (3, [16, 16], 5),
        "episodes.jsonl",
        "{\"id\":\"Ep1\",\"frames_dir\":\"frames\",\"actions\":[0,1]}\n{\"id\":\"ep1\",\"frames_dir\":\"frames\",\"actions\":[1,0]}\n",
    );
    assert_err_contains(import_episodes_jsonl(&d_cc, &tmp.join("o_cc"), &cfg0), "case-colliding");
}
