use folo_data::world::{
    ActionLogMapping, ActionSpace, DoneFlag, EnvConfig, FlipActionMap, FrameCodec, ResizeMode,
    SequenceAugmentConfig, TimestampAlignMode, TimestampUnit, VideoImportConfig, WorldCheckOptions,
    WorldDataset, WorldImportConfig, WorldStorage, check_world, chunk_episode_ranges, create_env,
    import_episodes_jsonl, import_frames_with_log, import_video_with_log, infer_flip_action_map, open_world,
};
use folo_data::{DataError, Image, ImageFormat, write_image};
use folo_test_support::TestDir;
use std::path::Path;

fn synthetic_frame(w: u32, h: u32, tag: u8) -> Image {
    let mut img = Image::new(w, h, [tag.wrapping_mul(19), tag.wrapping_mul(41), 255 - tag.wrapping_mul(13)]);
    img.fill_rect(3, 3, (w as i64 - 3).max(4), (h as i64 - 3).max(4), [tag, 120, 255 - tag]);
    img
}

fn write_frames(dir: &Path, count: usize, w: u32, h: u32, base_tag: u8) {
    std::fs::create_dir_all(dir).unwrap();
    for i in 0..count {
        let im = synthetic_frame(w, h, base_tag.wrapping_add((i as u8).wrapping_mul(7)));
        write_image(&im, &dir.join(format!("{i:06}.png")), ImageFormat::Png).unwrap();
    }
}

#[test]
fn csv_discrete_names_packed_fep_and_check() {
    let tmp = TestDir::new("world-import-csv-names");
    let src = tmp.join("ep_drive");
    write_frames(&src.join("frames"), 5, 24, 16, 10);
    std::fs::write(
        src.join("actions.csv"),
        "step,action,reward,done\n\
         0,right,0.5,running\n\
         1,left,1.0,0\n\
         2,stay,-0.25,false\n\
         3,left,2.0,terminated\n",
    )
    .unwrap();

    let out = tmp.join("out_packed");
    let cfg = WorldImportConfig {
        storage: WorldStorage::Packed,
        codec: FrameCodec::Png,
        fps: 10.0,
        val_fraction: 0.0,
        environment: Some("custom-csv".into()),
        ..Default::default()
    };
    let report = import_frames_with_log(&src, &out, &cfg).unwrap();
    assert_eq!(report.episodes, [1, 0, 0]);
    assert_eq!(report.frames, [5, 0, 0]);
    assert_eq!(report.transitions, [4, 0, 0]);
    assert_eq!(
        report.manifest.action_space,
        ActionSpace::Discrete { names: vec!["left".into(), "right".into(), "stay".into()] }
    );
    assert_eq!(report.inferred_flip_action_map, Some(FlipActionMap::Discrete { perm: vec![1, 0, 2] }));
    assert!(!out.join(folo_data::unfinished::MARKER).exists());

    let ds = open_world(&out).unwrap();
    assert_eq!(ds.split_sizes(), [1, 0, 0]);
    assert_eq!(ds.train.episode_len(0), 5);
    assert_eq!(ds.train.episode_resolution(0), [24, 16]);
    let tr = ds.train.get_transitions(0).unwrap();
    assert_eq!(tr.actions_discrete, vec![1, 0, 2, 0]);
    assert_eq!(tr.rewards, Some(vec![0.5, 1.0, -0.25, 2.0]));
    assert_eq!(
        tr.dones,
        Some(vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Running, DoneFlag::Terminated])
    );

    let chk = check_world(&out, &WorldCheckOptions::default()).unwrap();
    assert!(chk.is_clean(), "expected clean check, got issues: {:?}", chk.issues);
}

#[test]
fn csv_discrete_ints_loose_frames_resize_and_meta() {
    let tmp = TestDir::new("world-import-csv-loose");
    let src = tmp.join("ep_ints");
    write_frames(&src.join("frames"), 4, 32, 20, 40);
    std::fs::write(
        src.join("actions.csv"),
        "action,reward,done\n\
         0,0.0,0\n\
         2,1.5,false\n\
         1,-0.5,2\n",
    )
    .unwrap();
    std::fs::write(src.join("meta.json"), r#"{"source":"unit"}"#).unwrap();

    let out = tmp.join("out_loose");
    let cfg = WorldImportConfig {
        storage: WorldStorage::Frames,
        codec: FrameCodec::Jpeg,
        jpeg_quality: 92,
        fps: 20.0,
        target_size: Some([16, 16]),
        resize_mode: ResizeMode::Letterbox,
        val_fraction: 0.0,
        ..Default::default()
    };
    let report = import_frames_with_log(&src, &out, &cfg).unwrap();
    assert_eq!(report.manifest.storage, WorldStorage::Frames);
    assert_eq!(report.manifest.resolution, [16, 16]);
    assert_eq!(
        report.manifest.action_space,
        ActionSpace::Discrete { names: vec!["action_0".into(), "action_1".into(), "action_2".into()] }
    );

    let ds = open_world(&out).unwrap();
    assert_eq!(ds.train.episode_resolution(0), [16, 16]);
    let f0 = ds.train.get_frame(0, 0).unwrap();
    assert_eq!((f0.width, f0.height), (16, 16));
    let tr = ds.train.get_transitions(0).unwrap();
    assert_eq!(tr.actions_discrete, vec![0, 2, 1]);
    assert_eq!(tr.dones, Some(vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Truncated]));
    assert_eq!(ds.train.get_meta_json(0).unwrap().as_deref(), Some(r#"{"source":"unit"}"#));

    let chk = check_world(&out, &WorldCheckOptions::default()).unwrap();
    assert!(chk.is_clean(), "expected clean check, got issues: {:?}", chk.issues);
}

#[test]
fn jsonl_and_csv_continuous_vectors_with_resize() {
    let tmp = TestDir::new("world-import-cont");

    // 1. JSONL array actions + raw_rgb24 + CenterCrop resize.
    let src_jsonl = tmp.join("ep_jsonl");
    write_frames(&src_jsonl.join("frames"), 4, 28, 20, 70);
    std::fs::write(
        src_jsonl.join("steps.jsonl"),
        "{\"action\":[-0.75, 0.25],\"reward\":0.1,\"done\":\"running\"}\n\
         {\"action\":[0.0, 0.8],\"reward\":0.2,\"done\":false}\n\
         {\"action\":[0.5, -0.5],\"reward\":1.0,\"done\":\"truncated\"}\n",
    )
    .unwrap();

    let out_jsonl = tmp.join("out_jsonl");
    let cfg = WorldImportConfig {
        storage: WorldStorage::Packed,
        codec: FrameCodec::RawRgb24,
        target_size: Some([16, 16]),
        resize_mode: ResizeMode::CenterCrop,
        val_fraction: 0.0,
        ..Default::default()
    };
    let rep = import_frames_with_log(&src_jsonl, &out_jsonl, &cfg).unwrap();
    assert_eq!(
        rep.manifest.action_space,
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["action_0".into(), "action_1".into()],
            low: vec![-0.75, -0.5],
            high: vec![0.5, 0.8],
        }
    );
    let ds = open_world(&out_jsonl).unwrap();
    let tr = ds.train.get_transitions(0).unwrap();
    assert_eq!(tr.actions_continuous, vec![-0.75, 0.25, 0.0, 0.8, 0.5, -0.5]);
    assert_eq!(tr.dones, Some(vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Truncated]));
    let chk = check_world(&out_jsonl, &WorldCheckOptions::default()).unwrap();
    assert!(chk.is_clean(), "issues: {:?}", chk.issues);

    // 2. CSV multi-column continuous actions (`steer,throttle`).
    let src_csv = tmp.join("ep_csv_cont");
    write_frames(&src_csv.join("frames"), 4, 16, 16, 100);
    std::fs::write(
        src_csv.join("actions.csv"),
        "step,steer,throttle,reward,terminated,truncated\n\
         0,-0.8,1.0,0.0,false,false\n\
         1,0.2,0.5,0.5,false,false\n\
         2,0.8,0.0,1.0,true,false\n",
    )
    .unwrap();

    let out_csv = tmp.join("out_csv_cont");
    let rep_csv = import_frames_with_log(
        &src_csv,
        &out_csv,
        &WorldImportConfig { val_fraction: 0.0, ..Default::default() },
    )
    .unwrap();
    assert_eq!(
        rep_csv.manifest.action_space,
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["steer".into(), "throttle".into()],
            low: vec![-0.8, 0.0],
            high: vec![0.8, 1.0],
        }
    );
    assert_eq!(rep_csv.inferred_flip_action_map, Some(FlipActionMap::ContinuousNegate { dims: vec![0] }));
    let chk2 = check_world(&out_csv, &WorldCheckOptions::default()).unwrap();
    assert!(chk2.is_clean(), "issues: {:?}", chk2.issues);
}

#[test]
fn timestamp_alignment_nearest_and_previous() {
    let tmp = TestDir::new("world-import-ts");
    let src = tmp.join("ep_ts");
    // 5 frames at 10 fps => transition target timestamps: 0.0, 0.1, 0.2, 0.3 s (0, 100, 200, 300 ms).
    write_frames(&src.join("frames"), 5, 16, 16, 15);
    // Event-style log in milliseconds:
    //   t=0ms: left, t=120ms: right, t=310ms: stay
    std::fs::write(
        src.join("actions.csv"),
        "timestamp_ms,action\n\
         0,left\n\
         120,right\n\
         310,stay\n",
    )
    .unwrap();

    let explicit = ActionSpace::Discrete { names: vec!["left".into(), "right".into(), "stay".into()] };

    // Nearest:
    //   0ms -> 0ms (left=0)
    //   100ms -> 120ms (right=1)
    //   200ms -> 120ms (right=1, dist 80ms vs 110ms)
    //   300ms -> 310ms (stay=2)
    let out_near = tmp.join("out_near");
    import_frames_with_log(
        &src,
        &out_near,
        &WorldImportConfig {
            fps: 10.0,
            val_fraction: 0.0,
            action_space: Some(explicit.clone()),
            mapping: ActionLogMapping {
                timestamp_unit: TimestampUnit::Auto,
                timestamp_align: TimestampAlignMode::Nearest,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let ds_near = open_world(&out_near).unwrap();
    assert_eq!(ds_near.train.get_transitions(0).unwrap().actions_discrete, vec![0, 1, 1, 2]);

    // Previous (causal ZOH):
    //   0ms -> 0ms (left=0)
    //   100ms -> 0ms (left=0)
    //   200ms -> 120ms (right=1)
    //   300ms -> 120ms (right=1)
    let out_prev = tmp.join("out_prev");
    import_frames_with_log(
        &src,
        &out_prev,
        &WorldImportConfig {
            fps: 10.0,
            val_fraction: 0.0,
            action_space: Some(explicit),
            mapping: ActionLogMapping {
                timestamp_unit: TimestampUnit::Auto,
                timestamp_align: TimestampAlignMode::Previous,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let ds_prev = open_world(&out_prev).unwrap();
    assert_eq!(ds_prev.train.get_transitions(0).unwrap().actions_discrete, vec![0, 0, 1, 1]);
}

#[test]
fn multi_episode_directory_split_determinism_and_unfinished_refusal() {
    let tmp = TestDir::new("world-import-multi");
    let root = tmp.join("episodes_src");
    // 5 episodes with distinct pixels and distinct subsets of discrete string actions.
    let ep_actions = [
        ["left", "right", "left"],
        ["right", "stay", "right"],
        ["stay", "left", "right"],
        ["left", "stay", "left"],
        ["right", "left", "stay"],
    ];
    for (idx, acts) in ep_actions.iter().enumerate() {
        let ep_dir = root.join(format!("ep_{}", idx + 1));
        write_frames(&ep_dir.join("frames"), 4, 16, 16, (idx as u8 + 1) * 30);
        let mut csv = String::from("action,reward,done\n");
        for (s, a) in acts.iter().enumerate() {
            let done = if s == acts.len() - 1 { 1 } else { 0 };
            csv.push_str(&format!("{a},{:.1},{done}\n", s as f32 * 0.5));
        }
        std::fs::write(ep_dir.join("actions.csv"), csv).unwrap();
    }

    let cfg = WorldImportConfig {
        storage: WorldStorage::Packed,
        codec: FrameCodec::Png,
        val_fraction: 0.2,
        seed: 42,
        ..Default::default()
    };
    let out_a = tmp.join("out_a");
    let out_b = tmp.join("out_b");
    let rep_a = import_frames_with_log(&root, &out_a, &cfg).unwrap();
    let rep_b = import_frames_with_log(&root, &out_b, &cfg).unwrap();
    assert_eq!(rep_a.episodes, [4, 1, 0]);
    assert_eq!(rep_b.episodes, [4, 1, 0]);

    let ds_a = open_world(&out_a).unwrap();
    let ds_b = open_world(&out_b).unwrap();
    let train_ids_a: Vec<&str> = (0..ds_a.train.len()).map(|i| ds_a.train.episode_id(i)).collect();
    let train_ids_b: Vec<&str> = (0..ds_b.train.len()).map(|i| ds_b.train.episode_id(i)).collect();
    assert_eq!(train_ids_a, train_ids_b);
    assert_eq!(ds_a.val.episode_id(0), ds_b.val.episode_id(0));

    let chk = check_world(&out_a, &WorldCheckOptions::default()).unwrap();
    assert!(chk.is_clean(), "issues: {:?}", chk.issues);

    // Refuses non-empty output directory via unfinished::claim.
    let err = import_frames_with_log(&root, &out_a, &cfg).unwrap_err();
    assert!(matches!(err, DataError::Io { .. }), "expected Io refusal on non-empty out_dir, got {err}");
}

#[test]
fn import_episodes_jsonl_inline_and_flat_lerobot_exports() {
    let tmp = TestDir::new("world-import-jsonl-exports");

    // 1. Inline episodes.jsonl with frames + actions + terminated/truncated (Gymnasium style).
    let gym_dir = tmp.join("gym_export");
    write_frames(&gym_dir.join("frames/ep0"), 4, 20, 20, 11);
    write_frames(&gym_dir.join("frames/ep1"), 4, 20, 20, 91);
    std::fs::write(
        gym_dir.join("episodes.jsonl"),
        concat!(
            "{\"episode_id\":\"gym_0\",\"frames_dir\":\"frames/ep0\",",
            "\"actions\":[\"left\",\"right\",\"left\"],\"rewards\":[0.0,1.0,0.0],",
            "\"terminated\":[false,false,true],\"truncated\":[false,false,false]}\n",
            "{\"episode_id\":\"gym_1\",\"frames\":[\"frames/ep1/000000.png\",\"frames/ep1/000001.png\",",
            "\"frames/ep1/000002.png\",\"frames/ep1/000003.png\"],",
            "\"actions\":[\"right\",\"stay\",\"right\"],\"rewards\":[0.5,0.5,0.5],",
            "\"terminated\":[false,false,false],\"truncated\":[false,false,true]}\n"
        ),
    )
    .unwrap();

    let out_gym = tmp.join("out_gym");
    let rep_gym = import_episodes_jsonl(
        &gym_dir,
        &out_gym,
        &WorldImportConfig { val_fraction: 0.0, ..Default::default() },
    )
    .unwrap();
    assert_eq!(rep_gym.episodes, [2, 0, 0]);
    assert_eq!(
        rep_gym.manifest.action_space,
        ActionSpace::Discrete { names: vec!["left".into(), "right".into(), "stay".into()] }
    );
    let ds_gym = open_world(&out_gym).unwrap();
    let idx_gym_0 = (0..ds_gym.train.len()).find(|&i| ds_gym.train.episode_id(i) == "gym_0").unwrap();
    let idx_gym_1 = (0..ds_gym.train.len()).find(|&i| ds_gym.train.episode_id(i) == "gym_1").unwrap();
    assert_eq!(
        ds_gym.train.get_transitions(idx_gym_0).unwrap().dones,
        Some(vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Terminated])
    );
    assert_eq!(
        ds_gym.train.get_transitions(idx_gym_1).unwrap().dones,
        Some(vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Truncated])
    );
    let chk_gym = check_world(&out_gym, &WorldCheckOptions::default()).unwrap();
    assert!(chk_gym.is_clean(), "issues: {:?}", chk_gym.issues);

    // 2. Flat LeRobot-style export: meta/episodes.jsonl + frames/ + actions.csv grouped by episode_index
    // with custom column mapping.
    let lr_dir = tmp.join("lerobot_export");
    write_frames(&lr_dir.join("frames"), 8, 16, 16, 5);
    std::fs::create_dir_all(lr_dir.join("meta")).unwrap();
    std::fs::write(
        lr_dir.join("meta/episodes.jsonl"),
        "{\"episode_index\":0,\"length\":4}\n{\"episode_index\":1,\"length\":4}\n",
    )
    .unwrap();
    std::fs::write(
        lr_dir.join("actions.csv"),
        "episode_index,frame_path,steer_cmd,gas_cmd,rew,is_done\n\
         0,frames/000000.png,-0.5,0.8,0.1,0\n\
         0,frames/000001.png,0.0,0.9,0.2,0\n\
         0,frames/000002.png,0.6,0.7,0.3,1\n\
         0,frames/000003.png,0.0,0.0,0.0,1\n\
         1,frames/000004.png,0.4,0.6,0.0,0\n\
         1,frames/000005.png,-0.2,0.5,0.5,0\n\
         1,frames/000006.png,-0.6,0.4,1.0,2\n\
         1,frames/000007.png,0.0,0.0,0.0,2\n",
    )
    .unwrap();

    let out_lr = tmp.join("out_lerobot");
    let rep_lr = import_episodes_jsonl(
        &lr_dir,
        &out_lr,
        &WorldImportConfig {
            val_fraction: 0.0,
            mapping: ActionLogMapping {
                action_columns: vec!["steer_cmd".into(), "gas_cmd".into()],
                reward_column: Some("rew".into()),
                done_column: Some("is_done".into()),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_lr.episodes, [2, 0, 0]);
    assert_eq!(rep_lr.frames, [8, 0, 0]);
    assert_eq!(rep_lr.transitions, [6, 0, 0]);
    assert_eq!(
        rep_lr.manifest.action_space,
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["steer_cmd".into(), "gas_cmd".into()],
            low: vec![-0.6, 0.4],
            high: vec![0.6, 0.9],
        }
    );
    assert_eq!(rep_lr.inferred_flip_action_map, Some(FlipActionMap::ContinuousNegate { dims: vec![0] }));
    let chk_lr = check_world(&out_lr, &WorldCheckOptions::default()).unwrap();
    assert!(chk_lr.is_clean(), "issues: {:?}", chk_lr.issues);
}

#[test]
fn video_import_missing_ffmpeg_and_chunking_logic() {
    // 1. Chunking logic edge cases.
    assert_eq!(chunk_episode_ranges(10, 4, 0).unwrap(), vec![(0, 4), (4, 8), (8, 10)]);
    assert_eq!(chunk_episode_ranges(9, 4, 0).unwrap(), vec![(0, 4), (4, 8)]);
    assert_eq!(chunk_episode_ranges(10, 4, 1).unwrap(), vec![(0, 4), (3, 7), (6, 10)]);
    assert_eq!(chunk_episode_ranges(5, 10, 0).unwrap(), vec![(0, 5)]);
    assert!(chunk_episode_ranges(1, 4, 0).is_err());
    assert!(chunk_episode_ranges(10, 1, 0).is_err());
    assert!(chunk_episode_ranges(10, 4, 3).is_err());

    // 2. Clear actionable DataError when ffmpeg binary is missing.
    let tmp = TestDir::new("world-import-video-missing");
    let fake_video = tmp.join("recording.mp4");
    std::fs::write(&fake_video, b"not-a-real-mp4").unwrap();
    let log_path = tmp.join("actions.csv");
    std::fs::write(&log_path, "action\n0\n1\n0\n").unwrap();

    let out_missing = tmp.join("out_missing");
    let err = import_video_with_log(
        &fake_video,
        &log_path,
        &out_missing,
        &VideoImportConfig {
            ffmpeg_bin: Some("nonexistent-folo-ffmpeg-binary-xyz".into()),
            ..Default::default()
        },
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(matches!(err, DataError::Config(_)), "expected DataError::Config, got {err}");
    assert!(
        msg.contains("ffmpeg") && msg.contains("PATH"),
        "expected actionable missing-ffmpeg message, got: {msg}"
    );
    assert!(!out_missing.exists(), "missing ffmpeg must not create or poison out_dir");
}

#[test]
fn video_import_end_to_end_with_stub_ffmpeg_and_chunking() {
    let tmp = TestDir::new("world-import-video-stub");
    let pre_frames = tmp.join("pre_frames");
    write_frames(&pre_frames, 10, 24, 18, 5);

    let fake_video = tmp.join("session.mp4");
    std::fs::write(&fake_video, b"stub-video").unwrap();
    let log_path = tmp.join("actions.csv");
    // 9 transitions for 10 frames.
    std::fs::write(
        &log_path,
        "action,reward,done\n\
         left,0.0,0\n\
         right,1.0,0\n\
         stay,0.5,0\n\
         left,0.0,0\n\
         right,1.0,0\n\
         stay,0.5,0\n\
         left,0.0,0\n\
         right,1.0,0\n\
         left,2.0,1\n",
    )
    .unwrap();

    // Create a tiny cross-platform stub executable that copies pre-rendered frames into ffmpeg's output dir.
    let stub_bin = create_ffmpeg_stub(&tmp, &pre_frames);

    let out = tmp.join("out_video");
    let cfg = VideoImportConfig {
        import: WorldImportConfig {
            storage: WorldStorage::Packed,
            codec: FrameCodec::Png,
            fps: 10.0,
            target_size: Some([16, 16]),
            val_fraction: 0.34,
            seed: 7,
            ..Default::default()
        },
        ffmpeg_bin: Some(stub_bin),
        episode_len: Some(4),
        chunk_overlap: 0,
        episode_prefix: Some("rec".into()),
    };

    let rep = import_video_with_log(&fake_video, &log_path, &out, &cfg).unwrap();
    // 10 frames split into chunks of 4 => (0..4), (4..8), (8..10) => 3 episodes (2 train, 1 val).
    assert_eq!(rep.episodes, [2, 1, 0]);
    assert_eq!(rep.frames.iter().sum::<usize>(), 10);
    assert_eq!(rep.transitions.iter().sum::<usize>(), 7);
    assert!(!out.join(".folo-ffmpeg-frames").exists(), "scratch dir must be cleaned up");
    assert!(!out.join(folo_data::unfinished::MARKER).exists());

    let ds = open_world(&out).unwrap();
    assert_eq!(ds.split_sizes(), [2, 1, 0]);
    assert_eq!(ds.manifest.resolution, [16, 16]);
    let chk = check_world(&out, &WorldCheckOptions::default()).unwrap();
    assert!(chk.is_clean(), "issues: {:?}", chk.issues);
}

#[cfg(windows)]
fn create_ffmpeg_stub(tmp: &TestDir, pre_frames: &Path) -> std::path::PathBuf {
    let stub = tmp.join("fake_ffmpeg.cmd");
    // Handles `-version` probe and extracts frames to the parent dir of the final pattern arg.
    let script = format!(
        "@echo off\r\n\
         setlocal enabledelayedexpansion\r\n\
         for %%A in (%*) do (\r\n\
             if \"%%~A\"==\"-version\" (\r\n\
                 echo ffmpeg version stub\r\n\
                 exit /b 0\r\n\
             )\r\n\
             set \"LAST=%%~A\"\r\n\
         )\r\n\
         for %%I in (\"!LAST!\") do set \"OUTDIR=%%~dpI\"\r\n\
         copy /Y \"{}\\*.png\" \"!OUTDIR!\" >nul\r\n",
        pre_frames.display()
    );
    std::fs::write(&stub, script).unwrap();
    stub
}

#[cfg(not(windows))]
fn create_ffmpeg_stub(tmp: &TestDir, pre_frames: &Path) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let stub = tmp.join("fake_ffmpeg.sh");
    let script = format!(
        "#!/bin/sh\n\
         for arg in \"$@\"; do\n\
             if [ \"$arg\" = \"-version\" ]; then\n\
                 echo \"ffmpeg version stub\"\n\
                 exit 0\n\
             fi\n\
             last=\"$arg\"\n\
         done\n\
         outdir=$(dirname \"$last\")\n\
         cp \"{}\"/*.png \"$outdir/\"\n",
        pre_frames.display()
    );
    std::fs::write(&stub, script).unwrap();
    let mut perms = std::fs::metadata(&stub).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&stub, perms).unwrap();
    stub
}

#[test]
fn infer_flip_action_map_builtin_envs_and_custom_spaces() {
    // All 3 built-in environments in BOTH discrete and continuous modes.
    for env_name in ["arena", "breakout", "drive"] {
        for continuous in [false, true] {
            let env = create_env(env_name, EnvConfig { continuous: Some(continuous), ..Default::default() })
                .unwrap();
            let space = env.action_space();
            let map = infer_flip_action_map(&space)
                .unwrap_or_else(|| panic!("expected flip map for {env_name} (continuous={continuous})"));
            let aug =
                SequenceAugmentConfig { hsv: [0.0; 3], flip_lr: 0.5, flip_action_map: Some(map.clone()) };
            aug.validate(&space).unwrap();
            match (env_name, continuous) {
                ("arena", false) => {
                    assert_eq!(map, FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3, 6, 5, 8, 7] });
                }
                ("breakout", false) => {
                    assert_eq!(map, FlipActionMap::Discrete { perm: vec![0, 2, 1] });
                }
                ("drive", false) => {
                    assert_eq!(map, FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3] });
                }
                ("arena", true) | ("breakout", true) | ("drive", true) => {
                    assert_eq!(map, FlipActionMap::ContinuousNegate { dims: vec![0] });
                }
                _ => unreachable!(),
            }
        }
    }

    // Custom discrete action naming styles (case-insensitive, kebab, camelCase, concatenated).
    let custom_disc = ActionSpace::Discrete {
        names: vec![
            "NOOP".into(),
            "steer_left".into(),
            "STEER_RIGHT".into(),
            "turnLeft".into(),
            "turnRight".into(),
            "down-left".into(),
            "down-right".into(),
            "upleft".into(),
            "upright".into(),
        ],
    };
    assert_eq!(
        infer_flip_action_map(&custom_disc),
        Some(FlipActionMap::Discrete { perm: vec![0, 2, 1, 4, 3, 6, 5, 8, 7] })
    );

    // Unpaired or non-directional discrete spaces return None.
    assert_eq!(
        infer_flip_action_map(&ActionSpace::Discrete { names: vec!["noop".into(), "left".into()] }),
        None
    );
    assert_eq!(
        infer_flip_action_map(&ActionSpace::Discrete {
            names: vec!["noop".into(), "fire".into(), "jump".into()]
        }),
        None
    );

    // Custom continuous action names.
    let custom_cont = ActionSpace::Continuous {
        dim: 9,
        names: vec![
            "Steering".into(),
            "throttle".into(),
            "dx".into(),
            "vx".into(),
            "yaw".into(),
            "turn".into(),
            "pan".into(),
            "x".into(),
            "pitch".into(),
        ],
        low: vec![-1.0; 9],
        high: vec![1.0; 9],
    };
    assert_eq!(
        infer_flip_action_map(&custom_cont),
        Some(FlipActionMap::ContinuousNegate { dims: vec![0, 2, 3, 4, 5, 6, 7] })
    );

    // Continuous space with no horizontal dims returns None.
    let vertical_cont = ActionSpace::Continuous {
        dim: 2,
        names: vec!["throttle".into(), "pitch".into()],
        low: vec![0.0, -1.0],
        high: vec![1.0, 1.0],
    };
    assert_eq!(infer_flip_action_map(&vertical_cont), None);
}

#[test]
fn inline_steps_next_frame_and_validation_errors() {
    let tmp = TestDir::new("world-import-edge");

    // 1. episodes.jsonl with inline `steps` carrying `frame` + final `next_frame` + custom keys.
    let steps_dir = tmp.join("inline_steps");
    write_frames(&steps_dir.join("imgs"), 3, 20, 20, 22);
    let manifest_jsonl = steps_dir.join("episodes.jsonl");
    std::fs::write(
        &manifest_jsonl,
        concat!(
            "{\"id\":\"step_ep\",\"steps\":[",
            "{\"frame\":\"imgs/000000.png\",\"cmd\":[0.2,-0.1],\"reward\":1.0,\"done\":0},",
            "{\"frame\":\"imgs/000001.png\",\"next_frame\":\"imgs/000002.png\",\"cmd\":[-0.4,0.5],\"reward\":2.0,\"done\":1}",
            "]}\n"
        ),
    )
    .unwrap();

    let out_steps = tmp.join("out_steps");
    let rep = import_episodes_jsonl(
        &manifest_jsonl,
        &out_steps,
        &WorldImportConfig {
            val_fraction: 0.0,
            mapping: ActionLogMapping { action_columns: vec!["cmd".into()], ..Default::default() },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.episodes, [1, 0, 0]);
    assert_eq!(rep.frames, [3, 0, 0]);
    assert_eq!(rep.transitions, [2, 0, 0]);
    let chk = check_world(&out_steps, &WorldCheckOptions::default()).unwrap();
    assert!(chk.is_clean(), "issues: {:?}", chk.issues);

    // 2. Mixed frame resolutions without `target_size` fail cleanly, and succeed with `target_size`.
    let mixed = tmp.join("mixed_res");
    std::fs::create_dir_all(mixed.join("frames")).unwrap();
    write_image(&synthetic_frame(16, 16, 1), &mixed.join("frames/000000.png"), ImageFormat::Png).unwrap();
    write_image(&synthetic_frame(24, 16, 2), &mixed.join("frames/000001.png"), ImageFormat::Png).unwrap();
    write_image(&synthetic_frame(16, 16, 3), &mixed.join("frames/000002.png"), ImageFormat::Png).unwrap();
    std::fs::write(mixed.join("actions.csv"), "action\n0\n1\n").unwrap();

    let err = import_frames_with_log(
        &mixed,
        &tmp.join("out_mixed_err"),
        &WorldImportConfig { val_fraction: 0.0, ..Default::default() },
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("target_size"),
        "expected mixed-resolution hint mentioning target_size, got: {err}"
    );

    let ok_rep = import_frames_with_log(
        &mixed,
        &tmp.join("out_mixed_ok"),
        &WorldImportConfig { target_size: Some([16, 16]), val_fraction: 0.0, ..Default::default() },
    )
    .unwrap();
    assert_eq!(ok_rep.manifest.resolution, [16, 16]);
    let chk_ok = check_world(&tmp.join("out_mixed_ok"), &WorldCheckOptions::default()).unwrap();
    assert!(chk_ok.is_clean(), "issues: {:?}", chk_ok.issues);
}

#[test]
fn review_regressions_path_traversal_and_grouped_frame_bindings() {
    let tmp = TestDir::new("world-import-reg-paths");
    write_frames(&tmp.join("outside"), 2, 16, 16, 50);

    // 1. Path traversal via `../` in episodes.jsonl is rejected.
    let trav_dir = tmp.join("trav_jsonl");
    std::fs::create_dir_all(&trav_dir).unwrap();
    std::fs::write(
        trav_dir.join("episodes.jsonl"),
        "{\"episode_id\":\"e0\",\"frames\":[\"../outside/000000.png\",\"../outside/000001.png\"],\"actions\":[0]}\n",
    )
    .unwrap();
    let err = import_episodes_jsonl(
        &trav_dir,
        &tmp.join("out_trav_jsonl"),
        &WorldImportConfig { val_fraction: 0.0, ..Default::default() },
    )
    .unwrap_err();
    assert!(err.to_string().contains("escapes"), "expected traversal error, got: {err}");

    // 2. Path traversal via `episode_id` in grouped flat CSV is rejected.
    let trav_flat = tmp.join("trav_flat");
    std::fs::create_dir_all(&trav_flat).unwrap();
    std::fs::write(trav_flat.join("actions.csv"), "episode_id,action\n../outside,0\n../outside,1\n").unwrap();
    let err = import_episodes_jsonl(
        &trav_flat,
        &tmp.join("out_trav_flat"),
        &WorldImportConfig { val_fraction: 0.0, ..Default::default() },
    )
    .unwrap_err();
    assert!(err.to_string().contains("invalid episode id"), "expected invalid ep_key error, got: {err}");

    // 3. Grouped flat CSV with 1:1 `frame_path` + out-of-order non-uniform timestamps sorts pairs together
    //    without synthetic `t0 + k / fps` resampling.
    let bound = tmp.join("bound_ts");
    write_frames(&bound.join("frames"), 3, 16, 16, 20);
    std::fs::write(
        bound.join("actions.csv"),
        "episode_id,timestamp,frame_path,action\n\
         ep0,2.5,frames/000002.png,stay\n\
         ep0,0.0,frames/000000.png,left\n\
         ep0,1.0,frames/000001.png,right\n",
    )
    .unwrap();
    let out_bound = tmp.join("out_bound");
    import_episodes_jsonl(
        &bound,
        &out_bound,
        &WorldImportConfig {
            fps: 15.0,
            val_fraction: 0.0,
            action_space: Some(ActionSpace::Discrete {
                names: vec!["left".into(), "right".into(), "stay".into()],
            }),
            ..Default::default()
        },
    )
    .unwrap();
    let ds = open_world(&out_bound).unwrap();
    // Sorted timestamps: (0.0, left), (1.0, right), (2.5, stay) => transitions [left=0, right=1].
    assert_eq!(ds.train.get_transitions(0).unwrap().actions_discrete, vec![0, 1]);
}

#[test]
fn review_regressions_continuous_reorder_and_log_validation() {
    let tmp = TestDir::new("world-import-reg-cont");

    // 1. Multi-episode CSV with swapped continuous columns (`steer,throttle` vs `throttle,steer`).
    let swap_root = tmp.join("swapped_cols");
    write_frames(&swap_root.join("ep_1/frames"), 3, 16, 16, 10);
    std::fs::write(swap_root.join("ep_1/actions.csv"), "steer,throttle\n-0.5,0.8\n0.5,0.4\n").unwrap();
    write_frames(&swap_root.join("ep_2/frames"), 3, 16, 16, 60);
    std::fs::write(swap_root.join("ep_2/actions.csv"), "throttle,steer\n0.9,-0.25\n0.2,0.5\n").unwrap();

    let out_inferred = tmp.join("out_swap_inferred");
    let rep = import_frames_with_log(
        &swap_root,
        &out_inferred,
        &WorldImportConfig { val_fraction: 0.0, ..Default::default() },
    )
    .unwrap();
    assert_eq!(
        rep.manifest.action_space,
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["steer".into(), "throttle".into()],
            low: vec![-0.5, 0.2],
            high: vec![0.5, 0.9],
        }
    );
    let ds = open_world(&out_inferred).unwrap();
    let i2 = (0..ds.train.len()).find(|&i| ds.train.episode_id(i) == "ep_2").unwrap();
    assert_eq!(ds.train.get_transitions(i2).unwrap().actions_continuous, vec![-0.25, 0.9, 0.5, 0.2]);

    // Explicit ActionSpace order (`throttle, steer`) reorders both episodes into explicit order.
    let out_explicit = tmp.join("out_swap_explicit");
    import_frames_with_log(
        &swap_root,
        &out_explicit,
        &WorldImportConfig {
            val_fraction: 0.0,
            action_space: Some(ActionSpace::Continuous {
                dim: 2,
                names: vec!["throttle".into(), "steer".into()],
                low: vec![0.0, -1.0],
                high: vec![1.0, 1.0],
            }),
            ..Default::default()
        },
    )
    .unwrap();
    let ds_exp = open_world(&out_explicit).unwrap();
    let i1 = (0..ds_exp.train.len()).find(|&i| ds_exp.train.episode_id(i) == "ep_1").unwrap();
    assert_eq!(ds_exp.train.get_transitions(i1).unwrap().actions_continuous, vec![0.8, -0.5, 0.4, 0.5]);

    // 2. Mismatched continuous column names (`steer,brake` vs `steer,throttle`) fail.
    let mismatch_root = tmp.join("mismatch_cols");
    write_frames(&mismatch_root.join("ep_1/frames"), 3, 16, 16, 10);
    std::fs::write(mismatch_root.join("ep_1/actions.csv"), "steer,throttle\n-0.5,0.8\n0.5,0.4\n").unwrap();
    write_frames(&mismatch_root.join("ep_2/frames"), 3, 16, 16, 40);
    std::fs::write(mismatch_root.join("ep_2/actions.csv"), "steer,brake\n-0.2,0.1\n0.2,0.3\n").unwrap();
    let cfg0 = WorldImportConfig { val_fraction: 0.0, ..Default::default() };
    assert!(import_frames_with_log(&mismatch_root, &tmp.join("out_mismatch"), &cfg0).is_err());

    // 3. `nan`/`inf` in single CSV action column, JSON object key mismatch, and missing explicit column rejected.
    let nan_ep = tmp.join("nan_ep");
    write_frames(&nan_ep.join("frames"), 3, 16, 16, 10);
    std::fs::write(nan_ep.join("actions.csv"), "action\nnan\n0.5\n").unwrap();
    assert!(import_frames_with_log(&nan_ep, &tmp.join("out_nan"), &cfg0).is_err());
    std::fs::write(nan_ep.join("actions.csv"), "action\n-inf\n0.5\n").unwrap();
    assert!(import_frames_with_log(&nan_ep, &tmp.join("out_inf"), &cfg0).is_err());

    let obj_ep = tmp.join("obj_mismatch");
    write_frames(&obj_ep.join("frames"), 3, 16, 16, 10);
    std::fs::write(
        obj_ep.join("steps.jsonl"),
        "{\"action\":{\"steer\":0.1,\"throttle\":0.5}}\n{\"action\":{\"steer\":0.2,\"brake\":0.5}}\n",
    )
    .unwrap();
    assert!(import_frames_with_log(&obj_ep, &tmp.join("out_obj_mismatch"), &cfg0).is_err());

    let miss_col = tmp.join("miss_col");
    write_frames(&miss_col.join("frames"), 3, 16, 16, 10);
    std::fs::write(miss_col.join("actions.csv"), "action,reward\n0,1.0\n1,2.0\n").unwrap();
    let miss_cfg = WorldImportConfig {
        val_fraction: 0.0,
        mapping: ActionLogMapping { reward_column: Some("custom_rew".into()), ..Default::default() },
        ..Default::default()
    };
    assert!(import_frames_with_log(&miss_col, &tmp.join("out_miss_col"), &miss_cfg).is_err());
}

#[test]
fn review_regressions_guards_inline_dones_flip_and_multi_log_file() {
    let tmp = TestDir::new("world-import-reg-guards");
    let cfg0 = WorldImportConfig { val_fraction: 0.0, ..Default::default() };

    // 1. Inline numeric `0`/`1` terminated/truncated accepted; length mismatch rejected as Label.
    let num_done = tmp.join("num_done");
    write_frames(&num_done.join("frames"), 3, 16, 16, 5);
    std::fs::write(
        num_done.join("episodes.jsonl"),
        "{\"id\":\"ep0\",\"frames_dir\":\"frames\",\"actions\":[0,1],\"terminated\":[0,1],\"truncated\":[0,0]}\n",
    )
    .unwrap();
    let out_nd = tmp.join("out_nd");
    import_episodes_jsonl(&num_done, &out_nd, &cfg0).unwrap();
    let ds_nd = open_world(&out_nd).unwrap();
    assert_eq!(
        ds_nd.train.get_transitions(0).unwrap().dones,
        Some(vec![DoneFlag::Running, DoneFlag::Terminated])
    );

    let bad_len = tmp.join("bad_len");
    write_frames(&bad_len.join("frames"), 3, 16, 16, 5);
    std::fs::write(
        bad_len.join("episodes.jsonl"),
        "{\"id\":\"ep0\",\"frames_dir\":\"frames\",\"actions\":[0,1],\"terminated\":[0]}\n",
    )
    .unwrap();
    let err = import_episodes_jsonl(&bad_len, &tmp.join("out_bad_len"), &cfg0).unwrap_err();
    assert!(matches!(err, DataError::Label { .. }), "expected DataError::Label, got {err}");

    // 2. Malformed episodes.jsonl line with `frames` and no actions is rejected instead of dropped.
    let no_act = tmp.join("no_act");
    write_frames(&no_act.join("frames"), 3, 16, 16, 5);
    std::fs::write(no_act.join("episodes.jsonl"), "{\"id\":\"ep0\",\"frames_dir\":\"frames\"}\n").unwrap();
    let err = import_episodes_jsonl(&no_act, &tmp.join("out_no_act"), &cfg0).unwrap_err();
    assert!(matches!(err, DataError::Label { .. }), "expected DataError::Label, got {err}");

    // 3. Large discrete action ID triggers MAX_INFERRED_DISCRETE_ACTIONS OOM guard.
    let big_id = tmp.join("big_id");
    write_frames(&big_id.join("frames"), 3, 16, 16, 5);
    std::fs::write(big_id.join("actions.csv"), "action\n0\n100000\n").unwrap();
    assert!(import_frames_with_log(&big_id, &tmp.join("out_big_id"), &cfg0).is_err());

    // 4. Case-colliding episode IDs (`Ep1` vs `ep1`) are rejected.
    let case_col = tmp.join("case_col");
    write_frames(&case_col.join("frames"), 3, 16, 16, 5);
    std::fs::write(
        case_col.join("episodes.jsonl"),
        "{\"id\":\"Ep1\",\"frames_dir\":\"frames\",\"actions\":[0,1]}\n\
         {\"id\":\"ep1\",\"frames_dir\":\"frames\",\"actions\":[1,0]}\n",
    )
    .unwrap();
    let err = import_episodes_jsonl(&case_col, &tmp.join("out_case_col"), &cfg0).unwrap_err();
    assert!(err.to_string().contains("case-colliding"), "expected case-collision error, got: {err}");

    // 5. Overlapping video chunks cannot be combined with val_fraction > 0.
    let bad_video_cfg = VideoImportConfig {
        import: WorldImportConfig { val_fraction: 0.2, ..Default::default() },
        episode_len: Some(8),
        chunk_overlap: 2,
        ..Default::default()
    };
    assert!(bad_video_cfg.validate().is_err());

    // 6. One-sided `[0, 1]` and asymmetric `[-0.4, 0.8]` steer bounds are not auto-negated.
    for (low, high) in [(0.0, 1.0), (-0.4, 0.8)] {
        let space =
            ActionSpace::Continuous { dim: 1, names: vec!["steer".into()], low: vec![low], high: vec![high] };
        assert_eq!(infer_flip_action_map(&space), None);
    }

    // 7. `import_episodes_jsonl` with relative `cfg.log_file` falls through to multi-episode subdirs.
    let multi_log = tmp.join("multi_log");
    for ep in ["ep_a", "ep_b"] {
        write_frames(&multi_log.join(ep).join("frames"), 3, 16, 16, 15);
        std::fs::write(multi_log.join(ep).join("custom.csv"), "action\n0\n1\n").unwrap();
    }
    let rep_ml = import_episodes_jsonl(
        &multi_log,
        &tmp.join("out_ml"),
        &WorldImportConfig { val_fraction: 0.0, log_file: Some("custom.csv".into()), ..Default::default() },
    )
    .unwrap();
    assert_eq!(rep_ml.episodes, [2, 0, 0]);
}
