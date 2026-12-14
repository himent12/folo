use folo_data::world::{
    ActionLogMapping, ActionSpace, DoneFlag, EnvConfig, FlipActionMap, FrameCodec, ResizeMode,
    SequenceAugmentConfig, TimestampAlignMode, TimestampUnit, VideoImportConfig, WorldCheckOptions,
    WorldDataset, WorldImportConfig, WorldStorage, check_world, chunk_episode_ranges, create_env,
    import_episodes_jsonl, import_frames_with_log, import_video_passive, import_video_with_log,
    infer_flip_action_map, open_world,
};
use folo_data::{DataError, Image, ImageFormat, write_image};
use folo_test_support::TestDir;
use std::path::{Path, PathBuf};

fn synth_frame(w: u32, h: u32, tag: u8) -> Image {
    let mut img = Image::new(w, h, [tag.wrapping_mul(19), tag.wrapping_mul(41), 255 - tag.wrapping_mul(13)]);
    img.fill_rect(3, 3, (w as i64 - 3).max(4), (h as i64 - 3).max(4), [tag, 120, 255 - tag]);
    img
}

fn write_frames(dir: &Path, count: usize, w: u32, h: u32, base: u8) {
    std::fs::create_dir_all(dir).unwrap();
    for i in 0..count {
        write_image(
            &synth_frame(w, h, base.wrapping_add((i as u8).wrapping_mul(7))),
            &dir.join(format!("{i:06}.png")),
            ImageFormat::Png,
        )
        .unwrap();
    }
}

fn make_ep(dir: &Path, n: usize, w: u32, h: u32, base: u8, log_name: &str, log_body: &str) {
    write_frames(&dir.join("frames"), n, w, h, base);
    std::fs::write(dir.join(log_name), log_body).unwrap();
}

fn assert_clean(out: &Path) {
    assert!(!out.join(folo_data::unfinished::MARKER).exists());
    let chk = check_world(out, &WorldCheckOptions::default()).unwrap();
    assert!(chk.is_clean(), "issues: {:?}", chk.issues);
}

#[cfg(windows)]
fn create_ffmpeg_stub(tmp: &TestDir, pre_frames: &Path) -> PathBuf {
    let stub = tmp.join("fake_ffmpeg.cmd");
    let script = format!(
        "@echo off\r\nsetlocal enabledelayedexpansion\r\nfor %%A in (%*) do (\r\n\
         if \"%%~A\"==\"-version\" (echo ffmpeg version stub & exit /b 0)\r\n\
         set \"LAST=%%~A\"\r\n)\r\n\
         for %%I in (\"!LAST!\") do set \"OUTDIR=%%~dpI\"\r\n\
         copy /Y \"{}\\*.png\" \"!OUTDIR!\" >nul\r\n",
        pre_frames.display()
    );
    std::fs::write(&stub, script).unwrap();
    stub
}

#[cfg(not(windows))]
fn create_ffmpeg_stub(tmp: &TestDir, pre_frames: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let stub = tmp.join("fake_ffmpeg.sh");
    let script = format!(
        "#!/bin/sh\nfor arg in \"$@\"; do\n\
         if [ \"$arg\" = \"-version\" ]; then echo \"ffmpeg version stub\"; exit 0; fi\n\
         last=\"$arg\"\ndone\ncp \"{}\"/*.png \"$(dirname \"$last\")/\"\n",
        pre_frames.display()
    );
    std::fs::write(&stub, script).unwrap();
    let mut p = std::fs::metadata(&stub).unwrap().permissions();
    p.set_mode(0o755);
    std::fs::set_permissions(&stub, p).unwrap();
    stub
}

#[test]
fn csv_jsonl_discrete_continuous_loose_resize_and_timestamp_alignment() {
    let tmp = TestDir::new("wi-basic");
    let cfg0 = WorldImportConfig { val_fraction: 0.0, ..Default::default() };

    // 1. CSV discrete string names -> packed .fep + flip map inference.
    let s1 = tmp.join("ep_drive");
    make_ep(
        &s1,
        5,
        24,
        16,
        10,
        "actions.csv",
        "step,action,reward,done\n0,right,0.5,running\n1,left,1.0,0\n2,stay,-0.25,false\n3,left,2.0,terminated\n",
    );
    let o1 = tmp.join("o1");
    let r1 = import_frames_with_log(
        &s1,
        &o1,
        &WorldImportConfig { fps: 10.0, environment: Some("custom-csv".into()), ..cfg0.clone() },
    )
    .unwrap();
    assert_eq!((r1.episodes, r1.frames, r1.transitions), ([1, 0, 0], [5, 0, 0], [4, 0, 0]));
    assert_eq!(
        r1.manifest.action_space,
        ActionSpace::Discrete { names: vec!["left".into(), "right".into(), "stay".into()] }
    );
    assert_eq!(r1.inferred_flip_action_map, Some(FlipActionMap::Discrete { perm: vec![1, 0, 2] }));
    assert_clean(&o1);
    let ds1 = open_world(&o1).unwrap();
    let tr1 = ds1.train.get_transitions(0).unwrap();
    assert_eq!(
        (tr1.actions_discrete, tr1.rewards, tr1.dones),
        (
            vec![1, 0, 2, 0],
            Some(vec![0.5, 1.0, -0.25, 2.0]),
            Some(vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Running, DoneFlag::Terminated])
        )
    );

    // 2. CSV discrete ints -> loose JPEG frames + Letterbox resize + meta.json.
    let s2 = tmp.join("ep_ints");
    make_ep(&s2, 4, 32, 20, 40, "actions.csv", "action,reward,done\n0,0.0,0\n2,1.5,false\n1,-0.5,2\n");
    std::fs::write(s2.join("meta.json"), r#"{"source":"unit"}"#).unwrap();
    let o2 = tmp.join("o2");
    let r2 = import_frames_with_log(
        &s2,
        &o2,
        &WorldImportConfig {
            storage: WorldStorage::Frames,
            codec: FrameCodec::Jpeg,
            jpeg_quality: 92,
            fps: 20.0,
            target_size: Some([16, 16]),
            resize_mode: ResizeMode::Letterbox,
            ..cfg0.clone()
        },
    )
    .unwrap();
    assert_eq!((r2.manifest.storage, r2.manifest.resolution), (WorldStorage::Frames, [16, 16]));
    assert_clean(&o2);
    let ds2 = open_world(&o2).unwrap();
    let tr2 = ds2.train.get_transitions(0).unwrap();
    assert_eq!(tr2.actions_discrete, vec![0, 2, 1]);
    assert_eq!(tr2.rewards, Some(vec![0.0, 1.5, -0.5]));
    assert_eq!(tr2.dones, Some(vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Truncated]));
    assert_eq!(ds2.train.get_meta_json(0).unwrap().as_deref(), Some(r#"{"source":"unit"}"#));

    // 3. JSONL continuous arrays (RawRgb24 + CenterCrop) & CSV multi-col continuous (`steer,throttle`).
    let s3 = tmp.join("ep_jsonl");
    make_ep(
        &s3,
        4,
        28,
        20,
        70,
        "steps.jsonl",
        "{\"action\":[-0.75, 0.25],\"reward\":0.1,\"done\":\"running\"}\n{\"action\":[0.0, 0.8],\"reward\":0.2,\"done\":false}\n{\"action\":[0.5, -0.5],\"reward\":1.0,\"done\":\"truncated\"}\n",
    );
    let o3 = tmp.join("o3");
    let r3 = import_frames_with_log(
        &s3,
        &o3,
        &WorldImportConfig {
            codec: FrameCodec::RawRgb24,
            target_size: Some([16, 16]),
            resize_mode: ResizeMode::CenterCrop,
            ..cfg0.clone()
        },
    )
    .unwrap();
    assert_eq!(
        r3.manifest.action_space,
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["action_0".into(), "action_1".into()],
            low: vec![-0.75, -0.5],
            high: vec![0.5, 0.8]
        }
    );
    assert_eq!(
        open_world(&o3).unwrap().train.get_transitions(0).unwrap().actions_continuous,
        vec![-0.75, 0.25, 0.0, 0.8, 0.5, -0.5]
    );
    assert_clean(&o3);

    let s4 = tmp.join("ep_csv_cont");
    make_ep(
        &s4,
        4,
        16,
        16,
        100,
        "actions.csv",
        "step,steer,throttle,reward,terminated,truncated\n0,-0.8,1.0,0.0,false,false\n1,0.2,0.5,0.5,false,false\n2,0.8,0.0,1.0,true,false\n",
    );
    let o4 = tmp.join("o4");
    let r4 = import_frames_with_log(&s4, &o4, &cfg0).unwrap();
    assert_eq!(r4.inferred_flip_action_map, Some(FlipActionMap::ContinuousNegate { dims: vec![0] }));
    assert_clean(&o4);

    // 4. Timestamp alignment: Nearest vs Previous (causal ZOH).
    let s_ts = tmp.join("ep_ts");
    make_ep(&s_ts, 5, 16, 16, 15, "actions.csv", "timestamp_ms,action\n0,left\n120,right\n310,stay\n");
    let explicit = ActionSpace::Discrete { names: vec!["left".into(), "right".into(), "stay".into()] };
    for (mode, tag, want) in [
        (TimestampAlignMode::Nearest, "near", vec![0, 1, 1, 2]),
        (TimestampAlignMode::Previous, "prev", vec![0, 0, 1, 1]),
    ] {
        let out = tmp.join(tag);
        import_frames_with_log(
            &s_ts,
            &out,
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
        )
        .unwrap();
        assert_eq!(open_world(&out).unwrap().train.get_transitions(0).unwrap().actions_discrete, want);
    }
}

#[test]
fn multi_episode_split_episodes_jsonl_lerobot_and_video_import() {
    let tmp = TestDir::new("wi-multi");

    // 1. Multi-episode split determinism & non-empty out_dir refusal.
    let root = tmp.join("eps");
    for (i, acts) in [
        ["left", "right", "left"],
        ["right", "stay", "right"],
        ["stay", "left", "right"],
        ["left", "stay", "left"],
        ["right", "left", "stay"],
    ]
    .iter()
    .enumerate()
    {
        let mut csv = String::from("action,reward,done\n");
        for (s, a) in acts.iter().enumerate() {
            csv.push_str(&format!("{a},{:.1},{}\n", s as f32 * 0.5, usize::from(s + 1 == acts.len())));
        }
        make_ep(&root.join(format!("ep_{}", i + 1)), 4, 16, 16, (i as u8 + 1) * 30, "actions.csv", &csv);
    }
    let mcfg = WorldImportConfig { val_fraction: 0.2, seed: 42, ..Default::default() };
    let (oa, ob) = (tmp.join("oa"), tmp.join("ob"));
    assert_eq!(import_frames_with_log(&root, &oa, &mcfg).unwrap().episodes, [4, 1, 0]);
    assert_eq!(import_frames_with_log(&root, &ob, &mcfg).unwrap().episodes, [4, 1, 0]);
    let (da, db) = (open_world(&oa).unwrap(), open_world(&ob).unwrap());
    assert_eq!(
        (0..4).map(|i| da.train.episode_id(i)).collect::<Vec<_>>(),
        (0..4).map(|i| db.train.episode_id(i)).collect::<Vec<_>>()
    );
    assert_clean(&oa);
    assert!(matches!(import_frames_with_log(&root, &oa, &mcfg).unwrap_err(), DataError::Io { .. }));

    // 2. Gymnasium inline episodes.jsonl & LeRobot flat grouped CSV.
    let gym = tmp.join("gym");
    write_frames(&gym.join("frames/ep0"), 4, 20, 20, 11);
    write_frames(&gym.join("frames/ep1"), 4, 20, 20, 91);
    std::fs::write(gym.join("episodes.jsonl"), concat!(
        "{\"episode_id\":\"gym_0\",\"frames_dir\":\"frames/ep0\",\"actions\":[\"left\",\"right\",\"left\"],\"rewards\":[0.0,1.0,0.0],\"terminated\":[false,false,true],\"truncated\":[false,false,false]}\n",
        "{\"episode_id\":\"gym_1\",\"frames\":[\"frames/ep1/000000.png\",\"frames/ep1/000001.png\",\"frames/ep1/000002.png\",\"frames/ep1/000003.png\"],\"actions\":[\"right\",\"stay\",\"right\"],\"rewards\":[0.5,0.5,0.5],\"terminated\":[false,false,false],\"truncated\":[false,false,true]}\n"
    )).unwrap();
    let og = tmp.join("og");
    assert_eq!(
        import_episodes_jsonl(&gym, &og, &WorldImportConfig { val_fraction: 0.0, ..Default::default() })
            .unwrap()
            .episodes,
        [2, 0, 0]
    );
    assert_clean(&og);

    let lr = tmp.join("lr");
    write_frames(&lr.join("frames"), 8, 16, 16, 5);
    std::fs::create_dir_all(lr.join("meta")).unwrap();
    std::fs::write(
        lr.join("meta/episodes.jsonl"),
        "{\"episode_index\":0,\"length\":4}\n{\"episode_index\":1,\"length\":4}\n",
    )
    .unwrap();
    std::fs::write(lr.join("actions.csv"), "episode_index,frame_path,steer_cmd,gas_cmd,rew,is_done\n0,frames/000000.png,-0.5,0.8,0.1,0\n0,frames/000001.png,0.0,0.9,0.2,0\n0,frames/000002.png,0.6,0.7,0.3,1\n0,frames/000003.png,0.0,0.0,0.0,1\n1,frames/000004.png,0.4,0.6,0.0,0\n1,frames/000005.png,-0.2,0.5,0.5,0\n1,frames/000006.png,-0.6,0.4,1.0,2\n1,frames/000007.png,0.0,0.0,0.0,2\n").unwrap();
    let ol = tmp.join("ol");
    let rl = import_episodes_jsonl(
        &lr,
        &ol,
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
    assert_eq!((rl.episodes, rl.frames, rl.transitions), ([2, 0, 0], [8, 0, 0], [6, 0, 0]));
    assert_eq!(rl.inferred_flip_action_map, Some(FlipActionMap::ContinuousNegate { dims: vec![0] }));
    assert_clean(&ol);

    // 3. Video chunking edge cases, missing ffmpeg error, & stub ffmpeg end-to-end.
    assert_eq!(chunk_episode_ranges(10, 4, 0).unwrap(), vec![(0, 4), (4, 8), (8, 10)]);
    assert_eq!(chunk_episode_ranges(9, 4, 0).unwrap(), vec![(0, 4), (4, 8)]);
    assert_eq!(chunk_episode_ranges(10, 4, 1).unwrap(), vec![(0, 4), (3, 7), (6, 10)]);
    assert_eq!(chunk_episode_ranges(5, 10, 0).unwrap(), vec![(0, 5)]);
    assert!(
        chunk_episode_ranges(1, 4, 0).is_err()
            && chunk_episode_ranges(10, 1, 0).is_err()
            && chunk_episode_ranges(10, 4, 3).is_err()
    );

    let vid = tmp.join("rec.mp4");
    let vlog = tmp.join("vlog.csv");
    std::fs::write(&vid, b"stub").unwrap();
    std::fs::write(&vlog, "action,reward,done\nleft,0,0\nright,1,0\nstay,0.5,0\nleft,0,0\nright,1,0\nstay,0.5,0\nleft,0,0\nright,1,0\nleft,2,1\n").unwrap();
    let err = import_video_with_log(
        &vid,
        &vlog,
        &tmp.join("o_miss"),
        &VideoImportConfig { ffmpeg_bin: Some("nonexistent-folo-ffmpeg-xyz".into()), ..Default::default() },
    )
    .unwrap_err();
    assert!(
        matches!(err, DataError::Config(_))
            && err.to_string().contains("ffmpeg")
            && !tmp.join("o_miss").exists()
    );

    let pre = tmp.join("pre_frames");
    write_frames(&pre, 10, 24, 18, 5);
    let stub = create_ffmpeg_stub(&tmp, &pre);
    let ov = tmp.join("ov");
    let rv = import_video_with_log(
        &vid,
        &vlog,
        &ov,
        &VideoImportConfig {
            import: WorldImportConfig {
                fps: 10.0,
                target_size: Some([16, 16]),
                val_fraction: 0.34,
                seed: 7,
                ..Default::default()
            },
            ffmpeg_bin: Some(stub),
            episode_len: Some(4),
            chunk_overlap: 0,
            episode_prefix: Some("rec".into()),
        },
    )
    .unwrap();
    assert_eq!(
        (rv.episodes, rv.frames.iter().sum::<usize>(), rv.transitions.iter().sum::<usize>()),
        ([2, 1, 0], 10, 7)
    );
    assert!(!ov.join(".folo-ffmpeg-frames").exists());
    assert_clean(&ov);

    // Passive video import (zero action log) synthesizes canonical single-action "noop" dataset
    // with automatic flip symmetry, chunked episodes, `"passive": true` metadata, and scratch cleanup.
    let ov_passive = tmp.join("ov_passive");
    let stub_p = create_ffmpeg_stub(&tmp, &pre);
    let rp = import_video_passive(
        &vid,
        &ov_passive,
        &VideoImportConfig {
            import: WorldImportConfig {
                fps: 10.0,
                target_size: Some([16, 16]),
                val_fraction: 0.34,
                seed: 7,
                ..Default::default()
            },
            ffmpeg_bin: Some(stub_p),
            episode_len: Some(4),
            chunk_overlap: 0,
            episode_prefix: Some("passive_rec".into()),
        },
    )
    .unwrap();
    assert_eq!(
        (rp.episodes, rp.frames.iter().sum::<usize>(), rp.transitions.iter().sum::<usize>()),
        ([2, 1, 0], 10, 7)
    );
    assert_eq!(rp.inferred_flip_action_map, Some(FlipActionMap::Discrete { perm: vec![0] }));
    assert!(!ov_passive.join(".folo-ffmpeg-frames").exists());
    assert_clean(&ov_passive);
    let dp = open_world(&ov_passive).unwrap();
    assert_eq!(dp.manifest.action_space, ActionSpace::Discrete { names: vec!["noop".into()] });
    assert!(!dp.train.has_rewards() && !dp.train.has_dones());
    let ep_meta = dp.train.get_meta_json(0).unwrap().expect("passive episode metadata");
    assert!(ep_meta.contains("\"passive\":true"));
}

#[test]
fn infer_flip_action_map_and_import_validation_regressions() {
    let tmp = TestDir::new("wi-reg");
    let cfg0 = WorldImportConfig { val_fraction: 0.0, ..Default::default() };

    // 1. Flip map inference across core envs & custom discrete/continuous spaces.
    for (env_name, cont, want) in [
        ("arena", false, FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3, 6, 5, 8, 7] }),
        ("breakout", false, FlipActionMap::Discrete { perm: vec![0, 2, 1] }),
        ("drive", false, FlipActionMap::Discrete { perm: vec![0, 1, 2, 4, 3] }),
        ("arena", true, FlipActionMap::ContinuousNegate { dims: vec![0] }),
        ("breakout", true, FlipActionMap::ContinuousNegate { dims: vec![0] }),
        ("drive", true, FlipActionMap::ContinuousNegate { dims: vec![0] }),
    ] {
        let sp = create_env(env_name, EnvConfig { continuous: Some(cont), ..Default::default() })
            .unwrap()
            .action_space();
        let got = infer_flip_action_map(&sp).unwrap();
        assert_eq!(got, want);
        SequenceAugmentConfig {
            flip_lr: 0.5,
            flip_action_map: Some(got),
            ..SequenceAugmentConfig::default()
        }
        .validate(&sp)
        .unwrap();
    }
    let cd = ActionSpace::Discrete {
        names: [
            "NOOP",
            "steer_left",
            "STEER_RIGHT",
            "turnLeft",
            "turnRight",
            "down-left",
            "down-right",
            "upleft",
            "upright",
        ]
        .map(Into::into)
        .into(),
    };
    assert_eq!(
        infer_flip_action_map(&cd),
        Some(FlipActionMap::Discrete { perm: vec![0, 2, 1, 4, 3, 6, 5, 8, 7] })
    );
    assert_eq!(
        infer_flip_action_map(&ActionSpace::Discrete { names: vec!["noop".into(), "left".into()] }),
        None
    );
    assert_eq!(
        infer_flip_action_map(&ActionSpace::Discrete { names: vec!["noop".into(), "fire".into()] }),
        None
    );
    let cc = ActionSpace::Continuous {
        dim: 9,
        names: ["Steering", "throttle", "dx", "vx", "yaw", "turn", "pan", "x", "pitch"]
            .map(Into::into)
            .into(),
        low: vec![-1.0; 9],
        high: vec![1.0; 9],
    };
    assert_eq!(
        infer_flip_action_map(&cc),
        Some(FlipActionMap::ContinuousNegate { dims: vec![0, 2, 3, 4, 5, 6, 7] })
    );
    for (lo, hi) in [(0.0, 1.0), (-0.4, 0.8)] {
        assert_eq!(
            infer_flip_action_map(&ActionSpace::Continuous {
                dim: 1,
                names: vec!["steer".into()],
                low: vec![lo],
                high: vec![hi]
            }),
            None
        );
    }
    assert_eq!(
        infer_flip_action_map(&ActionSpace::Continuous {
            dim: 2,
            names: vec!["throttle".into(), "pitch".into()],
            low: vec![0.0, -1.0],
            high: vec![1.0, 1.0]
        }),
        None
    );

    // 2. Inline steps with next_frame + mixed resolution check.
    let sd = tmp.join("inline_steps");
    write_frames(&sd.join("imgs"), 3, 20, 20, 22);
    let mf = sd.join("episodes.jsonl");
    std::fs::write(&mf, "{\"id\":\"step_ep\",\"steps\":[{\"frame\":\"imgs/000000.png\",\"cmd\":[0.2,-0.1],\"reward\":1.0,\"done\":0},{\"frame\":\"imgs/000001.png\",\"next_frame\":\"imgs/000002.png\",\"cmd\":[-0.4,0.5],\"reward\":2.0,\"done\":1}]}\n").unwrap();
    let os = tmp.join("os");
    assert_eq!(
        import_episodes_jsonl(
            &mf,
            &os,
            &WorldImportConfig {
                mapping: ActionLogMapping { action_columns: vec!["cmd".into()], ..Default::default() },
                ..cfg0.clone()
            }
        )
        .unwrap()
        .transitions,
        [2, 0, 0]
    );
    assert_clean(&os);

    let mx = tmp.join("mixed_res");
    std::fs::create_dir_all(mx.join("frames")).unwrap();
    for (i, w) in [(0, 16), (1, 24), (2, 16)] {
        write_image(
            &synth_frame(w, 16, i as u8 + 1),
            &mx.join(format!("frames/{i:06}.png")),
            ImageFormat::Png,
        )
        .unwrap();
    }
    std::fs::write(mx.join("actions.csv"), "action\n0\n1\n").unwrap();
    assert!(
        import_frames_with_log(&mx, &tmp.join("om_err"), &cfg0)
            .unwrap_err()
            .to_string()
            .contains("target_size")
    );
    assert_eq!(
        import_frames_with_log(
            &mx,
            &tmp.join("om_ok"),
            &WorldImportConfig { target_size: Some([16, 16]), ..cfg0.clone() }
        )
        .unwrap()
        .manifest
        .resolution,
        [16, 16]
    );

    // 3. Path traversal rejection & grouped flat CSV timestamp sorting with 1:1 frame_path.
    write_frames(&tmp.join("outside"), 2, 16, 16, 50);
    let tj = tmp.join("tj");
    std::fs::create_dir_all(&tj).unwrap();
    std::fs::write(tj.join("episodes.jsonl"), "{\"episode_id\":\"e0\",\"frames\":[\"../outside/000000.png\",\"../outside/000001.png\"],\"actions\":[0]}\n").unwrap();
    assert!(import_episodes_jsonl(&tj, &tmp.join("otj"), &cfg0).unwrap_err().to_string().contains("escapes"));
    let tf = tmp.join("tf");
    std::fs::create_dir_all(&tf).unwrap();
    std::fs::write(tf.join("actions.csv"), "episode_id,action\n../outside,0\n../outside,1\n").unwrap();
    assert!(
        import_episodes_jsonl(&tf, &tmp.join("otf"), &cfg0)
            .unwrap_err()
            .to_string()
            .contains("invalid episode id")
    );

    let bnd = tmp.join("bnd");
    make_ep(
        &bnd,
        3,
        16,
        16,
        20,
        "actions.csv",
        "episode_id,timestamp,frame_path,action\nep0,2.5,frames/000002.png,stay\nep0,0.0,frames/000000.png,left\nep0,1.0,frames/000001.png,right\n",
    );
    let obnd = tmp.join("obnd");
    import_episodes_jsonl(
        &bnd,
        &obnd,
        &WorldImportConfig {
            action_space: Some(ActionSpace::Discrete {
                names: vec!["left".into(), "right".into(), "stay".into()],
            }),
            ..cfg0.clone()
        },
    )
    .unwrap();
    assert_eq!(open_world(&obnd).unwrap().train.get_transitions(0).unwrap().actions_discrete, vec![0, 1]);

    // 4. Continuous column reordering (inferred & explicit), mismatched cols, NaN/Inf, JSON key mismatch, missing col.
    let sw = tmp.join("swap");
    make_ep(&sw.join("ep_1"), 3, 16, 16, 10, "actions.csv", "steer,throttle\n-0.5,0.8\n0.5,0.4\n");
    make_ep(&sw.join("ep_2"), 3, 16, 16, 60, "actions.csv", "throttle,steer\n0.9,-0.25\n0.2,0.5\n");
    let osw = tmp.join("osw");
    import_frames_with_log(&sw, &osw, &cfg0).unwrap();
    let dsw = open_world(&osw).unwrap();
    let i2 = (0..dsw.train.len()).find(|&i| dsw.train.episode_id(i) == "ep_2").unwrap();
    assert_eq!(dsw.train.get_transitions(i2).unwrap().actions_continuous, vec![-0.25, 0.9, 0.5, 0.2]);
    let osw2 = tmp.join("osw2");
    import_frames_with_log(
        &sw,
        &osw2,
        &WorldImportConfig {
            action_space: Some(ActionSpace::Continuous {
                dim: 2,
                names: vec!["throttle".into(), "steer".into()],
                low: vec![0.0, -1.0],
                high: vec![1.0, 1.0],
            }),
            ..cfg0.clone()
        },
    )
    .unwrap();
    let dsw2 = open_world(&osw2).unwrap();
    let i1 = (0..dsw2.train.len()).find(|&i| dsw2.train.episode_id(i) == "ep_1").unwrap();
    assert_eq!(dsw2.train.get_transitions(i1).unwrap().actions_continuous, vec![0.8, -0.5, 0.4, 0.5]);

    let mm = tmp.join("mm");
    make_ep(&mm.join("ep_1"), 3, 16, 16, 10, "actions.csv", "steer,throttle\n-0.5,0.8\n0.5,0.4\n");
    make_ep(&mm.join("ep_2"), 3, 16, 16, 40, "actions.csv", "steer,brake\n-0.2,0.1\n0.2,0.3\n");
    assert!(import_frames_with_log(&mm, &tmp.join("omm"), &cfg0).is_err());

    for (tag, fname, body) in [
        ("nan", "actions.csv", "action\nnan\n0.5\n"),
        ("inf", "actions.csv", "action\n-inf\n0.5\n"),
        ("big", "actions.csv", "action\n0\n100000\n"),
        (
            "obj",
            "steps.jsonl",
            "{\"action\":{\"steer\":0.1,\"throttle\":0.5}}\n{\"action\":{\"steer\":0.2,\"brake\":0.5}}\n",
        ),
    ] {
        let d = tmp.join(tag);
        make_ep(&d, 3, 16, 16, 10, fname, body);
        assert!(import_frames_with_log(&d, &tmp.join(format!("o_{tag}")), &cfg0).is_err(), "{tag}");
    }
    let mc = tmp.join("mc");
    make_ep(&mc, 3, 16, 16, 10, "actions.csv", "action,reward\n0,1.0\n1,2.0\n");
    assert!(
        import_frames_with_log(
            &mc,
            &tmp.join("omc"),
            &WorldImportConfig {
                mapping: ActionLogMapping { reward_column: Some("custom_rew".into()), ..Default::default() },
                ..cfg0.clone()
            }
        )
        .is_err()
    );

    // 5. Numeric 0/1 inline dones, length mismatch, missing actions, case-colliding IDs, video overlap+val, relative log_file.
    let nd = tmp.join("nd");
    make_ep(
        &nd,
        3,
        16,
        16,
        5,
        "episodes.jsonl",
        "{\"id\":\"ep0\",\"frames_dir\":\"frames\",\"actions\":[0,1],\"terminated\":[0,1],\"truncated\":[0,0]}\n",
    );
    let ond = tmp.join("ond");
    import_episodes_jsonl(&nd, &ond, &cfg0).unwrap();
    assert_eq!(
        open_world(&ond).unwrap().train.get_transitions(0).unwrap().dones,
        Some(vec![DoneFlag::Running, DoneFlag::Terminated])
    );
    for (tag, line, want_sub) in [
        ("bl", "{\"id\":\"ep0\",\"frames_dir\":\"frames\",\"actions\":[0,1],\"terminated\":[0]}\n", ""),
        (
            "bt",
            "{\"id\":\"ep0\",\"frames\":[\"frames/000000.png\",\"frames/000001.png\"],\"actions\":[0],\"terminated\":[true],\"truncated\":[\"typo\"]}\n",
            "truncated[0]",
        ),
        ("na", "{\"id\":\"ep0\",\"frames_dir\":\"frames\"}\n", ""),
        (
            "cc",
            "{\"id\":\"Ep1\",\"frames_dir\":\"frames\",\"actions\":[0,1]}\n{\"id\":\"ep1\",\"frames_dir\":\"frames\",\"actions\":[1,0]}\n",
            "case-colliding",
        ),
    ] {
        let d = tmp.join(tag);
        make_ep(&d, 3, 16, 16, 5, "episodes.jsonl", line);
        let e = import_episodes_jsonl(&d, &tmp.join(format!("o_{tag}")), &cfg0).unwrap_err();
        if want_sub.is_empty() {
            assert!(matches!(e, DataError::Label { .. }));
        } else {
            assert!(e.to_string().contains(want_sub));
        }
    }
    let nf = tmp.join("nf_alias");
    make_ep(
        &nf,
        3,
        16,
        16,
        5,
        "episodes.jsonl",
        "{\"id\":\"ep0\",\"meta\":null,\"metadata\":{\"k\":1},\"steps\":[{\"frame\":\"frames/000000.png\",\"action\":0,\"next_frame\":null,\"next_image\":\"frames/000002.png\"}],\"last_frame\":\"frames/000001.png\"}\n",
    );
    let onf = tmp.join("onf");
    import_episodes_jsonl(&nf, &onf, &cfg0).unwrap();
    let dsnf = open_world(&onf).unwrap();
    assert_eq!(dsnf.train.get_meta_json(0).unwrap(), None);
    assert_eq!(dsnf.train.episode_len(0), 2);
    assert_eq!(
        dsnf.train.get_frame(0, 1).unwrap().data,
        folo_data::decode(&std::fs::read(nf.join("frames/000001.png")).unwrap()).unwrap().data
    );
    assert!(
        VideoImportConfig {
            import: WorldImportConfig { val_fraction: 0.2, ..Default::default() },
            episode_len: Some(8),
            chunk_overlap: 2,
            ..Default::default()
        }
        .validate()
        .is_err()
    );

    let ml = tmp.join("ml");
    for ep in ["ep_a", "ep_b"] {
        make_ep(&ml.join(ep), 3, 16, 16, 15, "custom.csv", "action\n0\n1\n");
    }
    assert_eq!(
        import_episodes_jsonl(
            &ml,
            &tmp.join("oml"),
            &WorldImportConfig { log_file: Some("custom.csv".into()), ..cfg0 }
        )
        .unwrap()
        .episodes,
        [2, 0, 0]
    );
}
