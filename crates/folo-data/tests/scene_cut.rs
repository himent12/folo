mod common;

use common::assert_bad_cfgs;
use common::world::{
    discrete_episode, discrete_world_ds, write_loose_ep, write_loose_train_manifest, write_packed_train_world,
};
use folo_data::Image;
use folo_data::check::Severity;
use folo_data::world::{
    FrameCodec, SceneCut, SceneCutConfig, SceneCutDetector, ShotSpan, WorldCheckKind, WorldCheckOptions,
    check_world, detect_dataset_scene_cuts, detect_scene_cuts, frame_hist_delta, frame_l1_delta, open_world,
    split_into_shots,
};
use folo_test_support::TestDir;

fn venue(
    w: u32,
    h: u32,
    bg: [u8; 3],
    band_y: (i64, i64),
    band: [u8; 3],
    (cx, cy, sz): (i64, i64, i64),
    fg: [u8; 3],
) -> Image {
    let mut img = Image::new(w, h, bg);
    img.fill_rect(0, band_y.0, w as i64, band_y.1, band);
    img.fill_rect(cx, cy, cx + sz, cy + sz, fg);
    img
}
fn venue_cool(w: u32, h: u32, cx: i64, cy: i64) -> Image {
    venue(w, h, [20, 40, 80], ((h / 2) as i64, h as i64), [30, 75, 110], (cx, cy, 6), [230, 220, 60])
}
fn venue_warm(w: u32, h: u32, cx: i64, cy: i64) -> Image {
    venue(w, h, [220, 95, 25], (0, (h / 3) as i64), [245, 210, 140], (cx, cy, 8), [40, 20, 15])
}
fn venue_forest(w: u32, h: u32, cx: i64, cy: i64) -> Image {
    venue(w, h, [20, 175, 45], ((h / 2) as i64, h as i64), [90, 220, 95], (cx, cy, 6), [240, 40, 190])
}
fn cut_opts(verify_frames: bool) -> WorldCheckOptions {
    WorldCheckOptions {
        verify_frames,
        verify_digests: false,
        check_scene_cuts: Some(SceneCutConfig::default()),
    }
}
fn panning_stripes(w: u32, h: u32, offset: u32) -> Image {
    common::xy_img(
        w,
        h,
        |x, _| if ((x + offset) / 4).is_multiple_of(2) { [15, 25, 35] } else { [235, 225, 215] },
    )
}
fn venue_switch(len: i64) -> Vec<Image> {
    (0..len)
        .map(|t| venue_cool(24, 24, 2 + t, 8))
        .chain((0..len).map(|t| venue_warm(24, 24, 2 + t, 10)))
        .collect()
}

#[test]
fn metrics_detection_streaming_cooldown_adaptive_ratio_shots_and_errors() {
    let (s0, s1) = (panning_stripes(32, 16, 0), panning_stripes(32, 16, 4));
    assert!(frame_l1_delta(&s0, &s1).unwrap() > 0.70 && frame_hist_delta(&s0, &s1).unwrap() == 0.0);

    // Zero false cuts on smooth motion & panning; hard switches match streaming bit-for-bit.
    let cfg = SceneCutConfig::default();
    assert!(
        detect_scene_cuts(
            &(0..12).map(|t| venue_cool(32, 32, (t * 2) as i64 % 24, 12)).collect::<Vec<_>>(),
            &cfg
        )
        .unwrap()
        .is_empty()
            && detect_scene_cuts(&(0..10).map(|t| panning_stripes(32, 16, t * 4)).collect::<Vec<_>>(), &cfg)
                .unwrap()
                .is_empty()
    );

    let frames: Vec<Image> = (0..6)
        .map(|t| venue_cool(32, 32, 4 + t * 2, 10))
        .chain((0..6).map(|t| venue_warm(32, 32, 6 + t * 2, 14)))
        .chain((0..5).map(|t| venue_forest(32, 32, 2 + t * 2, 8)))
        .collect();
    let batch = detect_scene_cuts(&frames, &cfg).unwrap();
    assert_eq!(batch.iter().map(|c| c.frame_index).collect::<Vec<_>>(), vec![6, 12]);
    let mut det = SceneCutDetector::new(cfg).unwrap();
    let streamed: Vec<_> = frames.iter().filter_map(|f| det.push(f).unwrap()).collect();
    assert_eq!((det.frames_seen(), &streamed), (frames.len(), &batch));
    det.reset();
    let raw: Vec<_> =
        frames.iter().filter_map(|f| det.push_rgb24(f.width, f.height, &f.data).unwrap()).collect();
    assert_eq!(raw, batch);

    // Flash cooldown & adaptive ratio.
    let flash: Vec<Image> = (0..5)
        .map(|t| venue_cool(32, 32, 4 + t, 10))
        .chain([Image::new(32, 32, [250; 3])])
        .chain((0..3).map(|t| venue_cool(32, 32, 10 + t, 10)))
        .chain((0..5).map(|t| venue_warm(32, 32, 4 + t, 12)))
        .collect();
    for (min_shot_len, want) in [(4, vec![5, 9]), (1, vec![5, 6, 9])] {
        assert_eq!(
            detect_scene_cuts(&flash, &SceneCutConfig { min_shot_len, ..Default::default() })
                .unwrap()
                .iter()
                .map(|c| c.frame_index)
                .collect::<Vec<_>>(),
            want
        );
    }
    let (a, b) = (Image::new(16, 16, [50; 3]), Image::new(16, 16, [115; 3]));
    assert!(
        detect_scene_cuts(
            &[a.clone(), b.clone(), a.clone(), b.clone(), a.clone(), b.clone(), Image::new(16, 16, [220; 3])],
            &cfg
        )
        .unwrap()
        .is_empty()
            && detect_scene_cuts(
                &[a.clone(), b.clone(), a.clone(), b.clone(), a, Image::new(16, 16, [255; 3])],
                &cfg
            )
            .unwrap()[0]
                .frame_index
                == 5
    );

    let mk = |idx| SceneCut { frame_index: idx, l1_delta: 0.7, hist_delta: 0.8, score: 0.75 };
    let sp = |s, e| ShotSpan { start_frame: s, end_frame_exclusive: e };
    assert_eq!(
        split_into_shots(15, &[mk(0), mk(12), mk(5), mk(5), mk(99), mk(12)], 3),
        vec![sp(0, 5), sp(5, 12), sp(12, 15)]
    );
    assert_bad_cfgs(
        &[
            |c: &mut SceneCutConfig| c.l1_threshold = f32::NAN,
            |c| c.adaptive_ratio = 0.99,
            |c| c.min_shot_len = 0,
        ],
        |bad| SceneCutDetector::new(*bad).is_err(),
    );
    let (ok16, ok24) = (Image::new(16, 16, [10; 3]), Image::new(24, 16, [10; 3]));
    assert!(frame_l1_delta(&ok16, &ok24).is_err() && frame_hist_delta(&ok16, &ok24).is_err());
}

#[test]
fn check_world_and_dataset_scene_cuts_fep_loose_resume_and_bad_frames() {
    let dir = TestDir::new("world-sc-fep");
    let clean: Vec<_> = (0..10).map(|t| venue_cool(24, 24, 2 + t, 8)).collect();
    let cut_imgs = venue_switch(5);
    write_packed_train_world(
        dir.path(),
        FrameCodec::RawRgb24,
        [24, 24],
        &["left", "stay", "right"],
        &[("ep_clean", &clean), ("ep_with_cut", &cut_imgs)],
    );

    let legacy = WorldCheckOptions::default();
    assert!(
        legacy.check_scene_cuts.is_none()
            && check_world(dir.path(), &legacy).unwrap().is_clean()
            && serde_json::from_str::<WorldCheckOptions>("{}").unwrap() == legacy
    );
    let rep = check_world(dir.path(), &cut_opts(true)).unwrap();
    assert!(
        !rep.has_errors()
            && rep.warning_count() == 1
            && rep.issues[0].kind == WorldCheckKind::SceneCut
            && rep.issues[0].severity == Severity::Warning
            && rep.issues[0].message.contains("[5]")
    );
    let ds_cuts =
        detect_dataset_scene_cuts(&open_world(dir.path()).unwrap().train, &SceneCutConfig::default())
            .unwrap();
    assert!(
        ds_cuts[0].1.is_empty()
            && ds_cuts[1].1 == detect_scene_cuts(&cut_imgs, &SceneCutConfig::default()).unwrap()
    );
    assert!(
        check_world(
            dir.path(),
            &WorldCheckOptions {
                check_scene_cuts: Some(SceneCutConfig { l1_threshold: f32::NAN, ..Default::default() }),
                ..Default::default()
            }
        )
        .is_err()
    );

    // Empty episode + PNG fallback.
    let mem = discrete_world_ds(
        [24, 24],
        &["a", "b"],
        false,
        false,
        vec![discrete_episode("ep_empty", vec![], vec![], None, None, None)],
    );
    assert_eq!(
        detect_dataset_scene_cuts(mem.as_ref(), &SceneCutConfig::default()).unwrap(),
        vec![("ep_empty".into(), vec![])]
    );
    let dpng = TestDir::new("world-sc-png");
    write_packed_train_world(
        dpng.path(),
        FrameCodec::Png,
        [24, 24],
        &["a", "b"],
        &[("ep_png", &venue_switch(4))],
    );
    assert_eq!(
        detect_dataset_scene_cuts(&open_world(dpng.path()).unwrap().train, &SceneCutConfig::default())
            .unwrap()[0]
            .1[0]
            .frame_index,
        4
    );

    // Loose frames + resume after size change & corrupt frame.
    let dloose = TestDir::new("world-sc-loose");
    let wl = |id: &str, fs: &[Option<Image>]| {
        let steps: String = (0..fs.len() - 1)
            .map(|t| format!("{{\"action\":{},\"reward\":0.0,\"done\":0}}\n", t % 2))
            .collect();
        write_loose_ep(&dloose.join(format!("episodes/train/{id}")), fs, &steps, None);
    };
    let solid = |sz, v| Some(Image::new(sz, sz, [v; 3]));
    wl("ep_cut", &venue_switch(4).into_iter().map(Some).collect::<Vec<_>>());
    wl("ep_sz", &[solid(24, 0), solid(32, 0), solid(32, 255)]);
    wl("ep_cor", &[solid(24, 0), None, solid(24, 0), solid(24, 255)]);
    write_loose_train_manifest(dloose.path(), [24, 24], &["left", "right"], true, "episodes/train");
    let r_l = check_world(dloose.path(), &cut_opts(false)).unwrap();
    for (id, cut) in [("ep_cut", "[4]"), ("ep_sz", "[2]"), ("ep_cor", "[3]")] {
        assert!(
            r_l.issues.iter().any(|i| i.episode_id.as_deref() == Some(id)
                && i.kind == WorldCheckKind::SceneCut
                && i.message.contains(cut)),
            "{id}: {:?}",
            r_l.issues
        );
    }

    // Packed frame errors distinguish malformed vs unreadable across codecs & verify_frames.
    let dbad = TestDir::new("world-sc-bad");
    let imgs = [255, 0, 0, 255].map(|v| Image::new(24, 24, [v; 3]));
    for codec in [FrameCodec::Png, FrameCodec::RawRgb24] {
        write_packed_train_world(dbad.path(), codec, [24, 24], &["a", "b"], &[("test", &imgs)]);
        let shard = dbad.join("shards/train-0000.fep");
        let mut bytes = std::fs::read(&shard).unwrap();
        let second = folo_data::world::FEP_HEADER_SIZE + 16 + 4 + imgs.len() * 8 + 4;
        for length in [0, u32::MAX] {
            bytes[second..second + 4].copy_from_slice(&length.to_le_bytes());
            std::fs::write(&shard, &bytes).unwrap();
            for verify_frames in [false, true] {
                let r = check_world(dbad.path(), &cut_opts(verify_frames)).unwrap();
                let corrupt = verify_frames || length == u32::MAX;
                let want = if corrupt {
                    &[WorldCheckKind::CorruptFrame, WorldCheckKind::Other, WorldCheckKind::SceneCut][..]
                } else {
                    &[WorldCheckKind::Other, WorldCheckKind::SceneCut]
                };
                assert_eq!(r.issues.iter().map(|i| i.kind).collect::<Vec<_>>(), want);
                let reason =
                    if length == 0 && codec == FrameCodec::RawRgb24 { "malformed" } else { "unreadable" };
                assert!(
                    r.issues[usize::from(corrupt)].message.contains(reason)
                        && r.issues.last().unwrap().message.contains("[3]")
                );
            }
        }
    }
}
