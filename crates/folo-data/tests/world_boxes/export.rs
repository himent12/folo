use super::*;

#[test]
fn export_yolo_rollback_validation_locking_and_sidecar_preservation() {
    // 1. Clean single & multi-split YOLO export.
    let (w_dir, y1, y2) = (TestDir::new("wb-y-src"), TestDir::new("wb-y1"), TestDir::new("wb-y2"));
    synth_boxed(w_dir.path(), "breakout", 5, 12, 123, true);
    let n1 = export_world_split_to_yolo(w_dir.path(), "train", y1.path(), 2).unwrap();
    assert!(n1 > 0 && check(y1.path(), &CheckOptions::default()).unwrap().issues.is_empty());
    assert_eq!(open(y1.path()).unwrap().classes, vec!["paddle", "ball", "brick"]);
    let nt = export_world_split_to_yolo(w_dir.path(), "train", y2.path(), 3).unwrap();
    let nv = export_world_split_to_yolo(w_dir.path(), "val", y2.path(), 3).unwrap();
    assert!(export_world_split_to_yolo(w_dir.path(), "train", y2.path(), 3).is_err());
    assert!(export_world_split_to_yolo(w_dir.path(), "test", y2.path(), 0).is_err());
    assert_eq!(open(y2.path()).unwrap().split_sizes(), [nt, nv, 0]);
    assert!(check(y2.path(), &CheckOptions::default()).unwrap().issues.is_empty());

    // 2. Rollback on corrupt frame (incremental + fresh) + retry succeeds.
    let no_tmp = |root: &Path| {
        for sub in ["images", "labels"] {
            if let Ok(rd) = std::fs::read_dir(root.join(sub)) {
                assert!(rd.flatten().all(|e| !e.file_name().to_string_lossy().starts_with(".folo-tmp-")));
            }
        }
    };
    let (lw, out_rb, out_fr) =
        (TestDir::new("wb-rb-src"), TestDir::new("wb-rb-out"), TestDir::new("wb-rb-fresh"));
    make_loose_world(lw.path(), &["train", "val", "test"]);
    assert_eq!(export_world_split_to_yolo(lw.path(), "train", out_rb.path(), 1).unwrap(), 2);
    let yaml_before = std::fs::read_to_string(out_rb.path().join("data.yaml")).unwrap();
    let vf1 = lw.path().join("episodes/val/val-ep0/frames/000001.png");
    let good = std::fs::read(&vf1).unwrap();
    std::fs::write(&vf1, b"corrupt").unwrap();
    assert!(export_world_split_to_yolo(lw.path(), "val", out_rb.path(), 1).is_err());
    assert!(
        !out_rb.path().join("images/val").exists()
            && !out_rb.path().join("labels/val").exists()
            && std::fs::read_to_string(out_rb.path().join("data.yaml")).unwrap() == yaml_before
    );
    no_tmp(out_rb.path());
    let tf1 = lw.path().join("episodes/train/train-ep0/frames/000001.png");
    let good_t = std::fs::read(&tf1).unwrap();
    std::fs::write(&tf1, b"corrupt").unwrap();
    assert!(export_world_split_to_yolo(lw.path(), "train", out_fr.path(), 1).is_err());
    assert!(
        !out_fr.path().join("images/train").exists()
            && !out_fr.path().join("labels/train").exists()
            && !out_fr.path().join("data.yaml").exists()
    );
    no_tmp(out_fr.path());
    std::fs::write(&tf1, &good_t).unwrap();
    assert_eq!(export_world_split_to_yolo(lw.path(), "train", out_fr.path(), 1).unwrap(), 2);
    std::fs::write(&vf1, &good).unwrap();
    assert_eq!(export_world_split_to_yolo(lw.path(), "val", out_rb.path(), 1).unwrap(), 2);
    assert!(check(out_rb.path(), &CheckOptions::default()).unwrap().issues.is_empty());

    // 3. Fresh test-only, stray images/val dir, unsupported yaml layouts, empty train dir, lockfile & race.
    let d_test = TestDir::new("wb-fresh-test");
    assert!(
        export_world_split_to_yolo(lw.path(), "test", d_test.path(), 1).is_err()
            && !d_test.path().join("data.yaml").exists()
    );
    let d_inc = TestDir::new("wb-inc");
    export_world_split_to_yolo(lw.path(), "train", d_inc.path(), 1).unwrap();
    std::fs::create_dir_all(d_inc.path().join("images/val")).unwrap();
    export_world_split_to_yolo(lw.path(), "test", d_inc.path(), 1).unwrap();
    assert!(!std::fs::read_to_string(d_inc.path().join("data.yaml")).unwrap().contains("val:"));
    for yaml in [
        "train: train.txt\nnames: [paddle, ball]\n",
        "train: images/train\nvalid: images/val\nnames: [paddle, ball]\n",
        "path: ../x\ntrain: images/train\nnames: [paddle, ball]\n",
    ] {
        let d = TestDir::new("wb-bad-yaml");
        std::fs::write(d.path().join("data.yaml"), yaml).unwrap();
        assert!(
            export_world_split_to_yolo(lw.path(), "val", d.path(), 1).is_err()
                && !d.path().join("images").exists()
        );
    }
    let d_et = TestDir::new("wb-empty-train");
    std::fs::write(d_et.path().join("data.yaml"), "train: images/train\nnames:\n  0: paddle\n  1: ball\n")
        .unwrap();
    assert!(export_world_split_to_yolo(lw.path(), "test", d_et.path(), 1).is_err());
    std::fs::create_dir_all(d_et.path().join("images/train")).unwrap();
    std::fs::write(d_et.path().join("images/train/README.txt"), "x").unwrap();
    assert!(export_world_split_to_yolo(lw.path(), "test", d_et.path(), 1).is_err());
    write_image(&Image::new(16, 16, [80; 3]), &d_et.path().join("images/train/a.png"), ImageFormat::Png)
        .unwrap();
    assert_eq!(export_world_split_to_yolo(lw.path(), "test", d_et.path(), 1).unwrap(), 2);

    // Lockfile enforcement & multi-thread race.
    let d_lk = TestDir::new("wb-lock");
    export_world_split_to_yolo(lw.path(), "train", d_lk.path(), 1).unwrap();
    let lock = d_lk.path().join(".folo-export.lock");
    assert!(!lock.exists());
    std::fs::write(&lock, "pid=999\n").unwrap();
    assert!(
        export_world_split_to_yolo(lw.path(), "val", d_lk.path(), 1)
            .unwrap_err()
            .to_string()
            .contains(".folo-export.lock")
            && lock.exists()
    );
    std::fs::remove_file(&lock).unwrap();
    let bar = Arc::new(std::sync::Barrier::new(2));
    let spawn = |split: &'static str, b: Arc<std::sync::Barrier>| {
        let (src, dst) = (lw.path().to_path_buf(), d_lk.path().to_path_buf());
        std::thread::spawn(move || {
            b.wait();
            export_world_split_to_yolo(&src, split, &dst, 1)
        })
    };
    let (h1, h2) = (spawn("val", bar.clone()), spawn("test", bar));
    let (r1, r2) = (h1.join().unwrap(), h2.join().unwrap());
    assert!((r1.is_ok() || r2.is_ok()) && !lock.exists());
    assert!(check(d_lk.path(), &CheckOptions::default()).unwrap().issues.is_empty());

    // Duplicate episode IDs rejected in export.
    let (d_dup, d_dup_out) = (TestDir::new("wb-dup"), TestDir::new("wb-dup-out"));
    for sub in ["a", "b"] {
        let ep = d_dup.path().join("episodes").join(sub).join("dup_ep");
        std::fs::create_dir_all(ep.join("frames")).unwrap();
        for f in 0..2 {
            write_image(
                &Image::new(16, 16, [42; 3]),
                &ep.join(format!("frames/{f:06}.png")),
                ImageFormat::Png,
            )
            .unwrap();
        }
        std::fs::write(ep.join("steps.jsonl"), "{\"action\":0,\"reward\":0.0,\"done\":\"running\"}\n")
            .unwrap();
    }
    std::fs::write(d_dup.path().join("world.yaml"), "format_version: 1\nstorage: frames\ncodec: png\nfps: 15.0\nresolution: [16, 16]\naction_space:\n  kind: discrete\n  names: [noop]\nhas_rewards: true\nhas_dones: true\nsplits:\n  train:\n    - episodes/a\n    - episodes/b\n").unwrap();
    let mut deps = BTreeMap::new();
    deps.insert("dup_ep".into(), vec![vec![], vec![]]);
    save_world_boxes(d_dup.path(), "train", &WorldBoxSidecar { classes: vec!["obj".into()], episodes: deps })
        .unwrap();
    assert!(
        export_world_split_to_yolo(d_dup.path(), "train", d_dup_out.path(), 1)
            .unwrap_err()
            .to_string()
            .contains("duplicate episode id")
    );

    // 4. Sidecar preservation across pack_frames_to_fep, pack_world, split_world_dataset + escaping symlink rejection.
    let (fep_d, unp_d, resplit_d) =
        (TestDir::new("wb-fep"), TestDir::new("wb-unp"), TestDir::new("wb-split"));
    pack_frames_to_fep(lw.path(), fep_d.path(), FrameCodec::RawRgb24, 90, None).unwrap();
    let pds = open_world(fep_d.path()).unwrap();
    assert_eq!(pds.train.load_boxes().unwrap(), load_world_boxes(lw.path(), "train").unwrap());
    let mut tar_bytes = Vec::new();
    assert_eq!(pack_world(&pds, &mut tar_bytes).unwrap(), packed_world_len(&pds).unwrap());
    tar::Archive::new(tar_bytes.as_slice()).unpack(unp_d.path()).unwrap();
    assert_eq!(open_world(unp_d.path()).unwrap().val.load_boxes().unwrap(), pds.val.load_boxes().unwrap());

    let src_ds = open_world(w_dir.path()).unwrap();
    let mut orig_all = src_ds.train.load_boxes().unwrap().unwrap().episodes;
    orig_all.extend(src_ds.val.load_boxes().unwrap().unwrap().episodes);
    split_world_dataset(
        &src_ds,
        resplit_d.path(),
        &WorldSplitConfig { train_ratio: 0.5, val_ratio: 0.33, test_ratio: 0.17, seed: 13 },
        FrameCodec::RawRgb24,
        90,
        None,
    )
    .unwrap();
    let dst_ds = open_world(resplit_d.path()).unwrap();
    for sp_kind in Split::ALL {
        let sp = dst_ds.split(sp_kind);
        if !sp.is_empty() {
            let sc = sp.load_boxes().unwrap().unwrap();
            for i in 0..sp.len() {
                assert_eq!(sc.episodes.get(sp.episode_id(i)), orig_all.get(sp.episode_id(i)));
            }
        }
    }

    // Escaping symlink/junction rejection.
    let (sym_w, outside, sym_out) =
        (TestDir::new("wb-sym"), TestDir::new("wb-out"), TestDir::new("wb-sym-fep"));
    make_loose_world(sym_w.path(), &["train"]);
    let sc_p = sym_w.path().join("train_boxes.json");
    let out_f = outside.path().join("secret.json");
    std::fs::copy(&sc_p, &out_f).unwrap();
    std::fs::remove_file(&sc_p).unwrap();
    #[cfg(unix)]
    assert!(std::os::unix::fs::symlink(&out_f, &sc_p).is_ok());
    #[cfg(windows)]
    assert!(
        std::os::windows::fs::symlink_file(&out_f, &sc_p).is_ok()
            || std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(&sc_p)
                .arg(outside.path())
                .output()
                .is_ok_and(|o| o.status.success())
    );
    let sds = open_world(sym_w.path()).unwrap();
    assert!(packed_world_len(&sds).unwrap_err().to_string().contains("outside"));
    assert!(pack_world(&sds, &mut Vec::new()).unwrap_err().to_string().contains("outside"));
    assert!(
        pack_frames_to_fep(sym_w.path(), sym_out.path(), FrameCodec::RawRgb24, 90, None)
            .unwrap_err()
            .to_string()
            .contains("outside")
    );
    assert!(load_world_boxes(sym_w.path(), "train").unwrap_err().to_string().contains("outside"));
    let _ = std::fs::remove_file(&sc_p).or_else(|_| std::fs::remove_dir(&sc_p));
}
