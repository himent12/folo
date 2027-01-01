//! Unit tests for `.fvfm` v1 validation, multi-dir indexing, nested suffix lookups, basename collision
//! disambiguation, oversized/truncated binary guards, and concurrent positional reads.

use super::*;
use crate::test_util::write_vfm_bank as write_bank;
use folo_test_support::TestDir;
use std::sync::Arc;

#[test]
fn store_validation_lookup_multi_dir_and_concurrent_reads() {
    let root = TestDir::new("vfm-store-unit");
    let (b1, b2, gh, gw, c) = (root.join("bank1"), root.join("bank2"), 4, 4, 8);
    let mk =
        |seed: i8| -> Vec<i8> { (0..gh * gw * c).map(|i| seed.wrapping_add((i % 113) as i8 - 50)).collect() };
    let recs1: Vec<_> =
        (0..16).map(|i| (format!("train2017/{i:012}.jpg"), 0.01 * (i + 1) as f32, mk(i as i8))).collect();
    let recs2: Vec<_> =
        (16..24).map(|i| (format!("{i:012}.jpg"), 0.02 * (i - 15) as f32, mk(i as i8))).collect();
    for (dir, recs) in [(&b1, &recs1), (&b2, &recs2)] {
        let refs: Vec<_> = recs.iter().map(|(s, sc, q)| (s.as_str(), *sc, q.clone())).collect();
        write_bank(dir, gh, gw, c, &refs);
    }

    let store = Arc::new(VfmStore::open_spec(&format!("{}, {}", b1.display(), b2.display())).unwrap());
    assert_eq!((store.grid_h(), store.grid_w(), store.channels(), store.len()), (gh, gw, c, 24));
    for (p, want) in [
        ("/data/coco/train2017/000000000003.jpg", Some(VfmLoc { bank: 0, slot: 3 })),
        (r"C:\coco\other\000000000003.jpg", Some(VfmLoc { bank: 0, slot: 3 })),
        ("/data/unlabeled2017/000000000020.jpg", Some(VfmLoc { bank: 1, slot: 4 })),
        ("/data/missing.jpg", None),
    ] {
        assert_eq!(store.lookup_path(Path::new(p)), want, "{p}");
    }

    // Concurrent multi-threaded reads across 8 threads must match exact records.
    let mut threads = Vec::new();
    for tid in 0..8 {
        let st = store.clone();
        let e1 = recs1.clone();
        let e2 = recs2.clone();
        threads.push(std::thread::spawn(move || {
            let mut buf = vec![0u8; st.record_bytes()];
            for iter in 0..64 {
                let idx = (tid * 13 + iter) % 24;
                let (loc, want_scale, want_q) = if idx < 16 {
                    (VfmLoc { bank: 0, slot: idx }, e1[idx].1, &e1[idx].2)
                } else {
                    (VfmLoc { bank: 1, slot: idx - 16 }, e2[idx - 16].1, &e2[idx - 16].2)
                };
                let got_scale = st.read_record_raw(loc, &mut buf).unwrap();
                assert_eq!(got_scale.to_bits(), want_scale.to_bits());
                assert!(buf[4..].iter().zip(want_q).all(|(&b, &w)| (b as i8) == w));
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }

    // Validation failures: shape mismatch between dirs, truncated bin, oversized bin, bad scale.
    let mk_bad = |name, ch, scale| {
        let dir = root.join(name);
        write_bank(&dir, gh, gw, ch, &[("x.jpg", scale, vec![1; gh * gw * ch])]);
        dir
    };
    assert!(VfmStore::open_dirs(&[&b1, &mk_bad("bad_ch", 16, 0.1)]).is_err());
    let b_trunc = mk_bad("trunc", c, 0.1);
    std::fs::write(b_trunc.join("features.bin"), vec![0u8; 10]).unwrap();
    assert!(VfmStore::open(&b_trunc).is_err());
    let b_over = mk_bad("oversized", c, 0.1);
    let mut extra = std::fs::read(b_over.join("features.bin")).unwrap();
    extra.push(0);
    std::fs::write(b_over.join("features.bin"), extra).unwrap();
    assert!(VfmStore::open(&b_over).is_err());
    assert!(
        VfmStore::open(mk_bad("zero_scale", c, 0.0))
            .unwrap()
            .read_record_f32(VfmLoc { bank: 0, slot: 0 })
            .is_err()
    );
}

#[test]
fn lookup_handles_deep_recursive_paths_leading_dot_slash_and_basename_collisions() {
    let root = TestDir::new("vfm-deep-collisions");
    let b1 = root.join("b1");
    let b2 = root.join("b2");
    let (gh, gw, c) = (2, 2, 4);
    let q = |v: i8| vec![v; gh * gw * c];

    // Depth-4 recursive entries with colliding basenames (`frame_001.jpg`), leading `./`, and a bare-vs-nested collision (`dup.jpg`).
    write_bank(
        &b1,
        gh,
        gw,
        c,
        &[
            ("./site_a/cam1/2026/05/frame_001.jpg", 0.1, q(1)),
            ("./unique/dir/solo.jpg", 0.1, q(2)),
            ("dup.jpg", 0.1, q(3)),
        ],
    );
    write_bank(
        &b2,
        gh,
        gw,
        c,
        &[("site_b/cam2/2026/05/frame_001.jpg", 0.1, q(4)), ("nested/sub/dup.jpg", 0.1, q(5))],
    );

    let store = VfmStore::open_dirs(&[&b1, &b2]).unwrap();
    for (p, want) in [
        ("/mnt/datasets/images/site_a/cam1/2026/05/frame_001.jpg", Some(VfmLoc { bank: 0, slot: 0 })),
        (r"D:\data\site_b\cam2\2026\05\frame_001.jpg", Some(VfmLoc { bank: 1, slot: 0 })),
        ("/mnt/other/2026/05/frame_001.jpg", None),
        ("/data/nested/sub/dup.jpg", Some(VfmLoc { bank: 1, slot: 1 })),
        ("/data/unrelated/dup.jpg", None),
        ("/anywhere/else/solo.jpg", Some(VfmLoc { bank: 0, slot: 1 })),
    ] {
        assert_eq!(store.lookup_path(Path::new(p)), want, "{p}");
    }
    for (n, want) in [
        ("././site_a/cam1/2026/05/frame_001.jpg", Some(VfmLoc { bank: 0, slot: 0 })),
        ("frame_001.jpg", None),
        ("dup.jpg", Some(VfmLoc { bank: 0, slot: 2 })),
        (r".\unique\dir\solo.jpg", Some(VfmLoc { bank: 0, slot: 1 })),
    ] {
        assert_eq!(store.lookup_name(n), want, "{n}");
    }

    let (c1, c2) = (root.join("c1"), root.join("c2"));
    write_bank(&c1, gh, gw, c, &[("cam/frame.jpg", 0.1, q(6)), ("site_a/cam/frame.jpg", 0.1, q(7))]);
    write_bank(&c2, gh, gw, c, &[("./cam/frame.jpg", 0.1, q(8))]);
    let dup_store = VfmStore::open_dirs(&[&c1, &c2]).unwrap();
    assert_eq!(
        (
            dup_store.lookup_name("cam/frame.jpg"),
            dup_store.lookup_path(Path::new("/data/b/cam/frame.jpg")),
            dup_store.lookup_path(Path::new("/mnt/site_a/cam/frame.jpg")),
        ),
        (None, None, Some(VfmLoc { bank: 0, slot: 1 }))
    );
}

#[test]
fn format_and_parse_spec_preserve_commas_in_multi_bank_paths() {
    let dir = TestDir::new("vfm-spec-comma");
    let comma_parent = dir.path().join("run,1");
    let bank_a = comma_parent.join("bank_a");
    let bank_b = comma_parent.join("bank_b");
    write_bank(&bank_a, 2, 2, 4, &[("a.jpg", 1.0, vec![1i8; 16])]);
    write_bank(&bank_b, 2, 2, 4, &[("b.jpg", 1.0, vec![2i8; 16])]);

    // Normal comma-free paths stay human-readable comma-separated.
    let plain = VfmStore::format_spec(&[Path::new("bank_a"), Path::new("bank_b")]);
    assert_eq!(plain, "bank_a,bank_b");
    assert_eq!(VfmStore::parse_spec(&plain).unwrap(), vec![PathBuf::from("bank_a"), PathBuf::from("bank_b")]);

    // Multi-bank paths containing commas round-trip losslessly via JSON array format.
    let encoded = VfmStore::format_spec(&[bank_a.clone(), bank_b.clone()]);
    assert!(encoded.starts_with('['), "expected JSON array encoding, got {encoded}");
    assert_eq!(VfmStore::parse_spec(&encoded).unwrap(), vec![bank_a.clone(), bank_b.clone()]);
    let store = VfmStore::open_spec(&encoded).unwrap();
    assert_eq!(store.len(), 2);
    assert!(store.lookup_name("a.jpg").is_some());
    assert!(store.lookup_name("b.jpg").is_some());
}

#[test]
fn vfm_pyramid_reuses_donor_reads_across_levels() {
    use crate::warp::Affine;

    let root = TestDir::new("vfm-zero-extra-io");
    let bank = root.join("bank");
    let (gh, gw, c) = (4, 4, 4);
    let mk =
        |seed: i8| -> Vec<i8> { (0..gh * gw * c).map(|i| seed.wrapping_add((i % 31) as i8 + 1)).collect() };
    write_bank(
        &bank,
        gh,
        gw,
        c,
        &[
            ("a.jpg", 0.05, mk(1)),
            ("b.jpg", 0.05, mk(2)),
            ("c.jpg", 0.05, mk(3)),
            ("d.jpg", 0.05, mk(4)),
            ("donor.jpg", 0.05, mk(5)),
        ],
    );
    let store = VfmStore::open(&bank).unwrap();
    let names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "donor.jpg"];
    let lookup = |i: usize| names.get(i).and_then(|n| store.lookup_name(n));

    // 4-quadrant mosaic tiles covering a 256x256 plane warped to 128x128.
    let tiles = [
        VfmTile { dataset_index: 0, dst: [0, 0, 128, 128], src: [0, 0], img_size: [128, 128] },
        VfmTile { dataset_index: 1, dst: [128, 0, 256, 128], src: [0, 0], img_size: [128, 128] },
        VfmTile { dataset_index: 2, dst: [0, 128, 128, 256], src: [0, 0], img_size: [128, 128] },
        VfmTile { dataset_index: 3, dst: [128, 128, 256, 256], src: [0, 0], img_size: [128, 128] },
    ];
    let m = Affine::scale(0.5, 0.5);
    let pastes = [PasteOp { src: [16, 16, 80, 80], dst: [32, 32, 96, 96] }];

    let run = |want_p4, want_p3| {
        let ctx = VfmContext { store: &store, lookup: &lookup, want_p4, want_p3 };
        store.reset_reads();
        let mut s = warp_vfm_from_tiles(&ctx, &tiles, &m.into(), [128, 128], false, false).unwrap();
        let r_warp = store.total_reads();
        apply_copy_paste_vfm(&ctx, &mut s, 4, [128, 128], &pastes).unwrap();
        (s, r_warp, store.total_reads() - r_warp)
    };
    let (s_p5, reads_warp_p5, reads_cp_p5) = run(false, false);
    let (s_dual, reads_warp_dual, reads_cp_dual) = run(true, false);
    let (triple, warp, paste) = run(true, true);
    assert_eq!((warp, paste), (4, 1));
    assert_eq!(triple.p5, s_dual.p5);
    assert_eq!(triple.p4, s_dual.p4);
    let p3 = triple.p3.unwrap();
    let (fine, warp, paste) = run(false, true);
    assert!(fine.p4.is_none());
    assert_eq!((warp, paste), (4, 1));
    assert_eq!(fine.p3.as_ref().unwrap(), &p3);
    assert_eq!((p3.channels, p3.gh, p3.gw), (c, 16, 16));
    assert!(p3.mask.iter().all(|&v| v == 1.0));
    assert_eq!((reads_warp_p5, reads_cp_p5, reads_warp_dual, reads_cp_dual), (4, 1, 4, 1));
    assert!(s_p5.p4.is_none() && s_dual.p5 == s_p5.p5);
    let p4 = s_dual.p4.as_ref().expect("P4 sample populated");
    assert!((p4.channels, p4.gh, p4.gw) == (c, 8, 8) && p4.mask.iter().all(|&v| v == 1.0));
}

#[test]
fn the_digests_are_those_of_the_files_that_the_store_has_open() {
    let root = TestDir::new("vfm-digests");
    let (a, b, n) = (root.join("a"), root.join("b"), 4 * 4 * 8);
    // More than the 1 MiB that is read at a time.
    let names: Vec<String> = (0..9000).map(|i| format!("{i}.jpg")).collect();
    let records: Vec<_> =
        names.iter().enumerate().map(|(i, f)| (f.as_str(), 0.5, vec![(i % 100) as i8; n])).collect();
    write_bank(&a, 4, 4, 8, &records);
    write_bank(&b, 4, 4, 8, &[("x.jpg", 0.5, vec![7; n])]);
    let on_disk = || {
        [&a, &b].map(|dir| {
            ["meta.json", "features.bin"]
                .map(|f| -> [u8; 32] { Sha256::digest(std::fs::read(dir.join(f)).unwrap()).into() })
        })
    };
    let (store, opened) = (VfmStore::open_dirs(&[&a, &b]).unwrap(), on_disk());
    assert!(std::fs::metadata(a.join("features.bin")).unwrap().len() > 1 << 20);
    assert_eq!(store.sha256().unwrap(), opened);

    // Another bank in the same place, as a program leaves it that writes new files and renames them.
    for f in ["meta.json", "features.bin"] {
        std::fs::rename(b.join(f), root.join(f)).unwrap();
    }
    write_bank(&b, 4, 4, 8, &[("y.jpg", 0.5, vec![9; n])]);
    assert_ne!(on_disk(), opened);
    assert_eq!(store.sha256().unwrap(), opened);
    assert_eq!(store.read_record_f32(VfmLoc { bank: 1, slot: 0 }).unwrap(), vec![3.5; n]);
}
