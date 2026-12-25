//! Unit tests for `.fvfm` v1 validation, multi-dir indexing, nested suffix lookups, basename collision
//! disambiguation, oversized/truncated binary guards, and concurrent positional reads.

use super::*;
use folo_test_support::TestDir;
use std::sync::Arc;

fn write_bank(dir: &Path, grid_h: usize, grid_w: usize, channels: usize, records: &[(&str, f32, Vec<i8>)]) {
    std::fs::create_dir_all(dir).unwrap();
    let record_bytes = 4 + grid_h * grid_w * channels;
    let meta = VfmMeta {
        version: 1,
        model: "vit_large_patch14_reg4_dinov2.lvd142m".into(),
        license: "Apache-2.0".into(),
        grid_h,
        grid_w,
        channels,
        dtype: "i8".into(),
        layout: "hwc".into(),
        count: records.len(),
        record_bytes,
        files: records.iter().map(|(f, _, _)| (*f).to_string()).collect(),
    };
    std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    let mut bin = Vec::with_capacity(records.len() * record_bytes);
    for (_, scale, q) in records {
        assert_eq!(q.len(), grid_h * grid_w * channels);
        bin.extend_from_slice(&scale.to_le_bytes());
        bin.extend(q.iter().map(|&v| v as u8));
    }
    std::fs::write(dir.join("features.bin"), bin).unwrap();
}

#[test]
fn store_validation_lookup_multi_dir_and_concurrent_reads() {
    let root = TestDir::new("vfm-store-unit");
    let b1 = root.join("bank1");
    let b2 = root.join("bank2");
    let (gh, gw, c) = (4, 4, 8);
    let mk =
        |seed: i8| -> Vec<i8> { (0..gh * gw * c).map(|i| seed.wrapping_add((i % 113) as i8 - 50)).collect() };
    let recs1: Vec<(String, f32, Vec<i8>)> =
        (0..16).map(|i| (format!("train2017/{i:012}.jpg"), 0.01 * (i + 1) as f32, mk(i as i8))).collect();
    let recs2: Vec<(String, f32, Vec<i8>)> =
        (16..24).map(|i| (format!("{i:012}.jpg"), 0.02 * (i - 15) as f32, mk(i as i8))).collect();
    let r1_ref: Vec<(&str, f32, Vec<i8>)> =
        recs1.iter().map(|(s, sc, q)| (s.as_str(), *sc, q.clone())).collect();
    let r2_ref: Vec<(&str, f32, Vec<i8>)> =
        recs2.iter().map(|(s, sc, q)| (s.as_str(), *sc, q.clone())).collect();
    write_bank(&b1, gh, gw, c, &r1_ref);
    write_bank(&b2, gh, gw, c, &r2_ref);

    let spec = format!("{}, {}", b1.display(), b2.display());
    let store = Arc::new(VfmStore::open_spec(&spec).unwrap());
    assert_eq!((store.grid_h(), store.grid_w(), store.channels(), store.len()), (gh, gw, c, 24));
    assert_eq!(
        store.lookup_path(Path::new("/data/coco/train2017/000000000003.jpg")),
        Some(VfmLoc { bank: 0, slot: 3 })
    );
    assert_eq!(
        store.lookup_path(Path::new(r"C:\coco\other\000000000003.jpg")),
        Some(VfmLoc { bank: 0, slot: 3 })
    );
    assert_eq!(
        store.lookup_path(Path::new("/data/unlabeled2017/000000000020.jpg")),
        Some(VfmLoc { bank: 1, slot: 4 })
    );
    assert_eq!(store.lookup_path(Path::new("/data/missing.jpg")), None);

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
    let b_bad_ch = root.join("bad_ch");
    write_bank(&b_bad_ch, gh, gw, 16, &[("x.jpg", 0.1, vec![1; gh * gw * 16])]);
    assert!(VfmStore::open_dirs(&[&b1, &b_bad_ch]).is_err());

    let b_trunc = root.join("trunc");
    write_bank(&b_trunc, gh, gw, c, &[("x.jpg", 0.1, vec![1; gh * gw * c])]);
    std::fs::write(b_trunc.join("features.bin"), vec![0u8; 10]).unwrap();
    assert!(VfmStore::open(&b_trunc).is_err());

    let b_over = root.join("oversized");
    write_bank(&b_over, gh, gw, c, &[("x.jpg", 0.1, vec![1; gh * gw * c])]);
    let mut extra = std::fs::read(b_over.join("features.bin")).unwrap();
    extra.push(0);
    std::fs::write(b_over.join("features.bin"), extra).unwrap();
    assert!(VfmStore::open(&b_over).is_err());

    let b_zero_scale = root.join("zero_scale");
    write_bank(&b_zero_scale, gh, gw, c, &[("x.jpg", 0.0, vec![1; gh * gw * c])]);
    let st_bad = VfmStore::open(&b_zero_scale).unwrap();
    assert!(st_bad.read_record_f32(VfmLoc { bank: 0, slot: 0 }).is_err());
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

    // Depth-4 relative suffixes resolve unambiguously across arbitrary leading mount prefixes and `./`.
    assert_eq!(
        store.lookup_path(Path::new("/mnt/datasets/images/site_a/cam1/2026/05/frame_001.jpg")),
        Some(VfmLoc { bank: 0, slot: 0 })
    );
    assert_eq!(
        store.lookup_path(Path::new(r"D:\data\site_b\cam2\2026\05\frame_001.jpg")),
        Some(VfmLoc { bank: 1, slot: 0 })
    );
    assert_eq!(store.lookup_name("././site_a/cam1/2026/05/frame_001.jpg"), Some(VfmLoc { bank: 0, slot: 0 }));

    // Colliding basename with an unmatched directory path must return None (never silently pick wrong donor!).
    assert_eq!(store.lookup_path(Path::new("/mnt/other/2026/05/frame_001.jpg")), None);
    assert_eq!(store.lookup_name("frame_001.jpg"), None);

    // Bare vs nested basename collision: exact bare lookup & nested suffix resolve, unrelated subdir returns None.
    assert_eq!(store.lookup_name("dup.jpg"), Some(VfmLoc { bank: 0, slot: 2 }));
    assert_eq!(store.lookup_path(Path::new("/data/nested/sub/dup.jpg")), Some(VfmLoc { bank: 1, slot: 1 }));
    assert_eq!(store.lookup_path(Path::new("/data/unrelated/dup.jpg")), None);

    // Unique basename still resolves cleanly from any path.
    assert_eq!(store.lookup_path(Path::new("/anywhere/else/solo.jpg")), Some(VfmLoc { bank: 0, slot: 1 }));
    assert_eq!(store.lookup_name(r".\unique\dir\solo.jpg"), Some(VfmLoc { bank: 0, slot: 1 }));

    // Duplicate relative names across banks (e.g. `cam/frame.jpg` in both) must mask as ambiguous (`None`),
    // while a longer unique suffix (`site_a/cam/frame.jpg`) still disambiguates cleanly.
    let c1 = root.join("c1");
    let c2 = root.join("c2");
    write_bank(&c1, gh, gw, c, &[("cam/frame.jpg", 0.1, q(6)), ("site_a/cam/frame.jpg", 0.1, q(7))]);
    write_bank(&c2, gh, gw, c, &[("./cam/frame.jpg", 0.1, q(8))]);
    let dup_store = VfmStore::open_dirs(&[&c1, &c2]).unwrap();
    assert_eq!(dup_store.lookup_name("cam/frame.jpg"), None);
    assert_eq!(dup_store.lookup_path(Path::new("/data/b/cam/frame.jpg")), None);
    assert_eq!(
        dup_store.lookup_path(Path::new("/mnt/site_a/cam/frame.jpg")),
        Some(VfmLoc { bank: 0, slot: 1 })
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
