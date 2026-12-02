//! End-to-end integration tests for exact and perceptual (`dHash`) dataset deduplication (`curate::dedup`).

mod common;

use common::{TempDir, write};
use folo_data::{
    AuditOptions, CrossSplitPolicy, DedupKeepPolicy, DedupMatchKind, DedupOptions, Image, ImageFormat,
    OpenOptions, Split, deduplicate_dataset, deduplicate_path, encode, open, open_with, write_deduplicated,
};
use std::path::Path;

fn patterned_image(w: u32, h: u32, variant: u32) -> Image {
    let mut img = Image::new(w, h, [0; 3]);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x * 255 / w.max(1), y * 255 / h.max(1));
            let (r, g, b) = match variant {
                0 => (fx.saturating_sub(if x > w / 2 && y < h / 2 { 110 } else { 0 }), fy, 255 - fx),
                1 => (
                    (255 - fx).saturating_add(if x > w / 3 && x < (2 * w) / 3 { 90 } else { 0 }).min(255),
                    fx,
                    fy,
                ),
                _ => {
                    let hi = if (((x * 4 / w.max(1)) ^ (y * 4 / h.max(1))) & 1) == 1 { 235 } else { 25 };
                    (hi, 255 - hi, (fx + fy) / 2)
                }
            };
            img.set_pixel(x, y, [r as u8, g as u8, b as u8]);
        }
    }
    img
}

fn build_fixture(root: &Path) {
    let a_hi = encode(&patterned_image(64, 48, 0), ImageFormat::Png).unwrap();
    let a_lo = encode(&patterned_image(32, 24, 0), ImageFormat::Jpeg(82)).unwrap();
    let a_leak = encode(&patterned_image(48, 36, 0), ImageFormat::Jpeg(75)).unwrap();
    let exact = encode(&patterned_image(40, 32, 1), ImageFormat::Png).unwrap();
    let unique_t = encode(&patterned_image(40, 32, 2), ImageFormat::Png).unwrap();
    let unique_v = encode(&patterned_image(40, 32, 2).oriented(2), ImageFormat::Png).unwrap();

    write(
        &root.join("data.yaml"),
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: circle\n  1: square\n",
    );
    for (split, name, bytes, lbl) in [
        ("train", "a_hi.png", &a_hi, "0 0.5 0.5 0.2 0.2\n"),
        ("train", "a_lo.jpg", &a_lo, "0 0.2 0.2 0.1 0.1\n0 0.5 0.5 0.2 0.2\n1 0.8 0.8 0.1 0.1\n"),
        ("train", "exact_1.png", &exact, "1 0.5 0.5 0.3 0.3\n"),
        ("train", "unique_t.png", &unique_t, "0 0.4 0.4 0.2 0.2\n"),
        ("val", "a_leak.jpg", &a_leak, "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n"),
        (
            "val",
            "exact_2.png",
            &exact,
            "0 0.2 0.2 0.1 0.1\n0 0.4 0.4 0.1 0.1\n1 0.6 0.6 0.1 0.1\n1 0.8 0.8 0.1 0.1\n",
        ),
        ("val", "unique_v.png", &unique_v, "1 0.5 0.5 0.2 0.2\n"),
        ("test", "exact_3.png", &exact, "1 0.5 0.5 0.3 0.3\n0 0.2 0.2 0.1 0.1\n"),
    ] {
        write(&root.join(format!("images/{split}/{name}")), bytes);
        let stem = Path::new(name).file_stem().unwrap().to_string_lossy();
        write(&root.join(format!("labels/{split}/{stem}.txt")), lbl);
    }
}

#[test]
fn dedup_dry_run_and_materialize_preserve_source_and_clean_audit() {
    let dir = TempDir::new("curate-dedup-e2e");
    let (src, out) = (dir.join("src"), dir.join("out"));
    build_fixture(&src);
    let ds = open(&src).unwrap();
    assert_eq!(ds.split_sizes(), [4, 3, 1]);

    let dry_opts = DedupOptions {
        perceptual: true,
        max_hamming_distance: 6,
        keep: DedupKeepPolicy::KeepLargestResolution,
        cross_split: CrossSplitPolicy::PreferTrain,
        dry_run: true,
        ..Default::default()
    };
    let preview = write_deduplicated(&ds, &out, &dry_opts).unwrap();
    assert!(!out.exists() && preview.dry_run && preview.out_root.is_none() && preview.unreadable.is_empty());
    assert_eq!(
        (
            preview.input_splits,
            preview.groups.len(),
            preview.cross_split_groups(),
            preview.total_dropped(),
            preview.output_splits,
            preview.dropped_splits
        ),
        ([4, 3, 1], 2, 2, 4, [3, 1, 0], [1, 2, 1])
    );

    let g_perc = preview.groups.iter().find(|g| g.kind == DedupMatchKind::Perceptual).unwrap();
    assert!(
        g_perc.cross_split && g_perc.kept.split == Split::Train && g_perc.kept.path.ends_with("a_hi.png")
    );
    assert_eq!((g_perc.kept.resolution, g_perc.dropped.len()), (Some((64, 48)), 2));

    let g_exact = preview.groups.iter().find(|g| g.kind == DedupMatchKind::Exact).unwrap();
    assert!(
        g_exact.cross_split
            && g_exact.max_distance == 0
            && g_exact.kept.split == Split::Train
            && g_exact.kept.path.ends_with("exact_1.png")
            && g_exact.dropped.len() == 2
    );

    let write_opts = DedupOptions { dry_run: false, ..dry_opts };
    let written = deduplicate_path(&src, &out, &write_opts).unwrap();
    assert!(!written.dry_run && written.out_root.as_deref() == Some(out.as_path()));
    assert_eq!(
        (written.output_splits, written.dropped_splits, &written.groups),
        (preview.output_splits, preview.dropped_splits, &preview.groups)
    );

    let clean = open(&out).unwrap();
    assert_eq!(clean.split_sizes(), [3, 1, 0]);
    assert!(clean.audit_with(&AuditOptions::perceptual(6)).is_clean());
    assert_eq!(open(&src).unwrap().split_sizes(), [4, 3, 1]);
    assert!(write_deduplicated(&ds, &src, &write_opts).is_err());
    assert!(write_deduplicated(&ds, &out, &write_opts).is_err());
}

#[test]
fn dedup_keep_and_cross_split_policies() {
    let dir = TempDir::new("curate-dedup-policies");
    let src = dir.join("src");
    build_fixture(&src);
    let ds = open(&src).unwrap();

    let (pruned, rep) = ds
        .deduplicate(&DedupOptions {
            perceptual: true,
            keep: DedupKeepPolicy::KeepMostBoxes,
            cross_split: CrossSplitPolicy::PreferTrain,
            ..Default::default()
        })
        .unwrap();
    let g_perc = rep.groups.iter().find(|g| g.kind == DedupMatchKind::Perceptual).unwrap();
    assert!(
        g_perc.kept.path.ends_with("a_lo.jpg") && g_perc.kept.boxes == 3 && pruned.split_sizes() == [3, 1, 0]
    );

    let (_, rep_val) = deduplicate_dataset(
        &ds,
        &DedupOptions {
            perceptual: true,
            keep: DedupKeepPolicy::KeepFirst,
            cross_split: CrossSplitPolicy::PreferVal,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rep_val.groups.iter().all(|g| g.kept.split == Split::Val) && rep_val.output_splits == [1, 3, 0]);

    let (_, rep_test) = deduplicate_dataset(
        &ds,
        &DedupOptions {
            perceptual: true,
            keep: DedupKeepPolicy::KeepFirst,
            cross_split: CrossSplitPolicy::PreferTest,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        rep_test.groups.iter().find(|g| g.kind == DedupMatchKind::Exact).unwrap().kept.split,
        Split::Test
    );
    assert_eq!(
        rep_test.groups.iter().find(|g| g.kind == DedupMatchKind::Perceptual).unwrap().kept.split,
        Split::Val
    );
    assert_eq!(rep_test.output_splits, [1, 2, 1]);

    let (_, rep_ign) = deduplicate_dataset(
        &ds,
        &DedupOptions {
            perceptual: true,
            keep: DedupKeepPolicy::KeepMostBoxes,
            cross_split: CrossSplitPolicy::IgnoreSplit,
            ..Default::default()
        },
    )
    .unwrap();
    let g_ex = rep_ign.groups.iter().find(|g| g.kind == DedupMatchKind::Exact).unwrap();
    assert_eq!((g_ex.kept.split, g_ex.kept.boxes), (Split::Val, 4));

    let (_, rep_within) = deduplicate_dataset(
        &ds,
        &DedupOptions {
            perceptual: true,
            keep: DedupKeepPolicy::KeepLargestResolution,
            cross_split: CrossSplitPolicy::WithinSplitOnly,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (
            rep_within.groups.len(),
            rep_within.groups[0].cross_split,
            rep_within.groups[0].kept.split,
            rep_within.output_splits
        ),
        (1, false, Split::Train, [3, 3, 1])
    );
    assert!(rep_within.groups[0].kept.path.ends_with("a_hi.png"));

    let (_, rep_exact) = deduplicate_dataset(
        &ds,
        &DedupOptions {
            perceptual: false,
            keep: DedupKeepPolicy::KeepLargestResolution,
            cross_split: CrossSplitPolicy::PreferTrain,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (
            rep_exact.groups.len(),
            rep_exact.groups[0].kind,
            rep_exact.groups[0].kept.resolution,
            rep_exact.output_splits
        ),
        (1, DedupMatchKind::Exact, Some((40, 32)), [4, 2, 0])
    );
}

#[test]
fn dedup_reports_unreadable_without_false_grouping() {
    let dir = TempDir::new("curate-dedup-unreadable");
    let src = dir.join("src");
    build_fixture(&src);
    let ds = open(&src).unwrap();
    std::fs::remove_file(src.join("images/train/unique_t.png")).unwrap();

    let (_, rep) = deduplicate_dataset(&ds, &DedupOptions { dry_run: true, ..Default::default() }).unwrap();
    assert!(
        rep.unreadable.len() == 1
            && rep.unreadable[0].path.ends_with("unique_t.png")
            && !rep.is_clean()
            && rep.groups.len() == 2
    );

    let (corrupt_src, corrupt_out) = (dir.join("corrupt_src"), dir.join("corrupt_out"));
    let img_a = encode(&patterned_image(40, 32, 0), ImageFormat::Png).unwrap();
    write(&corrupt_src.join("data.yaml"), "train: images/train\nnames:\n  0: circle\n");
    write(&corrupt_src.join("images/train/good.png"), &img_a);
    write(&corrupt_src.join("labels/train/good.txt"), "0 0.5 0.5 0.2 0.2\n");
    write(&corrupt_src.join("images/train/broken.png"), "not-a-valid-png-header");
    write(&corrupt_src.join("labels/train/broken.txt"), "0 0.5 0.5 0.2 0.2\n");

    let unverified =
        open_with(&corrupt_src, &OpenOptions { verify_images: false, ..Default::default() }).unwrap();
    assert_eq!(unverified.split_sizes(), [2, 0, 0]);
    let dry_rep =
        write_deduplicated(&unverified, &corrupt_out, &DedupOptions { dry_run: true, ..Default::default() })
            .unwrap();
    assert!(
        dry_rep.unreadable.len() == 1
            && dry_rep.unreadable[0].path.ends_with("broken.png")
            && !corrupt_out.exists()
    );

    for perceptual in [true, false] {
        let err =
            write_deduplicated(&unverified, &corrupt_out, &DedupOptions { perceptual, ..Default::default() })
                .unwrap_err();
        assert!(err.to_string().contains("unreadable") && !corrupt_out.exists(), "{err}");
    }

    let (coll_src, coll_out) = (dir.join("coll_src"), dir.join("coll_out"));
    let img_b = encode(&patterned_image(40, 32, 1), ImageFormat::Jpeg(90)).unwrap();
    write(&coll_src.join("data.yaml"), "train: images/train\nnames:\n  0: circle\n");
    write(&coll_src.join("images/train/same.png"), &img_a);
    write(&coll_src.join("labels/train/same.txt"), "0 0.5 0.5 0.2 0.2\n");
    write(&coll_src.join("images/train/sub/same.jpg"), &img_b);
    write(&coll_src.join("labels/train/sub/same.txt"), "0 0.4 0.4 0.2 0.2\n");
    let coll_rep =
        write_deduplicated(&open(&coll_src).unwrap(), &coll_out, &DedupOptions::default()).unwrap();
    assert_eq!(
        (coll_rep.output_splits, coll_rep.renamed_collisions, open(&coll_out).unwrap().split_sizes()),
        ([2, 0, 0], 2, [2, 0, 0])
    );

    let (to_src, to_out) = (dir.join("test_only_src"), dir.join("test_only_out"));
    write(&to_src.join("data.yaml"), "train: images/train\ntest: images/test\nnames:\n  0: circle\n");
    for split in ["train", "test"] {
        write(&to_src.join(format!("images/{split}/dup.png")), &img_a);
        write(&to_src.join(format!("labels/{split}/dup.txt")), "0 0.5 0.5 0.2 0.2\n");
    }
    let err = write_deduplicated(
        &open(&to_src).unwrap(),
        &to_out,
        &DedupOptions { cross_split: CrossSplitPolicy::PreferTest, ..Default::default() },
    )
    .unwrap_err();
    assert!(err.to_string().contains("only has test images") && !to_out.exists(), "{err}");
}
