//! Dual-scale P4 + P5 VFM alignment, determinism, and zero-overhead integration tests.

use super::common::{TempDir, write_yolo_item};
use super::{
    DONOR_IDS, Grid, affine_batch, assert_warp, donor_bank, flipped_batch, geometry_only, init_ds,
    letterboxed, load_train_split, mosaic, multiscale_epoch, p4,
};
use folo_data::{AugmentConfig, DataLoader, LoaderConfig, Rng, TrainTransform};

#[test]
fn dual_scale_p4_p5_geometry_flips_affine_mosaic_mixup_copy_paste_multiscale_and_zero_overhead() {
    let tmp = TempDir::new("vfm-dual-p4-p5");
    let ds_dir = init_ds(&tmp);
    let store = donor_bank(
        &tmp,
        [
            (256, 128, "0 0.15 0.50 0.20 0.40\n"),
            (128, 256, "0 0.50 0.15 0.40 0.20\n"),
            (160, 160, "0 0.20 0.20 0.20 0.20\n"),
            (160, 160, "0 0.75 0.75 0.45 0.45\n"),
        ],
    );
    write_yolo_item(&ds_dir, "train", "missing.png", 128, 128, [10, 20, 0], Some("0 0.5 0.5 0.3 0.3\n"));
    let ds = load_train_split(&ds_dir);

    assert!(
        DataLoader::new(
            ds.clone(),
            LoaderConfig { batch_size: 2, imgsz: 128, workers: 0, vfm_p4: true, ..Default::default() }
        )
        .is_err()
    );
    assert!(
        DataLoader::new_val_canvases(
            ds.clone(),
            LoaderConfig { vfm_p4: true, ..LoaderConfig::val(1, 128) },
            vec![[128, 128]; ds.len()]
        )
        .is_err()
    );

    let (b_p5, b_dual) = (letterboxed(&ds, &store, 5, false), letterboxed(&ds, &store, 5, true));
    assert!(b_dual.vfm_p3_target.is_none() && b_dual.vfm_p3_mask.is_none() && b_dual.vfm_p3_shape.is_none());
    assert!(b_p5.vfm_p4_target.is_none() && b_p5.vfm_p4_mask.is_none() && b_p5.vfm_p4_shape.is_none());
    assert_eq!(
        (
            &b_dual.images,
            &b_dual.targets,
            &b_dual.meta,
            &b_dual.vfm_target,
            &b_dual.vfm_mask,
            b_dual.vfm_shape
        ),
        (&b_p5.images, &b_p5.targets, &b_p5.meta, &b_p5.vfm_target, &b_p5.vfm_mask, b_p5.vfm_shape)
    );

    let grid = p4(&b_dual, 8);
    for (slot, meta) in b_dual.meta.iter().enumerate() {
        match meta.orig_size {
            [256, 128] => grid.assert_letterbox(slot, meta.orig_size, 0.125),
            [128, 256] => grid.assert_letterbox(slot, meta.orig_size, 0.25),
            [128, 128] => {
                (0..8).for_each(|y| (0..8).for_each(|x| assert_eq!(grid.cell(slot, y, x), (0.0, [0.0; 4]))))
            }
            _ => {}
        }
    }

    p4(&flipped_batch(&ds, &store, true, false, false), 8).assert_flip(
        &p4(&flipped_batch(&ds, &store, true, true, true), 8),
        true,
        true,
    );

    for (label, aug) in [
        ("mosaic-rotated", AugmentConfig { degrees: 18.0, shear: 4.0, flipud: 0.5, ..mosaic() }),
        (
            "mosaic-cp-mixup",
            AugmentConfig { mixup: 0.5, copy_paste: 0.5, degrees: 10.0, flipud: 0.5, ..mosaic() },
        ),
    ] {
        let make = |workers, dual| affine_batch(&ds, aug, workers, Some(store.clone()), dual);
        let (b_p5, b_w0, b_w2) = (make(0, false), make(0, true), make(2, true));
        assert_eq!(
            (&b_w0.images, &b_w0.targets, &b_w0.vfm_target, &b_w0.vfm_mask),
            (&b_p5.images, &b_p5.targets, &b_p5.vfm_target, &b_p5.vfm_mask),
            "{label}: diverged with vfm_p4"
        );
        assert_eq!(b_w0, b_w2, "{label}: worker determinism failed");
        let p4_grid = p4(&b_w0, 10);
        if label == "mosaic-rotated" {
            assert_warp(&b_w0, p4_grid, label, 16, 50);
        }
    }

    let cp_tf = TrainTransform::train(128, AugmentConfig { copy_paste: 1.0, ..geometry_only() }, 0, 10);
    let mut saw_p4_paste = false;
    for seed in 0..32u64 {
        let (tr, p5, p4) = cp_tf
            .apply_dataset_with_vfm_dual([128, 128], ds.as_ref(), 2, &store, &mut Rng::new(seed))
            .unwrap();
        assert_eq!((p5.gh, p5.gw, p4.gh, p4.gw), (4, 4, 8, 8));
        for gy in 0..8 {
            for gx in 0..8 {
                if tr.sample.image.data[((gy * 16 + 8) * 128 + gx * 16 + 8) * 3 + 2] == DONOR_IDS[3] {
                    let (mask, fv) = Grid { target: &p4.target, mask: &p4.mask, side: 8 }.cell(0, gy, gx);
                    assert!(mask == 1.0 && (fv[3] * (0.5 / fv[0]) - 0.5).abs() < 1e-4);
                    saw_p4_paste = true;
                }
            }
        }
        if saw_p4_paste {
            break;
        }
    }
    assert!(saw_p4_paste, "expected copy_paste onto P4 within 32 seeds");

    let mut seen_p4 = std::collections::BTreeSet::new();
    for ep in 0..3u32 {
        for b in &multiscale_epoch(&ds, &store, 320, 11, true, ep) {
            let [n, _, h, w] = b.shape;
            assert_eq!(
                (b.vfm_shape, b.vfm_p4_shape),
                (Some([n, 4, h / 32, w / 32]), Some([n, 4, h / 16, w / 16]))
            );
            seen_p4.insert((h / 16, w / 16));
        }
    }
    assert!(seen_p4.len() >= 2, "expected multiple multi-scale P4 grid sizes, saw {seen_p4:?}");
}
