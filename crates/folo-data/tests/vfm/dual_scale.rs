//! Dual-scale P4 + P5 VFM alignment, determinism, and zero-overhead integration tests.

use super::common::{TempDir, write_yolo_item};
use super::{
    DONOR_IDS, Grid, affine_batch, assert_warp, donor_bank, geometry_only, init_ds, letterboxed,
    load_train_split, mosaic, p4,
};
use folo_data::{AugmentConfig, DataLoader, LoaderConfig, Rng, TrainTransform};

#[test]
fn dual_scale_p4_p5_geometry_mosaic_copy_paste_and_zero_overhead() {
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
    assert!(b_dual.vfm_p3_target.is_none() && b_p5.vfm_p4_target.is_none());
    assert_eq!(
        (&b_dual.images, &b_dual.targets, &b_dual.vfm_target, &b_dual.vfm_mask),
        (&b_p5.images, &b_p5.targets, &b_p5.vfm_target, &b_p5.vfm_mask)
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

    let aug = AugmentConfig { degrees: 18.0, shear: 4.0, flipud: 0.5, ..mosaic() };
    let (b_p5, b_w0, b_w2) = (
        affine_batch(&ds, aug, 0, Some(store.clone()), false),
        affine_batch(&ds, aug, 0, Some(store.clone()), true),
        affine_batch(&ds, aug, 2, Some(store.clone()), true),
    );
    assert_eq!(
        (&b_w0.images, &b_w0.targets, &b_w0.vfm_target, &b_w0.vfm_mask),
        (&b_p5.images, &b_p5.targets, &b_p5.vfm_target, &b_p5.vfm_mask)
    );
    assert_eq!(b_w0, b_w2);
    assert_warp(&b_w0, p4(&b_w0, 10), "mosaic-rotated", 16, 50);

    let cp_tf = TrainTransform::train(128, AugmentConfig { copy_paste: 1.0, ..geometry_only() }, 0, 10);
    assert!((0..32u64).any(|seed| {
        let (tr, p5, p4) = cp_tf
            .apply_dataset_with_vfm_dual([128, 128], ds.as_ref(), 2, &store, &mut Rng::new(seed))
            .unwrap();
        assert_eq!((p5.gh, p5.gw, p4.gh, p4.gw), (4, 4, 8, 8));
        let mut saw = false;
        for gy in 0..8 {
            for gx in 0..8 {
                if tr.sample.image.data[((gy * 16 + 8) * 128 + gx * 16 + 8) * 3 + 2] == DONOR_IDS[3] {
                    let (mask, fv) = Grid { target: &p4.target, mask: &p4.mask, side: 8 }.cell(0, gy, gx);
                    assert!(mask == 1.0 && (fv[3] * (0.5 / fv[0]) - 0.5).abs() < 1e-4);
                    saw = true;
                }
            }
        }
        saw
    }));
}
