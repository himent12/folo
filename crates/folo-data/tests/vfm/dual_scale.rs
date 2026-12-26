//! Dual-scale P4 + P5 VFM alignment, determinism, and zero-overhead integration tests.

use super::common::{TempDir, write, write_yolo_item};
use super::{
    DONOR_IDS, Grid, affine_batch, assert_warp, donor_bank, flipped_batch, geometry_only, letterboxed,
    load_train_split, mosaic, multiscale_epoch, p4,
};
use folo_data::{AugmentConfig, DataLoader, LoaderConfig, Rng, TrainTransform};

#[test]
fn dual_scale_p4_p5_geometry_flips_affine_mosaic_mixup_copy_paste_multiscale_and_zero_overhead() {
    let tmp = TempDir::new("vfm-dual-p4-p5");
    let ds_dir = tmp.join("ds");
    write(&ds_dir.join("data.yaml"), "path: .\ntrain: images/train\nnames:\n  0: obj\n");

    // Wide, tall and two square images plus one image missing from the bank.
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

    // 1. Validation: `vfm_p4 = true` without `vfm = Some(...)` is rejected cleanly.
    assert!(
        DataLoader::new(
            ds.clone(),
            LoaderConfig {
                batch_size: 2,
                imgsz: 128,
                workers: 0,
                vfm: None,
                vfm_p4: true,
                ..Default::default()
            },
        )
        .is_err()
    );
    assert!(
        DataLoader::new_val_canvases(
            ds.clone(),
            LoaderConfig { vfm_p4: true, ..LoaderConfig::val(1, 128) },
            vec![[128, 128]; ds.len()],
        )
        .is_err()
    );

    // 2. Letterbox P4 alignment (wide 256x128 & tall 128x256 at imgsz=128 -> P4 8x8) + `vfm_p4=false` parity.
    let b_p5 = letterboxed(&ds, &store, 5, false);
    let b_dual = letterboxed(&ds, &store, 5, true);
    assert!(b_p5.vfm_p4_target.is_none() && b_p5.vfm_p4_mask.is_none() && b_p5.vfm_p4_shape.is_none());
    assert_eq!(b_dual.images, b_p5.images);
    assert_eq!(b_dual.targets, b_p5.targets);
    assert_eq!(b_dual.meta, b_p5.meta);
    assert_eq!(b_dual.vfm_target, b_p5.vfm_target);
    assert_eq!(b_dual.vfm_mask, b_p5.vfm_mask);
    assert_eq!(b_dual.vfm_shape, b_p5.vfm_shape);
    assert_eq!(b_dual.vfm_p4_shape, Some([5, 4, 8, 8]));

    let grid = p4(&b_dual, 8);
    for (slot, meta) in b_dual.meta.iter().enumerate() {
        match meta.orig_size {
            [256, 128] => grid.assert_letterbox(slot, meta.orig_size, 0.125),
            [128, 256] => grid.assert_letterbox(slot, meta.orig_size, 0.25),
            [128, 128] => {
                // The missing image has neither features nor valid cells.
                for y in 0..8 {
                    for x in 0..8 {
                        assert_eq!(grid.cell(slot, y, x), (0.0, [0.0; 4]));
                    }
                }
            }
            _ => {}
        }
    }

    // Nontrivial translation makes the flip mask asymmetric.
    let base = flipped_batch(&ds, &store, true, false, false);
    let both = flipped_batch(&ds, &store, true, true, true);
    p4(&base, 8).assert_flip(&p4(&both, 8), true, true);

    // Preserve P5 and the RNG stream with the extra P4 targets, across worker counts.
    let regimes = [
        ("mosaic-rotated", AugmentConfig { degrees: 18.0, shear: 4.0, flipud: 0.5, ..mosaic() }),
        (
            "mosaic-cp-mixup",
            AugmentConfig { mixup: 0.5, copy_paste: 0.5, degrees: 10.0, flipud: 0.5, ..mosaic() },
        ),
    ];
    for (label, aug) in regimes {
        let make = |workers, dual| affine_batch(&ds, aug, workers, Some(store.clone()), dual);
        let b_p5 = make(0, false);
        let b_w0 = make(0, true);
        let b_w2 = make(2, true);
        assert_eq!(b_w0.images, b_p5.images, "{label}: images diverged with vfm_p4");
        assert_eq!(b_w0.targets, b_p5.targets, "{label}: targets diverged with vfm_p4");
        assert_eq!(b_w0.vfm_target, b_p5.vfm_target, "{label}: P5 target diverged with vfm_p4");
        assert_eq!(b_w0.vfm_mask, b_p5.vfm_mask, "{label}: P5 mask diverged with vfm_p4");
        assert_eq!(b_w0, b_w2, "{label}: worker determinism failed for dual-scale VFM");
        assert_eq!(b_w0.vfm_p4_shape, Some([4, 4, 10, 10]));

        if label == "mosaic-rotated" {
            assert_warp(&b_w0, p4(&b_w0, 10), label, 16, 50);
        }
    }

    // 5. Direct copy/paste must align the P4 map with the pasted crop.
    let cp_tf = TrainTransform::train(128, AugmentConfig { copy_paste: 1.0, ..geometry_only() }, 0, 10);
    let mut saw_p4_paste = false;
    for seed in 0..32u64 {
        let mut r = Rng::new(seed);
        let (tr, p5, p4) =
            cp_tf.apply_dataset_with_vfm_dual([128, 128], ds.as_ref(), 2, &store, &mut r).unwrap();
        assert_eq!((p5.gh, p5.gw, p4.gh, p4.gw), (4, 4, 8, 8));
        // Look for any cell where donor 3 (blue == 224) was pasted onto image 2 (blue == 160).
        for gy in 0..8 {
            for gx in 0..8 {
                let b_px = tr.sample.image.data[((gy * 16 + 8) * 128 + (gx * 16 + 8)) * 3 + 2];
                if b_px == DONOR_IDS[3] {
                    let (mask, fv) = Grid { target: &p4.target, mask: &p4.mask, side: 8 }.cell(0, gy, gx);
                    assert_eq!(mask, 1.0);
                    let id_vfm = fv[3] * (0.5 / fv[0]);
                    assert!(
                        (id_vfm - 0.5).abs() < 1e-4,
                        "pasted P4 cell should have donor 3 id (0.5), got {id_vfm}"
                    );
                    saw_p4_paste = true;
                }
            }
        }
        if saw_p4_paste {
            break;
        }
    }
    assert!(saw_p4_paste, "expected copy_paste onto P4 within 32 seeds");

    // 6. Multi-scale P4+P5 grid shapes & multi-worker determinism.
    let mut seen_p4 = std::collections::BTreeSet::new();
    for ep in 0..3u32 {
        let w0 = multiscale_epoch(&ds, &store, 320, 11, true, ep);
        for b in &w0 {
            let [n, _, h, w] = b.shape;
            assert_eq!(b.vfm_shape, Some([n, 4, h / 32, w / 32]));
            assert_eq!(b.vfm_p4_shape, Some([n, 4, h / 16, w / 16]));
            seen_p4.insert((h / 16, w / 16));
        }
    }
    assert!(seen_p4.len() >= 2, "expected multiple multi-scale P4 grid sizes, saw {seen_p4:?}");
}
