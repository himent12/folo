//! Dual-scale P4 + P5 VFM alignment, determinism, and zero-overhead integration tests.

use std::sync::Arc;

use super::common::{TempDir, save_img, write, write_yolo_item};
use super::{
    cell_mask, cell_vec, l2_norm4, linear_uv_feature, load_train_split, uv_rgb_image, write_fvfm_bank,
};
use folo_data::vfm::VfmStore;
use folo_data::{AugmentConfig, DataLoader, ImageFormat, LoaderConfig, Rng, TrainTransform};

#[test]
fn dual_scale_p4_p5_geometry_flips_affine_mosaic_mixup_copy_paste_multiscale_and_zero_overhead() {
    let tmp = TempDir::new("vfm-dual-p4-p5");
    let ds_dir = tmp.join("ds");
    write(&ds_dir.join("data.yaml"), "path: .\ntrain: images/train\nnames:\n  0: obj\n");

    let ids = [32u8, 96, 160, 224];
    let mut bank_records = Vec::new();
    // 0: wide 256x128, 1: tall 128x256, 2 & 3: square 160x160; 4: missing from VFM bank.
    let specs = [
        ("img0.png", 256u32, 128u32, ids[0], "0 0.15 0.50 0.20 0.40\n"),
        ("img1.png", 128, 256, ids[1], "0 0.50 0.15 0.40 0.20\n"),
        ("img2.png", 160, 160, ids[2], "0 0.20 0.20 0.20 0.20\n"),
        ("img3.png", 160, 160, ids[3], "0 0.75 0.75 0.45 0.45\n"),
    ];
    for (i, &(name, w, h, id_b, lbl)) in specs.iter().enumerate() {
        save_img(&uv_rgb_image(w, h, id_b), &ds_dir.join(format!("images/train/{name}")), ImageFormat::Png);
        write(&ds_dir.join(format!("labels/train/img{i}.txt")), lbl);
        bank_records.push((name.to_string(), linear_uv_feature(8, 8, (i + 1) as f32 / 8.0)));
    }
    write_yolo_item(&ds_dir, "train", "missing.png", 128, 128, [10, 20, 0], Some("0 0.5 0.5 0.3 0.3\n"));

    let bank_dir = tmp.join("vfm");
    let refs: Vec<(&str, Vec<f32>)> = bank_records.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
    write_fvfm_bank(&bank_dir, 8, 8, 4, 1.0 / 64.0, &refs);
    let store = Arc::new(VfmStore::open(&bank_dir).unwrap());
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
    let lb_cfg = |vfm_p4| LoaderConfig {
        batch_size: 5,
        imgsz: 128,
        workers: 0,
        shuffle: false,
        augment: Some(AugmentConfig::none()),
        vfm: Some(store.clone()),
        vfm_p4,
        ..Default::default()
    };
    let b_p5 = DataLoader::new(ds.clone(), lb_cfg(false)).unwrap().epoch(0).next().unwrap().unwrap();
    let b_dual = DataLoader::new(ds.clone(), lb_cfg(true)).unwrap().epoch(0).next().unwrap().unwrap();
    assert!(b_p5.vfm_p4_target.is_none() && b_p5.vfm_p4_mask.is_none() && b_p5.vfm_p4_shape.is_none());
    assert_eq!(b_dual.images, b_p5.images);
    assert_eq!(b_dual.targets, b_p5.targets);
    assert_eq!(b_dual.meta, b_p5.meta);
    assert_eq!(b_dual.vfm_target, b_p5.vfm_target);
    assert_eq!(b_dual.vfm_mask, b_p5.vfm_mask);
    assert_eq!(b_dual.vfm_shape, b_p5.vfm_shape);
    assert_eq!(b_dual.vfm_p4_shape, Some([5, 4, 8, 8]));

    let p4_t = b_dual.vfm_p4_target.as_ref().unwrap();
    let p4_m = b_dual.vfm_p4_mask.as_ref().unwrap();
    for (slot, meta) in b_dual.meta.iter().enumerate() {
        match meta.orig_size {
            [256, 128] => {
                // Resized 128x64, pad_y=32 -> active P4 rows gy in 2..6 (`cy = (gy + 0.5)*16` in [32, 96)).
                for gy in 0..8 {
                    for gx in 0..8 {
                        let m = cell_mask(p4_m, slot, 8, 8, gy, gx);
                        let got = cell_vec(p4_t, slot, 4, 8, 8, gy, gx);
                        if !(2..6).contains(&gy) {
                            assert_eq!(m, 0.0, "wide P4 pad row {gy}");
                            assert!(got.iter().all(|&x| x == 0.0));
                        } else {
                            assert_eq!(m, 1.0);
                            let u = (gx as f32 + 0.5) / 8.0;
                            let v = ((gy as f32 + 0.5) * 16.0 - 32.0) / 64.0;
                            let want = l2_norm4([0.5, u, v, 0.125]);
                            for ch in 0..4 {
                                assert!((got[ch] - want[ch]).abs() < 1e-5, "wide P4 ({gy},{gx}) ch {ch}");
                            }
                        }
                    }
                }
            }
            [128, 256] => {
                // Resized 64x128, pad_x=32 -> active P4 cols gx in 2..6.
                for gy in 0..8 {
                    for gx in 0..8 {
                        let m = cell_mask(p4_m, slot, 8, 8, gy, gx);
                        if !(2..6).contains(&gx) {
                            assert_eq!(m, 0.0, "tall P4 pad col {gx}");
                        } else {
                            assert_eq!(m, 1.0);
                            let u = ((gx as f32 + 0.5) * 16.0 - 32.0) / 64.0;
                            let v = (gy as f32 + 0.5) / 8.0;
                            let want = l2_norm4([0.5, u, v, 0.25]);
                            let got = cell_vec(p4_t, slot, 4, 8, 8, gy, gx);
                            for ch in 0..4 {
                                assert!((got[ch] - want[ch]).abs() < 1e-5, "tall P4 ({gy},{gx}) ch {ch}");
                            }
                        }
                    }
                }
            }
            [128, 128] => {
                // `missing.png` -> all-zero P4 mask & features.
                for gy in 0..8 {
                    for gx in 0..8 {
                        assert_eq!(cell_mask(p4_m, slot, 8, 8, gy, gx), 0.0);
                        assert!(cell_vec(p4_t, slot, 4, 8, 8, gy, gx).iter().all(|&x| x == 0.0));
                    }
                }
            }
            _ => {}
        }
    }

    // 3. Flips mirror P4 grid & mask bit-exact.
    let flip_base = AugmentConfig {
        mosaic: 0.0,
        mixup: 0.0,
        copy_paste: 0.0,
        hsv: [0.0; 3],
        degrees: 15.0,
        translate: 0.18,
        scale: 0.2,
        shear: 0.0,
        fliplr: 0.0,
        flipud: 0.0,
        ..AugmentConfig::default()
    };
    let run_flip = |fliplr, flipud| {
        let mut aug = flip_base;
        (aug.fliplr, aug.flipud) = (fliplr, flipud);
        DataLoader::new(
            ds.clone(),
            LoaderConfig {
                batch_size: 2,
                imgsz: 128,
                workers: 0,
                shuffle: false,
                seed: 23,
                augment: Some(aug),
                vfm: Some(store.clone()),
                vfm_p4: true,
                ..Default::default()
            },
        )
        .unwrap()
        .epoch(0)
        .next()
        .unwrap()
        .unwrap()
    };
    let (f0, f_both) = (run_flip(0.0, 0.0), run_flip(1.0, 1.0));
    let (t0, m0) = (f0.vfm_p4_target.as_ref().unwrap(), f0.vfm_p4_mask.as_ref().unwrap());
    let (tb, mb) = (f_both.vfm_p4_target.as_ref().unwrap(), f_both.vfm_p4_mask.as_ref().unwrap());
    for gy in 0..8 {
        for gx in 0..8 {
            assert_eq!(cell_mask(mb, 0, 8, 8, gy, gx), cell_mask(m0, 0, 8, 8, 7 - gy, 7 - gx));
            assert_eq!(cell_vec(tb, 0, 4, 8, 8, gy, gx), cell_vec(t0, 0, 4, 8, 8, 7 - gy, 7 - gx));
        }
    }

    // 4. Non-mosaic affine + mosaic4+affine + copy_paste + mixup: RGB alignment, worker determinism & zero RNG drift.
    let regimes = [
        (
            "mosaic-rotated",
            AugmentConfig {
                mosaic: 1.0,
                mixup: 0.0,
                copy_paste: 0.0,
                hsv: [0.0; 3],
                degrees: 18.0,
                translate: 0.1,
                scale: 0.2,
                shear: 4.0,
                fliplr: 0.5,
                flipud: 0.5,
                ..AugmentConfig::default()
            },
        ),
        (
            "mosaic-cp-mixup",
            AugmentConfig {
                mosaic: 1.0,
                mixup: 0.5,
                copy_paste: 0.5,
                hsv: [0.0; 3],
                degrees: 10.0,
                translate: 0.1,
                scale: 0.2,
                shear: 0.0,
                fliplr: 0.5,
                flipud: 0.5,
                ..AugmentConfig::default()
            },
        ),
    ];
    for (label, aug) in regimes {
        let make = |workers, vfm_p4| {
            DataLoader::new(
                ds.clone(),
                LoaderConfig {
                    batch_size: 4,
                    imgsz: 160,
                    workers,
                    shuffle: true,
                    seed: 42,
                    augment: Some(aug),
                    vfm: Some(store.clone()),
                    vfm_p4,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let b_p5 = make(0, false).epoch(0).next().unwrap().unwrap();
        let b_w0 = make(0, true).epoch(0).next().unwrap().unwrap();
        let b_w2 = make(2, true).epoch(0).next().unwrap().unwrap();
        assert_eq!(b_w0.images, b_p5.images, "{label}: images diverged with vfm_p4");
        assert_eq!(b_w0.targets, b_p5.targets, "{label}: targets diverged with vfm_p4");
        assert_eq!(b_w0.vfm_target, b_p5.vfm_target, "{label}: P5 target diverged with vfm_p4");
        assert_eq!(b_w0.vfm_mask, b_p5.vfm_mask, "{label}: P5 mask diverged with vfm_p4");
        assert_eq!(b_w0, b_w2, "{label}: worker determinism failed for dual-scale VFM");
        assert_eq!(b_w0.vfm_p4_shape, Some([4, 4, 10, 10]));

        if label == "mosaic-rotated" {
            let tgt = b_w0.vfm_p4_target.as_ref().unwrap();
            let msk = b_w0.vfm_p4_mask.as_ref().unwrap();
            let (s, hw) = (160usize, 160 * 160);
            let mut checked = 0usize;
            for b in 0..4 {
                for gy in 0..10 {
                    for gx in 0..10 {
                        let m = cell_mask(msk, b, 10, 10, gy, gx);
                        let fv = cell_vec(tgt, b, 4, 10, 10, gy, gx);
                        if m == 0.0 {
                            assert!(fv.iter().all(|&x| x == 0.0));
                            continue;
                        }
                        let norm = fv.iter().map(|x| x * x).sum::<f32>().sqrt();
                        assert!((norm - 1.0).abs() < 1e-5, "{label}: unit norm violated ({norm})");
                        let inv_scale = 0.5 / fv[0];
                        let (u_vfm, v_vfm, id_vfm) =
                            (fv[1] * inv_scale, fv[2] * inv_scale, fv[3] * inv_scale);
                        let (px, py) = (gx * 16 + 8, gy * 16 + 8);
                        let px_rgb = |x: usize, y: usize| {
                            (
                                b_w0.images[(b * 3) * hw + y * s + x],
                                b_w0.images[(b * 3 + 1) * hw + y * s + x],
                                b_w0.images[(b * 3 + 2) * hw + y * s + x],
                            )
                        };
                        let (r, g, bl) = px_rgb(px, py);
                        // Skip cells on any mosaic seam (including two tiles of the same donor) or pad edge.
                        let mut seam = false;
                        for dy in [-1isize, 0, 1] {
                            for dx in [-1isize, 0, 1] {
                                let (nr, ng, nb) =
                                    px_rgb((px as isize + dx) as usize, (py as isize + dy) as usize);
                                if (nr - r).abs() > 0.04 || (ng - g).abs() > 0.04 || (nb - bl).abs() > 0.015 {
                                    seam = true;
                                }
                            }
                        }
                        if seam {
                            continue;
                        }
                        let nearest = ids
                            .iter()
                            .enumerate()
                            .min_by(|(_, a), (_, b)| {
                                ((**a as f32 / 255.0) - bl)
                                    .abs()
                                    .partial_cmp(&((**b as f32 / 255.0) - bl).abs())
                                    .unwrap()
                            })
                            .unwrap();
                        if ((*nearest.1 as f32 / 255.0) - bl).abs() > 0.02 {
                            continue;
                        }
                        if !(0.08..=0.92).contains(&r) || !(0.08..=0.92).contains(&g) {
                            continue;
                        }
                        let want_id = (nearest.0 + 1) as f32 / 8.0;
                        assert!((id_vfm - want_id).abs() < 1e-4, "P4 donor id mismatch");
                        assert!(
                            (u_vfm - r).abs() < 0.025 && (v_vfm - g).abs() < 0.025,
                            "P4 (u,v) mismatch ({u_vfm:.3},{v_vfm:.3}) vs rgb ({r:.3},{g:.3})"
                        );
                        checked += 1;
                    }
                }
            }
            assert!(checked >= 50, "expected >= 50 interior P4 cells checked, got {checked}");
        }
    }

    // 5. Direct `apply_dataset_with_vfm_dual` copy-paste & mixup check (verifies P4 aligns with pasted crop).
    let cp_tf = TrainTransform::train(
        128,
        AugmentConfig {
            mosaic: 0.0,
            copy_paste: 1.0,
            mixup: 0.0,
            hsv: [0.0; 3],
            degrees: 0.0,
            translate: 0.0,
            scale: 0.0,
            shear: 0.0,
            fliplr: 0.0,
            flipud: 0.0,
            ..AugmentConfig::default()
        },
        0,
        10,
    );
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
                if b_px == ids[3] {
                    let fv = cell_vec(&p4.target, 0, 4, 8, 8, gy, gx);
                    assert_eq!(cell_mask(&p4.mask, 0, 8, 8, gy, gx), 1.0);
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
    let ms = |workers| {
        DataLoader::new(
            ds.clone(),
            LoaderConfig {
                batch_size: 2,
                imgsz: 320,
                workers,
                shuffle: false,
                seed: 11,
                augment: Some(AugmentConfig::none()),
                multi_scale: 0.25,
                multi_scale_interval: 1,
                vfm: Some(store.clone()),
                vfm_p4: true,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let mut seen_p4 = std::collections::BTreeSet::new();
    for ep in 0..3u32 {
        let w0: Vec<_> = ms(0).epoch(ep).map(|b| b.unwrap()).collect();
        let w2: Vec<_> = ms(2).epoch(ep).map(|b| b.unwrap()).collect();
        assert_eq!(w0, w2, "multi-scale P4+P5 worker parity (epoch {ep})");
        for b in &w0 {
            let [n, _, h, w] = b.shape;
            assert_eq!(b.vfm_shape, Some([n, 4, h / 32, w / 32]));
            assert_eq!(b.vfm_p4_shape, Some([n, 4, h / 16, w / 16]));
            seen_p4.insert((h / 16, w / 16));
        }
    }
    assert!(seen_p4.len() >= 2, "expected multiple multi-scale P4 grid sizes, saw {seen_p4:?}");
}
