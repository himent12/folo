//! Integration tests for `.fvfm` feature banks and exact augmentation-aligned bilinear VFM warping.

#[path = "../common/mod.rs"]
mod common;
mod dual_scale;

use std::path::Path;
use std::sync::Arc;

use common::{TempDir, save_img, write, write_yolo_item};
use folo_data::vfm::VfmStore;
use folo_data::{
    AugmentConfig, DataLoader, Dataset, Image, ImageFormat, LoaderConfig, Rng, TrainTransform, open,
};

/// Writes a valid `.fvfm` v1 directory where each entry's `(grid_h, grid_w, channels)` float tensor
/// is quantized with the specified positive `scale`.
fn write_fvfm_bank(
    dir: &Path,
    grid_h: usize,
    grid_w: usize,
    channels: usize,
    scale: f32,
    records: &[(&str, Vec<f32>)],
) {
    std::fs::create_dir_all(dir).unwrap();
    let elem_count = grid_h * grid_w * channels;
    let record_bytes = 4 + elem_count;
    let mut bin = Vec::with_capacity(records.len() * record_bytes);
    let mut files = Vec::with_capacity(records.len());
    for (name, vals) in records {
        assert_eq!(vals.len(), elem_count);
        bin.extend_from_slice(&scale.to_le_bytes());
        for &v in vals {
            let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
            bin.push(q as u8);
        }
        files.push(*name);
    }
    let meta = serde_json::json!({
        "version": 1,
        "model": "vit_large_patch14_reg4_dinov2.lvd142m",
        "license": "Apache-2.0",
        "grid_h": grid_h,
        "grid_w": grid_w,
        "channels": channels,
        "dtype": "i8",
        "layout": "hwc",
        "count": files.len(),
        "record_bytes": record_bytes,
        "files": files,
    });
    write(&dir.join("meta.json"), serde_json::to_vec_pretty(&meta).unwrap());
    write(&dir.join("features.bin"), bin);
}

/// Builds an exact dyadic HWC feature map `[0.5, u, v, id_val]` where `scale = 1/64` quantizes with
/// zero rounding error for power-of-two `grid_h, grid_w <= 8`.
fn linear_uv_feature(grid_h: usize, grid_w: usize, id_val: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(grid_h * grid_w * 4);
    for gy in 0..grid_h {
        let v = (gy as f32 + 0.5) / grid_h as f32;
        for gx in 0..grid_w {
            let u = (gx as f32 + 0.5) / grid_w as f32;
            out.extend_from_slice(&[0.5, u, v, id_val]);
        }
    }
    out
}

/// Paints an RGB image encoding `(u, v, id_byte)` in `(R, G, B)` for direct pixel-to-VFM alignment checks.
fn uv_rgb_image(w: u32, h: u32, id_byte: u8) -> Image {
    let mut data = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let g = (v * 255.0).round().clamp(0.0, 255.0) as u8;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let r = (u * 255.0).round().clamp(0.0, 255.0) as u8;
            let idx = ((y * w + x) * 3) as usize;
            data[idx] = r;
            data[idx + 1] = g;
            data[idx + 2] = id_byte;
        }
    }
    Image { width: w, height: h, data }
}

fn l2_norm4(x: [f32; 4]) -> [f32; 4] {
    let n = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]).sqrt().max(1e-6);
    [x[0] / n, x[1] / n, x[2] / n, x[3] / n]
}

fn cell_vec(target: &[f32], b: usize, c: usize, ph: usize, pw: usize, gy: usize, gx: usize) -> Vec<f32> {
    let hw = ph * pw;
    (0..c).map(|ch| target[(b * c + ch) * hw + gy * pw + gx]).collect()
}

fn cell_mask(mask: &[f32], b: usize, ph: usize, pw: usize, gy: usize, gx: usize) -> f32 {
    mask[b * ph * pw + gy * pw + gx]
}

fn load_train_split(root: &Path) -> Arc<dyn Dataset> {
    Arc::new(open(root).unwrap().train)
}

#[test]
fn letterbox_alignment_square_and_non_square_padding_mask() {
    let tmp = TempDir::new("vfm-letterbox");
    let ds_dir = tmp.join("ds");
    write(&ds_dir.join("data.yaml"), "path: .\ntrain: images/train\nnames:\n  0: obj\n");
    // Wide (256x128) and tall (128x256) images.
    save_img(&uv_rgb_image(256, 128, 60), &ds_dir.join("images/train/wide.png"), ImageFormat::Png);
    save_img(&uv_rgb_image(128, 256, 180), &ds_dir.join("images/train/tall.png"), ImageFormat::Png);
    write(&ds_dir.join("labels/train/wide.txt"), "0 0.5 0.5 0.4 0.4\n");
    write(&ds_dir.join("labels/train/tall.txt"), "0 0.5 0.5 0.4 0.4\n");

    let bank_dir = tmp.join("vfm");
    write_fvfm_bank(
        &bank_dir,
        4,
        4,
        4,
        1.0 / 64.0,
        &[("wide.png", linear_uv_feature(4, 4, 0.25)), ("tall.png", linear_uv_feature(4, 4, 0.75))],
    );
    let store = Arc::new(VfmStore::open(&bank_dir).unwrap());
    let ds = load_train_split(&ds_dir);

    let cfg = LoaderConfig {
        batch_size: 2,
        imgsz: 128,
        workers: 0,
        shuffle: false,
        augment: Some(AugmentConfig::none()),
        vfm: Some(store),
        ..LoaderConfig::default()
    };
    let loader = DataLoader::new(ds, cfg).unwrap();
    let batch = loader.epoch(0).next().unwrap().unwrap();
    assert_eq!(batch.vfm_shape, Some([2, 4, 4, 4]));
    let tgt = batch.vfm_target.as_ref().unwrap();
    let msk = batch.vfm_mask.as_ref().unwrap();

    // Identify which slot holds wide (256x128) vs tall (128x256).
    for (slot, meta) in batch.meta.iter().enumerate().take(2) {
        let [ow, oh] = meta.orig_size;
        if ow == 256 && oh == 128 {
            // Wide -> resized to 128x64, pad_y = 32. P5 centers: cy = 16, 48, 80, 112.
            for gy in 0..4 {
                for gx in 0..4 {
                    let m = cell_mask(msk, slot, 4, 4, gy, gx);
                    let got = cell_vec(tgt, slot, 4, 4, 4, gy, gx);
                    if gy == 0 || gy == 3 {
                        assert_eq!(m, 0.0, "pad row {gy} must be masked");
                        assert!(got.iter().all(|&x| x == 0.0));
                    } else {
                        assert_eq!(m, 1.0, "active cell ({gy},{gx}) must be valid");
                        let u = (gx as f32 + 0.5) / 4.0;
                        let v = ((gy as f32 + 0.5) * 32.0 - 32.0) / 64.0;
                        let want = l2_norm4([0.5, u, v, 0.25]);
                        for c in 0..4 {
                            assert!(
                                (got[c] - want[c]).abs() < 1e-5,
                                "wide ({gy},{gx}) ch {c}: got {} want {}",
                                got[c],
                                want[c]
                            );
                        }
                    }
                }
            }
        } else {
            assert_eq!([ow, oh], [128, 256]);
            // Tall -> resized to 64x128, pad_x = 32. P5 centers: cx = 16, 48, 80, 112.
            for gy in 0..4 {
                for gx in 0..4 {
                    let m = cell_mask(msk, slot, 4, 4, gy, gx);
                    let got = cell_vec(tgt, slot, 4, 4, 4, gy, gx);
                    if gx == 0 || gx == 3 {
                        assert_eq!(m, 0.0, "pad col {gx} must be masked");
                        assert!(got.iter().all(|&x| x == 0.0));
                    } else {
                        assert_eq!(m, 1.0);
                        let u = ((gx as f32 + 0.5) * 32.0 - 32.0) / 64.0;
                        let v = (gy as f32 + 0.5) / 4.0;
                        let want = l2_norm4([0.5, u, v, 0.75]);
                        for c in 0..4 {
                            assert!(
                                (got[c] - want[c]).abs() < 1e-5,
                                "tall ({gy},{gx}) ch {c}: got {} want {}",
                                got[c],
                                want[c]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn fliplr_and_flipud_mirror_vfm_grid_and_mask_bit_exact() {
    let tmp = TempDir::new("vfm-flips");
    let ds_dir = tmp.join("ds");
    write(&ds_dir.join("data.yaml"), "path: .\ntrain: images/train\nnames:\n  0: obj\n");
    save_img(&uv_rgb_image(128, 128, 80), &ds_dir.join("images/train/a.png"), ImageFormat::Png);
    write(&ds_dir.join("labels/train/a.txt"), "0 0.3 0.4 0.2 0.2\n");

    let bank_dir = tmp.join("vfm");
    write_fvfm_bank(&bank_dir, 4, 4, 4, 1.0 / 64.0, &[("a.png", linear_uv_feature(4, 4, 0.5))]);
    let store = Arc::new(VfmStore::open(&bank_dir).unwrap());
    let ds = load_train_split(&ds_dir);

    // Non-trivial affine translation creates asymmetric mask so flip symmetry checks both mask & features.
    let base_aug = AugmentConfig {
        mosaic: 0.0,
        mixup: 0.0,
        copy_paste: 0.0,
        hsv: [0.0; 3],
        degrees: 12.0,
        translate: 0.18,
        scale: 0.2,
        shear: 0.0,
        fliplr: 0.0,
        flipud: 0.0,
        ..AugmentConfig::default()
    };
    let run = |fliplr: f32, flipud: f32| {
        let mut aug = base_aug;
        aug.fliplr = fliplr;
        aug.flipud = flipud;
        let loader = DataLoader::new(
            ds.clone(),
            LoaderConfig {
                batch_size: 1,
                imgsz: 128,
                workers: 0,
                shuffle: false,
                seed: 19,
                augment: Some(aug),
                vfm: Some(store.clone()),
                ..LoaderConfig::default()
            },
        )
        .unwrap();
        loader.epoch(0).next().unwrap().unwrap()
    };

    let b_none = run(0.0, 0.0);
    let b_lr = run(1.0, 0.0);
    let b_ud = run(0.0, 1.0);
    let b_both = run(1.0, 1.0);

    let (t0, m0) = (b_none.vfm_target.as_ref().unwrap(), b_none.vfm_mask.as_ref().unwrap());
    let (tlr, mlr) = (b_lr.vfm_target.as_ref().unwrap(), b_lr.vfm_mask.as_ref().unwrap());
    let (tud, mud) = (b_ud.vfm_target.as_ref().unwrap(), b_ud.vfm_mask.as_ref().unwrap());
    let (tbb, mbb) = (b_both.vfm_target.as_ref().unwrap(), b_both.vfm_mask.as_ref().unwrap());

    for gy in 0..4 {
        for gx in 0..4 {
            assert_eq!(cell_mask(mlr, 0, 4, 4, gy, gx), cell_mask(m0, 0, 4, 4, gy, 3 - gx));
            assert_eq!(cell_vec(tlr, 0, 4, 4, 4, gy, gx), cell_vec(t0, 0, 4, 4, 4, gy, 3 - gx));

            assert_eq!(cell_mask(mud, 0, 4, 4, gy, gx), cell_mask(m0, 0, 4, 4, 3 - gy, gx));
            assert_eq!(cell_vec(tud, 0, 4, 4, 4, gy, gx), cell_vec(t0, 0, 4, 4, 4, 3 - gy, gx));

            assert_eq!(cell_mask(mbb, 0, 4, 4, gy, gx), cell_mask(m0, 0, 4, 4, 3 - gy, 3 - gx));
            assert_eq!(cell_vec(tbb, 0, 4, 4, 4, gy, gx), cell_vec(t0, 0, 4, 4, 4, 3 - gy, 3 - gx));
        }
    }
}

#[test]
fn random_affine_and_mosaic4_match_warped_rgb_coordinates_and_worker_determinism() {
    let tmp = TempDir::new("vfm-affine-mosaic");
    let ds_dir = tmp.join("ds");
    write(&ds_dir.join("data.yaml"), "path: .\ntrain: images/train\nnames:\n  0: obj\n");

    let ids = [32u8, 96, 160, 224];
    let mut bank_records = Vec::new();
    for (i, &id_b) in ids.iter().enumerate() {
        let name = format!("img{i}.png");
        // Use 8x8 linear grid so interior bilinear ramp matches pixel coords tightly across rotations.
        save_img(
            &uv_rgb_image(160, 160, id_b),
            &ds_dir.join(format!("images/train/{name}")),
            ImageFormat::Png,
        );
        write(&ds_dir.join(format!("labels/train/img{i}.txt")), "0 0.5 0.5 0.3 0.3\n");
        bank_records.push((name, linear_uv_feature(8, 8, (i + 1) as f32 / 8.0)));
    }
    let bank_dir = tmp.join("vfm");
    let refs: Vec<(&str, Vec<f32>)> = bank_records.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
    write_fvfm_bank(&bank_dir, 8, 8, 4, 1.0 / 64.0, &refs);
    let store = Arc::new(VfmStore::open(&bank_dir).unwrap());
    let ds = load_train_split(&ds_dir);

    // Check 3 geometric regimes:
    //   1) non-mosaic random affine (rotation + shear + translate + scale)
    //   2) axis-aligned mosaic4 + mosaic_affine (`degrees = 0`)
    //   3) rotated mosaic4 + mosaic_affine (`degrees = 20`)
    let regimes = [
        (
            "non-mosaic-affine",
            AugmentConfig {
                mosaic: 0.0,
                mixup: 0.0,
                copy_paste: 0.0,
                hsv: [0.0; 3],
                degrees: 25.0,
                translate: 0.15,
                scale: 0.25,
                shear: 6.0,
                fliplr: 0.5,
                flipud: 0.0,
                ..AugmentConfig::default()
            },
        ),
        (
            "mosaic-axis-aligned",
            AugmentConfig {
                mosaic: 1.0,
                mixup: 0.0,
                copy_paste: 0.0,
                hsv: [0.0; 3],
                degrees: 0.0,
                translate: 0.1,
                scale: 0.2,
                shear: 0.0,
                fliplr: 0.5,
                flipud: 0.0,
                ..AugmentConfig::default()
            },
        ),
        (
            "mosaic-rotated",
            AugmentConfig {
                mosaic: 1.0,
                mixup: 0.0,
                copy_paste: 0.0,
                hsv: [0.0; 3],
                degrees: 20.0,
                translate: 0.1,
                scale: 0.2,
                shear: 4.0,
                fliplr: 0.5,
                flipud: 0.5,
                ..AugmentConfig::default()
            },
        ),
    ];

    for (label, aug) in regimes {
        let make = |workers, vfm: Option<Arc<VfmStore>>| {
            DataLoader::new(
                ds.clone(),
                LoaderConfig {
                    batch_size: 4,
                    imgsz: 160,
                    workers,
                    shuffle: true,
                    seed: 42,
                    augment: Some(aug),
                    vfm,
                    ..LoaderConfig::default()
                },
            )
            .unwrap()
        };
        let b_plain = make(0, None).epoch(0).next().unwrap().unwrap();
        let b_w0 = make(0, Some(store.clone())).epoch(0).next().unwrap().unwrap();
        let b_w2 = make(2, Some(store.clone())).epoch(0).next().unwrap().unwrap();

        // Zero RNG perturbation: images, targets, and meta must be bit-identical with/without VFM!
        assert_eq!(b_w0.images, b_plain.images, "{label}: images diverged with VFM");
        assert_eq!(b_w0.targets, b_plain.targets, "{label}: targets diverged with VFM");
        assert_eq!(b_w0.meta, b_plain.meta, "{label}: meta diverged with VFM");
        assert!(b_plain.vfm_target.is_none() && b_plain.vfm_mask.is_none() && b_plain.vfm_shape.is_none());

        // Worker determinism: workers=0 and workers=2 must produce bit-exact VFM tensors.
        assert_eq!(b_w0.vfm_shape, Some([4, 4, 5, 5]));
        assert_eq!(b_w0.vfm_target, b_w2.vfm_target, "{label}: worker mismatch in vfm_target");
        assert_eq!(b_w0.vfm_mask, b_w2.vfm_mask, "{label}: worker mismatch in vfm_mask");

        let tgt = b_w0.vfm_target.as_ref().unwrap();
        let msk = b_w0.vfm_mask.as_ref().unwrap();
        let s = 160usize;
        let hw = s * s;
        let mut valid_checked = 0usize;
        let mut saw_masked = false;

        for b in 0..4 {
            for gy in 0..5 {
                for gx in 0..5 {
                    let m = cell_mask(msk, b, 5, 5, gy, gx);
                    let fv = cell_vec(tgt, b, 4, 5, 5, gy, gx);
                    if m == 0.0 {
                        saw_masked = true;
                        assert!(fv.iter().all(|&x| x == 0.0), "{label}: masked cell must be zero");
                        continue;
                    }
                    assert_eq!(m, 1.0);
                    let norm = fv.iter().map(|x| x * x).sum::<f32>().sqrt();
                    assert!((norm - 1.0).abs() < 1e-5, "{label}: unit norm violated ({norm})");

                    // Recover unnormalized (u, v, id_val) using ch0 == 0.5 prior to L2 norm.
                    let inv_scale = 0.5 / fv[0];
                    let u_vfm = fv[1] * inv_scale;
                    let v_vfm = fv[2] * inv_scale;
                    let id_vfm = fv[3] * inv_scale;

                    // Sample warped RGB pixel at the exact P5 cell center `(gx*32 + 16, gy*32 + 16)`.
                    let px = gx * 32 + 16;
                    let py = gy * 32 + 16;
                    let r = b_w0.images[(b * 3) * hw + py * s + px];
                    let g = b_w0.images[(b * 3 + 1) * hw + py * s + px];
                    let bl = b_w0.images[(b * 3 + 2) * hw + py * s + px];

                    // Skip pixels right on a donor seam or gray pad edge (where 2x2 RGB bilinear mixes two donors).
                    let nearest_id = ids
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            ((**a as f32 / 255.0) - bl)
                                .abs()
                                .partial_cmp(&((**b as f32 / 255.0) - bl).abs())
                                .unwrap()
                        })
                        .unwrap();
                    if ((*nearest_id.1 as f32 / 255.0) - bl).abs() > 0.02 {
                        continue;
                    }
                    // Skip outer half-cell clamping rim (`[0.0625, 0.9375]`) where grid clamping clips u/v.
                    if !(0.08..=0.92).contains(&r) || !(0.08..=0.92).contains(&g) {
                        continue;
                    }
                    let want_id = (nearest_id.0 + 1) as f32 / 8.0;
                    assert!(
                        (id_vfm - want_id).abs() < 1e-4,
                        "{label} b={b} ({gy},{gx}): donor id mismatch got {id_vfm} want {want_id} (rgb={r:.3},{g:.3},{bl:.3})"
                    );
                    assert!(
                        (u_vfm - r).abs() < 0.025 && (v_vfm - g).abs() < 0.025,
                        "{label} b={b} ({gy},{gx}): (u,v) mismatch vfm=({u_vfm:.3},{v_vfm:.3}) rgb=({r:.3},{g:.3})"
                    );
                    valid_checked += 1;
                }
            }
        }
        assert!(valid_checked >= 15, "{label}: expected >= 15 interior cells checked, got {valid_checked}");
        if label == "non-mosaic-affine" {
            assert!(saw_masked, "rotated/translated non-mosaic affine must produce masked OOB cells");
        }
    }
}

#[test]
fn mixup_and_copy_paste_vfm_blending_and_missing_donor_masking() {
    let tmp = TempDir::new("vfm-mixup-cp");
    let ds_dir = tmp.join("ds");
    write(&ds_dir.join("data.yaml"), "path: .\ntrain: images/train\nnames:\n  0: obj\n");

    // Two distinct 128x128 images with disjoint boxes for copy-paste and distinct uniform VFM vectors.
    write_yolo_item(&ds_dir, "train", "a.png", 128, 128, [20, 40, 60], Some("0 0.15 0.15 0.20 0.20\n"));
    write_yolo_item(&ds_dir, "train", "b.png", 128, 128, [200, 180, 160], Some("0 0.75 0.75 0.45 0.45\n"));
    let ds = load_train_split(&ds_dir);

    let uniform = |v: [f32; 4]| {
        let mut out = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            out.extend_from_slice(&v);
        }
        out
    };
    let bank_both = tmp.join("vfm_both");
    write_fvfm_bank(
        &bank_both,
        4,
        4,
        4,
        1.0 / 64.0,
        &[("a.png", uniform([1.0, 0.0, 0.0, 0.0])), ("b.png", uniform([0.0, 1.0, 0.0, 0.0]))],
    );
    let bank_only_a = tmp.join("vfm_a");
    write_fvfm_bank(&bank_only_a, 4, 4, 4, 1.0 / 64.0, &[("a.png", uniform([1.0, 0.0, 0.0, 0.0]))]);
    let bank_none = tmp.join("vfm_none");
    write_fvfm_bank(&bank_none, 4, 4, 4, 1.0 / 64.0, &[("other.png", uniform([0.0, 0.0, 1.0, 0.0]))]);

    let store_both = Arc::new(VfmStore::open(&bank_both).unwrap());
    let store_a = Arc::new(VfmStore::open(&bank_only_a).unwrap());
    let store_none = Arc::new(VfmStore::open(&bank_none).unwrap());

    // 1. Mixup: search deterministic seeds until sample 0 mixes with sample 1 (a + b).
    let mix_aug = AugmentConfig {
        mosaic: 0.0,
        mixup: 1.0,
        copy_paste: 0.0,
        hsv: [0.0; 3],
        degrees: 0.0,
        translate: 0.0,
        scale: 0.0,
        shear: 0.0,
        fliplr: 0.0,
        flipud: 0.0,
        ..AugmentConfig::default()
    };
    let tf = TrainTransform::train(128, mix_aug, 0, 10);
    let mut verified_both_mix = false;
    for seed in 0..32u64 {
        let mut r1 = Rng::new(seed);
        let (_, vb) =
            tf.apply_dataset_with_vfm([128, 128], ds.as_ref(), 0, store_both.as_ref(), &mut r1).unwrap();
        // When donor == 1 ("b.png"), ch0 and ch1 are both strictly positive and L2-normalized.
        if vb.target[0] > 0.1 && vb.target[16] > 0.1 {
            assert!(vb.mask.iter().all(|&m| m == 1.0));
            for cell in 0..16 {
                let c0 = vb.target[cell];
                let c1 = vb.target[16 + cell];
                let c2 = vb.target[32 + cell];
                let c3 = vb.target[48 + cell];
                assert!((c0 * c0 + c1 * c1 - 1.0).abs() < 1e-5);
                assert!(c2 == 0.0 && c3 == 0.0);
            }
            // Same seed with only "a.png" in store keeps pure [1, 0, 0, 0] with mask == 1.0!
            let mut r2 = Rng::new(seed);
            let (_, va) =
                tf.apply_dataset_with_vfm([128, 128], ds.as_ref(), 0, store_a.as_ref(), &mut r2).unwrap();
            assert!(va.mask.iter().all(|&m| m == 1.0));
            assert!((va.target[0] - 1.0).abs() < 1e-5 && va.target[16].abs() < 1e-5);

            // Same seed with neither image in store yields mask == 0.0 and all zeros!
            let mut r3 = Rng::new(seed);
            let (_, vn) =
                tf.apply_dataset_with_vfm([128, 128], ds.as_ref(), 0, store_none.as_ref(), &mut r3).unwrap();
            assert!(vn.mask.iter().all(|&m| m == 0.0));
            assert!(vn.target.iter().all(|&x| x == 0.0));

            verified_both_mix = true;
            break;
        }
    }
    assert!(verified_both_mix, "expected mixup to pick distinct donor within 32 seeds");

    // 2. Copy-paste: box from `b.png` pasted onto bottom-right of `a.png` transfers `b.png`'s VFM vector
    //    (or masks it out when `b.png` is missing from `VfmStore`).
    let cp_aug = AugmentConfig {
        mosaic: 0.0,
        mixup: 0.0,
        copy_paste: 1.0,
        hsv: [0.0; 3],
        degrees: 0.0,
        translate: 0.0,
        scale: 0.0,
        shear: 0.0,
        fliplr: 0.0,
        flipud: 0.0,
        ..AugmentConfig::default()
    };
    let tf_cp = TrainTransform::train(128, cp_aug, 0, 10);
    let mut verified_cp = false;
    for seed in 0..32u64 {
        let mut r1 = Rng::new(seed);
        let (tr, vb) =
            tf_cp.apply_dataset_with_vfm([128, 128], ds.as_ref(), 0, store_both.as_ref(), &mut r1).unwrap();
        let pasted_cells: Vec<usize> = (0..16).filter(|&cell| vb.target[16 + cell] > 0.9).collect();
        if !pasted_cells.is_empty() && pasted_cells.len() < 16 {
            // Every cell whose VFM switched to `b.png` must have `b.png`'s RGB `[200, 180, 160]` at its center,
            // and every unpasted cell must keep `a.png`'s `[1, 0, 0, 0]` and RGB `[20, 40, 60]`.
            let mut r2 = Rng::new(seed);
            let (_, va) =
                tf_cp.apply_dataset_with_vfm([128, 128], ds.as_ref(), 0, store_a.as_ref(), &mut r2).unwrap();
            for gy in 0..4 {
                for gx in 0..4 {
                    let cell = gy * 4 + gx;
                    let px = gx * 32 + 16;
                    let py = gy * 32 + 16;
                    let rgb_idx = (py * 128 + px) * 3;
                    let r_px = tr.sample.image.data[rgb_idx];
                    if pasted_cells.contains(&cell) {
                        assert_eq!(r_px, 200, "pasted VFM cell ({gy},{gx}) must match donor RGB");
                        assert!(vb.target[cell].abs() < 1e-5 && (vb.target[16 + cell] - 1.0).abs() < 1e-5);
                        assert_eq!(va.mask[cell], 0.0, "missing donor paste must clear mask");
                        assert!(va.target[cell] == 0.0 && va.target[16 + cell] == 0.0);
                    } else {
                        assert_eq!(r_px, 20, "unpasted VFM cell ({gy},{gx}) must match base RGB");
                        assert!((vb.target[cell] - 1.0).abs() < 1e-5 && vb.target[16 + cell].abs() < 1e-5);
                        assert_eq!(va.mask[cell], 1.0);
                        assert!((va.target[cell] - 1.0).abs() < 1e-5);
                    }
                }
            }
            verified_cp = true;
            break;
        }
    }
    assert!(verified_cp, "expected copy_paste to paste donor b onto a within 32 seeds");
}

#[test]
fn multi_scale_480_640_800_and_multi_dir_vfm_store() {
    let tmp = TempDir::new("vfm-multiscale-multidir");
    let ds_dir = tmp.join("ds");
    write(&ds_dir.join("data.yaml"), "path: .\ntrain: images/train\nnames:\n  0: obj\n");
    // 6 images across 2 VFM banks + 1 intentionally missing from both banks.
    for i in 0..6 {
        write_yolo_item(
            &ds_dir,
            "train",
            &format!("im{i}.png"),
            128,
            128,
            [(i * 35) as u8, 100, 180],
            Some("0 0.5 0.5 0.4 0.4\n"),
        );
    }
    let bank_a = tmp.join("bank_a");
    let bank_b = tmp.join("bank_b");
    let bank_bad = tmp.join("bank_bad");
    write_fvfm_bank(
        &bank_a,
        4,
        4,
        4,
        1.0 / 64.0,
        &[
            ("train2017/im0.png", linear_uv_feature(4, 4, 0.125)),
            ("im1.png", linear_uv_feature(4, 4, 0.25)),
            ("im2.png", linear_uv_feature(4, 4, 0.375)),
        ],
    );
    write_fvfm_bank(
        &bank_b,
        4,
        4,
        4,
        1.0 / 64.0,
        &[
            ("unlabeled2017/im3.png", linear_uv_feature(4, 4, 0.5)),
            ("im4.png", linear_uv_feature(4, 4, 0.625)),
        ],
    );
    write_fvfm_bank(&bank_bad, 4, 4, 8, 1.0 / 64.0, &[("im5.png", vec![0.0; 4 * 4 * 8])]);

    // Multi-dir with mismatched channels fails cleanly.
    let bad_spec = format!("{},{}", bank_a.display(), bank_bad.display());
    assert!(VfmStore::open_spec(&bad_spec).is_err());

    let spec = format!("{},{}", bank_a.display(), bank_b.display());
    let store = Arc::new(VfmStore::open_spec(&spec).unwrap());
    assert_eq!(store.len(), 5);
    assert!(store.lookup_name("im0.png").is_some()); // basename match from `train2017/im0.png`
    assert!(store.lookup_name("im3.png").is_some()); // basename match from `unlabeled2017/im3.png`
    assert!(store.lookup_name("im5.png").is_none()); // missing image allowed cleanly

    let ds = load_train_split(&ds_dir);

    // Non-stride-32 imgsz rejected when VFM is enabled.
    let bad_loader = DataLoader::new(
        ds.clone(),
        LoaderConfig {
            batch_size: 2,
            imgsz: 48,
            workers: 0,
            augment: Some(AugmentConfig::none()),
            vfm: Some(store.clone()),
            ..LoaderConfig::default()
        },
    );
    assert!(bad_loader.is_err());

    // Multi-scale around 640 with multi_scale = 0.25 covers [480, 800] (P5 grids 15x15..25x25).
    let make = |workers| {
        DataLoader::new(
            ds.clone(),
            LoaderConfig {
                batch_size: 2,
                imgsz: 640,
                workers,
                shuffle: false,
                seed: 7,
                augment: Some(AugmentConfig::none()),
                multi_scale: 0.25,
                multi_scale_interval: 1,
                vfm: Some(store.clone()),
                ..LoaderConfig::default()
            },
        )
        .unwrap()
    };
    let mut seen_p5 = std::collections::BTreeSet::new();
    let mut saw_missing_slot = false;
    for ep in 0..4u32 {
        let w0: Vec<_> = make(0).epoch(ep).map(|b| b.unwrap()).collect();
        let w2: Vec<_> = make(2).epoch(ep).map(|b| b.unwrap()).collect();
        assert_eq!(w0, w2, "multi-scale VFM must be bit-identical across workers (epoch {ep})");
        for batch in &w0 {
            let [n, _, h, w] = batch.shape;
            assert_eq!(h % 32, 0);
            assert_eq!(w % 32, 0);
            let (ph, pw) = (h / 32, w / 32);
            seen_p5.insert((ph, pw));
            assert_eq!(batch.vfm_shape, Some([n, 4, ph, pw]));
            let tgt = batch.vfm_target.as_ref().unwrap();
            let msk = batch.vfm_mask.as_ref().unwrap();
            assert_eq!(tgt.len(), n * 4 * ph * pw);
            assert_eq!(msk.len(), n * ph * pw);
            for slot in 0..n {
                let slice = &msk[slot * ph * pw..(slot + 1) * ph * pw];
                if batch.meta[slot].index == 5 {
                    assert!(slice.iter().all(|&m| m == 0.0), "missing image must have all-zero mask");
                    saw_missing_slot = true;
                } else {
                    assert!(slice.iter().all(|&m| m == 1.0), "square known image must have full valid mask");
                }
            }
        }
    }
    assert!(seen_p5.len() >= 3, "expected multiple multi-scale P5 grid sizes, saw {seen_p5:?}");
    assert!(saw_missing_slot, "expected to observe missing image slot with zero mask");
}
