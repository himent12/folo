//! Integration tests for `.fvfm` feature banks and exact augmentation-aligned bilinear VFM warping.

#[path = "../common/mod.rs"]
mod common;
mod dual_scale;

use std::path::Path;
use std::sync::Arc;

use common::loader::loader_cfg;
use common::{TempDir, save_img, write, write_yolo_item};
use folo_data::vfm::VfmStore;
use folo_data::{
    AugmentConfig, Batch, DataLoader, Dataset, Image, ImageFormat, LoaderConfig, Rng, TrainTransform, open,
};

pub(crate) fn init_ds(tmp: &TempDir) -> std::path::PathBuf {
    let dir = tmp.join("ds");
    write(&dir.join("data.yaml"), "path: .\ntrain: images/train\nnames:\n  0: obj\n");
    dir
}

/// Write the fixture's square HWC grids in the quantized FVFM format.
fn write_fvfm_bank(dir: &Path, side: usize, channels: usize, records: &[(&str, Vec<f32>)]) {
    let (scale, elem_count) = (1.0f32 / 64.0, side * side * channels);
    let record_bytes = 4 + elem_count;
    let mut bin = Vec::with_capacity(records.len() * record_bytes);
    let mut files = Vec::with_capacity(records.len());
    for (name, vals) in records {
        assert_eq!(vals.len(), elem_count);
        bin.extend_from_slice(&scale.to_le_bytes());
        bin.extend(vals.iter().map(|&v| ((v / scale).round().clamp(-127.0, 127.0) as i8) as u8));
        files.push(*name);
    }
    let meta = serde_json::json!({
        "version": 1, "model": "vit_large_patch14_reg4_dinov2.lvd142m", "license": "Apache-2.0",
        "grid_h": side, "grid_w": side, "channels": channels, "dtype": "i8", "layout": "hwc",
        "count": files.len(), "record_bytes": record_bytes, "files": files,
    });
    write(&dir.join("meta.json"), serde_json::to_vec_pretty(&meta).unwrap());
    write(&dir.join("features.bin"), bin);
}

/// Builds an exact dyadic HWC feature map `[0.5, u, v, id_val]` (`scale = 1/64` is exact for pow2 `<= 8`).
fn linear_uv_feature(gh: usize, gw: usize, id_val: f32) -> Vec<f32> {
    (0..gh)
        .flat_map(|gy| {
            let v = (gy as f32 + 0.5) / gh as f32;
            (0..gw).flat_map(move |gx| [0.5, (gx as f32 + 0.5) / gw as f32, v, id_val])
        })
        .collect()
}

/// Paints an RGB image encoding `(u, v, id_byte)` in `(R, G, B)` for direct pixel-to-VFM alignment checks.
fn uv_rgb_image(w: u32, h: u32, id_byte: u8) -> Image {
    let data = (0..h)
        .flat_map(|y| {
            let g = (((y as f32 + 0.5) / h as f32) * 255.0).round().clamp(0.0, 255.0) as u8;
            (0..w).flat_map(move |x| {
                [(((x as f32 + 0.5) / w as f32) * 255.0).round().clamp(0.0, 255.0) as u8, g, id_byte]
            })
        })
        .collect();
    Image { width: w, height: h, data }
}

fn l2_norm4(x: [f32; 4]) -> [f32; 4] {
    let n = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    x.map(|v| v / n)
}

/// Write and open a quantized FVFM bank in `dir`.
fn open_bank(dir: &Path, side: usize, channels: usize, records: &[(&str, Vec<f32>)]) -> Arc<VfmStore> {
    write_fvfm_bank(dir, side, channels, records);
    Arc::new(VfmStore::open(dir).unwrap())
}

const DONOR_IDS: [u8; 4] = [32, 96, 160, 224];

fn geometry_only() -> AugmentConfig {
    AugmentConfig { close_mosaic: 10, ..AugmentConfig::none() }
}

fn mosaic() -> AugmentConfig {
    AugmentConfig { mosaic: 1.0, translate: 0.1, scale: 0.2, fliplr: 0.5, ..geometry_only() }
}

fn first_batch(ds: &Arc<dyn Dataset>, cfg: LoaderConfig) -> Batch {
    DataLoader::new(ds.clone(), cfg).unwrap().epoch(0).next().unwrap().unwrap()
}

struct Grid<'a> {
    target: &'a [f32],
    mask: &'a [f32],
    side: usize,
}

impl Grid<'_> {
    fn cell(&self, slot: usize, y: usize, x: usize) -> (f32, [f32; 4]) {
        let (area, index) = (self.side * self.side, y * self.side + x);
        (
            self.mask[slot * area + index],
            std::array::from_fn(|ch| self.target[(4 * slot + ch) * area + index]),
        )
    }

    fn assert_letterbox(&self, slot: usize, original: [u32; 2], id: f32) {
        let wide = original == [256, 128];
        assert!(wide || original == [128, 256]);
        let n = self.side;
        let normal = |i| (i as f32 + 0.5) / n as f32;
        let padded = |i| ((i as f32 + 0.5) * (128 / n) as f32 - 32.0) / 64.0;
        for y in 0..n {
            for x in 0..n {
                let (mask, got) = self.cell(slot, y, x);
                let short_axis = if wide { y } else { x };
                if !(n / 4..3 * n / 4).contains(&short_axis) {
                    assert_eq!((mask, got), (0.0, [0.0; 4]), "{original:?} padding ({y},{x})");
                    continue;
                }
                assert_eq!(mask, 1.0, "{original:?} active ({y},{x})");
                let (u, v) = if wide { (normal(x), padded(y)) } else { (padded(x), normal(y)) };
                let want = l2_norm4([0.5, u, v, id]);
                assert!(
                    got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-5),
                    "{original:?} ({y},{x}): got {got:?} want {want:?}"
                );
            }
        }
    }

    fn assert_flip(&self, other: &Grid<'_>, lr: bool, ud: bool) {
        for y in 0..self.side {
            for x in 0..self.side {
                let (sy, sx) =
                    (if ud { self.side - 1 - y } else { y }, if lr { self.side - 1 - x } else { x });
                assert_eq!(other.cell(0, y, x), self.cell(0, sy, sx), "flip ({lr},{ud}) at ({y},{x})");
            }
        }
    }
}

fn p5(batch: &Batch, side: usize) -> Grid<'_> {
    assert_eq!(batch.vfm_shape, Some([batch.shape[0], 4, side, side]));
    Grid { target: batch.vfm_target.as_ref().unwrap(), mask: batch.vfm_mask.as_ref().unwrap(), side }
}

fn p4(batch: &Batch, side: usize) -> Grid<'_> {
    assert_eq!(batch.vfm_p4_shape, Some([batch.shape[0], 4, side, side]));
    Grid { target: batch.vfm_p4_target.as_ref().unwrap(), mask: batch.vfm_p4_mask.as_ref().unwrap(), side }
}

fn flipped_batch(ds: &Arc<dyn Dataset>, store: &Arc<VfmStore>, dual: bool, lr: bool, ud: bool) -> Batch {
    let (bs, seed, degrees) = if dual { (2, 23, 15.0) } else { (1, 19, 12.0) };
    let aug = AugmentConfig {
        degrees,
        translate: 0.18,
        scale: 0.2,
        fliplr: f32::from(lr),
        flipud: f32::from(ud),
        ..geometry_only()
    };
    first_batch(
        ds,
        LoaderConfig {
            shuffle: false,
            vfm: Some(store.clone()),
            vfm_p4: dual,
            ..loader_cfg(bs, 128, 0, seed, Some(aug))
        },
    )
}

fn affine_batch(
    ds: &Arc<dyn Dataset>,
    aug: AugmentConfig,
    workers: usize,
    vfm: Option<Arc<VfmStore>>,
    vfm_p4: bool,
) -> Batch {
    first_batch(ds, LoaderConfig { shuffle: true, vfm, vfm_p4, ..loader_cfg(4, 160, workers, 42, Some(aug)) })
}

fn assert_warp(batch: &Batch, grid: Grid<'_>, label: &str, stride: usize, minimum: usize) {
    let (mut checked, mut saw_masked) = (0, false);
    for b in 0..4 {
        let rgb = |x: usize, y: usize| -> [f32; 3] {
            std::array::from_fn(|c| batch.images[(b * 3 + c) * 160 * 160 + y * 160 + x])
        };
        for gy in 0..grid.side {
            for gx in 0..grid.side {
                let (mask, fv) = grid.cell(b, gy, gx);
                if mask == 0.0 {
                    saw_masked = true;
                    assert_eq!(fv, [0.0; 4], "{label}: masked cell must be zero");
                    continue;
                }
                assert_eq!(mask, 1.0);
                assert!((fv.iter().map(|x| x * x).sum::<f32>().sqrt() - 1.0).abs() < 1e-5, "{label}: norm");
                let inv_scale = 0.5 / fv[0];
                let (u, v, id) = (fv[1] * inv_scale, fv[2] * inv_scale, fv[3] * inv_scale);
                let (px, py) = (gx * stride + stride / 2, gy * stride + stride / 2);
                let [r, g, blue] = rgb(px, py);
                if stride == 16
                    && (py - 1..=py + 1).any(|y| {
                        (px - 1..=px + 1).any(|x| {
                            let [nr, ng, nb] = rgb(x, y);
                            (nr - r).abs() > 0.04 || (ng - g).abs() > 0.04 || (nb - blue).abs() > 0.015
                        })
                    })
                {
                    continue;
                }
                let distance = |i: usize| (DONOR_IDS[i] as f32 / 255.0 - blue).abs();
                let nearest = (0..4).min_by(|&a, &b| distance(a).total_cmp(&distance(b))).unwrap();
                if distance(nearest) > 0.02 || !(0.08..=0.92).contains(&r) || !(0.08..=0.92).contains(&g) {
                    continue;
                }
                let want_id = (nearest + 1) as f32 / 8.0;
                assert!(
                    (id - want_id).abs() < 1e-4 && (u - r).abs() < 0.025 && (v - g).abs() < 0.025,
                    "{label} b={b} ({gy},{gx}): vfm=({u:.3},{v:.3},id={id}) want=({r:.3},{g:.3},id={want_id})"
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= minimum, "{label}: expected >= {minimum} interior cells, got {checked}");
    if label == "non-mosaic-affine" {
        assert!(saw_masked, "rotated/translated non-mosaic affine must produce masked OOB cells");
    }
}

fn donor_bank(tmp: &TempDir, specs: [(u32, u32, &str); 4]) -> Arc<VfmStore> {
    let dir = tmp.join("ds");
    let names = ["img0.png", "img1.png", "img2.png", "img3.png"];
    let records: [_; 4] = std::array::from_fn(|i| {
        let (w, h, label) = specs[i];
        save_img(
            &uv_rgb_image(w, h, DONOR_IDS[i]),
            &dir.join(format!("images/train/{}", names[i])),
            ImageFormat::Png,
        );
        write(&dir.join(format!("labels/train/img{i}.txt")), label);
        (names[i], linear_uv_feature(8, 8, (i + 1) as f32 / 8.0))
    });
    open_bank(&tmp.join("vfm"), 8, 4, &records)
}

fn letterboxed(ds: &Arc<dyn Dataset>, store: &Arc<VfmStore>, batch_size: usize, vfm_p4: bool) -> Batch {
    first_batch(
        ds,
        LoaderConfig {
            shuffle: false,
            vfm: Some(store.clone()),
            vfm_p4,
            ..loader_cfg(batch_size, 128, 0, 0, Some(AugmentConfig::none()))
        },
    )
}

fn multiscale_epoch(
    ds: &Arc<dyn Dataset>,
    store: &Arc<VfmStore>,
    imgsz: u32,
    seed: u64,
    vfm_p4: bool,
    epoch: u32,
) -> Vec<Batch> {
    let load = |workers| {
        let cfg = LoaderConfig {
            shuffle: false,
            multi_scale: 0.25,
            multi_scale_interval: 1,
            vfm: Some(store.clone()),
            vfm_p4,
            ..loader_cfg(2, imgsz, workers, seed, Some(AugmentConfig::none()))
        };
        DataLoader::new(ds.clone(), cfg).unwrap().epoch(epoch).map(|b| b.unwrap()).collect::<Vec<_>>()
    };
    let batches = load(0);
    assert_eq!(batches, load(2), "multi-scale VFM worker parity (P4={vfm_p4}, epoch {epoch})");
    batches
}

fn load_train_split(root: &Path) -> Arc<dyn Dataset> {
    Arc::new(open(root).unwrap().train)
}

#[test]
fn letterbox_alignment_square_and_non_square_padding_mask() {
    let tmp = TempDir::new("vfm-letterbox");
    let ds_dir = init_ds(&tmp);
    for (name, w, h, id) in [("wide", 256, 128, 60), ("tall", 128, 256, 180)] {
        save_img(&uv_rgb_image(w, h, id), &ds_dir.join(format!("images/train/{name}.png")), ImageFormat::Png);
        write(&ds_dir.join(format!("labels/train/{name}.txt")), "0 0.5 0.5 0.4 0.4\n");
    }
    let store = open_bank(
        &tmp.join("vfm"),
        4,
        4,
        &[("wide.png", linear_uv_feature(4, 4, 0.25)), ("tall.png", linear_uv_feature(4, 4, 0.75))],
    );
    let batch = letterboxed(&load_train_split(&ds_dir), &store, 2, false);
    let grid = p5(&batch, 4);
    for (slot, meta) in batch.meta.iter().enumerate().take(2) {
        grid.assert_letterbox(slot, meta.orig_size, if meta.orig_size == [256, 128] { 0.25 } else { 0.75 });
    }
}

#[test]
fn fliplr_and_flipud_mirror_vfm_grid_and_mask_bit_exact() {
    let tmp = TempDir::new("vfm-flips");
    let ds_dir = init_ds(&tmp);
    save_img(&uv_rgb_image(128, 128, 80), &ds_dir.join("images/train/a.png"), ImageFormat::Png);
    write(&ds_dir.join("labels/train/a.txt"), "0 0.3 0.4 0.2 0.2\n");
    let store = open_bank(&tmp.join("vfm"), 4, 4, &[("a.png", linear_uv_feature(4, 4, 0.5))]);
    let ds = load_train_split(&ds_dir);
    let base = flipped_batch(&ds, &store, false, false, false);
    for (lr, ud) in [(true, false), (false, true), (true, true)] {
        p5(&base, 4).assert_flip(&p5(&flipped_batch(&ds, &store, false, lr, ud), 4), lr, ud);
    }
}

#[test]
fn random_affine_and_mosaic4_match_warped_rgb_coordinates_and_worker_determinism() {
    let tmp = TempDir::new("vfm-affine-mosaic");
    let ds_dir = init_ds(&tmp);
    let store = donor_bank(&tmp, [(160, 160, "0 0.5 0.5 0.3 0.3\n"); 4]);
    let ds = load_train_split(&ds_dir);

    for (label, aug) in [
        (
            "non-mosaic-affine",
            AugmentConfig {
                degrees: 25.0,
                translate: 0.15,
                scale: 0.25,
                shear: 6.0,
                fliplr: 0.5,
                ..geometry_only()
            },
        ),
        ("mosaic-axis-aligned", mosaic()),
        ("mosaic-rotated", AugmentConfig { degrees: 20.0, shear: 4.0, flipud: 0.5, ..mosaic() }),
    ] {
        let (b_plain, b_w0, b_w2) = (
            affine_batch(&ds, aug, 0, None, false),
            affine_batch(&ds, aug, 0, Some(store.clone()), false),
            affine_batch(&ds, aug, 2, Some(store.clone()), false),
        );
        assert_eq!(
            (&b_w0.images, &b_w0.targets, &b_w0.meta),
            (&b_plain.images, &b_plain.targets, &b_plain.meta),
            "{label}"
        );
        assert!(b_plain.vfm_target.is_none() && b_plain.vfm_mask.is_none() && b_plain.vfm_shape.is_none());
        assert_eq!(
            (&b_w0.vfm_target, &b_w0.vfm_mask),
            (&b_w2.vfm_target, &b_w2.vfm_mask),
            "{label}: workers"
        );
        assert_warp(&b_w0, p5(&b_w0, 5), label, 32, 15);
    }
}

#[test]
fn mixup_and_copy_paste_vfm_blending_and_missing_donor_masking() {
    let tmp = TempDir::new("vfm-mixup-cp");
    let ds_dir = init_ds(&tmp);
    write_yolo_item(&ds_dir, "train", "a.png", 128, 128, [20, 40, 60], Some("0 0.15 0.15 0.20 0.20\n"));
    write_yolo_item(&ds_dir, "train", "b.png", 128, 128, [200, 180, 160], Some("0 0.75 0.75 0.45 0.45\n"));
    let ds = load_train_split(&ds_dir);

    let uniform = |v: [f32; 4]| v.repeat(16);
    let bank = |sub, recs: &[(&str, Vec<f32>)]| open_bank(&tmp.join(sub), 4, 4, recs);
    let store_both = bank(
        "vfm_both",
        &[("a.png", uniform([1.0, 0.0, 0.0, 0.0])), ("b.png", uniform([0.0, 1.0, 0.0, 0.0]))],
    );
    let store_a = bank("vfm_a", &[("a.png", uniform([1.0, 0.0, 0.0, 0.0]))]);
    let store_none = bank("vfm_none", &[("other.png", uniform([0.0, 0.0, 1.0, 0.0]))]);

    // 1. Mixup blending & missing donor fallback.
    let tf = TrainTransform::train(128, AugmentConfig { mixup: 1.0, ..geometry_only() }, 0, 10);
    let apply = |t: &TrainTransform, st: &VfmStore, seed| {
        t.apply_dataset_with_vfm([128, 128], ds.as_ref(), 0, st, &mut Rng::new(seed)).unwrap()
    };
    let mut verified_both_mix = false;
    for seed in 0..32u64 {
        let (_, vb) = apply(&tf, &store_both, seed);
        if vb.target[0] > 0.1 && vb.target[16] > 0.1 {
            assert!(vb.mask.iter().all(|&m| m == 1.0));
            for c in 0..16 {
                assert!((vb.target[c].powi(2) + vb.target[16 + c].powi(2) - 1.0).abs() < 1e-5);
                assert!(vb.target[32 + c] == 0.0 && vb.target[48 + c] == 0.0);
            }
            let (_, va) = apply(&tf, &store_a, seed);
            assert!(
                va.mask.iter().all(|&m| m == 1.0)
                    && (va.target[0] - 1.0).abs() < 1e-5
                    && va.target[16].abs() < 1e-5
            );
            let (_, vn) = apply(&tf, &store_none, seed);
            assert!(vn.mask.iter().all(|&m| m == 0.0) && vn.target.iter().all(|&x| x == 0.0));
            verified_both_mix = true;
            break;
        }
    }
    assert!(verified_both_mix, "expected mixup to pick distinct donor within 32 seeds");

    // 2. Copy-paste VFM transfer & missing donor masking.
    let tf_cp = TrainTransform::train(128, AugmentConfig { copy_paste: 1.0, ..geometry_only() }, 0, 10);
    let mut verified_cp = false;
    for seed in 0..32u64 {
        let (tr, vb) = apply(&tf_cp, &store_both, seed);
        let pasted: Vec<usize> = (0..16).filter(|&cell| vb.target[16 + cell] > 0.9).collect();
        if !pasted.is_empty() && pasted.len() < 16 {
            let (_, va) = apply(&tf_cp, &store_a, seed);
            for gy in 0..4 {
                for gx in 0..4 {
                    let cell = gy * 4 + gx;
                    let r_px = tr.sample.image.data[((gy * 32 + 16) * 128 + gx * 32 + 16) * 3];
                    if pasted.contains(&cell) {
                        assert_eq!(
                            (r_px, va.mask[cell], va.target[cell], va.target[16 + cell]),
                            (200, 0.0, 0.0, 0.0)
                        );
                        assert!(vb.target[cell].abs() < 1e-5 && (vb.target[16 + cell] - 1.0).abs() < 1e-5);
                    } else {
                        assert_eq!((r_px, va.mask[cell]), (20, 1.0));
                        assert!(
                            (vb.target[cell] - 1.0).abs() < 1e-5
                                && vb.target[16 + cell].abs() < 1e-5
                                && (va.target[cell] - 1.0).abs() < 1e-5
                        );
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
    let ds_dir = init_ds(&tmp);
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
    let (bank_a, bank_b, bank_bad) = (tmp.join("bank_a"), tmp.join("bank_b"), tmp.join("bank_bad"));
    write_fvfm_bank(
        &bank_a,
        4,
        4,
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
        &[
            ("unlabeled2017/im3.png", linear_uv_feature(4, 4, 0.5)),
            ("im4.png", linear_uv_feature(4, 4, 0.625)),
        ],
    );
    write_fvfm_bank(&bank_bad, 4, 8, &[("im5.png", vec![0.0; 4 * 4 * 8])]);

    assert!(VfmStore::open_spec(&format!("{},{}", bank_a.display(), bank_bad.display())).is_err());
    let store = Arc::new(VfmStore::open_spec(&format!("{},{}", bank_a.display(), bank_b.display())).unwrap());
    assert_eq!(store.len(), 5);
    assert!(
        store.lookup_name("im0.png").is_some()
            && store.lookup_name("im3.png").is_some()
            && store.lookup_name("im5.png").is_none()
    );

    let ds = load_train_split(&ds_dir);
    assert!(
        DataLoader::new(
            ds.clone(),
            LoaderConfig { vfm: Some(store.clone()), ..loader_cfg(2, 48, 0, 0, Some(AugmentConfig::none())) },
        )
        .is_err()
    );

    let (mut seen_p5, mut saw_missing_slot) = (std::collections::BTreeSet::new(), false);
    for ep in 0..4u32 {
        for batch in &multiscale_epoch(&ds, &store, 640, 7, false, ep) {
            let [n, _, h, w] = batch.shape;
            assert!(h % 32 == 0 && w % 32 == 0);
            let (ph, pw) = (h / 32, w / 32);
            seen_p5.insert((ph, pw));
            assert_eq!(batch.vfm_shape, Some([n, 4, ph, pw]));
            let (tgt, msk) = (batch.vfm_target.as_ref().unwrap(), batch.vfm_mask.as_ref().unwrap());
            assert_eq!((tgt.len(), msk.len()), (n * 4 * ph * pw, n * ph * pw));
            for slot in 0..n {
                let want = if batch.meta[slot].index == 5 {
                    saw_missing_slot = true;
                    0.0
                } else {
                    1.0
                };
                assert!(msk[slot * ph * pw..(slot + 1) * ph * pw].iter().all(|&m| m == want));
            }
        }
    }
    assert!(seen_p5.len() >= 3 && saw_missing_slot, "seen_p5={seen_p5:?}");
}

#[test]
fn multiscale_vfm_pyramid_resamples_the_same_bank_at_each_cell_center() {
    let tmp = TempDir::new("vfm-pyramid");
    let root = init_ds(&tmp);
    write_yolo_item(&root, "train", "grid.png", 128, 128, [0; 3], Some("0 0.5 0.5 0.5 0.5\n"));
    let ds = load_train_split(&root);
    let bank = open_bank(&tmp.join("vfm"), 8, 4, &[("grid.png", linear_uv_feature(8, 8, 0.25))]);
    let cfg = LoaderConfig {
        vfm_p3: true,
        vfm_p4: true,
        multi_scale: 0.25,
        shuffle: false,
        ..loader_cfg(1, 640, 2, 13, Some(AugmentConfig::none()))
    };
    assert!(DataLoader::new(ds.clone(), LoaderConfig { vfm_p4: false, ..cfg.clone() }).is_err());
    let loader = DataLoader::new(ds, LoaderConfig { vfm: Some(bank), ..cfg }).unwrap();
    for side in [480, 640, 768, 800] {
        let epoch = (0..256).find(|&e| folo_data::multi_scale_imgsz(640, 0.25, 13, e, 0) == side).unwrap();
        let batch = loader.epoch(epoch).next().unwrap().unwrap();
        let side = side as usize;
        assert_eq!(batch.shape, [1, 3, side, side]);
        for (stride, shape, target, mask) in [
            (32, batch.vfm_shape, batch.vfm_target, batch.vfm_mask),
            (16, batch.vfm_p4_shape, batch.vfm_p4_target, batch.vfm_p4_mask),
            (8, batch.vfm_p3_shape, batch.vfm_p3_target, batch.vfm_p3_mask),
        ] {
            let n = side / stride;
            assert_eq!(shape, Some([1, 4, n, n]));
            let grid = Grid { target: &target.unwrap(), mask: &mask.unwrap(), side: n };
            assert_eq!((grid.target.len(), grid.mask.len()), (4 * n * n, n * n));
            let coord = |i| ((i as f32 + 0.5) / n as f32).clamp(0.0625, 0.9375);
            for y in 0..n {
                for x in 0..n {
                    let (valid, got) = grid.cell(0, y, x);
                    let want = l2_norm4([0.5, coord(x), coord(y), 0.25]);
                    assert_eq!(valid, 1.0);
                    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5));
                }
            }
        }
    }
}
