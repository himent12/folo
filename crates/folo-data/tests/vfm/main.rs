//! Integration tests for `.fvfm` feature banks and exact augmentation-aligned bilinear VFM warping.

#[path = "../common/mod.rs"]
mod common;
mod dual_scale;

use std::path::Path;
use std::sync::Arc;

use common::loader::{assert_workers_parity, first_batch, loader_cfg};
use common::{TempDir, save_img, write, write_yolo_item, xy_img};
use folo_data::vfm::VfmStore;
use folo_data::{
    AugmentConfig, Batch, DataLoader, Dataset, Image, ImageFormat, LoaderConfig, Rng, TrainTransform, open,
};

pub(crate) fn init_ds(tmp: &TempDir) -> std::path::PathBuf {
    let dir = tmp.join("ds");
    write(&dir.join("data.yaml"), "path: .\ntrain: images/train\nnames:\n  0: obj\n");
    dir
}

fn write_fvfm_bank(dir: &Path, side: usize, channels: usize, records: &[(&str, Vec<f32>)]) {
    let (scale, elem_count) = (1.0f32 / 64.0, side * side * channels);
    let record_bytes = 4 + elem_count;
    let (mut bin, mut files) =
        (Vec::with_capacity(records.len() * record_bytes), Vec::with_capacity(records.len()));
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

fn linear_uv_feature(gh: usize, gw: usize, id_val: f32) -> Vec<f32> {
    (0..gh)
        .flat_map(|gy| {
            let v = (gy as f32 + 0.5) / gh as f32;
            (0..gw).flat_map(move |gx| [0.5, (gx as f32 + 0.5) / gw as f32, v, id_val])
        })
        .collect()
}

fn uv_rgb_image(w: u32, h: u32, id_byte: u8) -> Image {
    let to_u8 = |i, n| (((i as f32 + 0.5) / n as f32) * 255.0).round().clamp(0.0, 255.0) as u8;
    xy_img(w, h, |x, y| [to_u8(x, w), to_u8(y, h), id_byte])
}

fn l2_norm4(x: [f32; 4]) -> [f32; 4] {
    let n = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    x.map(|v| v / n)
}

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
        let (wide, n) = (original == [256, 128], self.side);
        let (normal, padded) =
            (|i| (i as f32 + 0.5) / n as f32, |i| ((i as f32 + 0.5) * (128 / n) as f32 - 32.0) / 64.0);
        for y in 0..n {
            for x in 0..n {
                let (mask, got) = self.cell(slot, y, x);
                if !(n / 4..3 * n / 4).contains(&if wide { y } else { x }) {
                    assert_eq!((mask, got), (0.0, [0.0; 4]));
                    continue;
                }
                let (u, v) = if wide { (normal(x), padded(y)) } else { (padded(x), normal(y)) };
                assert!(
                    mask == 1.0
                        && got.iter().zip(l2_norm4([0.5, u, v, id])).all(|(g, w)| (g - w).abs() < 1e-5)
                );
            }
        }
    }

    fn assert_flip(&self, other: &Grid<'_>, lr: bool, ud: bool) {
        for y in 0..self.side {
            for x in 0..self.side {
                assert_eq!(
                    other.cell(0, y, x),
                    self.cell(
                        0,
                        if ud { self.side - 1 - y } else { y },
                        if lr { self.side - 1 - x } else { x }
                    )
                );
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
    let aug = AugmentConfig {
        degrees: 12.0,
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
            ..loader_cfg(1, 128, 0, 19, Some(aug))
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
                    assert_eq!(fv, [0.0; 4]);
                    continue;
                }
                assert!(mask == 1.0 && (fv.iter().map(|x| x * x).sum::<f32>().sqrt() - 1.0).abs() < 1e-5);
                let inv = 0.5 / fv[0];
                let (u, v, id) = (fv[1] * inv, fv[2] * inv, fv[3] * inv);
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
                let dist = |i: usize| (DONOR_IDS[i] as f32 / 255.0 - blue).abs();
                let nearest = (0..4).min_by(|&a, &b| dist(a).total_cmp(&dist(b))).unwrap();
                if dist(nearest) > 0.02 || !(0.08..=0.92).contains(&r) || !(0.08..=0.92).contains(&g) {
                    continue;
                }
                assert!(
                    (id - (nearest + 1) as f32 / 8.0).abs() < 1e-4
                        && (u - r).abs() < 0.025
                        && (v - g).abs() < 0.025,
                    "{label}"
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= minimum && (label != "non-mosaic-affine" || saw_masked), "{label}: {checked}");
}

fn donor_bank(tmp: &TempDir, specs: [(u32, u32, &str); 4]) -> Arc<VfmStore> {
    let dir = tmp.join("ds");
    let names = ["img0.png", "img1.png", "img2.png", "img3.png"];
    let records: [_; 4] = std::array::from_fn(|i| {
        save_img(
            &uv_rgb_image(specs[i].0, specs[i].1, DONOR_IDS[i]),
            &dir.join(format!("images/train/{}", names[i])),
            ImageFormat::Png,
        );
        write(&dir.join(format!("labels/train/img{i}.txt")), specs[i].2);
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

fn load_train_split(root: &Path) -> Arc<dyn Dataset> {
    Arc::new(open(root).unwrap().train)
}

#[test]
fn letterbox_flips_affine_and_mosaic4_vfm_alignment() {
    let tmp = TempDir::new("vfm-geom");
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
    let ds = load_train_split(&ds_dir);
    let lb = letterboxed(&ds, &store, 2, false);
    for (slot, m) in lb.meta.iter().enumerate().take(2) {
        p5(&lb, 4).assert_letterbox(slot, m.orig_size, if m.orig_size == [256, 128] { 0.25 } else { 0.75 });
    }
    let base = flipped_batch(&ds, &store, false, false, false);
    for (lr, ud) in [(true, false), (false, true), (true, true)] {
        p5(&base, 4).assert_flip(&p5(&flipped_batch(&ds, &store, false, lr, ud), 4), lr, ud);
    }

    let t2 = TempDir::new("vfm-mosaic");
    let d2 = init_ds(&t2);
    let s2 = donor_bank(&t2, [(160, 160, "0 0.5 0.5 0.3 0.3\n"); 4]);
    let ds2 = load_train_split(&d2);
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
        ("mosaic-rotated", AugmentConfig { degrees: 20.0, shear: 4.0, flipud: 0.5, ..mosaic() }),
    ] {
        let (bp, b0, b2) = (
            affine_batch(&ds2, aug, 0, None, false),
            affine_batch(&ds2, aug, 0, Some(s2.clone()), false),
            affine_batch(&ds2, aug, 2, Some(s2.clone()), false),
        );
        assert_eq!((&b0.images, &b0.targets, &b0.meta), (&bp.images, &bp.targets, &bp.meta));
        assert!(bp.vfm_target.is_none() && (&b0.vfm_target, &b0.vfm_mask) == (&b2.vfm_target, &b2.vfm_mask));
        assert_warp(&b0, p5(&b0, 5), label, 32, 15);
    }
}

#[test]
fn mixup_copy_paste_multidir_and_multiscale_vfm_pyramid() {
    let tmp = TempDir::new("vfm-mix-ms");
    let ds_dir = init_ds(&tmp);
    write_yolo_item(&ds_dir, "train", "a.png", 128, 128, [20, 40, 60], Some("0 0.15 0.15 0.20 0.20\n"));
    write_yolo_item(&ds_dir, "train", "b.png", 128, 128, [200, 180, 160], Some("0 0.75 0.75 0.45 0.45\n"));
    let ds = load_train_split(&ds_dir);
    let uniform = |v: [f32; 4]| v.repeat(16);
    let store_both = open_bank(
        &tmp.join("vb"),
        4,
        4,
        &[("a.png", uniform([1.0, 0.0, 0.0, 0.0])), ("b.png", uniform([0.0, 1.0, 0.0, 0.0]))],
    );
    let store_a = open_bank(&tmp.join("va"), 4, 4, &[("a.png", uniform([1.0, 0.0, 0.0, 0.0]))]);
    let store_none = open_bank(&tmp.join("vn"), 4, 4, &[("other.png", uniform([0.0, 0.0, 1.0, 0.0]))]);
    let apply = |t: &TrainTransform, st: &VfmStore, seed| {
        t.apply_dataset_with_vfm([128, 128], ds.as_ref(), 0, st, &mut Rng::new(seed)).unwrap()
    };

    let tf_m = TrainTransform::train(128, AugmentConfig { mixup: 1.0, ..geometry_only() }, 0, 10);
    assert!((0..32u64).any(|seed| {
        let (_, vb) = apply(&tf_m, &store_both, seed);
        if vb.target[0] <= 0.1 || vb.target[16] <= 0.1 {
            return false;
        }
        assert!(
            vb.mask.iter().all(|&m| m == 1.0)
                && (0..16).all(|c| (vb.target[c].powi(2) + vb.target[16 + c].powi(2) - 1.0).abs() < 1e-5)
        );
        let (_, va) = apply(&tf_m, &store_a, seed);
        assert!(
            va.mask.iter().all(|&m| m == 1.0)
                && (va.target[0] - 1.0).abs() < 1e-5
                && va.target[16].abs() < 1e-5
        );
        let (_, vn) = apply(&tf_m, &store_none, seed);
        assert!(vn.mask.iter().all(|&m| m == 0.0) && vn.target.iter().all(|&x| x == 0.0));
        true
    }));

    let tf_cp = TrainTransform::train(128, AugmentConfig { copy_paste: 1.0, ..geometry_only() }, 0, 10);
    assert!((0..32u64).any(|seed| {
        let (tr, vb) = apply(&tf_cp, &store_both, seed);
        let pasted: Vec<usize> = (0..16).filter(|&cell| vb.target[16 + cell] > 0.9).collect();
        if pasted.is_empty() || pasted.len() == 16 {
            return false;
        }
        let (_, va) = apply(&tf_cp, &store_a, seed);
        for c in 0..16 {
            let r_px = tr.sample.image.data[(((c / 4) * 32 + 16) * 128 + (c % 4) * 32 + 16) * 3];
            if pasted.contains(&c) {
                assert_eq!((r_px, va.mask[c], va.target[c]), (200, 0.0, 0.0));
            } else {
                assert!(r_px == 20 && va.mask[c] == 1.0 && (va.target[c] - 1.0).abs() < 1e-5);
            }
        }
        true
    }));

    // Multi-dir store + missing-image masking + P3/P4/P5 multi-scale resampling.
    let t3 = TempDir::new("vfm-ms");
    let d3 = init_ds(&t3);
    for i in 0..4 {
        write_yolo_item(
            &d3,
            "train",
            &format!("im{i}.png"),
            128,
            128,
            [(i * 50) as u8, 100, 180],
            Some("0 0.5 0.5 0.4 0.4\n"),
        );
    }
    let (ba, bb, bbad) = (t3.join("ba"), t3.join("bb"), t3.join("bbad"));
    write_fvfm_bank(
        &ba,
        8,
        4,
        &[("train2017/im0.png", linear_uv_feature(8, 8, 0.25)), ("im1.png", linear_uv_feature(8, 8, 0.25))],
    );
    write_fvfm_bank(&bb, 8, 4, &[("unlabeled2017/im2.png", linear_uv_feature(8, 8, 0.25))]);
    write_fvfm_bank(&bbad, 8, 8, &[("im3.png", vec![0.0; 8 * 8 * 8])]);
    assert!(VfmStore::open_spec(&format!("{},{}", ba.display(), bbad.display())).is_err());
    let store = Arc::new(VfmStore::open_spec(&format!("{},{}", ba.display(), bb.display())).unwrap());
    assert!(
        store.len() == 3 && store.lookup_name("im0.png").is_some() && store.lookup_name("im3.png").is_none()
    );

    let ds3 = load_train_split(&d3);
    let bs = assert_workers_parity(
        &ds3,
        &LoaderConfig {
            shuffle: false,
            multi_scale: 0.25,
            multi_scale_interval: 1,
            vfm: Some(store.clone()),
            ..loader_cfg(2, 640, 0, 7, Some(AugmentConfig::none()))
        },
        &[2],
        0,
    );
    assert!(bs.iter().any(|b| b.meta.iter().enumerate().any(|(s, m)| m.index == 3
        && b.vfm_mask.as_ref().unwrap()[s * (b.shape[2] / 32) * (b.shape[3] / 32)] == 0.0)));

    let cfg = LoaderConfig {
        vfm_p3: true,
        vfm_p4: true,
        multi_scale: 0.25,
        shuffle: false,
        ..loader_cfg(1, 640, 2, 13, Some(AugmentConfig::none()))
    };
    assert!(DataLoader::new(ds3.clone(), LoaderConfig { vfm_p4: false, ..cfg.clone() }).is_err());
    let loader = DataLoader::new(ds3, LoaderConfig { vfm: Some(store), ..cfg }).unwrap();
    for side in [480u32, 800] {
        let ep = (0..256).find(|&e| folo_data::multi_scale_imgsz(640, 0.25, 13, e, 0) == side).unwrap();
        let batch = loader.epoch(ep).next().unwrap().unwrap();
        for (stride, shape, target, mask) in [
            (32, batch.vfm_shape, batch.vfm_target, batch.vfm_mask),
            (16, batch.vfm_p4_shape, batch.vfm_p4_target, batch.vfm_p4_mask),
            (8, batch.vfm_p3_shape, batch.vfm_p3_target, batch.vfm_p3_mask),
        ] {
            let n = side as usize / stride;
            assert_eq!(shape, Some([1, 4, n, n]));
            let g = Grid { target: &target.unwrap(), mask: &mask.unwrap(), side: n };
            let coord = |i| ((i as f32 + 0.5) / n as f32).clamp(0.0625, 0.9375);
            for y in 0..n {
                for x in 0..n {
                    let (valid, got) = g.cell(0, y, x);
                    assert!(
                        valid == 1.0
                            && got
                                .iter()
                                .zip(l2_norm4([0.5, coord(x), coord(y), 0.25]))
                                .all(|(a, b)| (a - b).abs() < 1e-5)
                    );
                }
            }
        }
    }
}
