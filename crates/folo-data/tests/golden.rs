//! Golden batches: a digest of every batch the loader makes for a fixed seed, for the training transform in each of
//! its paths (mosaic, mosaic with rotation and shear, mosaic with mixup and up-down flips, letterbox + affine), for the
//! augmentations that are off by default, and for validation, from images in memory and from JPEG and PNG files.

mod common;

use common::TempDir;
use folo_data::{
    AugmentConfig, Batch, DataLoader, Dataset, Image, ImageFormat, InMemoryDataset, LoaderConfig, Rng,
    Sample, Split, encode, open,
};
use std::sync::Arc;

const RE_BLESS: &str = "the loader's batches changed: if this is intended, re-bless tests/golden.rs with the \
                        values printed here and say so in the pull request";

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xCBF2_9CE4_8422_2325)
    }
    fn bytes(&mut self, bytes: &[u8]) {
        self.0 = common::fnv1a_step(self.0, bytes);
    }
    fn f32s(&mut self, v: &[f32]) {
        v.iter().for_each(|x| self.bytes(&x.to_bits().to_le_bytes()));
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
}

fn digest(b: &Batch) -> u64 {
    let mut h = Fnv::new();
    h.bytes(&b.images_u8);
    h.f32s(&b.images);
    b.shape.iter().for_each(|&d| h.u64(d as u64));
    b.targets.iter().for_each(|t| h.f32s(t));
    for m in &b.meta {
        [m.index, m.orig_size[0] as usize, m.orig_size[1] as usize].into_iter().for_each(|v| h.u64(v as u64));
        h.f32s(&m.ratio);
        h.f32s(&m.pad);
    }
    h.0
}

fn texture(seed: u64, w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h, [0; 3]);
    for y in 0..h {
        for x in 0..w {
            let grain = folo_data::splitmix64(&mut (seed ^ ((y as u64) << 32 | x as u64)));
            let check = ((x / 7 + y / 5) % 2) * 50;
            img.set_pixel(
                x,
                y,
                [
                    ((x * 255 / w.max(1)) + check + (grain & 31) as u32) as u8,
                    ((y * 200 / h.max(1)) + (grain >> 8 & 63) as u32) as u8,
                    (((x + y) * 3 + check) as u8).wrapping_add((grain >> 16) as u8 & 15),
                ],
            );
        }
    }
    let mut rng = Rng::new(seed);
    for _ in 0..3 {
        let (x0, y0) = (rng.below(w as usize) as i64, rng.below(h as usize) as i64);
        let c = [[240, 20, 30], [10, 220, 40], [30, 40, 230], [250, 250, 0], [128, 128, 128]][rng.below(5)];
        img.fill_rect(
            x0,
            y0,
            x0 + 1 + rng.below(w as usize / 2) as i64,
            y0 + 1 + rng.below(h as usize / 2) as i64,
            c,
        );
    }
    img
}

const SIZES: [(u32, u32); 7] = [(200, 120), (50, 90), (96, 96), (130, 31), (33, 200), (97, 61), (321, 240)];

fn sample(k: usize) -> Sample {
    let (w, h) = SIZES[k % SIZES.len()];
    let mut s = common::random_rect_sample(k as u64, w, h, 3);
    s.image = texture(k as u64, w, h);
    s
}

fn memory_dataset(n: usize) -> Arc<dyn Dataset> {
    Arc::new(InMemoryDataset {
        samples: (0..n).map(sample).collect(),
        classes: (0..4).map(|c| c.to_string()).collect(),
        split: Split::Train,
    })
}

fn file_dataset(dir: &TempDir, n: usize) -> Arc<dyn Dataset> {
    for k in 0..n {
        let s = sample(k);
        let (ext, fmt) = if k % 3 == 2 { ("png", ImageFormat::Png) } else { ("jpg", ImageFormat::Jpeg(90)) };
        common::write(&dir.join(format!("images/train/{k:02}.{ext}")), encode(&s.image, fmt).unwrap());
        let labels: String =
            s.boxes.iter().map(|b| format!("{} {} {} {} {}\n", b.class, b.cx, b.cy, b.w, b.h)).collect();
        common::write(&dir.join(format!("labels/train/{k:02}.txt")), labels);
    }
    common::write(
        &dir.join("data.yaml"),
        "path: .\ntrain: images/train\nval: images/train\nnames: [a, b, c, d]\n",
    );
    Arc::new(open(dir.path()).unwrap().split(Split::Train).clone())
}

fn train(augment: AugmentConfig) -> LoaderConfig {
    LoaderConfig {
        batch_size: 4,
        imgsz: 96,
        workers: 2,
        seed: 11,
        augment: Some(augment),
        u8_images: true,
        ..Default::default()
    }
}

fn configs() -> Vec<(&'static str, LoaderConfig)> {
    let default = AugmentConfig::default();
    vec![
        ("mosaic", train(default)),
        ("mosaic f32", LoaderConfig { u8_images: false, ..train(default) }),
        ("mosaic rotate shear", train(AugmentConfig { degrees: 10.0, shear: 3.0, ..default })),
        ("mosaic mixup flipud", train(AugmentConfig { mixup: 0.5, flipud: 0.5, ..default })),
        ("letterbox affine", train(AugmentConfig { mosaic: 0.0, ..default })),
        ("letterbox rotate", train(AugmentConfig { mosaic: 0.0, degrees: 7.0, ..default })),
        ("validation", LoaderConfig { augment: None, shuffle: false, ..train(default) }),
    ]
}

/// The augmentations that are off by default, each alone and then all together. One that is off draws no random number, so
/// only the last row notices when two of them draw in another order. That also needs chances between 0 and 1. Mixup is
/// drawn between copy-paste and CutMix.
fn opt_in() -> Vec<(&'static str, LoaderConfig)> {
    let (p, default) = (0.6, AugmentConfig::default());
    vec![
        ("perspective", train(AugmentConfig { perspective: 0.002, ..default })),
        ("cutmix", train(AugmentConfig { cutmix: p, ..default })),
        ("copy-paste", train(AugmentConfig { copy_paste: p, ..default })),
        ("blur", train(AugmentConfig { blur_prob: p, ..default })),
        ("gray", train(AugmentConfig { gray_prob: p, ..default })),
        ("erasing", train(AugmentConfig { erasing_prob: p, ..default })),
        ("bgr", train(AugmentConfig { bgr_prob: p, ..default })),
        (
            "all of them and mixup",
            train(AugmentConfig {
                perspective: 0.002,
                copy_paste: p,
                mixup: p,
                cutmix: p,
                blur_prob: p,
                gray_prob: p,
                erasing_prob: p,
                bgr_prob: p,
                ..default
            }),
        ),
    ]
}

const MEMORY: [[u64; 3]; 7] = [
    [0x5ce2a31e57129d69, 0xe104be4e3207f810, 0x07cf6fcb693f9bed],
    [0x6945f9cf19b6fe78, 0xf206d88d1ad958ea, 0x6ed911a0b1f2d839],
    [0x919b630f88c98e95, 0xe2c2b8b0e1166e30, 0x86c7381fb5d87bd2],
    [0xd7377d82bd5a84c7, 0xa42a61fcd51832ba, 0xc8f3dc120459fc20],
    [0x88761083e2583a4e, 0x0af8c06fb8af7a13, 0xa41849ee9dfd1ff4],
    [0x2632101e15d4ced5, 0x9aaf612a7f5febd4, 0x294a343405237459],
    [0xea623c3047d63d32, 0x37bb43098ebcf986, 0xfcd39d551b839d21],
];

const FILES: [[u64; 3]; 7] = [
    [0x769143e2f27ab3cb, 0x97d51be981ea7f47, 0xdc4387d1c26d1c43],
    [0xd9fdb5048d2a9ff6, 0x68eb6ed52df6c114, 0xf1e9c01eb427c98f],
    [0xa0cc21451293cfde, 0x04cffc60561c8dc1, 0x97f56b663c51ca79],
    [0xcd9645145c5f1ba7, 0xca6d7316fb4d23f8, 0x55559713b8e0047d],
    [0x4b090b7071e843d6, 0x2ad1b5c16a255478, 0x39323e91ed62f131],
    [0xfef88d020ae5523b, 0x495fd4f960606b01, 0x272388b7f0109452],
    [0x16a2a94ab03abb96, 0x883c7ab7b77b851f, 0x3676ef8b3ddcaaa7],
];

const LARGE: [[u64; 3]; 4] = [
    [0xa4efaa43906f678b, 0xf00810c7dd3675e8, 0x80eacf6d3e6c7bd0],
    [0xf96217ea54fd8af5, 0x3b23d9d21ae11684, 0x0fc80b247dcf8273],
    [0xf4f4561b2004e1f1, 0x030bcfc33f154304, 0x9b82352ea4240c26],
    [0x3602c5be7c80e213, 0x5334afa76a869a38, 0x4a39ce535f8dd160],
];

const OPT_IN: [[u64; 3]; 8] = [
    [0x7ba2cc1fac6b85f1, 0x2e788b91d8e6f65f, 0xe471a44e728bdc40],
    [0x176d6e39aa4a8e15, 0x8bc48f5304ce4b10, 0x599542ffebc6c9b0],
    [0x214af8e9af0a664f, 0x57aa5e3e29f52574, 0x3ca87d299313ed00],
    [0x9edfec9d6617f1fb, 0x2c374ca132e94072, 0xd40877b80a00a93f],
    [0xe465a9fd464381c1, 0xd3d4660d40d5c3be, 0x2f33b0c22d4861bc],
    [0xd4375f42943bde27, 0x11175b6f5d12595c, 0x43806d68c4b9b6bf],
    [0xdf1b7bda1c9469e9, 0x8c6f733a9bde4144, 0xc2d326a4026e1981],
    [0x6c5ce3f7d816b31d, 0x26889df107b60082, 0x328228e97d4ced83],
];

fn digests(ds: &Arc<dyn Dataset>, configs: &[(&'static str, LoaderConfig)]) -> Vec<(&'static str, [u64; 3])> {
    configs
        .iter()
        .map(|(name, cfg)| {
            let d: Vec<u64> = DataLoader::new(ds.clone(), cfg.clone())
                .unwrap()
                .epoch(1)
                .take(3)
                .map(|b| digest(&b.unwrap()))
                .collect();
            (*name, [d[0], d[1], d[2]])
        })
        .collect()
}

fn assert_golden(got: &[(&str, [u64; 3])], golden: &[[u64; 3]], what: &str) {
    let found: Vec<[u64; 3]> = got.iter().map(|(_, d)| *d).collect();
    if found != golden {
        let mut msg = format!("{RE_BLESS}\n{what}: [\n");
        for ((name, d), old) in got.iter().zip(golden) {
            let changed = if d == old { "" } else { " (changed)" };
            msg += &format!("    [{:#018x}, {:#018x}, {:#018x}], // {name}{changed}\n", d[0], d[1], d[2]);
        }
        panic!("{msg}]");
    }
}

#[test]
fn batches_from_memory_are_golden() {
    assert_golden(&digests(&memory_dataset(14), &configs()), &MEMORY, "MEMORY");
}

#[test]
fn batches_with_opt_in_augmentations_are_golden() {
    assert_golden(&digests(&memory_dataset(14), &opt_in()), &OPT_IN, "OPT_IN");
    // In each batch, every setting has to change an image. Otherwise two rows are equal, or a row equals the plain
    // mosaic, as with a chance of 0.5.
    for batch in 0..3 {
        let mut values: Vec<u64> = OPT_IN.iter().chain(&MEMORY[..1]).map(|d| d[batch]).collect();
        values.sort_unstable();
        values.dedup();
        assert_eq!(values.len(), OPT_IN.len() + 1, "batch {batch}");
    }
}

#[test]
fn batches_from_files_are_golden() {
    let dir = TempDir::new("golden");
    assert_golden(&digests(&file_dataset(&dir, 14), &configs()), &FILES, "FILES");
}

#[test]
fn large_batches_are_golden_with_and_without_workers() {
    let dir = TempDir::new("golden-large");
    let ds = file_dataset(&dir, 14);
    let pinned = ["mosaic", "mosaic rotate shear", "letterbox affine", "validation"];
    for workers in [0, 3] {
        let cfgs: Vec<_> = configs()
            .into_iter()
            .filter(|(name, _)| pinned.contains(name))
            .map(|(name, cfg)| (name, LoaderConfig { imgsz: 192, workers, ..cfg }))
            .collect();
        assert_golden(&digests(&ds, &cfgs), &LARGE, &format!("LARGE ({workers} workers)"));
    }
}
