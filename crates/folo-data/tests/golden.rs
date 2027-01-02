//! Golden batches: a digest of every batch the loader makes for a fixed seed, for the training transform in each of
//! its paths (mosaic, mosaic with rotation and shear, mosaic with mixup and up-down flips, letterbox + affine), for the
//! augmentations that are off by default, and for validation, from images in memory and from JPEG and PNG files.

mod common;

use common::loader::{in_mem_ds, loader_cfg};
use common::{TempDir, xy_img};
use folo_data::{
    AugmentConfig, Batch, DataLoader, Dataset, ImageFormat, LoaderConfig, Rng, Sample, Split, encode, open,
};
use std::sync::Arc;

const SIZES: [(u32, u32); 7] = [(200, 120), (50, 90), (96, 96), (130, 31), (33, 200), (97, 61), (321, 240)];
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

fn digest(b: &Batch) -> u64 {
    let mut h = common::fnv1a(&b.images_u8);
    let f32s = |h: &mut u64, v: &[f32]| {
        v.iter().for_each(|x| *h = common::fnv1a_step(*h, &x.to_bits().to_le_bytes()))
    };
    f32s(&mut h, &b.images);
    b.shape.iter().for_each(|&d| h = common::fnv1a_step(h, &(d as u64).to_le_bytes()));
    b.targets.iter().for_each(|t| f32s(&mut h, t));
    for m in &b.meta {
        for v in [m.index, m.orig_size[0] as usize, m.orig_size[1] as usize] {
            h = common::fnv1a_step(h, &(v as u64).to_le_bytes());
        }
        f32s(&mut h, &m.ratio);
        f32s(&mut h, &m.pad);
    }
    h
}

fn sample(k: usize) -> Sample {
    let (w, h) = SIZES[k % SIZES.len()];
    let mut s = common::random_rect_sample(k as u64, w, h, 3);
    let seed = k as u64;
    let mut img = xy_img(w, h, |x, y| {
        let g = folo_data::splitmix64(&mut (seed ^ ((y as u64) << 32 | x as u64)));
        let c = ((x / 7 + y / 5) % 2) * 50;
        [
            ((x * 255 / w.max(1)) + c + (g & 31) as u32) as u8,
            ((y * 200 / h.max(1)) + (g >> 8 & 63) as u32) as u8,
            (((x + y) * 3 + c) as u8).wrapping_add((g >> 16) as u8 & 15),
        ]
    });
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
    s.image = img;
    s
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
    LoaderConfig { u8_images: true, ..loader_cfg(4, 96, 2, 11, Some(augment)) }
}

fn configs() -> Vec<(&'static str, LoaderConfig)> {
    let d = AugmentConfig::default();
    vec![
        ("mosaic", train(d)),
        ("mosaic f32", LoaderConfig { u8_images: false, ..train(d) }),
        ("mosaic rotate shear", train(AugmentConfig { degrees: 10.0, shear: 3.0, ..d })),
        ("mosaic mixup flipud", train(AugmentConfig { mixup: 0.5, flipud: 0.5, ..d })),
        ("letterbox affine", train(AugmentConfig { mosaic: 0.0, ..d })),
        ("letterbox rotate", train(AugmentConfig { mosaic: 0.0, degrees: 7.0, ..d })),
        ("validation", LoaderConfig { augment: None, shuffle: false, ..train(d) }),
    ]
}

fn assert_golden(ds: &Arc<dyn Dataset>, cfgs: &[(&str, LoaderConfig)], golden: &[[u64; 3]], what: &str) {
    let got: Vec<[u64; 3]> = cfgs
        .iter()
        .map(|(_, cfg)| {
            let d: Vec<u64> = DataLoader::new(ds.clone(), cfg.clone())
                .unwrap()
                .epoch(1)
                .take(3)
                .map(|b| digest(&b.unwrap()))
                .collect();
            [d[0], d[1], d[2]]
        })
        .collect();
    assert_eq!(got, golden, "re-bless tests/golden.rs {what}");
}

#[test]
fn golden_batches_memory_opt_in_files_and_large_workers() {
    let mem = in_mem_ds((0..14).map(sample).collect(), &["0", "1", "2", "3"], Split::Train);
    let cfgs = configs();
    assert_golden(&mem, &cfgs, &MEMORY, "MEMORY");

    let (p, d) = (0.6, AugmentConfig::default());
    let opt = vec![
        ("perspective", train(AugmentConfig { perspective: 0.002, ..d })),
        ("cutmix", train(AugmentConfig { cutmix: p, ..d })),
        ("copy-paste", train(AugmentConfig { copy_paste: p, ..d })),
        ("blur", train(AugmentConfig { blur_prob: p, ..d })),
        ("gray", train(AugmentConfig { gray_prob: p, ..d })),
        ("erasing", train(AugmentConfig { erasing_prob: p, ..d })),
        ("bgr", train(AugmentConfig { bgr_prob: p, ..d })),
        (
            "all",
            train(AugmentConfig {
                perspective: 0.002,
                copy_paste: p,
                mixup: p,
                cutmix: p,
                blur_prob: p,
                gray_prob: p,
                erasing_prob: p,
                bgr_prob: p,
                ..d
            }),
        ),
    ];
    assert_golden(&mem, &opt, &OPT_IN, "OPT_IN");
    for batch in 0..3 {
        let mut v: Vec<u64> = OPT_IN.iter().chain(&MEMORY[..1]).map(|x| x[batch]).collect();
        v.sort_unstable();
        v.dedup();
        assert_eq!(v.len(), OPT_IN.len() + 1, "batch {batch}");
    }

    let dir = TempDir::new("golden");
    let fds = file_dataset(&dir, 14);
    assert_golden(&fds, &cfgs, &FILES, "FILES");
    let pinned = ["mosaic", "mosaic rotate shear", "letterbox affine", "validation"];
    for workers in [0, 3] {
        let lcfgs: Vec<_> = cfgs
            .iter()
            .filter(|(n, _)| pinned.contains(n))
            .map(|(n, c)| (*n, LoaderConfig { imgsz: 192, workers, ..c.clone() }))
            .collect();
        assert_golden(&fds, &lcfgs, &LARGE, &format!("LARGE ({workers} workers)"));
    }
}
