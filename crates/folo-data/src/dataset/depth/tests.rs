//! Tests of depth maps, their files, batches and synthetic scenes.

use super::*;
use crate::test_util::{assert_err_contains, write_file, write_png};
use folo_test_support::TestDir;

crate::short_fns! {
    fn map(width: u32, height: u32, f: impl Fn(u32, u32) -> f32) -> DepthMap => { let f = &f; let data = (0..height).flat_map(|y| (0..width).map(move |x| f(x, y))).collect(); DepthMap::new(width, height, data).unwrap() };
    fn png_of(raw: &[u8], w: u32, h: u32, color: ExtendedColorType) -> Vec<u8> => { let mut out = Vec::new(); png::PngEncoder::new(&mut out).write_image(raw, w, h, color).unwrap(); out };
    fn small(images: usize) -> SyntheticDepthConfig => { SyntheticDepthConfig { images, width: 64, height: 48, seed: 3, ..Default::default() } };
}

#[test]
fn png_codec_letterbox_sparse_and_padding() {
    let want = map(3, 2, |x, y| [0.0, 1.234, 65.535, 0.0001, f32::NAN, -2.0][(y * 3 + x) as usize]);
    let bytes = encode_depth(&want, 1000.0).unwrap();
    let got = decode_depth(&bytes, &DepthUnits::default()).unwrap();
    assert_eq!(
        (got.num_valid(), want.num_valid(), got.data),
        (3, 3, vec![0.0, 1.234, 65.535, 0.001, 0.0, 0.0])
    );
    assert_eq!(
        decode_depth(&bytes, &DepthUnits { depth_scale: 256.0, ..Default::default() }).unwrap().data[1],
        1234.0 / 256.0
    );

    let eight = png_of(&[0, 51, 255], 3, 1, ExtendedColorType::L8);
    let ten = DepthUnits { normalized_max: 10.0, ..Default::default() };
    assert_eq!(decode_depth(&eight, &DepthUnits::default()).unwrap().data, [0.0, 0.2, 1.0]);
    assert_eq!(decode_depth(&eight, &ten).unwrap().data, [0.0, 2.0, 10.0]);

    let rgb = png_of(&[7; 6], 2, 1, ExtendedColorType::Rgb8);
    let one_bit = [
        &b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x02\0\0\0\x01\x01\0\0\0\0\xdcYB'"[..],
        b"\0\0\0\nIDATx\xdacp\0\0\0B\0A\x84\xbf\x8eb\0\0\0\0IEND\xaeB`\x82",
    ]
    .concat();
    for (result, part) in [
        (decode_depth(&rgb, &ten), "grayscale"),
        (decode_depth(&one_bit, &DepthUnits::default()), "8 or 16 bits per pixel, this one has 1"),
        (decode_depth(&bytes[..bytes.len() / 2], &ten), "image error"),
        (decode_depth(b"no png", &ten), "image error"),
        (decode_depth(&eight, &DepthUnits { depth_scale: 0.0, ..ten }), "depth_scale"),
        (decode_depth(&eight, &DepthUnits { normalized_max: f32::NAN, ..ten }), "normalized_max"),
        (encode_depth(&want, 1001.0).map(|_| want.clone()), "smaller"),
        (DepthMap::new(2, 2, vec![1.0; 3]), "values"),
    ] {
        assert_err_contains(result, part);
    }

    // Letterbox exactness, coarse stride, half-res map, sparse closest-pixel, and padding boundary.
    let lb = Letterbox::compute(8, 4, 16, 16, &LetterboxOptions::default());
    assert_eq!((lb.resized, lb.pad), ([16, 8], [0.0, 4.0]));
    let depth = map(8, 4, |x, y| (1 + x + 10 * y) as f32);
    let fine = depth.letterboxed(&lb, 1);
    for (y, x) in (0..16).flat_map(|y| (0..16).map(move |x| (y, x))) {
        let want = if (4..12).contains(&y) { (1 + x / 2 + 10 * ((y - 4) / 2)) as f32 } else { 0.0 };
        assert_eq!(fine.data[y * 16 + x], want, "{x}, {y}");
    }
    let coarse = depth.letterboxed(&lb, 4);
    assert_eq!(
        (coarse.width, coarse.height, &coarse.data[4..12]),
        (4, 4, [12.0, 14.0, 16.0, 18.0, 32.0, 34.0, 36.0, 38.0].as_slice())
    );
    assert!(coarse.data[..4].iter().chain(&coarse.data[12..]).all(|&d| d == 0.0));
    let half = map(4, 2, |x, y| (1 + x + 10 * y) as f32).letterboxed(&lb, 1);
    assert_eq!(half.data[64..80], [1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3., 4., 4., 4., 4.]);
    assert!(half.data[128..192].iter().all(|&d| d >= 11.0));

    let sparse = map(16, 8, |x, y| match (x, y) {
        (1, 6) => 3.0,
        (4, 5) => f32::INFINITY,
        (15, 0) => 7.0,
        (12, 1) => 9.0,
        _ => 0.0,
    });
    assert_eq!(sparse.letterboxed(&Letterbox::identity(16, 8), 8).data, [3.0, 9.0]);
    assert_eq!(map(16, 8, |_, _| -1.0).letterboxed(&Letterbox::identity(16, 8), 8).data, [0.0, 0.0]);

    let mut rng = Rng::new(5);
    let sp = DepthMap::new(
        60,
        40,
        (0..2400).map(|_| if rng.chance(0.03) { rng.uniform(1.0, 80.0) } else { 0.0 }).collect(),
    )
    .unwrap();
    let lb = Letterbox::compute(60, 40, 32, 32, &LetterboxOptions::default());
    let (got, sx, sy, mut found) =
        (sp.letterboxed(&lb, 4), 60.0 / lb.resized[0] as f32, 40.0 / lb.resized[1] as f32, 0);
    for (i, &d) in got.data.iter().enumerate() {
        let (u, v) =
            (((i % 8) as f32 * 4.0 + 2.0 - lb.pad[0]) * sx, ((i / 8) as f32 * 4.0 + 2.0 - lb.pad[1]) * sy);
        let inside = (0.0..60.0).contains(&u) && (0.0..40.0).contains(&v);
        let closest = (0..2400)
            .filter(|&p| inside && sp.data[p] > 0.0)
            .map(|p| ((p % 60) as f32 + 0.5 - u, (p / 60) as f32 + 0.5 - v, sp.data[p]))
            .filter(|(dx, dy, _)| [dx / sx, dy / sy].iter().all(|o| (-2.0..2.0).contains(o)))
            .min_by(|a, b| (a.0 * a.0 + a.1 * a.1).total_cmp(&(b.0 * b.0 + b.1 * b.1)));
        assert_eq!(d, closest.map_or(0.0, |c| c.2), "cell {i}");
        found += usize::from(d > 0.0);
    }
    assert!(found > 20, "{found}");

    for (w, h) in [(24, 41), (41, 24)] {
        let lb = Letterbox::compute(w, h, 64, 64, &LetterboxOptions::default());
        assert_eq!((lb.resized[usize::from(w > h)], lb.pad[usize::from(w > h)]), (37, 13.0));
        for (i, &d) in map(w, h, |_, _| 2.0).letterboxed(&lb, 4).data.iter().enumerate() {
            let across = if w < h { i % 16 } else { i / 16 };
            assert_eq!(d, if (3..12).contains(&across) { 2.0 } else { 0.0 }, "{w}x{h}: cell {i}");
        }
    }
}

#[test]
fn synthetic_mirror_exact_depth_and_determinism() {
    let mut s = generate_depth(&small(1), 0).unwrap();
    let before = s.clone();
    s.flip_horizontal();
    for (x, y) in [(0, 0), (5, 40), (63, 47)] {
        assert_eq!(s.image.pixel(63 - x, y), before.image.pixel(x, y));
        assert_eq!(s.depth.data[(y * 64 + 63 - x) as usize], before.depth.data[(y * 64 + x) as usize]);
    }
    s.flip_horizontal();
    assert_eq!((s.image.data, s.depth), (before.image.data, before.depth));

    let cfg = SyntheticDepthConfig { dropout: 0.0, max_spheres: 1, ..small(20) };
    for i in 0..20 {
        let scene = Scene::random(&mut Rng::derive(&[cfg.seed, i as u64, 0xDE97]), 1);
        let mut hits = [0; 3];
        for (p, &d) in generate_depth(&cfg, i).unwrap().depth.data.iter().enumerate() {
            assert!((0.5..12.0).contains(&d), "{d}");
            let at = [(p % 64) as f32 + 0.5 - 32.0, (p / 64) as f32 + 0.5 - 24.0, 51.2].map(|v| v * d / 51.2);
            let off = [0, 1, 2].map(|k| at[k] - scene.spheres[0].centre[k]);
            let gaps = [
                dot(off, off).sqrt() - scene.spheres[0].radius,
                scene.floor_y - at[1],
                scene.wall[0] - at[2] - scene.wall[1] * at[0],
            ];
            let nearest = (0..3).min_by(|&a, &b| gaps[a].total_cmp(&gaps[b])).unwrap();
            assert!(gaps.iter().all(|&g| g > -2e-3) && gaps[nearest] < 2e-3, "{gaps:?}");
            hits[nearest] += 1;
        }
        assert!(hits.iter().all(|&n| n > 0), "scene {i} shows {hits:?}");
    }
    let holes = generate_depth(&SyntheticDepthConfig { dropout: 0.25, ..small(1) }, 0).unwrap();
    assert!((0.7..0.8).contains(&(holes.depth.num_valid() as f32 / (64.0 * 48.0))));

    let s = generate_depth(&small(1), 7).unwrap();
    let fnv = |it: &mut dyn Iterator<Item = u8>| {
        it.fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
    };
    assert_eq!(
        (fnv(&mut s.image.data.iter().copied()), fnv(&mut s.depth.data.iter().flat_map(|d| d.to_le_bytes()))),
        (0x9ef2_6444_123f_623c, 0x31e6_7a63_5bb5_7208)
    );
    let ds =
        SyntheticDepth::new(SyntheticDepthConfig { val_fraction: 0.25, ..small(8) }, Split::Val).unwrap();
    assert_eq!((ds.len(), ds.get(1).unwrap().depth), (2, generate_depth(&small(8), 7).unwrap().depth));
    assert!(matches!(ds.get(2), Err(DataError::OutOfRange { index: 2, len: 2 })));
    for (cfg, part) in [
        (SyntheticDepthConfig { width: 8, ..small(1) }, "16 to 8192"),
        (SyntheticDepthConfig { dropout: 1.5, ..small(1) }, "dropout"),
        (SyntheticDepthConfig { val_fraction: f32::NAN, ..small(1) }, "val_fraction"),
    ] {
        assert_err_contains(SyntheticDepth::new(cfg, Split::Train), part);
    }
}

#[test]
fn disk_io_bits_reporting_and_batches() {
    for (image, depth) in [
        ("ds/images/train/a.jpg", "ds/depths/train/a.png"),
        ("images/ds/images/a.b.webp", "images/ds/depths/a.b.png"),
        ("ds/images/val/images", "ds/depths/val/images.png"),
        ("elsewhere/images", "elsewhere/images.png"),
    ] {
        assert_eq!(depth_path_for(Path::new(image)), Path::new(depth));
    }

    let root = TestDir::new("depth-io");
    let (rt, bits_dir, broken, units) =
        (root.join("rt"), root.join("bits"), root.join("broken"), DepthUnits::default());
    let cfg = small(5);
    write_depth(&cfg, &rt, ImageFormat::Png).unwrap();
    assert!(write_depth(&cfg, &rt, ImageFormat::Png).is_err());
    let ds = open_depth(&rt, &units).unwrap();
    assert!(ds.report.issues.is_empty() && (ds.train.len(), ds.val.len(), ds.test.len()) == (4, 1, 0));
    for (split, first) in [(&ds.train, 0), (&ds.val, 4)] {
        for i in 0..split.len() {
            let (got, want) = (split.get(i).unwrap(), generate_depth(&cfg, first + i).unwrap());
            assert_eq!(got.image.data, want.image.data);
            assert!(
                got.depth
                    .data
                    .iter()
                    .zip(&want.depth.data)
                    .all(|(a, b)| (a - b).abs() < 6e-4 && (*a == 0.0) == (*b == 0.0))
            );
        }
    }
    assert!(ds.val.get(1).is_err());

    write_depth(&SyntheticDepthConfig { val_fraction: 0.0, ..small(2) }, &bits_dir, ImageFormat::Png)
        .unwrap();
    let marks = || {
        open_depth(&bits_dir, &units)
            .unwrap()
            .train
            .entries()
            .iter()
            .map(|e| e.normalized)
            .collect::<Vec<_>>()
    };
    assert_eq!(marks(), [false, false]);
    let second = open_depth(&bits_dir, &units).unwrap().train.entries()[1].clone();
    let size = crate::image::probe_size(&second.image).unwrap();
    image::GrayImage::from_pixel(size.0, size.1, image::Luma([7])).save(&second.depth).unwrap();
    assert_eq!(marks(), [false, true]);

    std::fs::create_dir_all(&broken).unwrap();
    assert_err_contains(open_depth(broken.join("nowhere"), &units), "not found");
    assert_err_contains(open_depth(&broken, &units), "no images");
    let img = |n: &str, w, h| write_png(&broken.join("images").join(n), w, h, [80; 3]);
    let dep = |n: &str, w, h| {
        write_file(&broken.join("depths").join(n), encode_depth(&map(w, h, |_, _| 2.0), 1000.0).unwrap())
    };
    img("train/no-depth.png", 8, 6);
    let e = open_depth(&broken, &units).unwrap_err().to_string();
    assert!(e.contains("no image has a usable depth map") && e.contains("no-depth.png"));
    for (n, iw, ih, dw, dh) in
        [("train/a/good.png", 8, 6, 8, 6), ("val/half.png", 9, 7, 4, 3), ("val/turned.png", 80, 60, 60, 80)]
    {
        img(n, iw, ih);
        dep(n, dw, dh);
    }
    img("val/color.png", 8, 6);
    write_file(&broken.join("depths/val/color.png"), png_of(&[9; 144], 8, 6, ExtendedColorType::Rgb8));
    write_file(&broken.join("images/val/broken.jpg"), b"nope");
    let ds = open_depth(&broken, &units).unwrap();
    let names = |s: &DepthFiles| {
        s.entries()
            .iter()
            .map(|e| e.depth.file_name().unwrap().to_str().unwrap().to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!((names(&ds.train), names(&ds.val)), (vec!["good.png".into()], vec!["half.png".into()]));
    assert_eq!(
        (ds.report.broken_labels(), ds.report.skipped_label_images(), ds.report.skipped_images()),
        (3, 3, 1)
    );
    for part in ["no depth map", "aspect ratio", "grayscale"] {
        assert!(ds.report.issues.iter().any(|i| i.message.contains(part)), "{part}");
    }
    let tr = open_depth_splits(&broken, &units, &[Split::Train]).unwrap();
    assert_eq!((names(&tr.train), tr.val.len(), tr.report.left_out()), (vec!["good.png".into()], 0, 1));
    assert_eq!(open_depth_splits(&broken, &units, &[Split::Val]).unwrap().report.left_out(), 3);
    assert!(open_depth_splits(&broken, &units, &[Split::Test]).unwrap().test.is_empty());
    dep("val/half.png", 3, 4);
    assert!(ds.val.get(0).unwrap_err().to_string().contains("aspect ratio"));
    std::fs::write(broken.join(crate::unfinished::MARKER), "").unwrap();
    assert!(matches!(open_depth(&broken, &units), Err(DataError::Unfinished(_))));

    struct Damaged(SyntheticDepth);
    impl DepthDataset for Damaged {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn get(&self, index: usize) -> Result<DepthSample> {
            if index == 1 { bail_cfg!("damaged") } else { self.0.get(index) }
        }
    }
    let data =
        SyntheticDepth::new(SyntheticDepthConfig { val_fraction: 0.0, ..small(5) }, Split::Train).unwrap();
    let lcfg = DepthLoaderConfig { batch_size: 2, imgsz: 32, ..Default::default() };
    let run = |c: &DepthLoaderConfig, e| {
        epoch_batches(&data, c, e).unwrap().map(Result::unwrap).collect::<Vec<_>>()
    };
    let (a, b) = (run(&lcfg, 1), run(&lcfg, 1));
    assert_eq!(a.iter().map(|b| b.shape[0]).collect::<Vec<_>>(), [2, 2, 1]);
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(
            (&x.images, &x.depths, &x.shape[1..], &x.depth_shape[1..]),
            (&y.images, &y.depths, [3, 32, 32].as_slice(), [1, 8, 8].as_slice())
        );
        assert_eq!(
            (x.images.len(), x.depths.len()),
            (x.shape.iter().product(), x.depth_shape.iter().product())
        );
    }
    assert!(a[0].depths != run(&lcfg, 2)[0].depths);
    let still = DepthLoaderConfig { shuffle: false, flip_lr: 0.0, ..lcfg };
    let (plain, mirrored) = (run(&still, 0), run(&DepthLoaderConfig { flip_lr: 1.0, ..still }, 0));
    assert_eq!(
        plain[0].depths[..64],
        data.get(0).unwrap().depth.letterboxed(&plain[0].letterboxes[0], 4).data
    );
    assert!(plain[0].depths[..8].iter().all(|&d| d == 0.0));
    let agree = plain[0]
        .depths
        .chunks(8)
        .zip(mirrored[0].depths.chunks(8))
        .flat_map(|(p, m)| p.iter().zip(m.iter().rev()))
        .filter(|&(&p, &m)| (p - m).abs() < 0.4 * p.max(m))
        .count();
    assert!(agree > 80, "{agree} of 96");
    let batch = epoch_batches(&Damaged(data.clone()), &DepthLoaderConfig { shuffle: false, ..lcfg }, 0)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    assert_eq!((batch.shape[0], batch.unreadable.len(), batch.unreadable[0].index), (2, 1, 1));
    for (c, part) in [
        (DepthLoaderConfig { batch_size: 0, ..lcfg }, "batch_size"),
        (DepthLoaderConfig { imgsz: 30, ..lcfg }, "multiple"),
        (DepthLoaderConfig { stride: 0, ..lcfg }, "multiple"),
        (DepthLoaderConfig { flip_lr: 2.0, ..lcfg }, "flip_lr"),
        (DepthLoaderConfig { flip_lr: 2.0, stride: 0, ..lcfg }, "flip_lr"),
    ] {
        assert_err_contains(epoch_batches(&data, &c, 0), part);
    }
}
