//! Tests of depth maps, their files, batches and synthetic scenes.

use super::*;
use folo_test_support::TestDir;

fn map(width: u32, height: u32, f: impl Fn(u32, u32) -> f32) -> DepthMap {
    let data = (0..height).flat_map(|y| (0..width).map(move |x| (x, y))).map(|(x, y)| f(x, y)).collect();
    DepthMap::new(width, height, data).unwrap()
}

fn png_of(raw: &[u8], w: u32, h: u32, color: ExtendedColorType) -> Vec<u8> {
    let mut out = Vec::new();
    png::PngEncoder::new(&mut out).write_image(raw, w, h, color).unwrap();
    out
}

fn small(images: usize) -> SyntheticDepthConfig {
    SyntheticDepthConfig { images, width: 64, height: 48, seed: 3, ..Default::default() }
}

#[test]
fn pngs_hold_metres_in_16_bits_and_normalised_depth_in_8() {
    let want = map(3, 2, |x, y| [0.0, 1.234, 65.535, 0.0001, f32::NAN, -2.0][(y * 3 + x) as usize]);
    let bytes = encode_depth(&want, 1000.0).unwrap();
    let got = decode_depth(&bytes, &DepthUnits::default()).unwrap();
    // A measured depth stays measured, however small. Everything else is 0.
    assert_eq!(got.data, [0.0, 1.234, 65.535, 0.001, 0.0, 0.0]);
    assert_eq!((got.num_valid(), want.num_valid()), (3, 3));
    let kitti = DepthUnits { depth_scale: 256.0, ..Default::default() };
    assert_eq!(decode_depth(&bytes, &kitti).unwrap().data[1], 1234.0 / 256.0);

    let eight = png_of(&[0, 51, 255], 3, 1, ExtendedColorType::L8);
    assert_eq!(decode_depth(&eight, &DepthUnits::default()).unwrap().data, [0.0, 0.2, 1.0]);
    let ten = DepthUnits { normalized_max: 10.0, ..Default::default() };
    assert_eq!(decode_depth(&eight, &ten).unwrap().data, [0.0, 2.0, 10.0]);

    let rgb = png_of(&[7; 6], 2, 1, ExtendedColorType::Rgb8);
    for (result, part) in [
        (decode_depth(&rgb, &ten), "grayscale"),
        (decode_depth(&bytes[..bytes.len() / 2], &ten), "image error"),
        (decode_depth(b"no png", &ten), "image error"),
        (decode_depth(&eight, &DepthUnits { depth_scale: 0.0, ..ten }), "depth_scale"),
        (decode_depth(&eight, &DepthUnits { normalized_max: f32::NAN, ..ten }), "normalized_max"),
        (encode_depth(&want, 1001.0).map(|_| want.clone()), "smaller"),
        (DepthMap::new(2, 2, vec![1.0; 3]), "values"),
    ] {
        let e = result.unwrap_err().to_string();
        assert!(e.contains(part), "{part}: {e}");
    }
}

#[test]
fn letterboxing_keeps_depths_and_marks_padding() {
    // 8x4 in a 16x16 input: scaled by 2, with 4 rows of padding above and below.
    let lb = Letterbox::compute(8, 4, 16, 16, &LetterboxOptions::default());
    assert_eq!((lb.resized, lb.pad), ([16, 8], [0.0, 4.0]));
    let depth = map(8, 4, |x, y| (1 + x + 10 * y) as f32);
    let fine = depth.letterboxed(&lb, 1);
    for y in 0..16 {
        for x in 0..16 {
            let inside = (4..12).contains(&y);
            let want = if inside { (1 + x / 2 + 10 * ((y - 4) / 2)) as f32 } else { 0.0 };
            assert_eq!(fine.data[y * 16 + x], want, "{x}, {y}");
        }
    }
    // Cells of 4 input pixels cover 2x2 depths. The centre is on a corner, so the last of the four is the nearest.
    let coarse = depth.letterboxed(&lb, 4);
    assert_eq!((coarse.width, coarse.height), (4, 4));
    assert_eq!(coarse.data[4..12], [12.0, 14.0, 16.0, 18.0, 32.0, 34.0, 36.0, 38.0]);
    assert!(coarse.data[..4].iter().chain(&coarse.data[12..]).all(|&d| d == 0.0));

    // A map at half the resolution of its image lands in the same place.
    let half = map(4, 2, |x, y| (1 + x + 10 * y) as f32).letterboxed(&lb, 1);
    assert_eq!(half.data[4 * 16..5 * 16], [1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3., 4., 4., 4., 4.]);
    assert!(half.data[8 * 16..12 * 16].iter().all(|&d| d >= 11.0));
}

#[test]
fn sparse_depth_survives_letterboxing() {
    let lb = Letterbox::identity(16, 8);
    // One measured pixel per 8x8 cell, away from the centre, and a closer one that is broken.
    let sparse = map(16, 8, |x, y| match (x, y) {
        (1, 6) => 3.0,
        (4, 5) => f32::INFINITY,
        (15, 0) => 7.0,
        (12, 1) => 9.0,
        _ => 0.0,
    });
    assert_eq!(sparse.letterboxed(&lb, 8).data, [3.0, 9.0]);
    assert_eq!(map(16, 8, |_, _| -1.0).letterboxed(&lb, 8).data, [0.0, 0.0]);

    // Every cell of a random sparse map has exactly the closest measured pixel.
    let mut rng = Rng::new(5);
    let data = (0..60 * 40).map(|_| if rng.chance(0.03) { rng.uniform(1.0, 80.0) } else { 0.0 }).collect();
    let sparse = DepthMap::new(60, 40, data).unwrap();
    let lb = Letterbox::compute(60, 40, 32, 32, &LetterboxOptions::default());
    let got = sparse.letterboxed(&lb, 4);
    let (sx, sy) = (60.0 / lb.resized[0] as f32, 40.0 / lb.resized[1] as f32);
    let mut found = 0;
    for (i, &d) in got.data.iter().enumerate() {
        let (cx, cy) = ((i % 8) as f32 * 4.0 + 2.0, (i / 8) as f32 * 4.0 + 2.0);
        let (u, v) = ((cx - lb.pad[0]) * sx, (cy - lb.pad[1]) * sy);
        let inside = (0.0..60.0).contains(&u) && (0.0..40.0).contains(&v);
        let closest = (0..60 * 40)
            .filter(|&p| inside && sparse.data[p] > 0.0)
            .map(|p| ((p % 60) as f32 + 0.5 - u, (p / 60) as f32 + 0.5 - v, sparse.data[p]))
            .filter(|(dx, dy, _)| [dx / sx, dy / sy].iter().all(|o| (-2.0..2.0).contains(o)))
            .min_by(|a, b| (a.0 * a.0 + a.1 * a.1).total_cmp(&(b.0 * b.0 + b.1 * b.1)));
        assert_eq!(d, closest.map_or(0.0, |c| c.2), "cell {i}");
        found += usize::from(d > 0.0);
    }
    assert!(found > 20, "{found}");
}

#[test]
fn mirroring_moves_image_and_depth_together() {
    let mut s = generate_depth(&small(1), 0).unwrap();
    let before = s.clone();
    s.flip_horizontal();
    for (x, y) in [(0, 0), (5, 40), (63, 47)] {
        assert_eq!(s.image.pixel(63 - x, y), before.image.pixel(x, y));
        let at = |m: &DepthMap, x: u32| m.data[(y * 64 + x) as usize];
        assert_eq!(at(&s.depth, 63 - x), at(&before.depth, x));
    }
    s.flip_horizontal();
    assert_eq!((s.image.data, s.depth), (before.image.data, before.depth));
}

#[test]
fn synthetic_scenes_have_exact_depth() {
    let cfg = SyntheticDepthConfig { dropout: 0.0, max_spheres: 1, ..small(20) };
    for i in 0..20 {
        let mut rng = Rng::derive(&[cfg.seed, i as u64, 0xDE97]);
        let scene = Scene::random(&mut rng, 1);
        let s = generate_depth(&cfg, i).unwrap();
        let mut hits = [0; 3];
        for (p, &d) in s.depth.data.iter().enumerate() {
            let ray = [(p % 64) as f32 + 0.5 - 32.0, (p / 64) as f32 + 0.5 - 24.0, 51.2].map(|v| v / 51.2);
            let at = ray.map(|v| v * d);
            assert!((0.5..12.0).contains(&d), "{d}");
            // Each point lies on one of the three surfaces, and none of them is in front of it.
            let sphere = &scene.spheres[0];
            let off = [0, 1, 2].map(|k| at[k] - sphere.centre[k]);
            let outside = dot(off, off).sqrt() - sphere.radius;
            let gaps = [outside, scene.floor_y - at[1], scene.wall[0] - at[2] - scene.wall[1] * at[0]];
            assert!(gaps.iter().all(|&g| g > -2e-3), "{gaps:?}");
            let nearest = (0..3).min_by(|&a, &b| gaps[a].total_cmp(&gaps[b])).unwrap();
            assert!(gaps[nearest] < 2e-3, "{gaps:?}");
            hits[nearest] += 1;
        }
        assert!(hits.iter().all(|&n| n > 0), "scene {i} shows {hits:?} pixels");
    }
    let holes = generate_depth(&SyntheticDepthConfig { dropout: 0.25, ..small(1) }, 0).unwrap();
    assert!((0.7..0.8).contains(&(holes.depth.num_valid() as f32 / (64.0 * 48.0))));
}

#[test]
fn synthetic_scenes_are_the_same_everywhere() {
    let s = generate_depth(&small(1), 7).unwrap();
    let hash = |bytes: &mut dyn Iterator<Item = u8>| {
        bytes.fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
    };
    let depth = hash(&mut s.depth.data.iter().flat_map(|d| d.to_le_bytes()));
    assert_eq!(
        (hash(&mut s.image.data.iter().copied()), depth),
        (0x9ef2_6444_123f_623c, 0x31e6_7a63_5bb5_7208)
    );

    let ds =
        SyntheticDepth::new(SyntheticDepthConfig { val_fraction: 0.25, ..small(8) }, Split::Val).unwrap();
    assert_eq!(ds.len(), 2);
    assert_eq!(ds.get(1).unwrap().depth, generate_depth(&small(8), 7).unwrap().depth);
    assert!(matches!(ds.get(2), Err(DataError::OutOfRange { index: 2, len: 2 })));
    for (cfg, part) in [
        (SyntheticDepthConfig { width: 8, ..small(1) }, "16 to 8192"),
        (SyntheticDepthConfig { dropout: 1.5, ..small(1) }, "dropout"),
        (SyntheticDepthConfig { val_fraction: f32::NAN, ..small(1) }, "val_fraction"),
    ] {
        assert!(SyntheticDepth::new(cfg, Split::Train).unwrap_err().to_string().contains(part));
    }
}

#[test]
fn padding_never_gets_a_depth() {
    // 24 of 41 pixels become 37 of 64, after 13 of padding. The centre of cell 12, at 50, is where the padding goes on,
    // but 37 * (24 / 37) is below 24 in `f32`.
    for (w, h) in [(24, 41), (41, 24)] {
        let lb = Letterbox::compute(w, h, 64, 64, &LetterboxOptions::default());
        assert_eq!((lb.resized[usize::from(w > h)], lb.pad[usize::from(w > h)]), (37, 13.0));
        let cells = map(w, h, |_, _| 2.0).letterboxed(&lb, 4);
        for (i, &d) in cells.data.iter().enumerate() {
            let across = if w < h { i % 16 } else { i / 16 };
            assert_eq!(d, if (3..12).contains(&across) { 2.0 } else { 0.0 }, "{w}x{h}: cell {i}");
        }
    }
}

#[test]
fn pngs_with_fewer_than_8_bits_are_refused() {
    // 2x1 pixels with 1 bit each: black, white.
    let header = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x02\0\0\0\x01\x01\0\0\0\0\xdcYB'";
    let pixels = b"\0\0\0\nIDATx\xdacp\0\0\0B\0A\x84\xbf\x8eb\0\0\0\0IEND\xaeB`\x82";
    let e =
        decode_depth(&[&header[..], &pixels[..]].concat(), &DepthUnits::default()).unwrap_err().to_string();
    assert!(e.contains("8 or 16 bits per pixel, this one has 1"), "{e}");
}

#[test]
fn depth_maps_lie_next_to_the_images() {
    for (image, depth) in [
        ("ds/images/train/a.jpg", "ds/depths/train/a.png"),
        ("images/ds/images/a.b.webp", "images/ds/depths/a.b.png"),
        // Only folders count.
        ("ds/images/val/images", "ds/depths/val/images.png"),
        ("elsewhere/images", "elsewhere/images.png"),
    ] {
        assert_eq!(depth_path_for(Path::new(image)), Path::new(depth), "{image}");
    }
}

#[test]
fn written_datasets_read_back() {
    let dir = TestDir::new("depth-roundtrip");
    let cfg = small(5);
    write_depth(&cfg, dir.path(), ImageFormat::Png).unwrap();
    assert!(write_depth(&cfg, dir.path(), ImageFormat::Png).is_err(), "the folder is not empty");
    let ds = open_depth(dir.path(), &DepthUnits::default()).unwrap();
    assert_eq!((ds.train.len(), ds.val.len(), ds.test.len()), (4, 1, 0));
    assert!(ds.report.issues.is_empty(), "{:?}", ds.report);
    for (split, first) in [(&ds.train, 0), (&ds.val, 4)] {
        for i in 0..split.len() {
            let (got, want) = (split.get(i).unwrap(), generate_depth(&cfg, first + i).unwrap());
            assert_eq!(got.image.data, want.image.data);
            for (a, b) in got.depth.data.iter().zip(&want.depth.data) {
                assert!((a - b).abs() < 6e-4 && (*a == 0.0) == (*b == 0.0), "{a} is not {b}");
            }
        }
    }
    assert!(ds.val.get(1).is_err());
}

#[test]
fn maps_with_8_bits_are_marked() {
    let dir = TestDir::new("depth-bits");
    let cfg = SyntheticDepthConfig { val_fraction: 0.0, ..small(2) };
    write_depth(&cfg, dir.path(), ImageFormat::Png).unwrap();
    let marks = || -> Vec<bool> {
        let ds = open_depth(dir.path(), &DepthUnits::default()).unwrap();
        ds.train.entries().iter().map(|e| e.normalized).collect()
    };
    assert_eq!(marks(), [false, false]);
    let second = open_depth(dir.path(), &DepthUnits::default()).unwrap().train.entries()[1].clone();
    let size = crate::image::probe_size(&second.image).unwrap();
    image::GrayImage::from_pixel(size.0, size.1, image::Luma([7])).save(&second.depth).unwrap();
    assert_eq!(marks(), [false, true]);
}

#[test]
fn unusable_files_are_left_out_and_reported() {
    let dir = TestDir::new("depth-broken");
    let units = DepthUnits::default();
    let error = |path: &Path| open_depth(path, &units).unwrap_err().to_string();
    assert!(error(&dir.join("nowhere")).contains("not found"));
    assert!(error(dir.path()).contains("no images"));
    for sub in ["images/train/a", "depths/train/a", "images/val", "depths/val"] {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
    }
    let image = |name: &str, w, h| {
        write_image(&Image::new(w, h, [80; 3]), &dir.join("images").join(name), ImageFormat::Png).unwrap();
    };
    let depth = |name: &str, w, h| {
        let bytes = encode_depth(&map(w, h, |_, _| 2.0), 1000.0).unwrap();
        std::fs::write(dir.join("depths").join(name), bytes).unwrap();
    };
    image("train/no-depth.png", 8, 6);
    let e = error(dir.path());
    assert!(e.contains("no image has a usable depth map") && e.contains("no-depth.png"), "{e}");

    image("train/a/good.png", 8, 6);
    depth("train/a/good.png", 8, 6);
    image("val/half.png", 9, 7);
    depth("val/half.png", 4, 3);
    image("val/turned.png", 80, 60);
    depth("val/turned.png", 60, 80);
    image("val/color.png", 8, 6);
    std::fs::write(dir.join("depths/val/color.png"), png_of(&[9; 144], 8, 6, ExtendedColorType::Rgb8))
        .unwrap();
    std::fs::write(dir.join("images/val/broken.jpg"), b"nope").unwrap();
    let ds = open_depth(dir.path(), &units).unwrap();
    let names = |s: &DepthFiles| -> Vec<_> {
        s.entries().iter().map(|e| e.depth.file_name().unwrap().to_str().unwrap().to_string()).collect()
    };
    assert_eq!((names(&ds.train), names(&ds.val)), (vec!["good.png".into()], vec!["half.png".to_string()]));
    assert_eq!(
        (ds.report.broken_labels(), ds.report.skipped_label_images(), ds.report.skipped_images()),
        (3, 3, 1)
    );
    for part in ["no depth map", "aspect ratio", "grayscale"] {
        assert!(ds.report.issues.iter().any(|i| i.message.contains(part)), "{part}: {:?}", ds.report.issues);
    }
    // One split alone: the report says nothing about the other, and a split without images is no error.
    let train = open_depth_splits(dir.path(), &units, &[Split::Train]).unwrap();
    assert_eq!(
        (names(&train.train), train.val.len(), train.report.left_out()),
        (vec!["good.png".into()], 0, 1)
    );
    assert_eq!(open_depth_splits(dir.path(), &units, &[Split::Val]).unwrap().report.left_out(), 3);
    assert!(open_depth_splits(dir.path(), &units, &[Split::Test]).unwrap().test.is_empty());
    // A file that changes after opening gives an error, not a wrong pair.
    depth("val/half.png", 3, 4);
    assert!(ds.val.get(0).unwrap_err().to_string().contains("aspect ratio"));
    std::fs::write(dir.join(crate::unfinished::MARKER), "").unwrap();
    assert!(matches!(open_depth(dir.path(), &units), Err(DataError::Unfinished(_))));
}

/// Fails for image 1.
struct Damaged(SyntheticDepth);

impl DepthDataset for Damaged {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn get(&self, index: usize) -> Result<DepthSample> {
        if index == 1 { bail_cfg!("damaged") } else { self.0.get(index) }
    }
}

#[test]
fn batches_depend_on_seed_and_epoch_only() {
    let data =
        SyntheticDepth::new(SyntheticDepthConfig { val_fraction: 0.0, ..small(5) }, Split::Train).unwrap();
    let cfg = DepthLoaderConfig { batch_size: 2, imgsz: 32, ..Default::default() };
    let run = |cfg: &DepthLoaderConfig, epoch| -> Vec<DepthBatch> {
        epoch_batches(&data, cfg, epoch).unwrap().map(Result::unwrap).collect()
    };
    let (a, b) = (run(&cfg, 1), run(&cfg, 1));
    assert_eq!(a.iter().map(|b| b.shape[0]).collect::<Vec<_>>(), [2, 2, 1]);
    for (a, b) in a.iter().zip(&b) {
        assert_eq!((&a.images, &a.depths), (&b.images, &b.depths));
        assert_eq!((a.shape[1..].to_vec(), a.depth_shape[1..].to_vec()), (vec![3, 32, 32], vec![1, 8, 8]));
        assert_eq!(
            (a.images.len(), a.depths.len()),
            (a.shape.iter().product(), a.depth_shape.iter().product())
        );
    }
    assert!(a[0].depths != run(&cfg, 2)[0].depths);

    // Without changes, a batch is the letterboxed samples in order; mirrored, each row is reversed.
    let still = DepthLoaderConfig { shuffle: false, flip_lr: 0.0, ..cfg };
    let (plain, mirrored) = (run(&still, 0), run(&DepthLoaderConfig { flip_lr: 1.0, ..still }, 0));
    let first = data.get(0).unwrap().depth.letterboxed(&plain[0].letterboxes[0], 4);
    assert_eq!(plain[0].depths[..64], first.data);
    assert!(plain[0].depths[..8].iter().all(|&d| d == 0.0), "padding above a 4:3 image");
    let same = |a: f32, b: f32| (a - b).abs() < 0.4 * a.max(b);
    let pairs = plain[0].depths.chunks(8).zip(mirrored[0].depths.chunks(8));
    let agree = pairs.flat_map(|(p, m)| p.iter().zip(m.iter().rev())).filter(|(p, m)| same(**p, **m)).count();
    assert!(agree > 80, "{agree} of 96 cells");

    let damaged = Damaged(data.clone());
    let batch =
        epoch_batches(&damaged, &DepthLoaderConfig { shuffle: false, ..cfg }, 0).unwrap().next().unwrap();
    let batch = batch.unwrap();
    assert_eq!((batch.shape[0], batch.unreadable.len(), batch.unreadable[0].index), (2, 1, 1));
    for (cfg, part) in [
        (DepthLoaderConfig { batch_size: 0, ..cfg }, "batch_size"),
        (DepthLoaderConfig { imgsz: 30, ..cfg }, "multiple"),
        (DepthLoaderConfig { stride: 0, ..cfg }, "multiple"),
        (DepthLoaderConfig { flip_lr: 2.0, ..cfg }, "flip_lr"),
    ] {
        assert!(epoch_batches(&data, &cfg, 0).err().unwrap().to_string().contains(part), "{part}");
    }
}
