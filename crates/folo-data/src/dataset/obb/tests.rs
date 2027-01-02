use super::loader::ObbSample;
use super::*;
use crate::augment::AugmentConfig;
use crate::image::{Image, ImageFormat};
use crate::rng::Rng;
use crate::test_util::{assert_err_contains, write_file, write_png};
use crate::warp::Affine;
use folo_test_support::TestDir;
use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

fn random_box(rng: &mut Rng) -> ObbBox {
    ObbBox::new(
        rng.uniform(50.0, 400.0),
        rng.uniform(50.0, 400.0),
        rng.uniform(4.0, 120.0),
        rng.uniform(4.0, 120.0),
        rng.uniform(-7.0, 7.0),
    )
}

fn corner_gap(a: &ObbBox, b: &ObbBox) -> f64 {
    let (a, b) = (a.corners_f64(), b.corners_f64());
    let near = |p: [f64; 2]| b.iter().map(|q| (p[0] - q[0]).hypot(p[1] - q[1])).fold(f64::MAX, f64::min);
    a.into_iter().map(near).fold(0.0, f64::max)
}

#[track_caller]
fn assert_same_rect(a: &ObbBox, b: &ObbBox, tol: f64) {
    assert!(corner_gap(a, b) < tol && corner_gap(b, a) < tol, "{a:?} vs {b:?}: {}", corner_gap(a, b));
}

fn overlap(a: &ObbBox, b: &ObbBox) -> f64 {
    quad_intersection_area(&a.corners_f64(), &b.corners_f64())
}

#[test]
fn canonical_corners_flips_warps_and_intersection_geometry() {
    let mut rng = Rng::new(1);
    let mut boxes: Vec<ObbBox> = (0..2000).map(|_| random_box(&mut rng)).collect();
    for k in -9..=9 {
        let t = k as f32 * PI / 4.0;
        boxes.extend([t.next_down(), t, t.next_up()].map(|t| ObbBox::new(10.0, 20.0, 30.0, 8.0, t)));
    }
    boxes.extend([-1e-30, -1e-9, 1e-30].map(|t| ObbBox::new(10.0, 20.0, 30.0, 8.0, t)));
    for b in &boxes {
        let (c, l) = (b.canonical(), b.long_edge());
        assert!((0.0..FRAC_PI_2).contains(&c.angle) && c.canonical() == c, "{b:?} -> {c:?}");
        assert!(l.w >= l.h && l.angle >= -PI / 4.0 - 1e-6 && l.angle < 0.75 * PI, "{b:?} -> {l:?}");
        assert_same_rect(b, &c, 1e-3);
        assert_same_rect(b, &l, 1e-3);
    }
    let c = ObbBox::new(0.0, 0.0, 10.0, 4.0, 2.0).canonical();
    assert!((c.w, c.h) == (4.0, 10.0) && (c.angle - (2.0 - FRAC_PI_2)).abs() < 1e-6);

    let mut rng = Rng::new(2);
    for _ in 0..500 {
        let b = random_box(&mut rng);
        let mut p = b.corners();
        p.rotate_left(rng.below(4));
        if rng.chance(0.5) {
            p.reverse();
        }
        assert_same_rect(&ObbBox::from_corners(&p).unwrap(), &b, 2e-3);
        p.swap(1, 2);
        assert_same_rect(&ObbBox::from_corners(&p).unwrap(), &b, 2e-3);
    }
    assert_eq!(
        ObbBox::from_corners(&[[1.0, 1.0], [5.0, 1.0], [5.0, 3.0], [1.0, 3.0]]).unwrap(),
        ObbBox::new(3.0, 2.0, 4.0, 2.0, 0.0)
    );
    let d = ObbBox::from_corners(&[[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]).unwrap();
    assert!((d.angle - PI / 4.0).abs() < 1e-6 && (d.w - 2f32.sqrt()).abs() < 1e-6, "{d:?}");
    let trap = [[0.0f32, 0.0], [40.0, 6.0], [33.0, 21.0], [4.0, 17.0]];
    let best = ObbBox::from_corners(&trap).unwrap();
    for i in 0..1800 {
        let (s, c) = (i as f32 * PI / 1800.0).sin_cos();
        let span = |x: f32, y: f32| {
            let v = trap.map(|q| q[0] * x + q[1] * y);
            v.iter().fold(f32::MIN, |a, &b| a.max(b)) - v.iter().fold(f32::MAX, |a, &b| a.min(b))
        };
        assert!(best.area() <= span(c, s) * span(-s, c) * 1.0001);
    }
    for bad in [[[1.0, 1.0]; 4], [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], [[f32::NAN; 2]; 4]] {
        assert_eq!(ObbBox::from_corners(&bad), None);
    }
    let wide = ObbBox::new(200.0, 90.0, 120.0, 30.0, 0.6);
    assert_same_rect(&ObbLabel::from_box(0, &wide, 400, 200).to_box(400, 200).unwrap(), &wide, 1e-3);

    // Intersection against closed forms, zero-area shapes, and a pixel grid.
    let (u0, u45) = (ObbBox::new(0.0, 0.0, 1.0, 1.0, 0.0), ObbBox::new(0.0, 0.0, 1.0, 1.0, PI / 4.0));
    assert!((overlap(&u0, &u45) - (2.0 * 2f64.sqrt() - 2.0)).abs() < 1e-6);
    let (b1, b2) = (ObbBox::new(5.0, 5.0, 10.0, 2.0, 0.3), ObbBox::new(5.0, 5.0, 10.0, 2.0, 0.3 + FRAC_PI_2));
    assert!((overlap(&b1, &b2) - 4.0).abs() < 1e-5);
    assert_eq!(overlap(&ObbBox::new(0.0, 0.0, 2.0, 2.0, 0.5), &ObbBox::new(9.0, 0.0, 2.0, 2.0, 0.1)), 0.0);
    let probe = ObbBox::new(5.0, 5.0, 8.0, 4.0, 0.3);
    for flat in [[[0.0; 2]; 4], [[0.0, 0.0], [9.0, 9.0], [9.0, 9.0], [0.0, 0.0]], [[f64::NAN; 2]; 4]] {
        assert_eq!(quad_intersection_area(&probe.corners_f64(), &flat), 0.0, "{flat:?}");
    }
    assert_eq!((probe.visible_fraction(0.0, 0.0), probe.visible_fraction(0.0, 9.0)), (0.0, 0.0));
    assert!(ObbBox::from_corners_f64(&[[0.0, 0.0], [1e39, 0.0], [1e39, 1e39], [0.0, 1e39]]).is_none());

    let mut rng = Rng::new(3);
    for _ in 0..40 {
        let a = random_box(&mut rng);
        let b = ObbBox {
            cx: a.cx + rng.uniform(-40.0, 40.0),
            cy: a.cy + rng.uniform(-40.0, 40.0),
            ..random_box(&mut rng)
        };
        let got = overlap(&a, &b);
        assert!((overlap(&a, &a) - a.area() as f64).abs() < 1e-3 * a.area() as f64);
        assert!((got - overlap(&b, &a)).abs() < 1e-6 * (1.0 + got));
        let mut p = a.corners_f64();
        p.reverse();
        assert!((quad_intersection_area(&p, &b.corners_f64()) - got).abs() < 1e-6 * (1.0 + got));
        let inside = |o: &ObbBox, x: f32, y: f32| {
            let ((s, c), dx, dy) = (o.angle.sin_cos(), x - o.cx, y - o.cy);
            (dx * c + dy * s).abs() <= 0.5 * o.w && (-dx * s + dy * c).abs() <= 0.5 * o.h
        };
        let [x1, y1, x2, y2] = a.aabb();
        let (n, cell) = (300, (x2 - x1).max(y2 - y1) / 300.0);
        let hits = (0..n * n)
            .filter(|i| {
                let (x, y) = (x1 + ((i % n) as f32 + 0.5) * cell, y1 + ((i / n) as f32 + 0.5) * cell);
                inside(&a, x, y) && inside(&b, x, y)
            })
            .count();
        assert!((got - hits as f64 * (cell as f64).powi(2)).abs() < 0.02 * a.area() as f64 + 1.0);
    }

    let mut rng = Rng::new(4);
    let (w, h) = (640.0f32, 480.0f32);
    for _ in 0..200 {
        let b = random_box(&mut rng);
        let by_c = |f: &dyn Fn([f32; 2]) -> [f32; 2]| ObbBox::from_corners(&b.corners().map(f)).unwrap();
        assert_same_rect(&b.flip_lr(w), &by_c(&|[x, y]| [w - x, y]), 5e-3);
        assert_same_rect(&b.flip_ud(h), &by_c(&|[x, y]| [x, h - y]), 5e-3);
        assert_same_rect(&b.flip_lr(w).flip_lr(w), &b, 1e-3);
        let deg = rng.uniform(-180.0, 180.0);
        let m = Affine::rotate(deg as f64).then(&Affine::scale(0.5, 0.5)).then(&Affine::translate(7.0, -3.0));
        let t = b.transform(&m).unwrap();
        assert!((t.area() - 0.25 * b.area()).abs() < 1e-3 * b.area());
        let want =
            ObbBox { w: 0.5 * b.w, h: 0.5 * b.h, angle: b.angle - deg.to_radians(), cx: t.cx, cy: t.cy };
        assert_same_rect(&t, &want, 5e-3);
    }
    assert!((ObbBox::new(0.0, 50.0, 20.0, 10.0, 0.0).visible_fraction(100.0, 100.0) - 0.5).abs() < 1e-6);
    assert_eq!(ObbBox::new(-50.0, 50.0, 20.0, 10.0, 0.7).visible_fraction(100.0, 100.0), 0.0);
}

#[test]
fn labels_io_synthetic_and_validation() {
    let text = "0 0.1 0.1 0.5 0.1 0.5 0.3 0.1 0.3\n\n2 0.5 0.5 0.2 0.4\n0 0.1 0.1 0.5 0.1 0.5 0.3 0.1 0.3\n1 -0.005 0.2 0.3 0.2 0.3 0.4 0 0.4\n";
    let (labels, warnings) = parse_obb_labels(text, Some(3)).unwrap();
    assert_eq!(labels.iter().map(|l| l.class).collect::<Vec<_>>(), [0, 2, 1]);
    assert_eq!(warnings, ["1 duplicate label(s) dropped", "1 label(s) clipped to the image"]);
    assert_same_rect(&labels[0].to_box(200, 100).unwrap(), &ObbBox::new(60.0, 20.0, 80.0, 20.0, 0.0), 1e-3);
    assert_same_rect(&labels[1].to_box(200, 100).unwrap(), &ObbBox::new(100.0, 50.0, 40.0, 40.0, 0.0), 1e-3);
    for (line, why) in [
        ("0 0.1 0.1 0.5", "got 4"),
        ("0 0.1 0.1 0.5 0.1 0.5 0.3 0.1 0.3 0.2", "got 10"),
        ("0 0.1 0.1 0.5 0.1 0.5 0.3 0.1 1.3", "outside [0, 1]"),
        ("3 0.1 0.1 0.5 0.1 0.5 0.3 0.1 0.3", "class id 3 out of range"),
        ("0.5 0.1 0.1 0.5 0.1 0.5 0.3 0.1 0.3", "non-negative integer"),
        ("0 nan 0.1 0.5 0.1 0.5 0.3 0.1 0.3", "not a finite number"),
        ("0 0.5 0.5 -0.2 0.4", "negative box size"),
    ] {
        let e = parse_obb_labels(&format!("0 0.5 0.5 0.1 0.1\n{line}"), Some(3)).unwrap_err();
        assert!(e.starts_with("line 2: ") && e.contains(why), "{line}: {e}");
    }
    let mut rng = Rng::new(5);
    let made: Vec<ObbLabel> = (0..20)
        .map(|_| ObbLabel::from_box(rng.below(5) as u32, &random_box(&mut rng), 600, 700))
        .filter(|l| l.corners.iter().flatten().all(|v| (0.0..=1.0).contains(v)))
        .collect();
    assert_eq!(parse_obb_labels(&format_obb_labels(&made), None).unwrap().0, made);

    // Written dataset roundtrip + bad settings leave directory untouched.
    let dir = TestDir::new("obb-io");
    let cfg = SyntheticObbConfig { images: 10, imgsz: 96, seed: 3, ..Default::default() };
    let bad_dir = dir.join("bad_synth");
    assert!(
        write_synthetic_obb(
            &SyntheticObbConfig { aspect: [0.5, 2.0], ..cfg.clone() },
            &bad_dir,
            ImageFormat::Png
        )
        .is_err()
    );
    assert!(!bad_dir.exists());
    let out = dir.join("shapes");
    let w = write_synthetic_obb(&cfg, &out, ImageFormat::Png).unwrap();
    assert_eq!(w.splits, [8, 2]);
    assert!(write_synthetic_obb(&cfg, &out, ImageFormat::Png).is_err());
    for path in [out, w.yaml] {
        let ds = open_obb(&path).unwrap();
        assert!(ds.report.issues.is_empty() && ds.classes == OBB_SHAPES);
        assert_eq!((ds.train.len(), ds.val.len(), ds.test.len()), (8, 2, 0));
        for (set, split) in [(&ds.train, Split::Train), (&ds.val, Split::Val)] {
            let synth = SyntheticObb::new(cfg.clone(), split).unwrap();
            for i in 0..set.len() {
                let (a, b) = (set.get(i).unwrap(), synth.get(i).unwrap());
                assert_eq!((&a.image, a.boxes.len()), (&b.image, b.boxes.len()));
                for (x, y) in a.boxes.iter().zip(&b.boxes) {
                    assert_eq!(x.class, y.class);
                    assert_same_rect(&x.bbox, &y.bbox, 2e-3);
                }
            }
        }
    }

    // Broken files reported and left out.
    let bdir = dir.join("broken");
    ["a", "b", "c"]
        .into_iter()
        .for_each(|n| write_png(&bdir.join(format!("images/train/{n}.png")), 40, 20, [9; 3]));
    write_file(&bdir.join("images/train/d.png"), b"not a png");
    write_file(
        &bdir.join("labels/train/a.txt"),
        "4 0.1 0.1 0.5 0.1 0.5 0.3 0.1 0.3\n0 0.1 0.1 0.2 0.2 0.3 0.3 0.4 0.4\n",
    );
    write_file(&bdir.join("labels/train/b.txt"), "0 1 2 3\n");
    let ds = open_obb(&bdir).unwrap();
    let names: Vec<_> = ds.train.entries.iter().map(|e| e.image.file_stem().unwrap().to_owned()).collect();
    assert_eq!(
        (names, ds.train.entries[0].boxes.len(), ds.classes.len()),
        (vec!["a".into(), "c".into()], 1, 5)
    );
    assert_eq!(
        (ds.report.broken_labels(), ds.report.skipped_images(), ds.report.count(IssueKind::LabelWarning)),
        (1, 1, 1)
    );
    assert!(open_obb(bdir.join("labels")).is_err());

    // Synthetic config checks & non-overlap guarantees.
    let ok = SyntheticObbConfig::default();
    for bad in [
        SyntheticObbConfig { classes: vec![], ..ok.clone() },
        SyntheticObbConfig { classes: vec!["bar".into(), "bar".into()], ..ok.clone() },
        SyntheticObbConfig { classes: vec!["boat".into()], ..ok.clone() },
        SyntheticObbConfig { imgsz: 16, ..ok.clone() },
        SyntheticObbConfig { min_objects: 9, ..ok.clone() },
        SyntheticObbConfig { long_side: [0.5, 0.2], ..ok.clone() },
        SyntheticObbConfig { aspect: [0.5, 2.0], ..ok.clone() },
        SyntheticObbConfig { max_overlap: 2.0, ..ok.clone() },
    ] {
        assert!(matches!(SyntheticObb::new(bad, Split::Train), Err(DataError::Config(_))));
    }
    let set = SyntheticObb::new(SyntheticObbConfig { images: 30, imgsz: 128, ..ok }, Split::Train).unwrap();
    for i in 0..set.len() {
        let s = set.get(i).unwrap();
        for (j, t) in s.boxes.iter().enumerate() {
            assert!(t.bbox.visible_fraction(128.0, 128.0) > 0.9999);
            for o in &s.boxes[..j] {
                assert!(overlap(&t.bbox, &o.bbox) <= 0.1001 * t.bbox.area().min(o.bbox.area()) as f64);
            }
        }
    }
    assert!(set.get(set.len()).is_err());
}

struct WhiteBars(Vec<ObbSample>);
impl ObbSource for WhiteBars {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn get(&self, index: usize) -> Result<ObbSample> {
        Ok(self.0[index].clone())
    }
    fn class_names(&self) -> &[String] {
        &[]
    }
}

fn bar_sample(w: u32, h: u32, bbox: ObbBox) -> ObbSample {
    let (mut image, (s, c)) = (Image::new(w, h, [0; 3]), bbox.angle.sin_cos());
    for (i, px) in image.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (dx, dy) = ((i % w as usize) as f32 + 0.5 - bbox.cx, (i / w as usize) as f32 + 0.5 - bbox.cy);
        if (dx * c + dy * s).abs() <= bbox.w * 0.5 && (dy * c - dx * s).abs() <= bbox.h * 0.5 {
            px.fill(255);
        }
    }
    ObbSample { image, boxes: vec![ObbTarget { class: 0, bbox: bbox.canonical() }] }
}

#[test]
fn loader_augment_mosaic_clipping_epochs_and_validation() {
    let mut rng = Rng::new(9);
    let bars = Arc::new(WhiteBars(
        (0..6)
            .map(|_| {
                bar_sample(
                    160,
                    120,
                    ObbBox::new(
                        rng.uniform(60.0, 100.0),
                        rng.uniform(50.0, 70.0),
                        60.0,
                        24.0,
                        rng.uniform(0.0, PI),
                    ),
                )
            })
            .collect(),
    ));
    let geometry = AugmentConfig { hsv: [0.0; 3], shear: 0.0, mosaic: 0.0, ..aerial_augment() };
    let plane = 128 * 128;
    for (name, augment) in [
        ("letterbox", None),
        ("affine", Some(geometry)),
        ("mosaic", Some(AugmentConfig { mosaic: 1.0, ..geometry })),
    ] {
        let loader = ObbLoader::new(
            bars.clone(),
            ObbLoaderConfig { batch_size: 4, imgsz: 128, augment, seed: 5, ..Default::default() },
        )
        .unwrap();
        assert_eq!(loader.num_batches(), 2);
        let mut seen = 0;
        for b in (0..4).flat_map(|e| loader.epoch(e)).map(Result::unwrap) {
            for (i, boxes) in b.targets.iter().enumerate() {
                let red = &b.images[i * 3 * plane..][..plane];
                for t in boxes {
                    assert!((0.0..FRAC_PI_2).contains(&t.bbox.angle));
                    let ((s, c), mut sum, mut n) = (t.bbox.angle.sin_cos(), 0.0f32, 0usize);
                    for k in 0..225 {
                        let (u, v) = (
                            ((k % 15) as f32 - 7.0) / 17.0 * t.bbox.w,
                            ((k / 15) as f32 - 7.0) / 17.0 * t.bbox.h,
                        );
                        let (x, y) = (t.bbox.cx + u * c - v * s, t.bbox.cy + u * s + v * c);
                        if (0.0..128.0).contains(&x) && (0.0..128.0).contains(&y) {
                            sum += (red[y as usize * 128 + x as usize] * 255.0).round();
                            n += 1;
                        }
                    }
                    assert!(sum / n as f32 > 215.0, "{name}: {:?} mean {}", t.bbox, sum / n as f32);
                    seen += 1;
                }
            }
        }
        assert!(seen >= 15, "{name}: only {seen} boxes");
    }

    // Corner boxes cut off by mosaic do not reappear on padding.
    let corners = Arc::new(WhiteBars(
        (0..4)
            .map(|i| {
                let [cx, cy] = [i % 2, i / 2].map(|s| if s == 0 { 14.0f32 } else { 114.0 });
                bar_sample(128, 128, ObbBox::new(cx, cy, 24.0, 16.0, 0.0))
            })
            .collect(),
    ));
    let zoom_aug = AugmentConfig {
        mosaic: 1.0,
        degrees: 180.0,
        scale_min: Some(0.4),
        scale_max: Some(0.6),
        shear: 0.0,
        hsv: [0.0; 3],
        ..Default::default()
    };
    let loader = ObbLoader::new(
        corners,
        ObbLoaderConfig { batch_size: 4, imgsz: 128, augment: Some(zoom_aug), ..Default::default() },
    )
    .unwrap();
    let (mut seen, mut cut) = (0, 0);
    for b in (0..40).flat_map(|e| loader.epoch(e)).map(Result::unwrap) {
        for (i, boxes) in b.targets.iter().enumerate() {
            let red = &b.images[i * 3 * plane..][..plane];
            for t in boxes {
                let (s, c) = t.bbox.angle.sin_cos();
                let white = (0..400)
                    .filter(|k| {
                        let (u, v) = (
                            ((k % 20) as f32 - 9.5) / 20.0 * t.bbox.w,
                            ((k / 20) as f32 - 9.5) / 20.0 * t.bbox.h,
                        );
                        let (x, y) = (t.bbox.cx + u * c - v * s, t.bbox.cy + u * s + v * c);
                        (0.0..128.0).contains(&x)
                            && (0.0..128.0).contains(&y)
                            && red[y as usize * 128 + x as usize] > 0.8
                    })
                    .count() as f32
                    / 400.0;
                assert!(white > 0.02, "{:?} shows nothing of its object", t.bbox);
                seen += 1;
                cut += usize::from(white < 0.5);
            }
        }
    }
    assert!((200..600).contains(&seen) && cut > 0, "{seen} boxes, {cut} cut");

    // Epoch reproducibility, full coverage, drop_last, and unsupported augment rejection.
    let src = Arc::new(
        SyntheticObb::new(
            SyntheticObbConfig { images: 9, imgsz: 64, val_fraction: 0.0, ..Default::default() },
            Split::Train,
        )
        .unwrap(),
    );
    let cfg = ObbLoaderConfig { batch_size: 4, imgsz: 64, seed: 1, epochs: 4, ..Default::default() };
    let run = |cfg: ObbLoaderConfig, e| {
        ObbLoader::new(src.clone(), cfg).unwrap().epoch(e).map(Result::unwrap).collect::<Vec<_>>()
    };
    let (a, b) = (run(cfg, 0), run(cfg, 1));
    assert!(a == run(cfg, 0) && a[0].indices != b[0].indices);
    assert_eq!(a.iter().map(|b| b.shape[0]).collect::<Vec<_>>(), [4, 4, 1]);
    let mut all: Vec<usize> = a.iter().flat_map(|b| b.indices.clone()).collect();
    all.sort_unstable();
    assert_eq!(all, (0..9).collect::<Vec<_>>());
    assert_eq!(
        (
            run(ObbLoaderConfig::val(4, 64), 0)[0].indices.as_slice(),
            run(ObbLoaderConfig { drop_last: true, ..cfg }, 0).len()
        ),
        ([0, 1, 2, 3].as_slice(), 2)
    );
    for bad in [
        ObbLoaderConfig { batch_size: 0, ..cfg },
        ObbLoaderConfig { imgsz: 0, ..cfg },
        ObbLoaderConfig { augment: Some(AugmentConfig { mosaic: 2.0, ..Default::default() }), ..cfg },
    ] {
        assert!(ObbLoader::new(src.clone(), bad).is_err());
    }
    for (name, change) in [
        ("mixup", (|a| a.mixup = 0.1) as fn(&mut AugmentConfig)),
        ("cutmix", |a| a.cutmix = 0.1),
        ("copy_paste", |a| a.copy_paste = 0.1),
        ("blur_prob", |a| a.blur_prob = 0.1),
        ("gray_prob", |a| a.gray_prob = 0.1),
        ("erasing_prob", |a| a.erasing_prob = 0.1),
        ("bgr_prob", |a| a.bgr_prob = 0.1),
        ("perspective", |a| a.perspective = 0.001),
    ] {
        let mut augment = AugmentConfig::default();
        change(&mut augment);
        assert_err_contains(
            ObbLoader::new(src.clone(), ObbLoaderConfig { augment: Some(augment), ..cfg }),
            &format!("augment.{name} "),
        );
    }
}
