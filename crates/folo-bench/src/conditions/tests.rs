//! Condition tests: ids, sizes, severities, seeded determinism, box movement, severity monotonicity,
//! resolution scaling, occlusion coverage, rendering, oversized buffers, and the docs/BENCH.md table check.

use super::encoding::encode_jpeg_quality;
use super::*;
use crate::Error;
use folo_api::{BBox, BENCH_SEVERITIES};
use image::RgbImage;

fn scene(w: u32, h: u32) -> RgbImage {
    RgbImage::from_fn(w, h, |x, y| {
        let (fx, fy) = (x as f32 / w.max(1) as f32, y as f32 / h.max(1) as f32);
        let check = ((x / 16 + y / 16) % 2) as f32;
        let stripe = (x % 4 < 2) as u8 as f32;
        let mut p = [
            (40.0 + 150.0 * fx + 40.0 * check) as u8,
            (60.0 + 120.0 * fy + 30.0 * stripe) as u8,
            (90.0 + 80.0 * (1.0 - fx) + 40.0 * check) as u8,
        ];
        if (w / 5..w / 3).contains(&x) && (h / 4..h / 2).contains(&y) {
            p = [230, 40, 30];
        }
        if (w / 2..w * 4 / 5).contains(&x) && (h / 2..h * 5 / 6).contains(&y) {
            p = [20, 30, 200];
        }
        image::Rgb(p)
    })
}

fn bx(x1: f32, y1: f32, x2: f32, y2: f32) -> BBox {
    BBox { class: 0, x1, y1, x2, y2 }
}

fn mean(img: &RgbImage) -> f64 {
    img.as_raw().iter().map(|&v| v as f64).sum::<f64>() / img.as_raw().len() as f64
}

fn std(img: &RgbImage) -> f64 {
    let m = mean(img);
    (img.as_raw().iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / img.as_raw().len() as f64).sqrt()
}

fn hf(img: &RgbImage) -> f64 {
    let (w, h) = img.dimensions();
    let mut s = 0.0;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let (p, r, d) = (img.get_pixel(x, y), img.get_pixel(x + 1, y), img.get_pixel(x, y + 1));
            for c in 0..3 {
                s += (p[c] as f64 - r[c] as f64).abs() + (p[c] as f64 - d[c] as f64).abs();
            }
        }
    }
    s / (w as f64 * h as f64)
}

fn diff(a: &RgbImage, b: &RgbImage) -> f64 {
    a.as_raw().iter().zip(b.as_raw()).map(|(&x, &y)| (x as f64 - y as f64).abs()).sum::<f64>()
        / a.as_raw().len() as f64
}

fn run(c: Condition, s: u8, img: &RgbImage) -> RgbImage {
    apply(c, s, img, &[bx(10.0, 10.0, 60.0, 50.0)], 7).unwrap().0
}

#[test]
fn catalog_sizes_seeds_and_boxes() {
    for c in Condition::ALL {
        assert_eq!(Condition::parse(c.id()), Some(c));
    }
    assert_eq!((Condition::parse("Haze"), Condition::parse("")), (None, None));

    // Tiny, odd, and empty sizes keep dimensions deterministically across all conditions & severities.
    for (w, h) in [(0, 4), (1, 1), (1, 17), (17, 1), (2, 2), (7, 5), (33, 17)] {
        let img = scene(w, h);
        let b = [bx(0.0, 0.0, 3.0, 3.0)];
        for c in Condition::ALL {
            for s in 1..=BENCH_SEVERITIES {
                let first = apply(c, s, &img, &b, 1).unwrap();
                assert_eq!((first.0.dimensions(), first.1.len()), ((w, h), 1), "{} s{s} {w}x{h}", c.id());
                assert_eq!(first, apply(c, s, &img, &b, 1).unwrap());
                assert_eq!(moved_boxes(c, s, w, h, &b).unwrap(), first.1);
            }
        }
    }

    // Invalid severities rejected.
    let img8 = scene(8, 8);
    for s in [0, 6, 255] {
        assert_eq!(apply(Condition::Haze, s, &img8, &[], 0), Err(Error::Severity(s)));
    }
    assert_eq!(moved_boxes(Condition::Distance, 0, 10, 10, &[]), Err(Error::Severity(0)));
    assert!(render(&[], Condition::Haze, 0, &[], 0).is_err());

    // Seeds, box preservation (except Distance), and oversized backing buffers (non-3-aligned + full extra row).
    let img = scene(96, 64);
    let boxes = [bx(5.0, 5.0, 60.0, 40.0), bx(f32::NAN, 0.0, 3.0, 3.0)];
    let oversized: Vec<RgbImage> = [1usize, 96 * 3]
        .into_iter()
        .map(|extra| {
            let mut padded = img.as_raw().to_vec();
            padded.extend((0..extra).map(|i| (i * 37) as u8));
            RgbImage::from_raw(96, 64, padded).unwrap()
        })
        .collect();
    for c in Condition::ALL {
        let a = apply(c, 3, &img, &boxes, 11).unwrap();
        let b = apply(c, 3, &img, &boxes, 12).unwrap();
        let seeded = matches!(
            c,
            Condition::LowLight | Condition::SensorNoise | Condition::MotionBlur | Condition::Occlusion
        );
        assert_eq!(a.0 != b.0, seeded, "{}", c.id());
        assert_eq!(a.1[0] != boxes[0], c.moves_boxes(), "{}", c.id());
        assert!(a.1[1].x1.is_nan());
        let expected = apply(c, 3, &img, &[boxes[0]], 11).unwrap();
        for ov_img in &oversized {
            let (ov, ov_boxes) = apply(c, 3, ov_img, &[boxes[0]], 11).unwrap();
            assert_eq!((ov.as_raw(), &ov_boxes), (expected.0.as_raw(), &expected.1));
        }
    }
    let s = variant_seed(0, "img_1", Condition::Haze, 3);
    assert_eq!(s, variant_seed(0, "img_1", Condition::Haze, 3));
    for o in [
        variant_seed(1, "img_1", Condition::Haze, 3),
        variant_seed(0, "img_2", Condition::Haze, 3),
        variant_seed(0, "img_1", Condition::Defocus, 3),
        variant_seed(0, "img_1", Condition::Haze, 4),
    ] {
        assert_ne!(o, s);
    }
}

#[test]
fn effects_scale_and_geometry_invariants() {
    // 1. Severity monotonicity on 480x360.
    let img = scene(480, 360);
    let at = |c: Condition| -> Vec<RgbImage> { (1..=5).map(|s| run(c, s, &img)).collect() };
    let mono = |name: &str, v: Vec<f64>, base: f64, rising: bool| {
        let ok = |a: f64, b: f64| if rising { b > a } else { b < a };
        assert!(ok(base, v[0]) && v.windows(2).all(|p| ok(p[0], p[1])), "{name}: {base} -> {v:?}");
    };
    let red = |i: &RgbImage| i.pixels().map(|p| p[0] as f64).sum::<f64>();
    let changed = |i: &RgbImage| i.as_raw().iter().zip(img.as_raw()).filter(|(a, b)| a != b).count() as f64;
    mono("low_light", at(Condition::LowLight).iter().map(mean).collect(), mean(&img), false);
    mono("overexposure", at(Condition::Overexposure).iter().map(mean).collect(), mean(&img), true);
    mono("low_contrast", at(Condition::LowContrast).iter().map(std).collect(), std(&img), false);
    mono("defocus", at(Condition::Defocus).iter().map(hf).collect(), hf(&img), false);
    mono("motion", at(Condition::MotionBlur).iter().map(hf).collect(), hf(&img), false);
    mono("noise", at(Condition::SensorNoise).iter().map(|v| diff(v, &img)).collect(), 0.0, true);
    mono("haze", at(Condition::Haze).iter().map(std).collect(), std(&img), false);
    mono("cast red", at(Condition::ColorCast).iter().map(red).collect(), red(&img), false);
    let jpeg: Vec<f64> = at(Condition::Jpeg).iter().map(|v| diff(v, &img)).collect();
    mono("jpeg err", vec![jpeg[0], jpeg[2], jpeg[4]], 0.0, true);
    let sizes: Vec<f64> =
        JPEG_QUALITY.iter().map(|&q| encode_jpeg_quality(&img, q).unwrap().len() as f64).collect();
    mono("jpeg bytes", sizes, encode_jpeg(&img).unwrap().len() as f64, false);
    mono("low_res", at(Condition::LowResolution).iter().map(hf).collect(), hf(&img), false);
    mono("occlusion", at(Condition::Occlusion).iter().map(changed).collect(), 0.0, true);
    let widths = (1..=5)
        .map(|s| {
            let b = moved_boxes(Condition::Distance, s, 480, 360, &[bx(10.0, 10.0, 110.0, 90.0)]).unwrap()[0];
            (b.x2 - b.x1) as f64
        })
        .collect();
    mono("distance width", widths, 100.0, false);

    // 2. Distance moves boxes identically to pixels.
    for (w, h, s) in [(640u32, 480u32, 3u8), (320, 200, 5), (300, 300, 1)] {
        let (x1, y1, x2, y2) = (100u32, 40u32, 220u32, 160u32);
        let rect = RgbImage::from_fn(w, h, |x, y| {
            image::Rgb(if (x1..x2).contains(&x) && (y1..y2).contains(&y) { [255; 3] } else { [0; 3] })
        });
        let (out, b) =
            apply(Condition::Distance, s, &rect, &[bx(x1 as f32, y1 as f32, x2 as f32, y2 as f32)], 0)
                .unwrap();
        let (mut lo, mut hi) = ((u32::MAX, u32::MAX), (0, 0));
        for (x, y, p) in out.enumerate_pixels() {
            if p[0] >= 128 {
                lo = (lo.0.min(x), lo.1.min(y));
                hi = (hi.0.max(x + 1), hi.1.max(y + 1));
            }
        }
        for (got, want) in [(lo.0, b[0].x1), (lo.1, b[0].y1), (hi.0, b[0].x2), (hi.1, b[0].y2)] {
            assert!((got as f32 - want).abs() <= 0.5, "{w}x{h} s{s}: {lo:?}..{hi:?} vs {:?}", b[0]);
        }
    }
    assert_eq!(
        moved_boxes(Condition::Distance, 3, 640, 480, &[bx(100.0, 40.0, 220.0, 160.0)]).unwrap()[0],
        bx(210.0, 140.0, 270.0, 200.0)
    );

    // 3. Pixel-sized blur/resampling effects scale with the long side.
    let spread = |c: Condition, w: u32| {
        let step = RgbImage::from_fn(w, w / 2, |x, _| image::Rgb(if x < w / 2 { [0; 3] } else { [255; 3] }));
        let out = run(c, 3, &step);
        (0..w).map(|x| out.get_pixel(x, w / 4)[0]).map(|v| v.min(255 - v) as f64 / 255.0).sum::<f64>()
    };
    for c in [Condition::Defocus, Condition::MotionBlur, Condition::LowResolution] {
        let (a, b) = (spread(c, 640), spread(c, 1280));
        assert!(a > 0.5 && (b / a - 2.0).abs() < 0.2, "{}: {a} {b}", c.id());
    }

    // 4. Occlusion covers the planned share inside the box and ignores degenerate boxes.
    let green = RgbImage::from_pixel(200, 200, image::Rgb([0, 255, 0]));
    for s in 1..=5u8 {
        let (out, _) = apply(Condition::Occlusion, s, &green, &[bx(20.0, 20.0, 120.0, 100.0)], 9).unwrap();
        let covered = out.pixels().filter(|p| p[1] != 255).count() as f32;
        let want = OCCLUSION_AREA[s as usize - 1] * 8000.0;
        assert!((covered - want).abs() <= 0.06 * want + 120.0, "s{s}: {covered} vs {want}");
        assert!(
            out.enumerate_pixels()
                .all(|(x, y, p)| p[1] == 255 || ((20..120).contains(&x) && (20..100).contains(&y)))
        );
    }
    let odd = [bx(-50.0, -50.0, -10.0, -10.0), bx(f32::NAN, 0.0, 10.0, 10.0), bx(5.0, 5.0, 5.0, 50.0)];
    assert_eq!(apply(Condition::Occlusion, 5, &green, &odd, 9).unwrap().0, green);

    // 5. Render decodes, applies, and encodes canonically.
    let small = scene(120, 80);
    let mut png = Vec::new();
    small.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    let r = render(&png, Condition::Distance, 3, &[bx(10.0, 10.0, 50.0, 40.0)], 5).unwrap();
    let (want, want_boxes) = apply(Condition::Distance, 3, &small, &[bx(10.0, 10.0, 50.0, 40.0)], 5).unwrap();
    assert_eq!((r.width, r.height, r.boxes, &r.jpeg), (120, 80, want_boxes, &encode_jpeg(&want).unwrap()));
    assert_eq!(decode(&r.jpeg).unwrap().dimensions(), (120, 80));
    assert!(matches!(render(b"not an image", Condition::Haze, 1, &[], 0), Err(Error::Decode(_))));
    assert!(matches!(encode_jpeg(&RgbImage::new(0, 3)), Err(Error::Encode(_))));
}

#[test]
fn docs_table_is_in_step() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/BENCH.md");
    let doc = std::fs::read_to_string(path).expect("docs/BENCH.md").replace("\r\n", "\n");
    let begin = doc.find("<!-- conditions:begin").expect("begin marker");
    let begin = begin + doc[begin..].find('\n').expect("end of the begin marker") + 1;
    let end = doc.find("<!-- conditions:end -->").expect("end marker");
    let want = markdown_table();
    if std::env::var_os("FOLO_BLESS").is_some() {
        std::fs::write(path, format!("{}{want}{}", &doc[..begin], &doc[end..])).unwrap();
        return;
    }
    assert!(
        doc[begin..end] == want,
        "docs/BENCH.md's conditions table differs from crates/folo-bench/src/conditions/mod.rs; regenerate \
         it with `FOLO_BLESS=1 cargo test -p folo-bench docs_table_is_in_step`"
    );
}
