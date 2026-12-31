use super::*;
use crate::rng::Rng;
use crate::test_util::noisy_bytes;

fn reference(rgb: &[u8], width: u32, height: u32, quality: u8) -> Vec<u8> {
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
        .encode(rgb, width, height, image::ExtendedColorType::Rgb8)
        .unwrap();
    out
}

/// Whether this CPU has the fast path at all.
fn supported() -> bool {
    encode(&[0; 3], 1, 1, 50).is_some()
}

fn check(rgb: &[u8], width: u32, height: u32, quality: u8, what: &str) {
    if supported() {
        let got = encode(rgb, width, height, quality).unwrap();
        assert!(got == reference(rgb, width, height, quality), "{what}, {width}x{height}, quality {quality}");
    }
}

#[test]
fn files_equal_those_of_image() {
    let mut rng = Rng::new(9);
    // Every number of pixels in the last pair of blocks, one block and many, tall and wide.
    let sizes = (1..=33).map(|w| (w, 9)).chain([(8, 8), (16, 16), (17, 1), (1, 65), (64, 64), (131, 67)]);
    for (w, h) in sizes {
        let n = (w * h * 3) as usize;
        let noise = noisy_bytes(u64::from(w), n);
        // Extremes give the largest coefficients, runs of 0xFF bytes and long runs of zeros.
        let extremes: Vec<u8> = noise.iter().map(|&v| if v < 128 { 0 } else { 255 }).collect();
        let at = |i: usize| (i / 3 % w as usize, i / 3 / w as usize);
        let ramp: Vec<u8> = (0..n).map(|i| (at(i).0 * 2 + at(i).1 + i % 3 * 40) as u8).collect();
        let checks: Vec<u8> = (0..n)
            .map(|i| if (at(i).0 / 3 + at(i).1 / 5 + i % 3).is_multiple_of(2) { 255 } else { 0 })
            .collect();
        let photo: Vec<u8> = ramp.iter().zip(&noise).map(|(&r, &v)| r.wrapping_add(v / 24)).collect();
        for (what, rgb) in [
            ("noise", noise),
            ("extremes", extremes),
            ("ramp", ramp),
            ("checks", checks),
            ("photo", photo),
            ("black", vec![0; n]),
            ("white", vec![255; n]),
        ] {
            for quality in [1, 50, 90, 100, 1 + rng.below(100) as u8] {
                check(&rgb, w, h, quality, what);
            }
        }
    }
}

/// Blocks whose samples all lie at one end or the other, by the sign of a DCT basis function: the largest value each
/// coefficient can take, in luma and, with opposed channels, in chroma.
#[test]
fn the_largest_coefficients_fit() {
    let basis = |k: usize, x: usize| ((2 * x + 1) as f64 * k as f64 * std::f64::consts::PI / 16.0).cos();
    let mut rgb = vec![0u8; 512 * 48 * 3];
    for (i, px) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (x, y) = (i % 512, i / 512);
        let (u, v, kind) = (x / 8 % 8, x / 64, y / 8);
        let high = (basis(u, x % 8) * basis(v, y % 8) >= 0.0) != (kind % 2 == 1);
        *px = match kind / 2 {
            0 => [if high { 255 } else { 0 }; 3],
            1 if high => [0, 0, 255],
            1 => [255, 255, 0],
            _ if high => [255, 0, 0],
            _ => [0, 255, 255],
        };
    }
    for quality in [1, 75, 98, 100] {
        check(&rgb, 512, 48, quality, "extreme basis functions");
    }
}

#[test]
fn every_colour_converts_as_image_does() {
    // Flat blocks at the finest quantization show each colour's exact YCbCr. All values of one channel with some of
    // the other two, then a coarse grid over all three.
    let steps = [0u8, 1, 2, 63, 127, 128, 129, 200, 254, 255];
    let mut colours = Vec::new();
    for v in 0..=255u8 {
        for (&a, &b) in steps.iter().zip(steps.iter().rev()) {
            colours.extend([[v, a, b], [a, v, b], [a, b, v]]);
        }
    }
    for i in 0..4096usize {
        colours.push([i % 16, i / 16 % 16, i / 256].map(|v| (v * 17) as u8));
    }
    let across = 128;
    colours.resize(colours.len().next_multiple_of(across), [0; 3]);
    let (w, h) = (across * 8, colours.len() / across * 8);
    let rgb: Vec<u8> = (0..w * h).flat_map(|i| colours[i / w / 8 * across + i % w / 8]).collect();
    check(&rgb, w as u32, h as u32, 100, "colours");
}

#[test]
fn bands_and_threads_do_not_change_the_file() {
    if !supported() {
        return;
    }
    // Large enough for several bands, which end at any bit. The last one is short.
    let (w, h) = (517u32, 331u32);
    let rgb: Vec<u8> = noisy_bytes(3, (w * h * 3) as usize)
        .iter()
        .enumerate()
        .map(|(i, &v)| (i / 40) as u8 ^ (v / 9))
        .collect();
    assert!(rgb.len() >= PARALLEL_BYTES && h as usize > 2 * BAND_ROWS);
    for quality in [30, 95] {
        let want = reference(&rgb, w, h, quality);
        assert!(encode(&rgb, w, h, quality).unwrap() == want);
        assert!(crate::par::serial(|| encode(&rgb, w, h, quality)).unwrap() == want);
    }
}

#[test]
fn the_rest_is_left_to_image() {
    for (w, h) in [(0, 1), (1, 0), (65_536, 1), (1, 65_536)] {
        assert_eq!(encode(&vec![0; (w * h * 3) as usize], w, h, 95), None);
    }
    let rgb = vec![7u8; 40 * 30 * 3];
    assert_eq!(encode(&rgb, 41, 30, 95), None);
    assert_eq!(encode(&rgb, 39, 30, 95), None);
    for quality in [0, 101] {
        assert_eq!(encode(&rgb, 40, 30, quality), None);
    }
    let too_wide = crate::Image { width: 65_536, height: 1, data: vec![0; 65_536 * 3] };
    let error = crate::encode(&too_wide, crate::ImageFormat::Jpeg(90)).unwrap_err().to_string();
    assert!(error.contains("65535"), "{error}");
}
