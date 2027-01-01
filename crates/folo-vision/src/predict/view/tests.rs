use folo_data::LetterboxOptions;

use super::*;
use crate::tile::{TileRect, crop_tile};

fn byte(i: usize) -> u8 {
    (i.wrapping_mul(2654435761) >> 13) as u8
}

/// The same pixels as an image and as every kind of borrowed buffer. Alpha and row padding are noise.
fn with_views(w: u32, h: u32, mut check: impl FnMut(&str, &Image, ImageView<'_>)) {
    let img = Image::from_raw(w, h, (0..w as usize * h as usize * 3).map(byte).collect()).unwrap();
    let rows = |channels: usize, stride: usize, bgr: bool| {
        let mut out: Vec<u8> = (0..stride * h as usize).map(|i| byte(i + 7)).collect();
        for (row, src) in out.chunks_exact_mut(stride).zip(img.data.chunks_exact(w as usize * 3)) {
            for (o, p) in row.chunks_exact_mut(channels).zip(src.as_chunks::<3>().0) {
                o[..3].copy_from_slice(p);
                if bgr {
                    o.swap(0, 2);
                }
            }
        }
        out.truncate(stride * (h as usize - 1) + w as usize * channels);
        out
    };
    let (rgb, rgba) = (w as usize * 3, w as usize * 4);
    check("image", &img, (&img).into());
    check("rgb", &img, ImageView::rgb(w, h, &img.data).unwrap());
    check("rgba", &img, ImageView::rgba(w, h, &rows(4, rgba, false)).unwrap());
    check("bgr", &img, ImageView::bgr(w, h, &rows(3, rgb, true)).unwrap());
    check("bgra", &img, ImageView::bgra(w, h, &rows(4, rgba, true)).unwrap());
    let (a, b) = (rgb + 5, rgba + 12);
    check("rgb stride", &img, ImageView::rgb_with_stride(w, h, &rows(3, a, false), a).unwrap());
    check("rgba stride", &img, ImageView::rgba_with_stride(w, h, &rows(4, b, false), b).unwrap());
    check("bgr stride", &img, ImageView::bgr_with_stride(w, h, &rows(3, a, true), a).unwrap());
    check("bgra stride", &img, ImageView::bgra_with_stride(w, h, &rows(4, b, true), b).unwrap());
}

/// Every case compares all pixels, padding included, with folo-data's letterbox of an owned image.
#[test]
fn borrowed_letterbox_matches_folo_data_bit_for_bit() {
    let sources = [
        // The size stays, or grows.
        (64, 64),
        (64, 47),
        (1, 1),
        (1, 9),
        (31, 1),
        (17, 33),
        // Whole blocks: 2x, 3x, 5x and 2x of one axis after rounding.
        (128, 96),
        (192, 120),
        (320, 320),
        (128, 3),
        // Bilinear without a prefilter, then with one whose last column, row or both are smaller.
        (101, 77),
        (127, 64),
        (131, 130),
        (257, 192),
        (192, 259),
        (331, 253),
        // One side much longer than the other.
        (1000, 7),
        (5, 900),
        // Whole blocks of a frame much narrower than the canvas.
        (4, 128),
    ];
    let square = LetterboxOptions::default();
    let options = [square, LetterboxOptions { stride: Some(32), ..square }];
    for (w, h) in sources {
        with_views(w, h, |kind, img, view| {
            for ([tw, th], opts) in [[64, 64], [96, 160]].into_iter().flat_map(|t| options.map(|o| (t, o))) {
                let lb = Letterbox::compute(w, h, tw, th, &opts);
                let plane = (lb.out[0] * lb.out[1]) as usize;
                let (mut want, mut want_words) = (vec![0f32; 3 * plane], vec![0; plane]);
                lb.apply_planar_f32(img, PAD_VALUE, INV_255, &mut want);
                lb.apply_rgb0_u8(img, PAD_VALUE, &mut want_words);

                let (mut got, mut got_words) = (vec![f32::NAN; 3 * plane], vec![u32::MAX; plane]);
                view.letterbox_planar(&lb, &mut got);
                view.letterbox_rgb0(&lb, &mut got_words);
                let same = got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same && got_words == want_words, "{kind} {lb:?}");
            }
        });
    }
}

/// Large enough for several Rayon tasks, and the same on one thread.
#[test]
fn borrowed_letterbox_does_not_depend_on_threads() {
    for (w, h) in [(640, 480), (1280, 720), (700, 525), (1500, 1100)] {
        with_views(w, h, |kind, img, view| {
            let lb = Letterbox::compute(w, h, 640, 640, &LetterboxOptions::default());
            let plane = (lb.out[0] * lb.out[1]) as usize;
            let [mut want, mut parallel, mut serial] = std::array::from_fn(|_| vec![f32::NAN; 3 * plane]);
            lb.apply_planar_f32(img, PAD_VALUE, INV_255, &mut want);
            view.letterbox_planar(&lb, &mut parallel);
            folo_data::par::serial(|| view.letterbox_planar(&lb, &mut serial));
            assert!(parallel == want && serial == want, "{kind} {w}x{h}");
        });
    }
}

#[test]
fn uploads_and_copies_are_packed_rgb_from_any_byte() {
    // Rows longer than the conversion buffer, and shorter than one part.
    for (w, h) in [(1, 1), (5, 4), (1100, 3), (3, 37)] {
        with_views(w, h, |kind, img, view| {
            assert_eq!(&view.to_image(), img, "{kind}");
            assert_eq!(view.rgb_len(), img.data.len());
            for start in (0..7).filter(|&s| s < img.data.len()) {
                for end in [start, start + 1, img.data.len() / 2, img.data.len() - 1, img.data.len()] {
                    let Some(want) = img.data.get(start..end) else { continue };
                    let mut got = vec![0; want.len()];
                    view.upload(start, (&mut got[..]).into());
                    assert_eq!(got, want, "{kind} {start}..{end}");
                }
            }
        });
    }
}

/// Tiles are parts of a frame, so a part must give the same pixels as an owned copy in every use.
#[test]
fn a_part_of_a_view_reads_like_an_owned_copy() {
    let parts = [
        // Everything, then the canvas size at two edges. The last one ends with the last byte of the frame.
        (0, 0, 150, 90),
        (0, 0, 64, 64),
        (86, 26, 64, 64),
        // Whole blocks, bilinear with a prefilter, and enlarged.
        (3, 5, 128, 80),
        (11, 0, 97, 90),
        (40, 7, 20, 31),
        // One pixel, one row and one column.
        (149, 89, 1, 1),
        (0, 17, 150, 1),
        (149, 0, 1, 90),
    ];
    with_views(150, 90, |kind, img, view| {
        for (x, y, w, h) in parts {
            let want = crop_tile(img, TileRect { x, y, width: w, height: h }).unwrap();
            let lb = Letterbox::compute(w, h, 64, 64, &LetterboxOptions::default());
            let (mut want_planar, mut want_words) = (vec![0f32; 3 * 64 * 64], vec![0; 64 * 64]);
            lb.apply_planar_f32(&want, PAD_VALUE, INV_255, &mut want_planar);
            lb.apply_rgb0_u8(&want, PAD_VALUE, &mut want_words);

            let (left, top) = (x / 2, y / 2);
            let outer = view.crop(left, top, 150 - left, 90 - top).unwrap();
            for part in [view.crop(x, y, w, h), outer.crop(x - left, y - top, w, h)] {
                let part = part.unwrap();
                let tag = format!("{kind} {w}x{h} at ({x}, {y})");
                assert_eq!((part.width(), part.height()), (w, h), "{tag}");
                assert_eq!(part.to_image(), want, "{tag}");
                let mut bytes = vec![0; part.rgb_len()];
                part.upload(0, (&mut bytes[..]).into());
                assert_eq!(bytes, want.data, "{tag}");

                let (mut planar, mut words) = (vec![f32::NAN; 3 * 64 * 64], vec![u32::MAX; 64 * 64]);
                part.letterbox_planar(&lb, &mut planar);
                part.letterbox_rgb0(&lb, &mut words);
                let same = planar.iter().zip(&want_planar).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same && words == want_words, "{tag}");
            }
        }
    });
}

#[test]
fn a_part_must_be_inside_its_view() {
    with_views(5, 4, |kind, _, view| {
        for (x, y, w, h) in [
            (0, 0, 0, 1),
            (0, 0, 1, 0),
            (5, 0, 1, 1),
            (0, 4, 1, 1),
            (1, 0, 5, 4),
            (0, 1, 5, 4),
            (u32::MAX, 0, 2, 1),
            (0, 2, 1, u32::MAX),
        ] {
            let err = view.crop(x, y, w, h).expect_err(kind);
            let message = format!("a part of {w}x{h} pixels at ({x}, {y}) is not inside a 5x4 image");
            assert!(matches!(&err, Error::Config(m) if *m == message), "{kind}: {err}");
        }
    });
    // The fields of an `Image` are public, so its size and its bytes may disagree.
    let short = Image { width: 4, height: 4, data: vec![0; 47] };
    let err = ImageView::from(&short).crop(0, 0, 1, 1).unwrap_err();
    assert!(err.to_string().contains("47 bytes, expected 4x4x3"), "{err}");
}

#[test]
fn views_check_their_size_length_and_stride() {
    let data = [0u8; 48];
    let ok = [
        ImageView::rgb(4, 4, &data),
        ImageView::rgba(4, 3, &data),
        ImageView::rgb_with_stride(4, 4, &data, 12),
        // The last row needs no padding, and more bytes may follow it.
        ImageView::rgb_with_stride(2, 4, &data[..42], 12),
        ImageView::rgba_with_stride(2, 2, &data, 16),
        ImageView::bgr(4, 4, &data),
        ImageView::bgra(4, 3, &data),
        ImageView::bgr_with_stride(2, 4, &data[..42], 12),
        ImageView::bgra_with_stride(2, 2, &data, 16),
    ];
    assert!(ok.iter().all(Result::is_ok));
    for (view, message) in [
        (ImageView::rgb(0, 4, &data), "empty image (0x4)"),
        (ImageView::rgba(4, 0, &[]), "empty image (4x0)"),
        (ImageView::rgb(4, 3, &data), "48 bytes, expected 4x3x3 (36)"),
        (ImageView::rgba(4, 4, &data), "48 bytes, expected 4x4x4 (64)"),
        (ImageView::bgr(4, 3, &data), "48 bytes, expected 4x3x3 (36)"),
        (ImageView::bgra(4, 4, &data), "48 bytes, expected 4x4x4 (64)"),
        (ImageView::rgb_with_stride(4, 4, &data, 11), "stride of 11 bytes is shorter"),
        (ImageView::bgra_with_stride(4, 4, &data, 15), "stride of 15 bytes is shorter"),
        (ImageView::rgb_with_stride(2, 4, &data[..41], 12), "41 bytes, expected at least 42"),
        (ImageView::rgb_with_stride(4, 4, &data, usize::MAX), "overflow"),
    ] {
        let err = view.expect_err(message);
        assert!(matches!(err, Error::Config(_)) && err.to_string().contains(message), "{err} / {message}");
    }
}
