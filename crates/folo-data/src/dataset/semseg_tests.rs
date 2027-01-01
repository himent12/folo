//! Tests of the semantic segmentation datasets.

use super::*;
use crate::letterbox::LetterboxOptions;
use crate::rng::Rng;
use crate::test_util::noisy_bytes;
use folo_test_support::TestDir;

fn config() -> SyntheticConfig {
    SyntheticConfig {
        images: 6,
        imgsz: 64,
        seed: 3,
        val_fraction: 0.34,
        max_objects: 4,
        ..Default::default()
    }
}

fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let body = [&kind[..], data].concat();
    [&(data.len() as u32).to_be_bytes()[..], &body, &crc32(&body).to_be_bytes()].concat()
}

/// A PNG with stored (uncompressed) rows, so that every bit depth and color type can be written.
fn png(size: [u32; 2], depth: u8, color: u8, extra: &[u8], rows: &[u8]) -> Vec<u8> {
    let adler = {
        let (a, b) = rows.iter().fold((1u32, 0u32), |(a, b), v| {
            let a = (a + u32::from(*v)) % 65521;
            (a, (a + b) % 65521)
        });
        (b << 16) | a
    };
    let len = rows.len() as u16;
    let zlib =
        [&[0x78, 0x01, 0x01][..], &len.to_le_bytes(), &(!len).to_le_bytes(), rows, &adler.to_be_bytes()]
            .concat();
    let header = [&size[0].to_be_bytes()[..], &size[1].to_be_bytes(), &[depth, color, 0, 0, 0]].concat();
    [&PNG_SIGNATURE[..], &chunk(b"IHDR", &header), extra, &chunk(b"IDAT", &zlib), &chunk(b"IEND", b"")]
        .concat()
}

#[test]
fn masks_keep_their_ids_at_every_bit_depth() {
    // Two rows of five values, packed from the high bits down, each row after a filter byte.
    let values = [[0u8, 1, 1, 0, 1], [1, 0, 3, 2, 1]];
    for depth in [1u8, 2, 4, 8] {
        let top = (1u16 << depth) as u8;
        let want: Vec<u8> =
            values.iter().flatten().map(|v| if top == 0 { v * 80 } else { v % top }).collect();
        let mut rows = Vec::new();
        for row in want.chunks(5) {
            let bits = row.iter().fold(0u64, |b, v| (b << depth) | u64::from(*v));
            let bytes = (5 * usize::from(depth)).div_ceil(8);
            let packed = bits << (bytes * 8 - 5 * usize::from(depth));
            rows.push(0);
            rows.extend_from_slice(&packed.to_be_bytes()[8 - bytes..]);
        }
        let gray = png([5, 2], depth, 0, &[], &rows);
        assert_eq!(ClassMask::decode_png(&gray).unwrap().data(), want, "{depth} bits, gray");
        // A palette with one color for all entries: only the indices tell the classes apart.
        let palette = [chunk(b"PLTE", &[9; 3 * 2]), chunk(b"tRNS", &[0])].concat();
        let indexed = png([5, 2], depth, 3, &palette, &rows);
        assert_eq!(ClassMask::decode_png(&indexed).unwrap().data(), want, "{depth} bits, palette");
    }
}

#[test]
fn masks_round_trip_and_refuse_other_images() {
    let mask = ClassMask::from_raw(17, 9, noisy_bytes(1, 17 * 9)).unwrap();
    let bytes = mask.encode_png().unwrap();
    assert_eq!(ClassMask::decode_png(&bytes).unwrap(), mask);
    assert_eq!((mask.get(16, 8), mask.clone().into_data().len()), (mask.data()[17 * 9 - 1], 17 * 9));
    assert!(ClassMask::from_raw(4, 4, vec![0; 15]).is_err());

    let error = |bytes: &[u8]| ClassMask::decode_png(bytes).unwrap_err().to_string();
    let rgb = crate::image::encode(&Image::new(4, 4, [1; 3]), ImageFormat::Png).unwrap();
    assert!(error(&rgb).contains("color or alpha channels"), "{}", error(&rgb));
    assert!(error(&png([1, 1], 16, 0, &[], &[0, 0, 7])).contains("16 bits"));
    assert!(error(&png([0, 1], 8, 0, &[], &[0])).contains("zero size"));
    assert!(error(b"\xff\xd8\xff\xe0 a JPEG").contains("must be PNG"));
    let mut corrupt = bytes.clone();
    corrupt[18] ^= 1;
    assert!(error(&corrupt).contains("header is corrupt"));
    // Files that end early are errors, not masks with made-up rows.
    for cut in [0, 20, PNG_HEADER_LEN, PNG_HEADER_LEN + 2, bytes.len() / 2, bytes.len() - 20] {
        assert!(ClassMask::decode_png(&bytes[..cut]).is_err(), "{cut} of {} bytes", bytes.len());
    }
}

#[test]
fn letterboxed_masks_take_the_nearest_pixel_and_pad_with_ignore() {
    let mut rng = Rng::new(8);
    for case in 0..40 {
        let (w, h, side) = (1 + rng.below(70), 1 + rng.below(70), 1 + rng.below(90) as u32);
        let mask = ClassMask::from_raw(w, h, (0..w * h).map(|_| rng.below(20) as u8).collect()).unwrap();
        let lb = Letterbox::compute(w as u32, h as u32, side, side, &LetterboxOptions::default());
        let out = mask.letterbox(&lb, IGNORE_INDEX);
        assert_eq!((out.width(), out.height()), (side as usize, side as usize));
        let [rw, rh] = lb.resized.map(|v| v as usize);
        let [left, top] = lb.pad.map(|v| v as usize);
        for y in 0..out.height() {
            for x in 0..out.width() {
                let inside = (left..left + rw).contains(&x) && (top..top + rh).contains(&y);
                let want = if inside {
                    let at = |i: usize, from: usize, to: usize| {
                        ((i as f64 + 0.5) * from as f64 / to as f64 + 1e-9).floor() as usize
                    };
                    mask.get(at(x - left, w, rw), at(y - top, h, rh))
                } else {
                    IGNORE_INDEX
                };
                assert_eq!(out.get(x, y), want, "case {case}: ({x}, {y}) of {w}x{h} in {side}");
            }
        }
    }
    // A whole factor repeats every pixel, and its inverse gives the mask back.
    let mask = ClassMask::from_raw(3, 3, (0..9).collect()).unwrap();
    let fit = |m: &ClassMask, side| {
        let lb =
            Letterbox::compute(m.width as u32, m.height as u32, side, side, &LetterboxOptions::default());
        m.letterbox(&lb, IGNORE_INDEX)
    };
    let big = fit(&mask, 12);
    assert!((0..144).all(|i| big.data()[i] == mask.get(i % 12 / 4, i / 12 / 4)));
    assert_eq!(fit(&big, 3), mask);
}

#[test]
fn synthetic_masks_label_the_drawn_shapes() {
    let cfg = SyntheticConfig { grain: 0.0, empty_fraction: 0.0, ..config() };
    let ds = SyntheticSemSeg::new(cfg.clone(), Split::Train).unwrap();
    assert_eq!((ds.len(), ds.ignore_index()), (4, IGNORE_INDEX));
    assert_eq!((ds.class_names()[0].as_str(), ds.class_names().len()), ("background", cfg.classes.len() + 1));
    for i in 0..ds.len() {
        let s = ds.get(i).unwrap();
        assert_eq!(s, ds.get(i).unwrap(), "the same image each time");
        let shapes = generate_seg(&cfg, i).unwrap();
        // The last shape is on top, so all its pixels have its class.
        let last = shapes.labels.last().unwrap();
        let top = last.mask(s.mask.width(), s.mask.height());
        let (mut covered, mut other) = (0, 0);
        for y in 0..s.mask.height() {
            for x in 0..s.mask.width() {
                if top.get(x, y) {
                    covered += 1;
                    assert_eq!(u32::from(s.mask.get(x, y)), last.class + 1);
                }
                let any = shapes.labels.iter().any(|l| l.mask(s.mask.width(), s.mask.height()).get(x, y));
                other += usize::from(any != (s.mask.get(x, y) != 0));
            }
        }
        assert!(covered > 0 && other == 0, "image {i}: {covered} pixels, {other} wrong");
    }
    assert!(ds.get(4).is_err());
    assert!(SyntheticSemSeg::new(cfg, Split::Test).unwrap().is_empty());
}

#[test]
fn written_datasets_open_with_the_same_images_and_masks() {
    let tmp = TestDir::new("data-semseg-write");
    let dir = tmp.join("shapes");
    let yaml = write_semseg(&config(), &dir, ImageFormat::Png).unwrap();
    assert!(write_semseg(&config(), &dir, ImageFormat::Png).is_err(), "the folder is not empty");
    let from_yaml = open_semseg(&yaml).unwrap();
    std::fs::write(dir.join("classes.txt"), from_yaml.classes.join("\n")).unwrap();
    std::fs::remove_file(&yaml).unwrap();
    for ds in [from_yaml, open_semseg(&dir).unwrap()] {
        assert!(ds.report.issues.is_empty(), "{:?}", ds.report);
        assert_eq!((ds.train.len(), ds.val.len(), ds.test.len(), ds.ignore_index), (4, 2, 0, 255));
        for (files, split) in [(&ds.train, Split::Train), (&ds.val, Split::Val)] {
            let want = SyntheticSemSeg::new(config(), split).unwrap();
            assert_eq!(files.class_names(), want.class_names());
            for i in 0..want.len() {
                assert_eq!(files.get(i).unwrap(), want.get(i).unwrap(), "{split} {i}");
            }
        }
    }
}

/// A dataset of 4x2 images whose masks hold `values[i]` everywhere, with `keys` in its YAML.
fn small(dir: &Path, masks_dir: &str, values: &[u8], keys: &str) -> PathBuf {
    let [images, masks] = [dir.join("images/train"), dir.join(masks_dir).join("train")];
    [&images, &masks].into_iter().for_each(|d| std::fs::create_dir_all(d).unwrap());
    for (i, &v) in values.iter().enumerate() {
        let image = Image::new(4, 2, [v; 3]);
        write_image(&image, &images.join(format!("{i}.png")), ImageFormat::Png).unwrap();
        ClassMask::new(4, 2, v).write_png(&masks.join(format!("{i}.png"))).unwrap();
    }
    let yaml = dir.join("data.yaml");
    std::fs::write(&yaml, format!("train: images/train\nval: images/train\n{keys}")).unwrap();
    yaml
}

#[test]
fn nearest_pixels_are_exact_for_the_largest_images() {
    let most = u32::MAX as usize;
    for i in [0, 1, 32_768, most / 2, most - 1] {
        assert_eq!(nearest(i, most, most), i);
    }
    assert_eq!([0, 1, 2].map(|i| nearest(i, most, 3)), [most / 6, most / 2, most / 6 * 5 + 2]);
    assert_eq!([0, 1, 2, 3, 4, 5].map(|i| nearest(i, 3, 6)), [0, 0, 1, 1, 2, 2]);
}

#[test]
fn yaml_keys_place_and_remap_the_masks() {
    let tmp = TestDir::new("data-semseg-keys");
    let keys = "masks_dir: labels/ids\nnames: {0: road, 1: sky}\nlabel_mapping:\n  -1: ignore_label\n  0: ignore_label\n  \
                7: 0\n  '23': 1\n";
    let ds = open_semseg(small(&tmp.join("a"), "labels/ids", &[0, 7, 23, 255, 9], keys)).unwrap();
    let class = |i| ds.train.get(i).map(|s| s.mask.get(3, 1)).map_err(|e| e.to_string());
    assert_eq!([0, 1, 2, 3].map(class), [Ok(255), Ok(0), Ok(1), Ok(255)]);
    assert!(class(4).unwrap_err().contains("value 9 is not one of the 2 classes"));

    let keys = "names: [a, b]\nignore_index: 9\n";
    let ds = open_semseg(small(&tmp.join("b"), "masks", &[1, 9, 255], keys)).unwrap();
    assert_eq!((ds.ignore_index, ds.train.get(1).unwrap().mask.get(0, 0)), (9, 9));
    assert!(ds.train.get(2).is_err());

    for (i, (keys, why)) in [
        ("", "class names"),
        ("names: [a, b]\nignore_index: 1\n", "ignore index 1 is one of the 2 classes"),
        ("names: [a]\nignore_index: 300\n", "`ignore_index`"),
        ("names: [a]\nmasks_dir: 3\n", "`masks_dir`"),
        ("names: [a]\nlabel_mapping: [1]\n", "`label_mapping`"),
        ("names: [a]\nlabel_mapping: {1: other}\n", "the class String"),
        ("names: [a]\nlabel_mapping: {x: 1}\n", "not a mask value"),
        ("names: [a, b]\nlabel_mapping: {0: 99}\n", "gives 0 the class 99, but there are 2 classes"),
        ("names: [a, b]\nlabel_mapping: {7: 7}\n", "gives 7 the class 7"),
        ("names: [a, b]\nlabel_mapping: {-1: 2}\n", "gives -1 the class 2"),
        ("names: [a]\nignore_index: 9\nlabel_mapping: {3: 255}\n", "gives 3 the class 255"),
        ("names: [a]\nmasks_dir: elsewhere\n", "none of 2 images has a usable mask, for example"),
    ]
    .into_iter()
    .enumerate()
    {
        let error = open_semseg(small(&tmp.join(format!("bad{i}")), "masks", &[0], keys)).unwrap_err();
        assert!(error.to_string().contains(why), "{keys:?}: {error}");
    }
}

#[test]
fn images_without_a_usable_mask_are_reported_and_replaced() {
    let tmp = TestDir::new("data-semseg-broken");
    let yaml = small(tmp.path(), "masks", &[0, 1, 2, 0, 1], "names: [a, b]\n");
    std::fs::remove_file(tmp.join("masks/train/0.png")).unwrap();
    ClassMask::new(3, 2, 0).write_png(&tmp.join("masks/train/1.png")).unwrap();
    std::fs::write(tmp.join("images/train/3.png"), b"not an image").unwrap();
    let ds = open_semseg(yaml).unwrap();
    // Two splits of the same images.
    assert_eq!((ds.report.broken_labels(), ds.report.skipped_images(), ds.train.len()), (4, 2, 2));
    assert_eq!(ds.report.skipped_label_images(), 4);
    let messages: String = ds.report.issues.iter().map(|i| i.message.as_str()).collect();
    assert!(messages.contains("no mask for") && messages.contains("the mask is 3x2"), "{messages}");

    // The mask with class 2 is only found out when it is read.
    let cfg = TaskLoaderConfig { batch_size: 2, imgsz: 8, shuffle: false, ..Default::default() };
    let batch = epoch_batches(&ds.train, &cfg, 0).unwrap().next().unwrap().unwrap();
    assert_eq!((batch.shape, batch.unreadable.len(), batch.unreadable[0].index), ([2, 3, 8, 8], 1, 0));
    assert!(batch.masks.iter().all(|&v| v == 1 || v == IGNORE_INDEX));
}

#[test]
fn some_splits_open_without_the_others() {
    let tmp = TestDir::new("data-semseg-splits");
    let yaml = small(tmp.path(), "masks", &[0, 1, 0], "names: [a, b]\ntest: images/test\n");
    std::fs::create_dir_all(tmp.join("images/test")).unwrap();
    std::fs::remove_file(tmp.join("masks/train/2.png")).unwrap();
    let sizes = |wanted: &[Split]| {
        let ds = open_semseg_splits(&yaml, wanted).unwrap();
        ([ds.train.len(), ds.val.len(), ds.test.len()], ds.report.left_out())
    };
    // Training and validation have the same images.
    assert_eq!(sizes(&Split::ALL), ([2, 2, 0], 2));
    assert_eq!(sizes(&[Split::Val]), ([0, 2, 0], 1));
    assert_eq!(sizes(&[Split::Test]), ([0; 3], 0), "a split without images is no error");

    // Without the folder of another split, one can still be measured. Who opens all is told what is missing.
    std::fs::write(&yaml, "train: images/none\nval: images/train\nnames: [a, b]\n").unwrap();
    assert_eq!(sizes(&[Split::Val]), ([0, 2, 0], 1));
    let ds = open_semseg(&yaml).unwrap();
    assert_eq!((ds.train.len(), ds.val.len()), (0, 2));
    let said: Vec<_> = ds.report.issues.iter().map(|issue| &issue.message).collect();
    assert!(said.iter().any(|m| m.contains("images/none") && m.contains("does not exist")), "{said:?}");
}

#[test]
fn batches_mirror_the_mask_with_its_image() {
    let ds = SyntheticSemSeg::new(SyntheticConfig { empty_fraction: 0.0, ..config() }, Split::Train).unwrap();
    let cfg = TaskLoaderConfig { batch_size: 3, imgsz: 64, seed: 5, shuffle: true, flip_lr: 1.0 };
    let read = |cfg: &TaskLoaderConfig, epoch| -> Vec<SemSegBatch> {
        epoch_batches(&ds, cfg, epoch).unwrap().collect::<Result<_>>().unwrap()
    };
    let (flipped, plain) = (read(&cfg, 1), read(&TaskLoaderConfig { flip_lr: 0.0, ..cfg }, 1));
    assert_eq!(flipped.iter().map(|b| b.shape[0]).collect::<Vec<_>>(), [3, 1]);
    for (a, b) in flipped.iter().zip(&plain) {
        assert_eq!(a.masks.len(), a.shape[0] * 64 * 64);
        assert!(b.masks.iter().any(|&v| v != 0 && v != b.ignore_index));
        // The input is as large as the images, so only the padding can differ by a column.
        for (i, lb) in b.letterboxes.iter().enumerate() {
            let [left, top] = lb.pad.map(|v| v as usize);
            let [w, h] = lb.resized.map(|v| v as usize);
            for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
                let at = |x: usize| (top + y) * 64 + left + x;
                assert_eq!(a.masks[i * 4096 + at(x)], b.masks[i * 4096 + at(w - 1 - x)]);
                assert_eq!(a.images[i * 3 * 4096 + at(x)], b.images[i * 3 * 4096 + at(w - 1 - x)]);
            }
        }
    }
    let again = read(&cfg, 1);
    assert!(again.iter().zip(&flipped).all(|(a, b)| a.masks == b.masks && a.images == b.images));
    assert!(read(&cfg, 2).iter().zip(&flipped).any(|(a, b)| a.masks != b.masks), "epochs have another order");
    assert!(collate(vec![ds.get(0).unwrap()], 0, 255).is_err());
    let mut wrong = ds.get(0).unwrap();
    wrong.mask = ClassMask::new(1, 1, 0);
    assert!(collate(vec![wrong], 32, 255).is_err());
}
