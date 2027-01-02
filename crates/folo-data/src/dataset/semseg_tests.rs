//! Tests of the semantic segmentation datasets.

use super::*;
use crate::letterbox::LetterboxOptions;
use crate::rng::Rng;
use crate::test_util::{assert_err_contains, noisy_bytes, write_file, write_png};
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

fn png(size: [u32; 2], depth: u8, color: u8, extra: &[u8], rows: &[u8]) -> Vec<u8> {
    let (a, b) = rows.iter().fold((1u32, 0u32), |(a, b), v| {
        let a = (a + u32::from(*v)) % 65521;
        (a, (a + b) % 65521)
    });
    let len = rows.len() as u16;
    let zlib = [
        &[0x78, 0x01, 0x01][..],
        &len.to_le_bytes(),
        &(!len).to_le_bytes(),
        rows,
        &((b << 16) | a).to_be_bytes(),
    ]
    .concat();
    let hdr = [&size[0].to_be_bytes()[..], &size[1].to_be_bytes(), &[depth, color, 0, 0, 0]].concat();
    [&PNG_SIGNATURE[..], &chunk(b"IHDR", &hdr), extra, &chunk(b"IDAT", &zlib), &chunk(b"IEND", b"")].concat()
}

fn small(dir: &Path, masks_dir: &str, values: &[u8], keys: &str) -> PathBuf {
    let masks = dir.join(masks_dir).join("train");
    std::fs::create_dir_all(&masks).unwrap();
    for (i, &v) in values.iter().enumerate() {
        write_png(&dir.join(format!("images/train/{i}.png")), 4, 2, [v; 3]);
        ClassMask::new(4, 2, v).write_png(&masks.join(format!("{i}.png"))).unwrap();
    }
    let yaml = dir.join("data.yaml");
    write_file(&yaml, format!("train: images/train\nval: images/train\n{keys}"));
    yaml
}

#[test]
fn mask_codec_bit_depths_letterbox_and_nearest() {
    let values = [[0u8, 1, 1, 0, 1], [1, 0, 3, 2, 1]];
    let palette = [chunk(b"PLTE", &[9; 6]), chunk(b"tRNS", &[0])].concat();
    for depth in [1u8, 2, 4, 8] {
        let top = (1u16 << depth) as u8;
        let want: Vec<u8> =
            values.iter().flatten().map(|v| if top == 0 { v * 80 } else { v % top }).collect();
        let mut rows = Vec::new();
        for row in want.chunks(5) {
            let bits = row.iter().fold(0u64, |b, v| (b << depth) | u64::from(*v));
            let bytes = (5 * usize::from(depth)).div_ceil(8);
            rows.push(0);
            rows.extend_from_slice(
                &(bits << (bytes * 8 - 5 * usize::from(depth))).to_be_bytes()[8 - bytes..],
            );
        }
        assert_eq!(ClassMask::decode_png(&png([5, 2], depth, 0, &[], &rows)).unwrap().data(), want);
        assert_eq!(ClassMask::decode_png(&png([5, 2], depth, 3, &palette, &rows)).unwrap().data(), want);
    }

    let mask = ClassMask::from_raw(17, 9, noisy_bytes(1, 17 * 9)).unwrap();
    let bytes = mask.encode_png().unwrap();
    assert_eq!(ClassMask::decode_png(&bytes).unwrap(), mask);
    assert_eq!((mask.get(16, 8), mask.clone().into_data().len()), (mask.data()[17 * 9 - 1], 17 * 9));
    assert!(ClassMask::from_raw(4, 4, vec![0; 15]).is_err());

    let rgb = crate::image::encode(&Image::new(4, 4, [1; 3]), ImageFormat::Png).unwrap();
    let mut corrupt = bytes.clone();
    corrupt[18] ^= 1;
    for (buf, part) in [
        (rgb.as_slice(), "color or alpha channels"),
        (&png([1, 1], 16, 0, &[], &[0, 0, 7]), "16 bits"),
        (&png([0, 1], 8, 0, &[], &[0]), "zero size"),
        (b"\xff\xd8\xff\xe0 a JPEG".as_slice(), "must be PNG"),
        (&corrupt, "header is corrupt"),
    ] {
        assert_err_contains(ClassMask::decode_png(buf), part);
    }
    for cut in [0, 20, PNG_HEADER_LEN, PNG_HEADER_LEN + 2, bytes.len() / 2, bytes.len() - 20] {
        assert!(ClassMask::decode_png(&bytes[..cut]).is_err());
    }

    let mut rng = Rng::new(8);
    for _ in 0..40 {
        let (w, h, side) = (1 + rng.below(70), 1 + rng.below(70), 1 + rng.below(90) as u32);
        let m = ClassMask::from_raw(w, h, (0..w * h).map(|_| rng.below(20) as u8).collect()).unwrap();
        let lb = Letterbox::compute(w as u32, h as u32, side, side, &LetterboxOptions::default());
        let out = m.letterbox(&lb, IGNORE_INDEX);
        assert_eq!((out.width(), out.height()), (side as usize, side as usize));
        let ([rw, rh], [left, top]) = (lb.resized.map(|v| v as usize), lb.pad.map(|v| v as usize));
        let at = |i: usize, from: usize, to: usize| {
            ((i as f64 + 0.5) * from as f64 / to as f64 + 1e-9).floor() as usize
        };
        for (y, x) in (0..out.height()).flat_map(|y| (0..out.width()).map(move |x| (y, x))) {
            let want = if (left..left + rw).contains(&x) && (top..top + rh).contains(&y) {
                m.get(at(x - left, w, rw), at(y - top, h, rh))
            } else {
                IGNORE_INDEX
            };
            assert_eq!(out.get(x, y), want);
        }
    }
    let m3 = ClassMask::from_raw(3, 3, (0..9).collect()).unwrap();
    let fit = |m: &ClassMask, s| {
        m.letterbox(
            &Letterbox::compute(m.width as u32, m.height as u32, s, s, &LetterboxOptions::default()),
            IGNORE_INDEX,
        )
    };
    let big = fit(&m3, 12);
    assert!((0..144).all(|i| big.data()[i] == m3.get(i % 12 / 4, i / 12 / 4)) && fit(&big, 3) == m3);

    let most = u32::MAX as usize;
    [0, 1, 32_768, most / 2, most - 1].into_iter().for_each(|i| assert_eq!(nearest(i, most, most), i));
    assert_eq!([0, 1, 2].map(|i| nearest(i, most, 3)), [most / 6, most / 2, most / 6 * 5 + 2]);
    assert_eq!([0, 1, 2, 3, 4, 5].map(|i| nearest(i, 3, 6)), [0, 0, 1, 1, 2, 2]);
}

#[test]
fn synthetic_roundtrip_and_batches_mirror() {
    let cfg = SyntheticConfig { grain: 0.0, empty_fraction: 0.0, ..config() };
    let ds = SyntheticSemSeg::new(cfg.clone(), Split::Train).unwrap();
    assert_eq!(
        (ds.len(), ds.ignore_index(), ds.class_names()[0].as_str(), ds.class_names().len()),
        (4, IGNORE_INDEX, "background", cfg.classes.len() + 1)
    );
    for i in 0..ds.len() {
        let (s, shapes) = (ds.get(i).unwrap(), generate_seg(&cfg, i).unwrap());
        assert_eq!(s, ds.get(i).unwrap());
        let (w, h, last) = (s.mask.width(), s.mask.height(), shapes.labels.last().unwrap());
        let top = last.mask(w, h);
        let (mut covered, mut other) = (0, 0);
        for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
            if top.get(x, y) {
                covered += 1;
                assert_eq!(u32::from(s.mask.get(x, y)), last.class + 1);
            }
            let any = shapes.labels.iter().any(|l| l.mask(w, h).get(x, y));
            other += usize::from(any != (s.mask.get(x, y) != 0));
        }
        assert!(covered > 0 && other == 0);
    }
    assert!(ds.get(4).is_err() && SyntheticSemSeg::new(cfg, Split::Test).unwrap().is_empty());

    let tmp = TestDir::new("data-semseg-write");
    let dir = tmp.join("shapes");
    let yaml = write_semseg(&config(), &dir, ImageFormat::Png).unwrap();
    assert!(write_semseg(&config(), &dir, ImageFormat::Png).is_err());
    let from_yaml = open_semseg(&yaml).unwrap();
    std::fs::write(dir.join("classes.txt"), from_yaml.classes.join("\n")).unwrap();
    std::fs::remove_file(&yaml).unwrap();
    for loaded in [from_yaml, open_semseg(&dir).unwrap()] {
        assert!(loaded.report.issues.is_empty());
        assert_eq!(
            (loaded.train.len(), loaded.val.len(), loaded.test.len(), loaded.ignore_index),
            (4, 2, 0, 255)
        );
        for (files, split) in [(&loaded.train, Split::Train), (&loaded.val, Split::Val)] {
            let want = SyntheticSemSeg::new(config(), split).unwrap();
            assert_eq!(files.class_names(), want.class_names());
            (0..want.len()).for_each(|i| assert_eq!(files.get(i).unwrap(), want.get(i).unwrap()));
        }
    }

    let bds =
        SyntheticSemSeg::new(SyntheticConfig { empty_fraction: 0.0, ..config() }, Split::Train).unwrap();
    let lcfg = TaskLoaderConfig { batch_size: 3, imgsz: 64, seed: 5, shuffle: true, flip_lr: 1.0 };
    let read =
        |c: &TaskLoaderConfig, e| epoch_batches(&bds, c, e).unwrap().collect::<Result<Vec<_>>>().unwrap();
    let (flipped, plain) = (read(&lcfg, 1), read(&TaskLoaderConfig { flip_lr: 0.0, ..lcfg }, 1));
    assert_eq!(flipped.iter().map(|b| b.shape[0]).collect::<Vec<_>>(), [3, 1]);
    for (a, b) in flipped.iter().zip(&plain) {
        assert!(a.masks.len() == a.shape[0] * 4096 && b.masks.iter().any(|&v| v != 0 && v != b.ignore_index));
        for (i, lb) in b.letterboxes.iter().enumerate() {
            let ([left, top], [w, h]) = (lb.pad.map(|v| v as usize), lb.resized.map(|v| v as usize));
            for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
                let at = |x: usize| (top + y) * 64 + left + x;
                assert_eq!(
                    (a.masks[i * 4096 + at(x)], a.images[i * 3 * 4096 + at(x)]),
                    (b.masks[i * 4096 + at(w - 1 - x)], b.images[i * 3 * 4096 + at(w - 1 - x)])
                );
            }
        }
    }
    assert!(read(&lcfg, 1).iter().zip(&flipped).all(|(a, b)| a.masks == b.masks && a.images == b.images));
    assert!(read(&lcfg, 2).iter().zip(&flipped).any(|(a, b)| a.masks != b.masks));
    let mut wrong = bds.get(0).unwrap();
    wrong.mask = ClassMask::new(1, 1, 0);
    assert!(collate(vec![bds.get(0).unwrap()], 0, 255).is_err() && collate(vec![wrong], 32, 255).is_err());
}

#[test]
fn yaml_keys_broken_masks_and_partial_splits() {
    let tmp = TestDir::new("data-semseg-keys");
    let keys = "masks_dir: labels/ids\nnames: {0: road, 1: sky}\nlabel_mapping:\n  -1: ignore_label\n  0: ignore_label\n  7: 0\n  '23': 1\n";
    let ds = open_semseg(small(&tmp.join("a"), "labels/ids", &[0, 7, 23, 255, 9], keys)).unwrap();
    let cls = |i| ds.train.get(i).map(|s| s.mask.get(3, 1)).map_err(|e| e.to_string());
    assert_eq!([0, 1, 2, 3].map(cls), [Ok(255), Ok(0), Ok(1), Ok(255)]);
    assert!(cls(4).unwrap_err().contains("value 9 is not one of the 2 classes"));

    let ds = open_semseg(small(&tmp.join("b"), "masks", &[1, 9, 255], "names: [a, b]\nignore_index: 9\n"))
        .unwrap();
    assert!((ds.ignore_index, ds.train.get(1).unwrap().mask.get(0, 0)) == (9, 9) && ds.train.get(2).is_err());

    for (i, (k, why)) in [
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
        assert_err_contains(open_semseg(small(&tmp.join(format!("bad{i}")), "masks", &[0], k)), why);
    }

    // Broken masks reported & replaced at batch time.
    let brk = tmp.join("broken");
    let yaml = small(&brk, "masks", &[0, 1, 2, 0, 1], "names: [a, b]\n");
    std::fs::remove_file(brk.join("masks/train/0.png")).unwrap();
    ClassMask::new(3, 2, 0).write_png(&brk.join("masks/train/1.png")).unwrap();
    std::fs::write(brk.join("images/train/3.png"), b"not an image").unwrap();
    let ds = open_semseg(yaml).unwrap();
    assert_eq!(
        (
            ds.report.broken_labels(),
            ds.report.skipped_images(),
            ds.train.len(),
            ds.report.skipped_label_images()
        ),
        (4, 2, 2, 4)
    );
    let msgs: String = ds.report.issues.iter().map(|i| i.message.as_str()).collect();
    assert!(msgs.contains("no mask for") && msgs.contains("the mask is 3x2"));
    let batch = epoch_batches(
        &ds.train,
        &TaskLoaderConfig { batch_size: 2, imgsz: 8, shuffle: false, ..Default::default() },
        0,
    )
    .unwrap()
    .next()
    .unwrap()
    .unwrap();
    assert_eq!((batch.shape, batch.unreadable.len(), batch.unreadable[0].index), ([2, 3, 8, 8], 1, 0));
    assert!(batch.masks.iter().all(|&v| v == 1 || v == IGNORE_INDEX));

    // Partial splits & missing split folder reporting.
    let sp = tmp.join("splits");
    let yaml = small(&sp, "masks", &[0, 1, 0], "names: [a, b]\ntest: images/test\n");
    std::fs::create_dir_all(sp.join("images/test")).unwrap();
    std::fs::remove_file(sp.join("masks/train/2.png")).unwrap();
    let sizes = |wanted: &[Split]| {
        let d = open_semseg_splits(&yaml, wanted).unwrap();
        ([d.train.len(), d.val.len(), d.test.len()], d.report.left_out())
    };
    assert_eq!(
        (sizes(&Split::ALL), sizes(&[Split::Val]), sizes(&[Split::Test])),
        (([2, 2, 0], 2), ([0, 2, 0], 1), ([0; 3], 0))
    );
    std::fs::write(&yaml, "train: images/none\nval: images/train\nnames: [a, b]\n").unwrap();
    assert_eq!(sizes(&[Split::Val]), ([0, 2, 0], 1));
    let ds = open_semseg(&yaml).unwrap();
    assert_eq!((ds.train.len(), ds.val.len()), (0, 2));
    assert!(
        ds.report
            .issues
            .iter()
            .any(|i| i.message.contains("images/none") && i.message.contains("does not exist"))
    );
}
