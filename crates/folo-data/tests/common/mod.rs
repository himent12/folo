//! Shared test helpers: temporary directories, dataset/image/XML/JSON fixtures, and consistency/box assertions.
#![allow(dead_code)]

pub mod loader;
pub mod sequence;
pub mod world;
pub mod world_dataset;

use folo_data::check::{CheckOptions, CheckReport, check};
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{
    BBox, Dataset, FileDataset, Image, ImageFormat, LoadedDataset, Sample, Split, encode, open, write_image,
};
use folo_test_support::TestDir;
use std::path::{Path, PathBuf};

/// A unique `folo-data-<tag>-...` directory under `FOLO_TEST_TMP` (else the system temp dir), removed on drop.
pub struct TempDir(TestDir);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        TempDir(TestDir::new(&format!("data-{tag}")))
    }
    pub fn path(&self) -> &Path {
        self.0.path()
    }
    pub fn join(&self, p: impl AsRef<Path>) -> PathBuf {
        self.0.join(p)
    }
}

/// Writes `bytes` to `path`, creating parent directories.
pub fn write(path: &Path, bytes: impl AsRef<[u8]>) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

/// Writes a `w x h` PNG filled with `color`.
pub fn write_png(path: &Path, w: u32, h: u32, color: [u8; 3]) {
    write(path, encode(&Image::new(w, h, color), ImageFormat::Png).unwrap());
}

/// Writes identical solid `w x h` PNGs under `dir/<name>` for each name in `names`.
pub fn write_pngs(dir: &Path, names: &[&str], (w, h): (u32, u32), color: [u8; 3]) {
    let bytes = encode(&Image::new(w, h, color), ImageFormat::Png).unwrap();
    for name in names {
        write(&dir.join(name), &bytes);
    }
}

/// Encodes and writes `img` to `path`, creating parent directories.
pub fn save_img(img: &Image, path: &Path, fmt: ImageFormat) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    write_image(img, path, fmt).unwrap();
}

/// Serialises a JSON value and writes it to `path`.
pub fn write_json(path: &Path, val: &serde_json::Value) {
    write(path, serde_json::to_vec(val).unwrap());
}

fn write_yolo_label(root: &Path, split: &str, name: &str, txt: &str) {
    let rel = Path::new(name);
    let stem = rel.file_stem().unwrap().to_string_lossy();
    let dir = match rel.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(p) => root.join(format!("labels/{split}")).join(p),
        None => root.join(format!("labels/{split}")),
    };
    write(&dir.join(format!("{stem}.txt")), txt);
}

/// Writes a YOLO image PNG under `root/images/<split>/<name>` and optional label under `root/labels/<split>/<stem>.txt`.
pub fn write_yolo_item(
    root: &Path,
    split: &str,
    name: &str,
    w: u32,
    h: u32,
    color: [u8; 3],
    label: Option<&str>,
) {
    write_png(&root.join(format!("images/{split}/{name}")), w, h, color);
    if let Some(txt) = label {
        write_yolo_label(root, split, name, txt);
    }
}

/// `(split, relative_name, (w, h), rgb, optional_label_txt)` entry for [`write_yolo_ds`].
pub type YoloItem<'a> = (&'a str, &'a str, (u32, u32), [u8; 3], Option<&'a str>);

/// Writes `data.yaml` (if non-empty) plus a slice of YOLO items.
pub fn write_yolo_ds(root: &Path, yaml: &str, items: &[YoloItem<'_>]) {
    if !yaml.is_empty() {
        write(&root.join("data.yaml"), yaml);
    }
    for &(split, name, (w, h), rgb, lbl) in items {
        write_yolo_item(root, split, name, w, h, rgb, lbl);
    }
}

/// Writes `data.yaml` (if non-empty) plus pre-encoded image byte blobs and optional label text.
pub fn write_yolo_encoded(root: &Path, yaml: &str, items: &[(&str, &str, &[u8], Option<&str>)]) {
    if !yaml.is_empty() {
        write(&root.join("data.yaml"), yaml);
    }
    for &(split, name, bytes, lbl) in items {
        write(&root.join(format!("images/{split}/{name}")), bytes);
        if let Some(txt) = lbl {
            write_yolo_label(root, split, name, txt);
        }
    }
}

/// Builds an unweighted [`Sample`].
pub fn sample(image: Image, boxes: Vec<BBox>) -> Sample {
    Sample { image, boxes, weights: None }
}

/// Asserts `res` is `Err` whose `Display` message contains `needle`.
#[track_caller]
pub fn assert_err_contains<T, E: std::fmt::Display>(res: Result<T, E>, needle: &str) {
    let msg = res.err().expect("expected Err").to_string();
    assert!(msg.contains(needle), "expected error containing {needle:?}, got: {msg}");
}

/// Asserts `res` is `Err(DataError::Format(_))`.
#[track_caller]
pub fn assert_format_err<T: std::fmt::Debug>(res: folo_data::Result<T>, ctx: &str) {
    let err = res.unwrap_err();
    assert!(matches!(err, folo_data::DataError::Format(_)), "{ctx}: expected Format error, got {err:?}");
}

/// Asserts `res` is `Err(DataError::Config(_))`.
#[track_caller]
pub fn assert_config_err<T: std::fmt::Debug>(res: folo_data::Result<T>, ctx: &str) {
    let err = res.unwrap_err();
    assert!(matches!(err, folo_data::DataError::Config(_)), "{ctx}: expected Config error, got {err:?}");
}

/// Encodes raw pixel bytes as a PNG with color type `ct`.
pub fn encode_png_raw(buf: &[u8], w: u32, h: u32, ct: image::ExtendedColorType) -> Vec<u8> {
    use image::ImageEncoder;
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out).write_image(buf, w, h, ct).unwrap();
    out
}

/// Builds a minimal unweighted [`folo_data::ImageEntry`] with only image path and boxes.
pub fn img_entry(image: PathBuf, boxes: Vec<BBox>) -> folo_data::ImageEntry {
    folo_data::ImageEntry { image, label: None, size: None, boxes, weights: None }
}

/// Writes `data.yaml` (if non-empty) plus YOLO items, then opens the dataset.
pub fn open_yolo_ds(root: &Path, yaml: &str, items: &[YoloItem<'_>]) -> LoadedDataset {
    write_yolo_ds(root, yaml, items);
    open(root).unwrap()
}

/// Runs `folo_data::check::check` with default options.
pub fn check_default(p: impl AsRef<Path>) -> CheckReport {
    check(p, &CheckOptions::default()).unwrap()
}

/// Asserts `check` with default options reports zero issues.
#[track_caller]
pub fn assert_check_clean(p: impl AsRef<Path>) {
    let rep = check_default(p);
    assert!(rep.issues.is_empty(), "unexpected check issues: {:?}", rep.issues);
}

/// Generates `take` synthetic images from a seeded [`SyntheticDataset`].
pub fn synth_images(images: usize, imgsz: u32, seed: u64, take: usize) -> Vec<Image> {
    let ds =
        SyntheticDataset::new(SyntheticConfig { images, imgsz, seed, ..Default::default() }, Split::Train)
            .unwrap();
    (0..take).map(|i| ds.get(i).unwrap().image).collect()
}

/// Builds a COCO image JSON object.
pub fn cimg(id: impl Into<serde_json::Value>, f: &str, w: u32, h: u32) -> serde_json::Value {
    serde_json::json!({"id": id.into(), "file_name": f, "width": w, "height": h})
}

/// Builds a COCO annotation JSON object (`image_id`, `category_id`, `bbox`).
pub fn cann(
    img: impl Into<serde_json::Value>,
    cat: impl Into<serde_json::Value>,
    bbox: [f64; 4],
) -> serde_json::Value {
    serde_json::json!({"image_id": img.into(), "category_id": cat.into(), "bbox": bbox})
}

/// Builds a COCO category JSON array from `(id, name)` pairs.
pub fn ccats(cats: &[(u64, &str)]) -> serde_json::Value {
    serde_json::Value::Array(
        cats.iter().map(|&(id, name)| serde_json::json!({"id": id, "name": name})).collect(),
    )
}

/// Writes a COCO instances JSON document.
pub fn write_coco(p: &Path, imgs: serde_json::Value, anns: serde_json::Value, cats: serde_json::Value) {
    write_json(p, &serde_json::json!({"images": imgs, "annotations": anns, "categories": cats}));
}

/// Asserts a [`BBox`] matches `(class, [cx, cy, w, h])` within `tol`.
#[track_caller]
pub fn assert_box_approx(b: BBox, class: u32, [cx, cy, w, h]: [f32; 4], tol: f32) {
    assert_eq!(b.class, class, "{b:?}");
    for (got, want) in [(b.cx, cx), (b.cy, cy), (b.w, w), (b.h, h)] {
        assert!((got - want).abs() < tol, "{b:?} vs [{cx}, {cy}, {w}, {h}] (tol={tol})");
    }
}

/// Writes a Pascal VOC PNG image under `JPEGImages/` and its XML under `Annotations/`.
pub fn write_voc_item(r: &Path, stem: &str, sz: (u32, u32), rgb: [u8; 3], objs: &[(&str, [f32; 4], bool)]) {
    let img = format!("{stem}.png");
    write_png(&r.join("JPEGImages").join(&img), sz.0, sz.1, rgb);
    write(&r.join(format!("Annotations/{stem}.xml")), voc_xml(&img, Some(sz), objs));
}

/// Returns `(box_count, weights)` for the entry in `split` whose last path components match `suffix`.
#[track_caller]
pub fn find_entry_weights(split: &FileDataset, suffix: &str) -> (usize, Option<Vec<f32>>) {
    let idx = split
        .entries()
        .iter()
        .position(|e| e.image.ends_with(suffix))
        .unwrap_or_else(|| panic!("missing image matching {suffix}"));
    (split.boxes(idx).len(), split.weights(idx).map(|w| w.to_vec()))
}

/// Clones `ds` with its train split's first entry boxes replaced by `boxes`.
pub fn with_train_box(ds: &LoadedDataset, boxes: Vec<BBox>) -> LoadedDataset {
    let mut out = ds.clone();
    let mut e = out.train.entries()[0].clone();
    e.boxes = boxes;
    out.train = FileDataset::new(Split::Train, out.classes.clone(), vec![e]);
    out
}

/// Asserts a [`LoadedDataset`]'s classes and split sizes match.
#[track_caller]
pub fn assert_ds(ds: &LoadedDataset, classes: &[&str], splits: [usize; 3]) {
    assert_eq!(ds.classes, classes);
    assert_eq!(ds.split_sizes(), splits, "{:#?}", ds.report);
}

/// Asserts `res` is `Err` and `out_dir` was never created.
#[track_caller]
pub fn assert_err_uncreated<T, E>(res: Result<T, E>, out_dir: &Path) {
    assert!(res.is_err(), "expected error for {}", out_dir.display());
    assert!(!out_dir.exists(), "failed operation must not create {}", out_dir.display());
}

/// Asserts two `f32` slices match bit-for-bit (NaN-safe).
#[track_caller]
pub fn assert_f32_bits_eq(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "{ctx}: bit mismatch");
}

/// Asserts every box across `splits` matches between `a` and `b` within `tol`.
#[track_caller]
pub fn assert_splits_boxes_close(a: &LoadedDataset, b: &LoadedDataset, splits: &[Split], tol: f32) {
    for &split in splits {
        let (sa, sb) = (a.split(split), b.split(split));
        assert_eq!(sa.len(), sb.len(), "split {split} len");
        for i in 0..sa.len() {
            assert_boxes_close(sa.boxes(i), sb.boxes(i), tol);
        }
    }
}

/// Unpacks an in-memory tar archive into `dir`.
pub fn unpack_tar(bytes: &[u8], dir: &Path) {
    tar::Archive::new(bytes).unpack(dir).unwrap();
}

/// Asserts `check` fails on every mutated default config in `cases`.
#[track_caller]
pub fn assert_bad_cfgs<T: Default + std::fmt::Debug>(cases: &[fn(&mut T)], check: impl Fn(&T) -> bool) {
    for mutate in cases {
        let mut cfg = T::default();
        mutate(&mut cfg);
        assert!(check(&cfg), "expected rejection for {cfg:?}");
    }
}

/// 64-bit FNV-1a update helper.
pub fn fnv1a_step(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01B3);
    }
    h
}

/// One-shot 64-bit FNV-1a hash of `bytes`.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    fnv1a_step(0xCBF2_9CE4_8422_2325, bytes)
}

/// Sets the modification time of an existing file.
pub fn set_mtime(path: &Path, time: std::time::SystemTime) {
    std::fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
}

/// Sets the modification time of an existing file to `hours` ago.
pub fn age_hours(path: &Path, hours: u64) {
    set_mtime(path, std::time::SystemTime::now() - std::time::Duration::from_secs(3600 * hours));
}

/// Builds a `w x h` RGB image by evaluating `f(x, y)` at each pixel.
pub fn xy_img(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Image {
    let mut img = Image::new(w, h, [0; 3]);
    for y in 0..h {
        for x in 0..w {
            img.set_pixel(x, y, f(x, y));
        }
    }
    img
}

/// Builds a deterministic pseudo-random `w x h` RGB image from `seed`.
pub fn noisy_img(w: u32, h: u32, seed: u64) -> Image {
    let mut rng = folo_data::Rng::new(seed);
    Image { width: w, height: h, data: (0..w * h * 3).map(|_| rng.below(256) as u8).collect() }
}

/// Creates a directory symlink (Unix) or NTFS junction (Windows).
#[cfg(windows)]
pub fn link_folder(link: &Path, target: &Path) -> Result<(), String> {
    let o = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .args([link, target].map(|p| p.to_string_lossy().replace('/', "\\")))
        .output()
        .map_err(|e| e.to_string())?;
    o.status.success().then_some(()).ok_or_else(|| {
        format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
            .trim()
            .to_string()
    })
}

#[cfg(unix)]
pub fn link_folder(link: &Path, target: &Path) -> Result<(), String> {
    std::os::unix::fs::symlink(target, link).map_err(|e| e.to_string())
}

/// Writes a minimal Pascal VOC `<annotation>` XML document.
pub fn voc_xml(filename: &str, size: Option<(u32, u32)>, objects: &[(&str, [f32; 4], bool)]) -> String {
    let mut s = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<annotation>\n  <filename>{filename}</filename>\n"
    );
    if let Some((w, h)) = size {
        s.push_str(&format!("  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>\n"));
    }
    for (name, [x1, y1, x2, y2], diff) in objects {
        let d = usize::from(*diff);
        s.push_str(&format!(
            "  <object><name>{name}</name><difficult>{d}</difficult>\
             <bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>\n"
        ));
    }
    s.push_str("</annotation>\n");
    s
}

/// Inserts an EXIF APP1 segment with the given orientation right after the JPEG SOI marker.
pub fn with_exif_orientation(jpeg: &[u8], orientation: u16, big_endian: bool) -> Vec<u8> {
    assert!(jpeg.len() >= 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
    let u16b = |v: u16| if big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
    let u32b = |v: u32| if big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
    let mut seg = b"Exif\0\0".to_vec();
    for s in [
        if big_endian { b"MM".as_slice() } else { b"II" },
        &u16b(42),
        &u32b(8),
        &u16b(1),
        &u16b(0x0112),
        &u16b(3),
        &u32b(1),
        &u16b(orientation),
        &[0, 0],
        &u32b(0),
    ] {
        seg.extend_from_slice(s);
    }
    let mut out = Vec::with_capacity(jpeg.len() + seg.len() + 4);
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&((seg.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&seg);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// Asserts two box slices match in length, class, and coordinates within `tol`.
#[track_caller]
pub fn assert_boxes_close(a: &[BBox], b: &[BBox], tol: f32) {
    assert_eq!(a.len(), b.len(), "box count mismatch: {a:?} vs {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.class, y.class);
        for (p, q) in [(x.cx, y.cx), (x.cy, y.cy), (x.w, y.w), (x.h, y.h)] {
            assert!((p - q).abs() < tol, "{x:?} vs {y:?} (tol={tol})");
        }
    }
}

/// Asserts `dir` contains no leftover `.tmp` files.
#[track_caller]
pub fn assert_no_tmp_files(dir: &Path) {
    let leftover: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftover.is_empty(), "leftover tmp files in {}: {leftover:?}", dir.display());
}

/// Creates a relative file symlink, returning `false` only on Windows when symlink privileges are not held.
pub fn try_symlink_file(target_unix: &str, link: &Path) -> bool {
    std::fs::create_dir_all(link.parent().unwrap()).unwrap();
    #[cfg(unix)]
    let res = std::os::unix::fs::symlink(target_unix, link);
    #[cfg(windows)]
    let res = std::os::windows::fs::symlink_file(target_unix.replace('/', "\\"), link);
    match res {
        Ok(()) => true,
        #[cfg(windows)]
        Err(err)
            if err.raw_os_error()
                == Some(windows_sys::Win32::Foundation::ERROR_PRIVILEGE_NOT_HELD as i32) =>
        {
            false
        }
        Err(err) => panic!("failed to create file symlink {} -> {target_unix}: {err}", link.display()),
    }
}

/// Sorted relative `/` paths of all regular files under `dir`.
pub fn sorted_files(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = walkdir::WalkDir::new(dir)
        .into_iter()
        .map(Result::unwrap)
        .filter(|e| !e.file_type().is_dir())
        .map(|e| e.path().strip_prefix(dir).unwrap().to_string_lossy().replace('\\', "/"))
        .collect();
    out.sort();
    out
}

/// Pure, easily separable colours per class.
pub const CLASS_COLORS: [[u8; 3]; 4] = [[250, 0, 0], [0, 250, 0], [0, 0, 250], [250, 250, 0]];
pub const BACKGROUND: [u8; 3] = [20, 20, 20];

/// Which class colour (if any) a pixel clearly is.
pub fn class_of(p: [u8; 3]) -> Option<usize> {
    let (hi, lo) = (|v: u8| v > 190, |v: u8| v < 50);
    match (hi(p[0]), hi(p[1]), hi(p[2])) {
        (true, false, false) if lo(p[1]) && lo(p[2]) => Some(0),
        (false, true, false) if lo(p[0]) && lo(p[2]) => Some(1),
        (false, false, true) if lo(p[0]) && lo(p[1]) => Some(2),
        (true, true, false) if lo(p[2]) => Some(3),
        _ => None,
    }
}

/// A sample with axis-aligned coloured rectangles and their exact boxes.
pub fn rect_sample(w: u32, h: u32, rects: &[(u32, [i64; 4])]) -> Sample {
    let mut image = Image::new(w, h, BACKGROUND);
    let mut boxes = Vec::new();
    for &(class, [x1, y1, x2, y2]) in rects {
        image.fill_rect(x1, y1, x2, y2, CLASS_COLORS[class as usize]);
        boxes.push(BBox::from_pixel_xyxy(class, [x1 as f32, y1 as f32, x2 as f32, y2 as f32], w, h));
    }
    Sample { image, boxes, weights: None }
}

/// A deterministic random rect sample (`seed` picks sizes, positions and classes; rects do not overlap).
pub fn random_rect_sample(seed: u64, w: u32, h: u32, n: usize) -> Sample {
    let mut rng = folo_data::Rng::new(seed);
    let mut rects: Vec<(u32, [i64; 4])> = Vec::new();
    for _ in 0..n * 10 {
        if rects.len() == n {
            break;
        }
        let (rw, rh) = (rng.range_inclusive(8, (w / 3) as i64), rng.range_inclusive(8, (h / 3) as i64));
        let (x, y) = (rng.range_inclusive(0, w as i64 - rw), rng.range_inclusive(0, h as i64 - rh));
        let r = [x, y, x + rw, y + rh];
        if !rects
            .iter()
            .any(|(_, o)| r[0] < o[2] + 2 && o[0] < r[2] + 2 && r[1] < o[3] + 2 && o[1] < r[3] + 2)
        {
            rects.push((rng.below(4) as u32, r));
        }
    }
    rect_sample(w, h, &rects)
}

/// Checks that boxes and pixels agree:
/// - every pixel that clearly has class `c`'s colour lies inside (within `tol` px of) a box of class `c`;
/// - every box of reasonable size contains a decent share of its class colour (at least `min_fill`).
#[track_caller]
pub fn assert_consistent(s: &Sample, tol: f32, min_fill: f32, what: &str) {
    let (w, h) = (s.image.width, s.image.height);
    let px_boxes: Vec<(usize, [f32; 4])> =
        s.boxes.iter().map(|b| (b.class as usize, b.pixel_xyxy(w, h))).collect();
    for b in &s.boxes {
        assert!(b.w > 0.0 && b.h > 0.0, "{what}: degenerate box {b:?}");
        let [x1, y1, x2, y2] = b.xyxy();
        assert!(
            x1 >= -1e-4 && y1 >= -1e-4 && x2 <= 1.0 + 1e-4 && y2 <= 1.0 + 1e-4,
            "{what}: box outside image {b:?}"
        );
    }
    let mut orphans = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let Some(c) = class_of(s.image.pixel(x, y)) else { continue };
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            if !px_boxes.iter().any(|&(bc, [x1, y1, x2, y2])| {
                bc == c && fx >= x1 - tol && fx <= x2 + tol && fy >= y1 - tol && fy <= y2 + tol
            }) {
                orphans.push((x, y, c));
            }
        }
    }
    assert!(
        orphans.is_empty(),
        "{what}: {} class pixels outside their boxes, e.g. {:?}",
        orphans.len(),
        &orphans[..orphans.len().min(5)]
    );
    for &(c, [x1, y1, x2, y2]) in &px_boxes {
        if x2 - x1 < 6.0 || y2 - y1 < 6.0 {
            continue;
        }
        let (mut n, mut hit) = (0usize, 0usize);
        for y in (y1.ceil() as u32 + 1)..(y2.floor() as u32).saturating_sub(1) {
            for x in (x1.ceil() as u32 + 1)..(x2.floor() as u32).saturating_sub(1) {
                n += 1;
                if class_of(s.image.pixel(x, y)) == Some(c) {
                    hit += 1;
                }
            }
        }
        if n > 0 {
            let fill = hit as f32 / n as f32;
            assert!(
                fill >= min_fill,
                "{what}: box of class {c} at {:?} is only {fill:.2} filled",
                [x1, y1, x2, y2]
            );
        }
    }
}

/// Builds a [`folo_data::world::FepHeader`] template for tests.
pub fn fep_header(
    codec: folo_data::world::FrameCodec,
    continuous_actions: bool,
    action_dim: u32,
    width: u32,
    height: u32,
) -> folo_data::world::FepHeader {
    use folo_data::world::{FEP_VERSION, FepHeader};
    FepHeader {
        version: FEP_VERSION,
        has_rewards: true,
        has_dones: true,
        continuous_actions,
        codec,
        action_dim,
        width,
        height,
        fps: 15.0,
        episode_count: 0,
        index_offset: 64,
        payload_hash: 0,
    }
}

/// Builds a discrete [`folo_data::world::WorldManifest`] for tests.
pub fn world_manifest(
    storage: folo_data::world::WorldStorage,
    codec: folo_data::world::FrameCodec,
    resolution: [u32; 2],
    names: &[&str],
    has_rd: bool,
    splits: folo_data::world::WorldSplits,
) -> folo_data::world::WorldManifest {
    use folo_data::world::{ActionSpace, WORLD_FORMAT_VERSION, WorldManifest};
    WorldManifest {
        format_version: WORLD_FORMAT_VERSION,
        storage,
        codec,
        fps: 15.0,
        resolution,
        environment: None,
        seed: None,
        action_space: ActionSpace::Discrete { names: names.iter().map(|s| (*s).into()).collect() },
        has_rewards: has_rd,
        has_dones: has_rd,
        splits,
    }
}
