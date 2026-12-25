//! Shared test helpers: temporary directories, dataset/image/XML/JSON fixtures, and consistency/box assertions.
#![allow(dead_code)]

use folo_data::{BBox, Image, ImageFormat, Sample, encode, write_image};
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

/// Encodes and writes `img` to `path`, creating parent directories.
pub fn save_img(img: &Image, path: &Path, fmt: ImageFormat) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    write_image(img, path, fmt).unwrap();
}

/// Serialises a JSON value and writes it to `path`.
pub fn write_json(path: &Path, val: &serde_json::Value) {
    write(path, serde_json::to_vec(val).unwrap());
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
        let rel = Path::new(name);
        let stem = rel.file_stem().unwrap().to_string_lossy();
        let dir = match rel.parent().filter(|p| !p.as_os_str().is_empty()) {
            Some(p) => root.join(format!("labels/{split}")).join(p),
            None => root.join(format!("labels/{split}")),
        };
        write(&dir.join(format!("{stem}.txt")), txt);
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

/// Asserts a [`LoadedDataset`]'s classes and split sizes match.
pub fn assert_ds(ds: &folo_data::LoadedDataset, classes: &[&str], splits: [usize; 3]) {
    assert_eq!(ds.classes, classes);
    assert_eq!(ds.split_sizes(), splits, "{:#?}", ds.report);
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
pub fn assert_no_tmp_files(dir: &Path) {
    let leftover: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftover.is_empty(), "leftover tmp files in {}: {leftover:?}", dir.display());
}

/// Creates a relative file symlink, returning `false` if the OS denies symlink creation.
pub fn try_symlink_file(target_unix: &str, link: &Path) -> bool {
    std::fs::create_dir_all(link.parent().unwrap()).unwrap();
    #[cfg(unix)]
    let res = std::os::unix::fs::symlink(target_unix, link);
    #[cfg(windows)]
    let res = std::os::windows::fs::symlink_file(target_unix.replace('/', "\\"), link);
    res.is_ok()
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
