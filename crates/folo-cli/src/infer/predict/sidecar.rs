//! The files `folo predict` writes next to its annotated copies: YOLO labels (`--save-txt`), cropped detections
//! (`--save-crop`) and depth maps or masks (`--save-maps`).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use folo_api::json;
use folo_data::{Image, ImageFormat};
use folo_vision::{Detection, TrackedDetection, Xyxy};
use serde_json::{Value, json};

use super::save::{dataset_files, is_windows_device_name};
use super::save_error;
use crate::bench::{io_err, usage_err};
use crate::cli::PredictArgs;
use crate::output::{CliError, record_path};
use crate::output_file::{StagedFile, ensure_parent, parent_dir};

/// Linux allows 255 bytes for a whole name, with the number and extension that follow.
const MAX_NAME_BYTES: usize = 200;

/// A name from outside (a class, a URL) as one path component that is valid on every system. It is empty when
/// nothing usable is left.
pub(super) fn safe_name(name: &str) -> String {
    let clean = |c: char| if c.is_control() || r#"/\:*?"<>|"#.contains(c) { '_' } else { c };
    let mut safe = String::new();
    for c in name.trim_start().chars().map(clean) {
        if safe.len() + c.len_utf8() > MAX_NAME_BYTES {
            break;
        }
        safe.push(c);
    }
    // Windows drops trailing dots and spaces, which also covers `.` and `..`.
    let name = safe.trim_end_matches(['.', ' ']);
    if is_windows_device_name(name) { format!("_{name}") } else { name.to_string() }
}

/// What `--save-maps` writes for models of a kind.
pub(crate) struct MapFiles {
    /// What people call one of them.
    pub(crate) name: &'static str,
    /// Their folder below `--save`, named as in a dataset.
    pub(crate) folder: &'static str,
    /// The key of this folder in the last record.
    pub(crate) saved_to: &'static str,
    /// The key of the file in the record of an image.
    pub(crate) key: &'static str,
}

/// The folders below `--save`, and what is needed to name and check the files in them.
pub(super) struct Sidecars {
    labels: Option<PathBuf>,
    with_conf: bool,
    crops: Option<PathBuf>,
    /// The crop folder of each class id.
    class_folders: Vec<String>,
    /// Resolved folders of the input images, and of the labels, depth maps and masks that their datasets have for them. No
    /// crop is written there.
    input_folders: HashSet<PathBuf>,
    /// Crop folders already compared with `input_folders`.
    checked: HashSet<PathBuf>,
}

/// The labels and crops of one image, or its map.
#[derive(Default)]
pub(super) struct ImageFiles {
    files: Vec<(PathBuf, Content)>,
    label: Option<String>,
    crops: Option<Vec<String>>,
    /// The key and the path of the map.
    map: Option<(&'static str, String)>,
}

enum Content {
    Label(String),
    Crop([u32; 4]),
    /// An encoded PNG.
    Map(Vec<u8>),
}

/// Files written and synced under temporary names.
pub(super) struct StagedFiles(Vec<(StagedFile, PathBuf)>);

impl Sidecars {
    /// `None` without `--save-txt` and `--save-crop`. Both require `--save`.
    pub(super) fn from_args(args: &PredictArgs, classes: &[String]) -> Option<Self> {
        let [labels, crops] = folders(args);
        if labels.is_none() && crops.is_none() {
            return None;
        }
        let folder = |(id, name): (usize, &String)| match safe_name(name) {
            name if name.is_empty() => format!("class{id}"),
            name => name,
        };
        Some(Self {
            labels,
            with_conf: args.save_conf,
            crops,
            class_folders: classes.iter().enumerate().map(folder).collect(),
            input_folders: HashSet::new(),
            checked: HashSet::new(),
        })
    }

    pub(super) fn labels_dir(&self) -> Option<&Path> {
        self.labels.as_deref()
    }

    /// Keeps crops apart from the input images, the files of their datasets and the annotated copies. `images` holds each
    /// path with its name below `--save`.
    pub(super) fn protect_inputs(
        &mut self,
        images: &[(PathBuf, PathBuf)],
        may_have_dangling_links: bool,
    ) -> Result<(), CliError> {
        let Some(crops) = &self.crops else { return Ok(()) };
        mixes_with(images, crops, "--save-crop", "crops")?;
        // Without an old folder and without broken links, no path can lead from it to an input. A part that is missing
        // before `..` hides an old folder until the first file is saved.
        let hidden = crops.components().any(|c| c == Component::ParentDir);
        if may_have_dangling_links || hidden || std::fs::symlink_metadata(crops).is_ok() {
            let folders: HashSet<&Path> = images.iter().map(|(path, _)| parent_dir(path)).collect();
            self.input_folders.extend(folders.into_iter().filter_map(|dir| std::fs::canonicalize(dir).ok()));
            let targets = images.iter().filter_map(|(path, _)| link_target(path));
            self.input_folders.extend(targets.filter_map(|target| target.parent().map(Path::to_path_buf)));
            self.input_folders
                .extend(dataset_files(images).iter().map(|file| parent_dir(&file.path).to_path_buf()));
        }
        Ok(())
    }

    /// Names the files of one image. `stem` is its name below the folders, without an extension.
    pub(super) fn image_files(
        &self,
        stem: &Path,
        (width, height): (u32, u32),
        detections: &[Detection],
        tracks: Option<&[TrackedDetection]>,
    ) -> ImageFiles {
        // The order of the record's boxes, so a crop's number is the index of its box.
        let boxes: Vec<(u32, f32, Xyxy)> = match tracks {
            Some(tracks) => tracks.iter().map(|t| (t.class_id, t.score, t.bbox)).collect(),
            None => detections.iter().map(|d| (d.class, d.score, d.bbox)).collect(),
        };
        let mut out = ImageFiles::default();
        if let Some(dir) = &self.labels {
            let path = with_suffix(&dir.join(stem), ".txt");
            out.label = Some(record_path(&path));
            out.files.push((path, Content::Label(label_text(&boxes, width, height, self.with_conf))));
        }
        if let Some(dir) = &self.crops {
            let mut names = Vec::new();
            for (i, (class, _, bbox)) in boxes.iter().enumerate() {
                let Some(rect) = crop_rect(bbox, width, height) else { continue };
                let folder = match self.class_folders.get(*class as usize) {
                    Some(folder) => dir.join(folder),
                    None => dir.join(format!("class{class}")),
                };
                let path = with_suffix(&folder.join(stem), &format!("_{i}.png"));
                names.push(record_path(&path));
                out.files.push((path, Content::Crop(rect)));
            }
            out.crops = Some(names);
        }
        out
    }

    /// Creates the missing folders of `files` and refuses a crop folder that leads to an input image or to a file of its
    /// dataset.
    pub(super) fn prepare(&mut self, files: &ImageFiles) -> Result<(), CliError> {
        for (path, content) in &files.files {
            ensure_parent(path).map_err(|e| save_error(path, e))?;
            let folder = parent_dir(path);
            if !matches!(content, Content::Crop(_))
                || self.input_folders.is_empty()
                || self.checked.contains(folder)
            {
                continue;
            }
            let resolved = std::fs::canonicalize(folder).map_err(|e| save_error(path, e))?;
            if self.input_folders.contains(&resolved) {
                return Err(io_err(format!(
                    "cannot write {}: its folder holds input images, or their labels, depth maps or masks",
                    json::path(path)
                ))
                .hint("choose a different --save folder"));
            }
            self.checked.insert(folder.to_owned());
        }
        Ok(())
    }
}

/// Refuses inputs whose annotated copies would go to `folder`, which `flag` fills with `files`. `images` holds each path
/// with its name below `--save`.
pub(super) fn mixes_with(
    images: &[(PathBuf, PathBuf)],
    folder: &Path,
    flag: &str,
    files: &str,
) -> Result<(), CliError> {
    let name = folder.file_name().unwrap_or_default().to_string_lossy();
    let inside = |rel: &Path| {
        let mut parts = rel.components();
        matches!(parts.next(), Some(Component::Normal(first)) if parts.next().is_some()
            && first.to_string_lossy().trim_end_matches(['.', ' ']).eq_ignore_ascii_case(&name))
    };
    let Some((path, _)) = images.iter().find(|(_, rel)| inside(rel)) else { return Ok(()) };
    Err(usage_err(format!(
        "{flag} would mix {files} with the annotated copy of {}, which also goes to {}",
        json::path(path),
        json::path(folder)
    ))
    .hint(format!("predict the input's `{name}` folder as a source of its own")))
}

/// The folders of `--save-txt` and `--save-crop`.
pub(super) fn folders(args: &PredictArgs) -> [Option<PathBuf>; 2] {
    [("labels", args.save_txt), ("crops", args.save_crop)]
        .map(|(name, on)| args.save.as_deref().filter(|_| on).map(|dir| dir.join(name)))
}

/// Adds the output folders to the final record.
pub(super) fn report_folders(args: &PredictArgs, record: &mut Value) {
    let keys = ["labels_saved_to", "crops_saved_to"];
    for (key, dir) in keys.into_iter().zip(folders(args)) {
        if let Some(dir) = dir {
            record[key] = json!(record_path(dir));
        }
    }
}

/// The end of the closing line, such as `, labels in out/labels`.
pub(super) fn folders_note(args: &PredictArgs) -> String {
    let named = ["labels", "crops"].into_iter().zip(folders(args));
    named.filter_map(|(what, dir)| Some(format!(", {what} in {}", json::path(dir?)))).collect()
}

impl ImageFiles {
    /// Only a label file, for a model whose labels are not upright boxes.
    pub(super) fn label(path: &Path, text: String) -> Self {
        let files = vec![(path.to_path_buf(), Content::Label(text))];
        Self { files, label: Some(record_path(path)), ..Self::default() }
    }

    /// Only a map, as an encoded PNG.
    pub(super) fn map(path: &Path, kind: &MapFiles, png: Vec<u8>) -> Self {
        let files = vec![(path.to_path_buf(), Content::Map(png))];
        Self { files, map: Some((kind.key, record_path(path))), ..Self::default() }
    }

    pub(super) fn record(&self, record: &mut Value) {
        if let Some(label) = &self.label {
            record["labels"] = json!(label);
        }
        if let Some(crops) = &self.crops {
            record["crops"] = json!(crops);
        }
        if let Some((key, map)) = &self.map {
            record[*key] = json!(map);
        }
    }

    /// Whether every folder exists already.
    pub(super) fn folders_exist(&self) -> bool {
        self.files.iter().all(|(path, _)| parent_dir(path).is_dir())
    }

    /// Writes each file under a temporary name. `canvas` must not be annotated yet.
    pub(super) fn stage(&self, canvas: &Image) -> Result<StagedFiles, CliError> {
        let stage = |(path, content): &(PathBuf, Content)| {
            let staged = match content {
                Content::Label(text) => StagedFile::write(path, text.as_bytes()),
                Content::Map(png) => StagedFile::write(path, png),
                Content::Crop(rect) => {
                    let png = folo_data::encode(&crop(canvas, *rect), ImageFormat::Png)
                        .map_err(|e| save_error(path, e))?;
                    StagedFile::write(path, &png)
                }
            };
            Ok((staged.map_err(|e| save_error(path, e))?, path.clone()))
        };
        self.files.iter().map(stage).collect::<Result<_, CliError>>().map(StagedFiles)
    }
}

impl StagedFiles {
    /// Gives the files their names, then the annotated copy at `dst`. A folder in the place of any file
    /// is found before the first one is replaced.
    pub(super) fn publish(self, copy: StagedFile, dst: &Path) -> Result<(), CliError> {
        let all = || self.0.iter().map(|(_, path)| path.as_path()).chain([dst]);
        if let Some(path) = all().find(|path| std::fs::symlink_metadata(path).is_ok_and(|m| m.is_dir())) {
            return Err(save_error(path, "a folder has this name"));
        }
        let publish = |file: StagedFile, path: &Path| file.publish(path).map_err(|e| save_error(path, e));
        self.0.into_iter().try_for_each(|(file, path)| publish(file, &path))?;
        publish(copy, dst)
    }
}

/// Appends to the last component. `with_extension` would cut `photo.v2` to `photo`.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut path = path.as_os_str().to_owned();
    path.push(suffix);
    path.into()
}

/// Where an input image really is when it is a link, also when nothing is there yet.
fn link_target(path: &Path) -> Option<PathBuf> {
    let mut target = parent_dir(path).join(std::fs::read_link(path).ok()?);
    // As many hops as Linux follows.
    for _ in 0..40 {
        let Ok(next) = std::fs::read_link(&target) else { break };
        target = parent_dir(&target).join(next);
    }
    crate::dataset::canonical_target(&target)
}

/// The names below the output folders, without extension: `a/b` for `a/b.jpg`, then `a/b_2` for `a/b.png`.
pub(super) fn unique_stems<'a>(names: impl Iterator<Item = &'a Path>) -> Vec<PathBuf> {
    let mut used: HashSet<String> = HashSet::new();
    let mut next: HashMap<String, usize> = HashMap::new();
    let key = |stem: &Path| stem.to_string_lossy().to_lowercase();
    names
        .map(|name| {
            let base = name.with_extension("");
            let count = next.entry(key(&base)).or_insert(1);
            loop {
                let stem = if *count == 1 { base.clone() } else { with_suffix(&base, &format!("_{count}")) };
                *count += 1;
                if used.insert(key(&stem)) {
                    return stem;
                }
            }
        })
        .collect()
}

/// Clips a box to the image. `None` when nothing of it is inside.
fn clip(b: &Xyxy, width: u32, height: u32) -> Option<[f32; 4]> {
    let (w, h) = (width as f32, height as f32);
    let [x1, y1, x2, y2] = [b.x1.max(0.), b.y1.max(0.), b.x2.min(w), b.y2.min(h)];
    // `max` and `min` drop a NaN, so test the box itself.
    (b.to_array().iter().all(|v| v.is_finite()) && x1 < x2 && y1 < y2).then_some([x1, y1, x2, y2])
}

/// The pixels a box touches, as `x1, y1, x2, y2` with an exclusive end.
fn crop_rect(b: &Xyxy, width: u32, height: u32) -> Option<[u32; 4]> {
    let [x1, y1, x2, y2] = clip(b, width, height)?;
    Some([x1.floor() as u32, y1.floor() as u32, x2.ceil() as u32, y2.ceil() as u32])
}

fn crop(image: &Image, [x1, y1, x2, y2]: [u32; 4]) -> Image {
    let row = |y: u32| {
        let start = (y as usize * image.width as usize + x1 as usize) * 3;
        &image.data[start..start + (x2 - x1) as usize * 3]
    };
    Image { width: x2 - x1, height: y2 - y1, data: (y1..y2).flat_map(row).copied().collect() }
}

/// One `class cx cy w h [conf]` line per box, normalized by the image size.
fn label_text(boxes: &[(u32, f32, Xyxy)], width: u32, height: u32, with_conf: bool) -> String {
    let (w, h) = (f64::from(width), f64::from(height));
    let mut text = String::new();
    for (class, score, bbox) in boxes {
        let Some(clipped) = clip(bbox, width, height) else { continue };
        let [x1, y1, x2, y2] = clipped.map(f64::from);
        let [cx, cy, bw, bh] = [(x1 + x2) / 2. / w, (y1 + y2) / 2. / h, (x2 - x1) / w, (y2 - y1) / h];
        let _ = write!(text, "{class} {cx:.6} {cy:.6} {bw:.6} {bh:.6}");
        if with_conf {
            let _ = write!(text, " {score:.6}");
        }
        text.push('\n');
    }
    text
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use super::*;

    fn sidecars(save: &Path, classes: &[&str]) -> Sidecars {
        Sidecars {
            labels: Some(save.join("labels")),
            with_conf: false,
            crops: Some(save.join("crops")),
            class_folders: classes.iter().map(|c| safe_name(c)).collect(),
            input_folders: HashSet::new(),
            checked: HashSet::new(),
        }
    }

    fn found(class: u32, b: [f32; 4]) -> Detection {
        Detection { bbox: Xyxy::new(b[0], b[1], b[2], b[3]), score: 0.5, class }
    }

    #[test]
    fn names_from_outside_stay_one_valid_component() {
        for (name, want) in [
            ("traffic light", "traffic light"),
            ("../../etc", ".._.._etc"),
            (r"..\..\x", ".._.._x"),
            ("/abs", "_abs"),
            ("C:evil", "C_evil"),
            ("a<b>|c?*\"\n", "a_b__c____"),
            ("dots.. .", "dots"),
            ("..", ""),
            (" ", ""),
            ("con", "_con"),
            ("NUL.txt", "_NUL.txt"),
            ("com1", "_com1"),
            ("console", "console"),
            ("猫", "猫"),
        ] {
            let safe = safe_name(name);
            assert_eq!(safe, want, "{name:?}");
            assert!(Path::new(&safe).components().all(|c| matches!(c, Component::Normal(_))), "{name:?}");
        }
        // The cut never splits a character.
        assert_eq!(safe_name(&"é".repeat(300)), "é".repeat(100));
        assert_eq!(safe_name(&"猫".repeat(300)), "猫".repeat(66));
    }

    #[test]
    fn labels_are_clipped_normalized_and_optionally_scored() {
        let boxes = [
            (3, 0.25, Xyxy::new(10., 5., 30., 15.)),
            (0, 0.5, Xyxy::new(-20., -20., 20., 10.)),
            // Outside, empty and broken boxes have no line.
            (1, 0.9, Xyxy::new(50., 5., 60., 9.)),
            (1, 0.9, Xyxy::new(5., 5., 5., 9.)),
            (1, 0.9, Xyxy::new(f32::NAN, 0., 9., 9.)),
        ];
        assert_eq!(
            label_text(&boxes, 40, 20, false),
            "3 0.500000 0.500000 0.500000 0.500000\n0 0.250000 0.250000 0.500000 0.500000\n"
        );
        assert!(
            label_text(&boxes, 40, 20, true).starts_with("3 0.500000 0.500000 0.500000 0.500000 0.250000\n")
        );
        assert_eq!(label_text(&[], 40, 20, true), "");
    }

    #[test]
    fn crops_hold_every_touched_pixel_inside_the_image() {
        for (b, want) in [
            ([1.2, 0.9, 2.1, 1.1], Some([1, 0, 3, 2])),
            ([-9., -9., 99., 99.], Some([0, 0, 4, 3])),
            ([3.9, 2.9, 9., 9.], Some([3, 2, 4, 3])),
            ([4., 0., 9., 3.], None),
            ([2., 1., 2., 2.], None),
            ([0., f32::NAN, 2., 2.], None),
            ([0., 0., f32::INFINITY, 2.], None),
        ] {
            assert_eq!(crop_rect(&Xyxy::new(b[0], b[1], b[2], b[3]), 4, 3), want, "{b:?}");
        }
        let image = Image { width: 4, height: 3, data: (0..36).collect() };
        let part = crop(&image, [1, 1, 3, 3]);
        assert_eq!((part.width, part.height), (2, 2));
        assert_eq!(part.data, [15, 16, 17, 18, 19, 20, 27, 28, 29, 30, 31, 32]);
    }

    #[test]
    fn stems_are_unique_in_any_letter_case() {
        let names = ["a.jpg", "a.png", "A.bmp", "a_2.jpg", "d/a.jpg", "v1.2.jpg"];
        let stems: Vec<_> = unique_stems(names.iter().map(Path::new))
            .iter()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .collect();
        assert_eq!(stems, ["a", "a_2", "A_3", "a_2_2", "d/a", "v1.2"]);
    }

    #[test]
    fn files_are_numbered_by_box_and_hold_undrawn_pixels() {
        let dir = TestDir::new("predict-sidecar");
        let mut sidecars = sidecars(&dir.join("out"), &["../up", "car"]);
        let image = Image { width: 4, height: 3, data: (0..36).collect() };
        let boxes = [
            found(1, [0., 0., 2., 1.]),
            found(0, [9., 9., 12., 12.]),
            found(0, [1., 1., 3., 3.]),
            found(7, [0., 0., 4., 3.]),
        ];
        let files = sidecars.image_files(Path::new("sub/v1.2"), (4, 3), &boxes, None);
        let mut record = json!({});
        files.record(&mut record);
        let below = |v: &Value| v.as_str().unwrap().split_once("/out/").unwrap().1.to_string();
        assert_eq!(below(&record["labels"]), "labels/sub/v1.2.txt");
        // The second box is outside the image, so its number is missing.
        assert_eq!(
            record["crops"].as_array().unwrap().iter().map(below).collect::<Vec<_>>(),
            ["crops/car/sub/v1.2_0.png", "crops/.._up/sub/v1.2_2.png", "crops/class7/sub/v1.2_3.png"]
        );
        assert!(!files.folders_exist());
        sidecars.prepare(&files).unwrap();
        assert!(files.folders_exist());

        // Nothing has its final name before `publish`, and dropped files leave nothing behind.
        drop(files.stage(&image).unwrap());
        let crops = dir.join("out/crops/.._up/sub");
        assert_eq!(std::fs::read_dir(&crops).unwrap().count(), 0);
        let copy = dir.join("out/copy.png");
        let publish = || files.stage(&image)?.publish(StagedFile::write(&copy, b"copy").unwrap(), &copy);
        // A folder in the way of the last crop, or of the copy, leaves every file as it was.
        for blocked in [dir.join("out/crops/class7/sub/v1.2_3.png"), copy.clone()] {
            std::fs::create_dir(&blocked).unwrap();
            let e = publish().unwrap_err();
            assert!(e.code == "io_error" && e.message.ends_with("a folder has this name"), "{}", e.message);
            assert_eq!(std::fs::read_dir(&crops).unwrap().count(), 0);
            assert_eq!(std::fs::read_dir(dir.join("out/labels/sub")).unwrap().count(), 0);
            std::fs::remove_dir(&blocked).unwrap();
        }
        publish().unwrap();
        assert_eq!(std::fs::read(&copy).unwrap(), b"copy");
        let saved = folo_data::read_image(&crops.join("v1.2_2.png")).unwrap();
        assert_eq!(saved, crop(&image, [1, 1, 3, 3]));
        let label = std::fs::read_to_string(dir.join("out/labels/sub/v1.2.txt")).unwrap();
        assert_eq!(label.lines().map(|l| &l[..1]).collect::<Vec<_>>(), ["1", "0", "7"]);

        // An empty record tells "no boxes" from "not asked for".
        let mut record = json!({});
        sidecars.image_files(Path::new("b"), (4, 3), &[], None).record(&mut record);
        assert_eq!(record["crops"], json!([]));
        ImageFiles::default().record(&mut record["none"]);
        assert!(record["none"].is_null());
    }

    #[test]
    fn crops_never_go_to_a_folder_of_inputs() {
        let dir = TestDir::new("predict-crop-inputs");
        let out = dir.join("out");
        let input = out.join("crops/car");
        std::fs::create_dir_all(&input).unwrap();
        std::fs::write(input.join("a_0.png"), b"input").unwrap();
        let mut own = sidecars(&out, &["car", "bus"]);
        own.protect_inputs(&[(input.join("a_0.png"), "a_0.png".into())], false).unwrap();
        let files = |class| own.image_files(Path::new("a"), (9, 9), &[found(class, [0., 0., 5., 5.])], None);
        let (car, bus) = (files(0), files(1));
        let e = own.prepare(&car).unwrap_err();
        assert!(e.code == "io_error" && e.message.contains("holds input images"), "{}", e.message);
        own.prepare(&bus).unwrap();
        // `missing` is created with the first file. Until then, no path through it finds the input.
        let mut own = sidecars(&out.join("missing/.."), &["car"]);
        own.protect_inputs(&[(input.join("a_0.png"), "a_0.png".into())], false).unwrap();
        let car = own.image_files(Path::new("a"), (9, 9), &[found(0, [0., 0., 5., 5.])], None);
        assert_eq!(own.prepare(&car).unwrap_err().code, "io_error");

        // Copies of a source folder that has a `crops` folder itself would share the output folder.
        for rel in ["crops/a.png", "Crops/x/a.png"] {
            let e = own.protect_inputs(&[(dir.join("in").join(rel), rel.into())], false).unwrap_err();
            assert_eq!(e.code, "usage", "{rel}");
        }
        own.protect_inputs(&[(dir.join("crops.png"), "crops.png".into())], false).unwrap();
    }

    #[test]
    fn crops_never_go_to_a_folder_with_maps_or_masks_of_inputs() {
        let dir = TestDir::new("predict-crop-masks");
        // Box 0 of `a.jpg` has the name of the mask of the second image.
        let images = ["a.jpg", "crops/car/a_0.jpg"].map(|n| {
            let path = dir.join("images/val").join(n);
            std::fs::create_dir_all(parent_dir(&path)).unwrap();
            std::fs::write(&path, b"input").unwrap();
            let name = path.file_name().unwrap().into();
            (path, name)
        });
        for folder in ["depths", "masks"] {
            let save = dir.join(folder).join("val");
            let prepared = |class| {
                let mut own = sidecars(&save, &["car", "bus"]);
                own.protect_inputs(&images, false).unwrap();
                let files = own.image_files(Path::new("a"), (9, 9), &[found(class, [0., 0., 5., 5.])], None);
                own.prepare(&files)
            };
            prepared(0).unwrap();
            std::fs::write(save.join("crops/car/a_0.png"), b"made by hand").unwrap();
            let e = prepared(0).unwrap_err();
            assert!(e.code == "io_error" && e.message.contains("depth maps or masks"), "{}", e.message);
            prepared(1).unwrap();
        }
    }
}
