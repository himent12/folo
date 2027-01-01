//! COCO instances JSON.

mod parse;
mod pieces;

use super::{
    Candidate, Format, IssueKind, LabelSource, LoadReport, LoadedDataset, OpenOptions, Split, files_with_ext,
};
use crate::error::{DataError, Result};
use crate::world::{bail_fmt, guard_io};
use parse::{IdKey, ParsedBbox, ParsedImage, ParsedScore, Sections, whole_number_value};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};

/// Ordinary words that contain `val` or `test` and name no split.
const NOT_A_SPLIT: &str = "approval arrival arrivals carnival carnivals contest contests fastest festival \
    festivals greatest interval intervals latest medieval protest protests removal retrieval rival rivals \
    survival valley valleys value values valve valves";

/// Guesses the split from a JSON file name, then its folder's.
pub(crate) fn guess_split(path: &Path) -> Split {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let parent = path.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()).unwrap_or("");
    split_in_name(stem).or_else(|| split_in_name(parent)).unwrap_or(Split::Train)
}

fn split_in_name(name: &str) -> Option<Split> {
    let name = name.to_ascii_lowercase();
    let words = name
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !NOT_A_SPLIT.split_ascii_whitespace().any(|x| x == *w));
    [(Split::Train, "train"), (Split::Val, "val"), (Split::Test, "test")]
        .into_iter()
        .find_map(|(split, part)| words.clone().any(|w| w.contains(part)).then_some(split))
}

/// COCO annotation files under `dir`.
pub(crate) fn find_jsons(dir: &Path) -> Vec<(Split, PathBuf)> {
    let ann = files_with_ext(&dir.join("annotations"), &["json"]);
    let instances: Vec<PathBuf> = ann
        .iter()
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("instances")))
        .cloned()
        .collect();
    let mut files = if instances.is_empty() {
        ann.into_iter()
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                !n.starts_with("captions") && !n.starts_with("person_keypoints")
            })
            .collect()
    } else {
        instances
    };
    for d in std::iter::once(dir.to_path_buf()).chain(["train", "val", "valid", "test"].map(|s| dir.join(s)))
    {
        files.extend(files_with_ext(&d, &["json"]).into_iter().filter(|p| looks_like_coco(p)));
    }
    files.into_iter().map(|p| (guess_split(&p), p)).collect()
}

fn looks_like_coco(p: &Path) -> bool {
    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    if name.contains("coco") || name.starts_with("instances") || name.contains("annotations") {
        return true;
    }
    let Ok(f) = crate::guard::check(p).and_then(|_| std::fs::File::open(p)) else { return false };
    let mut head = Vec::new();
    f.take(1 << 20).read_to_end(&mut head).is_ok() && {
        let s = String::from_utf8_lossy(&head);
        s.contains("\"images\"") && (s.contains("\"annotations\"") || s.contains("\"categories\""))
    }
}

const NO_CATEGORY: u64 = u64::MAX;
type ImageRow = (IdKey, String, Option<(u32, u32)>);

struct Parsed {
    split: Split,
    path: PathBuf,
    images: Vec<ImageRow>,
    anns: Vec<(IdKey, u64, ParsedBbox, Option<f32>)>,
    has_scores: bool,
}

pub(crate) fn open_jsons(
    root: &Path,
    jsons: Vec<(Split, PathBuf)>,
    opts: &OpenOptions,
    wanted: &[Split],
) -> Result<LoadedDataset> {
    let settings = super::cache::Settings::current();
    let ann = super::cache::coco::load_or_read(&settings, &jsons, wanted, || {
        read_annotations(root, &jsons, wanted)
    })?;
    let Annotations { issues, skipped_image_rows, classes, other_files, splits } = ann;
    let mut report = LoadReport::from_issues(issues, skipped_image_rows);
    let mut deps: std::collections::BTreeSet<PathBuf> =
        std::iter::once(root.to_path_buf()).chain(other_files).collect();
    let mut by_split: BTreeMap<Split, Vec<Candidate>> = BTreeMap::new();
    for p in splits {
        deps.insert(p.path.clone());
        let files: Vec<&str> = p.files.iter().map(String::as_str).collect();
        let base = image_base(root, &p.path, p.split, &files);
        let list = by_split.entry(p.split).or_default();
        list.reserve(p.images.len());
        for im in p.images {
            let image = base.join(&p.files[im.row]);
            let parent = crate::paths::parent_dir(&image);
            if !deps.contains(parent) {
                deps.insert(parent.to_path_buf());
            }
            let broken =
                im.broken.map(|msg| (p.path.clone(), format!("{}: {msg}", crate::paths::shown(&image))));
            list.push(Candidate {
                image,
                labels: LabelSource::PixelBoxes {
                    boxes: im.boxes,
                    weights: im.weights,
                    declared: im.declared,
                    broken,
                    label: None,
                    source_kind: "JSON",
                },
            });
        }
    }
    let mut built: BTreeMap<Split, Vec<super::ImageEntry>> = BTreeMap::new();
    for (split, cands) in by_split {
        built.entry(split).or_default().extend(super::build_entries(
            cands,
            Some(classes.len()),
            opts,
            None,
            &mut report,
        )?);
    }
    Ok(LoadedDataset::from_split_map(
        Format::Coco,
        root.to_path_buf(),
        classes,
        built,
        report,
        deps.into_iter().collect(),
    ))
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Annotations {
    pub issues: Vec<super::Issue>,
    pub skipped_image_rows: usize,
    pub classes: Vec<String>,
    pub other_files: Vec<PathBuf>,
    pub splits: Vec<SplitAnnotations>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SplitAnnotations {
    pub split: Split,
    pub path: PathBuf,
    pub files: Vec<String>,
    pub images: Vec<ImageAnnotations>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ImageAnnotations {
    pub row: usize,
    pub declared: Option<(u32, u32)>,
    pub boxes: Vec<(u32, [f32; 4])>,
    pub weights: Option<Vec<f32>>,
    pub broken: Option<String>,
}

pub(crate) fn read_annotations(
    root: &Path,
    jsons: &[(Split, PathBuf)],
    wanted: &[Split],
) -> Result<Annotations> {
    let (mut report, mut skipped_image_rows) = (LoadReport::default(), 0usize);
    let log = super::file_log::current();
    let mut categories: BTreeMap<u64, String> = BTreeMap::new();
    let (mut parsed, mut other_files) = (Vec::with_capacity(jsons.len()), Vec::new());
    for (split, path) in jsons {
        let (split, path) = (*split, path.clone());
        let bytes = crate::error::read_guarded(&path)?;
        let sections = match if wanted.contains(&split) {
            Sections::parse(&bytes)
        } else {
            Sections::parse_categories(&bytes)
        } {
            Ok(s) => s,
            Err(e) => {
                report.push(IssueKind::BrokenLabel, &path, format!("invalid JSON: {e}"));
                continue;
            }
        };
        drop(bytes);
        let Some(raw_images) = sections.images else {
            report.push(IssueKind::BrokenLabel, &path, "no `images` array: not a COCO file");
            continue;
        };
        for c in sections.categories.as_ref().and_then(Value::as_array).into_iter().flatten() {
            let (Some(id), Some(name)) =
                (c.get("id").and_then(whole_number_value), c.get("name").and_then(Value::as_str))
            else {
                report.push(IssueKind::BrokenLabel, &path, format!("bad category {c}"));
                continue;
            };
            if let Some(prev) = categories.insert(id, name.to_string())
                && prev != name
            {
                report.push(
                    IssueKind::Other,
                    &path,
                    format!("category {id} is named both {prev:?} and {name:?}"),
                );
            }
        }
        if !wanted.contains(&split) {
            other_files.push(path);
            continue;
        }
        let mut imgs = Vec::with_capacity(raw_images.len());
        for (row, im) in raw_images.into_iter().enumerate() {
            match im {
                ParsedImage::Valid { id, file_name, declared } => imgs.push((id, file_name, declared)),
                ParsedImage::Bad(msg) => {
                    skipped_image_rows += 1;
                    if let Some(log) = &log {
                        log.leave_out(
                            format!("entry {} of `images`", row + 1),
                            &path,
                            IssueKind::BrokenLabel,
                        );
                    }
                    report.push(
                        IssueKind::BrokenLabel,
                        &path,
                        format!("image entry without id or file_name: {msg}"),
                    );
                }
            }
        }
        let (mut anns, mut has_scores) =
            (Vec::with_capacity(sections.annotations.iter().map(Vec::len).sum()), false);
        for a in sections.annotations.into_iter().flatten() {
            let score = match a.score {
                ParsedScore::Missing => None,
                ParsedScore::Valid(v) => Some(super::soft_scores::validate_score(v, || {
                    format!("{} annotation score", crate::paths::shown(&path))
                })?),
                ParsedScore::Invalid(desc) => bail_fmt!(
                    "{}: annotation `score` must be a finite number in (0.0, 1.0], got {desc}",
                    crate::paths::shown(&path)
                ),
            };
            if a.iscrowd {
                continue;
            }
            let Some(img) = a.image_id else {
                report.push(
                    IssueKind::BrokenLabel,
                    &path,
                    format!("annotation without image_id: {}", a.text),
                );
                continue;
            };
            has_scores |= score.is_some();
            anns.push((img, a.category_id.unwrap_or(NO_CATEGORY), a.bbox, score));
        }
        parsed.push(Parsed { split, path, images: imgs, anns, has_scores });
    }
    if parsed.is_empty() && other_files.is_empty() {
        bail_fmt!("no readable COCO annotation file in {}", crate::paths::shown(root));
    }
    let remap: HashMap<u64, u32> = categories.keys().enumerate().map(|(i, &id)| (id, i as u32)).collect();
    let classes: Vec<String> = categories.into_values().collect();

    let mut splits = Vec::with_capacity(parsed.len());
    for p in parsed {
        let mut first_row: HashMap<&IdKey, usize> = HashMap::with_capacity(p.images.len());
        let dup_of: Vec<Option<usize>> = p
            .images
            .iter()
            .enumerate()
            .map(|(row, (id, _, _))| match first_row.entry(id) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(row);
                    None
                }
                std::collections::hash_map::Entry::Occupied(e) => Some(*e.get()),
            })
            .collect();
        type PerImageAcc = (Vec<(u32, [f32; 4])>, Vec<f32>, Option<String>);
        let mut per_image: Vec<PerImageAcc> = vec![(Vec::new(), Vec::new(), None); p.images.len()];
        for (img, cat, bbox, score) in &p.anns {
            let Some(&slot) = first_row.get(img) else {
                report.push(IssueKind::Other, &p.path, format!("annotation for unknown image id {img}"));
                continue;
            };
            let entry = &mut per_image[slot];
            let Some(&class) = remap.get(cat) else {
                entry.2.get_or_insert_with(|| match *cat {
                    NO_CATEGORY => "category_id is missing or not a whole number".into(),
                    cat => format!("unknown category id {cat}"),
                });
                continue;
            };
            match bbox {
                ParsedBbox::Valid([x, y, w, h])
                    if [*x, *y, x + w, y + h].iter().all(|v| v.is_finite() && v.abs() < 1e9)
                        && *w >= 0.0
                        && *h >= 0.0 =>
                {
                    entry.0.push((class, [*x as f32, *y as f32, (x + w) as f32, (y + h) as f32]));
                    if p.has_scores {
                        entry.1.push(score.unwrap_or(1.0));
                    }
                }
                ParsedBbox::Valid([x, y, w, h]) => {
                    let why = if *w < 0.0 || *h < 0.0 {
                        "width and height must be non-negative"
                    } else {
                        "coordinates out of range"
                    };
                    entry.2.get_or_insert_with(|| format!("bad bbox [{x},{y},{w},{h}]: {why}"));
                }
                ParsedBbox::Missing => {
                    entry.2.get_or_insert_with(|| "bad bbox null".into());
                }
                ParsedBbox::Invalid(v) => {
                    entry.2.get_or_insert_with(|| format!("bad bbox {v}"));
                }
            }
        }
        let mut images = Vec::with_capacity(first_row.len());
        for (row, (id, file, declared)) in p.images.iter().enumerate() {
            if let Some(kept_row) = dup_of[row] {
                if let Some(log) = &log {
                    log.leave_out(file, &p.path, IssueKind::Other);
                }
                report.push(
                    IssueKind::Other,
                    &p.path,
                    format!(
                        "image id {id} is used by both {} and {file}; {file} is left out",
                        p.images[kept_row].1
                    ),
                );
                continue;
            }
            let (boxes, weights, broken) = std::mem::take(&mut per_image[row]);
            images.push(ImageAnnotations {
                row,
                declared: *declared,
                boxes,
                weights: p.has_scores.then_some(weights),
                broken,
            });
        }
        drop(first_row);
        splits.push(SplitAnnotations {
            split: p.split,
            path: p.path,
            files: p.images.into_iter().map(|(_, f, _)| f).collect(),
            images,
        });
    }
    Ok(Annotations { issues: report.issues, skipped_image_rows, classes, other_files, splits })
}

fn image_base(root: &Path, json: &Path, split: Split, files: &[&str]) -> PathBuf {
    let json_dir = json.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(root).to_path_buf();
    let stem = json.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let tag = stem.strip_prefix("instances_").unwrap_or(stem);
    let mut cands = vec![
        json_dir.clone(),
        root.join("images").join(tag),
        root.join(tag),
        root.join("images").join(split.as_str()),
        root.join(split.as_str()),
    ];
    if split == Split::Val {
        cands.extend([root.join("images").join("valid"), root.join("valid")]);
    }
    cands.extend([root.join("images"), root.to_path_buf()]);
    let n = files.len();
    let mut idx: Vec<usize> = (0..n.min(8)).collect();
    if n > 1 {
        idx.extend((0..32).map(|k| k * (n - 1) / 31));
    }
    idx.sort_unstable();
    idx.dedup();
    let probe: Vec<&str> = idx.iter().map(|&i| files[i]).collect();
    cands
        .iter()
        .enumerate()
        .map(|(pos, c)| (pos, c, probe.iter().filter(|f| c.join(f).is_file()).count()))
        .filter(|&(_, _, hits)| hits > 0)
        .max_by_key(|&(pos, _, hits)| (hits, std::cmp::Reverse(pos)))
        .map(|(_, c, _)| c.clone())
        .unwrap_or(json_dir)
}

crate::data_structs! {
    /// One COCO annotation as pycocotools' `COCOeval` uses it.
    @plain Clone, Debug, PartialEq CocoAnnotation {
        pub category_id: u64 => "`category_id` as in the file.",
        pub bbox: [f64; 4] => "Pixel `[x, y, w, h]`.",
        pub area: f64 => "`area` (or box area when absent).",
        pub iscrowd: bool => "`iscrowd: 1`.",
    }
    /// One COCO image with its annotations.
    @plain Clone, Debug, PartialEq CocoImage {
        pub id: u64 => "`id`.",
        pub file_name: String => "`file_name` as in the file.",
        pub path: Option<PathBuf> => "Resolved image file path (`Some` from [`open_coco_ground_truth`]).",
        pub annotations: Vec<CocoAnnotation> => "Every annotation of the image, crowd regions included, in file order.",
    }
    /// Ground truth of one COCO instances file for exact COCO evaluation.
    @plain Clone, Debug, PartialEq CocoGroundTruth {
        pub path: PathBuf => "The file.",
        pub images: Vec<CocoImage> => "Images in file order.",
        pub categories: Vec<(u64, String)> => "`(id, name)` sorted by id.",
    }
}

mod gt {
    use serde::Deserialize;
    #[derive(Deserialize)]
    pub struct File {
        pub images: Vec<Image>,
        #[serde(default)]
        pub annotations: Vec<Ann>,
        #[serde(default)]
        pub categories: Vec<Cat>,
    }
    #[derive(Deserialize)]
    pub struct Image {
        pub id: u64,
        pub file_name: String,
    }
    #[derive(Deserialize)]
    pub struct Ann {
        pub image_id: u64,
        pub category_id: u64,
        pub bbox: [f64; 4],
        pub area: Option<f64>,
        #[serde(default)]
        pub iscrowd: super::parse::IsCrowd,
    }
    #[derive(Deserialize)]
    pub struct Cat {
        pub id: u64,
        pub name: String,
    }
}

/// Parses the file from memory, which is much faster, unless it is large next to the `free` memory or does not fit
/// there. The text is dropped before this returns.
fn parse_ground_truth(mut file: std::fs::File, free: impl Fn() -> u64) -> serde_json::Result<gt::File> {
    const SMALL: u64 = 16 << 20;
    let in_memory = |file: &mut std::fs::File| {
        let len = file.metadata().ok().filter(std::fs::Metadata::is_file)?.len();
        // An allocation seldom fails where the system promises more memory than it has, so ask first.
        if len > SMALL && len > free() / 4 {
            return None;
        }
        crate::read::read_open(file).ok()
    };
    if let Some(bytes) = in_memory(&mut file) {
        let parse = |text| pieces::ground_truth(text).or_else(|| serde_json::from_str(text).ok());
        // Reading from a stream counts the columns in its messages a little differently.
        return std::str::from_utf8(&bytes)
            .ok()
            .and_then(parse)
            .map_or_else(|| serde_json::from_reader(&bytes[..]), Ok);
    }
    // A pipe cannot go back, but was not read either.
    let _ = file.rewind();
    serde_json::from_reader(std::io::BufReader::with_capacity(1 << 20, file))
}

/// Reads a COCO instances file strictly, keeping crowd regions and areas.
pub fn read_coco_ground_truth(path: impl AsRef<Path>) -> Result<CocoGroundTruth> {
    let path = path.as_ref();
    guard_io(path)?;
    let file = std::fs::File::open(path).map_err(|e| DataError::io(path, e))?;
    let f = parse_ground_truth(file, crate::ram_cache::available_memory)
        .map_err(|e| DataError::Format(format!("{}: not a COCO instances file: {e}", path.display())))?;
    let (mut index, mut images) =
        (HashMap::with_capacity(f.images.len()), Vec::with_capacity(f.images.len()));
    for im in f.images {
        if index.insert(im.id, images.len()).is_some() {
            bail_fmt!("{}: duplicate image id {}", path.display(), im.id);
        }
        images.push(CocoImage { id: im.id, file_name: im.file_name, path: None, annotations: Vec::new() });
    }
    for a in f.annotations {
        let Some(&i) = index.get(&a.image_id) else {
            bail_fmt!("{}: annotation for unknown image id {}", path.display(), a.image_id);
        };
        images[i].annotations.push(CocoAnnotation {
            category_id: a.category_id,
            bbox: a.bbox,
            area: a.area.unwrap_or(a.bbox[2] * a.bbox[3]),
            iscrowd: a.iscrowd.0,
        });
    }
    let categories =
        f.categories.into_iter().map(|c| (c.id, c.name)).collect::<BTreeMap<_, _>>().into_iter().collect();
    Ok(CocoGroundTruth { path: path.to_path_buf(), images, categories })
}

/// Ground truth of the one annotation file of `split` in the COCO dataset at `path`, with resolved image paths.
pub fn open_coco_ground_truth(path: impl AsRef<Path>, split: Split) -> Result<CocoGroundTruth> {
    let path = path.as_ref();
    let super::Source::Coco { root, jsons } = detect_coco(path)? else {
        bail_fmt!("{} is not a COCO dataset", crate::paths::shown(path));
    };
    let mut of_split = jsons.into_iter().filter(|(s, _)| *s == split).map(|(_, p)| p);
    let (Some(json), None) = (of_split.next(), of_split.next()) else {
        bail_fmt!(
            "{}: expected exactly one COCO annotation file for the {} split",
            crate::paths::shown(path),
            split.as_str()
        );
    };
    let mut gt = read_coco_ground_truth(&json)?;
    let files: Vec<&str> = gt.images.iter().map(|im| im.file_name.as_str()).collect();
    let base = image_base(&root, &json, split, &files);
    gt.images.iter_mut().for_each(|im| im.path = Some(base.join(&im.file_name)));
    Ok(gt)
}

/// The COCO annotation files of the dataset at `path` with the split each one feeds.
pub fn coco_annotation_files(path: impl AsRef<Path>) -> Result<Vec<(Split, PathBuf)>> {
    match detect_coco(path.as_ref())? {
        super::Source::Coco { jsons, .. } => Ok(jsons),
        _ => bail_fmt!("{} is not a COCO dataset", crate::paths::shown(path.as_ref())),
    }
}

fn detect_coco(path: &Path) -> Result<super::Source> {
    super::detect(path, Format::Coco).map_err(|e| match &e {
        DataError::Format(_) if super::detect(path, Format::Yolo).is_ok() => {
            DataError::Format(format!("{} is a YOLO dataset, not a COCO one", crate::paths::shown(path)))
        }
        DataError::Format(_) if super::detect(path, Format::Voc).is_ok() => DataError::Format(format!(
            "{} is a Pascal VOC dataset, not a COCO one",
            crate::paths::shown(path)
        )),
        _ => e,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ground_truth_is_the_same_from_memory_and_from_a_stream() {
        let dir = folo_test_support::TestDir::new("coco-gt-memory");
        let path = dir.join("gt.json");
        let anns = |n: usize| {
            let ann = |i| format!(r#"{{"image_id":{},"category_id":1,"bbox":[0,1,2,{i}]}}"#, i % 9);
            (0..n).map(ann).collect::<Vec<_>>().join(",\n")
        };
        let large = anns(400_000);
        for (text, len) in [
            (format!(r#"{{"images":[],"annotations":[{large}]}}"#), Some(400_000)),
            (format!(r#"{{"images":[],"annotations":[{}]}}"#, anns(3)), Some(3)),
            (format!(r#"{{"images":[],"annotations":[{large}],}}"#), None),
            (format!(r#"{{"images":[],"annotations":[{},{{}}]}}"#, anns(3)), None),
        ] {
            std::fs::write(&path, &text).unwrap();
            let want = serde_json::from_reader::<_, gt::File>(text.as_bytes());
            for free in [0, u64::MAX] {
                let got = parse_ground_truth(std::fs::File::open(&path).unwrap(), || free);
                match (got, &want) {
                    (Ok(got), Ok(want)) => {
                        let boxes = |f: &gt::File| {
                            f.annotations.iter().map(|a| (a.image_id, a.bbox)).collect::<Vec<_>>()
                        };
                        assert!(boxes(&got) == boxes(want) && Some(got.annotations.len()) == len);
                    }
                    (Err(got), Err(want)) => assert!(len.is_none() && got.to_string() == want.to_string()),
                    _ => panic!("{len:?} with {free} bytes free"),
                }
            }
        }
    }

    #[test]
    fn streaming_parse_matches_value_parse_and_id_keys() {
        let cases = [
            r#"{"images":[{"id":1,"file_name":"a.jpg","width":640,"height":480,"coco_url":"http://x"}],"annotations":[{"id":1,"image_id":1,"category_id":2,"bbox":[0,0,10,10],"segmentation":[[0,0,1,1]],"iscrowd":0}],"categories":[{"id":2,"name":"x"}]}"#,
            r#"{"images":[[1,"a.jpg"], 9, null, {"id":"1","file_name":"b.jpg"}],"annotations":[[1,1,[0,0,10,10],0], 7, "s", null, {"image_id":3,"bbox":[1,2,3]}, {"image_id":4,"bbox":[1,2,3,4,5]}, {"image_id":5,"bbox":[1,"x",3,4]}]}"#,
            r#"{"images":[{"id":1,"id":2.0,"file_name":"a.jpg","width":10,"height":20}],"annotations":[{"image_id":1,"image_id":2,"bbox":null,"iscrowd":1,"iscrowd":0}]}"#,
            r#"{"images":[],"annotations":{"image_id":1}}"#,
            r#"{"categories":[]}"#,
            r#"{"images":[1],"images":[],"annotations":[{"image_id":5}],"annotations":[{"image_id":6}]}"#,
            r#"[[{"id":1,"file_name":"a.jpg"}], [], [{"image_id":1}]]"#,
            r#"  [1, 2, 3]"#,
            r#"{"images":[], "annotations":[ {"image_id": "s1", "iscrowd": 1}, {"image_id": "01", "iscrowd": 1.0}, {"image_id": "-0", "iscrowd": true}, {"category_id": 4.5, "bbox": {"x": 1}} ]}"#,
            r#"{"images":[{"\u0069d":18446744073709551615,"file_name":"big.jpg"}],"annotations":[{"\u0069mage_id":18446744073709551615,"category_id":0,"bbox":[1,2,3,4]}]}"#,
        ];
        type ImgKey<'a> = (&'a IdKey, &'a str, Option<(u32, u32)>);
        fn img_key(im: &ParsedImage) -> Option<ImgKey<'_>> {
            match im {
                ParsedImage::Valid { id, file_name, declared } => Some((id, file_name.as_str(), *declared)),
                ParsedImage::Bad(_) => None,
            }
        }
        for c in cases {
            let (a, b) = (
                Sections::parse(c.as_bytes()).unwrap(),
                Sections::parse_value(serde_json::from_str(c).unwrap()).unwrap(),
            );
            let (a_anns, b_anns) = (
                a.annotations.iter().flatten().collect::<Vec<_>>(),
                b.annotations.iter().flatten().collect::<Vec<_>>(),
            );
            assert_eq!(
                a.images.as_ref().map(|v| v.iter().map(img_key).collect::<Vec<_>>()),
                b.images.as_ref().map(|v| v.iter().map(img_key).collect::<Vec<_>>()),
                "{c}"
            );
            assert_eq!((a.categories, a_anns.len()), (b.categories.clone(), b_anns.len()), "{c}");
            for (x, y) in a_anns.iter().zip(&b_anns) {
                assert_eq!(
                    (&x.image_id, x.category_id, &x.bbox, x.iscrowd, &x.score),
                    (&y.image_id, y.category_id, &y.bbox, y.iscrowd, &y.score),
                    "{c}"
                );
            }
            let ca = Sections::parse_categories(c.as_bytes()).unwrap();
            assert_eq!(
                (ca.images.is_some(), ca.categories, ca.annotations.iter().flatten().count() == 0),
                (b.images.is_some(), b.categories, true)
            );
        }
        assert!(
            Sections::parse(br#"{"images": ["#).is_err()
                && Sections::parse(br#"{"images": []} trailing"#).is_err()
        );
        assert_eq!(
            (IdKey::from_str_id("1"), IdKey::from_f64(1.0), IdKey::from_f64(-0.0), IdKey::from_str_id("0")),
            (IdKey::Int(1), IdKey::Int(1), IdKey::Int(0), IdKey::Int(0))
        );
        assert!(IdKey::from_str_id("01") != IdKey::Int(1) && IdKey::from_str_id("-0") != IdKey::Int(0));
        assert_eq!(IdKey::from_str_id(&u64::MAX.to_string()), IdKey::from_u64(u64::MAX));
    }

    #[test]
    fn tolerant_parse_overflow_utf8_iscrowd_and_markers() {
        let json = br#"{"images":[{"id":1,"file_name":"a.jpg","width":100,"height":100},{"id":2,"file_name":"b.jpg","width":100,"height":100}],"annotations":[{"id":1,"image_id":1,"category_id":0,"bbox":[0,0,1e400,2]},{"id":2,"image_id":2,"category_id":0,"bbox":[1,2,10,10]}],"categories":[{"id":0,"name":"c"}]}"#;
        let parsed = Sections::parse(json).unwrap();
        let anns = &parsed.annotations[0];
        assert_eq!((parsed.images.unwrap().len(), anns.len()), (2, 2));
        assert!(anns[0].image_id.is_none() && !anns[0].text.is_empty());
        assert_eq!(
            (&anns[1].image_id, &anns[1].bbox),
            (&Some(IdKey::Int(2)), &ParsedBbox::Valid([1.0, 2.0, 10.0, 10.0]))
        );

        let mut bad_utf8 = br#"{"images":[{"id":1,"file_name":"a.jpg"}],"annotations":[{"id":1,"image_id":1,"category_id":0,"bbox":[1,2,3,4],"segmentation":""#.to_vec();
        bad_utf8.extend_from_slice(&[0xFF, b'"', b'}', b']', b'}']);
        assert!(Sections::parse(&bad_utf8).is_err() && Sections::parse_categories(&bad_utf8).is_err());

        let dir = folo_test_support::TestDir::new("coco-gt-parity");
        let path = dir.join("instances_val.json");
        std::fs::write(&path, r#"{"images":[{"id":1,"file_name":"a.png","width":20,"height":20}],"annotations":[{"image_id":1,"category_id":5,"bbox":[0,0,5,5],"iscrowd":false},{"image_id":1,"category_id":5,"bbox":[1,0,5,5],"iscrowd":true},{"image_id":1,"category_id":5,"bbox":[2,0,5,5],"iscrowd":0},{"image_id":1,"category_id":5,"bbox":[3,0,5,5],"iscrowd":1},{"image_id":1,"category_id":5,"bbox":[4,0,5,5],"iscrowd":0.0},{"image_id":1,"category_id":5,"bbox":[5,0,5,5],"iscrowd":1.0},{"image_id":1,"category_id":5,"bbox":[6,0,5,5],"iscrowd":null},{"image_id":1,"category_id":5,"bbox":[7,0,5,5]}],"categories":[{"id":5,"name":"old_five"},{"id":2,"name":"two"},{"id":5,"name":"new_five"}]}"#).unwrap();
        let gt = read_coco_ground_truth(&path).unwrap();
        assert_eq!(
            gt.images[0].annotations.iter().map(|a| a.iscrowd).collect::<Vec<_>>(),
            [false, true, false, true, false, true, false, false]
        );
        assert_eq!(gt.categories, vec![(2, "two".into()), (5, "new_five".into())]);
        let ann = read_annotations(dir.path(), &[(Split::Val, path)], &[Split::Val]).unwrap();
        assert_eq!(
            (ann.classes, ann.splits[0].images[0].boxes.len()),
            (vec!["two".into(), "new_five".into()], 5)
        );

        let train_json = br#"{"images":[{"id":1,"file_name":"a.png","width":20,"height":20,"extra":1e400}],"annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,1e400,5]}],"categories":[{"id":1,"name":"zebra"},{"id":7,"name":"dog"}]}"#;
        let (full, cats) =
            (Sections::parse(train_json).unwrap(), Sections::parse_categories(train_json).unwrap());
        assert_eq!((cats.images.is_some(), cats.categories), (full.images.is_some(), full.categories));
        assert!(
            cats.images.as_ref().is_some_and(Vec::is_empty) && cats.annotations.iter().all(Vec::is_empty)
        );
        let (tp, vp) = (dir.join("instances_train.json"), dir.join("instances_val2.json"));
        std::fs::write(&tp, train_json).unwrap();
        std::fs::write(&vp, br#"{"images":[{"id":2,"file_name":"b.png","width":20,"height":20}],"annotations":[{"id":2,"image_id":2,"category_id":7,"bbox":[1,1,5,5]}],"categories":[{"id":7,"name":"dog"}]}"#).unwrap();
        let jsons = vec![(Split::Train, tp), (Split::Val, vp)];
        let (both, only_val) = (
            read_annotations(dir.path(), &jsons, &[Split::Train, Split::Val]).unwrap(),
            read_annotations(dir.path(), &jsons, &[Split::Val]).unwrap(),
        );
        assert_eq!(
            (only_val.classes.clone(), only_val.splits[0].images[0].boxes[0].0, only_val.classes),
            (vec!["zebra".into(), "dog".into()], 1, both.classes)
        );

        for (i, marker) in
            [r#"{"$serde_json::private::Number": "1"}"#, r#"{"$serde_json::private::RawValue": "1"}"#]
                .into_iter()
                .enumerate()
        {
            let j = format!(
                r#"{{"images":[{{"id":1,"file_name":"a.png","width":20,"height":20}}],"annotations":[{{"id":1,"image_id":1,"category_id":1,"bbox":[{marker},2,10,10]}}],"categories":[{{"id":1,"name":"cat"}}]}}"#
            );
            assert!(matches!(
                Sections::parse(j.as_bytes()).unwrap().annotations[0][0].bbox,
                ParsedBbox::Invalid(_)
            ));
            let mp = dir.join(format!("marker_{i}.json"));
            std::fs::write(&mp, &j).unwrap();
            let img = &read_annotations(dir.path(), &[(Split::Val, mp)], &[Split::Val]).unwrap().splits[0]
                .images[0];
            assert!(
                img.boxes.is_empty() && img.broken.as_deref().is_some_and(|m| m.starts_with("bad bbox "))
            );
        }
    }
}
