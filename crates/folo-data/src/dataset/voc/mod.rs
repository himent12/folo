//! Pascal VOC XML detection datasets (`Annotations/*.xml`, `JPEGImages/` or colocated images, optional
//! `ImageSets/Main/{train,val,trainval,test}.txt`).

mod resolve;
pub(crate) mod xml;

pub(crate) use resolve::looks_like_voc_dir;

use super::{
    Candidate, Format, IssueKind, LabelSource, LoadedDataset, OpenOptions, Split, build_entries,
    guarded_is_file, read_classes_file,
};
use crate::error::{DataError, Result};
use rayon::prelude::*;
use resolve::{VocItem, VocScan, existing_split_image_dirs, resolve_stem_image, resolve_voc_image, scan_voc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::{Display, Write as _};
use std::path::{Path, PathBuf};

/// Pixel coordinate convention for Pascal VOC `<bndbox>` elements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocCoordMode {
    /// Classic Pascal VOC 1-based inclusive pixel coordinates (`[1..=width]`).
    #[default]
    OneBased,
    /// Zero-based continuous pixel edges (`[0..width]`).
    ZeroBased,
}

/// Converts raw VOC `<bndbox>` corners `[xmin, ymin, xmax, ymax]` to 0-based continuous pixel edges.
pub(crate) fn voc_box_to_xyxy([xmin, ymin, xmax, ymax]: [f32; 4], mode: VocCoordMode) -> [f32; 4] {
    match mode {
        VocCoordMode::OneBased => [(xmin - 1.0).max(0.0), (ymin - 1.0).max(0.0), xmax, ymax],
        VocCoordMode::ZeroBased => [xmin, ymin, xmax, ymax],
    }
}

/// Options for [`open_voc_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VocOptions {
    /// Whether `<difficult>1</difficult>` objects are kept (`true` by default).
    pub include_difficult: bool,
    /// Read every image header while opening so corrupt files are skipped up front and sizes are verified.
    pub verify_images: bool,
    /// Coordinate convention for `<bndbox>` elements (default [`VocCoordMode::OneBased`]).
    pub coord_mode: VocCoordMode,
}

impl Default for VocOptions {
    fn default() -> Self {
        Self { include_difficult: true, verify_images: true, coord_mode: VocCoordMode::OneBased }
    }
}

/// One `<object>` parsed from a Pascal VOC XML annotation file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VocObject {
    /// Decoded class name from `<name>`.
    pub name: String,
    /// Raw pixel corners `[xmin, ymin, xmax, ymax]` as written in `<bndbox>`.
    pub bbox: [f32; 4],
    /// Whether `<difficult>` was truthy (`1`, `true`, `yes`).
    pub difficult: bool,
}

/// A parsed Pascal VOC `<annotation>` XML document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VocAnnotation {
    /// Optional `<filename>` text (trimmed, XML entities decoded).
    pub filename: Option<String>,
    /// Optional `<folder>` text (trimmed, XML entities decoded).
    pub folder: Option<String>,
    /// Optional declared `(width, height)` from `<size>`, when both are > 0.
    pub size: Option<(u32, u32)>,
    /// Parsed `<object>` entries, in document order.
    pub objects: Vec<VocObject>,
}

/// Parses one Pascal VOC XML document into a [`VocAnnotation`].
pub fn parse_voc_xml(text: &str) -> std::result::Result<VocAnnotation, String> {
    let root = xml::parse_document(text)?;
    if root.name != "annotation" {
        return Err(format!("expected root element <annotation>, got <{}>", root.name));
    }
    let filename = root.child_text("filename").filter(|s| !s.is_empty()).map(String::from);
    let folder = root.child_text("folder").filter(|s| !s.is_empty()).map(String::from);
    let size = parse_size(&root)?;
    let mut objects = Vec::new();
    for (idx, obj) in root.children_named("object").enumerate() {
        let n = idx + 1;
        let name = obj
            .child_text("name")
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("object #{n}: missing or empty <name>"))?
            .to_string();
        let difficult = match obj.child_text("difficult") {
            None | Some("") => false,
            Some(v) => match v.to_ascii_lowercase().as_str() {
                "0" | "false" | "no" => false,
                "1" | "true" | "yes" => true,
                _ => {
                    return Err(format!(
                        "object #{n} ({name}): invalid <difficult> value {v:?} (expected 0/1 or true/false)"
                    ));
                }
            },
        };
        let bnd = obj.child("bndbox").ok_or_else(|| format!("object #{n} ({name}): missing <bndbox>"))?;
        let [xmin, ymin, xmax, ymax] = [
            parse_coord(bnd, "xmin", n, &name)?,
            parse_coord(bnd, "ymin", n, &name)?,
            parse_coord(bnd, "xmax", n, &name)?,
            parse_coord(bnd, "ymax", n, &name)?,
        ];
        if xmax < xmin || ymax < ymin {
            return Err(format!(
                "object #{n} ({name}): invalid <bndbox> [{xmin}, {ymin}, {xmax}, {ymax}] (max < min)"
            ));
        }
        objects.push(VocObject {
            name,
            bbox: [xmin as f32, ymin as f32, xmax as f32, ymax as f32],
            difficult,
        });
    }
    Ok(VocAnnotation { filename, folder, size, objects })
}

fn parse_size(root: &xml::Element) -> std::result::Result<Option<(u32, u32)>, String> {
    let Some(size) = root.child("size") else { return Ok(None) };
    match (
        size.child_text("width").filter(|s| !s.is_empty()),
        size.child_text("height").filter(|s| !s.is_empty()),
    ) {
        (None, None) => Ok(None),
        (Some(w), Some(h)) => {
            let (w, h) = (parse_dim(w, "width")?, parse_dim(h, "height")?);
            Ok((w > 0 && h > 0).then_some((w, h)))
        }
        _ => Err("<size> must provide both <width> and <height>".into()),
    }
}

fn parse_dim(s: &str, field: &str) -> std::result::Result<u32, String> {
    if let Ok(v) = s.parse::<u32>() {
        return Ok(v);
    }
    if let Ok(f) = s.parse::<f64>()
        && f.is_finite()
        && f >= 0.0
        && f.fract() == 0.0
        && f <= u32::MAX as f64
    {
        return Ok(f as u32);
    }
    Err(format!("<size><{field}> {s:?} is not a non-negative integer"))
}

fn parse_coord(
    bnd: &xml::Element,
    field: &str,
    obj_idx: usize,
    name: &str,
) -> std::result::Result<f64, String> {
    let raw = bnd
        .child_text(field)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("object #{obj_idx} ({name}): missing <bndbox><{field}>"))?;
    let v = raw
        .parse::<f64>()
        .map_err(|_| format!("object #{obj_idx} ({name}): invalid <{field}> value {raw:?}"))?;
    if !v.is_finite() || v.abs() >= 1e9 {
        return Err(format!("object #{obj_idx} ({name}): <{field}> value {raw:?} is out of range"));
    }
    Ok(v)
}

/// Opens a Pascal VOC dataset with VOC-specific options.
pub fn open_voc_with(path: impl AsRef<Path>, opts: &VocOptions) -> Result<LoadedDataset> {
    let path = path.as_ref();
    let super::Source::Voc { root, single_xml } = super::detect(path, Format::Voc)? else {
        return Err(DataError::Format(format!("{} is not a Pascal VOC dataset", crate::paths::shown(path))));
    };
    let open_opts = OpenOptions { format: Format::Voc, verify_images: opts.verify_images };
    open_voc_inner(
        &root,
        single_xml.as_deref(),
        &open_opts,
        &Split::ALL,
        opts.include_difficult,
        opts.coord_mode,
    )
}

pub(crate) fn open_voc(
    root: &Path,
    single_xml: Option<&Path>,
    opts: &OpenOptions,
    wanted: &[Split],
) -> Result<LoadedDataset> {
    open_voc_inner(root, single_xml, opts, wanted, true, VocCoordMode::default())
}

enum ParsedItem {
    Valid { xml_path: PathBuf, ann: VocAnnotation },
    Broken { xml_path: PathBuf, message: String },
    StemOnly { exact_stem: PathBuf, stripped_stem: Option<PathBuf>, raw: String, split_file: PathBuf },
}

enum Resolved {
    Cand(Candidate, Vec<PathBuf>),
    Issue { kind: IssueKind, path: PathBuf, msg: String, skipped_label: bool, sources: Vec<PathBuf> },
}

fn voc_cand(
    image: PathBuf,
    boxes: Vec<(u32, [f32; 4])>,
    declared: Option<(u32, u32)>,
    broken: Option<(PathBuf, String)>,
    label: Option<PathBuf>,
    sources: Vec<PathBuf>,
) -> Resolved {
    Resolved::Cand(
        Candidate {
            image,
            labels: LabelSource::PixelBoxes {
                boxes,
                weights: None,
                declared,
                broken,
                label,
                source_kind: "XML",
            },
        },
        sources,
    )
}

fn open_voc_inner(
    root: &Path,
    single_xml: Option<&Path>,
    opts: &OpenOptions,
    wanted: &[Split],
    include_difficult: bool,
    coord_mode: VocCoordMode,
) -> Result<LoadedDataset> {
    let VocScan { root, splits, mut sources, mut report } = scan_voc(root, single_xml);

    let classes_txt = root.join("classes.txt");
    let mut classes = if classes_txt.is_file() {
        sources.insert(classes_txt.clone());
        read_classes_file(&classes_txt, &mut report, true).unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut class_set: HashSet<String> = classes.iter().cloned().collect();
    let mut discovered_names: BTreeSet<String> = BTreeSet::new();

    let mut parsed_splits: BTreeMap<Split, Vec<ParsedItem>> = BTreeMap::new();
    for (split, items) in splits {
        let is_wanted = wanted.contains(&split);
        let parsed_all: Vec<Option<ParsedItem>> = items
            .into_par_iter()
            .map(|item| match item {
                VocItem::Xml(xml_path) => match read_and_parse_xml(&xml_path) {
                    Ok(ann) => Some(ParsedItem::Valid { xml_path, ann }),
                    Err(message) => is_wanted.then_some(ParsedItem::Broken { xml_path, message }),
                },
                VocItem::StemOnly { exact_stem, stripped_stem, raw, split_file } => {
                    is_wanted.then_some(ParsedItem::StemOnly { exact_stem, stripped_stem, raw, split_file })
                }
            })
            .collect();

        let mut kept = Vec::with_capacity(if is_wanted { parsed_all.len() } else { 0 });
        for item in parsed_all.into_iter().flatten() {
            if let ParsedItem::Valid { ref ann, .. } = item {
                for obj in &ann.objects {
                    if !class_set.contains(&obj.name) {
                        discovered_names.insert(obj.name.clone());
                    }
                }
            }
            if is_wanted {
                kept.push(item);
            }
        }
        if is_wanted {
            parsed_splits.insert(split, kept);
        }
    }

    for name in discovered_names {
        if class_set.insert(name.clone()) {
            classes.push(name);
        }
    }
    let class_map: HashMap<&str, u32> =
        classes.iter().enumerate().map(|(i, n)| (n.as_str(), i as u32)).collect();

    let mut built: BTreeMap<Split, Vec<super::ImageEntry>> = BTreeMap::new();
    for (split, items) in parsed_splits {
        let split_dirs = existing_split_image_dirs(&root, split);
        let resolved: Vec<Resolved> = items
            .into_par_iter()
            .map(|item| match item {
                ParsedItem::Valid { xml_path, ann } => {
                    let image = resolve_voc_image(
                        &root,
                        &split_dirs,
                        &xml_path,
                        ann.filename.as_deref(),
                        ann.folder.as_deref(),
                    );
                    let srcs = vec![
                        crate::paths::parent_dir(&image).to_path_buf(),
                        crate::paths::parent_dir(&xml_path).to_path_buf(),
                    ];
                    let boxes = ann
                        .objects
                        .into_iter()
                        .filter(|o| include_difficult || !o.difficult)
                        .filter_map(|o| {
                            class_map.get(o.name.as_str()).map(|&c| (c, voc_box_to_xyxy(o.bbox, coord_mode)))
                        })
                        .collect();
                    voc_cand(image, boxes, ann.size, None, Some(xml_path), srcs)
                }
                ParsedItem::Broken { xml_path, message } => {
                    let image = resolve_voc_image(&root, &split_dirs, &xml_path, None, None);
                    let srcs = vec![crate::paths::parent_dir(&xml_path).to_path_buf()];
                    if guarded_is_file(&image) {
                        voc_cand(
                            image,
                            Vec::new(),
                            None,
                            Some((xml_path.clone(), message)),
                            Some(xml_path),
                            srcs,
                        )
                    } else {
                        Resolved::Issue {
                            kind: IssueKind::BrokenLabel,
                            path: xml_path,
                            msg: message,
                            skipped_label: true,
                            sources: srcs,
                        }
                    }
                }
                ParsedItem::StemOnly { exact_stem, stripped_stem, raw, split_file } => {
                    if let Some(image) =
                        resolve_stem_image(&split_dirs, &exact_stem, stripped_stem.as_deref())
                    {
                        voc_cand(
                            image.clone(),
                            Vec::new(),
                            None,
                            None,
                            None,
                            vec![crate::paths::parent_dir(&image).to_path_buf()],
                        )
                    } else {
                        Resolved::Issue {
                            kind: IssueKind::MissingImage,
                            path: split_file,
                            msg: format!("no annotation XML or image found for {raw:?}"),
                            skipped_label: false,
                            sources: Vec::new(),
                        }
                    }
                }
            })
            .collect();

        let mut candidates = Vec::with_capacity(resolved.len());
        for item in resolved {
            match item {
                Resolved::Cand(c, srcs) => {
                    sources.extend(srcs);
                    candidates.push(c);
                }
                Resolved::Issue { kind, path, msg, skipped_label, sources: srcs } => {
                    sources.extend(srcs);
                    report.push(kind, path, msg);
                    if skipped_label {
                        report.record_skipped_label_image();
                    }
                }
            }
        }
        built.insert(split, build_entries(candidates, Some(classes.len()), opts, None, &mut report)?);
    }

    Ok(LoadedDataset::from_split_map(
        Format::Voc,
        root,
        classes,
        built,
        report,
        sources.into_iter().collect(),
    ))
}

pub(crate) fn read_and_parse_xml(path: &Path) -> std::result::Result<VocAnnotation, String> {
    let bytes = crate::guard::check(path)
        .and_then(|_| std::fs::read(path))
        .map_err(|e| format!("cannot read XML: {e}"))?;
    parse_voc_xml(std::str::from_utf8(&bytes).map_err(|_| "XML file is not valid UTF-8 text".to_string())?)
}

fn write_bndbox<T: Display>(out: &mut String, xmin: T, ymin: T, xmax: T, ymax: T) {
    let _ = write!(
        out,
        "      <xmin>{xmin}</xmin>\n      <ymin>{ymin}</ymin>\n      <xmax>{xmax}</xmax>\n      <ymax>{ymax}</ymax>\n"
    );
}

pub(crate) fn format_voc_xml_with(
    filename: &str,
    folder: &str,
    width: u32,
    height: u32,
    classes: &[String],
    boxes: &[crate::BBox],
    coord_mode: VocCoordMode,
) -> String {
    let mut out = String::with_capacity(256 + boxes.len() * 180);
    let _ = write!(
        out,
        "<annotation>\n  <folder>{}</folder>\n  <filename>{}</filename>\n  <size>\n    <width>{width}</width>\n    <height>{height}</height>\n    <depth>3</depth>\n  </size>\n  <segmented>0</segmented>\n",
        xml::escape_text(folder),
        xml::escape_text(filename),
    );
    let (max_w, max_h) = (i64::from(width.max(1)), i64::from(height.max(1)));
    let (wf, hf) = (f64::from(width), f64::from(height));
    let nz = |v: f64| if v == 0.0 { 0.0 } else { v };
    for b in boxes {
        let class_name = classes.get(b.class as usize).map(String::as_str).unwrap_or("unknown");
        let [x1, y1, x2, y2] = b.pixel_xyxy(width, height);
        let _ = write!(
            out,
            "  <object>\n    <name>{}</name>\n    <pose>Unspecified</pose>\n    <truncated>0</truncated>\n    <difficult>0</difficult>\n    <bndbox>\n",
            xml::escape_text(class_name),
        );
        match coord_mode {
            VocCoordMode::OneBased => {
                let ((xmin, xmax), (ymin, ymax)) =
                    (to_one_based_int_span(x1, x2, max_w), to_one_based_int_span(y1, y2, max_h));
                write_bndbox(&mut out, xmin, ymin, xmax, ymax);
            }
            VocCoordMode::ZeroBased => {
                let (xmin, ymin) = (nz(f64::from(x1).clamp(0.0, wf)), nz(f64::from(y1).clamp(0.0, hf)));
                write_bndbox(
                    &mut out,
                    xmin,
                    ymin,
                    nz(f64::from(x2).clamp(xmin, wf)),
                    nz(f64::from(y2).clamp(ymin, hf)),
                );
            }
        }
        out.push_str("    </bndbox>\n  </object>\n");
    }
    out.push_str("</annotation>\n");
    out
}

fn to_one_based_int_span(lo: f32, hi: f32, max_dim: i64) -> (i64, i64) {
    let (lo64, hi64) = (f64::from(lo), f64::from(hi));
    if hi64 - lo64 >= 1.0 {
        let min_i = (lo64.round() as i64).saturating_add(1).clamp(1, max_dim);
        (min_i, (hi64.round() as i64).clamp(min_i, max_dim))
    } else {
        let p = ((lo64 + 0.5 * (hi64 - lo64)).floor() as i64).saturating_add(1).clamp(1, max_dim);
        (p, p)
    }
}
