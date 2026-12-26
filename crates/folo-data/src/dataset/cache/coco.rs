//! The COCO half of the scan cache: [`Annotations`] keyed by the files' paths and checked against their [`Stamp`]s.

use super::{Dec, Enc, Settings, Stamp};
use crate::dataset::coco::{Annotations, ImageAnnotations, SplitAnnotations};
use crate::dataset::{Issue, IssueKind, Split};
use crate::error::Result;
use std::path::PathBuf;
use std::time::SystemTime;

pub(super) const KIND: &str = "coco";

const ISSUE_KINDS: [IssueKind; 5] = [
    IssueKind::CorruptImage,
    IssueKind::MissingImage,
    IssueKind::BrokenLabel,
    IssueKind::LabelWarning,
    IssueKind::Other,
];

/// [`Annotations`] of `jsons` (and `wanted`), from the cache while every file is unchanged, else from `read`.
pub(crate) fn load_or_read(
    settings: &Settings,
    jsons: &[(Split, PathBuf)],
    wanted: &[Split],
    read: impl FnOnce() -> Result<Annotations>,
) -> Result<Annotations> {
    let Some(dir) = &settings.dir else { return read() };
    let Some(key) = key(jsons, wanted) else { return read() };
    // Stamps before reading: a file changed while being read misses next time.
    let stamps: Option<Vec<Stamp>> =
        jsons.iter().map(|(_, p)| std::fs::metadata(p).ok().and_then(|m| Stamp::of(&m))).collect();
    let Some(stamps) = stamps else { return read() };
    if let Some(a) = super::read(dir, KIND, &key).and_then(|b| decode(&b, &stamps)) {
        return Ok(a);
    }
    let a = read()?;
    let images: usize = a.splits.iter().map(|s| s.images.len()).sum();
    let now = settings.now.unwrap_or_else(SystemTime::now);
    if images >= settings.min_files
        && stamps.iter().all(|s| s.settled(now))
        && let Some(bytes) = encode(&a, &stamps)
    {
        super::write(dir, KIND, &key, &bytes);
    }
    Ok(a)
}

fn key(jsons: &[(Split, PathBuf)], wanted: &[Split]) -> Option<String> {
    let mut k = String::from("wanted");
    for s in Split::ALL {
        k.push_str(if wanted.contains(&s) { " 1" } else { " 0" });
    }
    for (split, p) in jsons {
        k.push('\n');
        k.push_str(split.as_str());
        k.push('\n');
        k.push_str(p.to_str()?);
        k.push('\n');
        k.push_str(std::fs::canonicalize(p).ok()?.to_str()?);
    }
    Some(k)
}

/// `None` when a path is not UTF-8 (such a dataset is not cached).
pub(crate) fn encode(a: &Annotations, stamps: &[Stamp]) -> Option<Vec<u8>> {
    let mut e = Enc::default();
    e.slice(stamps, |e, s| e.stamp(*s));
    e.u64(a.skipped_image_rows as u64);
    e.try_slice(&a.issues, |e, i| {
        e.u8(ISSUE_KINDS.iter().position(|&k| k == i.kind)? as u8);
        e.path(&i.path)?;
        e.str(&i.message);
        Some(())
    })?;
    e.str_slice(&a.classes);
    e.try_slice(&a.other_files, |e, f| e.path(f))?;
    e.try_slice(&a.splits, |e, s| {
        e.u8(s.split as u8);
        e.path(&s.path)?;
        e.str_slice(&s.files);
        e.slice(&s.images, |e, im| {
            e.u64(im.row as u64);
            e.opt(im.declared.as_ref(), |e, &(w, h)| {
                e.u32(w);
                e.u32(h);
            });
            e.slice(&im.boxes, |e, &(class, b)| {
                e.u32(class);
                e.f32s(b);
            });
            e.opt(im.weights.as_ref(), |e, ws| e.slice(ws, |e, &w| e.u32(w.to_bits())));
            e.opt_str(im.broken.as_deref());
        });
        Some(())
    })?;
    Some(e.0)
}

/// The cached [`Annotations`], when they were stored with exactly `stamps`.
pub(crate) fn decode(bytes: &[u8], stamps: &[Stamp]) -> Option<Annotations> {
    let mut d = Dec(bytes);
    if d.len(16)? != stamps.len() || stamps.iter().any(|s| d.stamp() != Some(*s)) {
        return None;
    }
    let skipped_image_rows = usize::try_from(d.u64()?).ok()?;
    let issues = d.vec(17, |d| {
        let kind = *ISSUE_KINDS.get(usize::from(d.u8()?))?;
        Some(Issue { kind, path: d.path()?, message: d.string()? })
    })?;
    let (classes, other_files) = (d.str_vec()?, d.vec(8, Dec::path)?);
    let splits = d.vec(25, |d| {
        let (split, path, files) = (*Split::ALL.get(usize::from(d.u8()?))?, d.path()?, d.str_vec()?);
        let n_files = files.len();
        let images = d.vec(19, |d| {
            let row = usize::try_from(d.u64()?).ok().filter(|&r| r < n_files)?;
            let declared = d.opt(|d| Some((d.u32()?, d.u32()?)))?;
            let boxes = d.vec(20, |d| Some((d.u32()?, d.f32s()?)))?;
            let weights = d.opt(|d| {
                let ws = d.vec(4, |d| Some(f32::from_bits(d.u32()?)))?;
                (ws.len() == boxes.len()
                    && ws.iter().all(|&w| crate::dataset::soft_scores::is_valid_score(w)))
                .then_some(ws)
            })?;
            Some(ImageAnnotations { row, declared, boxes, weights, broken: d.opt_str()?.map(str::to_string) })
        })?;
        Some(SplitAnnotations { split, path, files, images })
    })?;
    d.is_empty().then_some(Annotations { issues, skipped_image_rows, classes, other_files, splits })
}
