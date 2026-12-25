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
        e.str(i.path.to_str()?);
        e.str(&i.message);
        Some(())
    })?;
    e.slice(&a.classes, |e, c| e.str(c));
    e.try_slice(&a.other_files, |e, f| {
        e.str(f.to_str()?);
        Some(())
    })?;
    e.try_slice(&a.splits, |e, s| {
        e.u8(s.split as u8);
        e.str(s.path.to_str()?);
        e.slice(&s.files, |e, f| e.str(f));
        e.slice(&s.images, |e, im| {
            e.u64(im.row as u64);
            match im.declared {
                Some((w, h)) => {
                    e.u8(1);
                    e.u32(w);
                    e.u32(h);
                }
                None => e.u8(0),
            }
            e.slice(&im.boxes, |e, &(class, b)| {
                e.u32(class);
                e.f32s(b);
            });
            match &im.weights {
                Some(ws) => {
                    e.u8(1);
                    e.slice(ws, |e, &w| e.u32(w.to_bits()));
                }
                None => e.u8(0),
            }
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
        Some(Issue { kind, path: PathBuf::from(d.str()?), message: d.str()?.to_string() })
    })?;
    let classes = d.vec(8, |d| Some(d.str()?.to_string()))?;
    let other_files = d.vec(8, |d| Some(PathBuf::from(d.str()?)))?;
    let splits = d.vec(25, |d| {
        let split = *Split::ALL.get(usize::from(d.u8()?))?;
        let path = PathBuf::from(d.str()?);
        let files = d.vec(8, |d| Some(d.str()?.to_string()))?;
        let n_files = files.len();
        let images = d.vec(19, |d| {
            let row = usize::try_from(d.u64()?).ok().filter(|&r| r < n_files)?;
            let declared = match d.u8()? {
                0 => None,
                1 => Some((d.u32()?, d.u32()?)),
                _ => return None,
            };
            let boxes = d.vec(20, |d| Some((d.u32()?, d.f32s()?)))?;
            let weights = match d.u8()? {
                0 => None,
                1 => {
                    let ws = d.vec(4, |d| Some(f32::from_bits(d.u32()?)))?;
                    if ws.len() != boxes.len() || ws.iter().any(|w| !(w.is_finite() && *w > 0.0 && *w <= 1.0))
                    {
                        return None;
                    }
                    Some(ws)
                }
                _ => return None,
            };
            Some(ImageAnnotations { row, declared, boxes, weights, broken: d.opt_str()?.map(str::to_string) })
        })?;
        Some(SplitAnnotations { split, path, files, images })
    })?;
    d.is_empty().then_some(Annotations { issues, skipped_image_rows, classes, other_files, splits })
}
