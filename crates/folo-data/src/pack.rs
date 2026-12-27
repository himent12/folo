//! Streaming deterministic tar packing of an opened dataset in canonical YOLO layout.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::Path;

use crate::convert::{append_sidecar_row, format_yolo_yaml, image_extension};
use crate::dataset::soft_scores::{SOFT_SCORES_FILE, validate_entry_weights};
use crate::dataset::{Dataset, LoadedDataset};
use crate::error::{DataError, Result, bail_cfg};
use crate::{BBox, Split};

const BLOCK: u64 = 512;
const END: [u8; 1024] = [0; 1024];
const MIN_DIGITS: usize = 7;

pub(crate) const TAR_END_LEN: u64 = END.len() as u64;

#[inline]
pub(crate) fn tar_entry_len(len: u64) -> u64 {
    BLOCK + padded(len)
}

pub(crate) fn copy_exact_len<W: Write + ?Sized>(file: &Path, len: u64, out: &mut W) -> Result<()> {
    let f = std::fs::File::open(file).map_err(|e| DataError::io(file, e))?;
    let copied = std::io::copy(&mut f.take(len), out).map_err(|e| DataError::io(file, e))?;
    if copied != len {
        return Err(DataError::io(
            file,
            std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!("the file shrank from {len} to {copied} bytes while it was packed"),
            ),
        ));
    }
    Ok(())
}

pub(crate) fn write_tar_entry<W: Write + ?Sized>(
    out: &mut W,
    name: &str,
    len: u64,
    write_payload: impl FnOnce(&mut W) -> Result<()>,
) -> Result<u64> {
    let mut header = tar::Header::new_ustar();
    header.set_path(name).map_err(|e| DataError::io(name, e))?;
    header.set_size(len);
    header.set_mode(0o644);
    header.set_mtime(0);
    header.set_uid(0);
    header.set_gid(0);
    header.set_entry_type(tar::EntryType::Regular);
    header.set_cksum();
    out.write_all(header.as_bytes()).map_err(|e| DataError::io(name, e))?;
    write_payload(out)?;
    let pad = padded(len) - len;
    out.write_all(&END[..pad as usize]).map_err(|e| DataError::io(name, e))?;
    Ok(tar_entry_len(len))
}

pub(crate) fn write_tar_end<W: Write + ?Sized>(out: &mut W, label: &str) -> Result<u64> {
    out.write_all(&END).map_err(|e| DataError::io(label, e))?;
    Ok(TAR_END_LEN)
}

enum Content<'a> {
    File(&'a Path, u64),
    Text(&'a str),
}

impl Content<'_> {
    fn len(&self) -> u64 {
        match self {
            Content::File(_, len) => *len,
            Content::Text(t) => t.len() as u64,
        }
    }
}

/// Streams `ds` as a deterministic ustar tar archive in canonical YOLO layout and returns bytes written.
pub fn pack<W: Write + ?Sized>(ds: &LoadedDataset, out: &mut W) -> Result<u64> {
    let mut written = 0u64;
    visit(ds, |name, content| {
        written += write_tar_entry(out, name, content.len(), |out| match content {
            Content::File(file, len) => copy_exact_len(file, len, out),
            Content::Text(text) => out.write_all(text.as_bytes()).map_err(|e| DataError::io(name, e)),
        })?;
        Ok(())
    })?;
    Ok(written + write_tar_end(out, "the end of the archive")?)
}

/// Exact length of [`pack`]'s stream for `ds`, computed from image file metadata.
pub fn packed_len(ds: &LoadedDataset) -> Result<u64> {
    let mut len = 0;
    visit(ds, |_, content| {
        len += tar_entry_len(content.len());
        Ok(())
    })?;
    Ok(len + TAR_END_LEN)
}

fn padded(len: u64) -> u64 {
    len.div_ceil(BLOCK) * BLOCK
}

fn visit(ds: &LoadedDataset, mut f: impl FnMut(&str, Content) -> Result<()>) -> Result<()> {
    if ds.train.is_empty() && ds.val.is_empty() {
        bail_cfg!("nothing to pack: {} has no training or validation images", crate::paths::shown(&ds.root));
    }
    for split in Split::ALL {
        for e in ds.split(split).entries() {
            validate_entry_weights(e)?;
        }
    }
    f("data.yaml", Content::Text(&yaml(ds)))?;
    let mut label = String::new();
    let mut sidecar = String::new();
    for split in Split::ALL {
        let d = ds.split(split);
        let digits = MIN_DIGITS.max(d.len().saturating_sub(1).to_string().len());
        for (i, e) in d.entries().iter().enumerate() {
            let img_rel = format!("images/{split}/{i:0digits$}.{}", image_extension(&e.image));
            let len = std::fs::metadata(&e.image).map_err(|err| DataError::io(&e.image, err))?.len();
            f(&img_rel, Content::File(&e.image, len))?;
            label.clear();
            write_label(&mut label, &e.boxes);
            f(&format!("labels/{split}/{i:0digits$}.txt"), Content::Text(&label))?;
            append_sidecar_row(&mut sidecar, e.weights.as_deref(), || &img_rel)?;
        }
    }
    if !sidecar.is_empty() {
        f(SOFT_SCORES_FILE, Content::Text(&sidecar))?;
    }
    Ok(())
}

fn yaml(ds: &LoadedDataset) -> String {
    let mut splits = String::new();
    for split in Split::ALL.into_iter().filter(|&s| !ds.split(s).is_empty()) {
        let _ = writeln!(splits, "{split}: images/{split}");
    }
    format_yolo_yaml("# packed by FOLO", &splits, &ds.classes)
}

fn write_label(out: &mut String, boxes: &[BBox]) {
    for b in boxes {
        let _ = writeln!(out, "{} {} {} {} {}", b.class, b.cx, b.cy, b.w, b.h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_and_block_padding() {
        let boxes = [BBox::new(0, 0.1, 1.0 / 3.0, 0.2, 2.0 / 7.0), BBox::new(4, 0.5, 0.5, 1.0, 1.0)];
        let mut text = String::new();
        write_label(&mut text, &boxes);
        let parsed = crate::dataset::labels::parse_yolo(&text, Some(5)).unwrap();
        assert_eq!(parsed.boxes, boxes);
        assert!(parsed.warnings.is_empty(), "{:?}", parsed.warnings);
        assert_eq!((padded(0), padded(1), padded(512), padded(513)), (0, 512, 512, 1024));
    }
}
