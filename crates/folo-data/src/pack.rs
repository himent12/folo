//! Streaming deterministic tar packing of an opened dataset in canonical YOLO layout.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::Path;

use crate::convert::image_extension;
use crate::dataset::soft_scores::{SOFT_SCORES_FILE, format_sidecar_row, validate_entry_weights};
use crate::dataset::{Dataset, LoadedDataset};
use crate::error::{DataError, Result};
use crate::{BBox, Split};

const BLOCK: u64 = 512;
const END: [u8; 1024] = [0; 1024];
const MIN_DIGITS: usize = 7;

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
        let mut header = tar::Header::new_ustar();
        header.set_path(name).map_err(|e| DataError::io(name, e))?;
        header.set_size(content.len());
        header.set_mode(0o644);
        header.set_mtime(0);
        header.set_uid(0);
        header.set_gid(0);
        header.set_entry_type(tar::EntryType::Regular);
        header.set_cksum();
        out.write_all(header.as_bytes()).map_err(|e| DataError::io(name, e))?;
        match content {
            Content::File(file, len) => {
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
            }
            Content::Text(text) => out.write_all(text.as_bytes()).map_err(|e| DataError::io(name, e))?,
        }
        let pad = padded(content.len()) - content.len();
        out.write_all(&END[..pad as usize]).map_err(|e| DataError::io(name, e))?;
        written += BLOCK + padded(content.len());
        Ok(())
    })?;
    out.write_all(&END).map_err(|e| DataError::io("the end of the archive", e))?;
    Ok(written + END.len() as u64)
}

/// Exact length of [`pack`]'s stream for `ds`, computed from image file metadata.
pub fn packed_len(ds: &LoadedDataset) -> Result<u64> {
    let mut len = 0;
    visit(ds, |_, content| {
        len += BLOCK + padded(content.len());
        Ok(())
    })?;
    Ok(len + END.len() as u64)
}

fn padded(len: u64) -> u64 {
    len.div_ceil(BLOCK) * BLOCK
}

fn visit(ds: &LoadedDataset, mut f: impl FnMut(&str, Content) -> Result<()>) -> Result<()> {
    if ds.train.is_empty() && ds.val.is_empty() {
        return Err(DataError::Config(format!(
            "nothing to pack: {} has no training or validation images",
            crate::paths::shown(&ds.root)
        )));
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
            if let Some(ws) = e.weights.as_deref().filter(|w| !w.is_empty()) {
                sidecar.push_str(&format_sidecar_row(&img_rel, ws)?);
                sidecar.push('\n');
            }
        }
    }
    if !sidecar.is_empty() {
        f(SOFT_SCORES_FILE, Content::Text(&sidecar))?;
    }
    Ok(())
}

fn yaml(ds: &LoadedDataset) -> String {
    let mut yaml = String::from("# packed by FOLO\n");
    for split in Split::ALL.into_iter().filter(|&s| !ds.split(s).is_empty()) {
        let _ = writeln!(yaml, "{split}: images/{split}");
    }
    yaml.push_str("names:\n");
    for (i, c) in ds.classes.iter().enumerate() {
        let _ = writeln!(yaml, "  {i}: {}", serde_json::to_string(c).expect("strings serialize"));
    }
    yaml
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
