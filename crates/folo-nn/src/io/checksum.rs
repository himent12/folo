//! The checksums of a checkpoint (docs/FORMAT.md, "Checksum of a checkpoint"). They are added up while the file is
//! written, and one of them is compared before a run continues from the file or its weights go into a new one.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Display;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crc32fast::Hasher;
use folo_core::Tensor;
use serde_json::{Map, Value};

use super::payload::{self, Entry, Sink};
use super::{FoloFile, RenameRetry, Source, TaskKind, parse_json, req_meta, safetensors};
use crate::{Error, Result};

/// `folo.train` key holding the CRC-32 of the checkpoint's data section, compared on resume. A file without it, such as
/// one of an older FOLO, is not checked.
pub const DATA_CRC_KEY: &str = "data_crc32";
/// `folo.train` key holding the CRC-32 of the averaged weights only, for what reads nothing else of a checkpoint.
pub const EMA_CRC_KEY: &str = "ema_crc32";

/// Write a checkpoint atomically to `path`, with its checksums in `folo.train`, which has to be a JSON object.
///
/// The header is written twice: before the tensors with room for the checksums, and after them with their values. So
/// every tensor is read once, and the checksums describe what reached the file.
pub fn write_checkpoint(
    path: &Path,
    metadata: &BTreeMap<String, String>,
    tensors: &[(String, Tensor)],
) -> Result<()> {
    let entries = safetensors::entries(tensors)?;
    let train: Map<String, Value> = parse_json("folo.train", req_meta(metadata, "folo.train", "missing ")?)?;
    let has_ema = entries.iter().any(is_ema);
    let header = |data: u32, ema: u32| {
        let (mut train, mut metadata) = (train.clone(), metadata.clone());
        train.insert(DATA_CRC_KEY.into(), data.into());
        // The config may come from an earlier checkpoint, which had averaged weights.
        train.shift_remove(EMA_CRC_KEY);
        if has_ema {
            train.insert(EMA_CRC_KEY.into(), ema.into());
        }
        metadata.insert("folo.train".into(), Value::Object(train).to_string());
        safetensors::header(Some(&metadata), &entries)
    };
    // No other value is longer.
    let room = header(u32::MAX, u32::MAX);
    let length = room.len();
    safetensors::replace_file(path, RenameRetry::DEFAULT, |file, path| {
        let mut w = BufWriter::with_capacity(1 << 20, file);
        safetensors::write_header(&mut w, room)?;
        let mut sums = Checksums::new(&mut w, &entries);
        payload::write_all(&mut sums, &entries, Sink::Own)?;
        let mut header = header(sums.data.finalize(), sums.ema.finalize());
        header.push_str(&" ".repeat(length - header.len()));
        w.seek(SeekFrom::Start(0)).map_err(|e| Error::io(path, e))?;
        safetensors::write_header(&mut w, header)?;
        w.flush().map_err(|e| Error::io(path, e))
    })
}

fn is_ema(e: &Entry<'_>) -> bool {
    e.name.starts_with("ema.")
}

/// Passes the data section on to `w` and adds up both checksums. It reads no byte twice and uses no other thread.
struct Checksums<'w> {
    w: &'w mut dyn Write,
    /// The parts still to come: their length, and whether they are averaged weights.
    parts: VecDeque<(usize, bool)>,
    /// Of the part that is being written.
    part: Hasher,
    data: Hasher,
    ema: Hasher,
}

impl<'w> Checksums<'w> {
    fn new(w: &'w mut dyn Write, entries: &[Entry<'_>]) -> Self {
        let mut parts = VecDeque::<(usize, bool)>::new();
        for e in entries.iter().filter(|e| e.nbytes() > 0) {
            match parts.back_mut() {
                Some((len, ema)) if *ema == is_ema(e) => *len += e.nbytes(),
                _ => parts.push_back((e.nbytes(), is_ema(e))),
            }
        }
        Self { w, parts, part: Hasher::new(), data: Hasher::new(), ema: Hasher::new() }
    }
}

impl Write for Checksums<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let Some((left, ema)) = self.parts.front_mut() else { return Ok(0) };
        let n = self.w.write(&bytes[..bytes.len().min(*left)])?;
        self.part.update(&bytes[..n]);
        *left -= n;
        if *left == 0 {
            let part = std::mem::take(&mut self.part);
            self.data.combine(&part);
            if *ema {
                self.ema.combine(&part);
            }
            self.parts.pop_front();
        }
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.w.flush()
    }
}

/// The part of a checkpoint that somebody reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reads {
    /// What an export or a teacher takes: the averaged weights, or the trained ones of a checkpoint without them.
    Averaged,
    /// Anything more, such as the trained weights of a checkpoint that has averaged ones too.
    All,
}

/// Whether what `reads` needs of `file` is what was written. `None` if the file has no checksum.
pub fn intact(file: &FoloFile, reads: Reads) -> Option<bool> {
    let train = &file.checkpoint()?.train;
    let written = |key: &str| train.get(key)?.as_u64();
    // A tensor without an average, such as one of integers, comes from the trained weights.
    let averaged = reads == Reads::Averaged
        && file.has_ema()
        && file.source_names(Source::Ema).iter().all(|(_, name)| name.starts_with("ema."));
    if averaged && let Some(ema) = written(EMA_CRC_KEY) {
        return Some(file.ema_crc32().map(u64::from) == Some(ema));
    }
    Some(written(DATA_CRC_KEY)? == u64::from(file.data_crc32()))
}

/// Refuses a damaged checkpoint before its weights go into a new file or another model. The damage would go along, and
/// nothing would show it later: a weights file has no checksum, and inference does not compare the one of a checkpoint. A
/// file without one passes. The message calls the file `shown`.
pub fn check_weights(file: &FoloFile, reads: Reads, shown: impl Display) -> Result<()> {
    if intact(file, reads) == Some(false) { Err(damaged(shown, "")) } else { Ok(()) }
}

/// Refuses a damaged checkpoint before a run starts from its trained weights. Such a start looks like a good one: every
/// tensor has the right name and shape. If the averaged weights are whole, the message has `averaged` too, which says how
/// to start from those. A file without a checksum passes. The message calls the file `shown`.
pub fn check_start(file: &FoloFile, shown: impl Display, averaged: &str) -> Result<()> {
    if intact(file, Reads::All) != Some(false) {
        return Ok(());
    }
    let way_out = if intact(file, Reads::Averaged) == Some(true) {
        format!("Its averaged weights are whole: {averaged}. ")
    } else {
        String::new()
    };
    Err(damaged(shown, &way_out))
}

fn damaged(shown: impl Display, way_out: &str) -> Error {
    // The CLI cuts off the end if the path is long, so the way out comes before the note about other tools.
    Error::Load(format!(
        "{shown} does not match its checksum: it is damaged, or another tool changed it. Copy it again if it was copied \
         here. {way_out}A tool that changes a checkpoint has to update or remove its checksums (docs/FORMAT.md)"
    ))
}

/// Refuses `file`, opened from `path` to continue its run, if its tensors are not the ones that were written. Zeros or
/// parts of another file leave the container readable, and the run would train on with them. The message calls the file
/// `shown` and says what to do, because the server shows a failed run's message only.
pub fn check_checkpoint(file: &FoloFile, path: &Path, shown: &str) -> Result<()> {
    if intact(file, Reads::All) != Some(false) {
        return Ok(());
    }
    // A hard link to the damaged file fails in the same way, so this names only another, whole file.
    let best = FoloFile::open(path.with_file_name("best.folo")).ok();
    let best = best.filter(|f| f.task() == file.task() && intact(f, Reads::All) == Some(true));
    let best = best.and_then(|f| Some(f.checkpoint()?.epoch)).map_or_else(String::new, |epoch| {
        format!(", or resume from best.folo next to it if that is from the same run (whole, epoch {epoch})")
    });
    // --weights alone is refused too, because it takes the trained weights. So it comes last: a long path cuts off the
    // end of the message.
    let fresh = if file.task() != TaskKind::Detect {
        "Otherwise start a new run"
    } else if intact(file, Reads::Averaged) == Some(true) {
        "The averaged weights of the refused file are whole: --set transfer_load_ema=true with --weights starts a new run"
    } else {
        "If it was changed on purpose, update or remove its checksums (docs/FORMAT.md)"
    };
    Err(Error::Load(format!(
        "{shown} does not match its checksum: it is damaged, or another tool changed it. Copy it again if it was copied \
         here{best}. {fresh}"
    )))
}

#[cfg(test)]
mod tests {
    use folo_core::DType;
    use folo_test_support::TestDir;

    use super::*;
    use crate::io::safetensors::Container;
    use crate::test_device::{DEV, Failure, device, values};

    fn metadata(train: &str) -> BTreeMap<String, String> {
        BTreeMap::from([("folo.train".into(), train.into()), ("name".into(), "Größe".into())])
    }

    /// The `folo.train` of a file, and the two checksums computed from its bytes.
    fn read(path: &Path) -> (Value, u32, u32) {
        let bytes = std::fs::read(path).unwrap();
        let c = Container::parse(&bytes).unwrap();
        let (data, meta) = (c.data_section(&bytes), c.metadata.as_ref().unwrap());
        assert_eq!(meta["name"], "Größe");
        let mut ema: Vec<_> = c.tensors.iter().filter(|t| t.name.starts_with("ema.")).collect();
        ema.sort_by_key(|t| t.offsets);
        let ema: Vec<u8> = ema.iter().flat_map(|t| &data[t.offsets.0..t.offsets.1]).copied().collect();
        (serde_json::from_str(&meta["folo.train"]).unwrap(), crc32fast::hash(data), crc32fast::hash(&ema))
    }

    #[test]
    fn a_checkpoint_has_the_checksums_of_what_was_written() {
        let _g = device(None);
        let dir = TestDir::new("nn-checksum");
        let path = dir.join("last.folo");
        // The check value that every description of CRC-32 gives.
        let digits = Tensor::from_bytes(b"123456789", DType::U8, [9]).unwrap();
        write_checkpoint(&path, &metadata("{}"), &[("a".into(), digits)]).unwrap();
        assert_eq!(read(&path).0, serde_json::json!({ "data_crc32": 0xCBF4_3926u32 }));

        let t = |n: usize| Tensor::from_vec(values(n, n as u32), [n / 2, 2]).unwrap();
        let tensors = [
            ("ema.__updates", Tensor::from_vec(vec![3i64], [1]).unwrap()),
            ("optim.__step", Tensor::from_vec(vec![4i64], [1]).unwrap()),
            ("backbone.w", t(6)),
            ("ema.backbone.w", t(8).transpose(0, 1).unwrap()),
            ("ema.empty", t(0)),
            ("ema.head.w", t(4)),
            ("head.w", t(10)),
            ("head.half", t(12).to_dtype(DType::F16).unwrap()),
            ("ema.mask", Tensor::from_vec(vec![1u8, 2, 3], [3]).unwrap()),
        ]
        .map(|(n, t)| (n.to_string(), t));
        // The values of the file that the config came from are replaced, and the rest stays as it was.
        let train = r#"{"lr0":0.12345678901234568,"ema_crc32":1,"batch":2,"data_crc32":1}"#;
        let mut files = Vec::new();
        for on_device in [false, true] {
            let mut tensors = tensors.clone();
            if on_device {
                tensors.iter_mut().for_each(|(_, t)| *t = t.to_device(DEV).unwrap());
            }
            write_checkpoint(&path, &metadata(train), &tensors).unwrap();
            let (written, data, ema) = read(&path);
            let want = serde_json::json!({ "lr0": 0.12345678901234568, "batch": 2, "data_crc32": data, "ema_crc32": ema });
            assert_eq!(written, want);
            files.push(std::fs::read(&path).unwrap());
        }
        assert!(files[0] == files[1], "a file written from a device differs");

        // No value of an earlier file stays for averaged weights that this one does not have.
        write_checkpoint(&path, &metadata(train), &tensors[2..3]).unwrap();
        let (written, data, _) = read(&path);
        assert_eq!(
            written,
            serde_json::json!({ "lr0": 0.12345678901234568, "batch": 2, "data_crc32": data })
        );

        // Without an object there is no place for the values.
        let err = write_checkpoint(&path, &metadata("null"), &tensors).unwrap_err().to_string();
        assert!(err.contains("folo.train"), "{err}");
    }

    #[test]
    fn an_interrupted_save_leaves_the_earlier_checkpoint() {
        let dir = TestDir::new("nn-checksum-interrupted");
        let path = dir.join("last.folo");
        std::fs::write(&path, "earlier").unwrap();
        let _g = device(Some((1, Failure::Error)));
        // Each tensor is more than half a batch, so the second one is read back after the first one was written.
        let big = |i| (format!("t{i}"), Tensor::zeros_with([5 << 20], DType::U8, DEV).unwrap());
        let err = write_checkpoint(&path, &metadata("{}"), &[big(0), big(1)]).unwrap_err().to_string();
        assert!(err.contains("device lost"), "{err}");
        assert_eq!(std::fs::read(&path).unwrap(), b"earlier");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "a temporary file is left");
    }
}
