//! TensorBoard event files, written without TensorFlow or a protobuf library.
//!
//! A file is a sequence of TFRecords. Each is an 8-byte little-endian length, the masked CRC-32C of those bytes, the
//! data and the masked CRC-32C of the data. The data is one `Event` protobuf message (`tensorboard/compat/proto`).

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{EpochInfo, RunInfo, TrainTracker};
use crate::error::{Error, Result};

/// CRC-32C (Castagnoli), reflected.
const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let (mut c, mut bit) = (i as u32, 0);
        while bit < 8 {
            c = if c & 1 == 1 { (c >> 1) ^ 0x82f6_3b78 } else { c >> 1 };
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

pub(super) fn crc32c(data: &[u8]) -> u32 {
    !data.iter().fold(!0u32, |c, &b| (c >> 8) ^ CRC_TABLE[usize::from(c as u8 ^ b)])
}

/// TFRecord stores a rotated CRC with a constant added, because the CRC of data that contains CRCs is weak.
pub(super) fn masked_crc32c(data: &[u8]) -> u32 {
    crc32c(data).rotate_right(15).wrapping_add(0xa282_ead8)
}

fn record(data: &[u8]) -> Vec<u8> {
    let len = (data.len() as u64).to_le_bytes();
    let mut out = Vec::with_capacity(data.len() + 16);
    out.extend(len);
    out.extend(masked_crc32c(&len).to_le_bytes());
    out.extend(data);
    out.extend(masked_crc32c(data).to_le_bytes());
    out
}

/// A protobuf message under construction.
#[derive(Default)]
struct Message(Vec<u8>);

impl Message {
    fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push(v as u8 | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    fn key(&mut self, field: u64, wire: u64) {
        self.varint(field << 3 | wire);
    }
    fn int(mut self, field: u64, v: u64) -> Self {
        self.key(field, 0);
        self.varint(v);
        self
    }
    fn double(mut self, field: u64, v: f64) -> Self {
        self.key(field, 1);
        self.0.extend(v.to_le_bytes());
        self
    }
    fn bytes(mut self, field: u64, v: &[u8]) -> Self {
        self.key(field, 2);
        self.varint(v.len() as u64);
        self.0.extend(v);
        self
    }
    fn float(mut self, field: u64, v: f32) -> Self {
        self.key(field, 5);
        self.0.extend(v.to_le_bytes());
        self
    }
}

/// `Event.wall_time`.
fn event() -> Message {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
    Message::default().double(1, now)
}

/// Writes every number of an epoch ([`EpochInfo::scalars`]) as a scalar with the epoch as its step. Look at them with
/// `tensorboard --logdir <run directory>`.
///
/// Each process writes its own file. A resumed run marks the epoch it continues from, so TensorBoard hides points of
/// later epochs from the abandoned attempt. After a failed write the next epoch starts another file, because TensorBoard
/// stops reading at a damaged record.
pub struct TensorBoardTracker {
    dir: PathBuf,
    pub(super) file: Option<(PathBuf, File)>,
    /// First epoch that no file has yet.
    next: u32,
}

impl TensorBoardTracker {
    /// Write an event file into `dir`.
    pub fn new(dir: impl AsRef<Path>) -> Self {
        Self { dir: dir.as_ref().to_path_buf(), file: None, next: 1 }
    }

    /// Start a file if there is none.
    fn open(&mut self) -> Result<()> {
        if self.file.is_none() {
            self.file = Some(self.create()?);
            self.write(event().bytes(3, b"brain.Event:2"))?;
            // SessionLog { status: START } drops the points from this step on that earlier files have.
            let start = Message::default().int(1, 1);
            self.write(event().int(2, u64::from(self.next)).bytes(7, &start.0))?;
        }
        Ok(())
    }

    fn create(&self) -> Result<(PathBuf, File)> {
        let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let mut n = 0;
        loop {
            // TensorFlow has the host name here. It is left out because runs get shared.
            let name = format!("events.out.tfevents.{secs:010}.folo.{}.{n}", std::process::id());
            let path = self.dir.join(name);
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(f) => return Ok((path, f)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => n += 1,
                Err(e) => return Err(Error::io(path, e)),
            }
        }
    }

    fn write(&mut self, event: Message) -> Result<()> {
        let Some((path, mut file)) = self.file.take() else {
            return Err(Error::Failed("no TensorBoard file is open".into()));
        };
        // One write per record, so a reader never waits for the rest of one.
        file.write_all(&record(&event.0)).map_err(|e| Error::io(&path, e))?;
        self.file = Some((path, file));
        Ok(())
    }
}

impl TrainTracker for TensorBoardTracker {
    fn name(&self) -> &str {
        "TensorBoard"
    }

    fn run_started(&mut self, run: &RunInfo) -> Result<()> {
        (self.file, self.next) = (None, run.completed_epochs + 1);
        self.open()
    }

    fn epoch_ended(&mut self, epoch: &EpochInfo<'_>) -> Result<()> {
        self.open()?;
        let mut summary = Message::default();
        for (tag, v) in epoch.scalars() {
            let value = Message::default().bytes(1, tag.as_bytes()).float(2, v as f32);
            summary = summary.bytes(1, &value.0);
        }
        self.write(event().int(2, u64::from(epoch.epoch)).bytes(5, &summary.0))?;
        self.next = epoch.epoch + 1;
        Ok(())
    }
}
