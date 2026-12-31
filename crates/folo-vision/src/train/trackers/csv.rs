//! `results.csv`: one row per epoch.

use std::io::{ErrorKind, Write};
use std::path::PathBuf;

use super::super::writer::write_atomic;
use super::{EpochInfo, RunEnd, RunInfo, TrainTracker, append};
use crate::error::{Error, Result};

/// Writes one row per epoch with the columns `epoch,time,train/box_loss,...,metrics/mAP50-95,lr/pg0,...`
/// ([`EpochInfo::scalars`]). `time` is the training time in seconds, summed over resumed parts of the run.
///
/// A row that cannot be written, for example while a spreadsheet program has the file locked, is kept and written with
/// the next one or at the end of the run.
pub struct CsvTracker {
    path: PathBuf,
    /// The epochs this run continues from, until the rows an earlier process left are sorted out.
    resume: Option<u32>,
    /// Time of the epochs before this process.
    offset: f64,
    /// Header row of the file, if it has one.
    header: Option<String>,
    pending: Vec<Row>,
}

/// An epoch that is not in the file yet.
struct Row {
    epoch: u32,
    elapsed_s: f64,
    header: String,
    cells: String,
}

impl CsvTracker {
    /// Write to `path`. The file is made with the first epoch.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into(), resume: None, offset: 0.0, header: None, pending: Vec::new() }
    }

    /// Keep only the rows of the first `completed` epochs. The old file stays whole until the new one is complete.
    fn trim(&mut self, completed: u32) -> Result<()> {
        let old = match std::fs::read(&self.path) {
            Ok(b) => String::from_utf8_lossy(&b).into_owned(),
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(Error::io(&self.path, e)),
        };
        let (mut kept, mut header, mut offset) = (String::new(), None, 0.0);
        // A row without its line end was cut off while it was written.
        let mut lines = old.split_inclusive('\n').filter(|l| completed > 0 && l.ends_with('\n'));
        if let Some(first) = lines.next() {
            kept.push_str(first);
            header = Some(first.trim_end().to_string());
            for row in lines {
                let mut cells = row.split(',').map(str::trim);
                let epoch = cells.next().and_then(|c| c.parse::<u32>().ok());
                if epoch.is_some_and(|e| e <= completed) {
                    kept.push_str(row);
                    offset = cells.next().and_then(|c| c.parse().ok()).unwrap_or(offset);
                }
            }
        }
        if kept != old {
            write_atomic(&self.path, |f| f.write_all(kept.as_bytes()))?;
        }
        (self.header, self.offset) = (header, offset);
        Ok(())
    }

    /// Bring the file up to date.
    fn flush(&mut self) -> Result<()> {
        if let Some(completed) = self.resume {
            self.trim(completed)?;
            self.resume = None;
        }
        let (mut text, mut header) = (String::new(), self.header.clone());
        for row in &self.pending {
            match &header {
                None => {
                    text.push_str(&format!("{}\n", row.header));
                    header = Some(row.header.clone());
                }
                Some(old) if *old != row.header => {
                    return Err(Error::Failed(format!(
                        "{} has other columns than this run (`{old}`)",
                        folo_api::json::path(&self.path)
                    )));
                }
                Some(_) => {}
            }
            let time = ((self.offset + row.elapsed_s) * 1000.0).round() / 1000.0;
            text.push_str(&format!("{},{},{}\n", row.epoch, number(time), row.cells));
        }
        if !text.is_empty() {
            append(&self.path, &text)?;
        }
        self.header = header;
        self.pending.clear();
        Ok(())
    }
}

/// A number as YOLO tools write it: `nan` and `inf` in lower case.
fn number(v: f64) -> String {
    v.to_string().to_ascii_lowercase()
}

impl TrainTracker for CsvTracker {
    fn name(&self) -> &str {
        "CSV"
    }

    /// A new run starts an empty file. A resumed one keeps the rows of the epochs it continues from.
    fn run_started(&mut self, run: &RunInfo) -> Result<()> {
        *self = Self { resume: Some(run.completed_epochs), ..Self::new(std::mem::take(&mut self.path)) };
        self.flush()
    }

    fn epoch_ended(&mut self, epoch: &EpochInfo<'_>) -> Result<()> {
        let scalars = epoch.scalars();
        let names: Vec<&str> = scalars.iter().map(|(n, _)| n.as_str()).collect();
        let cells: Vec<String> = scalars.iter().map(|(_, v)| number(*v)).collect();
        self.pending.push(Row {
            epoch: epoch.epoch,
            elapsed_s: epoch.elapsed_s,
            header: format!("epoch,time,{}", names.join(",")),
            cells: cells.join(","),
        });
        self.flush()
    }

    fn run_ended(&mut self, _end: &RunEnd<'_>) -> Result<()> {
        self.flush()
    }
}
