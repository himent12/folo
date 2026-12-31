//! `results.csv`: one row per epoch.

use std::io::Write;
use std::path::PathBuf;

use super::{EpochInfo, RunInfo, TrainTracker};
use crate::error::{Error, Result};

/// Writes one row per epoch with the columns `epoch,time,train/box_loss,...,metrics/mAP50-95,lr/pg0,...`
/// ([`EpochInfo::scalars`]). `time` is the training time in seconds, summed over resumed parts of the run.
///
/// A row that cannot be written, for example while a spreadsheet program has the file locked, is kept and written with
/// the next one.
pub struct CsvTracker {
    path: PathBuf,
    /// Time of the epochs before this process.
    offset: f64,
    /// Whether the file has its header row.
    header: Option<String>,
    pending: String,
}

impl CsvTracker {
    /// Write to `path`. The file is made when the run starts.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into(), offset: 0.0, header: None, pending: String::new() }
    }

    fn append(&mut self) -> Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| Error::io(&self.path, e))?;
        file.write_all(self.pending.as_bytes()).map_err(|e| Error::io(&self.path, e))?;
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
        (self.offset, self.header) = (0.0, None);
        self.pending.clear();
        let old = match std::fs::read_to_string(&self.path) {
            Ok(s) if run.completed_epochs > 0 => s,
            Ok(_) => String::new(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(Error::io(&self.path, e)),
        };
        let mut kept = String::new();
        // A row without its line end was cut off while it was written.
        let mut lines = old.split_inclusive('\n').filter(|l| l.ends_with('\n'));
        if let Some(header) = lines.next() {
            kept.push_str(header);
            self.header = Some(header.trim_end().to_string());
            for row in lines {
                let mut cells = row.split(',').map(str::trim);
                let epoch = cells.next().and_then(|c| c.parse::<u32>().ok());
                if epoch.is_some_and(|e| e <= run.completed_epochs) {
                    kept.push_str(row);
                    self.offset = cells.next().and_then(|c| c.parse().ok()).unwrap_or(self.offset);
                }
            }
        }
        std::fs::write(&self.path, kept).map_err(|e| Error::io(&self.path, e))
    }

    fn epoch_ended(&mut self, epoch: &EpochInfo<'_>) -> Result<()> {
        let scalars = epoch.scalars();
        let names: Vec<&str> = scalars.iter().map(|(n, _)| n.as_str()).collect();
        let header = format!("epoch,time,{}", names.join(","));
        match &self.header {
            None => self.pending = format!("{header}\n{}", self.pending),
            Some(old) if *old != header => {
                return Err(Error::Failed(format!(
                    "{} has other columns than this run (`{old}`)",
                    folo_api::json::path(&self.path)
                )));
            }
            Some(_) => {}
        }
        self.header = Some(header);
        let time = ((self.offset + epoch.elapsed_s) * 1000.0).round() / 1000.0;
        let cells: Vec<String> = scalars.iter().map(|(_, v)| number(*v)).collect();
        self.pending.push_str(&format!("{},{},{}\n", epoch.epoch, number(time), cells.join(",")));
        self.append()
    }
}
