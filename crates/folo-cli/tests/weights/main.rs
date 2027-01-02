//! `folo weights` end-to-end integration tests:
//! - `pull.rs`: `folo weights pull` against a loopback release server and `gh` fallback.
//! - `soup.rs`: `folo weights soup` weighted averaging, `--fuse-bn`, opt-in `--recalibrate-data` SWA
//!   BatchNorm recalibration (v1, `folo2-n`, Frontier v2), checkpoints/EMA, and error/temp hygiene.
//! - `greedy_soup.rs`: opt-in Greedy Validation-Guided Model Soup (`--greedy-data`), `--greedy-min-delta`,
//!   `--half`, combined `--recalibrate-data` + `--fuse-bn`, single-winner selection, and error hygiene.
//! - `condense.rs`: `folo weights condense` zero-teacher structural condensation, `--json`/human output,
//!   error codes, input-overwrite protection, and `folo describe weights condense`.
//! - `damaged.rs`: which commands refuse a checkpoint that does not match its checksums.
//! - `describe.rs`: `folo describe folo-n`, the downloaded file of a published name.
//! - `full_disk.rs`: what a command says when its output cannot be written to the end (Linux).

#[path = "../common/mod.rs"]
mod common;

mod condense;
mod damaged;
mod describe;
#[cfg(target_os = "linux")]
mod full_disk;
mod greedy_soup;
mod pull;
mod soup;
mod tables;

use std::path::Path;

use folo_nn::io::ModelFile;
use serde_json::Value;

use common::{save_tiny_model, save_tiny_v2_model, save_tiny_world};

fn soup_prov(path: &Path) -> (ModelFile, Value) {
    let file = ModelFile::open(path).unwrap();
    let prov = serde_json::from_str(&file.metadata().extra["folo.soup"]).unwrap();
    (file, prov)
}

fn save_v1_pair(dir: &Path, names: [&str; 2], cls: &[&str], imgsz: Option<u32>, seeds: [u64; 2]) {
    names.iter().zip(seeds).for_each(|(n, seed)| save_tiny_model(&dir.join(n), cls, imgsz, seed));
}

fn save_v2_pair(dir: &Path, names: [&str; 2], cls: &[&str], imgsz: u32, seeds: [u64; 2]) {
    names.iter().zip(seeds).for_each(|(n, seed)| save_tiny_v2_model(&dir.join(n), cls, imgsz, seed));
}

fn save_world_pair(dir: &Path) {
    for (i, n) in ["w1.folo", "w2.folo"].iter().enumerate() {
        save_tiny_world(&dir.join(n), "arena", false, None, true, (i + 1) as u64);
    }
}

fn base_rank_table() -> folo_vision::LoadedRankTable {
    folo_vision::LoadedRankTable::Base(Box::new(folo_vision::RankTable {
        center: [0.0; 25],
        gain: [1.0; 25],
        bias: [0.0; 12],
        output: [0.0; 12],
        linear: [0.0; 25],
        shift: 0.8,
        input: [[0.0; 12]; 25],
    }))
}
