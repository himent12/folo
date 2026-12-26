//! `folo weights` end-to-end integration tests:
//! - `pull.rs`: `folo weights pull` against a loopback release server and `gh` fallback.
//! - `soup.rs`: `folo weights soup` weighted averaging, `--fuse-bn`, opt-in `--recalibrate-data` SWA
//!   BatchNorm recalibration (v1, `folo2-n`, Frontier v2), checkpoints/EMA, and error/temp hygiene.
//! - `greedy_soup.rs`: opt-in Greedy Validation-Guided Model Soup (`--greedy-data`), `--greedy-min-delta`,
//!   `--half`, combined `--recalibrate-data` + `--fuse-bn`, single-winner selection, and error hygiene.

#[path = "../common/mod.rs"]
mod common;

mod greedy_soup;
mod pull;
mod soup;

use std::path::{Path, PathBuf};
use std::process::Command;

use folo_nn::io::ModelFile;
use serde_json::Value;

use common::{folo_cmd, run_cmd_json, save_tiny_model, save_tiny_v2_model, save_tiny_world, vs};

const CPU_BATCH: [&str; 6] = ["--batch", "2", "--device", "cpu", "--workers", "0"];
const RECAL_BATCH: [&str; 8] =
    ["--recalibrate-batches", "1", "--batch", "2", "--device", "cpu", "--workers", "0"];

fn soup(inputs: &[&Path], out: &Path) -> Command {
    let mut cmd = folo_cmd();
    cmd.args(["weights", "soup"]).args(inputs).arg("-o").arg(out);
    cmd
}

fn soup_data(inputs: &[&Path], out: &Path, flag: &str, ds: &Path, extra: &[&str]) -> Command {
    let mut cmd = soup(inputs, out);
    cmd.arg(flag).arg(ds).args(extra);
    cmd
}

#[track_caller]
fn soup_ok(cmd: &mut Command) -> (Vec<Value>, String) {
    let (code, lines, stderr) = run_cmd_json(cmd.arg("--json"));
    assert_eq!(code, 0, "{cmd:?}: {stderr}");
    (lines, stderr)
}

#[track_caller]
fn soup_err(cmd: &mut Command, exit: i32, want: &str) -> (Vec<Value>, String) {
    let (code, lines, stderr) = run_cmd_json(cmd.arg("--json"));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (exit, Some(want)), "{cmd:?}: {stderr}");
    (lines, stderr)
}

#[track_caller]
fn soup_err_msg(cmd: &mut Command, exit: i32, want: &str, needle: &str) {
    let (lines, _) = soup_err(cmd, exit, want);
    assert!(vs(&lines[0]["error"]["message"]).contains(needle), "want `{needle}` in {lines:?}");
}

fn soup_prov(path: &Path) -> (ModelFile, Value) {
    let file = ModelFile::open(path).unwrap();
    let prov = serde_json::from_str(&file.metadata().extra["folo.soup"]).unwrap();
    (file, prov)
}

fn save_v1_pair(
    dir: &Path,
    names: [&str; 2],
    cls: &[&str],
    imgsz: Option<u32>,
    seeds: [u64; 2],
) -> [PathBuf; 2] {
    let paths = names.map(|n| dir.join(n));
    for (p, seed) in paths.iter().zip(seeds) {
        save_tiny_model(p, cls, imgsz, seed);
    }
    paths
}

fn save_v2_pair(dir: &Path, names: [&str; 2], cls: &[&str], imgsz: u32, seeds: [u64; 2]) -> [PathBuf; 2] {
    let paths = names.map(|n| dir.join(n));
    for (p, seed) in paths.iter().zip(seeds) {
        save_tiny_v2_model(p, cls, imgsz, seed);
    }
    paths
}

fn save_world_pair(dir: &Path) -> [PathBuf; 2] {
    let paths = [dir.join("w1.folo"), dir.join("w2.folo")];
    for (i, p) in paths.iter().enumerate() {
        save_tiny_world(p, "arena", false, None, true, (i + 1) as u64);
    }
    paths
}
