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

use std::path::Path;
use std::process::Command;

use serde_json::Value;

use common::{folo_cmd, run_cmd_json};

const CPU_BATCH: [&str; 6] = ["--batch", "2", "--device", "cpu", "--workers", "0"];
const RECAL_BATCH: [&str; 8] =
    ["--recalibrate-batches", "1", "--batch", "2", "--device", "cpu", "--workers", "0"];

fn soup(inputs: &[&Path], out: &Path) -> Command {
    let mut cmd = folo_cmd();
    cmd.args(["weights", "soup"]).args(inputs).arg("-o").arg(out);
    cmd
}

fn soup_ok(cmd: &mut Command) -> (Vec<Value>, String) {
    let (code, lines, stderr) = run_cmd_json(cmd.arg("--json"));
    assert_eq!(code, 0, "{cmd:?}: {stderr}");
    (lines, stderr)
}

fn soup_err(cmd: &mut Command, exit: i32, want: &str) -> (Vec<Value>, String) {
    let (code, lines, stderr) = run_cmd_json(cmd.arg("--json"));
    assert_eq!((code, lines[0]["error"]["code"].as_str()), (exit, Some(want)), "{cmd:?}: {stderr}");
    (lines, stderr)
}
