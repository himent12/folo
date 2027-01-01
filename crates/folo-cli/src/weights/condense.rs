//! `folo weights condense`: zero-teacher structural condensation for trained `.folo` detectors.

use std::io::Write;
use std::time::Instant;

use folo_nn::io::ModelFile;
use folo_vision::condense::{CondenseOptions, condense_model_file, validate_model_file};
use folo_vision::train::{Reads, check_weights};
use serde_json::json;

use crate::bench::io_err;
use crate::cli::WeightsCondenseArgs;
use crate::engine::{engine_error, weights_error};
use crate::output::{CliError, Out, record_path, usage_err};
use crate::output_file::OutputFile;

const COMMAND: &str = "weights condense";

fn fmt_params(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

pub(super) fn run(args: WeightsCondenseArgs, out: Out) -> Result<(), CliError> {
    let output = &args.output;
    if output.as_os_str().is_empty() || output.is_dir() {
        return Err(usage_err("--output must be a file path"));
    }

    let opts = CondenseOptions {
        sparse_layers: args.sparse_layers,
        sparse_k: args.sparse_k,
        fdr_loops: args.fdr_loops,
        drop_o2o: args.drop_o2o,
        fuse_bn: args.fuse_bn,
        dtype: args.dtype.map(Into::into),
    };
    opts.validate().map_err(|e| engine_error(COMMAND, e))?;

    let input = super::resolve(&args.model)?;
    let file = ModelFile::open(&input).map_err(|e| weights_error(COMMAND, &input, e))?;
    check_weights(&input, file.as_folo_file(), Reads::Averaged).map_err(|e| engine_error(COMMAND, e))?;
    validate_model_file(&file, &opts).map_err(|e| engine_error(COMMAND, e))?;
    let started = Instant::now();

    let mut report_slot = None;
    let protected = [Some(input.as_path())];
    OutputFile::write_explicit(COMMAND, output, args.overwrite, &protected, |w| {
        let (bytes, report) = condense_model_file(&file, &opts).map_err(|e| engine_error(COMMAND, e))?;
        w.write_all(&bytes).map_err(|e| io_err(format!("{}: {e}", record_path(output))))?;
        report_slot = Some(report);
        Ok(())
    })?;
    drop(file);

    let report = report_slot.expect("write_explicit succeeded");
    let seconds = started.elapsed().as_secs_f64();
    out.record(&json!({
        "event": "done",
        "input": record_path(&input),
        "output": record_path(output),
        "arch": report.arch,
        "before_params": report.before_params,
        "after_params": report.after_params,
        "before_bytes": report.before_bytes,
        "after_bytes": report.after_bytes,
        "fused": report.fused,
        "dtype": report.dtype,
        "operations": report.operations,
        "stripped_tables": report.stripped_tables,
        "seconds": seconds,
    }));

    let mut msg = format!(
        "Condensed {} → {} ({} → {} params, {:.2} MB → {:.2} MB, {}, {}, {:.2}s)\n  ops: {}",
        report.arch,
        record_path(output),
        fmt_params(report.before_params),
        fmt_params(report.after_params),
        report.before_bytes as f64 / 1e6,
        report.after_bytes as f64 / 1e6,
        if report.fused { "fused" } else { "unfused" },
        report.dtype,
        seconds,
        report.operations.join(", "),
    );
    if !report.stripped_tables.is_empty() {
        msg.push_str(&format!("\n  stripped tables: {}", report.stripped_tables.join(", ")));
    }
    out.human(msg);
    Ok(())
}
