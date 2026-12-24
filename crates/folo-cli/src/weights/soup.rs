//! `folo weights soup`: weighted linear averaging of two or more compatible `.folo` files.

use std::path::PathBuf;
use std::time::Instant;

use folo_api::json;
use folo_nn::io::{SoupOptions, soup_files};
use serde_json::json;

use crate::bench::{io_err, rt_err, usage_err};
use crate::cli::WeightsSoupArgs;
use crate::output::{CliError, Out};

pub fn soup(args: WeightsSoupArgs, out: Out) -> Result<(), CliError> {
    if args.inputs.len() < 2 {
        return Err(usage_err(format!(
            "model soup requires at least 2 input .folo files, got {}",
            args.inputs.len()
        ))
        .hint("pass two or more compatible checkpoints or weights files: `folo weights soup a.folo b.folo -o soup.folo`"));
    }
    if args.output.as_os_str().is_empty() {
        return Err(usage_err("--output path must not be empty"));
    }
    if args.output.is_dir() {
        return Err(usage_err(format!(
            "{} is a directory, not an output .folo file",
            json::path(&args.output)
        )));
    }

    let raw_weights: Vec<f32> = match args.weights {
        Some(ws) => {
            if ws.len() != args.inputs.len() {
                return Err(usage_err(format!(
                    "--weights has {} value(s), but {} input files were given",
                    ws.len(),
                    args.inputs.len()
                ))
                .hint("pass one positive weight per input file, e.g. `--weights 0.6,0.4`"));
            }
            for &w in &ws {
                if !w.is_finite() || w <= 0.0 {
                    return Err(usage_err(format!("--weights values must be finite and > 0, got {w}")));
                }
            }
            ws
        }
        None => vec![1.0; args.inputs.len()],
    };

    let mut resolved = Vec::with_capacity(args.inputs.len());
    for input in &args.inputs {
        resolved.push(super::resolve(input)?);
    }

    if let Some(parent) = args.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| io_err(format!("cannot create {}: {e}", json::path(parent))))?;
    }

    let weighted_inputs: Vec<(PathBuf, f32)> = resolved.iter().cloned().zip(raw_weights).collect();
    let opts = SoupOptions { use_ema: !args.no_ema, fuse_bn: args.fuse_bn };

    let started = Instant::now();
    let summary = soup_files(&weighted_inputs, &args.output, &opts).map_err(|e| match e {
        folo_nn::Error::Io { path, source } => io_err(format!("{path}: {source}")),
        other => rt_err("invalid_weights", other.to_string()),
    })?;
    let elapsed = started.elapsed().as_secs_f64();

    let resolved_paths: Vec<String> = resolved.iter().map(json::path).collect();
    let source_names: Vec<&'static str> = summary.sources.iter().map(|s| s.as_str()).collect();
    out.record(&json!({
        "event": "done",
        "path": json::path(&summary.output),
        "inputs": resolved_paths,
        "weights": summary.weights,
        "sources": source_names,
        "arch": summary.arch,
        "task": summary.task.as_str(),
        "tensors": summary.tensors_written,
        "float_tensors": summary.float_tensors,
        "non_float_tensors": summary.non_float_tensors,
        "use_ema": opts.use_ema,
        "fused": summary.fused,
        "bytes": summary.bytes,
        "seconds": elapsed,
    }));

    let parts: Vec<String> = resolved
        .iter()
        .zip(&summary.weights)
        .zip(&summary.sources)
        .map(|((p, w), src)| format!("{} ({:.3}, {})", json::path(p), w, src.as_str()))
        .collect();
    out.human(format!(
        "Souped {} models → {} ({}, {}, {} tensors, {:.1} MB in {:.2}s)\n  inputs: {}",
        resolved.len(),
        json::path(&summary.output),
        summary.arch,
        if summary.fused { "fused" } else { "unfused" },
        summary.tensors_written,
        summary.bytes as f64 / 1e6,
        elapsed,
        parts.join(" + "),
    ));
    Ok(())
}
