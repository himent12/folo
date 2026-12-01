//! `folo dataset split`: deterministic multi-label stratified splitting on top of `folo_data::split`.

use std::time::Instant;

use folo_api::json;
use folo_data::SplitConfig;
use serde_json::json;

use crate::cli::{SplitArgs, bounds};
use crate::output::{CliError, ExitCode, Out};

use super::{
    format_name, open_for_write, target_format_of, warn_skipped, write_dataset_error, write_dataset_record,
};

fn invalid_split(message: impl Into<String>) -> CliError {
    CliError::new(ExitCode::Usage, "invalid_config", message)
        .hint("see `folo describe dataset split --json` for the accepted ranges")
}

/// Validates `--val` and `--test` ratios upfront before opening the input dataset.
pub(super) fn split_config(val: f64, test: f64, seed: u64) -> Result<SplitConfig, CliError> {
    for (flag, v) in [("--val", val), ("--test", test)] {
        if !bounds::UNIT_INTERVAL.contains_f64(v) {
            return Err(invalid_split(format!("{flag} must be in 0..=1, got {v}")));
        }
    }
    let used = val + test;
    let train = if !used.is_finite() {
        f64::NAN
    } else if (1.0 - used).abs() <= 1e-12 {
        0.0
    } else {
        1.0 - used
    };
    if !train.is_finite() || train < -1e-6 {
        return Err(CliError::new(
            ExitCode::Usage,
            "invalid_config",
            format!("--val ({val}) + --test ({test}) must not exceed 1.0"),
        )
        .hint("train receives the remainder `1 - val - test`"));
    }
    let cfg = SplitConfig::train_val_test(train.max(0.0), val, test, seed);
    cfg.validate().map_err(|e| invalid_split(e.to_string()))?;
    Ok(cfg)
}

pub(super) fn split(args: SplitArgs, out: Out) -> Result<(), CliError> {
    let cfg = split_config(args.val, args.test, args.seed)?;
    let (ds, _, skipped) = open_for_write(&args.path, args.from, &args.out, false)?;
    let to = args.to.map_or(ds.format, target_format_of);
    let t0 = Instant::now();
    let done =
        folo_data::write_split(&ds, &args.out, to, &cfg).map_err(|e| write_dataset_error(e, &args.out))?;
    let secs = t0.elapsed().as_secs_f64();
    let mut rec = write_dataset_record(
        &args.path,
        &done.root,
        ds.format,
        to,
        &ds.classes,
        done.splits,
        done.boxes,
        skipped,
        secs,
    );
    rec["ratios"] = json!({ "train": cfg.train, "val": cfg.val, "test": cfg.test });
    rec["seed"] = json!(cfg.seed);
    out.record(&rec);
    let [train, val, test] = done.splits;
    out.human(format!(
        "split {} {} → {} at {} ({train} train / {val} val / {test} test images, {} boxes, seed {}) in {secs:.1}s",
        format_name(ds.format), json::path(&args.path), format_name(to), json::path(&done.root), done.boxes, cfg.seed
    ));
    warn_skipped(skipped, &args.path, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_config_validates_ratios_upfront() {
        let two = split_config(0.2, 0.0, 42).unwrap();
        assert!((two.train - 0.8).abs() < 1e-12 && (two.val, two.test, two.seed) == (0.2, 0.0, 42));
        assert!((split_config(0.2, 0.1, 7).unwrap().train - 0.7).abs() < 1e-12);
        assert_eq!(
            (split_config(1.0, 0.0, 0).unwrap().train, split_config(0.7, 0.3, 0).unwrap().train),
            (0.0, 0.0)
        );
        for (val, test) in [(-0.1, 0.0), (1.1, 0.0), (0.2, -0.1), (0.2, 1.1), (0.6, 0.5), (f64::NAN, 0.0)] {
            let err = split_config(val, test, 0).unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "invalid_config"), "{val}/{test}");
        }
    }
}
