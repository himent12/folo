//! `folo dataset filter`: subset filtering by class, split, box area/size, image dims, and empty-image dropping.

use std::collections::HashSet;
use std::time::Instant;

use folo_api::json;
use folo_data::{DataError, FilterConfig, LoadedDataset, Split};
use serde_json::json;

use crate::bench::rt_err;
use crate::cli::{FilterArgs, bounds};
use crate::output::{CliError, ExitCode, Out};

use super::{
    format_name, open_for_write, output_data_error, target_format_of, warn_skipped, write_dataset_error,
    write_dataset_record,
};

fn invalid_filter(message: impl Into<String>) -> CliError {
    CliError::new(ExitCode::Usage, "invalid_config", message)
        .hint("see `folo describe dataset filter --json` for the accepted flags and ranges")
}

fn check_opt_f32(
    pairs: &[(&str, Option<f32>)],
    b: bounds::NumericBounds,
    desc: &str,
) -> Result<(), CliError> {
    for &(flag, val) in pairs {
        if let Some(v) = val
            && !b.contains_f64(f64::from(v))
        {
            return Err(invalid_filter(format!("{flag} must be {desc}, got {v}")));
        }
    }
    Ok(())
}

fn build_filter_config(args: &FilterArgs) -> Result<FilterConfig, CliError> {
    check_opt_f32(
        &[("--min-box-area", args.min_box_area), ("--max-box-area", args.max_box_area)],
        bounds::UNIT_INTERVAL,
        "in 0..=1",
    )?;
    check_opt_f32(
        &[
            ("--min-box-width", args.min_box_width),
            ("--max-box-width", args.max_box_width),
            ("--min-box-height", args.min_box_height),
            ("--max-box-height", args.max_box_height),
        ],
        bounds::NON_NEGATIVE_FLOAT,
        "finite and >= 0",
    )?;
    for (flag, val) in [
        ("--min-image-width", args.min_image_width),
        ("--max-image-width", args.max_image_width),
        ("--min-image-height", args.min_image_height),
        ("--max-image-height", args.max_image_height),
    ] {
        if let Some(v) = val
            && !bounds::POSITIVE_INT.contains_u64(u64::from(v))
        {
            return Err(invalid_filter(format!("{flag} must be at least 1, got {v}")));
        }
    }
    let cfg = FilterConfig {
        include_classes: (!args.include_class.is_empty()).then(|| args.include_class.clone()),
        exclude_classes: args.exclude_class.clone(),
        normalize: args.normalize.into(),
        compact_classes: !args.keep_all_classes,
        splits: (!args.split.is_empty()).then(|| args.split.iter().copied().map(Split::from).collect()),
        min_box_area: args.min_box_area,
        max_box_area: args.max_box_area,
        min_box_width_px: args.min_box_width,
        min_box_height_px: args.min_box_height,
        max_box_width_px: args.max_box_width,
        max_box_height_px: args.max_box_height,
        min_image_width: args.min_image_width,
        min_image_height: args.min_image_height,
        max_image_width: args.max_image_width,
        max_image_height: args.max_image_height,
        probe_image_sizes: false,
        drop_empty_images: args.drop_empty_images,
    };
    cfg.validate().map_err(|e| invalid_filter(e.to_string()))?;
    Ok(cfg)
}

fn find_unmatched_classes(ds_classes: &[String], cfg: &FilterConfig) -> Vec<String> {
    let known: HashSet<String> = ds_classes.iter().map(|c| cfg.normalize.key(c)).collect();
    let mut seen = HashSet::new();
    cfg.include_classes
        .iter()
        .flatten()
        .chain(&cfg.exclude_classes)
        .filter(|name| {
            let key = cfg.normalize.key(name);
            !known.contains(&key) && seen.insert(key)
        })
        .cloned()
        .collect()
}

fn total_images(ds: &LoadedDataset) -> usize {
    Split::ALL.iter().map(|&s| ds.split(s).entries().len()).sum()
}

pub(super) fn filter(args: FilterArgs, out: Out) -> Result<(), CliError> {
    let cfg = build_filter_config(&args)?;
    let (ds, _, skipped) = open_for_write(&args.path, args.from, &args.out, false)?;
    let to = args.to.map_or(ds.format, target_format_of);
    let src_images = total_images(&ds);
    let unmatched = find_unmatched_classes(&ds.classes, &cfg);
    let t0 = Instant::now();
    let filtered = folo_data::filter_dataset(&ds, &cfg).map_err(|e| match e {
        DataError::Config(m) => invalid_filter(m),
        e => output_data_error(e, &args.out),
    })?;
    if total_images(&filtered) == 0 {
        let mut hint = "relax the split, class, box, or image dimension filters".to_string();
        if !unmatched.is_empty() {
            hint.push_str(&format!(" (unmatched class filter(s): {})", unmatched.join(", ")));
        }
        return Err(rt_err(
            "invalid_dataset",
            format!("no images in {} matched the filter (0 of {src_images} kept)", json::path(&args.path)),
        )
        .hint(hint));
    }
    let out_classes = filtered.classes.clone();
    let done = folo_data::convert::convert(&filtered, &args.out, to)
        .map_err(|e| write_dataset_error(e, &args.out))?;
    let secs = t0.elapsed().as_secs_f64();
    let mut rec = write_dataset_record(
        &args.path,
        &done.root,
        ds.format,
        to,
        &out_classes,
        done.splits,
        done.boxes,
        skipped,
        secs,
    );
    if !unmatched.is_empty() {
        rec["unmatched_classes"] = json!(unmatched);
    }
    out.record(&rec);
    let [train, val, test] = done.splits;
    out.human(format!(
        "filtered {} {} → {} at {} ({train} train / {val} val / {test} test images, {} classes, {} boxes) in {secs:.1}s",
        format_name(ds.format), json::path(&args.path), format_name(to), json::path(&done.root), out_classes.len(), done.boxes,
    ));
    if !unmatched.is_empty() {
        out.human(format!(
            "  warning: unmatched class filter(s) not found in dataset: {} (available: {})",
            unmatched.join(", "),
            ds.classes.join(", "),
        ));
    }
    warn_skipped(skipped, &args.path, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn build_filter_config_validates_bounds_upfront() {
        let parse = |extra: &str| {
            let cmd = format!("folo dataset filter ds --out out {extra}");
            let crate::cli::Command::Dataset(crate::cli::DatasetCommand::Filter(f)) =
                crate::cli::Cli::try_parse_from(cmd.split_whitespace()).unwrap().command
            else {
                panic!()
            };
            f
        };
        let ok = build_filter_config(&parse("--include-class circle,square --split train,val --min-box-area 0.01 --max-box-area 0.5 --drop-empty-images")).unwrap();
        assert_eq!(
            (ok.include_classes, ok.splits, ok.drop_empty_images),
            (Some(vec!["circle".into(), "square".into()]), Some(vec![Split::Train, Split::Val]), true)
        );
        for extra in [
            "--min-box-area 1.5",
            "--min-box-area 0.6 --max-box-area 0.2",
            "--min-image-width 0",
            "--min-image-width 640 --max-image-width 320",
        ] {
            let err = build_filter_config(&parse(extra)).unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "invalid_config"), "{extra}");
        }
    }
}
