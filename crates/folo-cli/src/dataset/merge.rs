//! `folo dataset merge`: combine one or more datasets into one unified YOLO dataset on `folo_data::write_merged`.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use folo_api::json;
use folo_data::{ClassNormalize, DataError, Format, LoadedDataset, MergeConfig, MergeSplitPolicy};
use serde_json::json;

use crate::bench::rt_err;
use crate::cli::{MergeArgs, MergeSplitArg};
use crate::output::{CliError, ExitCode, Out};

use super::{
    check_convert_output_outside, check_split_manifests, ensure_empty_output, open, output_data_error,
    split::split_config, splits_json,
};

fn invalid_merge(message: impl Into<String>) -> CliError {
    CliError::new(ExitCode::Usage, "invalid_config", message)
        .hint("see `folo describe dataset merge --json` for the accepted flags and ranges")
}

fn parse_class_map(
    remap: &[String],
    drop_class: &[String],
    normalize: ClassNormalize,
) -> Result<HashMap<String, Option<String>>, CliError> {
    let (mut map, mut seen) = (HashMap::new(), HashMap::new());
    for spec in remap {
        let Some((src, dst)) = spec.split_once('=') else {
            return Err(invalid_merge(format!(
                "--remap `{spec}` must have the form `SOURCE=TARGET` (use --drop-class NAME to drop a class)"
            )));
        };
        if src.trim().is_empty() || dst.trim().is_empty() {
            return Err(invalid_merge(format!(
                "--remap `{spec}` must have non-empty SOURCE and TARGET class names"
            )));
        }
        let (norm_src, norm_dst) = (normalize.key(src), Some(normalize.key(dst)));
        if let Some(prev) = seen.insert(norm_src, norm_dst.clone())
            && prev != norm_dst
        {
            return Err(invalid_merge(format!("--remap specifies conflicting targets for class `{src}`")));
        }
        map.insert(src.to_string(), Some(dst.to_string()));
    }
    for name in drop_class {
        if name.trim().is_empty() {
            return Err(invalid_merge("--drop-class name must not be empty"));
        }
        if let Some(Some(dst)) = seen.insert(normalize.key(name), None) {
            return Err(invalid_merge(format!(
                "class `{name}` cannot be both remapped to `{dst}` and dropped with --drop-class"
            )));
        }
        map.insert(name.clone(), None);
    }
    Ok(map)
}

fn build_merge_config(args: &MergeArgs) -> Result<MergeConfig, CliError> {
    if args.inputs.is_empty() {
        return Err(invalid_merge("merge requires at least one input dataset"));
    }
    if !args.prefix.is_empty() && args.prefix.len() != args.inputs.len() {
        return Err(invalid_merge(format!(
            "--prefix count ({}) must match the number of input datasets ({})",
            args.prefix.len(),
            args.inputs.len()
        )));
    }
    let splits = match args.splits {
        MergeSplitArg::Preserve | MergeSplitArg::PoolToTrain => {
            if args.val.is_some() || args.test.is_some() {
                return Err(invalid_merge("--val and --test only apply with `--splits stratified`"));
            }
            if args.splits == MergeSplitArg::Preserve {
                MergeSplitPolicy::Preserve
            } else {
                MergeSplitPolicy::PoolToTrain
            }
        }
        MergeSplitArg::Stratified => {
            let val =
                args.val.ok_or_else(|| invalid_merge("`--splits stratified` requires `--val <RATIO>`"))?;
            MergeSplitPolicy::Stratified(split_config(val, args.test.unwrap_or(0.0), args.seed)?)
        }
    };
    let normalize: ClassNormalize = args.normalize.into();
    Ok(MergeConfig {
        normalize,
        class_map: parse_class_map(&args.remap, &args.drop_class, normalize)?,
        drop_unmapped: args.drop_unmapped,
        drop_empty_images: args.drop_empty_images,
        splits,
        collisions: args.collisions.into(),
        source_prefixes: args.prefix.clone(),
    })
}

fn find_unmatched_rules(
    datasets: &[LoadedDataset],
    remap: &[String],
    drop_class: &[String],
    normalize: ClassNormalize,
) -> (Vec<String>, Vec<String>) {
    let known: HashSet<String> =
        datasets.iter().flat_map(|ds| ds.classes.iter()).map(|c| normalize.key(c)).collect();
    let collect = |items: Vec<&str>| {
        let mut seen = HashSet::new();
        items
            .into_iter()
            .filter(|s| {
                let key = normalize.key(s);
                !known.contains(&key) && seen.insert(key)
            })
            .map(str::to_string)
            .collect()
    };
    (
        collect(remap.iter().filter_map(|s| s.split_once('=').map(|(src, _)| src)).collect()),
        collect(drop_class.iter().map(String::as_str).collect()),
    )
}

pub(super) fn merge(args: MergeArgs, out: Out) -> Result<(), CliError> {
    let cfg = build_merge_config(&args)?;
    let (mut datasets, mut skipped) = (Vec::with_capacity(args.inputs.len()), 0usize);
    for input in &args.inputs {
        let ds = open(input, Format::Auto)?;
        check_split_manifests(&ds, input)?;
        check_convert_output_outside(&args.out, input, &ds)?;
        skipped += ds.report.skipped_images() + ds.report.skipped_label_images();
        datasets.push(ds);
    }
    ensure_empty_output(&args.out)?;
    let (unmatched_remaps, unmatched_drops) =
        find_unmatched_rules(&datasets, &args.remap, &args.drop_class, cfg.normalize);
    let refs: Vec<&LoadedDataset> = datasets.iter().collect();
    let t0 = Instant::now();
    let report = folo_data::write_merged(&refs, &args.out, &cfg).map_err(|e| match e {
        DataError::Config(m) if m.contains("nothing to merge") || m.contains("only has test images") => {
            rt_err("invalid_dataset", m)
        }
        DataError::Config(m) => invalid_merge(m),
        e => output_data_error(e, &args.out),
    })?;
    let secs = t0.elapsed().as_secs_f64();
    let mut rec = json!({
        "inputs": args.inputs.iter().map(json::path).collect::<Vec<_>>(),
        "output": json::path(&report.root), "format": "yolo", "classes": report.classes,
        "splits": splits_json(report.splits), "boxes": report.boxes,
        "renamed_collisions": report.renamed_collisions, "skipped_images": skipped, "seconds": secs,
    });
    if !unmatched_remaps.is_empty() {
        rec["unmatched_remaps"] = json!(unmatched_remaps);
    }
    if !unmatched_drops.is_empty() {
        rec["unmatched_drops"] = json!(unmatched_drops);
    }
    out.record(&rec);
    let [train, val, test] = report.splits;
    out.human(format!(
        "merged {} dataset(s) → {} ({train} train / {val} val / {test} test images, {} classes, {} boxes, {} renamed collision(s)) in {secs:.1}s",
        args.inputs.len(), json::path(&report.root), report.classes.len(), report.boxes, report.renamed_collisions,
    ));
    if !unmatched_remaps.is_empty() {
        out.human(format!(
            "  warning: unmatched --remap source class(es) not found in inputs: {}",
            unmatched_remaps.join(", ")
        ));
    }
    if !unmatched_drops.is_empty() {
        out.human(format!(
            "  warning: unmatched --drop-class name(s) not found in inputs: {}",
            unmatched_drops.join(", ")
        ));
    }
    if skipped > 0 {
        out.human(format!("  {skipped} image(s) were skipped across inputs (unreadable or broken labels); run `folo dataset check` on each input"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn build_merge_config_validates_flags_upfront() {
        let parse = |cmd: &str| {
            let crate::cli::Command::Dataset(crate::cli::DatasetCommand::Merge(m)) =
                crate::cli::Cli::try_parse_from(cmd.split_whitespace()).unwrap().command
            else {
                panic!()
            };
            m
        };
        let ok = build_merge_config(&parse(
            "folo dataset merge a b --out out --remap auto=car --drop-class junk --splits stratified --val 0.2 --prefix d1,d2",
        ))
        .unwrap();
        assert_eq!(
            (ok.class_map.get("auto"), ok.class_map.get("junk"), &ok.source_prefixes),
            (Some(&Some("car".into())), Some(&None), &vec!["d1".into(), "d2".into()])
        );

        for cmd in [
            "folo dataset merge a --out out --remap bad",
            "folo dataset merge a --out out --remap car=v --drop-class car",
            "folo dataset merge a --out out --val 0.2",
            "folo dataset merge a --out out --splits stratified",
            "folo dataset merge a b --out out --prefix only_one",
        ] {
            let err = build_merge_config(&parse(cmd)).unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "invalid_config"), "{cmd}");
        }
    }
}
