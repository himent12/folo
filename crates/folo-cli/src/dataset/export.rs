//! `folo dataset export --format coco`: spec-compliant COCO instances JSON export on `folo_data::convert::export_coco`.

use std::time::Instant;

use folo_api::json;
use folo_data::Split;
use folo_data::convert::{CocoExportOptions, CocoImageMode, export_coco};
use serde_json::json;

use crate::cli::{ExportDatasetArgs, ExportDatasetFormatArg};
use crate::output::{CliError, Out};

use super::{format_name, open_for_write, splits_json, write_dataset_error};

fn image_mode_name(mode: CocoImageMode) -> &'static str {
    match mode {
        CocoImageMode::Copy => "copy",
        CocoImageMode::Link => "link",
        CocoImageMode::Reference => "reference",
    }
}

pub(super) fn export(args: ExportDatasetArgs, out: Out) -> Result<(), CliError> {
    let ExportDatasetFormatArg::Coco = args.format;
    let (ds, write_out, skipped) = open_for_write(&args.path, args.from, &args.out, true)?;
    let image_mode: CocoImageMode = args.images.into();
    let opts = CocoExportOptions {
        splits: args.split.iter().copied().map(Split::from).collect(),
        images: image_mode,
        pretty: args.pretty,
        description: args.description.clone(),
    };
    let t0 = Instant::now();
    let report = export_coco(&ds, &write_out, &opts).map_err(|e| write_dataset_error(e, &write_out))?;
    let seconds = t0.elapsed().as_secs_f64();
    let exported_splits: Vec<serde_json::Value> = report
        .exported_splits
        .iter()
        .map(|s| {
            json!({
                "split": s.split.as_str(), "annotation_file": json::path(&s.annotation_file),
                "images": s.images, "annotations": s.annotations, "linked_images": s.linked_images,
                "copied_images": s.copied_images, "referenced_images": s.referenced_images,
            })
        })
        .collect();
    out.record(&json!({
        "input": json::path(&args.path), "output": json::path(&report.root), "from": format_name(ds.format),
        "format": "coco", "images": image_mode_name(report.image_mode), "pretty": args.pretty,
        "classes": ds.classes, "categories": report.categories, "splits": splits_json(report.splits),
        "boxes": report.boxes, "skipped_images": skipped, "exported_splits": exported_splits, "seconds": seconds,
    }));
    let [tr, va, te] = report.splits;
    let mut msg = format!(
        "Exported {} ({}) -> {} as COCO ({}): {} images (train {tr}, val {va}, test {te}), {} boxes, {} categories in {seconds:.2}s",
        json::path(&args.path),
        format_name(ds.format),
        json::path(&report.root),
        image_mode_name(image_mode),
        tr + va + te,
        report.boxes,
        report.categories,
    );
    if skipped > 0 {
        msg.push_str(&format!(" ({skipped} skipped)"));
    }
    for s in &report.exported_splits {
        msg.push_str(&format!(
            "\n  {}: {} ({} images, {} annotations)",
            s.split.as_str(),
            json::path(&s.annotation_file),
            s.images,
            s.annotations
        ));
    }
    out.human(msg);
    Ok(())
}
