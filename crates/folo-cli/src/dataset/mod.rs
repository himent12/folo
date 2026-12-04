//! `folo dataset check | stats | synth | convert | split | merge | filter | export`, on top of folo-data.

mod check;
mod export;
mod filter;
mod merge;
mod split;
pub(crate) mod synth;

use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use folo_api::json;
use folo_data::{DataError, DatasetStats, Format, Histogram, LoadedDataset, OpenOptions};
use serde_json::{Value, json};

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::{ConvertArgs, DatasetCommand, FormatArg, StatsArgs, TargetFormatArg};
use crate::output::{CliError, Out};

pub fn run(cmd: DatasetCommand, out: Out) -> Result<(), CliError> {
    match cmd {
        DatasetCommand::Check(a) => check::check(a, out),
        DatasetCommand::Stats(a) => stats(a, out),
        DatasetCommand::Synth(a) => synth::synth(a, out),
        DatasetCommand::Convert(a) => convert(a, out),
        DatasetCommand::Split(a) => split::split(a, out),
        DatasetCommand::Merge(a) => merge::merge(a, out),
        DatasetCommand::Filter(a) => filter::filter(a, out),
        DatasetCommand::Export(a) => export::export(a, out),
    }
}

pub(crate) fn format_of(f: FormatArg) -> Format {
    match f {
        FormatArg::Auto => Format::Auto,
        FormatArg::Yolo => Format::Yolo,
        FormatArg::Coco => Format::Coco,
        FormatArg::Voc => Format::Voc,
    }
}

pub(super) fn target_format_of(f: TargetFormatArg) -> Format {
    match f {
        TargetFormatArg::Yolo => Format::Yolo,
        TargetFormatArg::Coco => Format::Coco,
        TargetFormatArg::Voc => Format::Voc,
    }
}

pub(super) fn format_name(f: Format) -> &'static str {
    match f {
        Format::Auto => "auto",
        Format::Yolo => "yolo",
        Format::Coco => "coco",
        Format::Voc => "voc",
    }
}

pub(super) fn data_error(e: DataError, path: &Path) -> CliError {
    use std::io::ErrorKind;
    match e {
        DataError::Io { source, .. } if source.kind() == ErrorKind::NotFound => {
            if let Some(detail) = check::dangling_link_message(path) {
                return not_found_err("path_not_found", format!("{}: {detail}", json::path(path)))
                    .hint("fix the symlink target or pass the real dataset path");
            }
            not_found_err("path_not_found", format!("{} does not exist", json::path(path)))
                .hint("pass a dataset folder, a data.yaml, a COCO instances .json or a Pascal VOC .xml")
        }
        DataError::Io { source, .. } if source.kind() == ErrorKind::AlreadyExists => output_exists(path, true),
        DataError::Io { source, .. } if source.kind() == ErrorKind::DirectoryNotEmpty => output_exists(path, false),
        e @ DataError::Unfinished(_) => rt_err("dataset_unfinished", e.to_string()).hint(folo_data::unfinished::HINT),
        DataError::Format(m) if m.starts_with(folo_data::UNDETECTED) => rt_err("unknown_format", m).hint(
            "expected data.yaml or images/ + labels/ (YOLO), annotations/instances_*.json (COCO), or Annotations/*.xml + JPEGImages/ (Pascal VOC)",
        ),
        DataError::Format(m) => rt_err("invalid_dataset", m),
        DataError::Config(m) => usage_err(m).hint("see `folo dataset <command> --help`"),
        e => io_err(e.to_string()),
    }
}

pub(super) fn output_data_error(e: DataError, out_dir: &Path) -> CliError {
    match e {
        DataError::Io { path: err_path, source } if source.kind() == std::io::ErrorKind::NotFound => {
            if err_path.starts_with(out_dir) || out_dir.starts_with(&err_path) {
                not_found_err("path_not_found", format!("cannot create {}: {source}", json::path(&err_path)))
                    .hint("check that the output drive and parent path exist and are writable")
            } else {
                not_found_err("path_not_found", format!("{} does not exist", json::path(&err_path)))
                    .hint("an input file disappeared while writing; run `folo dataset check` on the input")
            }
        }
        other => data_error(other, out_dir),
    }
}

pub(super) fn write_dataset_error(e: DataError, out_dir: &Path) -> CliError {
    match e {
        DataError::Config(m) => rt_err("invalid_dataset", m),
        e => output_data_error(e, out_dir),
    }
}

/// Canonical path of `p`, resolving each existing prefix via the filesystem before applying subsequent `..`.
pub(crate) fn canonical_target(p: &Path) -> Option<PathBuf> {
    let p = if p.as_os_str().is_empty() { Path::new(".") } else { p };
    let abs = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let (mut cur, mut missing) = (PathBuf::new(), false);
    let recanon = |cur: &mut PathBuf, missing: &mut bool| match std::fs::canonicalize(&*cur) {
        Ok(canon) => (*cur, *missing) = (canon, false),
        Err(_) => *missing = true,
    };
    for c in abs.components() {
        match c {
            Component::CurDir => {}
            Component::Normal(p) if p == "." => {}
            Component::Prefix(prefix) => cur.push(prefix.as_os_str()),
            Component::RootDir => {
                cur.push(Component::RootDir);
                recanon(&mut cur, &mut missing);
            }
            Component::ParentDir | Component::Normal(_) if c.as_os_str() == ".." => {
                let _ = cur.pop();
                recanon(&mut cur, &mut missing);
            }
            Component::Normal(part) => {
                cur.push(part);
                if !missing {
                    recanon(&mut cur, &mut missing);
                }
            }
            Component::ParentDir => unreachable!(),
        }
    }
    if cur.as_os_str().is_empty() || (missing && !cur.ancestors().skip(1).any(Path::exists)) {
        return None;
    }
    Some(cur)
}

/// Refuses an output folder inside (or containing) the input dataset or any of its source folders.
pub(super) fn check_convert_output_outside(
    output: &Path,
    input: &Path,
    ds: &LoadedDataset,
) -> Result<(), CliError> {
    let Some(dir) = canonical_target(output) else { return Ok(()) };
    let input_dir = if input.is_dir() {
        input.to_path_buf()
    } else {
        let abs = folo_data::paths::normalize(input);
        abs.parent().map_or(abs.clone(), Path::to_path_buf)
    };
    let mut dirs: Vec<(&Path, PathBuf)> = ds
        .sources
        .iter()
        .map(PathBuf::as_path)
        .chain([ds.root.as_path(), input_dir.as_path()])
        .filter(|p| p.is_dir())
        .filter_map(|p| std::fs::canonicalize(p).ok().map(|c| (p, c)))
        .collect();
    dirs.sort_by_key(|(_, c)| std::cmp::Reverse(c.components().count()));
    let out_shown = json::path(output);
    for (raw, src) in dirs {
        let src_shown = json::path(raw);
        let msg = if dir.starts_with(&src) {
            let rel = if dir == src { "is" } else { "is inside" };
            format!(
                "output {out_shown} {rel} the input dataset folder {src_shown}: writing into the input would mix output files into it"
            )
        } else if src.starts_with(&dir) {
            format!(
                "the input dataset folder {src_shown} is inside output {out_shown}: pick a separate output folder"
            )
        } else {
            continue;
        };
        return Err(usage_err(msg).hint("pick an output folder outside the input dataset"));
    }
    Ok(())
}

pub(super) fn ensure_empty_output(dir: &Path) -> Result<(), CliError> {
    let busy = if dir.is_dir() {
        std::fs::read_dir(dir).map(|mut rd| rd.next().is_some()).unwrap_or(true)
    } else {
        dir.exists() || std::fs::symlink_metadata(dir).is_ok()
    };
    if busy {
        return Err(output_exists(dir, dir.join(folo_data::unfinished::MARKER).exists()));
    }
    Ok(())
}

pub(super) fn output_exists(dir: &Path, unfinished: bool) -> CliError {
    rt_err("output_exists", format!("{} exists and is not an empty folder", json::path(dir))).hint(
        if unfinished { folo_data::unfinished::HINT } else { "pick a new folder, or delete this one first" },
    )
}

pub(super) fn rel(p: &Path, root: &Path) -> String {
    folo_data::paths::relative_to(p, root)
}

pub(super) fn splits_json(s: [usize; 3]) -> Value {
    json!({ "train": s[0], "val": s[1], "test": s[2] })
}

pub(super) fn warn_skipped(skipped: usize, input: &Path, out: Out) {
    if skipped > 0 {
        out.human(format!(
            "  {skipped} image(s) were skipped (unreadable or broken labels); {}",
            json::cli_command("run `folo dataset check {dataset}`", &[("dataset", input)])
        ));
    }
}

pub(super) fn open(path: &Path, format: Format) -> Result<LoadedDataset, CliError> {
    folo_data::open_with(path, &OpenOptions { format, verify_images: true }).map_err(|e| data_error(e, path))
}

/// Shared opening, split-manifest validation, output-containment check, and empty-output check for write commands.
pub(super) fn open_for_write(
    input: &Path,
    from: FormatArg,
    out_dir: &Path,
    canonical_out: bool,
) -> Result<(LoadedDataset, PathBuf, usize), CliError> {
    let ds = open(input, format_of(from))?;
    check_split_manifests(&ds, input)?;
    check_convert_output_outside(out_dir, input, &ds)?;
    let write_out = if canonical_out {
        canonical_target(out_dir)
            .map(|p| PathBuf::from(json::path(&p)))
            .unwrap_or_else(|| folo_data::paths::normalize(out_dir))
    } else {
        out_dir.to_path_buf()
    };
    ensure_empty_output(&write_out)?;
    let skipped = ds.report.skipped_images() + ds.report.skipped_label_images();
    Ok((ds, write_out, skipped))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_dataset_record(
    input: &Path,
    output: &Path,
    from: Format,
    to: Format,
    classes: &[String],
    splits: [usize; 3],
    boxes: usize,
    skipped: usize,
    secs: f64,
) -> Value {
    json!({
        "input": json::path(input),
        "output": json::path(output),
        "from": format_name(from),
        "to": format_name(to),
        "classes": classes,
        "splits": splits_json(splits),
        "boxes": boxes,
        "skipped_images": skipped,
        "seconds": secs,
    })
}

// ---- stats -------------------------------------------------------------------------------------------------------

fn stats(args: StatsArgs, out: Out) -> Result<(), CliError> {
    let ds = open(&args.path, format_of(args.format))?;
    let stats = ds.stats();
    let name = crate::engine::dataset_name(&args.path);
    out.record(&json!({
        "name": name, "path": json::path(&args.path), "root": json::path(&ds.root),
        "format": format_name(ds.format), "classes": ds.classes, "splits": splits_json(ds.split_sizes()),
        "skipped_images": ds.report.skipped_images(), "stats": stats,
    }));
    for line in stats_table(&name, &ds, &stats) {
        out.human(line);
    }
    Ok(())
}

const BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

fn sparkline(values: &[u64]) -> String {
    let max = values.iter().copied().max().unwrap_or(0);
    values
        .iter()
        .map(|&v| if v == 0 || max == 0 { BLOCKS[0] } else { BLOCKS[((v * 7).div_ceil(max)) as usize] })
        .collect()
}

fn bar(v: u64, max: u64, width: usize) -> String {
    const PARTS: [char; 8] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'];
    if v == 0 || max == 0 {
        return String::new();
    }
    let eighths = ((v as f64 / max as f64) * (width * 8) as f64).round().max(1.0) as usize;
    let mut s = "█".repeat(eighths / 8);
    if !eighths.is_multiple_of(8) {
        s.push(PARTS[eighths % 8]);
    }
    s
}

fn hist_rows(h: &Histogram, label: impl Fn(f64, f64, bool) -> String) -> Vec<String> {
    let (max, total, n) = (h.counts.iter().copied().max().unwrap_or(0), h.total().max(1), h.counts.len());
    h.counts
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            format!(
                "  {:<13} {:>8}  {:>5.1}%  {}",
                label(h.edges[i], h.edges[i + 1], i + 1 == n),
                c,
                100.0 * c as f64 / total as f64,
                bar(c, max, 30)
            )
        })
        .collect()
}

const MAX_CLASS_NAME_CHARS: usize = 24;

fn truncate_class_name(name: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if name.chars().count() <= max_chars {
        return name.to_string();
    }
    format!("{}…", name.chars().take(max_chars - 1).collect::<String>())
}

fn stats_table(name: &str, ds: &LoadedDataset, s: &DatasetStats) -> Vec<String> {
    let [train, val, test] = ds.split_sizes();
    let skipped = match ds.report.skipped_images() {
        0 => String::new(),
        n => format!("   unreadable images {n}"),
    };
    let mut l = vec![
        format!("{name}  ({}, {})", format_name(ds.format), json::path(&ds.root)),
        format!(
            "images   {} (train {train} · val {val} · test {test})   boxes {}   empty {}   broken labels {}{skipped}",
            train + val + test,
            s.boxes,
            s.empty_images,
            s.broken_labels
        ),
        String::new(),
    ];
    let (max, total) = (s.class_counts.iter().copied().max().unwrap_or(0), s.boxes.max(1));
    const SHOWN: usize = 40;
    let mut order: Vec<usize> = (0..s.class_counts.len()).collect();
    if order.len() > SHOWN {
        order.sort_by_key(|&i| std::cmp::Reverse(s.class_counts[i]));
    }
    let idx_w = s.class_counts.len().saturating_sub(1).to_string().len().max(2);
    let shown: Vec<(usize, String)> = order
        .iter()
        .take(SHOWN)
        .map(|&i| {
            let label = ds.classes.get(i).map_or_else(
                || truncate_class_name(&format!("class{i}"), MAX_CLASS_NAME_CHARS),
                |name| truncate_class_name(name, MAX_CLASS_NAME_CHARS),
            );
            (i, label)
        })
        .collect();
    let w = shown.iter().map(|(_, n)| n.chars().count()).max().unwrap_or(5).clamp(5, MAX_CLASS_NAME_CHARS);
    l.push(format!("  {:>idx_w$}  {:<w$} {:>8}  {:>6}", "id", "class", "boxes", "share"));
    for (i, label) in shown {
        let c = s.class_counts[i];
        l.push(format!(
            "  {i:>idx_w$}  {label:<w$} {c:>8}  {:>5.1}%  {}",
            100.0 * c as f64 / total as f64,
            bar(c, max, 30)
        ));
    }
    if order.len() > SHOWN {
        l.push(format!("  ... {} more classes (--json lists all)", order.len() - SHOWN));
    }
    l.push(String::new());
    l.push(format!("box size  sqrt(box area / image area)   {}", sparkline(&s.box_size_hist.counts)));
    l.extend(hist_rows(&s.box_size_hist, |a, b, last| {
        if last { format!("≥ {a:.2}") } else { format!("{a:.2} – {b:.2}") }
    }));
    l.push(String::new());
    l.push(format!("boxes per image   {}", sparkline(&s.boxes_per_image_hist.counts)));
    l.extend(hist_rows(&s.boxes_per_image_hist, |a, b, last| {
        let (a, b) = (a as u64, b as u64);
        if last {
            format!("≥ {a}")
        } else if b == a + 1 {
            format!("{a}")
        } else {
            format!("{a} – {}", b - 1)
        }
    }));
    l
}

// ---- convert & split manifest checks -----------------------------------------------------------------------------

fn is_confirmed_coco_annotation(path: &Path, input: &Path, root: &Path) -> bool {
    const DIRS: [&str; 5] = ["annotations", "train", "val", "valid", "test"];
    if input.is_file()
        || DIRS.iter().any(|s| path == root.join(s) || path.parent() == Some(root.join(s).as_path()))
    {
        return true;
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    name.starts_with("instances") || name == "_annotations.coco.json"
}

/// Fails if whole COCO annotation files or Pascal VOC `ImageSets/Main/*.txt` split manifests could not be read.
pub(super) fn check_split_manifests(ds: &LoadedDataset, input: &Path) -> Result<(), CliError> {
    let mut bad: Vec<(PathBuf, String)> = match ds.format {
        Format::Coco => {
            let mut v: Vec<_> = ds
                .report
                .issues
                .iter()
                .filter(|i| {
                    i.kind == folo_data::IssueKind::BrokenLabel
                        && (i.message.starts_with("invalid JSON:")
                            || (i.message == "no `images` array: not a COCO file"
                                && is_confirmed_coco_annotation(&i.path, input, &ds.root)))
                })
                .map(|i| (i.path.clone(), i.message.clone()))
                .collect();
            if !input.is_file() {
                v.extend(
                    check::coco_dangling_annotation_links(&ds.root)
                        .into_iter()
                        .filter(|(p, _)| is_confirmed_coco_annotation(p, input, &ds.root)),
                );
            }
            v
        }
        Format::Voc => {
            let mut v: Vec<_> = ds
                .report
                .issues
                .iter()
                .filter(|i| {
                    i.kind == folo_data::IssueKind::Other
                        && i.message.starts_with("cannot read ImageSets split file:")
                })
                .map(|i| (i.path.clone(), i.message.clone()))
                .collect();
            if let Some(dir) = ["ImageSets/Main", "imagesets/main", "ImageSets/main", "imagesets/Main"]
                .iter()
                .map(|r| ds.root.join(r))
                .find(|d| d.is_dir())
            {
                for name in ["train.txt", "val.txt", "trainval.txt", "test.txt"] {
                    let p = dir.join(name);
                    if let Some(msg) = check::dangling_link_message(&p) {
                        v.push((p, msg));
                    }
                }
            }
            v
        }
        _ => Vec::new(),
    };
    if bad.is_empty() {
        return Ok(());
    }
    let (first_path, first_msg) = bad.remove(0);
    let mut msg = format!("{}: {first_msg}", rel(&first_path, &ds.root));
    if !bad.is_empty() {
        msg.push_str(&format!(" (+{} more unreadable split file(s))", bad.len()));
    }
    Err(rt_err("invalid_dataset", msg).hint(json::cli_command(
        "fix the corrupt annotation or split file; run `folo dataset check {dataset}` to inspect all issues",
        &[("dataset", input)],
    )))
}

fn convert(args: ConvertArgs, out: Out) -> Result<(), CliError> {
    let to = target_format_of(args.to);
    let (ds, _, skipped) = open_for_write(&args.input, args.from, &args.output, false)?;
    let t0 = Instant::now();
    let done = folo_data::convert::convert(&ds, &args.output, to)
        .map_err(|e| write_dataset_error(e, &args.output))?;
    let secs = t0.elapsed().as_secs_f64();
    out.record(&write_dataset_record(
        &args.input,
        &done.root,
        ds.format,
        to,
        &ds.classes,
        done.splits,
        done.boxes,
        skipped,
        secs,
    ));
    let [train, val, test] = done.splits;
    out.human(format!(
        "converted {} {} → {} at {} ({train} train / {val} val / {test} test images, {} boxes) in {secs:.1}s",
        format_name(ds.format),
        json::path(&args.input),
        format_name(to),
        json::path(&done.root),
        done.boxes
    ));
    warn_skipped(skipped, &args.input, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::ExitCode;

    #[test]
    fn sparklines_and_bars() {
        assert_eq!((sparkline(&[0, 1, 7, 14]), sparkline(&[0, 0])), ("▁▂▅█".into(), "▁▁".into()));
        assert_eq!(
            (bar(0, 10, 4), bar(10, 10, 4), bar(1, 1000, 4), bar(5, 10, 3)),
            ("".into(), "████".into(), "▏".into(), "█▌".into())
        );
        assert_eq!(rel(Path::new("/d/x/images/a.jpg"), Path::new("/d/x")), "images/a.jpg");
    }

    #[test]
    fn truncate_class_name_marks_long_labels_with_ellipsis() {
        assert_eq!(
            (truncate_class_name("circle", 24), truncate_class_name(&"a".repeat(24), 24)),
            ("circle".into(), "a".repeat(24))
        );
        let t = truncate_class_name("industrial_safety_helmet_yellow", 24);
        assert_eq!((t.chars().count(), t.as_str()), (24, "industrial_safety_helme…"));
        assert_eq!(
            (
                truncate_class_name("héllo_wörld", 5),
                truncate_class_name("abc", 1),
                truncate_class_name("abc", 0)
            ),
            ("héll…".into(), "…".into(), "".into())
        );
    }

    #[test]
    fn output_data_error_gives_output_hint_for_missing_output_path_and_input_hint_for_missing_input() {
        let out_dir = Path::new("Z:/no-such-drive/out");
        let missing = |p: PathBuf| DataError::Io {
            path: p,
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "not found"),
        };
        let err = output_data_error(missing(out_dir.to_path_buf()), out_dir);
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::NotFound, "path_not_found"));
        let hint = err.hint.as_deref().unwrap_or("");
        assert!(hint.contains("output") && !hint.contains("data.yaml"), "{hint}");

        let err = output_data_error(missing(PathBuf::from("ds/images/train/a.png")), out_dir);
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::NotFound, "path_not_found"));
        assert!(
            err.message.contains("ds/images/train/a.png")
                && err.hint.as_deref().unwrap_or("").contains("input")
        );
    }

    #[test]
    fn confirmed_coco_annotation_distinguishes_splits_from_root_predictions() {
        let root = Path::new("/data/coco");
        for p in [
            "annotations/instances_val.json",
            "val/_annotations.coco.json",
            "instances_val.json",
            "_annotations.coco.json",
            "annotations",
            "val",
        ] {
            assert!(is_confirmed_coco_annotation(&root.join(p), root, root), "{p}");
        }
        for p in ["coco_predictions.json", "extra_annotations.json"] {
            assert!(!is_confirmed_coco_annotation(&root.join(p), root, root), "{p}");
        }
    }
}
