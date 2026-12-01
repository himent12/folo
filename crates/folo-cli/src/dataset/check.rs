//! `folo dataset check`: dataset diagnostics, dangling symlink detection, and COCO declared-vs-actual dimension
//! reconciliation on top of `folo_data::check::check`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_api::json;
use folo_data::check::{CheckIssue, CheckKind, CheckOptions, CheckReport, Severity};
use folo_data::{
    AuditOptions, DEFAULT_DHASH_THRESHOLD, Format, IssueKind, OpenOptions, PerceptualImageRef, Split,
};
pub(super) use folo_server::{
    coco_dangling_annotation_links, dangling_link_message, enrich_dangling_symlinks,
};
use serde_json::{Value, json};

use crate::bench::rt_err;
use crate::cli::{CheckArgs, SeverityArg, bounds};
use crate::output::{CliError, ExitCode, Out};

use super::{data_error, format_name, format_of, rel, splits_json};

pub(super) fn check(args: CheckArgs, out: Out) -> Result<(), CliError> {
    let perceptual_threshold = if args.perceptual || args.dhash_threshold.is_some() {
        let thr = args.dhash_threshold.unwrap_or(DEFAULT_DHASH_THRESHOLD);
        if !bounds::DHASH_THRESHOLD.contains_u64(u64::from(thr)) {
            return Err(CliError::new(
                ExitCode::Usage,
                "invalid_config",
                format!("--dhash-threshold must be in 0..=64, got {thr}"),
            )
            .hint("see `folo describe dataset check --json` for the accepted ranges"));
        }
        Some(thr)
    } else {
        None
    };
    let t0 = Instant::now();
    let opts = CheckOptions { format: format_of(args.format), decode: !args.headers_only };
    let mut report = folo_data::check::check(&args.path, &opts).map_err(|e| data_error(e, &args.path))?;
    if report.format == Format::Coco {
        reconcile_coco_size_mismatches(&args.path, &mut report);
    }
    enrich_dangling_symlinks(&args.path, &mut report);
    let perceptual = perceptual_threshold.map(|thr| append_perceptual_audit(&args.path, &mut report, thr));
    let secs = t0.elapsed().as_secs_f64();
    let (errors, warnings, infos) =
        (report.count(Severity::Error), report.count(Severity::Warning), report.count(Severity::Info));
    let by_kind: serde_json::Map<String, Value> =
        report.counts().into_iter().map(|(k, n)| (k.as_str().to_string(), json!(n))).collect();
    let (json_min, human_min) =
        (args.min_severity.unwrap_or(SeverityArg::Info), args.min_severity.unwrap_or(SeverityArg::Warning));
    let issues: Vec<Value> = report
        .issues
        .iter()
        .filter(|i| severity_allows(json_min, i.severity()))
        .map(|i| {
            let mut v = json!({
                "kind": i.kind, "severity": i.severity(), "file": rel(&i.file, &report.root),
                "line": i.line, "message": i.message,
            });
            if args.fix_dry_run
                && let Some(f) = &i.fix
            {
                v["fix"] = json!(f);
            }
            v
        })
        .collect();
    let mut record = json!({
        "path": json::path(&args.path),
        "root": json::path(&report.root),
        "format": format_name(report.format),
        "classes": report.classes,
        "images": report.images(),
        "splits": splits_json(report.splits),
        "clean": report.is_clean(),
        "min_severity": severity_arg_name(json_min),
        "counts": {
            "error": errors, "warning": warnings, "info": infos, "total": errors + warnings + infos,
            "split_leakage": report.issues.iter().filter(|i| is_split_leakage(i, true) || is_split_leakage(i, false)).count(),
            "by_kind": by_kind,
        },
        "filtered_out": report.issues.len().saturating_sub(issues.len()),
        "issues": issues,
        "seconds": secs,
    });
    if let Some(p) = perceptual {
        record["perceptual"] = p;
    }
    out.record(&record);
    for line in check_lines(&report, args.fix_dry_run, human_min, secs) {
        out.human(line);
    }
    if report.is_clean() {
        return Ok(());
    }
    let hint = if args.fix_dry_run {
        "nothing was changed; the `fix` of each issue says what a cleanup would do"
    } else {
        "see the issues above; --fix-dry-run shows what a cleanup would change"
    };
    Err(rt_err(
        "dataset_issues",
        format!("{} has {errors} error(s) and {warnings} warning(s)", json::path(&args.path)),
    )
    .hint(hint))
}

/// Runs 64-bit `dHash` perceptual near-duplicate detection, appending `DuplicateImage` warnings to `report`.
fn append_perceptual_audit(path: &Path, report: &mut CheckReport, threshold: u32) -> Value {
    let Ok(ds) = folo_data::open_with(path, &OpenOptions { format: report.format, verify_images: false })
    else {
        return json!({ "threshold": threshold, "near_duplicate_groups": 0, "near_duplicate_leakage": 0 });
    };
    let audit = ds.audit_with(&AuditOptions::perceptual(threshold));
    let leak_hashes: HashSet<&str> = audit.near_duplicate_leakage.iter().map(|g| g.dhash.as_str()).collect();
    let push_dups =
        |issues: &mut Vec<CheckIssue>, imgs: &[PerceptualImageRef], message: String, fix: &str| {
            issues.extend(imgs.iter().skip(1).map(|img| CheckIssue {
                kind: CheckKind::DuplicateImage,
                file: img.path.clone(),
                line: None,
                message: message.clone(),
                fix: Some(fix.into()),
            }));
        };
    for g in &audit.near_duplicate_leakage {
        let Some(first) = g.images.first() else { continue };
        let splits: Vec<_> = g.splits.iter().map(|s| s.as_str()).collect();
        let msg = format!(
            "perceptual split leakage ({}, dHash max distance {}): near-duplicate of {}",
            splits.join(", "),
            g.max_distance,
            rel(&first.path, &report.root)
        );
        push_dups(
            &mut report.issues,
            &g.images,
            msg,
            "remove the near-duplicate image from one of the splits to prevent leakage",
        );
    }
    for g in audit.near_duplicate_groups.iter().filter(|g| !leak_hashes.contains(g.dhash.as_str())) {
        let Some(first) = g.images.first() else { continue };
        let msg = format!(
            "perceptual near-duplicate of {} (dHash max distance {})",
            rel(&first.path, &report.root),
            g.max_distance
        );
        push_dups(&mut report.issues, &g.images, msg, "remove or deduplicate the near-duplicate copy");
    }
    json!({
        "threshold": threshold,
        "near_duplicate_groups": audit.near_duplicate_groups.len(),
        "near_duplicate_leakage": audit.near_duplicate_leakage.len(),
    })
}

fn is_split_leakage(i: &CheckIssue, perceptual: bool) -> bool {
    let prefix = if perceptual { "perceptual split leakage (" } else { "split leakage (" };
    i.kind == CheckKind::DuplicateImage && i.message.starts_with(prefix)
}

fn is_coco_size_mismatch(i: &CheckIssue) -> bool {
    i.kind == CheckKind::Other
        && i.message.starts_with("JSON says ")
        && i.message.contains(" but the image is ")
}

/// Reconciles `ZeroSizeBox` and `EmptyImage` issues for COCO images whose declared dimensions disagree with headers.
fn reconcile_coco_size_mismatches(path: &Path, report: &mut CheckReport) {
    let mismatched: HashSet<PathBuf> =
        report.issues.iter().filter(|i| is_coco_size_mismatch(i)).map(|i| i.file.clone()).collect();
    if mismatched.is_empty() {
        return;
    }
    let Ok(ds) = folo_data::open_with(path, &OpenOptions { format: Format::Coco, verify_images: true })
    else {
        return;
    };
    let mut extras: HashMap<PathBuf, Vec<CheckIssue>> = HashMap::new();
    for issue in
        ds.report.issues.iter().filter(|i| i.kind == IssueKind::LabelWarning && mismatched.contains(&i.path))
    {
        extras.entry(issue.path.clone()).or_default().push(CheckIssue {
            kind: CheckKind::ZeroSizeBox,
            file: issue.path.clone(),
            line: None,
            message: issue.message.clone(),
            fix: Some("remove the degenerate annotation".into()),
        });
    }
    for entry in Split::ALL.iter().flat_map(|&s| ds.split(s).entries()) {
        if mismatched.contains(&entry.image) && entry.boxes.is_empty() {
            extras.entry(entry.image.clone()).or_default().push(CheckIssue {
                kind: CheckKind::EmptyImage,
                file: entry.image.clone(),
                line: None,
                message: "no annotations (background image)".into(),
                fix: None,
            });
        }
    }
    let mut out = Vec::with_capacity(report.issues.len());
    for issue in std::mem::take(&mut report.issues) {
        if mismatched.contains(&issue.file)
            && matches!(issue.kind, CheckKind::ZeroSizeBox | CheckKind::EmptyImage)
        {
            continue;
        }
        let anchor = is_coco_size_mismatch(&issue);
        let file = issue.file.clone();
        out.push(issue);
        if anchor {
            out.extend(extras.remove(&file).into_iter().flatten());
        }
    }
    report.issues = out;
}

fn severity_allows(min: SeverityArg, actual: Severity) -> bool {
    let rank = match actual {
        Severity::Error => 0,
        Severity::Warning => 1,
        Severity::Info => 2,
    };
    let cutoff = match min {
        SeverityArg::Error => 0,
        SeverityArg::Warning => 1,
        SeverityArg::Info => 2,
    };
    rank <= cutoff
}

fn severity_arg_name(s: SeverityArg) -> &'static str {
    match s {
        SeverityArg::Error => "error",
        SeverityArg::Warning => "warning",
        SeverityArg::Info => "info",
    }
}

fn check_lines(r: &CheckReport, fixes: bool, min_severity: SeverityArg, secs: f64) -> Vec<String> {
    const SHOWN: usize = 200;
    let mut l = vec![format!(
        "checked {} images ({}, {}) in {secs:.1}s",
        r.images(),
        format_name(r.format),
        json::path(&r.root)
    )];
    let listed: Vec<_> = r.issues.iter().filter(|i| severity_allows(min_severity, i.severity())).collect();
    if !listed.is_empty() {
        l.push(String::new());
    }
    for i in listed.iter().take(SHOWN) {
        let at = match i.line {
            Some(n) => format!("{}:{n}", rel(&i.file, &r.root)),
            None => rel(&i.file, &r.root),
        };
        let sev = match i.severity() {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Info => "info",
        };
        l.push(format!("{sev:<8} {:<17} {at}  {}", i.kind.as_str(), i.message));
        if fixes && let Some(f) = &i.fix {
            l.push(format!("{:26}would {f}", ""));
        }
    }
    if listed.len() > SHOWN {
        l.push(format!("... {} more (--json lists every issue)", listed.len() - SHOWN));
    }
    let (errors, warnings, infos) =
        (r.count(Severity::Error), r.count(Severity::Warning), r.count(Severity::Info));
    let empty = r.counts().get(&CheckKind::EmptyImage).copied().unwrap_or(0);
    l.push(String::new());
    if r.is_clean() {
        l.push(format!("clean: 0 error(s), 0 warning(s), {infos} info(s)"));
    } else {
        let summary: Vec<_> = r
            .counts()
            .into_iter()
            .filter(|(k, _)| *k != CheckKind::EmptyImage)
            .map(|(k, n)| format!("{n} {}", k.as_str()))
            .collect();
        l.push(format!("{errors} error(s), {warnings} warning(s), {infos} info(s): {}", summary.join(", ")));
    }
    if min_severity == SeverityArg::Error && warnings > 0 {
        l.push(format!("({warnings} warning(s) hidden by --min-severity error)"));
    }
    let exact = r.issues.iter().filter(|i| is_split_leakage(i, false)).count();
    let perceptual = r.issues.iter().filter(|i| is_split_leakage(i, true)).count();
    if exact + perceptual > 0 {
        let detail = match (exact, perceptual) {
            (e, 0) if e > 0 => "identical image content across splits".into(),
            (0, p) if p > 0 => "perceptually near-duplicate images across splits".into(),
            (e, p) => format!("{e} exact and {p} perceptual near-duplicate images across splits"),
        };
        l.push(format!(
            "{} cross-split duplicate leakage warning(s) ({detail}; remove duplicate copies to keep evaluation unbiased)",
            exact + perceptual
        ));
    }
    if empty > 0 {
        let tail = if min_severity == SeverityArg::Info {
            "fine unless unintended"
        } else {
            "pass --min-severity info to list them"
        };
        l.push(format!("{empty} empty image(s) without boxes (background images; {tail})"));
    }
    l
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn severity_filter_orders_error_warning_info() {
        assert_eq!(
            (
                severity_arg_name(SeverityArg::Error),
                severity_arg_name(SeverityArg::Warning),
                severity_arg_name(SeverityArg::Info)
            ),
            ("error", "warning", "info")
        );
        for (min, sevs) in [
            (SeverityArg::Error, [true, false, false]),
            (SeverityArg::Warning, [true, true, false]),
            (SeverityArg::Info, [true, true, true]),
        ] {
            assert_eq!(
                [Severity::Error, Severity::Warning, Severity::Info].map(|s| severity_allows(min, s)),
                sevs
            );
        }
    }
}
