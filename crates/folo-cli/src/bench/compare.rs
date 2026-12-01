//! `folo bench compare`: head-to-head comparison of two finished benchmark entries in table, Markdown, CSV,
//! or `--json` format, with atomic `--out` writing and optional `--fail-on-regression` CI gating.

use std::fmt::Write as _;

use folo_api::json;
use folo_mcp::types::{BenchCompareResult, BenchConditionMatch};
use serde_json::json;

use super::{api_error, open, rt_err, usage};
use crate::cli::{BenchCompareArgs, BenchCompareFormat};
use crate::output::{CliError, Out, record_path};
use crate::output_file::OutputFile;

pub(super) fn compare(a: BenchCompareArgs, out: Out) -> Result<(), CliError> {
    if a.min_delta.is_some_and(|d| !d.is_finite()) {
        return Err(usage("--min-delta must be a finite number"));
    }
    let out_file =
        a.out.as_ref().map(|p| OutputFile::new_explicit("bench compare", p.clone())).transpose()?;
    let r =
        open(&a.conn, None)?.benchmarks.compare(&a.bench, &a.baseline, &a.candidate).map_err(api_error)?;
    let rendered = render(&r, a.format);
    let written = out_file
        .map(|mut f| {
            f.write_bytes(rendered.as_bytes())?;
            f.publish()
        })
        .transpose()?;

    let min_delta = a.min_delta.unwrap_or(0.0);
    let regression = a.fail_on_regression && f64::from(r.score_delta) < min_delta;
    let mut record = json::to_value(&r).unwrap_or_default();
    if let Some(obj) = record.as_object_mut() {
        obj.insert("format".into(), json!(a.format.as_str()));
        if let Some(path) = &written {
            obj.insert("output_path".into(), json!(record_path(path)));
        }
        if a.fail_on_regression {
            obj.insert("min_delta".into(), json!(min_delta));
            obj.insert("regression".into(), json!(regression));
        }
    }
    out.record(&record);

    if let Some(path) = &written {
        out.human(format!(
            "wrote {} ({}; score {:+.1}, mAP50-95 {:+.3})",
            record_path(path),
            a.format.as_str(),
            r.score_delta,
            r.accuracy.map50_95_delta
        ));
    } else {
        out.human(rendered.trim_end_matches('\n'));
    }

    if regression {
        let (b, c) = (&r.baseline, &r.candidate);
        return Err(rt_err(
            "bench_entry_failed",
            format!(
                "regression: candidate '{}' ({}) scored {:.1} vs baseline '{}' ({}) {:.1} (delta {:+.2} < min_delta {:+.2})",
                c.entry_id, c.name, c.score, b.entry_id, b.name, b.score, r.score_delta, min_delta
            ),
        )
        .hint("adjust --min-delta to allow small tolerances, or inspect the per-axis and per-condition deltas above"));
    }
    Ok(())
}

/// Renders `r` in the requested format (always ending with a trailing newline).
pub(crate) fn render(r: &BenchCompareResult, format: BenchCompareFormat) -> String {
    match format {
        BenchCompareFormat::Table => render_table(r),
        BenchCompareFormat::Markdown => render_markdown(r),
        BenchCompareFormat::Csv => render_csv(r),
    }
}

fn opt_f(v: Option<f32>, prec: usize) -> String {
    v.map_or_else(|| "-".into(), |x| format!("{x:.prec$}"))
}
fn opt_signed(v: Option<f32>, prec: usize) -> String {
    v.map_or_else(|| "-".into(), |x| format!("{x:+.prec$}"))
}
fn opt_pct(v: Option<f32>) -> String {
    v.map_or_else(|| "-".into(), |x| format!("{:.1}%", x * 100.0))
}
fn opt_signed_pct(v: Option<f32>) -> String {
    v.map_or_else(|| "-".into(), |x| format!("{:+.1}pp", x * 100.0))
}
fn f4(v: Option<f32>) -> String {
    v.map_or_else(String::new, |x| format!("{x:.4}"))
}

fn match_label(m: BenchConditionMatch) -> &'static str {
    match m {
        BenchConditionMatch::Shared => "shared",
        BenchConditionMatch::BaselineOnly => "baseline_only",
        BenchConditionMatch::CandidateOnly => "candidate_only",
    }
}

fn pair_status<T>(a: Option<T>, b: Option<T>) -> &'static str {
    match (a.is_some(), b.is_some()) {
        (true, true) => "shared",
        (true, false) => "baseline_only",
        (false, true) => "candidate_only",
        (false, false) => "unmeasured",
    }
}

fn render_table(r: &BenchCompareResult) -> String {
    let (b, c, a) = (&r.baseline, &r.candidate, &r.accuracy);
    let mut s = String::new();
    let _ = writeln!(s, "benchmark {} '{}'", r.benchmark_id, r.benchmark_name);
    for (lbl, side) in [("baseline ", b), ("candidate", c)] {
        let star = if side.partial { "*" } else { "" };
        let _ = writeln!(
            s,
            "{lbl} {} '{}' ({}, {} images, score {:.1}{star})",
            side.entry_id, side.name, side.kind, side.images, side.score
        );
    }
    let _ = writeln!(s, "score     {:.1} -> {:.1} ({:+.1} pts)", b.score, c.score, r.score_delta);
    let ci = if a.ci_overlap { "95% CIs overlap" } else { "95% CIs disjoint" };
    let _ = writeln!(
        s,
        "accuracy  mAP50-95 {:.3} -> {:.3} ({:+.3}; {ci})  mAP50 {:+.3}  mAP75 {:+.3}  P {:+.3}  R {:+.3}",
        a.baseline_map50_95,
        a.candidate_map50_95,
        a.map50_95_delta,
        a.map50_delta,
        a.map75_delta,
        a.precision_delta,
        a.recall_delta
    );
    let _ = writeln!(
        s,
        "details   ECE delta {}  mean IoU delta {}  self-labeling recall {:+.3}",
        opt_signed(r.ece_delta, 3),
        opt_signed(r.mean_iou_delta, 3),
        r.self_labeling_recall_delta
    );
    if let Some(sp) = &r.speed {
        let speedup = sp.speedup.map_or_else(|| "-".into(), |x| format!("{x:.2}x"));
        let _ = writeln!(
            s,
            "speed     {} -> {} ms/img (delta {} ms/img, speedup {speedup})",
            opt_f(sp.baseline_ms_per_image, 2),
            opt_f(sp.candidate_ms_per_image, 2),
            opt_signed(sp.delta_ms_per_image, 2)
        );
    }
    let _ = writeln!(
        s,
        "\n{:<14} {:>6} {:>10} {:>10} {:>10}",
        "axis", "weight", "baseline", "candidate", "delta"
    );
    for ax in &r.axes {
        let _ = writeln!(
            s,
            "{:<14} {:>5.0}% {:>10} {:>10} {:>10}",
            ax.axis.as_str(),
            ax.weight * 100.0,
            opt_f(ax.baseline, 3),
            opt_f(ax.candidate, 3),
            opt_signed(ax.delta, 3)
        );
    }
    if !r.conditions.is_empty() {
        let w = r.conditions.iter().map(|x| x.condition.len()).max().unwrap_or(9).max(9);
        let _ = writeln!(
            s,
            "\n{:<w$} {:<14} {:>10} {:>10} {:>10}  severities",
            "condition", "status", "baseline", "candidate", "delta"
        );
        for x in &r.conditions {
            let sev: Vec<_> = x
                .severities
                .iter()
                .map(|sv| {
                    let v = sv.retention_delta.map_or_else(
                        || opt_pct(sv.candidate_retention.or(sv.baseline_retention)),
                        |d| format!("{:+.0}pp", d * 100.0),
                    );
                    format!("s{}:{v}", sv.severity)
                })
                .collect();
            let _ = writeln!(
                s,
                "{:<w$} {:<14} {:>10} {:>10} {:>10}  {}",
                x.condition,
                match_label(x.match_kind),
                opt_pct(x.baseline_retention),
                opt_pct(x.candidate_retention),
                opt_signed_pct(x.retention_delta),
                sev.join(" ")
            );
        }
    }
    if !r.warnings.is_empty() {
        s.push('\n');
        for w in &r.warnings {
            let _ = writeln!(s, "warning: {w}");
        }
    }
    s
}

fn md_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\r' | '\n' => out.push(' '),
            '\\' | '|' | '[' | ']' | '*' | '_' | '`' | '<' | '>' | '~' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

fn render_markdown(r: &BenchCompareResult) -> String {
    let (b, c, a) = (&r.baseline, &r.candidate, &r.accuracy);
    let mut s = String::new();
    let _ = writeln!(s, "# Benchmark Comparison: {} (`{}`)\n", md_escape(&r.benchmark_name), r.benchmark_id);
    let _ = writeln!(
        s,
        "| Metric | Baseline (`{}`) | Candidate (`{}`) | Delta |\n| --- | ---: | ---: | ---: |",
        b.entry_id, c.entry_id
    );
    let _ = writeln!(s, "| Name | {} | {} | - |", md_escape(&b.name), md_escape(&c.name));
    let _ = writeln!(
        s,
        "| Overall score | {:.1}{} | {:.1}{} | {:+.1} |",
        b.score,
        if b.partial { "*" } else { "" },
        c.score,
        if c.partial { "*" } else { "" },
        r.score_delta
    );
    let ci = if a.ci_overlap { "CIs overlap" } else { "CIs disjoint" };
    let _ = writeln!(
        s,
        "| mAP@0.5:0.95 | {:.3} [{:.3}, {:.3}] | {:.3} [{:.3}, {:.3}] | {:+.3} ({ci}) |",
        a.baseline_map50_95,
        b.ci95[0],
        b.ci95[1],
        a.candidate_map50_95,
        c.ci95[0],
        c.ci95[1],
        a.map50_95_delta
    );
    for (label, val) in [
        ("mAP@0.5 delta", format!("{:+.3}", a.map50_delta)),
        ("mAP@0.75 delta", format!("{:+.3}", a.map75_delta)),
        ("Precision delta", format!("{:+.3}", a.precision_delta)),
        ("Recall delta", format!("{:+.3}", a.recall_delta)),
        ("ECE delta", opt_signed(r.ece_delta, 3)),
        ("Mean IoU delta", opt_signed(r.mean_iou_delta, 3)),
        ("Self-labeling recall delta", format!("{:+.3}", r.self_labeling_recall_delta)),
    ] {
        let _ = writeln!(s, "| {label} | - | - | {val} |");
    }
    if let Some(sp) = &r.speed {
        let speedup = sp.speedup.map_or_else(String::new, |x| format!(" ({x:.2}x)"));
        let _ = writeln!(
            s,
            "| Speed (ms/image) | {} | {} | {}{speedup} |",
            opt_f(sp.baseline_ms_per_image, 2),
            opt_f(sp.candidate_ms_per_image, 2),
            opt_signed(sp.delta_ms_per_image, 2)
        );
    }
    s.push_str("\n## Axes\n\n| Axis | Weight | Baseline | Candidate | Delta |\n| --- | ---: | ---: | ---: | ---: |\n");
    for ax in &r.axes {
        let _ = writeln!(
            s,
            "| {} | {:.0}% | {} | {} | {} |",
            ax.axis.as_str(),
            ax.weight * 100.0,
            opt_f(ax.baseline, 3),
            opt_f(ax.candidate, 3),
            opt_signed(ax.delta, 3)
        );
    }
    if !r.conditions.is_empty() {
        s.push_str("\n## Stress Conditions\n\n| Condition | Status | Baseline Retention | Candidate Retention | Delta |\n| --- | --- | ---: | ---: | ---: |\n");
        for x in &r.conditions {
            let _ = writeln!(
                s,
                "| {} | {} | {} | {} | {} |",
                md_escape(&x.condition),
                match_label(x.match_kind),
                opt_pct(x.baseline_retention),
                opt_pct(x.candidate_retention),
                opt_signed_pct(x.retention_delta)
            );
        }
    }
    if !r.warnings.is_empty() {
        s.push_str("\n## Warnings\n\n");
        for w in &r.warnings {
            let _ = writeln!(s, "- {}", md_escape(w));
        }
    }
    s
}

struct Csv(String);

impl Csv {
    fn row(&mut self, cols: [&str; 8]) {
        for (i, col) in cols.iter().enumerate() {
            if i > 0 {
                self.0.push(',');
            }
            if col.contains([',', '"', '\n', '\r']) {
                let _ = write!(self.0, "\"{}\"", col.replace('"', "\"\""));
            } else {
                self.0.push_str(col);
            }
        }
        self.0.push('\n');
    }

    fn vals(&mut self, sec: &str, m: &str, st: &str, v: [Option<f32>; 3], u: &str, n: &str) {
        self.row([sec, m, st, &f4(v[0]), &f4(v[1]), &f4(v[2]), u, n]);
    }
}

fn render_csv(r: &BenchCompareResult) -> String {
    let (b, c, a) = (&r.baseline, &r.candidate, &r.accuracy);
    let mut csv = Csv(String::new());
    csv.row(["section", "metric", "status", "baseline", "candidate", "delta", "unit", "notes"]);
    let (bn, cn) = (format!("{} ({})", b.name, b.entry_id), format!("{} ({})", c.name, c.entry_id));
    csv.row(["meta", "entry", "shared", &bn, &cn, "", "", "baseline vs candidate"]);
    let vs = format!("{} vs {}", b.entry_id, c.entry_id);
    csv.vals(
        "overall",
        "score",
        "shared",
        [Some(b.score), Some(c.score), Some(r.score_delta)],
        "points",
        &vs,
    );
    let ci = if a.ci_overlap { "ci_overlap=true" } else { "ci_overlap=false" };
    csv.vals(
        "accuracy",
        "map50_95",
        "shared",
        [Some(a.baseline_map50_95), Some(a.candidate_map50_95), Some(a.map50_95_delta)],
        "ratio",
        ci,
    );
    for (name, d) in [
        ("map50", a.map50_delta),
        ("map75", a.map75_delta),
        ("precision", a.precision_delta),
        ("recall", a.recall_delta),
        ("self_labeling_recall", r.self_labeling_recall_delta),
    ] {
        csv.vals("accuracy", name, "shared", [None, None, Some(d)], "ratio", "");
    }
    for (sec, m, v, note) in [
        ("calibration", "ece", r.ece_delta, "lower_is_better"),
        ("localization", "mean_iou", r.mean_iou_delta, ""),
    ] {
        csv.vals(sec, m, if v.is_some() { "shared" } else { "unmeasured" }, [None, None, v], "ratio", note);
    }
    if let Some(sp) = &r.speed {
        let st = if sp.delta_ms_per_image.is_some() { "shared" } else { "partial" };
        let note = sp.speedup.map_or_else(String::new, |x| format!("speedup={x:.3}x"));
        csv.vals(
            "speed",
            "ms_per_image",
            st,
            [sp.baseline_ms_per_image, sp.candidate_ms_per_image, sp.delta_ms_per_image],
            "ms",
            &note,
        );
    }
    for ax in &r.axes {
        let w = format!("weight={:.2}", ax.weight);
        csv.vals(
            "axis",
            ax.axis.as_str(),
            pair_status(ax.baseline, ax.candidate),
            [ax.baseline, ax.candidate, ax.delta],
            "ratio",
            &w,
        );
    }
    for x in &r.conditions {
        let w = format!("weight={:.2}", x.weight);
        csv.vals(
            "condition",
            &x.condition,
            match_label(x.match_kind),
            [x.baseline_retention, x.candidate_retention, x.retention_delta],
            "retention",
            &w,
        );
        for sv in &x.severities {
            let metric = format!("{}@s{}", x.condition, sv.severity);
            let note = format!(
                "baseline_map={};candidate_map={};map_delta={}",
                f4(sv.baseline_map50_95),
                f4(sv.candidate_map50_95),
                f4(sv.map50_95_delta)
            );
            csv.vals(
                "condition_severity",
                &metric,
                pair_status(sv.baseline_retention, sv.candidate_retention),
                [sv.baseline_retention, sv.candidate_retention, sv.retention_delta],
                "retention",
                &note,
            );
        }
    }
    for w in &r.warnings {
        csv.row(["warning", "comparability", "note", "", "", "", "", w]);
    }
    csv.0
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use folo_api::BenchAxis;
    use folo_mcp::types::{
        BenchAccuracyDelta, BenchAxisDelta, BenchCompareResult, BenchCompareSide, BenchConditionDelta,
        BenchConditionMatch, BenchSeverityDelta, BenchSpeedDelta,
    };

    use super::*;
    use crate::cli::{BenchCommand, Cli, Command};
    use crate::output::ExitCode;

    fn sample_compare() -> BenchCompareResult {
        let side = |id: &str, name: &str, score, map50_95, ci95, ms| BenchCompareSide {
            entry_id: id.into(),
            name: name.into(),
            kind: "model".into(),
            score,
            partial: false,
            images: 100,
            conditions: true,
            stale: false,
            map50_95,
            ci95,
            ms_per_image: Some(ms),
        };
        BenchCompareResult {
            benchmark_id: "bn_1".into(),
            benchmark_name: "Outdoor | Smoke".into(),
            baseline: side("be_1", "folo-n, v1", 70.0, 0.60, [0.55, 0.65], 10.0),
            candidate: side("be_2", "folo2-n \"v2\"", 76.5, 0.72, [0.68, 0.76], 8.0),
            score_delta: 6.5,
            accuracy: BenchAccuracyDelta {
                baseline_map50_95: 0.60,
                candidate_map50_95: 0.72,
                map50_95_delta: 0.12,
                ci_overlap: false,
                map50_delta: 0.10,
                map75_delta: 0.11,
                precision_delta: 0.05,
                recall_delta: 0.08,
            },
            axes: vec![BenchAxisDelta {
                axis: BenchAxis::Accuracy,
                weight: 0.35,
                baseline: Some(0.60),
                candidate: Some(0.72),
                delta: Some(0.12),
            }],
            ece_delta: Some(-0.02),
            mean_iou_delta: Some(0.03),
            self_labeling_recall_delta: 0.09,
            speed: Some(BenchSpeedDelta {
                baseline_ms_per_image: Some(10.0),
                candidate_ms_per_image: Some(8.0),
                delta_ms_per_image: Some(-2.0),
                speedup: Some(1.25),
                baseline_device: Some("gpu:0".into()),
                candidate_device: Some("gpu:0".into()),
            }),
            conditions: vec![
                BenchConditionDelta {
                    condition: "haze".into(),
                    weight: 1.0,
                    match_kind: BenchConditionMatch::Shared,
                    baseline_retention: Some(0.80),
                    candidate_retention: Some(0.90),
                    retention_delta: Some(0.10),
                    severities: vec![BenchSeverityDelta {
                        severity: 2,
                        baseline_map50_95: Some(0.48),
                        candidate_map50_95: Some(0.65),
                        map50_95_delta: Some(0.17),
                        baseline_retention: Some(0.80),
                        candidate_retention: Some(0.90),
                        retention_delta: Some(0.10),
                    }],
                },
                BenchConditionDelta {
                    condition: "rain".into(),
                    weight: 1.0,
                    match_kind: BenchConditionMatch::CandidateOnly,
                    baseline_retention: None,
                    candidate_retention: Some(0.75),
                    retention_delta: None,
                    severities: vec![],
                },
            ],
            warnings: vec![
                "1 stress condition(s) were run by only one entry and have no retention delta".into(),
            ],
        }
    }

    #[test]
    fn renders_table_markdown_and_csv_cleanly() {
        let r = sample_compare();
        let t = render(&r, BenchCompareFormat::Table);
        for needle in ["70.0 -> 76.5 (+6.5 pts)", "95% CIs disjoint", "1.25x", "haze", "candidate_only"] {
            assert!(t.contains(needle), "{needle} missing:\n{t}");
        }
        let md = render(&r, BenchCompareFormat::Markdown);
        for needle in ["Outdoor \\| Smoke", "| Overall score |", "## Stress Conditions"] {
            assert!(md.contains(needle), "{needle} missing:\n{md}");
        }
        assert_eq!(
            md_escape("[link](https://example.com) *bold* `x`"),
            "\\[link\\](https://example.com) \\*bold\\* \\`x\\`"
        );

        let csv = render(&r, BenchCompareFormat::Csv);
        assert!(csv.starts_with("section,metric,status,baseline,candidate,delta,unit,notes\n"), "{csv}");
        for row in [
            "meta,entry,shared,\"folo-n, v1 (be_1)\",\"folo2-n \"\"v2\"\" (be_2)\",,,baseline vs candidate\n",
            "overall,score,shared,70.0000,76.5000,6.5000,points,be_1 vs be_2\n",
            "condition,rain,candidate_only,,0.7500,,retention,weight=1.00\n",
        ] {
            assert!(csv.contains(row), "{row} missing:\n{csv}");
        }

        let mut r_warn = sample_compare();
        r_warn.candidate.name = "model [v2] | test, \"quoted\"".into();
        r_warn.warnings.push("entries ran on different devices".into());
        let csv_warn = render(&r_warn, BenchCompareFormat::Csv);
        assert!(csv_warn.contains("\"model [v2] | test, \"\"quoted\"\" (be_2)\""), "{csv_warn}");
        assert!(
            csv_warn.contains("warning,comparability,note,,,,,entries ran on different devices\n"),
            "{csv_warn}"
        );
    }

    #[test]
    fn compare_rejects_non_finite_min_delta_and_existing_out_before_network() {
        let parse = |args: &[&str]| {
            let mut argv =
                vec!["folo", "bench", "compare", "bn_1", "be_1", "be_2", "--server", "http://127.0.0.1:9"];
            argv.extend_from_slice(args);
            let Command::Bench(BenchCommand::Compare(c)) = Cli::try_parse_from(argv).unwrap().command else {
                panic!()
            };
            c
        };
        let err =
            compare(parse(&["--fail-on-regression", "--min-delta", "NaN"]), Out { json: true }).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"));

        let dir = folo_test_support::TestDir::new("cli-bench-compare-out-exists");
        let existing = dir.join("report.md");
        std::fs::write(&existing, "old").unwrap();
        let err = compare(
            parse(&["--format", "markdown", "--out", existing.to_str().unwrap()]),
            Out { json: true },
        )
        .unwrap_err();
        assert_eq!(err.code, "output_exists");
        assert_eq!(std::fs::read_to_string(&existing).unwrap(), "old");
    }
}
