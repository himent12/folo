//! `folo label` (docs/CLI.md, Labeling): agent labeling from the command line, on the operations the MCP
//! labeling tools use (`folo_mcp::label::Labels`), so `--json` prints what those tools return.

mod print;

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_api::{
    LabelAgentId, LabelDatasetRequest, LabelEffort, LabelImageStatus, LabelJob, LabelOutcome, LabelRun,
    LabelScope, StartLabeling, json,
};
use folo_mcp::label::hints::{self, Front};
use folo_mcp::label::{BoxEdit, Labels, looks_absolute};
use folo_mcp::types::{LabelImageViewResult, LabelRunStarted, PxBox};
use folo_server::label::{LabelImageQuery, Labeler};
use folo_server::{RealStore, Store};
use serde_json::json;

use crate::bench::{StoreTarget, cli_store_error, connect_store, io_err, record_event, rt_err, usage_err};
use crate::cli::*;
use crate::output::{CliError, Out};
use crate::serve_lock::ServeLock;

const POLL_HERE: Duration = Duration::from_millis(100);
const POLL_SERVER: Duration = Duration::from_millis(500);

pub fn run(cmd: LabelCommand, out: Out) -> Result<(), CliError> {
    match cmd {
        LabelCommand::Agents(conn) => {
            let r = open(&conn, false)?.labels.agent_list().map_err(api_error)?;
            out.record(&r);
            print::agents(&r, out);
        }
        LabelCommand::Jobs(conn) => {
            let jobs = open(&conn, false)?.labels.job_list().map_err(api_error)?;
            out.record(&json!({ "jobs": jobs }));
            print::jobs(&jobs, out);
        }
        LabelCommand::Create(a) => {
            let s = open(&a.conn, false)?;
            let ps = paths(&a.paths, a.conn.server.is_some())?;
            let r = s
                .labels
                .create_job(a.name, a.classes, a.instructions, &ps)
                .map_err(|f| cli_error(hints::create_failed(f, Front::Cli)))?;
            out.record(&r);
            print::added(&r, out);
        }
        LabelCommand::Add(a) => {
            let s = open(&a.conn, false)?;
            let ps = paths(&a.paths, a.conn.server.is_some())?;
            let r = s.labels.add_paths(&a.job, &ps).map_err(api_error)?;
            out.record(&r);
            print::added(&r, out);
        }
        LabelCommand::Start(a) => start(a, out)?,
        LabelCommand::Stop(a) => {
            let r = open(&a.conn, false)?.labels.stop_run(&a.job).map_err(api_error)?;
            out.record(&r);
            out.human(format!("{}: {}", r.job_id, print::status_name(r.status)));
        }
        LabelCommand::Status(a) => {
            if !bounds::LABEL_LOG.contains_u64(u64::from(a.log)) {
                return Err(usage("--log must be in 0..=50"));
            }
            let r = open(&a.conn, false)?.labels.status(&a.job, a.log as usize).map_err(api_error)?;
            out.record(&r);
            print::status(&r, out);
        }
        LabelCommand::Images(a) => {
            if !bounds::LABEL_LIMIT.contains_u64(a.limit) {
                return Err(usage("--limit must be in 1..=1000"));
            }
            let status = a.status.map(|s| match s {
                ImageStatusArg::Pending => LabelImageStatus::Pending,
                ImageStatusArg::Labeling => LabelImageStatus::Labeling,
                ImageStatusArg::Labeled => LabelImageStatus::Labeled,
                ImageStatusArg::Failed => LabelImageStatus::Failed,
            });
            let (items, total) = open(&a.conn, false)?
                .labels
                .image_page(&a.job, status, a.reviewed, a.boxes, a.offset, a.limit)
                .map_err(api_error)?;
            let end = a.offset + items.len() as u64;
            out.record(
                &json!({ "total": total, "items": items, "next_offset": (end < total).then_some(end) }),
            );
            print::images(&items, total, a.offset, out);
        }
        LabelCommand::View(a) => view(a, out)?,
        LabelCommand::Set(a) => {
            let s = open(&a.conn, false)?;
            let v = s.labels.set_boxes(&a.job, &a.image, &box_edit(&s.labels, &a)?).map_err(api_error)?;
            out.record(&v);
            out.human(format!(
                "image {}: {} boxes saved (by hand, reviewed); revision {}",
                v.id, v.num_boxes, v.revision
            ));
        }
        LabelCommand::Review(a) => {
            let expect = expect_map(&a.expect)?;
            let r = open(&a.conn, false)?
                .labels
                .review(&a.job, &a.images, !a.undo, &expect)
                .map_err(api_error)?;
            out.record(&r);
            print::reviewed(&r, !a.undo, out);
            if r.updated == 0
                && let Some(f) = r.failed.first()
            {
                let mut e = folo_server::error::Error::bad_request(format!(
                    "no image was marked ({} failed): {}: {}",
                    r.failed_total, f.id, f.message
                ));
                e.body.code = f.code.clone();
                return Err(api_error(e));
            }
        }
        LabelCommand::Export(a) => {
            if !bounds::LABEL_VAL_FRACTION.contains_f64(f64::from(a.val_fraction)) {
                return Err(usage(format!("--val-fraction must be in 0..=0.5, got {}", a.val_fraction)));
            }
            let req = LabelDatasetRequest { name: a.name, val_fraction: a.val_fraction, seed: a.seed };
            let r = open(&a.conn, true)?.labels.export(&a.job, req).map_err(api_error)?;
            out.record(&r);
            let next =
                json::cli_command("train it: folo train --data {data}", &[("data", Path::new(&r.path))]);
            out.human(format!(
                "dataset {} '{}' in {}: {} train, {} val images\n{next}",
                r.dataset_id, r.name, r.path, r.train, r.val
            ));
        }
    }
    Ok(())
}

struct Session {
    labels: Labels,
    local: Option<ServeLock>,
    data_dir: PathBuf,
}

impl Drop for Session {
    fn drop(&mut self) {
        match &self.labels {
            Labels::Local(l) => l.shutdown(),
            Labels::Store(s) => s.shutdown(),
            Labels::Http(_) => {}
        }
    }
}

/// Normalizes input paths as absolute wire paths (preserving foreign-OS absolute paths when `remote` is true).
pub(crate) fn paths(paths: &[String], remote: bool) -> Result<Vec<String>, CliError> {
    paths
        .iter()
        .map(|p| {
            let p = p.trim();
            if Path::new(p).is_absolute() {
                return Ok(folo_mcp::label::wire_path(Path::new(p)));
            }
            if remote && looks_absolute(p) {
                return Ok(p.to_string());
            }
            let abs = std::path::absolute(Path::new(p)).map_err(|e| usage(format!("{p}: {e}")))?;
            Ok(folo_mcp::label::wire_path(&abs))
        })
        .collect()
}

fn open(conn: &LabelServerArgs, store: bool) -> Result<Session, CliError> {
    let bad = |why| {
        usage(format!(
            "--server (or FOLO_SERVER) must be a valid http:// or https:// URL of a `folo serve` ({why})"
        ))
    };
    match connect_store(
        conn.server.as_deref(),
        conn.data_dir.clone(),
        conn.token.as_deref(),
        conn.tls_ca.as_deref(),
        bad,
    )? {
        StoreTarget::Http { store, data_dir } => {
            Ok(Session { labels: Labels::Http(store), local: None, data_dir })
        }
        StoreTarget::Local { data_dir, lock } => {
            let labels = if store {
                Labels::Store(Arc::new(RealStore::open(data_dir.clone())) as Arc<dyn Store>)
            } else {
                Labels::Local(Arc::new(Labeler::open(&data_dir)))
            };
            Ok(Session { labels, local: Some(lock), data_dir })
        }
    }
}

fn start(a: LabelStartArgs, out: Out) -> Result<(), CliError> {
    if let Some(b) = a.batch
        && !bounds::LABEL_BATCH.contains_u64(u64::from(b))
    {
        return Err(usage(format!("--batch must be in 1..=16, got {b}")));
    }
    if let Some(p) = a.parallel
        && !bounds::LABEL_PARALLEL.contains_u64(u64::from(p))
    {
        return Err(usage(format!("--parallel must be in 1..=8, got {p}")));
    }
    let s = open(&a.conn, false)?;
    let req = StartLabeling {
        agent: match a.agent {
            AgentArg::Claude => LabelAgentId::Claude,
            AgentArg::Codex => LabelAgentId::Codex,
            AgentArg::Antigravity => LabelAgentId::Antigravity,
        },
        model: a.model,
        effort: a.effort.map(|e| match e {
            EffortArg::Low => LabelEffort::Low,
            EffortArg::Medium => LabelEffort::Medium,
            EffortArg::High => LabelEffort::High,
        }),
        fast: a.fast,
        scope: if a.all { LabelScope::All } else { LabelScope::Unlabeled },
        image_ids: (!a.images.is_empty()).then_some(a.images),
        note: a.note,
        batch: a.batch,
        parallel: a.parallel,
    };
    let (in_process, stop) = (s.local.is_some(), Arc::new(AtomicBool::new(false)));
    if in_process {
        crate::train::watch_interrupt(stop.clone(), "stopping the labeling run (interrupt again to abort)…");
    }
    let job = s.labels.start(&a.job, req).map_err(api_error)?;
    let (ours, started) = (job.run.clone(), LabelRunStarted::from(&job));
    if !(a.wait || in_process) {
        out.record(&started);
        print::started(&job, out);
        return Ok(());
    }
    record_event(&started, "started", out);
    print::started(&job, out);
    if in_process {
        out.human(format!(
            "no folo serve owns {}: the run works in this process until it ends (Ctrl+C stops it)",
            json::path(&s.data_dir)
        ));
    }
    let poll = if in_process { POLL_HERE } else { POLL_SERVER };
    let (mut asked_stop, mut last) = (false, None::<(u64, u64, u64)>);
    let job: LabelJob = loop {
        if stop.load(Ordering::Relaxed) && !asked_stop {
            asked_stop = true;
            let _ = s.labels.stop(&a.job);
        }
        let job = s.labels.job(&a.job).map_err(api_error)?;
        if !same_run(ours.as_ref(), job.run.as_ref(), last) {
            out.record(&json!({ "event": "superseded", "job_id": job.id }));
            out.human(format!(
                "{}: the run ended and another one started since; `folo label status {}` has the job now",
                job.id, job.id
            ));
            return Ok(());
        }
        let progress = job.run.as_ref().map(|r| (r.done, r.failed, r.total));
        if progress != last
            && let Some((done, failed, total)) = progress
        {
            out.record(&json!({ "event": "progress", "done": done, "failed": failed, "total": total }));
            out.human(format!("{done}/{total} labeled, {failed} failed"));
            last = progress;
        }
        if !job.status.is_active() {
            break job;
        }
        std::thread::sleep(poll);
    };
    let run = job.run.clone();
    let status = s.labels.status_of(job, 5);
    record_event(&status, "finished", out);
    print::status(&status, out);
    match run.filter(|r| r.outcome == Some(LabelOutcome::Failed)) {
        Some(run) => {
            Err(rt_err("label_run_failed", run.error.unwrap_or_else(|| "the labeling run failed".into()))
                .hint(run.hint.unwrap_or_else(|| "see `folo label status` for its log".into())))
        }
        None => Ok(()),
    }
}

fn same_run(ours: Option<&LabelRun>, now: Option<&LabelRun>, last: Option<(u64, u64, u64)>) -> bool {
    let (Some(ours), Some(now)) = (ours, now) else { return ours.is_none() && now.is_none() };
    if !ours.id.is_empty() || !now.id.is_empty() {
        return ours.id == now.id;
    }
    let went_back = last.is_some_and(|(done, failed, _)| now.done < done || now.failed < failed);
    let grew = now.total > last.map_or(ours.total, |(_, _, total)| total);
    (&ours.started, ours.agent, &ours.model) == (&now.started, now.agent, &now.model) && !went_back && !grew
}

fn view(a: LabelViewArgs, out: Out) -> Result<(), CliError> {
    if !bounds::LABEL_VIEW_SIZE.contains_u64(u64::from(a.size)) {
        return Err(usage("--size must be in 256..=1568"));
    }
    if !bounds::POSITIVE_INT.contains_u64(u64::from(a.from)) {
        return Err(usage("--from is a box number, 1 or more"));
    }
    let s = open(&a.conn, false)?;
    let (r, jpeg): (LabelImageViewResult, _) =
        s.labels.view(&a.job, a.image.as_deref(), a.size, a.from).map_err(api_error)?;
    let (Some(image), Some(jpeg)) = (&r.image, jpeg) else {
        out.record(
            &json!({ "job_id": r.job_id, "classes": r.classes, "to_review": r.to_review, "image": null }),
        );
        out.human(format!("{}: nothing left to review", r.job_id));
        return Ok(());
    };
    let path =
        a.output.unwrap_or_else(|| PathBuf::from(format!("{}-{}.jpg", safe(&r.job_id), safe(&image.id))));
    if let Ok(at) = std::fs::canonicalize(&path) {
        keep_job_image(&s.labels, &r.job_id, &path, at)?;
    }
    std::fs::write(&path, &jpeg).map_err(|e| io_err(format!("writing {}: {e}", json::path(&path))))?;
    let mut record = json::to_value(&r).unwrap_or_default();
    record["path"] = json!(json::path(&path));
    out.record(&record);
    let text = folo_mcp::label::view_text(&r.job_id, image, &r.classes, r.to_review, 1 << 20);
    out.human(disambiguate_view_boxes(&text, &r.classes).replace("view again with from: ", "add --from "));
    out.human(format!("wrote {}", json::path(&path)));
    Ok(())
}

fn disambiguate_view_boxes(text: &str, classes: &[String]) -> String {
    const HEADER: &str = "Boxes (n class-index x1,y1,x2,y2):";
    let collides =
        classes.iter().enumerate().any(|(i, c)| c.trim().parse::<u32>().is_ok_and(|n| n as usize != i));
    if !collides || !text.contains(HEADER) {
        return text.to_string();
    }
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let (mut out, mut in_boxes) = (String::with_capacity(text.len() + 64), false);
    for (idx, line) in text.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        if line == HEADER {
            in_boxes = true;
            out.push_str("Boxes (n class-id x1,y1,x2,y2):");
        } else if in_boxes
            && let Some((num, rest)) = line.split_once(' ')
            && let Some((cls, coords)) = rest.split_once(' ')
            && digits(num)
            && digits(cls)
        {
            out.push_str(&format!("{num} id:{cls} {coords}"));
        } else {
            in_boxes = false;
            out.push_str(line);
        }
    }
    out
}

fn keep_job_image(labels: &Labels, job: &str, path: &Path, at: PathBuf) -> Result<(), CliError> {
    let q = LabelImageQuery { path: Some(at), limit: 1, ..LabelImageQuery::default() };
    let why = match labels.images(job, &q) {
        Ok(page) => match page.images.first() {
            Some(image) => format!("is image {} of job {job}", image.file),
            None => return Ok(()),
        },
        Err(e) if e.body.code == "not_implemented" => format!("exists and {}", e.body.message),
        Err(e) => return Err(api_error(e)),
    };
    Err(usage_err(format!("{} {why}; a view never replaces an image of the job", json::path(path)))
        .hint("pass -o a new file, or one that is not an image of the job"))
}

fn safe(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
}

fn expect_map(flags: &[String]) -> Result<BTreeMap<String, String>, CliError> {
    flags
        .iter()
        .map(|f| {
            let (id, rev) = f
                .split_once('=')
                .ok_or_else(|| usage(format!("--expect takes IMAGE=REVISION, got `{f}`")))?;
            Ok((id.trim().to_string(), rev.trim().to_string()))
        })
        .collect()
}

/// Resolves a CLI class token (`CLASS`, numeric index, `id:INDEX`, or `name:CLASS`) to its class index.
fn resolve_class(s: &str, names: &[String]) -> Result<u32, CliError> {
    let s = s.trim();
    let by_name = |t: &str| names.iter().position(|n| n.eq_ignore_ascii_case(t)).map(|i| i as u32);
    let not_class =
        |t: &str| usage(format!("`{t}` is not a class of the job (its classes: {})", names.join(", ")));
    if let Some((prefix, val)) = s.split_once(':') {
        let val = val.trim();
        return match prefix.trim().to_ascii_lowercase().as_str() {
            "id" => val.parse::<u32>().map_err(|_| {
                usage(format!("`{s}` is not a valid class index (expected `id:N` with a whole number)"))
            }),
            "name" => by_name(val).ok_or_else(|| not_class(val)),
            _ => Err(usage(format!(
                "`{s}` is not a class of the job (use a class name, index, `id:N`, or `name:CLASS`; its classes: {})",
                names.join(", ")
            ))),
        };
    }
    match (s.parse::<u32>().ok(), by_name(s)) {
        (Some(i), Some(ni)) if i != ni && (i as usize) < names.len() => Err(usage(format!(
            "class `{s}` is ambiguous: it matches index {i} (`{}`) and class name `{}` (index {ni})",
            names[i as usize], names[ni as usize]
        ))
        .hint(format!(
            "pass `id:{i}` for index {i} (`{}`) or `id:{ni}` / `name:{}` for index {ni}",
            names[i as usize], names[ni as usize]
        ))),
        (_, Some(ni)) => Ok(ni),
        (Some(i), None) => Ok(i),
        (None, None) => Err(not_class(s)),
    }
}

fn box_edit(labels: &Labels, a: &LabelSetArgs) -> Result<BoxEdit, CliError> {
    if a.expect.trim().is_empty() {
        return Err(usage(
            "--expect REVISION is required: the revision `folo label view` printed for the boxes",
        ));
    }
    if (!a.boxes.is_empty() || !a.add.is_empty()) && a.size.is_none() {
        return Err(usage(
            "--size WxH is required with --box and --add: the view the pixels were read on, as `folo label view` printed it",
        ));
    }
    let names = if a.boxes.iter().chain(&a.add).chain(&a.relabel).next().is_some() {
        labels.job(&a.job).map_err(api_error)?.classes
    } else {
        Vec::new()
    };
    let num = |v: &str, msg: String| v.trim().parse::<u32>().map_err(|_| usage(msg));
    let px = |s: &String| -> Result<PxBox, CliError> {
        let parts: Vec<&str> = s.split(',').collect();
        let [c, x1, y1, x2, y2] = parts[..] else {
            return Err(usage(format!("`{s}` is not CLASS,X1,Y1,X2,Y2")));
        };
        let n = |v: &str| num(v, format!("`{s}`: `{v}` is not a whole number of pixels"));
        Ok([resolve_class(c, &names)?, n(x1)?, n(y1)?, n(x2)?, n(y2)?])
    };
    let boxes = if a.clear {
        Some(Vec::new())
    } else if a.boxes.is_empty() {
        None
    } else {
        Some(a.boxes.iter().map(px).collect::<Result<_, _>>()?)
    };
    let relabel = a
        .relabel
        .iter()
        .map(|r| {
            let (n, c) =
                r.split_once('=').ok_or_else(|| usage(format!("--relabel takes N=CLASS, got `{r}`")))?;
            Ok([num(n, format!("--relabel {r}: `{n}` is not a number"))?, resolve_class(c, &names)?])
        })
        .collect::<Result<_, CliError>>()?;
    let add = a.add.iter().map(px).collect::<Result<_, _>>()?;
    let mut seen = HashSet::new();
    let remove = a.remove.iter().copied().filter(|n| seen.insert(*n)).collect();
    let size = a
        .size
        .as_deref()
        .map(|s| {
            let (w, h) =
                s.split_once(['x', 'X']).ok_or_else(|| usage(format!("--size takes WxH, got `{s}`")))?;
            let n = |v: &str| num(v, format!("--size {s}: `{v}` is not a number"));
            Ok::<_, CliError>([n(w)?, n(h)?])
        })
        .transpose()?;
    Ok(BoxEdit { expect: Some(a.expect.clone()), size, boxes, remove, relabel, add })
}

fn api_error(e: folo_server::error::Error) -> CliError {
    cli_error(hints::decorate(e, Front::Cli))
}

fn cli_error(e: folo_server::error::Error) -> CliError {
    cli_store_error(e, "see `folo label <command> --help`")
}

fn usage(message: impl Into<String>) -> CliError {
    usage_err(message).hint("see `folo label --help`")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::ExitCode;

    fn run(id: &str, total: u64, done: u64) -> LabelRun {
        serde_json::from_value(json!({
            "id": id, "agent": "claude", "model": null, "effort": "medium", "started": "2026-11-18T10:00:00Z",
            "finished": null, "total": total, "done": done, "failed": 0, "outcome": null, "error": null,
            "usage": { "calls": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "cost_usd": null }
        }))
        .unwrap()
    }

    #[test]
    fn a_waiter_knows_its_own_run() {
        assert!(same_run(Some(&run("lr_1", 9, 0)), Some(&run("lr_1", 9, 3)), None));
        assert!(!same_run(Some(&run("lr_1", 9, 0)), Some(&run("lr_2", 9, 0)), None));
        assert!(same_run(Some(&run("", 9, 0)), Some(&run("", 8, 4)), Some((3, 0, 9))));
        assert!(!same_run(Some(&run("", 9, 0)), Some(&run("", 9, 1)), Some((3, 0, 9))));
        assert!(!same_run(Some(&run("", 1, 0)), Some(&run("", 2, 0)), None));
        assert!(!same_run(Some(&run("", 9, 0)), Some(&run("", 9, 4)), Some((3, 0, 8))));
    }

    #[test]
    fn paths_follow_this_os_unless_the_server_is_elsewhere() {
        let p = |s: &str, remote: bool| paths(&[s.to_string()], remote).unwrap().remove(0);
        assert_eq!((p("/photos", true), p("C:/photos", true)), ("/photos".into(), "C:/photos".into()));
        let here = p("/photos", false);
        assert_eq!(here, json::path(std::path::absolute("/photos").unwrap()));
        #[cfg(windows)]
        assert!(here.as_bytes()[1] == b':' && here.ends_with(":/photos"), "{here}");
        assert!(Path::new(&p("photos", true)).is_absolute());
        #[cfg(windows)]
        {
            let volume = r"\\?\Volume{0f1e2d3c-0000-0000-0000-000000000000}\photos";
            assert_eq!((p(volume, false), p(volume, true)), (volume.into(), volume.into()));
            for given in [r"D:\photos", r"\\?\D:\photos", "D:/photos"] {
                assert_eq!((p(given, false), p(given, true)), ("D:/photos".into(), "D:/photos".into()));
            }
        }
    }

    #[test]
    fn export_and_start_validate_bounds_upfront_without_network_io() {
        use clap::Parser;
        let parse = |args: &[&str]| {
            let mut argv = vec!["folo", "label"];
            argv.extend_from_slice(args);
            argv.extend_from_slice(&["--server", "http://127.0.0.1:9"]);
            let Command::Label(cmd) = Cli::try_parse_from(argv).unwrap().command else { panic!() };
            cmd
        };
        let out = Out { json: true };
        for bad in ["NaN", "inf", "-inf", "-0.1", "0.51"] {
            let flag = format!("--val-fraction={bad}");
            let err = super::run(parse(&["export", "lb_1", &flag]), out).unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"), "val_fraction={bad}");
            assert!(err.message.contains("--val-fraction"), "{}", err.message);
        }
        for (arg, val) in [("--batch", "0"), ("--batch", "17"), ("--parallel", "0"), ("--parallel", "9")] {
            let err = super::run(parse(&["start", "lb_1", "--agent", "claude", arg, val]), out).unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"), "{arg}: {err:?}");
            assert!(err.message.contains(arg), "{}", err.message);
        }
    }

    #[test]
    fn resolve_class_disambiguates_numeric_names_and_preserves_hash_class_names() {
        let names = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let colliding = names(&["circle", "0"]);
        for (tok, want) in
            [("circle", 0), ("1", 1), ("id:0", 0), ("id:1", 1), ("name:circle", 0), ("name:0", 1)]
        {
            assert_eq!(resolve_class(tok, &colliding).unwrap(), want, "{tok}");
        }
        let err = resolve_class("0", &colliding).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"));
        assert!(err.message.contains("ambiguous"), "{}", err.message);
        let hint = err.hint.as_deref().unwrap_or("");
        assert!(hint.contains("id:0") && hint.contains("id:1") && hint.contains("name:0"), "{err:?}");

        let hash_named = names(&["circle", "#0"]);
        assert_eq!(
            (
                resolve_class("#0", &hash_named).unwrap(),
                resolve_class("name:#0", &hash_named).unwrap(),
                resolve_class("id:0", &hash_named).unwrap()
            ),
            (1, 1, 0)
        );
        let out_of_range = names(&["circle", "5"]);
        assert_eq!(
            (resolve_class("5", &out_of_range).unwrap(), resolve_class("1", &out_of_range).unwrap()),
            (1, 1)
        );
        let aligned = names(&["0", "1"]);
        assert_eq!((resolve_class("0", &aligned).unwrap(), resolve_class("1", &aligned).unwrap()), (0, 1));

        let sample = "lj_1 image 1 (p0.png)\nBoxes (n class-index x1,y1,x2,y2):\n1 0 2,2,20,20\n2 1 4,4,22,22\nClasses: 0 circle, 1 0";
        let cli_text = disambiguate_view_boxes(sample, &colliding);
        assert!(
            cli_text.contains("Boxes (n class-id x1,y1,x2,y2):\n1 id:0 2,2,20,20\n2 id:1 4,4,22,22\n"),
            "{cli_text}"
        );
        assert_eq!(disambiguate_view_boxes(sample, &aligned), sample);
    }
}
