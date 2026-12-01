//! The dataset tools: list, inspect (issues, images), register and generate synthetic datasets.

use std::collections::HashSet;

use folo_api::{Dataset, IssueCounts, IssuePage, IssueSeverity, RegisterDataset, SyntheticDataset};
use folo_server::Store as _;
use folo_server::store::{ImageQuery, IssueQuery};

use super::Progress;
use super::arguments::{check_name, closest_match};
use super::curate::not_supported;
use super::results::{
    MAX_NAME_CHARS, MAX_RESULT_BYTES, Output, fit_page, out, page_window, short, summary_classes,
    trim_to_budget,
};
use crate::errors::{Error, invalid_arguments};
use crate::server::Inner;
use crate::types::*;

/// `get_dataset` lists at most this many issues.
const MAX_ISSUES: usize = 50;

fn confined_remote_err(tool: &str, base: &str) -> Error {
    not_supported(
        format!("{tool} with --confine is not available through remote server {base}"),
        "run `folo mcp --confine` against a local `folo serve` sharing --data-dir, without --server, or without --confine",
    )
}

fn has_counts(p: &IssuePage) -> bool {
    p.counts.error > 0 || p.counts.warning > 0 || p.counts.info > 0
}

fn fetch_all_issues_from(
    fetch: &impl Fn(&IssueQuery) -> Result<IssuePage, Error>,
    mut all: Vec<folo_api::DatasetIssue>,
) -> Result<Vec<folo_api::DatasetIssue>, Error> {
    loop {
        let q = IssueQuery { offset: all.len() as u64, limit: 1000, ..IssueQuery::default() };
        let p = fetch(&q)?;
        let n = p.issues.len();
        all.extend(p.issues);
        if n == 0 || all.len() as u64 >= p.total {
            break;
        }
    }
    Ok(all)
}

/// `Store::list_issues` for `q`, also against a `folo serve` from before severity filters and counts (proxy
/// mode): it ignores `severity` and leaves `counts` out, so the page is rebuilt from all its issues.
pub(super) fn list_issues_compat(
    fetch: impl Fn(&IssueQuery) -> Result<IssuePage, Error>,
    q: &IssueQuery,
) -> Result<IssuePage, Error> {
    let page = fetch(q)?;
    if has_counts(&page) {
        return Ok(page);
    }
    // No counts: a dataset without issues, or an older server. A filtered answer cannot tell them apart (an old
    // server honours `kind`), so ask for everything once.
    let filtered = q.kind.is_some() || q.severity.is_some();
    let probe =
        if filtered { fetch(&IssueQuery { limit: 1, ..IssueQuery::default() })? } else { page.clone() };
    if probe.total == 0 || has_counts(&probe) {
        return Ok(page);
    }
    let all = fetch_all_issues_from(&fetch, Vec::new())?;
    Ok(q.page(all.iter()))
}

/// Fetches the summary issues for `get_dataset` (up to [`MAX_ISSUES`]: errors first, then warnings; infos are
/// only counted) plus dataset-wide counts. Starts with the error bucket (which also carries dataset-wide counts),
/// so clean, info-only, error-only, and full-error datasets take a single call, mixed datasets take two, and
/// older servers without severity filters or counts (which ignore `severity`) fall back in one pass.
pub(super) fn collect_dataset_issues(
    fetch: impl Fn(&IssueQuery) -> Result<IssuePage, Error>,
) -> Result<(Vec<folo_api::DatasetIssue>, IssueCounts), Error> {
    let first = fetch(&IssueQuery {
        severity: Some(IssueSeverity::Error),
        limit: MAX_ISSUES as u64,
        ..IssueQuery::default()
    })?;
    if !has_counts(&first) {
        if first.total == 0 {
            return Ok((Vec::new(), first.counts));
        }
        // Older `folo serve` without severity filters or counts ignores `severity`, so `first` already holds the
        // initial unfiltered slice; pull any remaining pages once and split locally.
        let all = if first.issues.len() as u64 >= first.total {
            first.issues
        } else {
            fetch_all_issues_from(&fetch, first.issues)?
        };
        let counts = IssueCounts::of(&all);
        let mut issues = Vec::new();
        for severity in [IssueSeverity::Error, IssueSeverity::Warning] {
            let remaining = MAX_ISSUES.saturating_sub(issues.len());
            if remaining == 0 {
                break;
            }
            issues.extend(all.iter().filter(|i| i.severity == severity).take(remaining).cloned());
        }
        return Ok((issues, counts));
    }
    let counts = first.counts;
    let mut issues: Vec<_> =
        first.issues.into_iter().filter(|i| i.severity == IssueSeverity::Error).take(MAX_ISSUES).collect();
    if counts.warning > 0 && issues.len() < MAX_ISSUES {
        let limit = (MAX_ISSUES - issues.len()) as u64;
        let q = IssueQuery { severity: Some(IssueSeverity::Warning), limit, ..IssueQuery::default() };
        let page = fetch(&q)?;
        issues.extend(
            page.issues.into_iter().filter(|i| i.severity == IssueSeverity::Warning).take(limit as usize),
        );
    }
    Ok((issues, counts))
}

/// An issue with its file, message and fix cut to 300 characters, so a page always makes progress.
fn short_issue(mut i: folo_api::DatasetIssue) -> folo_api::DatasetIssue {
    i.file = short(&i.file, 300);
    i.message = short(&i.message, 300);
    i.fix = i.fix.map(|f| short(&f, 300));
    i
}

impl Inner {
    pub(super) async fn list_datasets(&self, a: PageArgs) -> Result<Output, Error> {
        let (offset, limit) = page_window(a.cursor.as_deref(), a.limit)?;
        let c = self.confinement.clone();
        // With --confine, datasets that read outside the data dir are not listed.
        let all: Vec<Dataset> = self
            .blocking(move |s| {
                Ok(s.list_datasets()?.into_iter().filter(|d| c.dataset(s, &d.id).is_ok()).collect())
            })
            .await?;
        let total = all.len() as u64;
        let skip = usize::try_from(offset).unwrap_or(usize::MAX);
        let items = all.into_iter().skip(skip).map(|d: Dataset| DatasetSummary {
            id: d.id,
            name: short(&d.name, MAX_NAME_CHARS),
            format: d.format,
            num_classes: d.classes.len(),
            classes: summary_classes(&d.classes),
            splits: d.splits,
        });
        let page = fit_page(items, offset, limit, total);
        let summary = format!("{} of {} datasets", page.items.len(), page.total);
        out(&page, summary)
    }

    pub(super) async fn get_dataset(&self, a: DatasetIdArgs) -> Result<Output, Error> {
        self.ensure_dataset(&a.dataset_id).await?;
        let id = a.dataset_id.clone();
        let (dataset, issues, counts) = self
            .blocking(move |s| {
                let dataset = s.get_dataset(&id)?;
                let (issues, counts) = collect_dataset_issues(|q| s.list_issues(&id, q))?;
                Ok((dataset, issues, counts))
            })
            .await?;
        let mut detail = DatasetDetail {
            dataset,
            issues: issues.into_iter().map(short_issue).collect(),
            issues_total: counts.error + counts.warning + counts.info,
            issue_counts: counts,
        };
        trim_to_budget(&mut detail, MAX_RESULT_BYTES, |d| d.issues.pop().is_some());
        let s = &detail.dataset;
        let c = &detail.issue_counts;
        let summary = format!(
            "{} ({}): {} classes, {} train / {} val / {} test images; {} errors, {} warnings, {} infos",
            s.name,
            s.id,
            s.classes.len(),
            s.splits.train,
            s.splits.val,
            s.splits.test,
            c.error,
            c.warning,
            c.info
        );
        out(&detail, summary)
    }

    pub(super) async fn list_dataset_issues(&self, a: ListIssuesArgs) -> Result<Output, Error> {
        let (offset, limit) = page_window(a.cursor.as_deref(), a.limit)?;
        if let Some(k) = &a.kind
            && !folo_api::ISSUE_KINDS.contains(&k.as_str())
        {
            let mut msg = format!("unknown issue kind `{}`", short(k, 40));
            if let Some(s) = closest_match(k, &folo_api::ISSUE_KINDS) {
                msg.push_str(&format!("; did you mean `{s}`? kind is one of "));
            } else {
                msg.push_str("; kind is one of ");
            }
            msg.push_str(&folo_api::ISSUE_KINDS.join(", "));
            return Err(invalid_arguments(msg));
        }
        self.ensure_dataset(&a.dataset_id).await?;
        let q = IssueQuery { kind: a.kind.clone(), severity: a.severity, offset, limit };
        let id = a.dataset_id.clone();
        let page = self.blocking(move |s| list_issues_compat(|q| s.list_issues(&id, q), &q)).await?;
        let counts = page.counts;
        let page = fit_page(page.issues.into_iter().map(short_issue), offset, limit, page.total);
        let filter: Vec<&str> = a.severity.map(|s| s.as_str()).into_iter().chain(a.kind.as_deref()).collect();
        let summary = format!(
            "{} of {} {}issues of {}; {} errors, {} warnings, {} infos in all",
            page.items.len(),
            page.total,
            if filter.is_empty() { String::new() } else { format!("{} ", filter.join(" ")) },
            a.dataset_id,
            counts.error,
            counts.warning,
            counts.info
        );
        let result =
            IssuesPage { items: page.items, next_cursor: page.next_cursor, total: page.total, counts };
        out(&result, summary)
    }

    pub(super) async fn list_dataset_images(&self, a: ListImagesArgs) -> Result<Output, Error> {
        let (offset, limit) = page_window(a.cursor.as_deref(), a.limit)?;
        self.ensure_dataset(&a.dataset_id).await?;
        let q = ImageQuery { split: a.split, offset, limit, class: a.class };
        let id = a.dataset_id.clone();
        let page = self.blocking(move |s| s.list_images(&id, &q)).await?;
        let with_boxes = a.include_boxes;
        let items = page.images.into_iter().map(|i| ImageSummary {
            image_id: i.id,
            file: i.file,
            split: i.split,
            width: i.width,
            height: i.height,
            boxes: with_boxes.then_some(i.boxes),
        });
        let page = fit_page(items, offset, limit, page.total);
        let summary = format!("{} of {} images of {}", page.items.len(), page.total, a.dataset_id);
        out(&page, summary)
    }

    pub(super) async fn register_dataset(&self, a: RegisterArgs) -> Result<Output, Error> {
        if let Some(n) = &a.name {
            check_name("name", n)?;
        }
        if self.confinement.active()
            && self.confinement.has_non_local_proxy_url()
            && let Some(proxy) = &self.proxy
        {
            return Err(confined_remote_err("register_dataset", proxy.base()));
        }
        let path = self.resolve(a.path).await?;
        // In confined local proxy mode, validate the manifest and every referenced file under MCP's read guard
        // BEFORE sending `POST /api/datasets` so an unguarded `folo serve` never opens outside files while indexing.
        if self.confinement.active() && self.proxy.is_some() {
            let (c, p, fmt) = (self.confinement.clone(), path.clone(), a.format);
            tokio::task::spawn_blocking(move || c.pre_register_local(&p, fmt))
                .await
                .map_err(|e| Error::internal(format!("confinement task failed: {e}")))??;
        }
        let req = RegisterDataset { name: a.name, path: folo_api::json::path(&path), format: a.format };
        // Track whether this call created a brand-new exclusive registration (`rollback` token) so a confinement
        // failure rolls back atomically without ever deleting an already-registered or concurrently-used dataset.
        let (d, rollback, existed) = self
            .blocking(move |s| {
                let before: HashSet<String> = s.list_datasets()?.into_iter().map(|d| d.id).collect();
                let (d, rollback) = s.register_dataset_tracked(req)?;
                let existed = rollback.is_none() && before.contains(&d.id);
                Ok((d, rollback, existed))
            })
            .await?;
        // The root is inside the data dir; with --confine its contents must be too (a data.yaml or links can point
        // elsewhere). If not, roll back only a fresh exclusive registration (files are never touched).
        if let Err(e) = self.ensure_dataset(&d.id).await {
            if let Some(token) = rollback {
                let id = d.id.clone();
                let _ = self.blocking(move |s| s.delete_dataset_if_unused(&id, &token)).await;
                self.confinement.forget(&d.id);
            } else if !existed && self.proxy.is_none() {
                let id = d.id.clone();
                let _ = self.blocking(move |s| s.delete_dataset(&id)).await;
                self.confinement.forget(&d.id);
            }
            return Err(e);
        }
        let summary = if existed {
            format!("{} is already registered as {} ({}); returned it", d.path, d.id, d.name)
        } else {
            format!("registered {} as {} ({} classes)", d.name, d.id, d.classes.len())
        };
        out(&d, summary)
    }

    pub(super) async fn create_synthetic(
        &self,
        a: SyntheticArgs,
        progress: &mut Progress,
    ) -> Result<Output, Error> {
        if !(1..=100_000).contains(&a.images) {
            return Err(invalid_arguments(format!("images must be in 1..=100000, got {}", a.images)));
        }
        check_name("name", &a.name)?;
        if a.classes.len() > 80 || a.classes.iter().any(|c| c.chars().count() > 64) {
            return Err(invalid_arguments("classes must hold at most 80 names of at most 64 characters"));
        }
        // In proxy mode with --confine, `folo serve` writes synthetic datasets under its own `<data_dir>/datasets`:
        // allow mock servers (procedural `mock://` datasets), refuse non-loopback servers whose filesystem cannot be
        // checked locally, and verify loopback real servers report a `data_dir` whose `datasets/` lies inside this
        // MCP process's --data-dir before generating anything.
        if self.confinement.active()
            && let Some(proxy) = &self.proxy
        {
            let proxy = proxy.clone();
            let paths = self.paths.clone();
            tokio::task::spawn_blocking(move || -> Result<(), Error> {
                if proxy.is_mock() {
                    return Ok(());
                }
                if !crate::confine::is_local_url(proxy.base()) {
                    return Err(confined_remote_err("create_synthetic_dataset", proxy.base()));
                }
                let sys = proxy.system()?;
                let Some(remote_dir) = sys.data_dir else {
                    return Err(Error::new(
                        http::StatusCode::FORBIDDEN,
                        "path_outside_data_dir",
                        format!(
                            "the proxied folo serve at {} did not report its data_dir, so --confine cannot verify where synthetic datasets are written",
                            proxy.base()
                        ),
                    )
                    .hint("update folo serve, run `folo mcp --confine` without --server, or restart without --confine"));
                };
                let target = std::path::Path::new(&remote_dir).join("datasets");
                paths.check_dir_inside(&target).map_err(|mut e| {
                    if e.body.code == "path_outside_data_dir" {
                        e.body.message = format!(
                            "the proxied folo serve writes synthetic datasets under {}, which is outside --data-dir {}",
                            folo_api::json::path(&target),
                            folo_api::json::path(&paths.data_dir)
                        );
                        e.body.hint = Some(
                            "pass the server's --data-dir to `folo mcp --confine --server ...`, run `folo mcp --confine` without --server, or restart without --confine"
                                .into(),
                        );
                    }
                    e
                })?;
                Ok(())
            })
            .await
            .map_err(super::join)??;
        }
        let total = a.images as f64;
        progress.report(0.0, Some(total), false).await;
        let req = SyntheticDataset {
            name: a.name,
            images: a.images,
            classes: a.classes,
            imgsz: a.imgsz,
            seed: a.seed,
        };
        let d = self.blocking(move |s| s.create_synthetic(req)).await?;
        // Defense-in-depth: if the server placed the dataset outside --data-dir anyway (e.g. a symlink or an older
        // server omitting `data_dir` in `/api/system`), clean up what this call just created before returning the error.
        if let Err(e) = self.ensure_dataset(&d.id).await {
            let (id, c) = (d.id.clone(), self.confinement.clone());
            let _ =
                self.blocking(move |s| s.delete_dataset_files(&id).or_else(|_| s.delete_dataset(&id))).await;
            c.forget(&d.id);
            return Err(e);
        }
        progress.report(total, Some(total), true).await;
        let summary = format!(
            "created {} ({}): {} train / {} val images, classes {}",
            d.name,
            d.id,
            d.splits.train,
            d.splits.val,
            d.classes.join(", ")
        );
        out(&d, summary)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;

    use folo_api::{DatasetIssue, IssueCounts, IssuePage, IssueSeverity};
    use serde_json::json;

    use super::*;
    use crate::proxy::HttpStore;
    use crate::server::FoloMcp;
    use crate::tools::tests::harness::{
        CountingListener, LoopbackServer, call_code, call_ok, mock_mcp, opts, proxy_mcp, proxy_mcp_with,
        spawn_canned_http, synth_dataset, write_rgb,
    };

    fn make_issue(kind: &str, severity: IssueSeverity) -> DatasetIssue {
        DatasetIssue {
            kind: kind.into(),
            severity,
            file: "images/a.jpg".into(),
            line: None,
            message: "msg".into(),
            fix: None,
        }
    }

    fn repeat_issues(n: usize, kind: &str, severity: IssueSeverity) -> Vec<DatasetIssue> {
        (0..n).map(|_| make_issue(kind, severity)).collect()
    }

    #[test]
    fn collect_dataset_issues_short_circuits_clean_and_empty_buckets() {
        let run = |items: &[DatasetIssue]| {
            let calls = RefCell::new(Vec::new());
            let (issues, counts) = collect_dataset_issues(|q| {
                calls.borrow_mut().push(q.clone());
                Ok(q.page(items.iter()))
            })
            .unwrap();
            (issues, counts, calls.into_inner())
        };

        let infos = repeat_issues(5, "empty_image", IssueSeverity::Info);
        let errs = [
            make_issue("class_overflow", IssueSeverity::Error),
            make_issue("empty_image", IssueSeverity::Info),
        ];
        let warns = [
            make_issue("clipped_box", IssueSeverity::Warning),
            make_issue("duplicate_box", IssueSeverity::Warning),
            make_issue("empty_image", IssueSeverity::Info),
        ];
        let mut many = repeat_issues(60, "class_overflow", IssueSeverity::Error);
        many.extend(repeat_issues(5, "clipped_box", IssueSeverity::Warning));
        let mixed = [
            make_issue("empty_image", IssueSeverity::Info),
            make_issue("clipped_box", IssueSeverity::Warning),
            make_issue("class_overflow", IssueSeverity::Error),
        ];

        for (items, want_len, want_counts, want_calls, want_sevs) in [
            (&[][..], 0, (0, 0, 0), 1, vec![]),
            (&infos, 0, (0, 0, 5), 1, vec![]),
            (&errs, 1, (1, 0, 1), 1, vec![IssueSeverity::Error]),
            (&warns, 2, (0, 2, 1), 2, vec![IssueSeverity::Warning, IssueSeverity::Warning]),
            (&many, MAX_ISSUES, (60, 5, 0), 1, vec![IssueSeverity::Error; MAX_ISSUES]),
            (&mixed, 2, (1, 1, 1), 2, vec![IssueSeverity::Error, IssueSeverity::Warning]),
        ] {
            let (issues, counts, calls) = run(items);
            assert_eq!((issues.len(), calls.len()), (want_len, want_calls));
            assert_eq!((counts.error, counts.warning, counts.info), want_counts);
            assert_eq!(calls[0].severity, Some(IssueSeverity::Error));
            if want_calls == 2 {
                assert_eq!(calls[1].severity, Some(IssueSeverity::Warning));
            }
            assert_eq!(issues.iter().map(|i| i.severity).collect::<Vec<_>>(), want_sevs);
        }
    }

    #[test]
    fn collect_dataset_issues_handles_older_server_across_pages() {
        let mut all = repeat_issues(1050, "empty_image", IssueSeverity::Info);
        all.extend(repeat_issues(30, "clipped_box", IssueSeverity::Warning));
        all.extend(repeat_issues(30, "class_overflow", IssueSeverity::Error));
        let offsets = RefCell::new(Vec::new());
        let (issues, counts) = collect_dataset_issues(|q| {
            offsets.borrow_mut().push(q.offset);
            let page = all.iter().skip(q.offset as usize).take(q.limit as usize).cloned().collect();
            Ok(IssuePage { total: all.len() as u64, issues: page, counts: IssueCounts::default() })
        })
        .unwrap();
        assert_eq!(*offsets.borrow(), vec![0, 50, 1050]);
        assert_eq!(issues.len(), MAX_ISSUES);
        assert!(issues[..30].iter().all(|i| i.severity == IssueSeverity::Error));
        assert!(issues[30..].iter().all(|i| i.severity == IssueSeverity::Warning));
        assert_eq!((counts.error, counts.warning, counts.info), (30, 30, 1050));
    }

    #[tokio::test]
    async fn list_datasets_validates_paging_before_store_access() {
        let listener = CountingListener::start().await;
        let home = folo_test_support::TestDir::new("mcp-list-datasets-paging");
        let server = proxy_mcp(&listener.url, home.path(), false);
        for args in [
            json!({ "limit": 0 }),
            json!({ "limit": MAX_LIMIT + 1 }),
            json!({ "cursor": "bogus" }),
            json!({ "limit": 10, "cursor": "o-1" }),
            json!({ "cursor": "o18446744073709551616" }),
        ] {
            assert_eq!(call_code(&server, "list_datasets", args).await, "invalid_arguments");
        }
        assert_eq!(listener.hits(), 0, "invalid paging must not hit the store or proxy server");
        listener.stop().await;

        let args = json!({ "limit": 10, "cursor": format!("o{}", u64::MAX) });
        let out = call_ok(&mock_mcp(home.path(), false), "list_datasets", args).await;
        assert_eq!((out["items"].as_array().unwrap().len(), out["next_cursor"].is_null()), (0, true));
    }

    #[test]
    fn loopback_url_detection_covers_local_and_remote_hosts() {
        assert!(crate::confine::is_local_url("http://127.0.0.1:7878"));
        assert!(crate::confine::is_local_url("http://localhost:7878/api"));
        assert!(crate::confine::is_local_url("https://[::1]:7878"));
        assert!(!crate::confine::is_local_url("http://192.168.1.5:7878"));
        assert!(!crate::confine::is_local_url("https://gpu.example.com:7878"));
    }

    #[tokio::test]
    async fn confined_remote_proxy_allows_remote_datasets_and_refuses_remote_register() {
        let root = folo_test_support::TestDir::new("mcp-confine-remote-datasets");
        let (remote_dir, local_dir) = (root.join("remote_server"), root.join("local_client"));
        std::fs::create_dir_all(&remote_dir).unwrap();
        std::fs::create_dir_all(&local_dir).unwrap();
        std::fs::write(root.join("outside.jpg"), b"not-allowed").unwrap();

        let remote_store = Arc::new(folo_server::RealStore::open(remote_dir.clone()).device("cpu"));
        let ds = synth_dataset(&remote_store, "remote_shapes", 4, &["circle"], 1);

        let remote_proxy = Arc::new(
            HttpStore::new("https://gpu.example.com:7878", None)
                .assume_data_dir(Some("/nonexistent/remote-gpu-server/folo".into())),
        );
        let server = FoloMcp::new(remote_store.clone(), Some(remote_proxy), opts(&local_dir, true));

        assert_eq!(call_ok(&server, "list_datasets", json!({})).await["total"], 1);
        assert_eq!(call_ok(&server, "get_dataset", json!({ "dataset_id": ds.id })).await["id"], ds.id);
        assert_eq!(call_ok(&server, "list_dataset_images", json!({ "dataset_id": ds.id })).await["total"], 4);
        assert_eq!(call_code(&server, "register_dataset", json!({ "path": "." })).await, "not_supported");
        let pred = json!({ "model_id": "m_1", "image_path": "../outside.jpg" });
        assert_eq!(call_code(&server, "predict", pred).await, "path_outside_data_dir");

        let lan_proxy = Arc::new(
            HttpStore::new("http://192.168.1.5:7878", None)
                .assume_data_dir(Some(folo_api::json::path(&remote_dir))),
        );
        let lan_server = FoloMcp::new(remote_store.clone(), Some(lan_proxy), opts(&local_dir, true));
        assert_eq!(call_ok(&lan_server, "list_datasets", json!({})).await["total"], 0);
        let got = call_code(&lan_server, "get_dataset", json!({ "dataset_id": ds.id })).await;
        assert_eq!(got, "path_outside_data_dir");
        remote_store.shutdown();
    }

    #[tokio::test]
    async fn confined_local_proxy_enforces_shared_fs_and_safe_register_rollback() {
        let root = folo_test_support::TestDir::new("mcp-confine-local-proxy-rollback");
        let (server_dir, other_dir, outside_ds) =
            (root.join("server"), root.join("other"), root.join("outside_ds"));
        std::fs::create_dir_all(outside_ds.join("images/train")).unwrap();
        std::fs::create_dir_all(outside_ds.join("labels/train")).unwrap();
        write_rgb(&outside_ds.join("images/train/a.png"), 16, 16, [1, 2, 3]);
        std::fs::write(outside_ds.join("labels/train/a.txt"), "0 0.5 0.5 0.4 0.4\n").unwrap();
        std::fs::write(outside_ds.join("data.yaml"), "train: images/train\nnames: [box]\n").unwrap();

        let sneaky = server_dir.join("sneaky");
        std::fs::create_dir_all(&sneaky).unwrap();
        let outside_yaml =
            format!("path: {}\ntrain: images/train\nnames: [box]\n", folo_api::json::path(&outside_ds));
        std::fs::write(sneaky.join("data.yaml"), &outside_yaml).unwrap();
        std::fs::create_dir_all(&other_dir).unwrap();

        let store = Arc::new(folo_server::RealStore::open(server_dir.clone()).device("cpu"));
        let preexisting = store
            .register_dataset(RegisterDataset {
                name: Some("preexisting".into()),
                path: folo_api::json::path(&outside_ds),
                format: Default::default(),
            })
            .unwrap();
        let inside_synth = synth_dataset(&store, "inside", 4, &["circle"], 2);

        let srv = LoopbackServer::start(store.clone()).await;
        let http = Arc::new(HttpStore::new(&srv.url, None));

        let same_dir = proxy_mcp_with(http.clone(), &server_dir, true);
        let listed = call_ok(&same_dir, "list_datasets", json!({})).await;
        assert_eq!((&listed["total"], &listed["items"][0]["id"]), (&json!(1), &json!(inside_synth.id)));

        assert_eq!(
            call_code(&same_dir, "register_dataset", json!({ "path": "sneaky" })).await,
            "path_outside_data_dir"
        );
        let on_server: Vec<String> = store.list_datasets().unwrap().into_iter().map(|d| d.id).collect();
        assert!(on_server.len() == 2 && on_server.contains(&preexisting.id), "{on_server:?}");
        assert_eq!(std::fs::read_dir(server_dir.join("cache").join("datasets")).unwrap().count(), 2);

        // Manifest edited mid-session invalidates cached verdict immediately inside recheck window.
        std::fs::write(std::path::Path::new(&inside_synth.path).join("data.yaml"), &outside_yaml).unwrap();
        let ds_arg = json!({ "dataset_id": inside_synth.id });
        assert_eq!(call_code(&same_dir, "get_dataset", ds_arg.clone()).await, "path_outside_data_dir");
        let train_arg = json!({ "dataset_id": inside_synth.id, "epochs": 1 });
        assert_eq!(call_code(&same_dir, "train", train_arg).await, "path_outside_data_dir");

        let other_mcp = proxy_mcp_with(http, &other_dir, true);
        assert_eq!(call_ok(&other_mcp, "list_datasets", json!({})).await["total"], 0);
        assert_eq!(call_code(&other_mcp, "get_dataset", ds_arg).await, "path_outside_data_dir");

        srv.shutdown().await;
        store.shutdown();
    }

    #[tokio::test]
    async fn confined_proxy_rejects_remote_host_and_missing_data_dir() {
        let home = folo_test_support::TestDir::new("mcp-confine-remote-or-legacy");
        let sys_body = serde_json::to_string(&folo_api::SystemResponse {
            system: folo_api::SystemInfo {
                cpu: folo_api::CpuInfo { name: "c".into(), threads: 1, util: 0.0 },
                memory: folo_api::MemoryInfo { used_bytes: 1, total_bytes: 2 },
                gpus: vec![],
            },
            data_dir: None,
            features: vec![],
            capabilities: None,
            gpu_pool: None,
        })
        .unwrap();
        let (url, srv) = spawn_canned_http(vec![
            ("200 OK", r#"{"status":"ok","version":"0.1.0","mock":false,"features":[]}"#.into()),
            ("200 OK", sys_body),
        ]);
        let server = proxy_mcp(&url, home.path(), true);
        let args = json!({ "name": "s", "images": 4, "classes": ["circle"], "imgsz": 64 });
        assert_eq!(call_code(&server, "create_synthetic_dataset", args).await, "path_outside_data_dir");
        let reqs = srv.join().unwrap();
        assert!(reqs[0].starts_with("GET /api/health") && reqs[1].starts_with("GET /api/system"));
    }
}
