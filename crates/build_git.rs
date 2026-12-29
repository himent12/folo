//! Commit identity shared by the CLI version string and Colab's source installer.

use std::path::Path;
use std::process::Command;

/// Full commit when available. Only the Colab installer also needs to track local release tags.
pub fn revision(watch_tags: bool) -> Option<String> {
    println!("cargo:rerun-if-changed=../build_git.rs");
    println!("cargo:rerun-if-env-changed=FOLO_GIT_SHA");
    let pinned = std::env::var("FOLO_GIT_SHA").ok().filter(|s| !s.is_empty());
    resolve_revision(pinned, watch_tags, checkout_revision)
}

fn resolve_revision(
    pinned: Option<String>,
    watch_tags: bool,
    query: impl FnOnce(bool) -> Option<String>,
) -> Option<String> {
    if pinned.is_some() && !watch_tags {
        return pinned;
    }
    let head = query(watch_tags);
    pinned.or(head)
}

/// Runs git in the crate directory; `None` when git is missing, this is not a checkout, or the output is empty.
pub(crate) fn git(args: &[&str]) -> Option<String> {
    let s = String::from_utf8(git_stdout(args)?).ok()?.trim().to_owned();
    (!s.is_empty()).then_some(s)
}

fn git_stdout(args: &[&str]) -> Option<Vec<u8>> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status.success().then_some(out.stdout)
}

fn recheck_revision() -> Option<String> {
    // Cargo's line protocol cannot represent every Git path. An intentionally absent
    // file keeps the revision and release tag fresh on subsequent incremental builds.
    let dir =
        std::env::var("OUT_DIR").ok().filter(|p| !p.contains(['\r', '\n'])).unwrap_or_else(|| ".".into());
    println!("cargo:rerun-if-changed={dir}/.folo-recheck-git");
    git(&["rev-parse", "--verify", "HEAD"])
}

/// Arguments for resolving the commit, symbolic name, and watch paths in one `git rev-parse` call.
fn rev_parse_args(watch_tags: bool) -> Vec<&'static str> {
    let mut args = vec!["rev-parse", "--git-path", "HEAD", "--git-path", "packed-refs"];
    if watch_tags {
        args.extend(["--git-path", "refs/tags"]);
    }
    args.extend([
        "--git-path",
        "refs/heads",
        "--git-path",
        "logs/refs/heads",
        "--revs-only",
        "HEAD",
        "--symbolic-full-name",
        "HEAD",
    ]);
    args
}

/// The first HEAD gives the object ID. Asking for its symbolic full name in the same
/// process gives refs/heads/<branch> or the literal HEAD for a detached checkout.
fn checkout_revision(watch_tags: bool) -> Option<String> {
    let args = rev_parse_args(watch_tags);
    let bytes = git_stdout(&args)?;
    parse_revision(&bytes, watch_tags, |path| {
        // A missing watch path would make Cargo re-run the script on every build.
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    })
    .unwrap_or_else(|()| recheck_revision())
}

fn parse_revision(output: &[u8], tags: bool, mut watch: impl FnMut(&Path)) -> Result<Option<String>, ()> {
    // Git prints paths verbatim. Validate all fields before emitting any watch directives.
    let output = std::str::from_utf8(output).map_err(|_| ())?;
    let fields: Vec<_> = output.lines().collect();
    if fields.iter().any(|f| f.is_empty() || f.contains('\r') || f.trim_end() != *f) {
        return Err(());
    }
    let (common, rest) = fields.split_at_checked(2 + usize::from(tags)).ok_or(())?;
    let [heads, logs, tail @ ..] = rest else { return Err(()) };
    let (sha, branch) = match tail {
        [] => (None, None), // --revs-only suppresses both names for an unborn HEAD.
        [id, name] if matches!(id.len(), 40 | 64) && id.bytes().all(|b| b.is_ascii_hexdigit()) => {
            let branch = if *name == "HEAD" {
                None
            } else {
                let short = name.strip_prefix("refs/heads/").ok_or(())?;
                // Cargo trims trailing whitespace, including Unicode whitespace allowed by Git.
                if short.split('/').any(|s| s.is_empty() || s == "." || s == ".." || s.trim_end() != s) {
                    return Err(());
                }
                Some(short)
            };
            (Some((*id).to_owned()), branch)
        }
        _ => return Err(()),
    };
    for path in common {
        watch(Path::new(path));
    }
    // With reftable, refs/heads is a placeholder file. A table update replaces tables.list
    // in the common repository or the worktree's private database, leaving HEAD unchanged.
    if Path::new(heads).is_file() {
        let private = Path::new(common[0]).with_file_name("reftable").join("tables.list");
        let shared = Path::new(common[1]).with_file_name("reftable").join("tables.list");
        watch(&private);
        if shared != private {
            watch(&shared);
        }
    } else if let Some(name) = branch {
        let loose = Path::new(heads).join(name);
        let log = Path::new(logs).join(name);
        // After pack-refs, the next commit creates a loose ref without changing HEAD or
        // packed-refs. Prefer the branch's reflog, or the enclosing directory if logs are off.
        if loose.is_file() {
            watch(&loose);
        } else if log.is_file() {
            watch(&log);
        } else if let Some(dir) = loose.ancestors().skip(1).find(|p| p.is_dir()) {
            watch(dir);
        }
    } else if sha.is_none() {
        watch(Path::new(heads));
    }
    Ok(sha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_revision_skips_git_unless_watching_tags() {
        let pinned = "a".repeat(40);
        let got = resolve_revision(Some(pinned.clone()), false, |_| {
            panic!("pinned build without tag watch must not spawn git")
        });
        assert_eq!(got.as_deref(), Some(pinned.as_str()));

        let mut queried_tags = false;
        let got = resolve_revision(Some(pinned.clone()), true, |watch_tags| {
            queried_tags = watch_tags;
            Some("b".repeat(40))
        });
        assert!(queried_tags);
        assert_eq!(got.as_deref(), Some(pinned.as_str()));

        let got = resolve_revision(None, false, |watch_tags| {
            assert!(!watch_tags);
            Some("c".repeat(40))
        });
        assert_eq!(got, Some("c".repeat(40)));
    }

    #[test]
    fn watch_loose_or_packed_branch_and_handle_detached_and_unborn_heads() {
        let dir = folo_test_support::TestDir::new("git-revision");
        let heads = dir.join("refs/heads");
        let nested_dir = heads.join("nested");
        let logs = dir.join("logs/refs/heads");
        std::fs::create_dir_all(&heads).unwrap();
        let loose = nested_dir.join("topic");
        let log = logs.join("nested/topic");
        let sha = "1234567890abcdef1234567890abcdef12345678";
        let paths =
            format!("private/HEAD\r\nshared/packed-refs\r\n{}\r\n{}", heads.display(), logs.display());
        let common = [Path::new("private/HEAD"), Path::new("shared/packed-refs")];
        for hash in [sha, &"a".repeat(64)] {
            let mut watched = Vec::new();
            let output = format!("{paths}\r\n{hash}\r\nHEAD\r\n");
            let detached = parse_revision(output.as_bytes(), false, |p| watched.push(p.to_owned()));
            assert_eq!(detached.unwrap().as_deref(), Some(hash));
            assert_eq!(watched, common);
        }
        let mut unborn = Vec::new();
        let got = parse_revision(paths.as_bytes(), false, |p| unborn.push(p.to_owned())).unwrap();
        assert_eq!(got, None);
        assert_eq!(unborn, [common[0], common[1], &heads]);
        let output = format!("{paths}\n{sha}\nrefs/heads/nested/topic\n");
        for expected in [&heads, &nested_dir, &log, &loose] {
            if expected == &nested_dir {
                std::fs::create_dir_all(expected).unwrap();
            } else if expected != &heads {
                std::fs::create_dir_all(expected.parent().unwrap()).unwrap();
                std::fs::write(expected, sha).unwrap();
            }
            let mut watched = Vec::new();
            let got = parse_revision(output.as_bytes(), false, |p| watched.push(p.to_owned()));
            assert_eq!(got.unwrap().as_deref(), Some(sha));
            assert_eq!(watched, [common[0], common[1], expected]);
        }
    }

    #[test]
    fn watch_reftable_indexes_for_main_and_linked_worktree() {
        let dir = folo_test_support::TestDir::new("git-reftable");
        let heads = dir.join("heads");
        std::fs::write(&heads, "placeholder").unwrap();
        let sha = "a".repeat(40);
        // Main repository: private and shared roots coincide, so tables.list is watched once.
        let main_unborn = format!(".git/HEAD\n.git/packed-refs\n{}\n.git/logs/refs/heads\n", heads.display());
        let mut watched = Vec::new();
        assert_eq!(parse_revision(main_unborn.as_bytes(), false, |p| watched.push(p.to_owned())), Ok(None));
        assert_eq!(watched, [".git/HEAD", ".git/packed-refs", ".git/reftable/tables.list"].map(Path::new));

        // Linked worktree: private worktree database and shared repository database differ.
        for name in ["HEAD", "refs/heads/nested/topic"] {
            let output = format!(
                "private/HEAD\nshared/packed-refs\nshared/refs/tags\n{}\nlogs/refs/heads\n{sha}\n{name}\n",
                heads.display(),
            );
            let mut watched = Vec::new();
            parse_revision(output.as_bytes(), true, |p| watched.push(p.to_owned())).unwrap();
            assert_eq!(
                watched,
                [
                    "private/HEAD",
                    "shared/packed-refs",
                    "shared/refs/tags",
                    "private/reftable/tables.list",
                    "shared/reftable/tables.list",
                ]
                .map(Path::new)
            );
        }
    }

    #[test]
    fn malformed_or_ambiguous_responses_do_not_emit_partial_watches() {
        let paths = "private/HEAD\nshared/packed-refs\nshared/refs/heads\nshared/logs/refs/heads";
        let sha = "a".repeat(40);
        let prefix = format!("{paths}\n{sha}\n");
        let reject = |input: &[u8]| {
            assert!(parse_revision(input, false, |_| panic!("unexpected watch")).is_err());
        };
        for name in [
            "",
            "HEAD\nextra",
            "refs/tags/HEAD",
            "refs/heads/",
            "refs/heads/../packed-refs",
            "refs/heads/./main",
            "refs/heads/topic\u{a0}",
            "refs/heads/team\u{2003}/topic",
        ] {
            reject(format!("{prefix}{name}\n").as_bytes());
        }
        // Ambiguous HEAD (e.g. refs/tags/HEAD exists): rev-parse emits only the SHA line.
        reject(prefix.as_bytes());
        // Bare CR or trailing whitespace in watch paths.
        reject(
            format!("private/foo\rbar/HEAD\nshared/packed-refs\nshared/refs/heads\nshared/logs/refs/heads\n{sha}\nHEAD\n")
                .as_bytes(),
        );
        reject(
            format!(
                "private/HEAD \nshared/packed-refs\nshared/refs/heads\nshared/logs/refs/heads\n{sha}\nHEAD\n"
            )
            .as_bytes(),
        );
        reject(&[prefix.as_bytes(), b"refs/heads/team/\xff\n"].concat());
        reject(format!("{paths}\ninvalid\nHEAD").as_bytes());
        reject(format!("extra\n{prefix}HEAD").as_bytes());
        reject(b"private/HEAD");
        assert!(parse_revision(format!("{prefix}refs/heads/team/café\n").as_bytes(), false, |_| {}).is_ok());
    }

    #[test]
    fn real_git_checkout_handles_branches_packed_refs_dirty_detached_worktree_and_ambiguous_head() {
        let dir = folo_test_support::TestDir::new("git-real-checkout");
        let repo = dir.join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        let git_cmd = |cwd: &Path, args: &[&str]| {
            let out = Command::new("git")
                .current_dir(cwd)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_COMMON_DIR")
                .env_remove("GIT_INDEX_FILE")
                .env_remove("GIT_OBJECT_DIRECTORY")
                .args([
                    "-c",
                    "init.defaultRefFormat=files",
                    "-c",
                    "core.logAllRefUpdates=true",
                    "-c",
                    "user.name=FOLO Test",
                    "-c",
                    "user.email=test@example.invalid",
                    "-c",
                    "commit.gpgsign=false",
                    "-c",
                    "tag.gpgsign=false",
                ])
                .args(args)
                .output()
                .expect("git must be available");
            assert!(out.status.success(), "git {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap().trim().to_owned()
        };
        let probe = |cwd: &Path, git_dir: Option<&Path>, watch_tags: bool| {
            let mut cmd = Command::new("git");
            cmd.current_dir(cwd)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_COMMON_DIR")
                .env_remove("GIT_INDEX_FILE")
                .env_remove("GIT_OBJECT_DIRECTORY");
            if let Some(gd) = git_dir {
                cmd.env("GIT_DIR", gd).env("GIT_WORK_TREE", cwd);
            }
            let out = cmd.args(rev_parse_args(watch_tags)).output().unwrap();
            assert!(out.status.success());
            let mut watches = Vec::new();
            let parsed = parse_revision(&out.stdout, watch_tags, |p| {
                if p.exists() {
                    watches.push(p.to_string_lossy().replace('\\', "/"));
                }
            });
            (parsed, watches)
        };

        git_cmd(&repo, &["init", "-q", "-b", "main"]);
        git_cmd(&repo, &["config", "core.logAllRefUpdates", "true"]);
        let gd = repo.join(".git");

        // 1. Unborn HEAD
        let (parsed, watches) = probe(&repo, Some(&gd), false);
        assert_eq!(parsed, Ok(None));
        assert!(watches.iter().any(|w| w.ends_with("/HEAD")));
        assert!(watches.iter().any(|w| w.ends_with("/refs/heads")));

        // 2. Committed branch + dirty working tree (staged and unstaged edits do not alter identity)
        git_cmd(&repo, &["commit", "--allow-empty", "-q", "-m", "initial"]);
        let sha1 = git_cmd(&repo, &["rev-parse", "HEAD"]);
        std::fs::write(repo.join("dirty.txt"), "staged").unwrap();
        git_cmd(&repo, &["add", "dirty.txt"]);
        std::fs::write(repo.join("dirty.txt"), "unstaged").unwrap();
        let (parsed, watches) = probe(&repo, Some(&gd), true);
        assert_eq!(parsed, Ok(Some(sha1.clone())));
        assert!(watches.iter().any(|w| w.ends_with("/refs/heads/main")));
        assert!(watches.iter().any(|w| w.ends_with("/refs/tags")));

        // 3. Packed refs with reflog, then without reflog
        git_cmd(&repo, &["pack-refs", "--all"]);
        let (parsed, watches) = probe(&repo, Some(&gd), false);
        assert_eq!(parsed, Ok(Some(sha1.clone())));
        assert!(watches.iter().any(|w| w.ends_with("/logs/refs/heads/main")));
        assert!(watches.iter().any(|w| w.ends_with("/packed-refs")));

        std::fs::remove_file(gd.join("logs/refs/heads/main")).unwrap();
        let (parsed, watches) = probe(&repo, Some(&gd), false);
        assert_eq!(parsed, Ok(Some(sha1.clone())));
        assert!(watches.iter().any(|w| w.ends_with("/refs/heads")));

        // 4. Linked git worktree on its own branch
        let wt = dir.join("wt");
        git_cmd(&repo, &["worktree", "add", "-q", "-b", "nested/wt", wt.to_str().unwrap()]);
        let (parsed, watches) = probe(&wt, None, false);
        assert_eq!(parsed, Ok(Some(sha1.clone())));
        assert!(watches.iter().any(|w| w.contains("/worktrees/wt/HEAD")));
        assert!(watches.iter().any(|w| w.ends_with("/refs/heads/nested/wt")));

        // 5. Detached HEAD in linked worktree
        git_cmd(&wt, &["switch", "-q", "--detach", "HEAD"]);
        let (parsed, watches) = probe(&wt, None, false);
        assert_eq!(parsed, Ok(Some(sha1.clone())));
        assert!(watches.iter().any(|w| w.contains("/worktrees/wt/HEAD")));
        assert!(!watches.iter().any(|w| w.ends_with("/refs/heads/nested/wt")));

        // 6. Ambiguous HEAD (refs/tags/HEAD present) triggers safe Err fallback without partial watches
        git_cmd(&repo, &["update-ref", "refs/tags/HEAD", "HEAD"]);
        let (parsed, watches) = probe(&repo, Some(&gd), false);
        assert!(parsed.is_err());
        assert!(watches.is_empty());
    }
}
