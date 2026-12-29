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
    // Use show-ref --verify --head --hash so an unborn HEAD never falls back via DWIM
    // to an unrelated refs/heads/HEAD or refs/tags/HEAD.
    git(&["show-ref", "--verify", "--head", "--hash", "HEAD"])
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

fn direct_symref(head_path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(head_path).ok()?;
    let line = raw.strip_suffix("\r\n").or_else(|| raw.strip_suffix('\n')).unwrap_or(&raw);
    let rest = line.strip_prefix("ref:")?;
    let target = rest.trim_start_matches([' ', '\t']);
    (target.len() < rest.len() && !target.is_empty()).then(|| target.to_owned())
}

fn parse_revision(output: &[u8], tags: bool, mut watch: impl FnMut(&Path)) -> Result<Option<String>, ()> {
    // Git prints paths verbatim. Validate all fields and watch roots before emitting any Cargo directives.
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
                // Reject refs/heads/HEAD (an unborn HEAD can resolve to it via DWIM) and
                // segments Cargo would mangle via trailing whitespace trimming.
                if short == "HEAD"
                    || short.split('/').any(|s| s.is_empty() || s == "." || s == ".." || s.trim_end() != s)
                {
                    return Err(());
                }
                Some(short)
            };
            (Some((*id).to_owned()), branch)
        }
        _ => return Err(()),
    };

    let head_path = Path::new(common[0]);
    let heads_path = Path::new(heads);
    let mut extra = Vec::new();
    // With reftable, refs/heads is a placeholder file. A table update replaces tables.list
    // in the common repository or the worktree's private database, leaving HEAD unchanged.
    if heads_path.is_file() {
        let private = head_path.with_file_name("reftable").join("tables.list");
        let shared = Path::new(common[1]).with_file_name("reftable").join("tables.list");
        if !private.is_file() || !shared.is_file() {
            return Err(());
        }
        extra.push(private);
        if shared != extra[0] {
            extra.push(shared);
        }
    } else if let Some(name) = branch {
        // Ensure HEAD directly targets refs/heads/<name> rather than an indirect symref chain.
        let expected = format!("refs/heads/{name}");
        if direct_symref(head_path).as_deref() != Some(expected.as_str()) {
            return Err(());
        }
        let loose = heads_path.join(name);
        let log = Path::new(logs).join(name);
        // After pack-refs, the next commit creates a loose ref without changing HEAD or
        // packed-refs. Prefer the branch's reflog, or the deepest existing directory under refs/heads.
        if loose.is_file() {
            extra.push(loose);
        } else if log.is_file() {
            extra.push(log);
        } else {
            let dir = loose
                .ancestors()
                .skip(1)
                .take_while(|p| p.starts_with(heads_path))
                .find(|p| p.is_dir())
                .ok_or(())?;
            extra.push(dir.to_path_buf());
        }
    } else if sha.is_none() {
        // Unborn HEAD in the files backend: require a direct refs/heads/* symref and an
        // existing refs/heads directory so the first commit cannot go unnoticed.
        if !heads_path.is_dir()
            || !direct_symref(head_path).is_some_and(|target| target.starts_with("refs/heads/"))
        {
            return Err(());
        }
        extra.push(heads_path.to_path_buf());
    } else if !head_path.is_file() {
        return Err(());
    }

    for path in common {
        watch(Path::new(path));
    }
    for path in &extra {
        watch(path);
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
        let head = dir.join("private/HEAD");
        let packed = dir.join("shared/packed-refs");
        let heads = dir.join("shared/refs/heads");
        let nested_dir = heads.join("nested");
        let logs = dir.join("shared/logs/refs/heads");
        std::fs::create_dir_all(head.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&heads).unwrap();
        let loose = nested_dir.join("topic");
        let log = logs.join("nested/topic");
        let sha = "1234567890abcdef1234567890abcdef12345678";
        let paths = format!(
            "{}\r\n{}\r\n{}\r\n{}",
            head.display(),
            packed.display(),
            heads.display(),
            logs.display()
        );
        let common = [head.as_path(), packed.as_path()];

        // Detached HEAD (SHA-1 and SHA-256)
        for hash in [sha, &"a".repeat(64)] {
            std::fs::write(&head, format!("{hash}\n")).unwrap();
            let mut watched = Vec::new();
            let output = format!("{paths}\r\n{hash}\r\nHEAD\r\n");
            let detached = parse_revision(output.as_bytes(), false, |p| watched.push(p.to_owned()));
            assert_eq!(detached.unwrap().as_deref(), Some(hash));
            assert_eq!(watched, common);
        }

        // Unborn HEAD pointing to refs/heads/nested/topic
        std::fs::write(&head, "ref: refs/heads/nested/topic\n").unwrap();
        let mut unborn = Vec::new();
        let got = parse_revision(paths.as_bytes(), false, |p| unborn.push(p.to_owned())).unwrap();
        assert_eq!(got, None);
        assert_eq!(unborn, [common[0], common[1], &heads]);

        // Unborn HEAD pointing outside refs/heads falls back without emitting partial watches
        std::fs::write(&head, "ref: refs/custom/current\n").unwrap();
        assert!(parse_revision(paths.as_bytes(), false, |_| panic!("unexpected watch")).is_err());

        // Indirect symref falls back without emitting partial watches
        let output = format!("{paths}\n{sha}\nrefs/heads/nested/topic\n");
        std::fs::write(&head, "ref: refs/heads/alias\n").unwrap();
        assert!(parse_revision(output.as_bytes(), false, |_| panic!("unexpected watch")).is_err());

        // Direct branch watch precedence: refs/heads -> refs/heads/nested -> reflog -> loose ref
        std::fs::write(&head, "ref: refs/heads/nested/topic\n").unwrap();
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

        // Missing refs/heads directory for unborn or packed branch without reflog falls back cleanly
        std::fs::remove_dir_all(&heads).unwrap();
        std::fs::remove_file(&log).unwrap();
        assert!(parse_revision(paths.as_bytes(), false, |_| panic!("unexpected watch")).is_err());
        assert!(parse_revision(output.as_bytes(), false, |_| panic!("unexpected watch")).is_err());
    }

    #[test]
    fn watch_reftable_indexes_for_main_and_linked_worktree() {
        let dir = folo_test_support::TestDir::new("git-reftable");
        let main_git = dir.join("main-git");
        let main_heads = main_git.join("refs/heads");
        let main_table = main_git.join("reftable/tables.list");
        std::fs::create_dir_all(main_heads.parent().unwrap()).unwrap();
        std::fs::write(&main_heads, "placeholder").unwrap();
        let sha = "a".repeat(40);
        let main_unborn = format!(
            "{}\n{}\n{}\n{}\n",
            main_git.join("HEAD").display(),
            main_git.join("packed-refs").display(),
            main_heads.display(),
            main_git.join("logs/refs/heads").display()
        );
        // Placeholder refs/heads without reftable/tables.list falls back without partial watches.
        assert!(parse_revision(main_unborn.as_bytes(), false, |_| panic!("unexpected watch")).is_err());

        // Main repository: private and shared roots coincide, so tables.list is watched once.
        std::fs::create_dir_all(main_table.parent().unwrap()).unwrap();
        std::fs::write(&main_table, "0x0001.ref\n").unwrap();
        let mut watched = Vec::new();
        assert_eq!(parse_revision(main_unborn.as_bytes(), false, |p| watched.push(p.to_owned())), Ok(None));
        assert_eq!(watched, [main_git.join("HEAD"), main_git.join("packed-refs"), main_table.clone()]);

        // Linked worktree: private worktree database and shared repository database differ.
        let private_git = dir.join("worktree-git");
        let private_table = private_git.join("reftable/tables.list");
        std::fs::create_dir_all(private_table.parent().unwrap()).unwrap();
        std::fs::write(&private_table, "0x0001.ref\n").unwrap();
        for name in ["HEAD", "refs/heads/nested/topic"] {
            let output = format!(
                "{}\n{}\n{}\n{}\n{}\n{sha}\n{name}\n",
                private_git.join("HEAD").display(),
                main_git.join("packed-refs").display(),
                main_git.join("refs/tags").display(),
                main_heads.display(),
                main_git.join("logs/refs/heads").display(),
            );
            let mut watched = Vec::new();
            parse_revision(output.as_bytes(), true, |p| watched.push(p.to_owned())).unwrap();
            assert_eq!(
                watched,
                [
                    private_git.join("HEAD"),
                    main_git.join("packed-refs"),
                    main_git.join("refs/tags"),
                    private_table.clone(),
                    main_table.clone(),
                ]
            );
        }
    }

    #[test]
    fn malformed_or_ambiguous_responses_do_not_emit_partial_watches() {
        let dir = folo_test_support::TestDir::new("git-malformed");
        let head = dir.join("private/HEAD");
        let heads = dir.join("shared/refs/heads");
        std::fs::create_dir_all(head.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&heads).unwrap();
        std::fs::write(&head, "ref: refs/heads/team/café\n").unwrap();
        let paths = format!(
            "{}\n{}\n{}\n{}",
            head.display(),
            dir.join("shared/packed-refs").display(),
            heads.display(),
            dir.join("shared/logs/refs/heads").display()
        );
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
            "refs/heads/HEAD",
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
            format!(
                "private/foo\rbar/HEAD\nshared/packed-refs\nshared/refs/heads\nshared/logs/refs/heads\n{sha}\nHEAD\n"
            )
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
        let empty_cfg = dir.join("empty.gitconfig");
        std::fs::write(&empty_cfg, "").unwrap();
        let repo = dir.join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        let run_git = |cwd: &Path, git_dir: Option<&Path>, args: &[&str]| {
            let mut cmd = Command::new("git");
            cmd.current_dir(cwd)
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .env("GIT_CONFIG_GLOBAL", &empty_cfg)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_COMMON_DIR")
                .env_remove("GIT_INDEX_FILE")
                .env_remove("GIT_OBJECT_DIRECTORY");
            if let Some(gd) = git_dir {
                cmd.env("GIT_DIR", gd).env("GIT_WORK_TREE", cwd);
            }
            cmd.args([
                "-c",
                "init.defaultRefFormat=files",
                "-c",
                "core.logAllRefUpdates=true",
                "-c",
                "core.warnAmbiguousRefs=true",
                "-c",
                "protocol.file.allow=always",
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
            .expect("git must be available")
        };
        let git_cmd = |cwd: &Path, args: &[&str]| {
            let out = run_git(cwd, None, args);
            assert!(out.status.success(), "git {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap().trim().to_owned()
        };
        let probe = |cwd: &Path, git_dir: Option<&Path>, watch_tags: bool| {
            let out = run_git(cwd, git_dir, &rev_parse_args(watch_tags));
            assert!(out.status.success());
            let mut watches = Vec::new();
            let parsed = parse_revision(&out.stdout, watch_tags, |p| {
                if p.exists() {
                    watches.push(p.to_string_lossy().replace('\\', "/"));
                }
            });
            (parsed, watches)
        };
        let show_ref_head = |cwd: &Path| {
            let out = run_git(cwd, None, &["show-ref", "--verify", "--head", "--hash", "HEAD"]);
            out.status.success().then(|| String::from_utf8(out.stdout).unwrap().trim().to_owned())
        };

        git_cmd(&repo, &["init", "-q", "-b", "main"]);
        git_cmd(&repo, &["config", "core.logAllRefUpdates", "true"]);
        let gd = repo.join(".git");

        // 1. Unborn HEAD (and unborn HEAD without refs/heads dir triggers safe Err fallback)
        let (parsed, watches) = probe(&repo, Some(&gd), false);
        assert_eq!(parsed, Ok(None));
        assert!(watches.iter().any(|w| w.ends_with("/HEAD")));
        assert!(watches.iter().any(|w| w.ends_with("/refs/heads")));
        assert_eq!(show_ref_head(&repo), None);

        std::fs::remove_dir(gd.join("refs/heads")).unwrap();
        let (parsed, watches) = probe(&repo, Some(&gd), false);
        assert!(parsed.is_err());
        assert!(watches.is_empty());
        std::fs::create_dir(gd.join("refs/heads")).unwrap();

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

        // 4. Indirect symref (HEAD -> alias -> main) falls back cleanly while show-ref resolves HEAD
        git_cmd(&repo, &["symbolic-ref", "refs/heads/alias", "refs/heads/main"]);
        git_cmd(&repo, &["symbolic-ref", "HEAD", "refs/heads/alias"]);
        let (parsed, watches) = probe(&repo, Some(&gd), false);
        assert!(parsed.is_err());
        assert!(watches.is_empty());
        assert_eq!(show_ref_head(&repo).as_deref(), Some(sha1.as_str()));
        git_cmd(&repo, &["symbolic-ref", "HEAD", "refs/heads/main"]);

        // 5. Linked git worktree on its own branch, then detached HEAD
        let wt = dir.join("wt");
        git_cmd(&repo, &["worktree", "add", "-q", "-b", "nested/wt", wt.to_str().unwrap()]);
        let (parsed, watches) = probe(&wt, None, false);
        assert_eq!(parsed, Ok(Some(sha1.clone())));
        assert!(watches.iter().any(|w| w.contains("/worktrees/wt/HEAD")));
        assert!(watches.iter().any(|w| w.ends_with("/refs/heads/nested/wt")));

        git_cmd(&wt, &["switch", "-q", "--detach", "HEAD"]);
        let (parsed, watches) = probe(&wt, None, false);
        assert_eq!(parsed, Ok(Some(sha1.clone())));
        assert!(watches.iter().any(|w| w.contains("/worktrees/wt/HEAD")));
        assert!(!watches.iter().any(|w| w.ends_with("/refs/heads/nested/wt")));
        assert_eq!(show_ref_head(&wt).as_deref(), Some(sha1.as_str()));

        // 6. Submodule checkout resolves its own commit and watch roots cleanly
        let sup = dir.join("super");
        std::fs::create_dir_all(&sup).unwrap();
        git_cmd(&sup, &["init", "-q", "-b", "main"]);
        git_cmd(&sup, &["commit", "--allow-empty", "-q", "-m", "super"]);
        git_cmd(&sup, &["submodule", "-q", "add", repo.to_str().unwrap(), "vendor/sub"]);
        let sm = sup.join("vendor/sub");
        let (parsed, watches) = probe(&sm, None, false);
        assert_eq!(parsed, Ok(Some(sha1.clone())));
        assert!(watches.iter().any(|w| w.contains("/modules/vendor/sub/HEAD")));
        assert!(watches.iter().any(|w| w.ends_with("/refs/heads/main")));

        // 7. Ambiguous HEAD (born + refs/tags/HEAD) and unborn HEAD shadowed by refs/heads/HEAD or refs/tags/HEAD
        git_cmd(&repo, &["update-ref", "refs/tags/HEAD", "HEAD"]);
        let (parsed, watches) = probe(&repo, Some(&gd), false);
        assert!(parsed.is_err());
        assert!(watches.is_empty());
        assert_eq!(show_ref_head(&repo).as_deref(), Some(sha1.as_str()));

        git_cmd(&repo, &["update-ref", "refs/heads/HEAD", "HEAD"]);
        git_cmd(&repo, &["switch", "-q", "--orphan", "unborn-shadowed"]);
        let (parsed, watches) = probe(&repo, Some(&gd), false);
        assert!(parsed.is_err());
        assert!(watches.is_empty());
        assert_eq!(show_ref_head(&repo), None);

        git_cmd(&repo, &["update-ref", "-d", "refs/tags/HEAD"]);
        let (parsed, watches) = probe(&repo, Some(&gd), false);
        assert!(parsed.is_err());
        assert!(watches.is_empty());
        assert_eq!(show_ref_head(&repo), None);
    }
}
