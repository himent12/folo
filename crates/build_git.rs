//! Commit identity shared by the CLI version string and Colab's source installer.

use std::path::Path;
use std::process::Command;

/// Full commit when available. Only the Colab installer also needs to track local release tags.
pub fn revision(watch_tags: bool) -> Option<String> {
    println!("cargo:rerun-if-changed=../build_git.rs");
    println!("cargo:rerun-if-env-changed=FOLO_GIT_SHA");
    let pinned = std::env::var("FOLO_GIT_SHA").ok().filter(|s| !s.is_empty());
    if pinned.is_some() && !watch_tags {
        return pinned;
    }
    let head = checkout_revision(watch_tags);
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

// A successful symbolic-ref is not a detached HEAD. Cargo trims trailing whitespace
// in directives, including Unicode whitespace allowed in a Git ref name.
fn branch_name(bytes: &[u8]) -> Result<&str, ()> {
    let raw = std::str::from_utf8(bytes).map_err(|_| ())?;
    let name = raw.strip_suffix("\r\n").or_else(|| raw.strip_suffix('\n')).unwrap_or(raw);
    if !name.starts_with("refs/") || name.contains(['\r', '\n']) || name.split('/').any(|s| s.trim_end() != s)
    {
        return Err(());
    }
    Ok(name)
}

fn recheck_revision() -> Option<String> {
    // Cargo's line protocol cannot represent every Git path. An intentionally absent
    // file keeps the revision and release tag fresh on subsequent incremental builds.
    let dir =
        std::env::var("OUT_DIR").ok().filter(|p| !p.contains(['\r', '\n'])).unwrap_or_else(|| ".".into());
    println!("cargo:rerun-if-changed={dir}/.folo-recheck-git");
    git(&["rev-parse", "--verify", "HEAD"])
}

/// Resolve all watch paths and the commit in one process. Let Git locate both worktree-private
/// and shared paths. With --revs-only an unborn HEAD gives just the paths, no literal "HEAD".
fn checkout_revision(watch_tags: bool) -> Option<String> {
    let raw = git_stdout(&["symbolic-ref", "-q", "HEAD"]);
    let Ok(branch) = raw.as_deref().map(branch_name).transpose() else { return recheck_revision() };
    let mut args = vec!["rev-parse", "--git-path", "HEAD", "--git-path", "packed-refs"];
    if watch_tags {
        args.extend(["--git-path", "refs/tags"]);
    }
    let log;
    if let Some(name) = branch {
        log = format!("logs/{name}");
        args.extend(["--git-path", name, "--git-path", &log]);
    }
    args.extend(["--revs-only", "HEAD"]);
    let bytes = git_stdout(&args)?;
    let Ok(output) = std::str::from_utf8(&bytes) else { return recheck_revision() };
    parse_revision(output, watch_tags, branch.is_some(), |path| {
        // A missing watch path would make Cargo re-run the script on every build.
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    })
    .unwrap_or_else(|()| recheck_revision())
}

fn parse_revision(
    output: &str,
    tags: bool,
    branch: bool,
    mut watch: impl FnMut(&Path),
) -> Result<Option<String>, ()> {
    // Git emits paths verbatim. Validate the complete response before printing any Cargo directives.
    let fields: Vec<_> = output.lines().collect();
    let common = 2 + usize::from(tags);
    let (paths, tail) = fields.split_at_checked(common + 2 * usize::from(branch)).ok_or(())?;
    let sha = match tail {
        [] => None, // unborn HEAD
        [s] if matches!(s.len(), 40 | 64) && s.bytes().all(|b| b.is_ascii_hexdigit()) => {
            Some((*s).to_owned())
        }
        _ => return Err(()),
    };
    for path in &paths[..common] {
        watch(Path::new(path));
    }
    if let [loose, log] = &paths[common..] {
        let (loose, log) = (Path::new(loose), Path::new(log));
        // After pack-refs, the next commit creates a loose ref without changing HEAD or
        // packed-refs. Prefer the branch's reflog, or the enclosing directory if logs are off.
        if loose.is_file() {
            watch(loose);
        } else if log.is_file() {
            watch(log);
        } else if let Some(dir) = loose.ancestors().skip(1).find(|p| p.is_dir()) {
            watch(dir);
        }
    }
    Ok(sha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_names_must_survive_cargo_watch_parsing() {
        for suffix in ["", "\n", "\r\n"] {
            let raw = format!("refs/heads/team/café{suffix}");
            assert_eq!(branch_name(raw.as_bytes()), Ok("refs/heads/team/café"));
        }
        assert!(branch_name(b"refs/heads/team/\xff\n").is_err());
        for name in ["refs/heads/team/topic\u{a0}\n", "refs/heads/team\u{2003}/topic\n"] {
            assert!(branch_name(name.as_bytes()).is_err());
        }
    }

    #[test]
    fn watch_loose_or_packed_branch_and_handle_detached_and_unborn_heads() {
        let dir = folo_test_support::TestDir::new("git-revision");
        let heads = dir.join("refs/heads");
        std::fs::create_dir_all(&heads).unwrap();
        let loose = heads.join("nested/topic");
        let log = dir.join("reflog");
        let sha = "1234567890abcdef1234567890abcdef12345678";
        let paths = "private/HEAD\r\nshared/packed-refs";
        let common = [Path::new("private/HEAD"), Path::new("shared/packed-refs")];
        let sha256 = "a".repeat(64);
        for hash in [sha, sha256.as_str()] {
            let mut watched = Vec::new();
            let detached = parse_revision(&format!("{paths}\r\n{hash}\r\n"), false, false, |p| {
                watched.push(p.to_owned());
            });
            assert_eq!(detached.unwrap().as_deref(), Some(hash));
            assert_eq!(watched, common);
        }
        let output = format!("{paths}\r\nshared/refs/tags\r\n{}\r\n{}", loose.display(), log.display());
        let mut unborn = Vec::new();
        assert_eq!(parse_revision(&output, true, true, |p| unborn.push(p.to_owned())), Ok(None));
        assert_eq!(unborn, [common[0], common[1], Path::new("shared/refs/tags"), &heads]);
        for expected in [&heads, &log, &loose] {
            if expected != &heads {
                std::fs::create_dir_all(expected.parent().unwrap()).unwrap();
                std::fs::write(expected, sha).unwrap();
            }
            let mut watched = Vec::new();
            let got =
                parse_revision(&format!("{output}\r\n{sha}"), true, true, |p| watched.push(p.to_owned()));
            assert_eq!(got.unwrap().as_deref(), Some(sha));
            assert_eq!(watched, [common[0], common[1], Path::new("shared/refs/tags"), expected]);
        }
    }

    #[test]
    fn malformed_paths_fall_back_before_any_watches_are_emitted() {
        let sha = "1234567890abcdef1234567890abcdef12345678";
        let output = format!("private/HEAD\nshared\npath/packed-refs\n{sha}");
        let extra = format!("private/HEAD\nshared/packed-refs\n{sha}\nextra");
        for bad in [output.as_str(), extra.as_str(), "private/HEAD\nshared/packed-refs\nHEAD", "private/HEAD"]
        {
            assert!(parse_revision(bad, false, false, |_| panic!("unexpected watch")).is_err());
        }
    }
}
