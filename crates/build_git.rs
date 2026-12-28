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
    let out = Command::new("git").args(args).output().ok()?;
    let s = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (out.status.success() && !s.is_empty()).then_some(s)
}

/// Resolve all watch paths and the commit in one process. Let Git locate both worktree-private
/// and shared paths. With --revs-only an unborn HEAD gives just the paths, no literal "HEAD".
fn checkout_revision(watch_tags: bool) -> Option<String> {
    let branch = git(&["symbolic-ref", "-q", "HEAD"]);
    let mut args = vec!["rev-parse", "--git-path", "HEAD", "--git-path", "packed-refs"];
    if watch_tags {
        args.extend(["--git-path", "refs/tags"]);
    }
    let log;
    if let Some(name) = &branch {
        log = format!("logs/{name}");
        args.extend(["--git-path", name, "--git-path", &log]);
    }
    args.extend(["--revs-only", "HEAD"]);
    let Some(output) = git(&args) else {
        // A non-UTF-8 checkout path need not prevent us from reading the ASCII commit.
        return git(&["rev-parse", "--verify", "HEAD"]);
    };
    parse_revision(&output, watch_tags, branch.is_some(), |path| {
        // A missing watch path would make Cargo re-run the script on every build.
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    })
}

fn parse_revision(output: &str, tags: bool, branch: bool, mut watch: impl FnMut(&Path)) -> Option<String> {
    let mut lines = output.lines();
    for path in lines.by_ref().take(2 + usize::from(tags)) {
        watch(Path::new(path));
    }
    if branch {
        let loose = Path::new(lines.next()?);
        let log = Path::new(lines.next()?);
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
    let sha = lines.next()?;
    (matches!(sha.len(), 40 | 64) && sha.bytes().all(|b| b.is_ascii_hexdigit()) && lines.next().is_none())
        .then(|| sha.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_loose_or_packed_branch_and_handle_detached_and_unborn_heads() {
        let dir = folo_test_support::TestDir::new("git-revision");
        let heads = dir.join("refs/heads");
        std::fs::create_dir_all(&heads).unwrap();
        let loose = heads.join("topic");
        let log = dir.join("reflog");
        let sha = "1234567890abcdef1234567890abcdef12345678";
        let paths = "private/HEAD\r\nshared/packed-refs";
        assert_eq!(parse_revision(&format!("{paths}\r\n{sha}"), false, false, |_| {}).as_deref(), Some(sha));
        let output = format!("{paths}\r\nshared/refs/tags\r\n{}\r\n{}", loose.display(), log.display());
        assert_eq!(parse_revision(&output, true, true, |_| {}), None);
        for expected in [&heads, &log, &loose] {
            if expected != &heads {
                std::fs::write(expected, sha).unwrap();
            }
            let mut watched = Vec::new();
            let got =
                parse_revision(&format!("{output}\r\n{sha}"), true, true, |p| watched.push(p.to_owned()));
            assert_eq!(got.as_deref(), Some(sha));
            assert_eq!(watched.len(), 4);
            assert_eq!(watched[2], Path::new("shared/refs/tags"));
            assert_eq!(&watched[3], expected);
        }
    }
}
