//! Commit identity shared by the CLI version string and Colab's source installer.

use std::path::Path;
use std::process::Command;

/// Full commit when available. Release builders can pass the identity without a .git directory.
pub fn revision() -> Option<String> {
    println!("cargo:rerun-if-changed=../build_git.rs");
    println!("cargo:rerun-if-env-changed=FOLO_GIT_SHA");
    watch_git_head();
    std::env::var("FOLO_GIT_SHA").ok().filter(|s| !s.is_empty()).or_else(|| git(&["rev-parse", "HEAD"]))
}

/// Runs git in the crate directory; `None` when git is missing, this is not a checkout, or the output is empty.
pub(crate) fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    let s = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (out.status.success() && !s.is_empty()).then_some(s)
}

/// Re-runs this script when HEAD moves: HEAD itself, the branch ref it points to and packed-refs. Only paths that
/// exist are emitted (a missing one would make cargo re-run the script on every build).
fn watch_git_head() {
    let mut paths = vec!["HEAD".to_string(), "packed-refs".to_string()];
    paths.extend(git(&["symbolic-ref", "-q", "HEAD"]));
    for p in paths {
        if let Some(path) = git(&["rev-parse", "--git-path", &p])
            && Path::new(&path).exists()
        {
            println!("cargo:rerun-if-changed={path}");
        }
    }
}
