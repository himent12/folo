//! `folo weights`: published pretrained weights downloaded from a GitHub release into a local cache, and
//! name → path resolution behind `folo train --weights <name>` and `--model <name>` (docs/CLI.md, Weights).

mod condense;
pub(crate) mod download;
mod soup;
mod tables;

pub(crate) use tables::{Epochs, inspect};

use std::io::Read;
use std::path::{Path, PathBuf};

use folo_api::json;
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::{WeightsCommand, WeightsPullArgs};
use crate::output::{CliError, Out};

pub use folo_api::weights::{PUBLISHED, Published, SUMS, cache_dir, find};

/// Resolves a `.folo` path as given, or a published name to its cached file (an existing file always wins).
pub fn resolve(arg: &Path) -> Result<PathBuf, CliError> {
    if arg.is_file() {
        return Ok(arg.to_path_buf());
    }
    let Some(p) = arg.to_str().and_then(find) else {
        let hint = format!(
            "pass a .folo file, e.g. runs/<name>/weights/best.folo from `folo train`, or a published name ({})",
            folo_api::weights::names()
        );
        let err = if arg.is_dir() {
            usage_err(format!("{} is a directory, not a .folo weights file", json::path(arg)))
        } else {
            not_found_err("model_not_found", format!("{} does not exist", json::path(arg)))
        };
        return Err(err.hint(hint));
    };
    let path = cache_dir().join(p.asset);
    if path.is_file() {
        Ok(path)
    } else {
        Err(not_found_err(
            "weights_not_found",
            format!("weights `{}` are not downloaded ({} does not exist)", p.name, json::path(&path)),
        )
        .hint(format!("run `folo weights pull {}`, then this command again", p.name)))
    }
}

pub fn run(cmd: WeightsCommand, out: Out) -> Result<(), CliError> {
    match cmd {
        WeightsCommand::List => {
            list(out);
            Ok(())
        }
        WeightsCommand::Pull(args) => pull(args, out),
        WeightsCommand::Tables(args) => tables::run(args, out),
        WeightsCommand::Soup(args) => soup::soup(*args, out),
        WeightsCommand::Condense(args) => condense::run(args, out),
    }
}

/// Whether the cached file `path` is the one FOLO publishes as `p` (`None`: not downloaded, or unreadable). This
/// reads the whole file, so only `folo weights` asks, never a command that runs the model. Anything but a regular file
/// is left alone, because opening a named pipe would wait for a writer.
fn is_official(p: &Published, path: &Path) -> Option<bool> {
    let sha = path.is_file().then(|| sha256_file(path).ok()).flatten()?;
    Some(sha == p.sha256)
}

/// Says that a cached file is not the published one, which can be what the user wants.
fn other_file_note(p: &Published) -> String {
    format!(
        "note: this {} is not the published file of release {}. It may be from an earlier release, a mirror or your \
         own, and FOLO keeps using it. `folo weights pull {} --force` replaces it with the published file",
        p.asset, p.release, p.name
    )
}

fn list(out: Out) {
    let dir = cache_dir();
    let custom_source = download::custom_source(folo_cli::WEIGHTS_REPO);
    let name_w = PUBLISHED.iter().map(|p| p.name.len()).max().unwrap_or(20).max(20);
    for p in PUBLISHED {
        let path = dir.join(p.asset);
        let (cached, official) = (path.is_file(), is_official(p, &path));
        out.record(&json!({
            "name": p.name, "release": p.release, "asset": p.asset, "path": json::path(&path),
            "cached": cached, "official": official, "about": p.about,
        }));
        out.human(format!(
            "{:<name_w$} {:<14} {}\n{:<name_w$} {}",
            p.name,
            cache_word(cached),
            p.about,
            "",
            json::path(&path)
        ));
        if official == Some(false) && !custom_source {
            out.human(format!("{:<name_w$} {}", "", other_file_note(p)));
        }
    }
}

fn cache_word(cached: bool) -> &'static str {
    if cached { "downloaded" } else { "not downloaded" }
}

/// Lowercase hex SHA-256 of a file.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let (mut f, mut h, mut buf) = (std::fs::File::open(path)?, Sha256::new(), vec![0u8; 1 << 20]);
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Looks up `file` in `sha256sum`-format text `sums`.
pub fn expected_sha256(sums: &str, file: &str) -> Option<String> {
    sums.lines().find_map(|l| {
        let (hash, name) = l.trim().split_once(char::is_whitespace)?;
        (name.trim().trim_start_matches('*') == file).then(|| hash.to_ascii_lowercase())
    })
}

fn pull(args: WeightsPullArgs, out: Out) -> Result<(), CliError> {
    let Some(p) = find(&args.name) else {
        return Err(not_found_err("weights_not_found", format!("no published weights `{}`", args.name))
            .hint("`folo weights list` shows the published names"));
    };
    let dir = cache_dir();
    let dest = dir.join(p.asset);
    let io = |what: &str, e: std::io::Error| io_err(format!("{what}: {e}"));
    let (downloaded, sha, via) = if dest.is_file() && !args.force {
        let sha = sha256_file(&dest).map_err(|e| io(&format!("cannot read {}", json::path(&dest)), e))?;
        (false, sha, None)
    } else {
        std::fs::create_dir_all(&dir).map_err(|e| io(&format!("cannot create {}", json::path(&dir)), e))?;
        let tmp = dir.join(format!(".pull-{}-{}", p.name, std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).map_err(|e| io(&format!("cannot create {}", json::path(&tmp)), e))?;
        let res = (|| {
            let base = download::base_url(&args.repo);
            out.human(format!("downloading {} ({}) from {base}/{} ...", p.asset, p.name, p.release));
            let via = download::release_files(&base, &args.repo, p.release, &[SUMS, p.asset], &tmp, out)?;
            let file = tmp.join(p.asset);
            let sums = std::fs::read_to_string(tmp.join(SUMS))
                .map_err(|e| io(&format!("release has no {SUMS}"), e))?;
            let want = expected_sha256(&sums, p.asset)
                .ok_or_else(|| rt_err("checksum_missing", format!("{SUMS} does not list {}", p.asset)))?;
            let got = sha256_file(&file).map_err(|e| io(&format!("cannot read {}", json::path(&file)), e))?;
            if got != want {
                return Err(rt_err(
                    "checksum_mismatch",
                    format!("{}: sha256 {got}, but {SUMS} says {want}", p.asset),
                )
                .hint("download again; nothing was installed"));
            }
            folo_nn::io::ModelFile::open(&file)
                .map_err(|e| rt_err("invalid_weights", format!("{}: {e}", p.asset)))?;
            std::fs::OpenOptions::new()
                .write(true)
                .open(&file)
                .and_then(|f| f.sync_all())
                .map_err(|e| io(&format!("cannot sync {}", json::path(&file)), e))?;
            folo_nn::io::rename_over(&file, &dest)
                .map_err(|e| io(&format!("cannot move into {}", json::path(&dest)), e))?;
            Ok((true, got, Some(via)))
        })();
        let _ = std::fs::remove_dir_all(&tmp);
        res?
    };
    let bytes = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
    let official = sha == p.sha256;
    out.record(&json!({
        "event": "done", "name": p.name, "path": json::path(&dest), "downloaded": downloaded,
        "sha256": sha, "official": official, "bytes": bytes, "via": via.map(download::Via::name),
    }));
    if let Some(via) = via {
        out.human(format!(
            "{} → {} ({:.1} MB, sha256 {sha} verified, via {})",
            p.name,
            json::path(&dest),
            bytes as f64 / 1e6,
            via.name()
        ));
    } else {
        out.human(format!(
            "{} is already downloaded: {} (--force downloads it again)",
            p.name,
            json::path(&dest)
        ));
        if !official && !download::custom_source(&args.repo) {
            out.human(other_file_note(p));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::ExitCode;
    use folo_test_support::TestDir;

    #[test]
    fn sums_sha256_and_cache_word() {
        assert_eq!((cache_word(true), cache_word(false)), ("downloaded", "not downloaded"));
        let sums = "abc123  folo-n.folo\nDEF456 *folo-s.folo\n";
        assert_eq!(expected_sha256(sums, "folo-n.folo").as_deref(), Some("abc123"));
        assert_eq!(expected_sha256(sums, "folo-s.folo").as_deref(), Some("def456"));
        assert_eq!(expected_sha256(sums, "other.folo"), None);
        let dir = TestDir::new("sha");
        let f = dir.join("abc.txt");
        std::fs::write(&f, b"abc").unwrap();
        assert_eq!(
            sha256_file(&f).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let p = Published {
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ..PUBLISHED[0]
        };
        assert_eq!((is_official(&p, &f), is_official(&PUBLISHED[0], &f)), (Some(true), Some(false)));
        assert_eq!((is_official(&p, &dir.join("missing.folo")), is_official(&p, dir.path())), (None, None));
    }

    #[test]
    fn resolve_reports_directory_instead_of_not_found() {
        let dir = TestDir::new("weights-resolve-dir");
        let err = resolve(dir.path()).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"));
        assert!(
            err.message.contains("directory") && !err.message.contains("does not exist"),
            "{}",
            err.message
        );

        let err = resolve(&dir.join("missing.folo")).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::NotFound, "model_not_found"));
        assert!(err.message.contains("does not exist"), "{}", err.message);
    }
}
