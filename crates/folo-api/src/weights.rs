//! Published pretrained weights: the names `folo weights pull` downloads from a GitHub release, and the local cache
//! they land in. Shared by the CLI (`folo weights`, `train --weights <name>`) and the server, which lists the
//! downloaded ones as models (`Model.source: published`, the id is the name), so a published name works in
//! `TrainConfig.weights`, `/api/predict`, MCP and Studio as it does on the command line.

use std::path::PathBuf;

/// The release asset listing `<sha256>  <file>` for every weights file of a release.
pub const SUMS: &str = "SHA256SUMS";

/// A published weights file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Published {
    /// What users type: `folo weights pull <name>`, `--weights <name>`; also its model id on a server.
    pub name: &'static str,
    /// Release tag.
    pub release: &'static str,
    /// Release asset (also the cached file name).
    pub asset: &'static str,
    /// SHA-256 of that asset in lowercase hex. A cached file with another one is not wrong: it can be an earlier
    /// release's, a mirror's or the user's own.
    pub sha256: &'static str,
    /// One line for `folo weights list` and `Model.about`.
    pub about: &'static str,
}

/// The current models. Each file can be used for prediction and transfer training.
pub const PUBLISHED: &[Published] = &[
    Published {
        name: "folo-n",
        release: "models-v2",
        asset: "folo-n.folo",
        sha256: "c594c3b36737bb3c4a8048781b09b54b2309195223141f4ba44425b645d58565",
        about: "Nano trained on COCO · 640 px · compact box head · predict or fine-tune",
    },
    Published {
        name: "folo-s",
        release: "models-v2",
        asset: "folo-s.folo",
        sha256: "74ebda5b0e8dfb60101b38470d58e4ee7e397199c31c226f264e94fc6d8caff2",
        about: "Small trained on COCO · 640 px · v2 Plus · predict or fine-tune",
    },
];

/// The published weights called `name`.
pub fn find(name: &str) -> Option<&'static Published> {
    PUBLISHED.iter().find(|p| p.name == name)
}

/// The published names, comma-separated (for hints).
pub fn names() -> String {
    PUBLISHED.iter().map(|p| p.name).collect::<Vec<_>>().join(", ")
}

/// FOLO's home folder: `$FOLO_HOME`, else `~/.folo` (`%USERPROFILE%\.folo` on Windows), else `.folo`.
pub fn home_dir() -> PathBuf {
    if let Some(h) = std::env::var_os("FOLO_HOME") {
        return PathBuf::from(h);
    }
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    home.map_or_else(|| PathBuf::from(".folo"), |h| PathBuf::from(h).join(".folo"))
}

/// The cache folder `folo weights pull` downloads into: `$FOLO_WEIGHTS_DIR`, else `<home_dir>/weights`. A server
/// reads it at start-up, whatever its `--data-dir`.
pub fn cache_dir() -> PathBuf {
    match std::env::var_os("FOLO_WEIGHTS_DIR") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => home_dir().join("weights"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_cached_by_asset() {
        for (i, a) in PUBLISHED.iter().enumerate() {
            assert!(a.asset.ends_with(".folo") && !a.name.starts_with("m_"), "{}", a.name);
            assert!(a.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'), "{}", a.name);
            assert!(PUBLISHED[i + 1..].iter().all(|b| b.name != a.name && b.asset != a.asset));
            assert_eq!(find(a.name), Some(a));
        }
        assert_eq!(names(), "folo-n, folo-s");
        for p in PUBLISHED {
            assert_eq!(p.asset, format!("{}.folo", p.name));
            assert_eq!(p.release, "models-v2");
            assert!(p.sha256.len() == 64 && p.sha256.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')));
        }
    }
}
