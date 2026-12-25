//! Per-box soft pseudo-label confidence scores: validation and YOLO `soft_scores.jsonl` sidecar loading.

use crate::error::{DataError, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Sidecar filename at `<dataset_root>/soft_scores.jsonl` written by `make_pseudo_dataset.py --soft-scores`.
pub(crate) const SOFT_SCORES_FILE: &str = "soft_scores.jsonl";

/// Validates one soft confidence score: must be finite in `(0.0, 1.0]` (both before and after `f32` conversion).
pub(crate) fn validate_score(score: f64, ctx: &str) -> Result<f32> {
    if !(score.is_finite() && score > 0.0 && score <= 1.0) {
        return Err(DataError::Format(format!(
            "{ctx}: soft score must be finite in (0.0, 1.0], got {score}"
        )));
    }
    let f = score as f32;
    if !(f.is_finite() && f > 0.0 && f <= 1.0) {
        return Err(DataError::Format(format!(
            "{ctx}: soft score must be finite in (0.0, 1.0] as f32, got {score}"
        )));
    }
    Ok(f)
}

/// Validates optional per-box weights on an [`super::ImageEntry`] before exporting or packing.
pub(crate) fn validate_entry_weights(entry: &super::ImageEntry) -> Result<()> {
    let Some(ws) = entry.weights.as_deref() else {
        return Ok(());
    };
    let shown = crate::paths::shown(&entry.image);
    if ws.len() != entry.boxes.len() {
        return Err(DataError::Config(format!(
            "cannot export {shown}: {} boxes but {} soft weights",
            entry.boxes.len(),
            ws.len()
        )));
    }
    for (i, &w) in ws.iter().enumerate() {
        if !(w.is_finite() && w > 0.0 && w <= 1.0) {
            return Err(DataError::Config(format!(
                "cannot export {shown}: box #{i} soft weight must be finite in (0.0, 1.0], got {w}"
            )));
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct SidecarRow<'a> {
    file: &'a str,
    is_pseudo: bool,
    scores: &'a [f32],
}

/// Formats one JSONL row for `<root>/soft_scores.jsonl`.
pub(crate) fn format_sidecar_row(rel_file: &str, scores: &[f32]) -> Result<String> {
    let row = SidecarRow { file: rel_file, is_pseudo: scores.iter().any(|&s| s < 1.0), scores };
    serde_json::to_string(&row).map_err(|e| {
        DataError::Format(format!("failed to serialize {SOFT_SCORES_FILE} row for {rel_file:?}: {e}"))
    })
}

#[derive(Deserialize)]
struct RawRow {
    file: String,
    #[serde(default)]
    #[allow(dead_code)]
    is_pseudo: bool,
    scores: Vec<f64>,
}

fn normalize_key(raw: &str) -> String {
    let s = raw.replace('\\', "/");
    let lex = crate::paths::lexical(Path::new(&s));
    let out = lex.to_string_lossy().replace('\\', "/");
    out.strip_prefix("./").unwrap_or(&out).to_string()
}

/// Parsed `<dataset_root>/soft_scores.jsonl` sidecar mapping image paths or basenames to per-box scores.
#[derive(Clone, Debug)]
pub(crate) struct SoftScoresSidecar {
    path: PathBuf,
    by_rel: HashMap<String, Vec<f32>>,
    by_name: HashMap<String, Vec<f32>>,
    ambiguous_names: HashSet<String>,
}

impl SoftScoresSidecar {
    /// Loads `<root>/soft_scores.jsonl` when present; returns `Ok(None)` when absent.
    pub(crate) fn load(root: &Path) -> Result<Option<Self>> {
        let path = root.join(SOFT_SCORES_FILE);
        if !path.is_file() {
            return Ok(None);
        }
        let bytes = crate::guard::check(&path)
            .and_then(|_| std::fs::read(&path))
            .map_err(|e| DataError::io(&path, e))?;
        let text = std::str::from_utf8(&bytes).map_err(|_| {
            DataError::Format(format!("{}: file is not valid UTF-8 text", crate::paths::shown(&path)))
        })?;
        let text = super::labels::strip_bom(text);
        let shown = crate::paths::shown(&path);
        let (mut by_rel, mut by_name) = (HashMap::new(), HashMap::new());
        for (idx, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            let line_no = idx + 1;
            let row: RawRow = serde_json::from_str(line).map_err(|e| {
                DataError::Format(format!("{shown}:{line_no}: invalid soft_scores JSONL row: {e}"))
            })?;
            let key = normalize_key(&row.file);
            if key.is_empty() {
                return Err(DataError::Format(format!("{shown}:{line_no}: empty `file` field")));
            }
            let mut scores = Vec::with_capacity(row.scores.len());
            for (bi, &v) in row.scores.iter().enumerate() {
                let ctx = format!("{shown}:{line_no} ({} box #{bi})", row.file);
                scores.push(validate_score(v, &ctx)?);
            }
            let map = if key.contains('/') { &mut by_rel } else { &mut by_name };
            if map.insert(key, scores).is_some() {
                return Err(DataError::Format(format!(
                    "{shown}:{line_no}: duplicate soft_scores entry for {:?}",
                    row.file
                )));
            }
        }
        Ok(Some(Self { path, by_rel, by_name, ambiguous_names: HashSet::new() }))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Registers basenames that appear more than once across the dataset's scanned splits/subdirectories.
    pub(crate) fn set_ambiguous_names(&mut self, names: HashSet<String>) {
        self.ambiguous_names = names;
    }

    /// Looks up the raw score slice for `image` under `root`.
    ///
    /// Checks the lexically normalized root-relative path, `images/`-stripped relative path, and
    /// basename; fails closed with [`DataError::Format`] on alias-key collisions or ambiguous basenames.
    pub(crate) fn lookup<'a>(&'a self, image: &Path, root: &Path) -> Result<Option<&'a [f32]>> {
        let mut found: Option<(String, &'a [f32])> = None;
        let mut record = |key: String, scores: &'a [f32]| -> Result<()> {
            if let Some((prev_key, _)) = &found {
                return Err(DataError::Format(format!(
                    "{}: ambiguous soft_scores keys {prev_key:?} and {key:?} both match {}",
                    crate::paths::shown(&self.path),
                    crate::paths::shown(image),
                )));
            }
            found = Some((key, scores));
            Ok(())
        };
        if !self.by_rel.is_empty() {
            let lex_img = crate::paths::lexical(image);
            let lex_root = crate::paths::lexical(root);
            let rel = lex_img.strip_prefix(&lex_root).ok().map(PathBuf::from).or_else(|| {
                let norm_img = crate::paths::normalize(image);
                let norm_root = crate::paths::normalize(root);
                norm_img.strip_prefix(&norm_root).ok().map(PathBuf::from)
            });
            if let Some(rel_path) = rel {
                let rel_str = normalize_key(&crate::paths::lexical(&rel_path).to_string_lossy());
                if rel_str.contains('/')
                    && let Some(s) = self.by_rel.get(&rel_str)
                {
                    record(rel_str.clone(), s.as_slice())?;
                }
                if let Some(rest) = rel_str.strip_prefix("images/")
                    && rest.contains('/')
                    && let Some(s) = self.by_rel.get(rest)
                {
                    record(rest.to_string(), s.as_slice())?;
                }
            }
        }
        if !self.by_name.is_empty()
            && let Some(name) = image.file_name().and_then(|n| n.to_str())
            && let Some(s) = self.by_name.get(name)
        {
            if self.ambiguous_names.contains(name) {
                return Err(DataError::Format(format!(
                    "{}: basename key {name:?} is ambiguous for {} (multiple images share this filename; use relative paths)",
                    crate::paths::shown(&self.path),
                    crate::paths::shown(image),
                )));
            }
            record(name.to_string(), s.as_slice())?;
        }
        Ok(found.map(|(_, s)| s))
    }

    /// Aligns the sidecar scores for `image` against `raw_lines` non-empty YOLO lines and `dropped_indices`.
    /// Returns `Ok(None)` if `image` is not present in the sidecar; fails closed on mismatch or collision.
    pub(crate) fn align_yolo(
        &self,
        image: &Path,
        root: &Path,
        label: &Path,
        raw_lines: usize,
        dropped_indices: impl ExactSizeIterator<Item = usize>,
    ) -> Result<Option<Vec<f32>>> {
        let Some(scores) = self.lookup(image, root)? else {
            return Ok(None);
        };
        if scores.len() != raw_lines {
            return Err(DataError::Format(format!(
                "{}: soft score count ({}) does not match label count ({raw_lines}) for {} (label {})",
                crate::paths::shown(&self.path),
                scores.len(),
                crate::paths::shown(image),
                crate::paths::shown(label),
            )));
        }
        let dropped_len = dropped_indices.len();
        if scores.is_empty() || dropped_len == raw_lines {
            return Ok(None);
        }
        if dropped_len == 0 {
            return Ok(Some(scores.to_vec()));
        }
        let mut kept = Vec::with_capacity(raw_lines - dropped_len);
        let mut dropped = dropped_indices.peekable();
        for (i, &s) in scores.iter().enumerate() {
            if dropped.peek() == Some(&i) {
                dropped.next();
            } else {
                kept.push(s);
            }
        }
        Ok(Some(kept))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_key_and_lookup_preserve_significant_whitespace() {
        assert_eq!(normalize_key(" a.png"), " a.png");
        assert_eq!(normalize_key("a.png "), "a.png ");
        assert_eq!(normalize_key("./ a.png"), " a.png");
        assert_eq!(normalize_key(r"images\train\ a.png"), "images/train/ a.png");
        assert_eq!(normalize_key(""), "");
        assert_eq!(normalize_key("."), "");
        assert_eq!(normalize_key("./"), "");

        let sc = SoftScoresSidecar {
            path: PathBuf::from("soft_scores.jsonl"),
            by_rel: HashMap::new(),
            by_name: HashMap::from([
                (" a.png".into(), vec![0.33]),
                ("a.png ".into(), vec![0.44]),
                ("a.png".into(), vec![0.88]),
            ]),
            ambiguous_names: HashSet::new(),
        };
        let root = Path::new("ds");
        assert_eq!(sc.lookup(Path::new("ds/images/train/ a.png"), root).unwrap(), Some([0.33].as_slice()));
        assert_eq!(sc.lookup(Path::new("ds/images/train/a.png "), root).unwrap(), Some([0.44].as_slice()));
        assert_eq!(sc.lookup(Path::new("ds/images/train/a.png"), root).unwrap(), Some([0.88].as_slice()));
    }
}
