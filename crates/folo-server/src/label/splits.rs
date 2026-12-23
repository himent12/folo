//! Leakage-safe train/val/test splitting for labeling job exports (`random` and `temporal_blocks`
//! with same-clip guard gaps and authoritative `dHash` near-duplicate exclusion).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use folo_api::{
    LabelDatasetRequest, LabelImageProvenance, LabelImageStatus, LabelSplitStrategy, LabelSplitSummary, Split,
};
use rayon::prelude::*;

use crate::error::Result;
use crate::util::Rng;

use super::validate::check_clip_name;
use super::{dataset, invalid};

const MAX_GUARD_GAP_S: f64 = 86_400.0;
const MAX_VAL_CLIPS: usize = 256;

/// One job image projected for split planning and preview.
#[derive(Clone)]
pub(super) struct SplitCandidate {
    pub item: dataset::Item,
    pub status: LabelImageStatus,
    pub reviewed: bool,
    pub dhash: Option<u64>,
    pub provenance: Option<LabelImageProvenance>,
}

/// Planned train/val/test partition and its audit summary.
pub(super) struct SplitPlan {
    pub train: Vec<dataset::Item>,
    pub val: Vec<dataset::Item>,
    pub test: Vec<dataset::Item>,
    pub summary: LabelSplitSummary,
}

/// Validated explicit clip overrides from [`LabelDatasetRequest`].
pub(super) struct ValidatedClips {
    pub val: Vec<String>,
    pub test: Vec<String>,
}

/// Validates [`LabelDatasetRequest`] fields before preview or export.
pub(super) fn validate_dataset_request(req: &LabelDatasetRequest) -> Result<ValidatedClips> {
    if !req.val_fraction.is_finite() || !(0.0..=0.5).contains(&req.val_fraction) {
        return Err(invalid("val_fraction must be in 0..=0.5"));
    }
    if let Some(gap) = req.guard_gap_s {
        if !gap.is_finite() || !(0.0..=MAX_GUARD_GAP_S).contains(&gap) {
            return Err(invalid(format!("guard_gap_s must be a finite number in 0..={MAX_GUARD_GAP_S}")));
        }
        if req.split_strategy != LabelSplitStrategy::TemporalBlocks {
            return Err(invalid("guard_gap_s requires split_strategy \"temporal_blocks\"")
                .hint("set split_strategy to \"temporal_blocks\" or omit guard_gap_s"));
        }
    }
    if let Some(dist) = req.dedup_dhash_distance
        && dist > 64
    {
        return Err(invalid("dedup_dhash_distance must be in 0..=64"));
    }
    if (!req.val_clips.is_empty() || !req.test_clips.is_empty())
        && req.split_strategy != LabelSplitStrategy::TemporalBlocks
    {
        return Err(invalid("val_clips and test_clips require split_strategy \"temporal_blocks\"")
            .hint("set split_strategy to \"temporal_blocks\" or omit val_clips/test_clips"));
    }
    let val = normalize_clips("val_clips", &req.val_clips)?;
    let test = normalize_clips("test_clips", &req.test_clips)?;
    let val_set: HashSet<&str> = val.iter().map(String::as_str).collect();
    if let Some(overlap) = test.iter().find(|c| val_set.contains(c.as_str())) {
        return Err(invalid(format!("clip '{overlap}' cannot be listed in both val_clips and test_clips")));
    }
    Ok(ValidatedClips { val, test })
}

fn normalize_clips(field: &str, raw: &[String]) -> Result<Vec<String>> {
    if raw.len() > MAX_VAL_CLIPS {
        return Err(invalid(format!("{field} accepts at most {MAX_VAL_CLIPS} clip names")));
    }
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(raw.len());
    for entry in raw {
        let clip = check_clip_name(field, entry)?;
        if seen.insert(clip.clone()) {
            out.push(clip);
        }
    }
    Ok(out)
}

/// Computes a deterministic train/val/test split and leakage-audit summary from `candidates`.
pub(super) fn plan_dataset_split(
    candidates: &[SplitCandidate],
    req: &LabelDatasetRequest,
) -> Result<SplitPlan> {
    let clips = validate_dataset_request(req)?;
    let total_images = candidates.len() as u64;
    let (mut excluded_unlabeled, mut excluded_unreviewed) = (0u64, 0u64);
    let mut eligible: Vec<SplitCandidate> = Vec::with_capacity(candidates.len());
    for c in candidates {
        if c.status != LabelImageStatus::Labeled {
            excluded_unlabeled += 1;
        } else if req.reviewed_only && !c.reviewed {
            excluded_unreviewed += 1;
        } else {
            eligible.push(c.clone());
        }
    }
    let eligible_images = eligible.len() as u64;
    let mut warnings = Vec::new();
    if eligible.is_empty() {
        if req.reviewed_only && excluded_unreviewed > 0 {
            warnings.push(format!(
                "No reviewed images yet ({excluded_unreviewed} labeled images are still unreviewed)."
            ));
        } else {
            warnings.push("No labeled images yet.".into());
        }
        return Ok(SplitPlan {
            train: Vec::new(),
            val: Vec::new(),
            test: Vec::new(),
            summary: LabelSplitSummary {
                strategy: req.split_strategy,
                reviewed_only: req.reviewed_only,
                total_images,
                eligible_images: 0,
                train_images: 0,
                val_images: 0,
                test_images: 0,
                excluded_unreviewed,
                excluded_unlabeled,
                excluded_guard_gap: 0,
                excluded_near_duplicates: 0,
                guard_gap_s: req.guard_gap_s,
                dedup_dhash_distance: req.dedup_dhash_distance,
                train_clips: Vec::new(),
                val_clips: Vec::new(),
                test_clips: Vec::new(),
                min_cross_split_gap_s: None,
                min_cross_split_dhash_distance: None,
                warnings,
            },
        });
    }

    let (mut train, mut val, mut test) = match req.split_strategy {
        LabelSplitStrategy::Random => {
            let (t, v) = partition_random(eligible, req.val_fraction, req.seed);
            (t, v, Vec::new())
        }
        LabelSplitStrategy::TemporalBlocks => {
            partition_temporal(eligible, req.val_fraction, &clips, &mut warnings)
        }
    };

    let initial_val_nonempty = !val.is_empty();
    let mut excluded_guard_gap = 0u64;
    if req.split_strategy == LabelSplitStrategy::TemporalBlocks
        && let Some(gap_s) = req.guard_gap_s
        && gap_s > 0.0
    {
        excluded_guard_gap = enforce_guard_gaps(&mut train, &mut val, &mut test, gap_s, &mut warnings);
    }

    let mut excluded_near_duplicates = 0u64;
    let mut min_cross_split_dhash_distance = None;
    let (val_before_dedup, test_before_dedup) = (val.len(), test.len());
    if let Some(max_dist) = req.dedup_dhash_distance {
        hydrate_hashes(&mut train, &mut val, &mut test, &mut warnings);
        excluded_near_duplicates = deduplicate_splits(&mut train, &mut val, &mut test, max_dist);
        min_cross_split_dhash_distance = compute_min_cross_split_dhash(&train, &val, &test);
        if val_before_dedup > 0 && val.is_empty() && !train.is_empty() {
            warnings.push(format!(
                "All held-out validation images matched training images within dHash distance {max_dist} and were excluded to prevent leakage. Add a separate clip for held-out evaluation."
            ));
        }
        if test_before_dedup > 0 && test.is_empty() && !train.is_empty() {
            warnings.push(format!(
                "All untouched test images matched training or validation images within dHash distance {max_dist} and were excluded to prevent leakage. Add an independent clip for untouched test evaluation."
            ));
        }
    }

    let min_cross_split_gap_s = compute_min_cross_split_gap_s(&train, &val, &test);
    let train_clips = distinct_clips(&train);
    let val_clips = distinct_clips(&val);
    let test_clips = distinct_clips(&test);

    if val.is_empty()
        && test.is_empty()
        && !train.is_empty()
        && (req.val_fraction > 0.0 || !clips.val.is_empty())
        && !initial_val_nonempty
        && warnings.is_empty()
    {
        warnings.push(
            "No held-out validation images were selected (too few eligible images for the requested val_fraction)."
                .into(),
        );
    }
    if train.is_empty() && warnings.is_empty() {
        warnings.push("No training images remained after applying the requested split rules.".into());
    }

    let summary = LabelSplitSummary {
        strategy: req.split_strategy,
        reviewed_only: req.reviewed_only,
        total_images,
        eligible_images,
        train_images: train.len() as u64,
        val_images: val.len() as u64,
        test_images: test.len() as u64,
        excluded_unreviewed,
        excluded_unlabeled,
        excluded_guard_gap,
        excluded_near_duplicates,
        guard_gap_s: req.guard_gap_s,
        dedup_dhash_distance: req.dedup_dhash_distance,
        train_clips,
        val_clips,
        test_clips,
        min_cross_split_gap_s,
        min_cross_split_dhash_distance,
        warnings,
    };
    Ok(SplitPlan {
        train: train.into_iter().map(|c| c.item).collect(),
        val: val.into_iter().map(|c| c.item).collect(),
        test: test.into_iter().map(|c| c.item).collect(),
        summary,
    })
}

fn partition_random(
    eligible: Vec<SplitCandidate>,
    val_fraction: f32,
    seed: u64,
) -> (Vec<SplitCandidate>, Vec<SplitCandidate>) {
    let mut order: Vec<usize> = (0..eligible.len()).collect();
    let mut rng = Rng::new(seed);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let val_n = dataset::val_count(eligible.len(), val_fraction);
    let mut slots: Vec<Option<SplitCandidate>> = eligible.into_iter().map(Some).collect();
    let mut val = Vec::with_capacity(val_n);
    let mut train = Vec::with_capacity(slots.len().saturating_sub(val_n));
    for &i in &order[..val_n] {
        val.push(slots[i].take().expect("unique index"));
    }
    for &i in &order[val_n..] {
        train.push(slots[i].take().expect("unique index"));
    }
    (train, val)
}

fn clip_of(c: &SplitCandidate) -> Option<&str> {
    c.provenance.as_ref().map(|p| p.clip.as_str())
}

fn timestamp_of(c: &SplitCandidate) -> Option<u64> {
    c.provenance.as_ref().and_then(|p| p.timestamp_ms)
}

fn split_hint_of(c: &SplitCandidate) -> Option<Split> {
    c.provenance.as_ref().and_then(|p| p.split_hint)
}

fn temporal_sort_key(i: usize, c: &SplitCandidate) -> (&str, u64, u64, &str, usize) {
    (
        clip_of(c).unwrap_or(""),
        timestamp_of(c).unwrap_or(u64::MAX),
        c.provenance.as_ref().and_then(|p| p.frame_index).unwrap_or(u64::MAX),
        c.item.file.as_str(),
        i,
    )
}

fn partition_temporal(
    eligible: Vec<SplitCandidate>,
    val_fraction: f32,
    clips: &ValidatedClips,
    warnings: &mut Vec<String>,
) -> (Vec<SplitCandidate>, Vec<SplitCandidate>, Vec<SplitCandidate>) {
    // Step 1: carve out untouched `test` split (explicit test_clips, else split_hint == Split::Test).
    let (pool, test) = if !clips.test.is_empty() {
        let wanted: HashSet<&str> = clips.test.iter().map(String::as_str).collect();
        let mut matched: HashSet<&str> = HashSet::new();
        let (mut rest, mut test) = (Vec::new(), Vec::new());
        for c in eligible {
            if let Some(clip) = clip_of(&c)
                && let Some(&key) = wanted.get(clip)
            {
                matched.insert(key);
                test.push(c);
            } else {
                rest.push(c);
            }
        }
        for clip in &clips.test {
            if !matched.contains(clip.as_str()) {
                warnings.push(format!("Requested untouched test clip '{clip}' has no eligible images."));
            }
        }
        (rest, test)
    } else {
        let (mut rest, mut test) = (Vec::new(), Vec::new());
        for c in eligible {
            if split_hint_of(&c) == Some(Split::Test) {
                test.push(c);
            } else {
                rest.push(c);
            }
        }
        (rest, test)
    };

    if pool.is_empty() {
        warnings.push(
            "Every eligible image belonged to the untouched test split, leaving no training images.".into(),
        );
        return (Vec::new(), Vec::new(), test);
    }

    // Step 2: partition the remaining pool into `train` and checkpoint-selection `val`.
    // Priority 1: explicit held-out val_clips.
    if !clips.val.is_empty() {
        let wanted: HashSet<&str> = clips.val.iter().map(String::as_str).collect();
        let mut matched: HashSet<&str> = HashSet::new();
        let (mut train, mut val) = (Vec::new(), Vec::new());
        for c in pool {
            if let Some(clip) = clip_of(&c)
                && let Some(&key) = wanted.get(clip)
            {
                matched.insert(key);
                val.push(c);
            } else {
                train.push(c);
            }
        }
        for clip in &clips.val {
            if !matched.contains(clip.as_str()) {
                warnings.push(format!("Requested held-out clip '{clip}' has no eligible images."));
            }
        }
        if train.is_empty() {
            warnings.push(
                "Every eligible non-test image belonged to val_clips, leaving no training images.".into(),
            );
        }
        return (train, val, test);
    }

    if val_fraction == 0.0 {
        return (pool, Vec::new(), test);
    }

    // Priority 2: explicit mixed split hints (`Val` vs `Train` / unspecified).
    let has_val_hint = pool.iter().any(|c| split_hint_of(c) == Some(Split::Val));
    let has_train_hint = pool.iter().any(|c| split_hint_of(c) != Some(Split::Val));
    if has_val_hint && has_train_hint {
        let (mut train, mut val) = (Vec::new(), Vec::new());
        for c in pool {
            if split_hint_of(&c) == Some(Split::Val) {
                val.push(c);
            } else {
                train.push(c);
            }
        }
        return (train, val, test);
    }

    // Priority 3: whole-clip holdout whenever >= 2 distinct clips are present in the train/val pool.
    let mut clip_counts: BTreeMap<String, usize> = BTreeMap::new();
    for c in &pool {
        if let Some(clip) = clip_of(c) {
            *clip_counts.entry(clip.to_string()).or_insert(0) += 1;
        }
    }
    let target_val = dataset::val_count(pool.len(), val_fraction);
    if clip_counts.len() >= 2 && target_val > 0 {
        let chosen = pick_val_clips(&clip_counts, pool.len(), target_val);
        if !chosen.is_empty() {
            let (mut train, mut val) = (Vec::new(), Vec::new());
            for c in pool {
                if clip_of(&c).is_some_and(|clip| chosen.contains(clip)) {
                    val.push(c);
                } else {
                    train.push(c);
                }
            }
            return (train, val, test);
        }
    }

    // Priority 4: single clip (or unclipped sequence) -> contiguous tail time block.
    let mut indexed: Vec<(usize, SplitCandidate)> = pool.into_iter().enumerate().collect();
    indexed.sort_by(|(ia, a), (ib, b)| temporal_sort_key(*ia, a).cmp(&temporal_sort_key(*ib, b)));
    let ordered: Vec<SplitCandidate> = indexed.into_iter().map(|(_, c)| c).collect();
    let split_at = ordered.len().saturating_sub(target_val);
    let mut iter = ordered.into_iter();
    let train: Vec<SplitCandidate> = iter.by_ref().take(split_at).collect();
    let val: Vec<SplitCandidate> = iter.collect();
    (train, val, test)
}

/// Picks one or more whole clips for `val` approximating `target_val` while keeping at least 1 train image.
fn pick_val_clips(clip_counts: &BTreeMap<String, usize>, total: usize, target_val: usize) -> HashSet<String> {
    let mut remaining: Vec<(String, usize)> = clip_counts.iter().map(|(k, &v)| (k.clone(), v)).collect();
    let mut chosen = HashSet::new();
    let mut val_total = 0usize;

    while let Some((idx, (_, count))) =
        remaining.iter().enumerate().filter(|(_, (_, count))| val_total + *count < total).min_by(
            |(_, (na, ca)), (_, (nb, cb))| {
                let da = (val_total + *ca).abs_diff(target_val);
                let db = (val_total + *cb).abs_diff(target_val);
                da.cmp(&db).then_with(|| nb.cmp(na))
            },
        )
    {
        let next_total = val_total + *count;
        if !chosen.is_empty() && next_total.abs_diff(target_val) >= val_total.abs_diff(target_val) {
            break;
        }
        let (name, c) = remaining.remove(idx);
        chosen.insert(name);
        val_total += c;
        if val_total >= target_val {
            break;
        }
    }
    chosen
}

fn warn_untimed_shared_clips(splits: &[&[SplitCandidate]], warnings: &mut Vec<String>) {
    let mut clip_splits: BTreeMap<&str, usize> = BTreeMap::new();
    let mut clip_has_untimed: HashSet<&str> = HashSet::new();
    for (idx, slice) in splits.iter().enumerate() {
        let bit = 1usize << idx;
        for c in *slice {
            if let Some(clip) = clip_of(c) {
                *clip_splits.entry(clip).or_insert(0) |= bit;
                if timestamp_of(c).is_none() {
                    clip_has_untimed.insert(clip);
                }
            }
        }
    }
    for (clip, mask) in clip_splits {
        if mask.count_ones() >= 2 && clip_has_untimed.contains(clip) {
            warnings.push(format!(
                "Clip '{clip}' has frames in multiple splits without timestamps; temporal guard gap could not be verified for untimed frames."
            ));
        }
    }
}

/// Enforces `guard_gap_s` across all three split pairs (`train↔test`, `val↔test`, `train↔val`).
fn enforce_guard_gaps(
    train: &mut Vec<SplitCandidate>,
    val: &mut Vec<SplitCandidate>,
    test: &mut Vec<SplitCandidate>,
    guard_gap_s: f64,
    warnings: &mut Vec<String>,
) -> u64 {
    warn_untimed_shared_clips(&[train.as_slice(), val.as_slice(), test.as_slice()], warnings);
    let mut dropped = 0u64;
    // 1. Separate train vs untouched test (never empty train; fallback trims test).
    dropped += enforce_pair_gap(train, test, guard_gap_s, true, "untouched test", warnings);
    // 2. Separate val vs untouched test (trim colliding val frames to preserve untouched test).
    dropped += enforce_pair_gap(val, test, guard_gap_s, false, "untouched test", warnings);
    // 3. Separate train vs val (never empty train; fallback trims val).
    dropped += enforce_pair_gap(train, val, guard_gap_s, true, "held-out", warnings);
    dropped
}

fn enforce_pair_gap(
    trim_side: &mut Vec<SplitCandidate>,
    protect_side: &mut Vec<SplitCandidate>,
    guard_gap_s: f64,
    keep_trim_nonempty: bool,
    protect_label: &str,
    warnings: &mut Vec<String>,
) -> u64 {
    if trim_side.is_empty() || protect_side.is_empty() {
        return 0;
    }
    let gap_ms = guard_gap_s * 1000.0;
    let mut protect_times: BTreeMap<&str, Vec<u64>> = BTreeMap::new();
    for p in protect_side.iter() {
        if let (Some(clip), Some(ts)) = (clip_of(p), timestamp_of(p)) {
            protect_times.entry(clip).or_default().push(ts);
        }
    }
    let collides_protect = |c: &SplitCandidate| -> bool {
        let (Some(clip), Some(ts)) = (clip_of(c), timestamp_of(c)) else {
            return false;
        };
        protect_times
            .get(clip)
            .is_some_and(|pts| pts.iter().any(|&p_ms| (ts.abs_diff(p_ms) as f64) < gap_ms - 1e-6))
    };

    let surviving = trim_side.iter().filter(|c| !collides_protect(c)).count();
    if !keep_trim_nonempty || surviving > 0 {
        let before = trim_side.len();
        trim_side.retain(|c| !collides_protect(c));
        return (before - trim_side.len()) as u64;
    }

    // Trimming `trim_side` would leave `train` empty; trim colliding `protect_side` frames instead.
    let mut trim_times: BTreeMap<&str, Vec<u64>> = BTreeMap::new();
    for t in trim_side.iter() {
        if let (Some(clip), Some(ts)) = (clip_of(t), timestamp_of(t)) {
            trim_times.entry(clip).or_default().push(ts);
        }
    }
    let before = protect_side.len();
    protect_side.retain(|p| {
        let (Some(clip), Some(ts)) = (clip_of(p), timestamp_of(p)) else {
            return true;
        };
        !trim_times
            .get(clip)
            .is_some_and(|tts| tts.iter().any(|&t_ms| (ts.abs_diff(t_ms) as f64) < gap_ms - 1e-6))
    });
    let dropped = (before - protect_side.len()) as u64;
    if dropped > 0 && protect_side.is_empty() {
        warnings.push(format!(
            "Guard gap ({guard_gap_s:.1}s) excluded all {protect_label} frames from the same clip; use a longer clip, a smaller guard gap, or a separate held-out clip."
        ));
    }
    dropped
}

fn hydrate_hashes(
    train: &mut [SplitCandidate],
    val: &mut [SplitCandidate],
    test: &mut [SplitCandidate],
    warnings: &mut Vec<String>,
) {
    let mut unreadable = 0usize;
    for slice in [train, val, test] {
        let missing_hashes: Vec<(Option<u64>, Option<String>, bool)> = slice
            .par_iter()
            .map(|c| {
                let (dhash, failed) = match c.dhash {
                    Some(h) => (Some(h), false),
                    None => match folo_data::dhash_file(&c.item.source) {
                        Ok(h) => (Some(h), false),
                        Err(_) => (None, true),
                    },
                };
                let sha256 = match &c.item.sha256 {
                    Some(s) => Some(s.clone()),
                    None => dataset::sha256_file(&c.item.source).ok(),
                };
                (dhash, sha256, failed)
            })
            .collect();
        for (c, (dhash, sha256, failed)) in slice.iter_mut().zip(missing_hashes) {
            if c.dhash.is_none() {
                c.dhash = dhash;
            }
            if c.item.sha256.is_none() {
                c.item.sha256 = sha256;
            }
            if failed {
                unreadable += 1;
            }
        }
    }
    if unreadable > 0 {
        warnings
            .push(format!("{unreadable} image(s) could not be decoded for perceptual dHash deduplication."));
    }
}

fn is_near_duplicate(a: &SplitCandidate, b: &SplitCandidate, max_dist: u32) -> bool {
    if let (Some(sa), Some(sb)) = (&a.item.sha256, &b.item.sha256)
        && sa == sb
    {
        return true;
    }
    if let (Some(ha), Some(hb)) = (a.dhash, b.dhash)
        && folo_data::hamming_distance(ha, hb) <= max_dist
    {
        return true;
    }
    false
}

/// Removes intra-split and cross-split near-duplicates across `train`, `val`, and `test`.
/// Guarantees zero remaining exact or perceptual edges `<= max_dist` across the entire dataset.
fn deduplicate_splits(
    train: &mut Vec<SplitCandidate>,
    val: &mut Vec<SplitCandidate>,
    test: &mut Vec<SplitCandidate>,
    max_dist: u32,
) -> u64 {
    let mut dropped = 0u64;
    let mut kept_train: Vec<SplitCandidate> = Vec::with_capacity(train.len());
    for cand in train.drain(..) {
        if kept_train.iter().any(|k| is_near_duplicate(&cand, k, max_dist)) {
            dropped += 1;
        } else {
            kept_train.push(cand);
        }
    }
    let mut kept_val: Vec<SplitCandidate> = Vec::with_capacity(val.len());
    for cand in val.drain(..) {
        if kept_train.iter().any(|k| is_near_duplicate(&cand, k, max_dist))
            || kept_val.iter().any(|k| is_near_duplicate(&cand, k, max_dist))
        {
            dropped += 1;
        } else {
            kept_val.push(cand);
        }
    }
    let mut kept_test: Vec<SplitCandidate> = Vec::with_capacity(test.len());
    for cand in test.drain(..) {
        if kept_train.iter().any(|k| is_near_duplicate(&cand, k, max_dist))
            || kept_val.iter().any(|k| is_near_duplicate(&cand, k, max_dist))
            || kept_test.iter().any(|k| is_near_duplicate(&cand, k, max_dist))
        {
            dropped += 1;
        } else {
            kept_test.push(cand);
        }
    }
    *train = kept_train;
    *val = kept_val;
    *test = kept_test;
    dropped
}

fn compute_min_cross_split_gap_s(
    train: &[SplitCandidate],
    val: &[SplitCandidate],
    test: &[SplitCandidate],
) -> Option<f64> {
    let mut min_ms: Option<u64> = None;
    for (left, right) in [(train, val), (train, test), (val, test)] {
        for a in left {
            let (Some(ac), Some(ats)) = (clip_of(a), timestamp_of(a)) else { continue };
            for b in right {
                if clip_of(b) == Some(ac)
                    && let Some(bts) = timestamp_of(b)
                {
                    let diff = ats.abs_diff(bts);
                    min_ms = Some(min_ms.map_or(diff, |m| m.min(diff)));
                }
            }
        }
    }
    min_ms.map(|ms| ms as f64 / 1000.0)
}

fn compute_min_cross_split_dhash(
    train: &[SplitCandidate],
    val: &[SplitCandidate],
    test: &[SplitCandidate],
) -> Option<u32> {
    let mut min_d: Option<u32> = None;
    for (left, right) in [(train, val), (train, test), (val, test)] {
        for a in left {
            let Some(ah) = a.dhash else { continue };
            for b in right {
                if let Some(bh) = b.dhash {
                    let d = folo_data::hamming_distance(ah, bh);
                    min_d = Some(min_d.map_or(d, |m| m.min(d)));
                }
            }
        }
    }
    min_d
}

fn distinct_clips(items: &[SplitCandidate]) -> Vec<String> {
    items.iter().filter_map(|c| clip_of(c).map(str::to_string)).collect::<BTreeSet<_>>().into_iter().collect()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use folo_api::BBox;

    use super::*;

    fn cand(
        file: &str,
        clip: Option<&str>,
        ts_ms: Option<u64>,
        reviewed: bool,
        dhash: u64,
        split_hint: Option<Split>,
    ) -> SplitCandidate {
        SplitCandidate {
            item: dataset::Item {
                source: PathBuf::from(file),
                file: file.into(),
                sha256: Some(format!("sha-{file}")),
                width: 64,
                height: 48,
                boxes: vec![BBox { class: 0, x1: 2.0, y1: 2.0, x2: 20.0, y2: 20.0 }],
            },
            status: LabelImageStatus::Labeled,
            reviewed,
            dhash: Some(dhash),
            provenance: clip.map(|c| LabelImageProvenance {
                clip: c.into(),
                timestamp_ms: ts_ms,
                frame_index: None,
                model_id: None,
                model_name: None,
                compare_model_id: None,
                compare_model_name: None,
                reasons: Vec::new(),
                detail: None,
                score: None,
                dhash: Some(format!("{dhash:016x}")),
                proposed_boxes: Some(1),
                split_hint,
            }),
        }
    }

    fn distinct_hash(i: u64) -> u64 {
        let base = [
            0x0000_0000_0000_0000u64,
            0x0000_ffff_0000_ffff,
            0xffff_0000_ffff_0000,
            0x0f0f_0f0f_0f0f_0f0f,
            0xf0f0_f0f0_f0f0_f0f0,
            0x3333_3333_3333_3333,
            0xcccc_cccc_cccc_cccc,
            0x5555_5555_5555_5555,
            0xaaaa_aaaa_aaaa_aaaa,
            0x00ff_00ff_ff00_ff00,
            0xff00_ff00_00ff_00ff,
            0x1234_5678_9abc_def0,
        ];
        base[(i as usize) % base.len()]
    }

    #[test]
    fn single_clip_temporal_blocks_enforces_guard_gap_and_reviewed_only() {
        let mut cands = Vec::new();
        for i in 0..10u64 {
            cands.push(cand(
                &format!("f{i:02}.jpg"),
                Some("game.mp4"),
                Some(i * 10_000),
                i != 0,
                distinct_hash(i),
                None,
            ));
        }
        cands[9].status = LabelImageStatus::Pending;

        let req = LabelDatasetRequest {
            val_fraction: 0.25,
            reviewed_only: true,
            split_strategy: LabelSplitStrategy::TemporalBlocks,
            guard_gap_s: Some(15.0),
            dedup_dhash_distance: Some(6),
            ..Default::default()
        };
        let plan = plan_dataset_split(&cands, &req).unwrap();
        assert_eq!(plan.summary.excluded_unlabeled, 1);
        assert_eq!(plan.summary.excluded_unreviewed, 1);
        assert_eq!(plan.summary.excluded_guard_gap, 1);
        assert_eq!(plan.summary.train_images, 5);
        assert_eq!(plan.summary.val_images, 2);
        assert_eq!(plan.summary.test_images, 0);
        assert_eq!(plan.summary.min_cross_split_gap_s, Some(20.0));
        assert!(plan.val.iter().map(|i| i.file.as_str()).collect::<Vec<_>>() == ["f07.jpg", "f08.jpg"]);
        assert!(!plan.train.iter().any(|i| i.file == "f06.jpg"));
    }

    #[test]
    fn three_way_train_val_and_untouched_test_enforces_disjoint_clips_and_guard_gaps() {
        let mut cands = Vec::new();
        for i in 0..5u64 {
            cands.push(cand(
                &format!("a{i}.jpg"),
                Some("game1.mp4"),
                Some(i * 10_000),
                true,
                distinct_hash(i),
                None,
            ));
        }
        for i in 0..3u64 {
            cands.push(cand(
                &format!("b{i}.jpg"),
                Some("game2.mp4"),
                Some(i * 10_000),
                true,
                distinct_hash(i + 5),
                None,
            ));
        }
        for i in 0..3u64 {
            cands.push(cand(
                &format!("c{i}.jpg"),
                Some("game3.mp4"),
                Some(i * 10_000),
                true,
                distinct_hash(i + 8),
                Some(Split::Test),
            ));
        }
        // Duplicate of a0 placed inside untouched test -> must be excluded from test!
        cands.push(cand(
            "c_dup.jpg",
            Some("game3.mp4"),
            Some(40_000),
            true,
            distinct_hash(0) ^ 0x1,
            Some(Split::Test),
        ));

        let plan = plan_dataset_split(
            &cands,
            &LabelDatasetRequest {
                val_fraction: 0.3,
                reviewed_only: true,
                split_strategy: LabelSplitStrategy::TemporalBlocks,
                guard_gap_s: Some(15.0),
                dedup_dhash_distance: Some(6),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((plan.summary.train_images, plan.summary.val_images, plan.summary.test_images), (5, 3, 3));
        assert_eq!(plan.summary.train_clips, ["game1.mp4"]);
        assert_eq!(plan.summary.val_clips, ["game2.mp4"]);
        assert_eq!(plan.summary.test_clips, ["game3.mp4"]);
        assert_eq!(plan.summary.excluded_near_duplicates, 1);
    }

    #[test]
    fn repeated_loop_near_duplicates_are_removed_from_val_with_honest_warning() {
        let mut cands = Vec::new();
        for i in 0..4u64 {
            cands.push(cand(
                &format!("t{i}.jpg"),
                Some("loop30m.webm"),
                Some(i * 30_000),
                true,
                distinct_hash(i),
                Some(Split::Train),
            ));
        }
        cands.push(cand(
            "t0_dup.jpg",
            Some("loop30m.webm"),
            Some(150_000),
            true,
            distinct_hash(0) ^ 0x1,
            Some(Split::Train),
        ));
        for i in 0..2u64 {
            cands.push(cand(
                &format!("v{i}.jpg"),
                Some("loop30m.webm"),
                Some(1_500_000 + i * 30_000),
                true,
                distinct_hash(i) ^ 0x3,
                Some(Split::Val),
            ));
        }
        let plan = plan_dataset_split(
            &cands,
            &LabelDatasetRequest {
                val_fraction: 0.2,
                reviewed_only: true,
                split_strategy: LabelSplitStrategy::TemporalBlocks,
                guard_gap_s: Some(30.0),
                dedup_dhash_distance: Some(6),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(plan.summary.train_images, 4);
        assert_eq!(plan.summary.val_images, 0);
        assert_eq!(plan.summary.excluded_near_duplicates, 3);
        assert!(plan.summary.warnings.iter().any(|w| w.contains("prevent leakage")));
    }

    #[test]
    fn short_clip_large_guard_gap_preserves_train_and_drops_val() {
        let cands = [
            cand("f0.jpg", Some("short.mp4"), Some(0), true, distinct_hash(0), None),
            cand("f1.jpg", Some("short.mp4"), Some(2_000), true, distinct_hash(1), None),
            cand("f2.jpg", Some("short.mp4"), Some(4_000), true, distinct_hash(2), None),
            cand("f3.jpg", Some("short.mp4"), Some(6_000), true, distinct_hash(3), None),
        ];
        let plan = plan_dataset_split(
            &cands,
            &LabelDatasetRequest {
                val_fraction: 0.25,
                split_strategy: LabelSplitStrategy::TemporalBlocks,
                guard_gap_s: Some(30.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((plan.summary.train_images, plan.summary.val_images), (3, 0));
        assert_eq!(plan.summary.excluded_guard_gap, 1);
        assert!(plan.summary.warnings.iter().any(|w| w.contains("Guard gap")));
    }

    #[test]
    fn validation_rejects_invalid_and_contradictory_options() {
        assert!(
            validate_dataset_request(&LabelDatasetRequest { val_fraction: 0.8, ..Default::default() })
                .is_err()
        );
        assert!(
            validate_dataset_request(&LabelDatasetRequest { val_fraction: f32::NAN, ..Default::default() })
                .is_err()
        );
        assert!(
            validate_dataset_request(&LabelDatasetRequest { guard_gap_s: Some(10.0), ..Default::default() })
                .is_err()
        );
        assert!(
            validate_dataset_request(&LabelDatasetRequest {
                val_clips: vec!["a.mp4".into()],
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            validate_dataset_request(&LabelDatasetRequest {
                split_strategy: LabelSplitStrategy::TemporalBlocks,
                val_clips: vec!["a.mp4".into()],
                test_clips: vec!["a.mp4".into()],
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            validate_dataset_request(&LabelDatasetRequest {
                split_strategy: LabelSplitStrategy::TemporalBlocks,
                guard_gap_s: Some(-1.0),
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            validate_dataset_request(&LabelDatasetRequest {
                dedup_dhash_distance: Some(65),
                ..Default::default()
            })
            .is_err()
        );
    }
}
