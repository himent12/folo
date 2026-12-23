//! Leakage-safe train/val/test splitting for labeling job exports (`random` and `temporal_blocks`
//! with same-clip guard gaps, exact-copy protection, perceptual `dHash` deduplication and video
//! `64x36` local luminance verification).

mod luma;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use folo_api::{LabelDatasetRequest, LabelImageProvenance, LabelSplitStrategy, LabelSplitSummary, Split};

use crate::error::Result;
use crate::util::Rng;

use super::validate::check_clip_name;
use super::{dataset, invalid};

#[cfg(test)]
use luma::{LUMA_CELL_DIFF_THRESH, LUMA_MAX_DIFF_CELLS, luma_grids_near_duplicate};
pub(crate) use luma::{LUMA_GRID_LEN, luma_grid_64x36, write_luma_sig};
use luma::{compute_min_cross_split_dhash, deduplicate_splits, hydrate_verified_hashes};

const MAX_GUARD_GAP_S: f64 = 86_400.0;
const MAX_VAL_CLIPS: usize = 256;

/// One eligible labeled image moved into the split planner.
pub(super) struct SplitCandidate {
    pub item: dataset::Item,
    pub dhash: Option<u64>,
    pub luma_sig: Option<Arc<[u8; LUMA_GRID_LEN]>>,
    pub luma_sig_path: Option<PathBuf>,
    pub provenance: Option<Box<LabelImageProvenance>>,
}

/// Pre-filtered job snapshot (excluded records are counted without cloning their paths or boxes).
pub(super) struct SplitInput {
    pub total_images: u64,
    pub excluded_unlabeled: u64,
    pub excluded_unreviewed: u64,
    pub eligible: Vec<SplitCandidate>,
    pub unreviewed_reserved_test: Vec<String>,
}

/// Planned train/val/test partition and its audit summary.
pub(super) struct SplitPlan {
    pub train: Vec<dataset::Item>,
    pub val: Vec<dataset::Item>,
    pub test: Vec<dataset::Item>,
    pub summary: LabelSplitSummary,
    pub unmatched_val_clips: Vec<String>,
    pub unmatched_test_clips: Vec<String>,
    pub unreviewed_reserved_test: Vec<String>,
    pub dedup_ran: bool,
    pub had_video_provenance: bool,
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

/// Computes a deterministic train/val/test split and leakage-audit summary from `input`.
///
/// When `strict` is true (dataset export), file verification failures during hash hydration fail
/// immediately rather than silently dropping modified or corrupt sources.
pub(super) fn plan_dataset_split(
    input: SplitInput,
    req: &LabelDatasetRequest,
    strict: bool,
) -> Result<SplitPlan> {
    let clips = validate_dataset_request(req)?;
    let SplitInput {
        total_images,
        excluded_unlabeled,
        excluded_unreviewed,
        eligible,
        unreviewed_reserved_test,
    } = input;
    let eligible_images = eligible.len() as u64;
    let mut warnings = Vec::new();
    if !unreviewed_reserved_test.is_empty() {
        let sample = unreviewed_reserved_test.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
        let extra = if unreviewed_reserved_test.len() > 3 {
            format!(" (+{} more)", unreviewed_reserved_test.len() - 3)
        } else {
            String::new()
        };
        warnings.push(format!(
            "{} reserved untouched test frame(s) are still unreviewed ({sample}{extra}); review or remove them before exporting with reviewed_only so cross-split deduplication and guard gaps protect the test holdout.",
            unreviewed_reserved_test.len()
        ));
    }
    if eligible.is_empty() {
        if req.reviewed_only && excluded_unreviewed > 0 {
            warnings.push(format!(
                "No reviewed images yet ({excluded_unreviewed} labeled images are still unreviewed)."
            ));
        } else {
            warnings.push("No labeled images yet.".into());
        }
        for clip in &clips.test {
            warnings.push(format!("Requested untouched test clip '{clip}' has no eligible images."));
        }
        for clip in &clips.val {
            warnings.push(format!("Requested held-out clip '{clip}' has no eligible images."));
        }
        return Ok(SplitPlan {
            train: Vec::new(),
            val: Vec::new(),
            test: Vec::new(),
            unmatched_val_clips: clips.val,
            unmatched_test_clips: clips.test,
            unreviewed_reserved_test,
            dedup_ran: false,
            had_video_provenance: false,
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

    let had_video_provenance = eligible.iter().any(|c| c.provenance.is_some());
    let TemporalPartition { mut train, mut val, mut test, unmatched_val_clips, unmatched_test_clips } =
        match req.split_strategy {
            LabelSplitStrategy::Random => {
                let (train, val) = partition_random(eligible, req.val_fraction, req.seed);
                TemporalPartition {
                    train,
                    val,
                    test: Vec::new(),
                    unmatched_val_clips: Vec::new(),
                    unmatched_test_clips: Vec::new(),
                }
            }
            LabelSplitStrategy::TemporalBlocks => {
                partition_temporal(eligible, req.val_fraction, &clips, &mut warnings)
            }
        };

    let initial_val_nonempty = !val.is_empty();
    let mut warned_val_empty = false;
    let mut excluded_guard_gap = 0u64;
    if req.split_strategy == LabelSplitStrategy::TemporalBlocks
        && let Some(gap_s) = req.guard_gap_s
        && gap_s > 0.0
    {
        let (val_before, test_before) = (val.len(), test.len());
        excluded_guard_gap = enforce_guard_gaps(&mut train, &mut val, &mut test, gap_s, &mut warnings);
        if val_before > 0 && val.is_empty() {
            warned_val_empty = true;
            if !warnings.iter().any(|w| w.contains("validation") && w.contains("Guard gap")) {
                warnings.push(format!(
                    "Guard gap ({gap_s:.1}s) excluded all validation frames; use a longer clip, a smaller guard gap, or a separate validation clip."
                ));
            }
        }
        if test_before > 0
            && test.is_empty()
            && !warnings.iter().any(|w| w.contains("untouched test") && w.contains("Guard gap"))
        {
            warnings.push(format!(
                "Guard gap ({gap_s:.1}s) excluded all untouched test frames; use a longer clip, a smaller guard gap, or a separate test clip."
            ));
        }
    }

    let mut excluded_near_duplicates = 0u64;
    let mut min_cross_split_dhash_distance = None;
    let (train_before_dedup, val_before_dedup, test_before_dedup) = (train.len(), val.len(), test.len());
    let dedup_ran = req.dedup_dhash_distance.is_some() || had_video_provenance;
    if dedup_ran {
        let need_perceptual = req.dedup_dhash_distance.is_some();
        let use_local_luma = need_perceptual
            && req.dedup_local_luma.unwrap_or(req.split_strategy == LabelSplitStrategy::TemporalBlocks);
        hydrate_verified_hashes(
            &mut train,
            &mut val,
            &mut test,
            need_perceptual,
            use_local_luma,
            strict,
            &mut warnings,
        )?;
        excluded_near_duplicates =
            deduplicate_splits(&mut train, &mut val, &mut test, req.dedup_dhash_distance, use_local_luma);
        if need_perceptual {
            min_cross_split_dhash_distance = compute_min_cross_split_dhash(&train, &val, &test);
        }
        if train_before_dedup > 0 && train.is_empty() && !test.is_empty() {
            let msg = match req.dedup_dhash_distance {
                Some(max_dist) => format!(
                    "All training images matched the reserved untouched test set within dHash distance {max_dist} and were excluded to prevent leakage. Add independent training footage instead of repeating the held-out clip."
                ),
                None => "All training images were exact byte duplicates of the reserved untouched test set and were excluded to prevent leakage. Add independent training footage instead of repeating the held-out clip.".into(),
            };
            warnings.push(msg);
        }
        if val_before_dedup > 0 && val.is_empty() && (!train.is_empty() || !test.is_empty()) {
            warned_val_empty = true;
            let msg = match req.dedup_dhash_distance {
                Some(max_dist) => format!(
                    "All held-out validation images matched training or test images within dHash distance {max_dist} and were excluded to prevent leakage. Add a separate clip for held-out evaluation."
                ),
                None => "All held-out validation images were exact byte duplicates of training or test images and were excluded to prevent leakage. Add a separate clip for held-out evaluation.".into(),
            };
            warnings.push(msg);
        }
        if test_before_dedup > 0 && test.is_empty() && !train.is_empty() {
            let msg = match req.dedup_dhash_distance {
                Some(max_dist) => format!(
                    "All untouched test images were excluded during deduplication within dHash distance {max_dist}. Add an independent clip for untouched test evaluation."
                ),
                None => "All untouched test images were excluded as exact byte duplicates during deduplication. Add an independent clip for untouched test evaluation.".into(),
            };
            warnings.push(msg);
        }
    }

    let min_cross_split_gap_s = compute_min_cross_split_gap_s(&train, &val, &test);
    let train_clips = distinct_clips(&train);
    let val_clips = distinct_clips(&val);
    let test_clips = distinct_clips(&test);

    if val.is_empty()
        && !train.is_empty()
        && !warned_val_empty
        && (req.val_fraction > 0.0 || !clips.val.is_empty())
        && !initial_val_nonempty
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
        unmatched_val_clips,
        unmatched_test_clips,
        unreviewed_reserved_test,
        dedup_ran,
        had_video_provenance,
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
    c.provenance.as_deref().map(|p| p.clip.as_str())
}

fn timestamp_of(c: &SplitCandidate) -> Option<u64> {
    c.provenance.as_deref().and_then(|p| p.timestamp_ms)
}

fn frame_index_of(c: &SplitCandidate) -> Option<u64> {
    c.provenance.as_deref().and_then(|p| p.frame_index)
}

fn split_hint_of(c: &SplitCandidate) -> Option<Split> {
    c.provenance.as_deref().and_then(|p| p.split_hint)
}

#[derive(Clone, Copy)]
enum TemporalOrder {
    Timestamp,
    FrameIndex,
    Filename,
}

fn temporal_sort_key(order: TemporalOrder, i: usize, c: &SplitCandidate) -> (&str, u64, u64, &str, usize) {
    let clip = clip_of(c).unwrap_or("");
    let (primary, secondary) = match order {
        TemporalOrder::Timestamp => {
            (timestamp_of(c).unwrap_or(u64::MAX), frame_index_of(c).unwrap_or(u64::MAX))
        }
        TemporalOrder::FrameIndex => {
            (frame_index_of(c).unwrap_or(u64::MAX), timestamp_of(c).unwrap_or(u64::MAX))
        }
        TemporalOrder::Filename => (0, 0),
    };
    (clip, primary, secondary, c.item.file.as_str(), i)
}

struct TemporalPartition {
    train: Vec<SplitCandidate>,
    val: Vec<SplitCandidate>,
    test: Vec<SplitCandidate>,
    unmatched_val_clips: Vec<String>,
    unmatched_test_clips: Vec<String>,
}

fn partition_temporal(
    eligible: Vec<SplitCandidate>,
    val_fraction: f32,
    clips: &ValidatedClips,
    warnings: &mut Vec<String>,
) -> TemporalPartition {
    let val_wanted: HashSet<&str> = clips.val.iter().map(String::as_str).collect();
    let test_wanted: HashSet<&str> = clips.test.iter().map(String::as_str).collect();

    // Step 1: carve out untouched `test` split.
    // Explicit `test_clips` are added to `test`, while existing `split_hint: "test"` frames on
    // unlisted clips are preserved (unless explicitly reassigned to `val` by `val_clips`).
    let mut matched_test: HashSet<&str> = HashSet::new();
    let mut overridden_test_clips: BTreeSet<String> = BTreeSet::new();
    let (mut pool, mut test) = (Vec::new(), Vec::new());
    for c in eligible {
        let clip = clip_of(&c);
        if let Some(name) = clip
            && let Some(&key) = test_wanted.get(name)
        {
            matched_test.insert(key);
            test.push(c);
        } else if split_hint_of(&c) == Some(Split::Test) {
            if let Some(name) = clip
                && val_wanted.contains(name)
            {
                overridden_test_clips.insert(name.to_string());
                pool.push(c);
            } else {
                test.push(c);
            }
        } else {
            pool.push(c);
        }
    }
    let mut unmatched_test = Vec::new();
    for clip in &clips.test {
        if !matched_test.contains(clip.as_str()) {
            unmatched_test.push(clip.clone());
            warnings.push(format!("Requested untouched test clip '{clip}' has no eligible images."));
        }
    }
    for clip in overridden_test_clips {
        warnings.push(format!("Clip '{clip}' had split_hint 'test' overridden to 'val' by val_clips."));
    }

    if pool.is_empty() {
        warnings.push(
            "Every eligible image belonged to the untouched test split, leaving no training images.".into(),
        );
        for clip in &clips.val {
            warnings.push(format!("Requested held-out clip '{clip}' has no eligible images."));
        }
        return TemporalPartition {
            train: Vec::new(),
            val: Vec::new(),
            test,
            unmatched_val_clips: clips.val.clone(),
            unmatched_test_clips: unmatched_test,
        };
    }

    // Step 2: partition the remaining pool into `train` and checkpoint-selection `val`.
    if !clips.val.is_empty() {
        let mut matched_val: HashSet<&str> = HashSet::new();
        let (mut train, mut val) = (Vec::new(), Vec::new());
        for c in pool {
            if let Some(clip) = clip_of(&c)
                && let Some(&key) = val_wanted.get(clip)
            {
                matched_val.insert(key);
                val.push(c);
            } else {
                train.push(c);
            }
        }
        let mut unmatched_val = Vec::new();
        for clip in &clips.val {
            if !matched_val.contains(clip.as_str()) {
                unmatched_val.push(clip.clone());
                warnings.push(format!("Requested held-out clip '{clip}' has no eligible images."));
            }
        }
        if train.is_empty() {
            warnings.push(
                "Every eligible non-test image belonged to val_clips, leaving no training images.".into(),
            );
        }
        return TemporalPartition {
            train,
            val,
            test,
            unmatched_val_clips: unmatched_val,
            unmatched_test_clips: unmatched_test,
        };
    }

    if val_fraction == 0.0 {
        return TemporalPartition {
            train: pool,
            val: Vec::new(),
            test,
            unmatched_val_clips: Vec::new(),
            unmatched_test_clips: unmatched_test,
        };
    }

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
        return TemporalPartition {
            train,
            val,
            test,
            unmatched_val_clips: Vec::new(),
            unmatched_test_clips: unmatched_test,
        };
    }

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
            return TemporalPartition {
                train,
                val,
                test,
                unmatched_val_clips: Vec::new(),
                unmatched_test_clips: unmatched_test,
            };
        }
    }

    // Single clip (or unclipped sequence) -> contiguous tail block using one consistent key across
    // the entire sequence so partial timestamps never reorder untimed frames past later timed ones.
    let order = if pool.iter().all(|c| timestamp_of(c).is_some()) {
        TemporalOrder::Timestamp
    } else if pool.iter().all(|c| frame_index_of(c).is_some()) {
        TemporalOrder::FrameIndex
    } else {
        if target_val > 0 {
            warnings.push(
                "Frames lacked complete timestamps or frame_index; temporal_blocks fell back to filename order, which may not match video chronology."
                    .into(),
            );
        }
        TemporalOrder::Filename
    };
    let mut indexed: Vec<(usize, SplitCandidate)> = pool.into_iter().enumerate().collect();
    indexed
        .sort_by(|(ia, a), (ib, b)| temporal_sort_key(order, *ia, a).cmp(&temporal_sort_key(order, *ib, b)));
    let ordered: Vec<SplitCandidate> = indexed.into_iter().map(|(_, c)| c).collect();
    let split_at = ordered.len().saturating_sub(target_val);
    let mut iter = ordered.into_iter();
    let train: Vec<SplitCandidate> = iter.by_ref().take(split_at).collect();
    let val: Vec<SplitCandidate> = iter.collect();
    TemporalPartition {
        train,
        val,
        test,
        unmatched_val_clips: Vec::new(),
        unmatched_test_clips: unmatched_test,
    }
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

fn exclude_untimed_shared_clips(
    train: &mut Vec<SplitCandidate>,
    val: &mut Vec<SplitCandidate>,
    test: &mut Vec<SplitCandidate>,
    warnings: &mut Vec<String>,
) -> u64 {
    let mut dropped_for_untimed_test: BTreeMap<String, u64> = BTreeMap::new();
    let mut dropped_untimed_by_clip: BTreeMap<String, u64> = BTreeMap::new();
    let mut dropped_val_for_untimed_train: BTreeMap<String, u64> = BTreeMap::new();

    // Protect reserved `test` frames unconditionally (timed or untimed): if `test` has any untimed
    // frame on clip C, temporal separation on C cannot be verified, so exclude all `train` and `val`
    // frames from C rather than evicting the reserved `test` frame.
    let untimed_test_clips: HashSet<String> = test
        .iter()
        .filter(|c| timestamp_of(c).is_none())
        .filter_map(|c| clip_of(c).map(str::to_string))
        .collect();
    if !untimed_test_clips.is_empty() {
        for split in [&mut *train, &mut *val] {
            split.retain(|c| {
                if let Some(clip) = clip_of(c)
                    && untimed_test_clips.contains(clip)
                {
                    *dropped_for_untimed_test.entry(clip.to_string()).or_insert(0) += 1;
                    return false;
                }
                true
            });
        }
    }

    let mut clip_mask: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, slice) in [train.as_slice(), val.as_slice(), test.as_slice()].iter().enumerate() {
        let bit = 1usize << idx;
        for c in *slice {
            if let Some(clip) = clip_of(c) {
                *clip_mask.entry(clip.to_string()).or_insert(0) |= bit;
            }
        }
    }
    let shared: HashSet<String> =
        clip_mask.into_iter().filter(|(_, mask)| mask.count_ones() >= 2).map(|(c, _)| c).collect();
    if !shared.is_empty() {
        // Drop untimed `val` frames in shared clips so untimed frames never enter `val` unverifiably.
        val.retain(|c| {
            if timestamp_of(c).is_none()
                && let Some(clip) = clip_of(c)
                && shared.contains(clip)
            {
                *dropped_untimed_by_clip.entry(clip.to_string()).or_insert(0) += 1;
                return false;
            }
            true
        });
        // Protect reserved timed `test` frames: always drop untimed `train` frames on any clip in `test`.
        let test_clips: HashSet<String> =
            test.iter().filter_map(|c| clip_of(c).map(str::to_string)).collect();
        if !test_clips.is_empty() {
            train.retain(|c| {
                if timestamp_of(c).is_none()
                    && let Some(clip) = clip_of(c)
                    && test_clips.contains(clip)
                {
                    *dropped_untimed_by_clip.entry(clip.to_string()).or_insert(0) += 1;
                    return false;
                }
                true
            });
        }
        // Handle clips still shared between `train` and `val`: drop untimed `train` frames when
        // at least one `train` frame survives, otherwise drop colliding `val` frames to preserve `train`.
        let val_clips: HashSet<String> = val.iter().filter_map(|c| clip_of(c).map(str::to_string)).collect();
        if !val_clips.is_empty() && !train.is_empty() {
            let surviving_train = train
                .iter()
                .filter(|c| {
                    !(timestamp_of(c).is_none() && clip_of(c).is_some_and(|clip| val_clips.contains(clip)))
                })
                .count();
            if surviving_train > 0 {
                train.retain(|c| {
                    if timestamp_of(c).is_none()
                        && let Some(clip) = clip_of(c)
                        && val_clips.contains(clip)
                    {
                        *dropped_untimed_by_clip.entry(clip.to_string()).or_insert(0) += 1;
                        return false;
                    }
                    true
                });
            } else {
                let untimed_train_clips: HashSet<String> = train
                    .iter()
                    .filter(|c| timestamp_of(c).is_none())
                    .filter_map(|c| clip_of(c).map(str::to_string))
                    .collect();
                val.retain(|c| {
                    if let Some(clip) = clip_of(c)
                        && untimed_train_clips.contains(clip)
                    {
                        *dropped_val_for_untimed_train.entry(clip.to_string()).or_insert(0) += 1;
                        return false;
                    }
                    true
                });
            }
        }
    }

    let mut total = 0u64;
    for (clip, count) in dropped_for_untimed_test {
        total += count;
        warnings.push(format!(
            "Excluded {count} training/validation frame(s) from shared clip '{clip}' because reserved untouched test frame(s) on that clip lacked timestamps required by guard_gap_s."
        ));
    }
    for (clip, count) in dropped_untimed_by_clip {
        total += count;
        warnings.push(format!(
            "Excluded {count} untimed frame(s) from shared clip '{clip}' because guard_gap_s requires timestamps to verify temporal separation."
        ));
    }
    for (clip, count) in dropped_val_for_untimed_train {
        total += count;
        warnings.push(format!(
            "Excluded {count} validation frame(s) from shared clip '{clip}' because all remaining training frames on that clip lacked timestamps required by guard_gap_s."
        ));
    }
    total
}

/// Enforces `guard_gap_s` across all three split pairs (`train↔test`, `val↔test`, `train↔val`).
/// Reserved untouched `test` frames are always protected first; colliding `train` or `val` frames
/// are trimmed instead (and an impossible split emits an explicit warning and refuses export).
fn enforce_guard_gaps(
    train: &mut Vec<SplitCandidate>,
    val: &mut Vec<SplitCandidate>,
    test: &mut Vec<SplitCandidate>,
    guard_gap_s: f64,
    warnings: &mut Vec<String>,
) -> u64 {
    let mut dropped = exclude_untimed_shared_clips(train, val, test, warnings);
    let train_before_test_gap = train.len();
    dropped += enforce_pair_gap(train, test, guard_gap_s, false, "untouched test", warnings);
    if train_before_test_gap > 0 && train.is_empty() && !test.is_empty() {
        warnings.push(format!(
            "Guard gap ({guard_gap_s:.1}s) excluded all training frames colliding with the reserved untouched test set; use a longer clip, a smaller guard gap, or separate clips."
        ));
    }
    dropped += enforce_pair_gap(val, test, guard_gap_s, false, "untouched test", warnings);
    dropped += enforce_pair_gap(train, val, guard_gap_s, true, "validation", warnings);
    dropped
}

fn within_guard_gap(a_ms: u64, b_ms: u64, guard_gap_s: f64) -> bool {
    (a_ms.abs_diff(b_ms) as f64 / 1000.0) < guard_gap_s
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
            .is_some_and(|pts| pts.iter().any(|&p_ms| within_guard_gap(ts, p_ms, guard_gap_s)))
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
            .is_some_and(|tts| tts.iter().any(|&t_ms| within_guard_gap(ts, t_ms, guard_gap_s)))
    });
    let dropped = (before - protect_side.len()) as u64;
    if dropped > 0 && protect_side.is_empty() {
        warnings.push(format!(
            "Guard gap ({guard_gap_s:.1}s) excluded all {protect_label} frames from the same clip; use a longer clip, a smaller guard gap, or a separate held-out clip."
        ));
    }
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

fn distinct_clips(items: &[SplitCandidate]) -> Vec<String> {
    items.iter().filter_map(|c| clip_of(c).map(str::to_string)).collect::<BTreeSet<_>>().into_iter().collect()
}
