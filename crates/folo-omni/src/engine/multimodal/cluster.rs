//! Deterministic, zero-`libm`, `wasm32`-clean trajectory distance, medoid mode clustering, and
//! per-horizon consensus statistics for [`super::MultiFutureForecaster`].

use std::collections::{BTreeMap, BTreeSet};

use folo_data::Image;
use folo_vision::nms::Detection;
use serde::{Deserialize, Serialize};

/// Clean `-0.0` to `+0.0` for canonical deterministic outputs.
#[inline]
fn clean_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// One predicted step along a single sampled future trajectory.
#[derive(Debug, Clone)]
pub struct FutureStepSample {
    /// 1-based future horizon offset (`1..=H`).
    pub horizon: usize,
    /// Decoded pixel-space object detections for this branch at this horizon.
    pub detections: Vec<Detection>,
    /// Predicted scalar reward at this horizon (if the model has a reward/done head).
    pub reward: Option<f32>,
    /// Predicted termination probability `P(terminated)` in `[0.0, 1.0]` (if enabled).
    pub done_prob: Option<f32>,
    /// Optional decoded RGB frame (populated only when `MultiFutureConfig::decode_frames == true`).
    pub frame: Option<Image>,
}

/// One complete `H`-step future rollout sampled from an initial noise realization `z0`.
#[derive(Debug, Clone)]
pub struct FutureBranch {
    /// 0-based branch index (`0..K`).
    pub branch_id: usize,
    /// Chronological future steps (`len == H`).
    pub steps: Vec<FutureStepSample>,
}

/// A clustered plausible outcome mode produced by deterministic medoid clustering over `K` futures.
#[derive(Debug, Clone)]
pub struct OutcomeMode {
    /// 0-based mode index sorted by descending [`Self::probability`] (tie-broken by ascending
    /// [`Self::medoid_branch`]).
    pub mode_id: usize,
    /// Empirical probability `member_branches.len() as f64 / K as f64` in `(0.0, 1.0]`.
    pub probability: f64,
    /// Branch index of the deterministic cluster medoid minimizing sum of intra-cluster distances.
    pub medoid_branch: usize,
    /// Sorted branch indices assigned to this mode (`0..K`).
    pub member_branches: Vec<usize>,
    /// Mean normalized trajectory distance from cluster members to the medoid (`0.0` for singletons).
    pub intra_mode_spread: f64,
    /// Representative medoid trajectory steps (`branches[medoid_branch].steps`).
    pub steps: Vec<FutureStepSample>,
}

/// Per-class ensemble agreement statistics at a single future horizon.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassHorizonConsensus {
    /// Object class identifier.
    pub class_id: u32,
    /// Fraction of the `K` branches detecting at least one instance of `class_id` in `[0.0, 1.0]`.
    pub presence_prob: f64,
    /// Mean normalized centroid `[cx, cy]` in `[0.0, 1.0]^2` across branches where `class_id` is present.
    pub mean_centroid: [f64; 2],
    /// Population standard deviation `[std_x, std_y]` of normalized centroids across present branches.
    pub centroid_std: [f64; 2],
    /// RMS radial spread `sqrt(var_x + var_y)` of normalized centroids across present branches.
    pub centroid_spread: f64,
}

/// Ensemble consensus and uncertainty summary at a single future horizon `h = 1..=H`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HorizonConsensus {
    /// 1-based future horizon offset (`1..=H`).
    pub horizon: usize,
    /// Per-class presence probability and centroid uncertainty, sorted by ascending `class_id`.
    pub classes: Vec<ClassHorizonConsensus>,
    /// Ensemble mean predicted reward at this horizon (if reward head is present).
    pub reward_mean: Option<f64>,
    /// Ensemble population standard deviation of predicted reward at this horizon.
    pub reward_std: Option<f64>,
    /// Ensemble mean predicted termination probability at this horizon (if done head is present).
    pub done_prob_mean: Option<f64>,
    /// Ensemble population standard deviation of predicted termination probability at this horizon.
    pub done_prob_std: Option<f64>,
    /// RMS per-element latent spread across the `K` branches (`0.0` when `K <= 1`).
    pub latent_spread: f64,
}

#[inline]
fn normalized_centroid(det: &Detection, inv_w: f64, inv_h: f64) -> [f64; 2] {
    let cx = 0.5 * (det.bbox.x1 as f64 + det.bbox.x2 as f64) * inv_w;
    let cy = 0.5 * (det.bbox.y1 as f64 + det.bbox.y2 as f64) * inv_h;
    [cx.clamp(0.0, 1.0), cy.clamp(0.0, 1.0)]
}

#[inline]
fn cmp_point(a: [f64; 2], b: [f64; 2]) -> std::cmp::Ordering {
    a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1]))
}

#[inline]
fn euclid_2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

/// Deterministic, symmetric greedy nearest-neighbor distance between two sets of normalized
/// 2-D centroids of the same object class. Unmatched excess detections incur unit penalty `1.0`.
fn greedy_nn_class_distance(pts_a: &[[f64; 2]], pts_b: &[[f64; 2]]) -> f64 {
    let m = pts_a.len();
    let n = pts_b.len();
    let denom = m.max(n);
    if denom == 0 {
        return 0.0;
    }
    if m == 0 || n == 0 {
        return 1.0;
    }

    struct PairCand {
        dist: f64,
        lo: [f64; 2],
        hi: [f64; 2],
        i: usize,
        j: usize,
    }

    let mut pairs: Vec<PairCand> = Vec::with_capacity(m * n);
    for (i, &pa) in pts_a.iter().enumerate() {
        for (j, &pb) in pts_b.iter().enumerate() {
            let dist = euclid_2d(pa, pb);
            let (lo, hi) = if cmp_point(pa, pb).is_le() { (pa, pb) } else { (pb, pa) };
            pairs.push(PairCand { dist, lo, hi, i, j });
        }
    }
    pairs.sort_by(|x, y| {
        x.dist
            .total_cmp(&y.dist)
            .then_with(|| cmp_point(x.lo, y.lo))
            .then_with(|| cmp_point(x.hi, y.hi))
            .then_with(|| x.i.min(x.j).cmp(&y.i.min(y.j)))
            .then_with(|| x.i.max(x.j).cmp(&y.i.max(y.j)))
    });

    let mut used_a = vec![false; m];
    let mut used_b = vec![false; n];
    let mut matched = 0usize;
    let target_matches = m.min(n);
    let mut total_dist = 0.0f64;

    for cand in pairs {
        if matched == target_matches {
            break;
        }
        if !used_a[cand.i] && !used_b[cand.j] {
            used_a[cand.i] = true;
            used_b[cand.j] = true;
            total_dist += cand.dist;
            matched += 1;
        }
    }

    let unmatched = denom - matched;
    total_dist += unmatched as f64;
    clean_f64(total_dist / (denom as f64))
}

fn group_step_centroids(dets: &[Detection], inv_w: f64, inv_h: f64) -> BTreeMap<u32, Vec<[f64; 2]>> {
    let mut map: BTreeMap<u32, Vec<[f64; 2]>> = BTreeMap::new();
    for det in dets {
        map.entry(det.class).or_default().push(normalized_centroid(det, inv_w, inv_h));
    }
    for pts in map.values_mut() {
        pts.sort_by(|&a, &b| cmp_point(a, b));
    }
    map
}

fn step_detection_distance(a: &BTreeMap<u32, Vec<[f64; 2]>>, b: &BTreeMap<u32, Vec<[f64; 2]>>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let mut classes: BTreeSet<u32> = BTreeSet::new();
    classes.extend(a.keys().copied());
    classes.extend(b.keys().copied());
    let mut sum = 0.0f64;
    for cls in &classes {
        let pa = a.get(cls).map(Vec::as_slice).unwrap_or(&[]);
        let pb = b.get(cls).map(Vec::as_slice).unwrap_or(&[]);
        sum += greedy_nn_class_distance(pa, pb);
    }
    clean_f64(sum / (classes.len() as f64))
}

/// Compute the deterministic, symmetric, class-wise greedy nearest-neighbor normalized trajectory
/// distance `d(branch_a, branch_b)` averaged over `0..max(len_a, len_b)`.
///
/// If two branches have unequal horizons, each missing step in the shorter branch incurs unit
/// mismatch penalty `1.0` so an empty trajectory never collapses pairwise distance to `0.0`.
pub fn trajectory_distance(branch_a: &FutureBranch, branch_b: &FutureBranch, resolution: [u32; 2]) -> f64 {
    let h = branch_a.steps.len().max(branch_b.steps.len());
    if h == 0 {
        return 0.0;
    }
    let inv_w = 1.0 / (resolution[0].max(1) as f64);
    let inv_h = 1.0 / (resolution[1].max(1) as f64);
    let mut sum = 0.0f64;
    for step in 0..h {
        match (branch_a.steps.get(step), branch_b.steps.get(step)) {
            (Some(sa), Some(sb)) => {
                let ga = group_step_centroids(&sa.detections, inv_w, inv_h);
                let gb = group_step_centroids(&sb.detections, inv_w, inv_h);
                sum += step_detection_distance(&ga, &gb);
            }
            _ => {
                sum += 1.0;
            }
        }
    }
    clean_f64(sum / (h as f64))
}

/// Deterministically cluster `K` sampled future branches into [`OutcomeMode`]s using symmetric
/// average-linkage agglomerative clustering under [`trajectory_distance`] and exact medoid
/// selection.
///
/// Merge and medoid ties are broken by ascending [`FutureBranch::branch_id`] (strictly invariant to
/// input slice order), `member_branches` is always sorted ascending by `branch_id`, and returned
/// modes are sorted by descending `probability = member_branches.len() / K` (tie-broken by
/// ascending `medoid_branch`). When branches have unequal horizons, missing steps incur unit
/// mismatch penalty `1.0` per step.
pub fn cluster_trajectories(
    branches: &[FutureBranch],
    resolution: [u32; 2],
    distance_threshold: f64,
) -> Vec<OutcomeMode> {
    let k = branches.len();
    if k == 0 {
        return Vec::new();
    }
    let inv_w = 1.0 / (resolution[0].max(1) as f64);
    let inv_h = 1.0 / (resolution[1].max(1) as f64);
    let h_max = branches.iter().map(|b| b.steps.len()).max().unwrap_or(0);

    // Canonical slice-index order sorted by ascending `branch_id` (breaking duplicate-ID ties by
    // slice index) so pairwise distances, merge ties, floating-point summation, and medoid
    // selection are strictly invariant to input slice permutation.
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by_key(|&idx| (branches[idx].branch_id, idx));

    type StepCentroidMap = BTreeMap<u32, Vec<[f64; 2]>>;

    // Pre-group normalized centroids per branch per horizon in canonical order.
    let grouped: Vec<Vec<Option<StepCentroidMap>>> = order
        .iter()
        .map(|&idx| {
            (0..h_max)
                .map(|step| {
                    branches[idx].steps.get(step).map(|s| group_step_centroids(&s.detections, inv_w, inv_h))
                })
                .collect()
        })
        .collect();

    let mut dist = vec![vec![0.0f64; k]; k];
    if h_max > 0 {
        let inv_h_steps = 1.0 / (h_max as f64);
        for i in 0..k {
            for j in (i + 1)..k {
                let mut s = 0.0f64;
                for step in 0..h_max {
                    s += match (&grouped[i][step], &grouped[j][step]) {
                        (Some(ga), Some(gb)) => step_detection_distance(ga, gb),
                        (None, None) => 0.0,
                        _ => 1.0,
                    };
                }
                let d = clean_f64(s * inv_h_steps);
                dist[i][j] = d;
                dist[j][i] = d;
            }
        }
    }

    // Indices inside `clusters` are canonical positions `0..k` (already sorted by `branch_id`).
    let mut clusters: Vec<Vec<usize>> = (0..k).map(|i| vec![i]).collect();
    while clusters.len() >= 2 {
        let mut best: Option<(usize, usize, f64, usize, usize)> = None;
        for p in 0..clusters.len() {
            for q in (p + 1)..clusters.len() {
                let key_p = branches[order[clusters[p][0]]].branch_id;
                let key_q = branches[order[clusters[q][0]]].branch_id;
                let (lo_key, hi_key, first_c, second_c) = if key_p <= key_q {
                    (key_p, key_q, &clusters[p], &clusters[q])
                } else {
                    (key_q, key_p, &clusters[q], &clusters[p])
                };
                let mut sum = 0.0f64;
                for &i in first_c {
                    for &j in second_c {
                        sum += dist[i][j];
                    }
                }
                let avg = sum / ((clusters[p].len() * clusters[q].len()) as f64);
                let better = match best {
                    None => true,
                    Some((_, _, bd, bkp, bkq)) => match avg.total_cmp(&bd) {
                        std::cmp::Ordering::Less => true,
                        std::cmp::Ordering::Greater => false,
                        std::cmp::Ordering::Equal => (lo_key, hi_key) < (bkp, bkq),
                    },
                };
                if better {
                    best = Some((p, q, avg, lo_key, hi_key));
                }
            }
        }
        let Some((p, q, avg, _, _)) = best else {
            break;
        };
        if avg > distance_threshold {
            break;
        }
        let merged = clusters.remove(q);
        clusters[p].extend(merged);
        clusters[p].sort_unstable();
    }

    let mut modes: Vec<OutcomeMode> = clusters
        .into_iter()
        .map(|members| {
            let mut medoid = members[0];
            let mut best_sum = f64::INFINITY;
            for &cand in &members {
                let s: f64 = members.iter().map(|&other| dist[cand][other]).sum();
                let cand_id = branches[order[cand]].branch_id;
                let medoid_id = branches[order[medoid]].branch_id;
                let better = match s.total_cmp(&best_sum) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => (cand_id, cand) < (medoid_id, medoid),
                };
                if better {
                    best_sum = s;
                    medoid = cand;
                }
            }
            let intra_mode_spread =
                if members.len() <= 1 { 0.0 } else { clean_f64(best_sum / (members.len() as f64)) };
            let probability = clean_f64((members.len() as f64) / (k as f64));
            let medoid_orig = order[medoid];
            let steps = branches[medoid_orig].steps.clone();
            let mut member_branches: Vec<usize> =
                members.into_iter().map(|pos| branches[order[pos]].branch_id).collect();
            member_branches.sort_unstable();
            OutcomeMode {
                mode_id: 0,
                probability,
                medoid_branch: branches[medoid_orig].branch_id,
                member_branches,
                intra_mode_spread,
                steps,
            }
        })
        .collect();

    modes.sort_by(|a, b| {
        b.member_branches
            .len()
            .cmp(&a.member_branches.len())
            .then_with(|| a.medoid_branch.cmp(&b.medoid_branch))
    });
    for (idx, mode) in modes.iter_mut().enumerate() {
        mode.mode_id = idx;
    }
    modes
}

fn mean_and_pop_std(vals: &[f64]) -> (Option<f64>, Option<f64>) {
    if vals.is_empty() {
        return (None, None);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (Some(clean_f64(mean)), Some(clean_f64(var.max(0.0).sqrt())))
}

/// Compute RMS per-element latent spread across `num_futures` flattened equal-length branch
/// vectors (`sqrt(mean_e mean_k (z_{k,e} - mean_e)^2)` in `f64`).
pub fn compute_latent_spread(flat_latents: &[f32], num_futures: usize) -> f64 {
    if num_futures <= 1 || flat_latents.is_empty() || !flat_latents.len().is_multiple_of(num_futures) {
        return 0.0;
    }
    let stride = flat_latents.len() / num_futures;
    let inv_k = 1.0 / (num_futures as f64);
    let mut sum_var = 0.0f64;
    for e in 0..stride {
        let mut mean = 0.0f64;
        for b in 0..num_futures {
            mean += flat_latents[b * stride + e] as f64;
        }
        mean *= inv_k;
        let mut var = 0.0f64;
        for b in 0..num_futures {
            let d = flat_latents[b * stride + e] as f64 - mean;
            var += d * d;
        }
        sum_var += var * inv_k;
    }
    clean_f64((sum_var / (stride as f64)).max(0.0).sqrt())
}

/// Compute per-horizon ensemble consensus statistics across all `K` branches.
pub fn compute_horizon_consensus(
    branches: &[FutureBranch],
    latent_spreads: &[f64],
    resolution: [u32; 2],
) -> Vec<HorizonConsensus> {
    let k = branches.len();
    if k == 0 {
        return Vec::new();
    }
    let h = branches.iter().map(|b| b.steps.len()).min().unwrap_or(0);
    let inv_w = 1.0 / (resolution[0].max(1) as f64);
    let inv_h = 1.0 / (resolution[1].max(1) as f64);
    let inv_k = 1.0 / (k as f64);

    let mut out = Vec::with_capacity(h);
    for step_idx in 0..h {
        let mut all_classes: BTreeSet<u32> = BTreeSet::new();
        for b in branches {
            for det in &b.steps[step_idx].detections {
                all_classes.insert(det.class);
            }
        }

        let mut classes = Vec::with_capacity(all_classes.len());
        for cls in all_classes {
            let mut centroids: Vec<[f64; 2]> = Vec::with_capacity(k);
            for b in branches {
                let best_det =
                    b.steps[step_idx].detections.iter().filter(|d| d.class == cls).max_by(|x, y| {
                        x.score.total_cmp(&y.score).then_with(|| {
                            let cx = normalized_centroid(x, inv_w, inv_h);
                            let cy = normalized_centroid(y, inv_w, inv_h);
                            cmp_point(cy, cx)
                        })
                    });
                if let Some(det) = best_det {
                    centroids.push(normalized_centroid(det, inv_w, inv_h));
                }
            }
            let present = centroids.len();
            let presence_prob = clean_f64((present as f64) * inv_k);
            let (mean_centroid, centroid_std, centroid_spread) = if present == 0 {
                ([0.0, 0.0], [0.0, 0.0], 0.0)
            } else {
                let inv_p = 1.0 / (present as f64);
                let mx = centroids.iter().map(|c| c[0]).sum::<f64>() * inv_p;
                let my = centroids.iter().map(|c| c[1]).sum::<f64>() * inv_p;
                let vx = centroids.iter().map(|c| (c[0] - mx) * (c[0] - mx)).sum::<f64>() * inv_p;
                let vy = centroids.iter().map(|c| (c[1] - my) * (c[1] - my)).sum::<f64>() * inv_p;
                (
                    [clean_f64(mx), clean_f64(my)],
                    [clean_f64(vx.max(0.0).sqrt()), clean_f64(vy.max(0.0).sqrt())],
                    clean_f64((vx + vy).max(0.0).sqrt()),
                )
            };
            classes.push(ClassHorizonConsensus {
                class_id: cls,
                presence_prob,
                mean_centroid,
                centroid_std,
                centroid_spread,
            });
        }

        let rewards: Vec<f64> =
            branches.iter().filter_map(|b| b.steps[step_idx].reward.map(f64::from)).collect();
        let done_probs: Vec<f64> =
            branches.iter().filter_map(|b| b.steps[step_idx].done_prob.map(f64::from)).collect();
        let (reward_mean, reward_std) = mean_and_pop_std(&rewards);
        let (done_prob_mean, done_prob_std) = mean_and_pop_std(&done_probs);
        let latent_spread = clean_f64(latent_spreads.get(step_idx).copied().unwrap_or(0.0));

        out.push(HorizonConsensus {
            horizon: step_idx + 1,
            classes,
            reward_mean,
            reward_std,
            done_prob_mean,
            done_prob_std,
            latent_spread,
        });
    }
    out
}
