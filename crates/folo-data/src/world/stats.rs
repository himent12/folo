//! Summary statistics and histograms for world episode datasets ([`WorldDatasetStats`]).

use crate::error::Result;
use crate::stats::Histogram;
use crate::synthetic::math;
use crate::world::dataset::{LoadedWorldDataset, WorldDataset, WorldSplitDataset};
use crate::world::types::{ActionSpace, DoneFlag};
use serde::{Deserialize, Serialize};

/// Default episode-length histogram bin edges (in frames).
pub const EPISODE_LEN_EDGES: [f64; 9] = [0.0, 2.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0];

/// Per-dimension summary statistics for continuous action spaces.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContinuousDimStats {
    /// Dimension name.
    pub name: String,
    /// Minimum observed value (0.0 if empty).
    pub min: f64,
    /// Mean observed value (0.0 if empty).
    pub mean: f64,
    /// Population standard deviation (0.0 if empty).
    pub std: f64,
    /// Maximum observed value (0.0 if empty).
    pub max: f64,
    /// 10-bin histogram spanning `[low, high]`.
    pub histogram: Histogram,
}

/// Action distribution statistics for a split.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActionStats {
    /// Discrete action counts and normalized Shannon entropy in `[0, 1]` (`H / ln(K)`).
    Discrete {
        /// Transition count per action index.
        counts: Vec<u64>,
        /// Normalized Shannon entropy in `[0, 1]` (computed with IEEE-exact `math::ln`).
        normalized_entropy: f64,
    },
    /// Continuous per-dimension summary statistics and histograms.
    Continuous {
        /// Stats per action dimension.
        dims: Vec<ContinuousDimStats>,
    },
}

/// Scalar reward summary for a split.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewardStats {
    /// Number of transitions with rewards.
    pub count: u64,
    /// Minimum reward.
    pub min: f64,
    /// Mean reward.
    pub mean: f64,
    /// Population standard deviation.
    pub std: f64,
    /// Maximum reward.
    pub max: f64,
    /// Sum of all rewards.
    pub sum: f64,
}

/// Termination flag counts for a split.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoneStats {
    /// Steps with [`DoneFlag::Running`].
    pub running: u64,
    /// Steps with [`DoneFlag::Terminated`].
    pub terminated: u64,
    /// Steps with [`DoneFlag::Truncated`].
    pub truncated: u64,
}

/// Statistics for one split of a world dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldSplitStats {
    /// Episode count.
    pub episodes: u64,
    /// Total frame count.
    pub frames: u64,
    /// Total transition count (`frames - episodes`).
    pub transitions: u64,
    /// Total on-disk storage bytes.
    pub bytes: u64,
    /// Distribution of episode lengths (frames), see [`EPISODE_LEN_EDGES`].
    pub episode_len_hist: Histogram,
    /// Action distribution statistics.
    pub actions: ActionStats,
    /// Reward statistics when rewards are present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewards: Option<RewardStats>,
    /// Done flag counts when dones are present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dones: Option<DoneStats>,
}

/// Aggregated statistics across all splits of a [`LoadedWorldDataset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldDatasetStats {
    /// Training split stats.
    pub train: WorldSplitStats,
    /// Validation split stats.
    pub val: WorldSplitStats,
    /// Test split stats.
    pub test: WorldSplitStats,
    /// Total episodes across all splits.
    pub total_episodes: u64,
    /// Total frames across all splits.
    pub total_frames: u64,
    /// Total transitions across all splits.
    pub total_transitions: u64,
    /// Total on-disk bytes across all splits.
    pub total_bytes: u64,
}

/// Computes statistics for a single [`WorldSplitDataset`].
pub fn compute_split_stats(ds: &WorldSplitDataset) -> Result<WorldSplitStats> {
    let episodes = ds.len() as u64;
    let mut frames = 0u64;
    let mut transitions = 0u64;
    let mut episode_len_hist = Histogram::new(&EPISODE_LEN_EDGES);

    let space = ds.action_space();
    let mut disc_counts = match space {
        ActionSpace::Discrete { names } => vec![0u64; names.len()],
        ActionSpace::Continuous { .. } => Vec::new(),
    };
    let (mut cont_min, mut cont_max, mut cont_sum, mut cont_sq, mut cont_cnt, mut cont_hists) = match space {
        ActionSpace::Continuous { dim, low, high, .. } => {
            let hists = (0..*dim)
                .map(|d| {
                    let lo = low[d] as f64;
                    let hi = high[d] as f64;
                    let span = if hi > lo { hi - lo } else { 1.0 };
                    let edges: Vec<f64> = (0..=10).map(|i| lo + span * (i as f64 / 10.0)).collect();
                    Histogram::new(&edges)
                })
                .collect();
            (
                vec![f64::INFINITY; *dim],
                vec![f64::NEG_INFINITY; *dim],
                vec![0.0f64; *dim],
                vec![0.0f64; *dim],
                vec![0u64; *dim],
                hists,
            )
        }
        ActionSpace::Discrete { .. } => {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        }
    };

    let (mut r_count, mut r_min, mut r_max, mut r_sum, mut r_sq) =
        (0u64, f64::INFINITY, f64::NEG_INFINITY, 0.0f64, 0.0f64);
    let mut done_stats = DoneStats::default();
    let mut saw_dones = false;

    for ep in 0..ds.len() {
        let n = ds.episode_len(ep) as u64;
        frames += n;
        transitions += n.saturating_sub(1);
        episode_len_hist.add(n as f64);

        let tr = ds.get_transitions(ep)?;
        match space {
            ActionSpace::Discrete { .. } => {
                for &a in &tr.actions_discrete {
                    if let Some(slot) = disc_counts.get_mut(a as usize) {
                        *slot += 1;
                    }
                }
            }
            ActionSpace::Continuous { dim, .. } => {
                for chunk in tr.actions_continuous.chunks_exact(*dim) {
                    for (d, &v) in chunk.iter().enumerate() {
                        if v.is_finite() {
                            let vf = v as f64;
                            cont_min[d] = cont_min[d].min(vf);
                            cont_max[d] = cont_max[d].max(vf);
                            cont_sum[d] += vf;
                            cont_sq[d] += vf * vf;
                            cont_cnt[d] += 1;
                            cont_hists[d].add(vf);
                        }
                    }
                }
            }
        }
        if let Some(rews) = &tr.rewards {
            for &r in rews {
                if r.is_finite() {
                    let rf = r as f64;
                    r_count += 1;
                    r_min = r_min.min(rf);
                    r_max = r_max.max(rf);
                    r_sum += rf;
                    r_sq += rf * rf;
                }
            }
        }
        if let Some(dones) = &tr.dones {
            saw_dones = true;
            for &d in dones {
                match d {
                    DoneFlag::Running => done_stats.running += 1,
                    DoneFlag::Terminated => done_stats.terminated += 1,
                    DoneFlag::Truncated => done_stats.truncated += 1,
                }
            }
        }
    }

    let actions = match space {
        ActionSpace::Discrete { .. } => {
            let normalized_entropy = normalized_discrete_entropy(&disc_counts);
            ActionStats::Discrete { counts: disc_counts, normalized_entropy }
        }
        ActionSpace::Continuous { dim, names, .. } => {
            let dims = (0..*dim)
                .map(|d| {
                    let c = cont_cnt[d];
                    let (min, max, mean, std) = if c == 0 {
                        (0.0, 0.0, 0.0, 0.0)
                    } else {
                        let mean = cont_sum[d] / c as f64;
                        let var = (cont_sq[d] / c as f64 - mean * mean).max(0.0);
                        (cont_min[d], cont_max[d], mean, var.sqrt())
                    };
                    ContinuousDimStats {
                        name: names[d].clone(),
                        min,
                        mean,
                        std,
                        max,
                        histogram: cont_hists[d].clone(),
                    }
                })
                .collect();
            ActionStats::Continuous { dims }
        }
    };

    let rewards = if ds.has_rewards() && r_count > 0 {
        let mean = r_sum / r_count as f64;
        let var = (r_sq / r_count as f64 - mean * mean).max(0.0);
        Some(RewardStats { count: r_count, min: r_min, mean, std: var.sqrt(), max: r_max, sum: r_sum })
    } else if ds.has_rewards() {
        Some(RewardStats { count: 0, min: 0.0, mean: 0.0, std: 0.0, max: 0.0, sum: 0.0 })
    } else {
        None
    };

    let dones = (ds.has_dones() || saw_dones).then_some(done_stats);

    Ok(WorldSplitStats {
        episodes,
        frames,
        transitions,
        bytes: ds.storage_bytes(),
        episode_len_hist,
        actions,
        rewards,
        dones,
    })
}

/// Computes normalized Shannon entropy `H(p) / ln(K)` in `[0.0, 1.0]` using IEEE-exact `math::ln`.
pub fn normalized_discrete_entropy(counts: &[u64]) -> f64 {
    let k = counts.len();
    if k <= 1 {
        return 0.0;
    }
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let total_f = total as f64;
    let mut h = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = c as f64 / total_f;
            h -= p * math::ln(p);
        }
    }
    let max_h = math::ln(k as f64);
    if max_h <= 0.0 { 0.0 } else { (h / max_h).clamp(0.0, 1.0) }
}

/// Computes statistics across all splits of `ds`.
pub fn compute_world_stats(ds: &LoadedWorldDataset) -> Result<WorldDatasetStats> {
    let train = compute_split_stats(&ds.train)?;
    let val = compute_split_stats(&ds.val)?;
    let test = compute_split_stats(&ds.test)?;
    Ok(WorldDatasetStats {
        total_episodes: train.episodes + val.episodes + test.episodes,
        total_frames: train.frames + val.frames + test.frames,
        total_transitions: train.transitions + val.transitions + test.transitions,
        total_bytes: train.bytes + val.bytes + test.bytes,
        train,
        val,
        test,
    })
}
