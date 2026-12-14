//! Deterministic, zero-`libm` per-reset domain randomization for [`super::ProceduralEnv`].

use super::physics::circle_hits_wall;
use super::sim::SmRng;
use super::spec::{ProceduralBackdrop, ProceduralEnvSpec};
use crate::error::{DataError, Result};
use crate::rng::mix_seed;
use crate::world::augment::build_rgb_lut;
use serde::{Deserialize, Serialize};

const DOMAIN_RAND_SALT: u64 = 0x444F_4D41_494E_5244;

const ALL_BACKDROPS: [ProceduralBackdrop; 6] = [
    ProceduralBackdrop::Grid,
    ProceduralBackdrop::Arena,
    ProceduralBackdrop::Road,
    ProceduralBackdrop::Corridor,
    ProceduralBackdrop::Space,
    ProceduralBackdrop::Plain,
];

/// Per-reset visual and geometric domain randomization settings for [`super::ProceduralEnv`].
///
/// When attached to [`ProceduralEnvSpec::domain_rand`], each [`super::ProceduralEnv::reset`] call
/// deterministically samples a randomized palette, backdrop, lighting gain/white-balance, wall layout
/// perturbation, and entity scale perturbation from the reset seed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralDomainRandConfig {
    /// Randomly choose a [`ProceduralBackdrop`] style on each reset.
    pub randomize_backdrop: bool,
    /// Per-channel symmetric RGB jitter amplitude (`±amp`) for `theme.background`.
    pub bg_rgb_jitter: u8,
    /// Per-channel symmetric RGB jitter amplitude (`±amp`) for `theme.accent`.
    pub accent_rgb_jitter: u8,
    /// Per-channel symmetric RGB jitter amplitude (`±amp`) for `theme.wall_color`.
    pub wall_rgb_jitter: u8,
    /// Per-channel symmetric RGB jitter amplitude (`±amp`) for player and entity colours.
    pub entity_rgb_jitter: u8,
    /// Multiplicative global lighting gain range `[min, max]` (default `[1.0, 1.0]`).
    pub lighting_gain: [f32; 2],
    /// Symmetric white-balance shift magnitude `d` scaling `R*(1+d), G, B*(1-d)` (default `0.0`).
    pub color_temp_shift: f32,
    /// Symmetric normalized position jitter applied to static walls without blocking player spawn.
    pub wall_pos_jitter: f32,
    /// Symmetric multiplicative radius jitter `1 ± delta` applied to entities within valid bounds.
    pub entity_scale_jitter: f32,
}

impl Default for ProceduralDomainRandConfig {
    fn default() -> Self {
        Self {
            randomize_backdrop: false,
            bg_rgb_jitter: 0,
            accent_rgb_jitter: 0,
            wall_rgb_jitter: 0,
            entity_rgb_jitter: 0,
            lighting_gain: [1.0, 1.0],
            color_temp_shift: 0.0,
            wall_pos_jitter: 0.0,
            entity_scale_jitter: 0.0,
        }
    }
}

impl ProceduralDomainRandConfig {
    /// Validates all randomization ranges.
    pub fn validate(&self) -> Result<()> {
        let [gmin, gmax] = self.lighting_gain;
        if !gmin.is_finite() || !gmax.is_finite() || gmin <= 0.0 || gmin > gmax || gmax > 4.0 {
            return Err(DataError::Config(format!(
                "domain_rand.lighting_gain must satisfy 0 < min <= max <= 4, got [{gmin}, {gmax}]"
            )));
        }
        if !self.color_temp_shift.is_finite() || !(0.0..=1.0).contains(&self.color_temp_shift) {
            return Err(DataError::Config(format!(
                "domain_rand.color_temp_shift must be finite in [0, 1], got {}",
                self.color_temp_shift
            )));
        }
        if !self.wall_pos_jitter.is_finite() || !(0.0..=0.5).contains(&self.wall_pos_jitter) {
            return Err(DataError::Config(format!(
                "domain_rand.wall_pos_jitter must be finite in [0, 0.5], got {}",
                self.wall_pos_jitter
            )));
        }
        if !self.entity_scale_jitter.is_finite() || !(0.0..=0.8).contains(&self.entity_scale_jitter) {
            return Err(DataError::Config(format!(
                "domain_rand.entity_scale_jitter must be finite in [0, 0.8], got {}",
                self.entity_scale_jitter
            )));
        }
        Ok(())
    }
}

/// Realized per-episode randomized spec and optional lighting/white-balance LUT.
#[derive(Clone)]
pub(crate) struct EpisodeDomainRand {
    pub(crate) spec: ProceduralEnvSpec,
    pub(crate) lighting_lut: Option<[[u8; 256]; 3]>,
}

#[inline]
fn jitter_rgb(rgb: [u8; 3], amp: u8, rng: &mut SmRng) -> [u8; 3] {
    if amp == 0 {
        return rgb;
    }
    let span = (amp as usize) * 2 + 1;
    let amp_i = amp as i32;
    [
        (rgb[0] as i32 + rng.below(span) as i32 - amp_i).clamp(0, 255) as u8,
        (rgb[1] as i32 + rng.below(span) as i32 - amp_i).clamp(0, 255) as u8,
        (rgb[2] as i32 + rng.below(span) as i32 - amp_i).clamp(0, 255) as u8,
    ]
}

/// Deterministically derives an [`EpisodeDomainRand`] for `seed` from `base` and `cfg`.
pub(crate) fn sample_episode_rand(
    base: &ProceduralEnvSpec,
    cfg: &ProceduralDomainRandConfig,
    seed: u64,
) -> EpisodeDomainRand {
    let mut rng = SmRng::new(mix_seed(&[seed, DOMAIN_RAND_SALT]));
    let mut spec = base.clone();

    if cfg.randomize_backdrop {
        spec.theme.style = ALL_BACKDROPS[rng.below(ALL_BACKDROPS.len())];
    }
    spec.theme.background = jitter_rgb(spec.theme.background, cfg.bg_rgb_jitter, &mut rng);
    spec.theme.accent = jitter_rgb(spec.theme.accent, cfg.accent_rgb_jitter, &mut rng);
    spec.theme.wall_color = jitter_rgb(spec.theme.wall_color, cfg.wall_rgb_jitter, &mut rng);

    if cfg.entity_rgb_jitter > 0 {
        spec.player.color = jitter_rgb(spec.player.color, cfg.entity_rgb_jitter, &mut rng);
        for ent in &mut spec.entities {
            ent.color = jitter_rgb(ent.color, cfg.entity_rgb_jitter, &mut rng);
        }
    }

    if cfg.entity_scale_jitter > 0.0 {
        let base_pr = base.player.radius;
        let base_px = base.player.start_pos[0].clamp(base_pr, 1.0 - base_pr);
        let base_py = base.player.start_pos[1].clamp(base_pr, 1.0 - base_pr);
        let p_scale = 1.0 + rng.uniform(-cfg.entity_scale_jitter, cfg.entity_scale_jitter);
        let cand_pr = (base_pr * p_scale).clamp(0.02, 0.20);
        let cand_px = spec.player.start_pos[0].clamp(cand_pr, 1.0 - cand_pr);
        let cand_py = spec.player.start_pos[1].clamp(cand_pr, 1.0 - cand_pr);
        let base_clear = !base.walls.iter().any(|w| circle_hits_wall(base_px, base_py, base_pr, w));
        let cand_hits_base_wall = base.walls.iter().any(|w| circle_hits_wall(cand_px, cand_py, cand_pr, w));
        if !base_clear || !cand_hits_base_wall {
            spec.player.radius = cand_pr;
        }
        for ent in &mut spec.entities {
            let s = 1.0 + rng.uniform(-cfg.entity_scale_jitter, cfg.entity_scale_jitter);
            ent.radius = (ent.radius * s).clamp(0.015, 0.20);
        }
    }

    if cfg.wall_pos_jitter > 0.0 {
        let pr = spec.player.radius;
        let px = spec.player.start_pos[0].clamp(pr, 1.0 - pr);
        let py = spec.player.start_pos[1].clamp(pr, 1.0 - pr);
        let safe_r = pr + 0.03;
        for w in &mut spec.walls {
            let max_x = (1.0 - w.w).max(0.0);
            let max_y = (1.0 - w.h).max(0.0);
            let orig = w.clone();
            for _ in 0..16 {
                let dx = rng.uniform(-cfg.wall_pos_jitter, cfg.wall_pos_jitter);
                let dy = rng.uniform(-cfg.wall_pos_jitter, cfg.wall_pos_jitter);
                let mut cand = orig.clone();
                cand.x = (orig.x + dx).clamp(0.0, max_x);
                cand.y = (orig.y + dy).clamp(0.0, max_y);
                if !circle_hits_wall(px, py, safe_r, &cand) {
                    *w = cand;
                    break;
                }
            }
        }
    }

    let has_gain = cfg.lighting_gain[0] != 1.0 || cfg.lighting_gain[1] != 1.0;
    let has_ct = cfg.color_temp_shift > 0.0;
    let lighting_lut = if has_gain || has_ct {
        let gain = if cfg.lighting_gain[0] == cfg.lighting_gain[1] {
            cfg.lighting_gain[0]
        } else {
            rng.uniform(cfg.lighting_gain[0], cfg.lighting_gain[1])
        };
        let wb = if has_ct { rng.uniform(-cfg.color_temp_shift, cfg.color_temp_shift) } else { 0.0 };
        Some(build_rgb_lut(gain, 0.0, wb))
    } else {
        None
    };

    EpisodeDomainRand { spec, lighting_lut }
}
