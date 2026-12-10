//! Configuration and reporting types for native DreamerV3 / TD-MPC2 imagination Actor-Critic RL
//! ([`OmniRlFeatureMode`], [`OmniActorCriticConfig`], [`OmniCriticAgg`], and native
//! [`OmniRlTrainConfig`], [`OmniRlTrainReport`], [`OmniCollectReport`]).

#[cfg(not(target_arch = "wasm32"))]
mod train;

#[cfg(not(target_arch = "wasm32"))]
pub use train::{OmniCollectReport, OmniRlTrainConfig, OmniRlTrainReport};

use folo_world::{SymlogTwoHot, WorldActionConfig};
use serde::{Deserialize, Serialize};

use crate::config::{MAX_ACTION_SIZE, OmniModelConfig};
use crate::error::{OmniError, Result};

/// Maximum hidden MLP depth allowed in [`OmniActorCriticConfig`].
pub const MAX_RL_LAYERS: usize = 8;

/// Maximum critic ensemble size allowed in [`OmniActorCriticConfig`].
pub const MAX_RL_CRITICS: usize = 16;

/// Default MLP hidden width for [`OmniActorCriticConfig`].
pub const DEFAULT_RL_HIDDEN_DIM: usize = 256;

/// Default MLP hidden layer count for [`OmniActorCriticConfig`].
pub const DEFAULT_RL_NUM_LAYERS: usize = 2;

/// Default critic ensemble size (`2` — Twin distributional critics).
pub const DEFAULT_RL_NUM_CRITICS: usize = 2;

/// Default DreamerV3 uniform exploration mixture for discrete policies (`1%`).
pub const DEFAULT_RL_UNIMIX: f32 = 0.01;

/// Default minimum clamped log-standard-deviation for continuous tanh-Gaussian policies.
pub const DEFAULT_RL_LOG_STD_MIN: f32 = -5.0;

/// Default maximum clamped log-standard-deviation for continuous tanh-Gaussian policies.
pub const DEFAULT_RL_LOG_STD_MAX: f32 = 2.0;

/// Default TD-MPC2 SimNorm simplex group count in [`OmniActorCriticConfig::sota_for_model`].
pub const DEFAULT_RL_SIMNORM_GROUPS: usize = 8;

/// Default [`SymlogTwoHot`] bin count in [`OmniActorCriticConfig::sota_for_model`] (`65` odd bins
/// over `[-20, 20]`).
///
/// Compared to DreamerV3's legacy 255-bin default (kept intact on [`OmniActorCriticConfig::for_model`]
/// and [`Default`]), 65 bins concentrates gradient mass ~4× tighter per bin (`ln(65) = 4.17` vs
/// `ln(255) = 5.54`), giving dramatically faster critic convergence in short 100–200 iteration
/// imagination RL runs while preserving the full `±4.85e8` symlog return range.
pub const DEFAULT_RL_SOTA_TWOHOT_BINS: usize = 65;

/// Maximum number of leading detection classes included in [`OmniRlFeatureMode::GeoSpatial`]
/// pairwise relational geometry (`0 <= i < j < min(num_classes, 12)`).
pub const MAX_GEOSPATIAL_PAIRWISE_CLASSES: usize = 12;

/// Spatial feature pooling layout extracted from [`crate::FoloOmniModel`]'s shared perception
/// pyramid (`n3`, `s3`, `delta_n3`, `n5`, and optional recurrent spatial `memory`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OmniRlFeatureMode {
    /// Legacy translation-invariant global average/max pooling (`v1` `.folo` default):
    /// `[GAP(n3), GMP(n3), GAP(s3), GMP(s3), GAP(|delta_n3|), GAP(n5), GMP(n5)]`
    /// plus `[GAP(memory), GMP(memory)]` when `memory_channels > 0`.
    #[default]
    LegacyPool,
    /// Geometry-, velocity-, and relation-preserving spatial pooling:
    /// all [`Self::LegacyPool`] features plus:
    /// - mass-gated differentiable class spatial moments `(mu_x, mu_y, sigma_x, sigma_y)` on `s3`
    ///   over normalized `[-1, 1]` `(u, v)` coordinate grids (`4 * num_classes`),
    /// - signed spatial motion dipole moments `[GAP(delta_n3), mean(u * delta_n3), mean(v * delta_n3)]`
    ///   (`3 * neck_c3`),
    /// - 2×2 spatial quadrant pooling (`TL, TR, BL, BR`) on `s3` (`4 * num_classes`) and `n5`
    ///   (`4 * neck_c5`), with single-cell broadcast on `1×1` grids,
    /// - mass-gated pairwise relational geometry `(m_i * m_j * dx, m_i * m_j * dy, m_i * m_j * dist)`
    ///   for every class pair `0 <= i < j < min(num_classes, 12)` (`3 * K * (K - 1) / 2`).
    GeoSpatial,
}

/// Ensemble aggregation rule across distributional critic value estimates `V_k(s)` or `Q_k(s, a)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OmniCriticAgg {
    /// Conservative elementwise minimum across critics (TD3 / TD-MPC2 lower bound).
    #[default]
    Min,
    /// Arithmetic mean across critics.
    Mean,
}

const fn default_hidden_dim() -> usize {
    DEFAULT_RL_HIDDEN_DIM
}

const fn default_num_layers() -> usize {
    DEFAULT_RL_NUM_LAYERS
}

const fn default_num_critics() -> usize {
    DEFAULT_RL_NUM_CRITICS
}

const fn default_unimix() -> f32 {
    DEFAULT_RL_UNIMIX
}

const fn default_log_std_min() -> f32 {
    DEFAULT_RL_LOG_STD_MIN
}

const fn default_log_std_max() -> f32 {
    DEFAULT_RL_LOG_STD_MAX
}

/// Architecture and distribution configuration for [`super::OmniActorCritic`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniActorCriticConfig {
    /// Compact object- and memory-aware state feature dimension (`>= 1`).
    ///
    /// Use [`Self::for_model`], [`Self::for_model_geospatial`], [`Self::sota_for_model`], or
    /// [`Self::feature_dim_for_model_mode`] to derive the exact dimension matching a
    /// [`crate::FoloOmniModel`].
    pub feature_dim: usize,
    /// Action conditioning interface (`Discrete { num_actions }` or `Continuous { dim }`).
    pub action: WorldActionConfig,
    /// Hidden width of the LayerNorm + SiLU Actor and Critic MLPs (default `256`).
    #[serde(default = "default_hidden_dim")]
    pub hidden_dim: usize,
    /// Number of LayerNorm + SiLU hidden MLP layers per network (`1..=8`, default `2`).
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    /// Number of independent distributional critics in the ensemble (`1..=16`, default `2`).
    #[serde(default = "default_num_critics")]
    pub num_critics: usize,
    /// Ensemble value aggregation strategy (`Min` [default] or `Mean`).
    #[serde(default)]
    pub critic_agg: OmniCriticAgg,
    /// DreamerV3 symlog two-hot distributional codec for every critic (default 255 bins, `±20.0`).
    #[serde(default)]
    pub twohot: SymlogTwoHot,
    /// DreamerV3 uniform exploration floor in `[0.0, 1.0)` mixed into discrete softmax probabilities
    /// (`(1 - unimix) * softmax(logits) + unimix / A`, default `0.01`).
    #[serde(default = "default_unimix")]
    pub unimix: f32,
    /// Lower clamp on continuous policy `log_std` (default `-5.0`).
    #[serde(default = "default_log_std_min")]
    pub log_std_min: f32,
    /// Upper clamp on continuous policy `log_std` (default `2.0`).
    #[serde(default = "default_log_std_max")]
    pub log_std_max: f32,
    /// Feature pooling mode extracted from [`crate::FoloOmniModel`]'s shared perception pyramid
    /// (default [`OmniRlFeatureMode::LegacyPool`] for v1 `.folo` compatibility).
    #[serde(default)]
    pub feature_mode: OmniRlFeatureMode,
    /// Optional TD-MPC2 SimNorm simplex group count applied to the penultimate hidden representation
    /// of Actor and Critic MLPs (`0` = disabled for legacy compatibility; when `> 0`, must divide
    /// `hidden_dim` with simplex width `hidden_dim / simnorm_groups >= 2`).
    #[serde(default)]
    pub simnorm_groups: usize,
    /// When `true` (discrete actions only), use an ensemble of distributional action-value
    /// `Q(s, a)` critics (`[B, A, num_bins]`) with exact discrete Expected-Q soft policy gradients
    /// instead of state-value `V(s)` critics (default `false` for v1 `.folo` compatibility).
    #[serde(default)]
    pub use_q_critic: bool,
}

impl Default for OmniActorCriticConfig {
    fn default() -> Self {
        Self {
            feature_dim: 128,
            action: WorldActionConfig::Discrete { num_actions: 9 },
            hidden_dim: DEFAULT_RL_HIDDEN_DIM,
            num_layers: DEFAULT_RL_NUM_LAYERS,
            num_critics: DEFAULT_RL_NUM_CRITICS,
            critic_agg: OmniCriticAgg::Min,
            twohot: SymlogTwoHot::default(),
            unimix: DEFAULT_RL_UNIMIX,
            log_std_min: DEFAULT_RL_LOG_STD_MIN,
            log_std_max: DEFAULT_RL_LOG_STD_MAX,
            feature_mode: OmniRlFeatureMode::LegacyPool,
            simnorm_groups: 0,
            use_q_critic: false,
        }
    }
}

impl OmniActorCriticConfig {
    /// Number of unordered class pairs `0 <= i < j < min(num_classes, 12)` used in
    /// [`OmniRlFeatureMode::GeoSpatial`] pairwise relational geometry.
    pub const fn geospatial_pairwise_count(num_classes: usize) -> usize {
        let k = if num_classes < MAX_GEOSPATIAL_PAIRWISE_CLASSES {
            num_classes
        } else {
            MAX_GEOSPATIAL_PAIRWISE_CLASSES
        };
        if k < 2 { 0 } else { k * (k - 1) / 2 }
    }

    /// Compute the exact legacy (`LegacyPool`) compact RL state feature dimension extracted from a
    /// [`crate::FoloOmniModel`] configured with `model_cfg`:
    ///
    /// `[GAP(n3), GMP(n3), GAP(s3), GMP(s3), GAP(|delta_n3|), GAP(n5), GMP(n5)]`
    /// (`= 3 * neck_c3 + 2 * num_classes + 2 * neck_c5`)
    /// plus `[GAP(memory), GMP(memory)]` (`+ 2 * memory_channels`) when `memory_channels > 0`.
    pub const fn feature_dim_for_model(model_cfg: &OmniModelConfig) -> usize {
        Self::feature_dim_for_model_mode(model_cfg, OmniRlFeatureMode::LegacyPool)
    }

    /// Compute the exact RL state feature dimension extracted from a [`crate::FoloOmniModel`]
    /// configured with `model_cfg` under `mode` ([`OmniRlFeatureMode::LegacyPool`] or
    /// [`OmniRlFeatureMode::GeoSpatial`]).
    pub const fn feature_dim_for_model_mode(model_cfg: &OmniModelConfig, mode: OmniRlFeatureMode) -> usize {
        let spec = model_cfg.scale.spec();
        let cn3 = spec.neck[0];
        let cn5 = spec.neck[2];
        let nc = model_cfg.num_classes;
        let legacy = 3 * cn3 + 2 * nc + 2 * cn5 + 2 * model_cfg.memory_channels;
        match mode {
            OmniRlFeatureMode::LegacyPool => legacy,
            OmniRlFeatureMode::GeoSpatial => {
                let pairs = Self::geospatial_pairwise_count(nc);
                // moments(s3): 4*nc, motion_dipoles(delta_n3): 3*cn3,
                // quadrants(s3): 4*nc, quadrants(n5): 4*cn5, pairwise(s3): 3*pairs.
                legacy + 4 * nc + 3 * cn3 + 4 * nc + 4 * cn5 + 3 * pairs
            }
        }
    }

    /// Construct a default (`LegacyPool`) [`OmniActorCriticConfig`] whose `feature_dim` and `action`
    /// match `model_cfg` exactly.
    pub fn for_model(model_cfg: &OmniModelConfig) -> Self {
        Self::for_model_mode(model_cfg, OmniRlFeatureMode::LegacyPool)
    }

    /// Construct an [`OmniActorCriticConfig`] matching `model_cfg` under an explicit
    /// [`OmniRlFeatureMode`].
    pub fn for_model_mode(model_cfg: &OmniModelConfig, mode: OmniRlFeatureMode) -> Self {
        Self {
            feature_dim: Self::feature_dim_for_model_mode(model_cfg, mode),
            action: model_cfg.action.clone(),
            feature_mode: mode,
            ..Self::default()
        }
    }

    /// Construct a [`OmniRlFeatureMode::GeoSpatial`] [`OmniActorCriticConfig`] whose `feature_dim`
    /// and `action` match `model_cfg` exactly.
    pub fn for_model_geospatial(model_cfg: &OmniModelConfig) -> Self {
        Self::for_model_mode(model_cfg, OmniRlFeatureMode::GeoSpatial)
    }

    /// Construct the SOTA [`OmniActorCriticConfig`] preset for `model_cfg`:
    /// - [`OmniRlFeatureMode::GeoSpatial`] coordinate-moment + dipole + quadrant + pairwise pooling,
    /// - TD-MPC2 SimNorm (`simnorm_groups = 8`) on penultimate MLP hidden layers,
    /// - Sharper 65-bin [`SymlogTwoHot`] (`DEFAULT_RL_SOTA_TWOHOT_BINS`) over `±20.0` for rapid
    ///   critic convergence in short 100–200 iteration imagination runs (while legacy
    ///   [`Self::for_model`] keeps 255 bins untouched),
    /// - Distributional `Q(s, a)` action-value critic ensemble (`use_q_critic = true`) whenever
    ///   `model_cfg.action` is discrete (automatically `false` for continuous action spaces).
    pub fn sota_for_model(model_cfg: &OmniModelConfig) -> Self {
        let is_discrete = matches!(model_cfg.action, WorldActionConfig::Discrete { .. });
        Self {
            feature_dim: Self::feature_dim_for_model_mode(model_cfg, OmniRlFeatureMode::GeoSpatial),
            action: model_cfg.action.clone(),
            twohot: SymlogTwoHot { num_bins: DEFAULT_RL_SOTA_TWOHOT_BINS, ..SymlogTwoHot::default() },
            feature_mode: OmniRlFeatureMode::GeoSpatial,
            simnorm_groups: DEFAULT_RL_SIMNORM_GROUPS,
            use_q_critic: is_discrete,
            ..Self::default()
        }
    }

    /// Override the feature width directly (e.g. for standalone synthetic feature tests).
    pub fn with_feature_dim(mut self, feature_dim: usize) -> Self {
        self.feature_dim = feature_dim;
        self
    }

    /// Override the [`OmniRlFeatureMode`] (`LegacyPool` or `GeoSpatial`).
    ///
    /// Note: when matching a [`crate::FoloOmniModel`], prefer [`Self::for_model_geospatial`] or
    /// [`Self::for_model_mode`] (or pair this with
    /// `.with_feature_dim(Self::feature_dim_for_model_mode(model_cfg, mode))`) so `feature_dim`
    /// matches `mode`.
    pub fn with_feature_mode(mut self, mode: OmniRlFeatureMode) -> Self {
        self.feature_mode = mode;
        self
    }

    /// Override the MLP hidden dimension.
    pub fn with_hidden_dim(mut self, hidden_dim: usize) -> Self {
        self.hidden_dim = hidden_dim;
        self
    }

    /// Override the number of hidden LayerNorm + SiLU MLP layers (`1..=8`).
    pub fn with_num_layers(mut self, num_layers: usize) -> Self {
        self.num_layers = num_layers;
        self
    }

    /// Override the distributional critic ensemble size (`1..=16`).
    pub fn with_num_critics(mut self, num_critics: usize) -> Self {
        self.num_critics = num_critics;
        self
    }

    /// Override the ensemble critic aggregation rule (`Min` or `Mean`).
    pub fn with_critic_agg(mut self, critic_agg: OmniCriticAgg) -> Self {
        self.critic_agg = critic_agg;
        self
    }

    /// Override the [`SymlogTwoHot`] distributional codec.
    pub fn with_twohot(mut self, twohot: SymlogTwoHot) -> Self {
        self.twohot = twohot;
        self
    }

    /// Override the discrete DreamerV3 uniform exploration floor in `[0.0, 1.0)`.
    pub fn with_unimix(mut self, unimix: f32) -> Self {
        self.unimix = unimix;
        self
    }

    /// Override the continuous policy `[log_std_min, log_std_max]` clamp bounds.
    pub fn with_log_std_bounds(mut self, min: f32, max: f32) -> Self {
        self.log_std_min = min;
        self.log_std_max = max;
        self
    }

    /// Override TD-MPC2 SimNorm simplex group count (`0` disables SimNorm; when `> 0`, must divide
    /// `hidden_dim` with simplex width `hidden_dim / simnorm_groups >= 2`).
    pub fn with_simnorm_groups(mut self, simnorm_groups: usize) -> Self {
        self.simnorm_groups = simnorm_groups;
        self
    }

    /// Enable or disable the discrete action-value distributional `Q(s, a)` critic ensemble.
    pub fn with_q_critic(mut self, use_q_critic: bool) -> Self {
        self.use_q_critic = use_q_critic;
        self
    }

    /// Short canonical architecture identifier written to `folo.arch` in `.folo` files.
    pub fn arch_name(&self) -> String {
        let act = match self.action {
            WorldActionConfig::Discrete { num_actions } => format!("d{num_actions}"),
            WorldActionConfig::Continuous { dim } => format!("c{dim}"),
        };
        let mut s = format!(
            "folo-omni-rl-f{}h{}l{}k{}-{}",
            self.feature_dim, self.hidden_dim, self.num_layers, self.num_critics, act
        );
        if self.feature_mode == OmniRlFeatureMode::GeoSpatial {
            s.push_str("-geo");
        }
        if self.simnorm_groups > 0 {
            s.push_str(&format!("-sn{}", self.simnorm_groups));
        }
        if self.use_q_critic {
            s.push_str("-q");
        }
        s
    }

    /// Validate all architecture, action, SimNorm, Q-critic, and distributional hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if self.feature_dim == 0 {
            return Err(OmniError::Invalid("OmniActorCriticConfig: feature_dim must be >= 1".into()));
        }
        if self.hidden_dim == 0 {
            return Err(OmniError::Invalid("OmniActorCriticConfig: hidden_dim must be >= 1".into()));
        }
        if self.num_layers == 0 || self.num_layers > MAX_RL_LAYERS {
            return Err(OmniError::Invalid(format!(
                "OmniActorCriticConfig: num_layers must be in 1..={MAX_RL_LAYERS}, got {}",
                self.num_layers
            )));
        }
        if self.num_critics == 0 || self.num_critics > MAX_RL_CRITICS {
            return Err(OmniError::Invalid(format!(
                "OmniActorCriticConfig: num_critics must be in 1..={MAX_RL_CRITICS}, got {}",
                self.num_critics
            )));
        }
        self.action.validate()?;
        if self.action.size() > MAX_ACTION_SIZE {
            return Err(OmniError::Invalid(format!(
                "OmniActorCriticConfig: action size ({}) exceeds MAX_ACTION_SIZE ({MAX_ACTION_SIZE})",
                self.action.size()
            )));
        }
        self.twohot.validate()?;
        if !self.unimix.is_finite() || !(0.0..1.0).contains(&self.unimix) {
            return Err(OmniError::Invalid(format!(
                "OmniActorCriticConfig: unimix must be finite and in [0.0, 1.0), got {}",
                self.unimix
            )));
        }
        if !self.log_std_min.is_finite()
            || !self.log_std_max.is_finite()
            || self.log_std_min < -20.0
            || self.log_std_max > 10.0
            || self.log_std_min >= self.log_std_max
        {
            return Err(OmniError::Invalid(format!(
                "OmniActorCriticConfig: log_std bounds [{}, {}] must be finite, within [-20, 10], with min < max",
                self.log_std_min, self.log_std_max
            )));
        }
        if self.simnorm_groups > 0 {
            if !self.hidden_dim.is_multiple_of(self.simnorm_groups) {
                return Err(OmniError::Invalid(format!(
                    "OmniActorCriticConfig: hidden_dim ({}) must be divisible by simnorm_groups ({})",
                    self.hidden_dim, self.simnorm_groups
                )));
            }
            let simplex_dim = self.hidden_dim / self.simnorm_groups;
            if simplex_dim < 2 {
                return Err(OmniError::Invalid(format!(
                    "OmniActorCriticConfig: simnorm simplex width hidden_dim / simnorm_groups ({} / {} = {simplex_dim}) must be >= 2",
                    self.hidden_dim, self.simnorm_groups
                )));
            }
        }
        if self.use_q_critic && !matches!(self.action, WorldActionConfig::Discrete { .. }) {
            return Err(OmniError::Invalid(
                "OmniActorCriticConfig: use_q_critic = true requires WorldActionConfig::Discrete".into(),
            ));
        }

        // Checked dimension products so corrupt headers cannot overflow allocation sizes.
        let check_mul = |a: usize, b: usize, label: &str| -> Result<()> {
            if a.checked_mul(b).is_none() {
                return Err(OmniError::Invalid(format!(
                    "OmniActorCriticConfig: {label} [{a}, {b}] overflows usize"
                )));
            }
            Ok(())
        };
        check_mul(self.hidden_dim, self.feature_dim, "input linear weight")?;
        check_mul(self.hidden_dim, self.hidden_dim, "hidden linear weight")?;
        check_mul(self.action.size(), self.hidden_dim, "actor output weight")?;
        check_mul(self.twohot.num_bins, self.hidden_dim, "critic output weight")?;
        if self.use_q_critic {
            let q_out = self.action.size().checked_mul(self.twohot.num_bins).ok_or_else(|| {
                OmniError::Invalid(format!(
                    "OmniActorCriticConfig: q_critic output dim {} * {} overflows usize",
                    self.action.size(),
                    self.twohot.num_bins
                ))
            })?;
            check_mul(q_out, self.hidden_dim, "q_critic output weight")?;
        }
        Ok(())
    }
}
