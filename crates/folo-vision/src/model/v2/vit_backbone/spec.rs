//! Built-in and custom [`VitBackboneSpec`] configurations for [`super::VitStaBackbone`].

use folo_nn::{Error, Result};

/// Architectural hyperparameters for a [`super::VitStaBackbone`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VitBackboneSpec {
    /// Canonical config name (`"dinov2_s"`, `"dinov2_s_reg4"`, `"dinov2_b"`, `"dinov2_b_reg4"`,
    /// `"dinov2_l_reg4"`, `"vit_t"`, or `"custom"`).
    pub name: &'static str,
    /// Transformer embedding dimension (`192` for `vit_t`, `384` for `dinov2_s*`, `768` for
    /// `dinov2_b*`, `1024` for `dinov2_l_reg4`).
    pub dim: usize,
    /// Number of Pre-LN Transformer blocks (`12` for Small/Base/Tiny, `24` for Large).
    pub depth: usize,
    /// Number of self-attention heads (`3`, `6`, `12`, or `16`).
    pub heads: usize,
    /// MLP hidden expansion ratio (`4`).
    pub mlp_ratio: usize,
    /// Square patch embedding kernel and stride (`16`).
    pub patch_size: usize,
    /// Window side length in patch tokens (`10` -> `4×4` windows of `10×10` at 640 px).
    pub window_size: usize,
    /// Block indices using global attention (only `..num_global_layers` are active).
    pub global_layers: [usize; 4],
    /// Number of active entries in `global_layers`.
    pub num_global_layers: usize,
    /// Number of learnable register tokens (`0` or `4`).
    pub num_register_tokens: usize,
    /// Square base grid size `(base_h, base_w)` of learned `pos_embed` (`40` for 640 px / patch 16).
    pub base_grid: usize,
    /// Block indices tapped for `[P3 (2× up), P4 (1×), P5 (final norm + 2× down)]`.
    pub tap_layers: [usize; 3],
    /// STA detail stream channels `[c_s4, c_s8, c_s16]`.
    pub sta_channels: [usize; 3],
}

impl VitBackboneSpec {
    /// DINOv2-Small (`dim=384, depth=12, heads=6, patch=16, window=10`, no registers, Apache-2.0).
    pub const DINOV2_S: Self = Self {
        name: "dinov2_s",
        dim: 384,
        depth: 12,
        heads: 6,
        mlp_ratio: 4,
        patch_size: 16,
        window_size: 10,
        global_layers: [2, 5, 8, 11],
        num_global_layers: 4,
        num_register_tokens: 0,
        base_grid: 40,
        tap_layers: [5, 8, 11],
        sta_channels: [48, 96, 192],
    };

    /// DINOv2-Small with 4 register tokens (`facebook/dinov2-with-registers-small`, Apache-2.0).
    pub const DINOV2_S_REG4: Self = Self { name: "dinov2_s_reg4", num_register_tokens: 4, ..Self::DINOV2_S };

    /// DINOv2-Base (`dim=768, depth=12, heads=12, patch=16, window=10`, no registers,
    /// `facebook/dinov2-base`, Apache-2.0).
    pub const DINOV2_B: Self = Self {
        name: "dinov2_b",
        dim: 768,
        depth: 12,
        heads: 12,
        mlp_ratio: 4,
        patch_size: 16,
        window_size: 10,
        global_layers: [2, 5, 8, 11],
        num_global_layers: 4,
        num_register_tokens: 0,
        base_grid: 40,
        tap_layers: [5, 8, 11],
        sta_channels: [64, 128, 256],
    };

    /// DINOv2-Base with 4 register tokens (`facebook/dinov2-with-registers-base`, Apache-2.0).
    pub const DINOV2_B_REG4: Self = Self { name: "dinov2_b_reg4", num_register_tokens: 4, ..Self::DINOV2_B };

    /// DINOv2-Large with 4 register tokens (`dim=1024, depth=24, heads=16, patch=16, window=10`,
    /// `global_layers=[5, 11, 17, 23]`, `tap_layers=[11, 17, 23]`,
    /// `facebook/dinov2-with-registers-large`, Apache-2.0).
    pub const DINOV2_L_REG4: Self = Self {
        name: "dinov2_l_reg4",
        dim: 1024,
        depth: 24,
        heads: 16,
        mlp_ratio: 4,
        patch_size: 16,
        window_size: 10,
        global_layers: [5, 11, 17, 23],
        num_global_layers: 4,
        num_register_tokens: 4,
        base_grid: 40,
        tap_layers: [11, 17, 23],
        sta_channels: [64, 128, 256],
    };

    /// Compact ViT-Tiny (`dim=192, depth=12, heads=3, patch=16, window=10`) for `folo2-s`.
    pub const VIT_T: Self = Self {
        name: "vit_t",
        dim: 192,
        depth: 12,
        heads: 3,
        mlp_ratio: 4,
        patch_size: 16,
        window_size: 10,
        global_layers: [2, 5, 8, 11],
        num_global_layers: 4,
        num_register_tokens: 0,
        base_grid: 40,
        tap_layers: [5, 8, 11],
        sta_channels: [32, 64, 128],
    };

    /// Look up a built-in ViT backbone specification by config name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "dinov2_s" => Some(Self::DINOV2_S),
            "dinov2_s_reg4" => Some(Self::DINOV2_S_REG4),
            "dinov2_b" => Some(Self::DINOV2_B),
            "dinov2_b_reg4" => Some(Self::DINOV2_B_REG4),
            "dinov2_l_reg4" => Some(Self::DINOV2_L_REG4),
            "vit_t" => Some(Self::VIT_T),
            _ => None,
        }
    }

    /// True if transformer block `idx` runs global self-attention rather than windowed attention.
    pub fn is_global_layer(&self, idx: usize) -> bool {
        self.global_layers[..self.num_global_layers.min(4)].contains(&idx)
    }

    /// Validate all structural invariants of this specification.
    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 || self.heads == 0 || !self.dim.is_multiple_of(self.heads) {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: dim ({}) must be positive and divisible by heads ({})",
                self.dim, self.heads
            )));
        }
        if self.depth == 0 || self.mlp_ratio == 0 || self.base_grid == 0 {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: depth ({}), mlp_ratio ({}), and base_grid ({}) must be positive",
                self.depth, self.mlp_ratio, self.base_grid
            )));
        }
        if self.patch_size != 16 {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: patch_size ({}) must be 16 (matching STA P3/P4/P5 strides)",
                self.patch_size
            )));
        }
        if self.num_global_layers > self.global_layers.len() {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: num_global_layers ({}) exceeds {}",
                self.num_global_layers,
                self.global_layers.len()
            )));
        }
        if self.tap_layers.iter().any(|&t| t >= self.depth) || self.tap_layers[2] != self.depth - 1 {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: tap_layers {:?} must be < depth ({}) with tap_layers[2] == depth - 1",
                self.tap_layers, self.depth
            )));
        }
        if self.sta_channels.contains(&0) {
            return Err(Error::Invalid(format!(
                "VitBackboneSpec: sta_channels {:?} must be positive",
                self.sta_channels
            )));
        }
        Ok(())
    }
}
