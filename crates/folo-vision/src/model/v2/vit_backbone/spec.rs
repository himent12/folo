//! Built-in and custom [`VitBackboneSpec`] configurations for [`super::VitStaBackbone`].

use folo_nn::{Error, Result};

crate::pub_structs! {
    /// Architectural hyperparameters for a [`super::VitStaBackbone`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct VitBackboneSpec {
        pub name: &'static str => "Canonical config name (`\"dinov2_s\"`, `\"dinov2_s_reg4\"`, `\"dinov2_b\"`, `\"dinov2_b_reg4\"`, `\"dinov2_l_reg4\"`, `\"vit_t\"`, or `\"custom\"`).",
        pub dim: usize => "Transformer embedding dimension (`192` for `vit_t`, `384` for `dinov2_s*`, `768` for `dinov2_b*`, `1024` for `dinov2_l_reg4`).",
        pub depth: usize => "Number of Pre-LN Transformer blocks (`12` for Small/Base/Tiny, `24` for Large).",
        pub heads: usize => "Number of self-attention heads (`3`, `6`, `12`, or `16`).",
        pub mlp_ratio: usize => "MLP hidden expansion ratio (`4`).",
        pub patch_size: usize => "Square patch embedding kernel and stride (`16`).",
        pub window_size: usize => "Window side length in patch tokens (`10` -> `4×4` windows of `10×10` at 640 px).",
        pub global_layers: [usize; 4] => "Block indices using global attention (only `..num_global_layers` are active).",
        pub num_global_layers: usize => "Number of active entries in `global_layers`.",
        pub num_register_tokens: usize => "Number of learnable register tokens (`0` or `4`).",
        pub base_grid: usize => "Square base grid size `(base_h, base_w)` of learned `pos_embed` (`40` for 640 px / patch 16).",
        pub tap_layers: [usize; 3] => "Block indices tapped for `[P3 (2× up), P4 (1×), P5 (final norm + 2× down)]`.",
        pub sta_channels: [usize; 3] => "STA detail stream channels `[c_s4, c_s8, c_s16]`.",
    }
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
    /// DINOv2-Base (`dim=768, depth=12, heads=12, patch=16, window=10`, no registers, `facebook/dinov2-base`, Apache-2.0).
    pub const DINOV2_B: Self =
        Self { name: "dinov2_b", dim: 768, heads: 12, sta_channels: [64, 128, 256], ..Self::DINOV2_S };
    /// DINOv2-Base with 4 register tokens (`facebook/dinov2-with-registers-base`, Apache-2.0).
    pub const DINOV2_B_REG4: Self = Self { name: "dinov2_b_reg4", num_register_tokens: 4, ..Self::DINOV2_B };
    /// DINOv2-Large with 4 register tokens (`dim=1024, depth=24, heads=16, patch=16, window=10`,
    /// `global_layers=[5, 11, 17, 23]`, `tap_layers=[11, 17, 23]`, `facebook/dinov2-with-registers-large`, Apache-2.0).
    pub const DINOV2_L_REG4: Self = Self {
        name: "dinov2_l_reg4",
        dim: 1024,
        depth: 24,
        heads: 16,
        global_layers: [5, 11, 17, 23],
        tap_layers: [11, 17, 23],
        ..Self::DINOV2_B_REG4
    };
    /// Compact ViT-Tiny (`dim=192, depth=12, heads=3, patch=16, window=10`) for `folo2-s`.
    pub const VIT_T: Self =
        Self { name: "vit_t", dim: 192, heads: 3, sta_channels: [32, 64, 128], ..Self::DINOV2_S };

    /// Look up a built-in ViT backbone specification by config name.
    pub fn from_name(name: &str) -> Option<Self> {
        [
            Self::DINOV2_S,
            Self::DINOV2_S_REG4,
            Self::DINOV2_B,
            Self::DINOV2_B_REG4,
            Self::DINOV2_L_REG4,
            Self::VIT_T,
        ]
        .into_iter()
        .find(|s| s.name == name)
    }

    /// True if transformer block `idx` runs global self-attention rather than windowed attention.
    pub fn is_global_layer(&self, idx: usize) -> bool {
        self.global_layers[..self.num_global_layers.min(4)].contains(&idx)
    }

    /// Validate all structural invariants of this specification.
    pub fn validate(&self) -> Result<()> {
        let checks = [
            (
                self.dim == 0 || self.heads == 0 || !self.dim.is_multiple_of(self.heads),
                format!("dim ({}) must be positive and divisible by heads ({})", self.dim, self.heads),
            ),
            (
                self.depth == 0 || self.mlp_ratio == 0 || self.base_grid == 0,
                format!(
                    "depth ({}), mlp_ratio ({}), and base_grid ({}) must be positive",
                    self.depth, self.mlp_ratio, self.base_grid
                ),
            ),
            (
                self.patch_size != 16,
                format!("patch_size ({}) must be 16 (matching STA P3/P4/P5 strides)", self.patch_size),
            ),
            (
                self.num_global_layers > self.global_layers.len(),
                format!(
                    "num_global_layers ({}) exceeds {}",
                    self.num_global_layers,
                    self.global_layers.len()
                ),
            ),
            (
                self.tap_layers.iter().any(|&t| t >= self.depth) || self.tap_layers[2] != self.depth - 1,
                format!(
                    "tap_layers {:?} must be < depth ({}) with tap_layers[2] == depth - 1",
                    self.tap_layers, self.depth
                ),
            ),
            (
                self.sta_channels.contains(&0),
                format!("sta_channels {:?} must be positive", self.sta_channels),
            ),
        ];
        for (bad, msg) in checks {
            if bad {
                return Err(Error::Invalid(format!("VitBackboneSpec: {msg}")));
            }
        }
        Ok(())
    }
}
