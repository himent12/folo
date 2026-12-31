//! Built-in and custom [`ConvNeXtSpec`] configurations for [`super::ConvNeXtBackbone`].

use folo_nn::{Error, Result};

/// Widths and depths of a [`super::ConvNeXtBackbone`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvNeXtSpec {
    /// Canonical config name (`"convnext_t"`, `"convnext_s"`, `"convnext_b"`, or `"custom"`).
    pub name: &'static str,
    /// Channels of the four stages at strides 4, 8, 16 and 32.
    pub dims: [usize; 4],
    /// Number of [`super::ConvNeXtBlock`]s in each stage.
    pub depths: [usize; 4],
}

impl ConvNeXtSpec {
    /// ConvNeXt-Tiny (`timm/convnext_tiny.fb_in22k_ft_in1k_384`, Apache-2.0).
    pub const CONVNEXT_T: Self = Self { name: "convnext_t", dims: [96, 192, 384, 768], depths: [3, 3, 9, 3] };

    /// ConvNeXt-Small (`timm/convnext_small.fb_in22k_ft_in1k_384`, Apache-2.0).
    pub const CONVNEXT_S: Self =
        Self { name: "convnext_s", dims: [96, 192, 384, 768], depths: [3, 3, 27, 3] };

    /// ConvNeXt-Base (`timm/convnext_base.fb_in22k_ft_in1k_384`, Apache-2.0).
    pub const CONVNEXT_B: Self =
        Self { name: "convnext_b", dims: [128, 256, 512, 1024], depths: [3, 3, 27, 3] };

    /// Look up a built-in ConvNeXt specification by config name.
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::CONVNEXT_T, Self::CONVNEXT_S, Self::CONVNEXT_B].into_iter().find(|s| s.name == name)
    }

    /// Reject empty stages and zero widths.
    pub fn validate(&self) -> Result<()> {
        if self.dims.contains(&0) || self.depths.contains(&0) {
            return Err(Error::Invalid(format!(
                "ConvNeXtSpec: dims {:?} and depths {:?} must be positive",
                self.dims, self.depths
            )));
        }
        Ok(())
    }
}
