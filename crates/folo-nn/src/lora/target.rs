//! Which layers of a model an adapter covers ([`LoraTarget`]).

use serde::{Deserialize, Serialize};

use super::layers::Adaptable;
use crate::Result;

/// The layers of a model to adapt.
///
/// Only [`Linear`](crate::Linear) layers and [`Conv2d`](crate::Conv2d) layers with one group are adapted. A depthwise
/// or grouped convolution has few weights and no useful low-rank form, so every target leaves it out.
///
/// ```
/// use folo_nn::lora::LoraTarget;
/// let t: LoraTarget = serde_json::from_str(r#""attention_qkv_proj""#).unwrap();
/// assert_eq!(t, LoraTarget::AttentionQkvProj);
/// let t: LoraTarget = serde_json::from_str(r#"{"custom_patterns": ["neck", "backbone.*.cv1"]}"#).unwrap();
/// assert_eq!(t, LoraTarget::CustomPatterns(vec!["neck".into(), "backbone.*.cv1".into()]));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraTarget {
    /// The query/key/value and output projections of attention blocks, whether linear or 1×1 convolutions.
    AttentionQkvProj,
    /// Every linear layer.
    AllLinear,
    /// Every 1×1 convolution.
    #[serde(rename = "all_conv1x1")]
    AllConv1x1,
    /// Every adaptable layer under `backbone` and `neck`.
    #[default]
    BackboneAndNeck,
    /// The layers whose path matches one of the patterns.
    ///
    /// A pattern without `*` names whole path segments in a row: `neck` matches every layer of the neck and `qkv`
    /// matches `backbone.block0.qkv`. A pattern with `*` is compared with the complete path, and `*` stands for any
    /// characters, dots included.
    CustomPatterns(Vec<String>),
}

impl LoraTarget {
    pub(super) fn validate(&self) -> Result<()> {
        if let Self::CustomPatterns(p) = self {
            invalid_if!(p.is_empty(), "LoRA: custom_patterns needs at least one pattern");
            invalid_if!(
                p.iter().any(|p| p.is_empty() || p.trim() != p),
                "LoRA: custom_patterns has an empty pattern or one with spaces around it: {p:?}"
            );
        }
        Ok(())
    }

    /// Whether the layer at `path` is covered. `has_layer` tells whether another path is a layer of the model.
    pub(super) fn covers(&self, path: &str, layer: &Adaptable<'_>, has_layer: &dyn Fn(&str) -> bool) -> bool {
        match self {
            Self::AttentionQkvProj => is_attention_projection(path, has_layer),
            Self::AllLinear => matches!(layer, Adaptable::Linear(_)),
            Self::AllConv1x1 => matches!(layer, Adaptable::Conv2d(c) if c.config().kernel == 1),
            Self::BackboneAndNeck => matches!(path.split('.').next(), Some("backbone" | "neck")),
            Self::CustomPatterns(p) => p.iter().any(|p| pattern_matches(p, path)),
        }
    }
}

/// `qkv` and the `proj` or `out_proj` beside it. Attention blocks built from a `ConvBnAct` hold the layer one level
/// down, as `qkv.conv`. Other blocks also name a layer `proj`, so it counts only next to a `qkv`.
fn is_attention_projection(path: &str, has_layer: &dyn Fn(&str) -> bool) -> bool {
    let (path, conv) = path.strip_suffix(".conv").map_or((path, ""), |p| (p, ".conv"));
    let (parent, name) = path.rsplit_once('.').map_or(("", path), |(p, n)| (p, n));
    match name {
        "qkv" => true,
        "proj" | "out_proj" => {
            let dot = if parent.is_empty() { "" } else { "." };
            has_layer(&format!("{parent}{dot}qkv{conv}"))
        }
        _ => false,
    }
}

fn pattern_matches(pattern: &str, path: &str) -> bool {
    if !pattern.contains('*') {
        return path.match_indices(pattern).any(|(i, m)| {
            let end = i + m.len();
            (i == 0 || path.as_bytes()[i - 1] == b'.') && (end == path.len() || path.as_bytes()[end] == b'.')
        });
    }
    let mut parts = pattern.split('*');
    let Some(mut rest) = path.strip_prefix(parts.next().unwrap_or("")) else { return false };
    let mut parts: Vec<&str> = parts.collect();
    let last = parts.pop().unwrap_or("");
    for p in parts {
        // The earliest match leaves the most of the path for the parts that follow.
        let Some(i) = rest.find(p) else { return false };
        rest = &rest[i + p.len()..];
    }
    rest.ends_with(last)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_match_whole_segments_or_globs() {
        for (pattern, path, want) in [
            ("neck", "neck.td4.cv1.conv", true),
            ("neck", "bottleneck.cv1", false),
            ("cv1", "neck.td4.cv1.conv", true),
            ("cv1", "neck.td4.cv10.conv", false),
            ("td4.cv1", "neck.td4.cv1.conv", true),
            ("td4.conv", "neck.td4.cv1.conv", false),
            ("neck.td4.cv1.conv", "neck.td4.cv1.conv", true),
            ("backbone.*.cv1", "backbone.stage2.m0.cv1", true),
            ("backbone.*.cv1", "backbone.stage2.m0.cv1.conv", false),
            ("backbone.*", "neck.backbone.x", false),
            ("*.conv", "neck.td4.cv1.conv", true),
            ("*stage*cv2*", "backbone.stage3.cv2.conv", true),
            ("a*a", "a", false),
            ("a*a", "aa", true),
            ("*", "anything.at.all", true),
        ] {
            assert_eq!(pattern_matches(pattern, path), want, "{pattern} on {path}");
        }
    }

    #[test]
    fn a_projection_counts_only_beside_a_qkv() {
        let layers = ["psa.attn.qkv.conv", "blk.qkv", "gate.proj"];
        let has = |p: &str| layers.contains(&p);
        for (path, want) in [
            ("psa.attn.qkv.conv", true),
            ("psa.attn.proj.conv", true),
            ("psa.attn.pe.conv", false),
            ("blk.proj", true),
            ("blk.out_proj", true),
            ("gate.proj", false),
            ("qkv", true),
        ] {
            assert_eq!(is_attention_projection(path, &has), want, "{path}");
        }
    }

    #[test]
    fn names_are_stable_in_json() {
        for (t, json) in [
            (LoraTarget::AttentionQkvProj, r#""attention_qkv_proj""#),
            (LoraTarget::AllLinear, r#""all_linear""#),
            (LoraTarget::AllConv1x1, r#""all_conv1x1""#),
            (LoraTarget::BackboneAndNeck, r#""backbone_and_neck""#),
            (LoraTarget::CustomPatterns(vec!["neck".into()]), r#"{"custom_patterns":["neck"]}"#),
        ] {
            assert_eq!(serde_json::to_string(&t).unwrap(), json);
            assert_eq!(serde_json::from_str::<LoraTarget>(json).unwrap(), t);
        }
    }
}
