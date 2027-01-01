//! Operations of one forward pass, from the same walk over the layers as the memory estimate.

use folo_nn::io::ModelConfig;

use super::super::MAX_AUTO_BATCH_CLASSES;
use super::{add, analyze_model, mul, mul3};
use crate::error::Result;
use crate::model::HeadMode;

/// GFLOPs of one image of `imgsz × imgsz` pixels in the fused detector of `config`, two per multiply-add.
///
/// Counts convolutions, linear layers and the matrix products of attention. Leaves out activations, normalization,
/// biases, additions, pooling, resizing, the points that the edge and query refinements sample, and everything after the
/// head. A model with a one-to-one head counts one head, because prediction runs one, without the 1×1 layer that only
/// the one-to-one branch of v2 has.
pub fn forward_gflops(config: &ModelConfig, imgsz: u32) -> Result<f64> {
    config.validate()?;
    // Sizes that no model has, and that could overflow in the walk.
    config_error_if!(
        config.num_classes.max(config.in_channels) > MAX_AUTO_BATCH_CLASSES,
        "a model with {} classes and {} input channels is too large to count",
        config.num_classes,
        config.in_channels
    );
    let config = ModelConfig { head: HeadMode::O2m.as_str().into(), ..config.clone() };
    let stats = analyze_model(&config, imgsz as usize, false, true, false)?;
    let convs = stats.convs.iter().fold(0, |sum, c| {
        let weights = mul3(c.cout as u64, (c.cin / c.groups) as u64, mul(c.k as u64, c.k as u64));
        add(sum, mul3(weights, c.oh as u64, c.ow as u64))
    });
    Ok(2.0 * add(convs, stats.other_macs) as f64 / 1e9)
}

#[cfg(test)]
mod tests {
    use folo_nn::io::{FOLO2_SPEC, FOLO2_SPEC_LEGACY};

    use super::*;

    /// Expected values come from a count written apart from this one, not from its output.
    #[track_caller]
    fn check(config: &ModelConfig, imgsz: u32, want: f64) {
        let got = forward_gflops(config, imgsz).unwrap();
        assert!((got - want).abs() < 1e-9, "{got} instead of {want} for {config:?} at {imgsz}");
    }

    fn v2(set: impl FnOnce(&mut ModelConfig)) -> ModelConfig {
        let mut config = ModelConfig::new_v2("n", 80).unwrap();
        set(&mut config);
        config
    }

    #[test]
    fn every_size_costs_what_the_docs_say() {
        let cents =
            |config: &ModelConfig, imgsz| (forward_gflops(config, imgsz).unwrap() * 100.0).round() / 100.0;
        // docs/MODEL.md: v1 at 640 and 320, and v2 at 640 in the compact and the older layout.
        for (scale, v1, v1_320, compact, legacy) in [
            ("n", 6.54, 1.62, 5.43, 6.57),
            ("s", 21.59, 5.37, 18.20, 21.67),
            ("m", 68.10, 17.00, 48.46, 56.52),
            ("l", 87.15, 21.74, 83.32, 103.00),
            ("x", 195.27, 48.75, 135.57, 180.32),
        ] {
            let config = ModelConfig::new(scale, 80).unwrap();
            assert_eq!((cents(&config, 640), cents(&config, 320)), (v1, v1_320), "folo-{scale}");
            for (spec, want) in [(FOLO2_SPEC, compact), (FOLO2_SPEC_LEGACY, legacy)] {
                let config = ModelConfig::new_v2_spec(scale, 80, spec).unwrap();
                assert_eq!(cents(&config, 640), want, "folo2-{scale} spec {spec}");
            }
        }
    }

    #[test]
    fn the_downloads_cost_what_the_benchmarks_say() {
        let mut nano = ModelConfig::new("n", 80).unwrap();
        nano.compact_box = true;
        check(&nano, 640, 5.4877312);
        let mut small = ModelConfig::new_v2("s", 80).unwrap();
        small.plus = Some(true);
        check(&small, 640, 20.458651648);
        (small.fdr_loops, small.mhc_neck) = (Some(1), Some(true));
        check(&small, 640, 20.562506752);
        // Each refinement loop runs the same layers again.
        small.fdr_loops = Some(2);
        check(&small, 640, 20.666263552);
    }

    #[test]
    fn a_pretrained_backbone_counts_with_its_linear_layers_and_attention() {
        // 12 blocks on 40 × 40 patches of 384 channels: 67.95 in linear layers and 17.69 in attention, which four blocks
        // run over the whole image and eight in 16 windows. 4.50 for the adapter, 2.81 for the neck and the head.
        check(&v2(|c| c.vit_backbone = Some("dinov2_s".into())), 640, 92.950052864);
        // 32 × 32 patches do not fill the windows of 10 × 10. They are padded.
        check(&v2(|c| c.vit_backbone = Some("dinov2_s".into())), 512, 56.571957248);
        let reg4 = |rich: bool| {
            v2(|c| (c.vit_backbone, c.sta_rich) = (Some("dinov2_s_reg4".into()), rich.then_some(true)))
        };
        check(&reg4(false), 640, 93.359095808);
        check(&reg4(true), 640, 95.236087808);
        // 69.66 in the blocks, 3.81 between and beside them, 2.81 for the neck and the head.
        check(&v2(|c| c.convnext_backbone = Some("convnext_t".into())), 640, 76.290289664);
    }

    #[test]
    fn query_refinement_counts_each_layer_and_each_new_look() {
        let refine = |layers: u32, iter: bool| {
            v2(|c| {
                (c.sparse_refine_k, c.sparse_refine_layers, c.sparse_refine_iter) =
                    (Some(300), Some(layers), iter.then_some(true));
            })
        };
        check(&refine(0, false), 640, 5.474789888);
        check(&refine(3, false), 640, 5.663372288);
        check(&refine(3, true), 640, 5.702002688);
    }

    #[test]
    fn a_one_to_one_head_does_not_count_twice() {
        for mut config in [ModelConfig::new("n", 80).unwrap(), v2(|c| c.fdr_loops = Some(1))] {
            let one_to_many = forward_gflops(&config, 640).unwrap();
            config.head = "o2o".into();
            check(&config, 640, one_to_many);
        }
    }

    #[test]
    fn a_config_that_no_model_has_is_an_error() {
        let mut unknown = ModelConfig::new("n", 80).unwrap();
        unknown.scale = "q".into();
        for config in [
            unknown,
            ModelConfig::new("n", usize::MAX).unwrap(),
            v2(|c| c.num_classes = usize::MAX),
            v2(|c| c.in_channels = usize::MAX),
        ] {
            assert!(forward_gflops(&config, 640).is_err(), "{config:?}");
        }
        // Any image size gives a number, even one that no model takes.
        for imgsz in [0, 1, 33, u32::MAX] {
            for vit in [None, Some("dinov2_s".to_string())] {
                let refined = v2(|c| (c.vit_backbone, c.sparse_refine_k) = (vit, Some(300)));
                assert!(forward_gflops(&refined, imgsz).unwrap().is_finite(), "{imgsz}");
            }
            let attention = v2(|c| (c.area_attn, c.aifi_layers) = (Some(true), Some(1)));
            assert!(forward_gflops(&attention, imgsz).unwrap().is_finite(), "{imgsz}");
        }
    }
}
