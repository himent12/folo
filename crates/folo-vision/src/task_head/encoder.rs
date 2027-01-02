//! The backbone and neck of a detector without its head, and with the stride-4 features that v2 backbones have. Semantic
//! segmentation and depth decode them.

use folo_core::Tensor;
use folo_nn::{Forward, Result};

use crate::model::v2::blocks::space_to_depth_2x2;
use crate::model::v2::{FoloV2Model, ScalingV2, V2Backbone};
use crate::model::{Detector, FoloModel};

crate::short_fns!(
    pub(crate) fn levels(det: &Detector) -> Vec<(usize, u32)> => { let p2 = det.as_v2().map(|m| (ScalingV2::of(m.config()).ch(128), 4)); p2.into_iter().chain(det.neck_channels().into_iter().zip(det.strides())).collect() } => "Channels and strides of [`pyramid`]'s feature maps.";
    pub(crate) fn pyramid(det: &Detector, x: &Tensor) -> Result<Vec<Tensor>> => match det { Detector::V1(m) => pyramid_v1(m, x), Detector::V2(m) => pyramid_v2(m, x), } => "The feature maps of `[B, 3, H, W]` images, finest first: the backbone's P2 of a v2 detector, then the P3, P4 and\nP5 that the neck passes to the detection head.";
);

fn pyramid_v1(m: &FoloModel, x: &Tensor) -> Result<Vec<Tensor>> {
    let (b, n) = (&m.backbone, &m.neck);
    let y = b.stage2.forward(&b.down2.forward(&b.stem.forward(x)?)?)?;
    let p3 = b.stage3.forward(&b.down3.forward(&y)?)?;
    let p4 = b.stage4.forward(&b.down4.forward(&p3)?)?;
    let y = b.stage5.forward(&b.down5.forward(&p4)?)?;
    let p5 = b.psa.forward(&b.sppf.forward(&y)?)?;

    let td4 = n.td4.forward_cat(&[&p5.upsample_nearest2d(2)?, &p4])?;
    let out3 = n.out3.forward_cat(&[&td4.upsample_nearest2d(2)?, &p3])?;
    let out4 = n.out4.forward_cat(&[&n.down3.forward(&out3)?, &td4])?;
    let out5 = n.out5.forward_cat(&[&n.down4.forward(&out4)?, &p5])?;
    Ok(vec![out3, out4, out5])
}

fn pyramid_v2(m: &FoloV2Model, x: &Tensor) -> Result<Vec<Tensor>> {
    let n = &m.neck;
    let (p2, p3, p4, p5, scene) = match &m.backbone {
        V2Backbone::Cnn(b) => {
            let p2 = b.stage2.forward(&b.down2.forward(&b.stem.forward(x)?)?)?;
            let p3 = b.stage3.forward(&b.down3.forward(&p2)?)?;
            let mut p4 = b.stage4.forward(&b.down4.forward(&p3)?)?;
            if let Some(attention) = &b.area_attn {
                p4 = attention.forward(&p4)?;
            }
            let y = b.sppf.forward(&b.stage5.forward(&b.down5.forward(&p4)?)?)?;
            let (mut p5, scene) = b.hyper.forward_with_scene(&y)?;
            for block in b.aifi.items() {
                p5 = block.forward(&p5)?;
            }
            (p2, p3, p4, p5, scene)
        }
        V2Backbone::Vit(vit) => vit.forward_pyramid(x)?,
        V2Backbone::ConvNeXt(cnx) => cnx.forward_pyramid(x)?,
    };

    let td4 = n.td4.forward_cat(&[&p5.upsample_nearest2d(2)?, &p4])?;
    let detail = n.p2_proj.forward(&space_to_depth_2x2(&p2)?)?;
    let out3 = n.out3.forward_cat(&[&td4.upsample_nearest2d(2)?, &p3, &detail])?;
    let out4 = n.out4.forward_cat(&[&n.down3.forward(&out3)?, &td4])?;
    let out5 = n.out5.forward_cat(&[&n.down4.forward(&out4)?, &p5])?;
    let (out3, out4, out5) = match &n.mhc_mix {
        Some(mix) => {
            let gates = [n.pad_p3.as_ref(), n.pad_p4.as_ref()];
            let [out3, out4, out5] = mix.forward_with_fullpad([out3, out4, out5], gates, &scene)?;
            (out3, out4, out5)
        }
        None => {
            let out3 = n.pad_p3.as_ref().map_or(Ok(out3.clone()), |g| g.forward(&out3, &scene))?;
            let out4 = n.pad_p4.as_ref().map_or(Ok(out4.clone()), |g| g.forward(&out4, &scene))?;
            (out3, out4, out5)
        }
    };
    Ok(vec![p2, out3, out4, out5])
}
