//! Quantised forward graph for FOLO v2-Iso (`FoloV2Model`), mirroring [`FoloV2Model::forward_features`]
//! with zero-copy `FoloBlock` parts, C4 `SPD(2×2)` on `P2`, `HyperContext` at `P5`, and relocated `FullPadGate`
//! applied strictly on `f32` head inputs (`P3_head`, `P4_head`) after `neck.down3`/`neck.down4` taps.

use folo_core::Tensor;
use folo_nn::Result;

use crate::model::v2::{FoloBlock, FoloV2Model, HyperContext};

use super::{Exec, NameBuf, csp_with_cv2, run_conv, sppf};

fn folo_block_with_cv2<E: Exec, R>(
    e: &mut E,
    nb: &mut NameBuf,
    b: &FoloBlock,
    xs: &[&E::A],
    run_cv2: impl FnOnce(&mut E, &str, &[&E::A]) -> Result<R>,
) -> Result<R> {
    if !b.deep.is_empty() {
        return csp_with_cv2(e, nb, (&b.cv1, &b.cv2), b.deep.items(), xs, run_cv2);
    }
    let cv2_f32 = nb.wants_f32_field(e, "cv2", &b.cv2);
    let first_rep_f32 =
        b.reps.items().first().is_none_or(|first| nb.with_rep(0, |nb| e.wants_f32_rep(nb.as_str(), first)));

    let y = nb.run_conv_field(e, "cv1", &b.cv1, xs, None, cv2_f32 && first_rep_f32)?;
    if !cv2_f32 {
        e.ensure_u8(&y)?;
    }

    let m = b.reps.len();
    let mid_idx = (m >= 3).then(|| m / 2 - 1);
    let first = e.narrow(&y, b.c_mid, b.c_mid)?;
    let (mut cur, mut mid_tap): (Option<E::A>, Option<E::A>) = (None, None);

    for (j, rep) in b.reps.iter().enumerate() {
        let next_f32 = if j + 1 < m {
            nb.with_rep(j + 1, |nb| e.wants_f32_rep(nb.as_str(), &b.reps.items()[j + 1]))
                && (mid_idx != Some(j) || cv2_f32)
        } else {
            cv2_f32
        };
        let src = cur.as_ref().or(mid_tap.as_ref()).unwrap_or(&first);
        let next = nb.with_rep(j, |nb| e.rep_conv(nb.as_str(), rep, src, next_f32))?;
        if mid_idx == Some(j) {
            (mid_tap, cur) = (Some(next), None);
        } else {
            cur = Some(next);
        }
    }
    drop(first);
    let last = cur.expect("FoloBlock has m >= 1 and mid_idx < m - 1");
    nb.with_field("cv2", |nb| match &mid_tap {
        Some(mid) => run_cv2(e, nb.as_str(), &[&y, mid, &last]),
        None => run_cv2(e, nb.as_str(), &[&y, &last]),
    })
}

fn folo_block<E: Exec>(
    e: &mut E,
    nb: &mut NameBuf,
    b: &FoloBlock,
    xs: &[&E::A],
    out_f32: bool,
) -> Result<E::A> {
    folo_block_with_cv2(e, nb, b, xs, |e, name, parts| run_conv(e, name, &b.cv2, parts, None, out_f32))
}

fn folo_block_f32<E: Exec>(e: &mut E, nb: &mut NameBuf, b: &FoloBlock, xs: &[&E::A]) -> Result<Tensor> {
    folo_block_with_cv2(e, nb, b, xs, |e, name, parts| e.conv_out_f32(name, &b.cv2, parts))
}

fn hyper_context<E: Exec>(
    e: &mut E,
    nb: &mut NameBuf,
    h_ctx: &HyperContext,
    x: &E::A,
    out_f32: bool,
) -> Result<(E::A, Tensor)> {
    let res_dims = e.dims(x);
    let av = nb.with_field("av_proj", |nb| e.conv_f32(nb.as_str(), &h_ctx.av_proj, x))?;
    let out_proj_f32 = nb.wants_f32_field(e, "out_proj", &h_ctx.out_proj);
    let (pin, g_scene) = nb.with_field("out_proj.in", |nb| {
        e.hyper_attend_and_scene_q(h_ctx, &av, res_dims, nb.as_str(), out_proj_f32)
    })?;
    let out = nb.run_conv_field(e, "out_proj", &h_ctx.out_proj, &[&pin], Some(x), out_f32)?;
    Ok((out, g_scene))
}

/// Backbone and SPD-PAN neck of `model` (`FoloV2Model`) on `x` (`[B, in_channels, H, W]`, `f32`, already
/// checked) through `e`: the head's three `f32` inputs `[P3_head, P4_head, out5]`.
pub fn features_v2<E: Exec>(model: &FoloV2Model, e: &mut E, x: &Tensor) -> Result<[Tensor; 3]> {
    let bb = model.backbone.as_cnn().ok_or_else(|| {
        folo_nn::Error::Invalid("CPU int8 quantization is not supported for ViT backbones".into())
    })?;
    let hyper = bb.hyper.as_ref().ok_or_else(|| {
        folo_nn::Error::Invalid("CPU int8 quantization does not support `psa_p5` yet".into())
    })?;
    let nk = &model.neck;
    let mut nb = NameBuf::new();

    let down = |e: &mut E, name, conv, inp: &E::A, next_f32| run_conv(e, name, conv, &[inp], None, next_f32);
    let stage = |e: &mut E, nb: &mut NameBuf, name, blk, xs: &[&E::A], next_f32| {
        nb.set(name);
        folo_block(e, nb, blk, xs, next_f32)
    };
    let head_out =
        |e: &mut E, act: &E::A, pad: &Option<crate::model::v2::FullPadGate>, g_scene: &Tensor| match pad {
            Some(gate) => e.dequantize_fullpad_gate(act, gate, g_scene),
            None => e.dequantize(act),
        };

    let mut y = e.stem_v2("backbone.stem.conv", &bb.stem, x)?;
    let down2_out_f32 = match &bb.stage2 {
        crate::model::v2::Stage2V2::Folo(fb) => e.wants_f32("backbone.stage2.cv1", &fb.cv1),
        crate::model::v2::Stage2V2::RepList(list) => match list.items().first() {
            Some(first) => e.wants_f32_rep("backbone.stage2.rep0", first),
            None => e.wants_f32("backbone.down3", &bb.down3) && e.wants_f32("neck.p2_proj", &nk.p2_proj),
        },
    };
    y = down(e, "backbone.down2", &bb.down2, &y, down2_out_f32)?;

    let down3_f32 = e.wants_f32("backbone.down3", &bb.down3);
    let p2_proj_f32 = e.wants_f32("neck.p2_proj", &nk.p2_proj);
    nb.set("backbone.stage2");
    let p2 = match &bb.stage2 {
        crate::model::v2::Stage2V2::Folo(fb) => folo_block(e, &mut nb, fb, &[&y], down3_f32 && p2_proj_f32)?,
        crate::model::v2::Stage2V2::RepList(list) => {
            for (j, rep) in list.iter().enumerate() {
                let next_f32 = if j + 1 < list.len() {
                    nb.with_rep(j + 1, |nb| e.wants_f32_rep(nb.as_str(), &list.items()[j + 1]))
                } else {
                    down3_f32 && p2_proj_f32
                };
                y = nb.with_rep(j, |nb| e.rep_conv(nb.as_str(), rep, &y, next_f32))?;
            }
            y
        }
    };

    y = down(e, "backbone.down3", &bb.down3, &p2, e.wants_f32("backbone.stage3.cv1", &bb.stage3.cv1))?;
    let p3_f32 = e.wants_f32("backbone.down4", &bb.down4) && e.wants_f32("neck.out3.cv1", &nk.out3.cv1);
    let p3 = stage(e, &mut nb, "backbone.stage3", &bb.stage3, &[&y], p3_f32)?;
    y = down(e, "backbone.down4", &bb.down4, &p3, e.wants_f32("backbone.stage4.cv1", &bb.stage4.cv1))?;
    let p4_f32 = e.wants_f32("backbone.down5", &bb.down5) && e.wants_f32("neck.td4.cv1", &nk.td4.cv1);
    let mut p4 = stage(e, &mut nb, "backbone.stage4", &bb.stage4, &[&y], p4_f32 || bb.area_attn.is_some())?;
    if let Some(aa) = &bb.area_attn {
        p4 = e.area_attn_f32(aa, &p4, "backbone.area_attn")?;
    }
    y = down(e, "backbone.down5", &bb.down5, &p4, e.wants_f32("backbone.stage5.cv1", &bb.stage5.cv1))?;
    y = stage(
        e,
        &mut nb,
        "backbone.stage5",
        &bb.stage5,
        &[&y],
        e.wants_f32("backbone.sppf.cv1", &bb.sppf.cv1),
    )?;

    let hyper_in_f32 = e.wants_f32("backbone.hyper.av_proj", &hyper.av_proj)
        && e.wants_f32("backbone.hyper.out_proj", &hyper.out_proj);
    nb.set("backbone.sppf");
    y = sppf(e, &mut nb, &bb.sppf, &y, hyper_in_f32)?;

    let (td4_f32, out5_f32) =
        (e.wants_f32("neck.td4.cv1", &nk.td4.cv1), e.wants_f32("neck.out5.cv1", &nk.out5.cv1));
    nb.set("backbone.hyper");
    let (mut p5, g_scene) =
        hyper_context(e, &mut nb, hyper, &y, (td4_f32 && out5_f32) || !bb.aifi.is_empty())?;
    drop(y);
    if !bb.aifi.is_empty() {
        p5 = e.aifi_f32(bb.aifi.items(), &p5, "backbone.aifi")?;
    }

    let up11 = e.upsample2_for(&p5, td4_f32)?;
    let (out3_f32, out4_f32) =
        (e.wants_f32("neck.out3.cv1", &nk.out3.cv1), e.wants_f32("neck.out4.cv1", &nk.out4.cv1));
    let td4 = stage(e, &mut nb, "neck.td4", &nk.td4, &[&up11, &p4], out3_f32 && out4_f32)?;
    drop((up11, p4));

    let up14 = e.upsample2_for(&td4, out3_f32)?;
    let [p2_tl, p2_tr, p2_bl, p2_br] = e.space_to_depth2_parts(&p2, p2_proj_f32)?;
    drop(p2);
    let p2_spd = run_conv(e, "neck.p2_proj", &nk.p2_proj, &[&p2_tl, &p2_tr, &p2_bl, &p2_br], None, out3_f32)?;
    drop((p2_tl, p2_tr, p2_bl, p2_br));

    let mut out3_raw = Some(stage(
        e,
        &mut nb,
        "neck.out3",
        &nk.out3,
        &[&up14, &p3, &p2_spd],
        e.wants_f32("neck.down3", &nk.down3),
    )?);
    drop((up14, p3, p2_spd));
    let nd3 = down(e, "neck.down3", &nk.down3, out3_raw.as_ref().expect("out3_raw"), out4_f32)?;
    let p3_early = if nk.mhc_mix.is_none() {
        let raw = out3_raw.take().expect("out3_raw");
        let p3 = head_out(e, &raw, &nk.pad_p3, &g_scene)?;
        drop(raw);
        Some(p3)
    } else {
        None
    };

    let mut out4_raw =
        Some(stage(e, &mut nb, "neck.out4", &nk.out4, &[&nd3, &td4], e.wants_f32("neck.down4", &nk.down4))?);
    drop((nd3, td4));
    let nd4 = down(e, "neck.down4", &nk.down4, out4_raw.as_ref().expect("out4_raw"), out5_f32)?;
    let p4_early = if nk.mhc_mix.is_none() {
        let raw = out4_raw.take().expect("out4_raw");
        let p4 = head_out(e, &raw, &nk.pad_p4, &g_scene)?;
        drop(raw);
        Some(p4)
    } else {
        None
    };

    nb.set("neck.out5");
    let out5 = folo_block_f32(e, &mut nb, &nk.out5, &[&nd4, &p5])?;
    drop((nd4, p5));
    match &nk.mhc_mix {
        Some(mix) => e.finalize_v2_head_inputs(
            out3_raw.as_ref().expect("out3_raw"),
            out4_raw.as_ref().expect("out4_raw"),
            out5,
            nk.pad_p3.as_ref(),
            nk.pad_p4.as_ref(),
            mix,
            &g_scene,
        ),
        None => Ok([p3_early.expect("p3"), p4_early.expect("p4"), out5]),
    }
}
