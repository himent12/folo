//! Scale-invariant 8-channel DFL localization summary (`fdr_summary`) with AVX2+FMA CPU and GPU fast paths.

use folo_core::{DType, Tensor, is_grad_enabled};
use folo_nn::{Error, Result};

#[allow(clippy::too_many_arguments)]
fn fdr_summary_side_scalar(
    src_side: &[f32],
    reg_max: usize,
    hw: usize,
    start: usize,
    end: usize,
    inv_rm1: f32,
    inv_log_r: f32,
    dst_dist: &mut [f32],
    dst_ent: &mut [f32],
) {
    for p in start..end {
        let mut m = f32::NEG_INFINITY;
        let mut has_nan = false;
        for k in 0..reg_max {
            let v = src_side[k * hw + p];
            if v.is_nan() {
                has_nan = true;
            }
            if v > m {
                m = v;
            }
        }
        if has_nan || !m.is_finite() {
            dst_dist[p] = f32::NAN;
            dst_ent[p] = f32::NAN;
            continue;
        }
        let mut z = 0.0f32;
        let mut dist = 0.0f32;
        let mut su = 0.0f32;
        for k in 0..reg_max {
            let u = src_side[k * hw + p] - m;
            let e = u.exp();
            z += e;
            dist += e * k as f32;
            if e > 0.0 {
                su += e * u;
            }
        }
        dst_dist[p] = (dist / z) * inv_rm1;
        dst_ent[p] = (z.ln() - su / z).max(0.0) * inv_log_r;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fdr_summary_side_avx2(
    src_side: &[f32],
    reg_max: usize,
    hw: usize,
    inv_rm1: f32,
    inv_log_r: f32,
    dst_dist: &mut [f32],
    dst_ent: &mut [f32],
) -> usize {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let pos_inf = _mm256_set1_ps(f32::INFINITY);
    let sign_mask = _mm256_set1_ps(-0.0);
    let exp_lo = _mm256_set1_ps(-87.336_54);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_359_4);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);
    let c2 = _mm256_set1_ps(0.5);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c6 = _mm256_set1_ps(1.0 / 720.0);
    let c127 = _mm256_set1_epi32(127);

    let sp = src_side.as_ptr();
    let mut p = 0usize;
    while p + 8 <= hw {
        let mut m = neg_inf;
        let mut any_nan = zero;
        for k in 0..reg_max {
            let v = unsafe { _mm256_loadu_ps(sp.add(k * hw + p)) };
            any_nan = _mm256_or_ps(any_nan, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
            m = _mm256_max_ps(m, v);
        }
        let abs_m = _mm256_andnot_ps(sign_mask, m);
        let finite_m = _mm256_cmp_ps::<_CMP_LT_OQ>(abs_m, pos_inf);
        if _mm256_movemask_ps(any_nan) != 0 || _mm256_movemask_ps(finite_m) != 0xFF {
            fdr_summary_side_scalar(src_side, reg_max, hw, p, p + 8, inv_rm1, inv_log_r, dst_dist, dst_ent);
            p += 8;
            continue;
        }
        let mut z = zero;
        let mut dist = zero;
        let mut su = zero;
        for k in 0..reg_max {
            let v = unsafe { _mm256_loadu_ps(sp.add(k * hw + p)) };
            let u = _mm256_sub_ps(v, m);
            let active = _mm256_cmp_ps::<_CMP_GT_OQ>(u, exp_lo);
            let uc = _mm256_max_ps(u, exp_lo);
            let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
                uc, log2e,
            ));
            let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, uc));
            let mut poly = _mm256_fmadd_ps(c6, r, c5);
            poly = _mm256_fmadd_ps(poly, r, c4);
            poly = _mm256_fmadd_ps(poly, r, c3);
            poly = _mm256_fmadd_ps(poly, r, c2);
            poly = _mm256_fmadd_ps(poly, r, one);
            poly = _mm256_fmadd_ps(poly, r, one);
            let ni = _mm256_cvtps_epi32(n);
            let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(ni, c127)));
            let e = _mm256_and_ps(active, _mm256_mul_ps(poly, pow2n));
            z = _mm256_add_ps(z, e);
            if k > 0 {
                dist = _mm256_fmadd_ps(e, _mm256_set1_ps(k as f32), dist);
            }
            let eu = _mm256_and_ps(active, _mm256_mul_ps(e, uc));
            su = _mm256_add_ps(su, eu);
        }
        let mut za = [0.0f32; 8];
        let mut da = [0.0f32; 8];
        let mut sua = [0.0f32; 8];
        unsafe {
            _mm256_storeu_ps(za.as_mut_ptr(), z);
            _mm256_storeu_ps(da.as_mut_ptr(), dist);
            _mm256_storeu_ps(sua.as_mut_ptr(), su);
        }
        for lane in 0..8 {
            let zv = za[lane];
            dst_dist[p + lane] = (da[lane] / zv) * inv_rm1;
            dst_ent[p + lane] = (zv.ln() - sua[lane] / zv).max(0.0) * inv_log_r;
        }
        p += 8;
    }
    p
}

fn fdr_summary_cpu(box_logits: &Tensor, reg_max: usize) -> Result<Tensor> {
    let l_f32 = if box_logits.dtype() == DType::F32 {
        box_logits.clone()
    } else {
        box_logits.to_dtype(DType::F32)?
    };
    let (b, _, h, w) = l_f32.dims4()?;
    let hw = h * w;
    if b == 0 || hw == 0 {
        return Ok(Tensor::zeros([b, 8, h, w]));
    }
    let inv_rm1 = 1.0f32 / (reg_max - 1) as f32;
    let inv_log_r = 1.0f32 / (reg_max as f32).ln();
    let mut out = folo_core::cpu::take_buffer(b * 8 * hw);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    l_f32.with_f32_slice(|src| {
        for bi in 0..b {
            let out_b = &mut out[bi * 8 * hw..(bi + 1) * 8 * hw];
            let (dist_all, ent_all) = out_b.split_at_mut(4 * hw);
            for side in 0..4 {
                let s0 = (bi * 4 + side) * reg_max * hw;
                let src_side = &src[s0..s0 + reg_max * hw];
                let dst_dist = &mut dist_all[side * hw..(side + 1) * hw];
                let dst_ent = &mut ent_all[side * hw..(side + 1) * hw];
                #[cfg(target_arch = "x86_64")]
                let done = if use_avx2 && hw >= 8 {
                    // SAFETY: AVX2+FMA detected above and slices cover `reg_max * hw` / `hw`.
                    unsafe {
                        fdr_summary_side_avx2(src_side, reg_max, hw, inv_rm1, inv_log_r, dst_dist, dst_ent)
                    }
                } else {
                    0
                };
                #[cfg(not(target_arch = "x86_64"))]
                let done = 0usize;
                if done < hw {
                    fdr_summary_side_scalar(
                        src_side, reg_max, hw, done, hw, inv_rm1, inv_log_r, dst_dist, dst_ent,
                    );
                }
            }
        }
    })?;
    Ok(Tensor::from_vec(out, [b, 8, h, w])?)
}

pub(super) fn fdr_summary_ref(box_logits: &Tensor, reg_max: usize, bins_norm: &Tensor) -> Result<Tensor> {
    let (b, _, h, w) = box_logits.dims4()?;
    let l_f32 = if box_logits.dtype() == DType::F32 {
        box_logits.clone()
    } else {
        box_logits.to_dtype(DType::F32)?
    };
    let l5 = l_f32.reshape([b, 4, reg_max, h, w])?;
    let p = l5.softmax(2)?;
    let log_p = l5.log_softmax(2)?;
    let dist_norm = p.mul(bins_norm)?.sum(2, false)?;
    let inv_log_r = -1.0f32 / (reg_max as f32).ln();
    let zeros = Tensor::zeros_like(&p)?;
    let safe_log_p = p.gt_scalar(0.0)?.where_cond(&log_p, &zeros)?;
    let ent_norm = p.mul(&safe_log_p)?.sum(2, false)?.mul_scalar(inv_log_r)?;
    Ok(Tensor::cat(&[&dist_norm, &ent_norm], 1)?)
}

fn is_canonical_bins_norm(bins_norm: &Tensor, reg_max: usize) -> bool {
    if !bins_norm.device().is_cpu()
        || bins_norm.dtype() != DType::F32
        || bins_norm.dims() != [1, 1, reg_max, 1, 1]
    {
        return false;
    }
    let inv = 1.0f32 / (reg_max - 1) as f32;
    bins_norm
        .with_f32_slice(|bs| {
            bs.len() == reg_max
                && bs.iter().enumerate().all(|(r, &v)| v.to_bits() == (r as f32 * inv).to_bits())
        })
        .unwrap_or(false)
}

fn check_fdr_summary_input(box_logits: &Tensor, reg_max: usize) -> Result<()> {
    if reg_max < 2 {
        return Err(Error::Invalid(format!("fdr_summary: reg_max must be >= 2, got {reg_max}")));
    }
    let expected_c = reg_max
        .checked_mul(4)
        .ok_or_else(|| Error::Invalid(format!("fdr_summary: reg_max={reg_max} overflows 4*reg_max")))?;
    let (_, c, _, _) = box_logits.dims4().map_err(|_| {
        Error::Invalid(format!("fdr_summary: expected [B, 4*reg_max, H, W], got {:?}", box_logits.dims()))
    })?;
    if c != expected_c {
        return Err(Error::Invalid(format!(
            "fdr_summary: expected {expected_c} channels for reg_max={reg_max}, got {c}",
        )));
    }
    Ok(())
}

/// Internal canonical `fdr_summary` (`bins_norm[r] = r / (reg_max - 1)`), dispatching the
/// single-pass differentiable GPU (`folo_gpu::try_fdr_summary`, supporting both inference and training)
/// or inference-only CPU AVX2+FMA/scalar kernel directly into `out_dtype`.
pub(super) fn fdr_summary_canonical(
    box_logits: &Tensor,
    reg_max: usize,
    out_dtype: DType,
) -> Result<Option<Tensor>> {
    check_fdr_summary_input(box_logits, reg_max)?;
    if !box_logits.device().is_cpu() {
        return Ok(folo_gpu::try_fdr_summary(box_logits, reg_max, out_dtype)?);
    }
    if !is_grad_enabled() && out_dtype == DType::F32 {
        return Ok(Some(fdr_summary_cpu(box_logits, reg_max)?));
    }
    Ok(None)
}

/// Extract the 8-channel scale-invariant localization summary `[B, 8, H, W]` (`F32`) from DFL box logits
/// `box_logits [B, 4·reg_max, H, W]`:
/// - channels `0..4`: normalized expected edge distance `E[r] / (reg_max - 1) ∈ [0, 1]` per side,
/// - channels `4..8`: normalized Shannon entropy `H(P) / ln(reg_max) ∈ [0, 1]` per side.
///
/// Honors arbitrary caller-supplied `bins_norm`; dispatches the single-pass fused CPU path only when
/// `!is_grad_enabled()` and `bins_norm` is proven identical to canonical `[0..reg_max] / (reg_max - 1)`.
pub fn fdr_summary(box_logits: &Tensor, reg_max: usize, bins_norm: &Tensor) -> Result<Tensor> {
    check_fdr_summary_input(box_logits, reg_max)?;
    if !is_grad_enabled() && box_logits.device().is_cpu() && is_canonical_bins_norm(bins_norm, reg_max) {
        return fdr_summary_cpu(box_logits, reg_max);
    }
    fdr_summary_ref(box_logits, reg_max, bins_norm)
}

#[cfg(test)]
mod gpu_train_tests {
    use super::*;
    use crate::model::blocks::Init;
    use crate::model::v2::fdr::LoopedFdrHead;
    use folo_core::rng::Rng;
    use folo_core::{Device, with_autocast};
    use folo_nn::{Forward, Module, init};

    /// Unfused reference matching `LoopedFdrHead::refine_level_with_cls_feat` (uses `fdr_summary_ref`
    /// and `FdrStepFilm::apply_ref`, bypassing the fused GPU kernels).
    fn refine_level_unfused(
        fdr: &LoopedFdrHead,
        feat_box: &Tensor,
        feat_cls: &Tensor,
        mut box_logits: Tensor,
        mut cls_logits: Tensor,
        mut iou_logits: Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let cls_ctx = fdr.project_cls_ctx(Some(feat_cls))?;
        let bins = fdr.bins_on(box_logits.device())?;
        let feat_dt = feat_box.dtype();
        for k in 0..fdr.loops {
            let s_f32 = fdr_summary_ref(&box_logits, fdr.reg_max, &bins)?;
            let summary = if s_f32.dtype() == feat_dt { s_f32 } else { s_f32.to_dtype(feat_dt)? };
            let inp = Tensor::cat(&[feat_box, &summary], 1)?;
            let pre = fdr.in_proj.forward(&inp)?;
            let h = match &cls_ctx {
                Some(cc) => {
                    let cc = if cc.dtype() == pre.dtype() { cc.clone() } else { cc.to_dtype(pre.dtype())? };
                    pre.add(&cc)?.silu()?
                }
                None => pre.silu()?,
            };
            let h = fdr.dw_conv.forward(&h)?;
            let h = fdr.steps.items()[k].apply_ref(&h)?;
            let add_d = |base: &Tensor, delta: Tensor| -> Result<Tensor> {
                let d = if delta.dtype() == base.dtype() { delta } else { delta.to_dtype(base.dtype())? };
                Ok(base.add(&d)?)
            };
            box_logits = add_d(&box_logits, fdr.box_delta.forward(&h)?)?;
            cls_logits = add_d(&cls_logits, fdr.cls_delta.forward(&h)?)?;
            iou_logits = add_d(&iou_logits, fdr.iou_delta.as_ref().unwrap().forward(&h)?)?;
        }
        Ok((box_logits, cls_logits, iou_logits))
    }

    fn to_cpu_f32(t: &Tensor) -> Vec<f32> {
        let t32 = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() };
        let c = if t32.device().is_cpu() { t32 } else { t32.to_device(Device::Cpu).unwrap() };
        c.to_vec::<f32>().unwrap()
    }

    #[test]
    fn looped_fdr_gpu_training_fwd_bwd_parity_f32_and_amp() {
        let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return;
        }
        if ctx.caps().max_storage_buffers < 6 {
            return;
        }
        let Ok(dev) = folo_gpu::init() else { return };
        let has_f16 = ctx.caps().shader_f16;

        let modes: Vec<(&str, bool, f32, f32)> = if has_f16 {
            vec![("F32", false, 3e-4, 5e-4), ("F16-AMP", true, 2e-2, 5e-2)]
        } else {
            vec![("F32", false, 3e-4, 5e-4)]
        };

        for (tag, amp, fwd_tol, bwd_tol) in modes {
            let mut rng = Rng::seed(3377);
            let mut fdr =
                LoopedFdrHead::new_with_cls_ctx(16, 12, 16, 5, 2, true, true, &mut Init::new(&mut rng))
                    .unwrap();
            for t in [
                &fdr.cls_proj.as_ref().unwrap().weight,
                &fdr.box_delta.weight,
                fdr.box_delta.bias.as_ref().unwrap(),
                &fdr.cls_delta.weight,
                fdr.cls_delta.bias.as_ref().unwrap(),
                &fdr.iou_delta.as_ref().unwrap().weight,
                fdr.iou_delta.as_ref().unwrap().bias.as_ref().unwrap(),
            ] {
                init::copy_(t, &Tensor::rand_uniform(t.shape().clone(), -0.2, 0.2, &mut rng)).unwrap();
            }
            for s in fdr.steps.items() {
                init::copy_(&s.step_gamma, &Tensor::rand_uniform([16], -0.6, 0.6, &mut rng)).unwrap();
                init::copy_(&s.bias, &Tensor::rand_uniform([16], -0.25, 0.25, &mut rng)).unwrap();
            }
            fdr.to_device(dev).unwrap();

            let (b, h, w) = (2usize, 6usize, 8usize);
            let mk = |shape: &[usize], dt: DType, rng: &mut Rng| {
                let t = Tensor::rand_uniform(shape, -1.0, 1.0, rng).to_device(dev).unwrap();
                let t = if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t };
                t.detach().requires_grad_()
            };
            let act_dt = if amp { DType::F16 } else { DType::F32 };
            let feat_u = mk(&[b, 16, h, w], act_dt, &mut rng);
            let fcls_u = mk(&[b, 12, h, w], act_dt, &mut rng);
            let bx_u = mk(&[b, 64, h, w], act_dt, &mut rng);
            let cx_u = mk(&[b, 5, h, w], act_dt, &mut rng);
            let ix_u = mk(&[b, 1, h, w], act_dt, &mut rng);

            let feat_f = feat_u.detach().requires_grad_();
            let fcls_f = fcls_u.detach().requires_grad_();
            let bx_f = bx_u.detach().requires_grad_();
            let cx_f = cx_u.detach().requires_grad_();
            let ix_f = ix_u.detach().requires_grad_();

            let wb = Tensor::randn([b, 64, h, w], 0.0, 0.3, &mut rng).to_device(dev).unwrap();
            let wc = Tensor::randn([b, 5, h, w], 0.0, 0.3, &mut rng).to_device(dev).unwrap();
            let wi = Tensor::randn([b, 1, h, w], 0.0, 0.3, &mut rng).to_device(dev).unwrap();
            let (wb, wc, wi) = if amp {
                (
                    wb.to_dtype(DType::F16).unwrap(),
                    wc.to_dtype(DType::F16).unwrap(),
                    wi.to_dtype(DType::F16).unwrap(),
                )
            } else {
                (wb, wc, wi)
            };

            let eval_loss = |bx: &Tensor, cx: &Tensor, ix: &Tensor| {
                bx.mul(&wb)
                    .unwrap()
                    .mean_all()
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .add(&cx.mul(&wc).unwrap().mean_all().unwrap().to_dtype(DType::F32).unwrap())
                    .unwrap()
                    .add(&ix.mul(&wi).unwrap().mean_all().unwrap().to_dtype(DType::F32).unwrap())
                    .unwrap()
            };

            let ((bx_ref, cx_ref, ix_ref), g_ref) = with_autocast(amp, || {
                let (bx, cx, ix) =
                    refine_level_unfused(&fdr, &feat_u, &fcls_u, bx_u.clone(), cx_u.clone(), ix_u.clone())
                        .unwrap();
                let g = eval_loss(&bx, &cx, &ix).backward().unwrap();
                ((bx, cx, ix), g)
            });

            let ((bx_fus, cx_fus, ix_fus), g_fus) = with_autocast(amp, || {
                let (bx, cx, ix, aux) = fdr
                    .refine_level_with_cls_feat(
                        &feat_f,
                        Some(&fcls_f),
                        bx_f.clone(),
                        cx_f.clone(),
                        Some(ix_f.clone()),
                        true,
                    )
                    .unwrap();
                assert_eq!(aux.len(), 2);
                let ix = ix.unwrap();
                let g = eval_loss(&bx, &cx, &ix).backward().unwrap();
                ((bx, cx, ix), g)
            });

            let check = |name: &str, got: &Tensor, want: &Tensor, tol: f32| {
                let (gv, wv) = (to_cpu_f32(got), to_cpu_f32(want));
                assert_eq!(gv.len(), wv.len(), "{tag} {name} len");
                for (i, (&a, &b)) in gv.iter().zip(&wv).enumerate() {
                    let diff = (a - b).abs();
                    assert!(
                        a.is_finite() && b.is_finite() && diff <= tol + tol * b.abs(),
                        "{tag} {name}[{i}]: got {a} want {b} diff {diff} (tol={tol})"
                    );
                }
            };

            check("box_out", &bx_fus, &bx_ref, fwd_tol);
            check("cls_out", &cx_fus, &cx_ref, fwd_tol);
            check("iou_out", &ix_fus, &ix_ref, fwd_tol);
            check("d_feat_box", g_fus.get(&feat_f).unwrap(), g_ref.get(&feat_u).unwrap(), bwd_tol);
            check("d_feat_cls", g_fus.get(&fcls_f).unwrap(), g_ref.get(&fcls_u).unwrap(), bwd_tol);
            check("d_box_in", g_fus.get(&bx_f).unwrap(), g_ref.get(&bx_u).unwrap(), bwd_tol);
            check("d_cls_in", g_fus.get(&cx_f).unwrap(), g_ref.get(&cx_u).unwrap(), bwd_tol);
            check("d_iou_in", g_fus.get(&ix_f).unwrap(), g_ref.get(&ix_u).unwrap(), bwd_tol);

            for (name, p) in fdr.named_parameters() {
                let gf = g_fus.get(&p).unwrap_or_else(|| panic!("{tag}: missing fused grad for {name}"));
                let gr = g_ref.get(&p).unwrap_or_else(|| panic!("{tag}: missing ref grad for {name}"));
                check(&format!("param.{name}"), gf, gr, bwd_tol);
            }
        }
        assert!(
            ctx.kernels_without_registry().is_empty(),
            "unregistered kernels: {:?}",
            ctx.kernels_without_registry()
        );
    }
}
