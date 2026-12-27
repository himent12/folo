//! Sparse FDR projection for one level of candidate-first CPU prediction.

/// The scalar accumulation order shared by the box and IoU projections.
#[inline]
pub(super) fn dot(w: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&wv, &xv) in w.iter().zip(x) {
        acc = wv.mul_add(xv, acc);
    }
    acc
}

/// Keep the transpose inside the existing weight borrow (including alias snapshots).
/// It cannot survive a weight update, and levels with no survivors never build it.
pub(super) struct BoxDelta<'a> {
    weight: &'a [f32],
    bias: Option<&'a [f32]>,
    #[cfg(target_arch = "x86_64")]
    packed: Vec<[f32; 64]>,
}

impl<'a> BoxDelta<'a> {
    pub(super) fn new(weight: &'a [f32], bias: Option<&'a [f32]>) -> Self {
        Self {
            weight,
            bias,
            #[cfg(target_arch = "x86_64")]
            packed: Vec::new(),
        }
    }

    /// Refine one site's NCHW logits. Add the bias to the base before adding the dot product.
    pub(super) fn apply(&mut self, hidden: &[f32], base: &[f32], hw: usize, site: usize, out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if out.len() == 64 && !hidden.is_empty() && crate::model::attn_simd::has_avx2_fma() {
            let n = hidden.len();
            if self.packed.len() != n {
                self.packed = vec![[0.0; 64]; n];
                for (oc, row) in self.weight[..64 * n].chunks_exact(n).enumerate() {
                    for (column, &w) in self.packed.iter_mut().zip(row) {
                        column[oc] = w;
                    }
                }
            }
            // SAFETY: AVX2 and FMA were detected above. The kernel uses checked slices.
            let sums = unsafe { project_avx2(&self.packed, hidden) };
            let mut has_nan = false;
            for (oc, (v, sum)) in out.iter_mut().zip(sums).enumerate() {
                *v = base[oc * hw + site] + self.bias.map_or(0.0, |b| b[oc]) + sum;
                has_nan |= v.is_nan();
            }
            // Multiple NaNs in either the dot or the residual can propagate different payloads.
            // Replay the site with the original scalar arithmetic in that case.
            if !has_nan {
                return;
            }
        }
        scalar(self.weight, self.bias, hidden, base, hw, site, out);
    }
}

// Share one scalar loop between ordinary fallback and NaN replay. Inlining separate
// copies can change which NaN payload is propagated when multiple operands are NaN.
#[inline(never)]
fn scalar(
    weight: &[f32],
    bias: Option<&[f32]>,
    hidden: &[f32],
    base: &[f32],
    hw: usize,
    site: usize,
    out: &mut [f32],
) {
    let n = hidden.len();
    for oc in 0..out.len() {
        let row = &weight[oc * n..(oc + 1) * n];
        let bv = bias.map_or(0.0, |b| b[oc]);
        out[oc] = base[oc * hw + site] + bv + dot(row, hidden);
    }
}

/// For 16 bins per side, vectorize the 64 independent outputs in eight AVX registers.
/// Each lane sees every input in order, even when only one candidate survives.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn project_avx2(packed: &[[f32; 64]], hidden: &[f32]) -> [f32; 64] {
    let mut sums = [0.0f32; 64];
    for (column, &x) in packed.iter().zip(hidden) {
        for oc in 0..64 {
            sums[oc] = column[oc].mul_add(x, sums[oc]);
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;

    use super::{BoxDelta, scalar};

    #[test]
    fn sparse_box_delta_matches_ordered_fma_at_each_site() {
        let mut rng = Rng::seed(1979);
        let mut values = |n| (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect::<Vec<_>>();
        let hw = 17;
        for (inputs, bins) in [(32, 16), (48, 16), (64, 16), (80, 16), (7, 16), (32, 3), (17, 19)] {
            let outputs = 4 * bins;
            let weight = values(outputs * inputs);
            let bias = values(outputs);
            let base = values(outputs * hw);
            for bias in [None, Some(bias.as_slice())] {
                let mut delta = BoxDelta::new(&weight, bias);
                let mut got = vec![f32::NAN; outputs];
                for site in [hw - 1, 0, 5] {
                    let hidden = values(inputs);
                    delta.apply(&hidden, &base, hw, site, &mut got);
                    for (oc, &logit) in got.iter().enumerate() {
                        let mut sum = 0.0;
                        for c in 0..inputs {
                            sum = weight[oc * inputs + c].mul_add(hidden[c], sum);
                        }
                        let want = base[oc * hw + site] + bias.map_or(0.0, |b| b[oc]) + sum;
                        assert_eq!(logit.to_bits(), want.to_bits(), "{inputs} inputs, {bins} bins, oc={oc}");
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_box_delta_preserves_cancellation_and_nonfinite_lanes() {
        let mut weight = [0.0; 64 * 3];
        let mut base = [0.0; 64];
        let mut bias = [0.0; 64];
        // At ±2^25 even a unit step towards zero rounds back to the same value.
        let large = 33_554_432.0;
        weight[..3].copy_from_slice(&[large, 1.0, -large]);
        base[1] = large;
        bias[1] = -large;
        weight[3] = 1.0;
        weight[6] = f32::INFINITY;
        weight[9] = f32::NEG_INFINITY;
        bias[5] = f32::NEG_INFINITY;
        weight[63 * 3] = f32::from_bits(1);
        let mut out = [0.0; 64];
        let mut delta = BoxDelta::new(&weight, Some(&bias));
        delta.apply(&[1.0; 3], &base, 1, 0, &mut out);
        assert_eq!(&out[..4], &[0.0, 1.0, f32::INFINITY, f32::NEG_INFINITY]);
        assert_eq!(out[63].to_bits(), 1);
        base[4] = f32::NAN;
        base[5] = f32::INFINITY;
        delta.apply(&[0.0; 3], &base, 1, 0, &mut out);
        assert!(out[2..6].iter().all(|v| v.is_nan()));
        assert_eq!(out[63].to_bits(), 0);

        // Compare with the local scalar implementation without assuming a particular NaN payload.
        base[5] = f32::from_bits(0x7fc0_0001);
        let hidden = [1.0, f32::from_bits(0x7fc0_0002), 1.0];
        let mut want = [0.0; 64];
        scalar(&weight, Some(&bias), &hidden, &base, 1, 0, &mut want);
        delta.apply(&hidden, &base, 1, 0, &mut out);
        assert_eq!(out.map(f32::to_bits), want.map(f32::to_bits));
    }
}
