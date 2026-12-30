//! Packed SwiGLU `[.., 2 * H] -> [.., H]`: `silu(gate) * up`, and its gradient in one pass over each row.
//!
//! Every version computes [`silu`](super::elementwise::silu) and its derivative with the elementwise kernels'
//! bits, so the forward pass equals `Tensor::silu` followed by `mul`.

use super::elementwise::{SendPtr, silu, silu_bwd_slice, silu_slice};
use super::{CHUNK, PAR_MIN, alloc_uninit, run_par, run_par_chunks};

/// Rows of `width` floats per parallel task.
fn rows_per_task(width: usize) -> usize {
    CHUNK.div_ceil(width)
}

/// `y = silu(gate) * up` over contiguous rows of `2 * h`.
pub(super) fn forward(x: &[f32], h: usize) -> Vec<f32> {
    let mut y = alloc_uninit(x.len() / 2);
    if y.is_empty() {
        return y;
    }
    let rows = rows_per_task(h);
    run_par_chunks(&mut y, rows * h, x.len() >= PAR_MIN, |task, y| {
        for (y, x) in y.chunks_exact_mut(h).zip(x[task * rows * 2 * h..].chunks_exact(2 * h)) {
            let (gate, up) = x.split_at(h);
            y.copy_from_slice(gate);
            gate_product(y, up);
        }
    });
    y
}

/// `gate = silu(gate) * up`.
pub(super) fn gate_product(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() {
        // SAFETY: AVX2 was detected.
        return unsafe { gate_product_avx2(gate, up) };
    }
    for (gate, &up) in gate.iter_mut().zip(up) {
        *gate = silu(*gate) * up;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn gate_product_avx2(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps};
    let ((gates, gate), (ups, up)) = (gate.as_chunks_mut::<8>(), up.as_chunks::<8>());
    for (gate, up) in gates.iter_mut().zip(ups) {
        // SAFETY: each block has eight elements.
        unsafe {
            let s = super::elementwise::silu_op8(_mm256_loadu_ps(gate.as_ptr()));
            _mm256_storeu_ps(gate.as_mut_ptr(), _mm256_mul_ps(s, _mm256_loadu_ps(up.as_ptr())));
        }
    }
    for (gate, &up) in gate.iter_mut().zip(up) {
        *gate = silu(*gate) * up;
    }
}

/// Packed gradient of [`forward`] for the output gradient `g`: `g * up * silu'(gate)`, then `g * silu(gate)`.
pub(super) fn backward(x: &[f32], g: &[f32], h: usize) -> Vec<f32> {
    assert_eq!(x.len(), 2 * g.len());
    let mut dx = alloc_uninit(x.len());
    if dx.is_empty() {
        return dx;
    }
    let (rows, tasks) = (rows_per_task(2 * h), x.len().div_ceil(rows_per_task(2 * h) * 2 * h));
    let out = SendPtr(dx.as_mut_ptr());
    run_par(tasks, x.len() >= PAR_MIN, |task| {
        for row in task * rows..((task + 1) * rows).min(g.len() / h) {
            let (gate, up) = x[row * 2 * h..][..2 * h].split_at(h);
            // SAFETY: `row < x.len() / (2 * h)`, and each row belongs to one task.
            let (dgate, dup) =
                unsafe { std::slice::from_raw_parts_mut(out.ptr().add(row * 2 * h), 2 * h) }.split_at_mut(h);
            backward_row([gate, up, &g[row * h..][..h]], dgate, dup);
        }
    });
    dx
}

fn backward_row(inputs: [&[f32]; 3], dgate: &mut [f32], dup: &mut [f32]) {
    assert!(inputs.iter().all(|x| x.len() == dgate.len()) && dup.len() == dgate.len());
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() {
        // SAFETY: AVX2 was detected.
        return unsafe { backward_row_avx2(inputs, dgate, dup) };
    }
    backward_row_portable(inputs, dgate, dup);
}

fn backward_row_portable([gate, up, g]: [&[f32]; 3], dgate: &mut [f32], dup: &mut [f32]) {
    dup.iter_mut().zip(g.iter().zip(up)).for_each(|(dup, (&g, &up))| *dup = g * up);
    silu_bwd_slice(gate, dup, dgate);
    silu_slice(gate, dup);
    dup.iter_mut().zip(g).for_each(|(dup, &g)| *dup *= g);
}

/// The value and the derivative share one exponential here.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn backward_row_avx2(inputs: [&[f32]; 3], dgate: &mut [f32], dup: &mut [f32]) {
    use super::elementwise::{silu_backward, silu_deriv8, silu_op8};
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps};
    let full = dgate.len() & !7;
    for i in (0..full).step_by(8) {
        // SAFETY: `i + 8 <= full`, and all five slices are equally long, checked by the caller.
        unsafe {
            let [gate, up, g] = inputs.map(|x| _mm256_loadu_ps(x.as_ptr().add(i)));
            let d = _mm256_mul_ps(_mm256_mul_ps(g, up), silu_deriv8(gate));
            _mm256_storeu_ps(dgate.as_mut_ptr().add(i), d);
            _mm256_storeu_ps(dup.as_mut_ptr().add(i), _mm256_mul_ps(silu_op8(gate), g));
        }
    }
    let [gate, up, g] = inputs;
    for i in full..dgate.len() {
        dgate[i] = silu_backward(gate[i], g[i] * up[i]);
        dup[i] = silu(gate[i]) * g[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::elementwise::silu_backward;
    use crate::cpu::test_support::{assert_same_slice, rand_f32, to_f32, with_threads};
    use crate::{Result, Tensor, rng::Rng};

    #[test]
    fn rows_have_the_bits_of_the_elementwise_kernels() {
        let mut rng = Rng::seed(61);
        let special = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 1e-40, -1e-40, f32::MAX, -90.0];
        for h in [1, 7, 8, 9, 31, 680] {
            for poisoned in [false, true] {
                let mut x = rand_f32(&mut rng, 2 * h * 3, -9.0, 9.0);
                if poisoned {
                    x.iter_mut().step_by(3).zip(special.iter().cycle()).for_each(|(x, &s)| *x = s);
                }
                let g = rand_f32(&mut rng, h * 3, -2.0, 2.0);
                let (y, dx) = (forward(&x, h), backward(&x, &g, h));
                for (((x, g), y), dx) in
                    x.chunks(2 * h).zip(g.chunks(h)).zip(y.chunks(h)).zip(dx.chunks(2 * h))
                {
                    let (gate, up) = x.split_at(h);
                    let want: Vec<f32> = gate.iter().zip(up).map(|(&x, &u)| silu(x) * u).collect();
                    assert_same_slice(y, &want, "forward");
                    let (mut dgate, mut dup) = (vec![0.0; h], vec![0.0; h]);
                    backward_row_portable([gate, up, g], &mut dgate, &mut dup);
                    assert_same_slice(&dx[..h], &dgate, "dgate");
                    assert_same_slice(&dx[h..], &dup, "dup");
                    let want: Vec<f32> = (0..h).map(|i| silu_backward(gate[i], g[i] * up[i])).collect();
                    assert_same_slice(&dgate, &want, "portable dgate");
                }
            }
        }
    }

    #[test]
    fn matches_the_ordinary_graph_at_every_thread_count() -> Result<()> {
        let mut rng = Rng::seed(62);
        // Above the parallel threshold, from a transposed and thus strided input.
        let x = Tensor::randn([2 * 340, 3, 25], 0.0, 1.5, &mut rng);
        let g = Tensor::randn([25, 3, 340], 0.0, 1.0, &mut rng);
        let run = |fused: bool| -> Result<[Vec<f32>; 2]> {
            let leaf = x.detach().requires_grad_();
            let rows = leaf.transpose(0, 2)?;
            let y = if fused {
                rows.swiglu_split()?
            } else {
                rows.narrow(2, 0, 340)?.silu()?.mul(&rows.narrow(2, 340, 340)?)?
            };
            Ok([to_f32(&y), to_f32(y.backward_with(&g)?.get(&leaf).unwrap())])
        };
        let (want, got) = (run(false)?, with_threads(1, || run(true))?);
        assert_same_slice(&got[0], &want[0], "forward");
        assert!(got[1].iter().zip(&want[1]).all(|(a, b)| (a - b).abs() <= 1e-6 * (1.0 + b.abs())));
        for threads in [3, 8] {
            let more = with_threads(threads, || run(true))?;
            (0..2).for_each(|i| assert_same_slice(&more[i], &got[i], "threads"));
        }
        Ok(())
    }
}
