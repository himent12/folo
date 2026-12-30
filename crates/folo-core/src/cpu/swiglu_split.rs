//! Packed SwiGLU `[.., 2 * H] -> [.., H]` on CPU `F32`: `silu(gate) * up`, and its gradient in one pass over each
//! row.
//!
//! Every version computes [`silu`](super::elementwise::silu) and its derivative with the elementwise kernels'
//! bits, so the results equal those of `Tensor::silu` and `mul`. No storage lock is held across a Rayon call.

use super::elementwise::{SendPtr, silu, silu_bwd_slice, silu_slice};
use super::snapshot::run_reading;
use super::{CHUNK, PAR_MIN, alloc_uninit};
use crate::{Result, Tensor};

const OP: &str = "swiglu_split";

/// `f(inputs, row)` for every row of the `[.., 2 * h]` `inputs[0]`, in tasks of about [`CHUNK`] floats.
fn for_rows<const N: usize>(
    inputs: [&Tensor; N],
    h: usize,
    f: impl Fn([&[f32]; N], usize) + Sync,
) -> Result<()> {
    let len = inputs[0].numel();
    let (rows, per_task) = (len / (2 * h), CHUNK.div_ceil(2 * h));
    run_reading(inputs, OP, (rows.div_ceil(per_task), 1, len >= PAR_MIN), 0, |inputs, _, task| {
        (task * per_task..((task + 1) * per_task).min(rows)).for_each(|row| f(inputs, row));
    })
}

/// `silu(gate) * up` for a CPU `F32` tensor of even last dimension.
pub(crate) fn forward(x: &Tensor) -> Result<Tensor> {
    let last = x.rank() - 1;
    let h = x.dims()[last] / 2;
    let mut y = alloc_uninit(x.numel() / 2);
    if !y.is_empty() {
        let out = SendPtr(y.as_mut_ptr());
        for_rows([x], h, |[x], row| {
            let (gate, up) = x[row * 2 * h..][..2 * h].split_at(h);
            // SAFETY: `y` holds `h` floats per row of `x` and outlives the tasks. Each row belongs to one task.
            let y = unsafe { std::slice::from_raw_parts_mut(out.ptr().add(row * h), h) };
            y.copy_from_slice(gate);
            gate_product(y, up);
        })?;
    }
    Tensor::from_vec(y, x.shape().with_dim(last, h))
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

/// Packed gradient of [`forward`] for the CPU `F32` output gradient `g`: `g * up * silu'(gate)`, then
/// `g * silu(gate)`.
pub(crate) fn backward(x: &Tensor, g: &Tensor) -> Result<Tensor> {
    assert_eq!(x.numel(), 2 * g.numel());
    let h = x.dims()[x.rank() - 1] / 2;
    let mut dx = alloc_uninit(x.numel());
    if !dx.is_empty() {
        let out = SendPtr(dx.as_mut_ptr());
        for_rows([x, g], h, |[x, g], row| {
            let (gate, up) = x[row * 2 * h..][..2 * h].split_at(h);
            // SAFETY: `dx` is as long as `x` and outlives the tasks. Each row belongs to one task.
            let dx = unsafe { std::slice::from_raw_parts_mut(out.ptr().add(row * 2 * h), 2 * h) };
            let (dgate, dup) = dx.split_at_mut(h);
            backward_row([gate, up, &g[row * h..][..h]], dgate, dup);
        })?;
    }
    Tensor::from_vec(dx, x.shape().clone())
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
    use crate::cpu::test_support::{
        assert_same_slice, hash_data, rand_f32, to_f32, while_writing, with_queued_writer, with_threads,
    };
    use crate::rng::Rng;

    #[test]
    fn rows_have_the_bits_of_the_elementwise_kernels() -> Result<()> {
        let mut rng = Rng::seed(61);
        let special = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 1e-40, -1e-40, f32::MAX, -90.0];
        for h in [1, 7, 8, 9, 31, 680] {
            for poisoned in [false, true] {
                let mut x = rand_f32(&mut rng, 2 * h * 3, -9.0, 9.0);
                if poisoned {
                    x.iter_mut().step_by(3).zip(special.iter().cycle()).for_each(|(x, &s)| *x = s);
                }
                let g = rand_f32(&mut rng, h * 3, -2.0, 2.0);
                let tensor = |x: &[f32], last: usize| Tensor::from_slice(x, [3, last]);
                let packed = tensor(&x, 2 * h)?;
                let (y, dx) = (to_f32(&forward(&packed)?), to_f32(&backward(&packed, &tensor(&g, h)?)?));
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
        Ok(())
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
        assert_same_slice(&got[1], &want[1], "backward");
        for threads in [3, 8] {
            let more = with_threads(threads, || run(true))?;
            (0..2).for_each(|i| assert_same_slice(&more[i], &got[i], "threads"));
        }
        Ok(())
    }

    /// Contiguous and strided operands, big enough to run in parallel.
    fn operands(h: usize, strided: bool) -> [Tensor; 2] {
        let rows = 2 * PAR_MIN / h;
        [(2 * h, 5), (h, 6)].map(|(width, seed)| {
            let x = |dims: [usize; 2]| Tensor::from_vec(hash_data(rows * width, seed), dims).unwrap();
            if strided { x([width, rows]).transpose(0, 1).unwrap() } else { x([rows, width]) }
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_queued_writer_does_not_deadlock() -> Result<()> {
        for strided in [false, true] {
            let [x, g] = operands(96, strided);
            let nines = |x: &Tensor| Tensor::full(x.dims(), 9.0);
            // Either version may be read, but only one of them.
            let want = [&x.contiguous()?, &nines(&x)].map(|x| to_f32(&forward(x).unwrap()));
            let (reader, writer) = (x.detach(), x.detach());
            let y = with_queued_writer(
                move || crate::with_no_grad(|| to_f32(&reader.swiglu_split().unwrap())),
                move || writer.fill_assign(9.0).unwrap(),
            );
            assert!(want.contains(&y), "forward, strided={strided}");

            let [leaf, _] = operands(96, strided);
            let leaf = leaf.detach().requires_grad_();
            let want = [&g.contiguous()?, &nines(&g)].map(|g| to_f32(&backward(&leaf.detach(), g).unwrap()));
            let (y, writer) = (leaf.swiglu_split()?, g.clone());
            let dx = with_queued_writer(
                move || to_f32(y.backward_with(&g).unwrap().get(&leaf).unwrap()),
                move || writer.fill_assign(9.0).unwrap(),
            );
            assert!(want.contains(&dx), "backward, strided={strided}");
        }
        Ok(())
    }

    #[test]
    fn concurrent_writers_never_mix_two_versions_of_an_input() -> Result<()> {
        for strided in [false, true] {
            let ([x, g], [a, _], [b, _]) =
                (operands(96, strided), operands(96, strided), operands(96, strided));
            // The operands share their storage layout, so a write can go through a contiguous view of it.
            let flat = |x: &Tensor| if strided { x.transpose(0, 1).unwrap() } else { x.clone() };
            flat(&b).update_f32(|b| b.iter_mut().for_each(|b| *b += 1.0))?;
            let run = |x: &Tensor| Ok::<_, crate::Error>([to_f32(&forward(x)?), to_f32(&backward(x, &g)?)]);
            let want = [run(&a)?, run(&b)?];
            while_writing(&flat(&x), [&flat(&b), &flat(&a)], || {
                with_threads(4, || {
                    (0..40).try_for_each(|_| {
                        let got = run(&x)?;
                        assert!((0..2).all(|i| want.iter().any(|want| want[i] == got[i])), "torn read");
                        Ok(())
                    })
                })
            })?;
        }
        Ok(())
    }
}
