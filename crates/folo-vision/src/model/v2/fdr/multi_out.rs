//! One backward for an operation with several differentiable outputs, plus the convolution gradients such
//! operations need. [`Tensor::custom_op`] records one output, so the outputs of a fused operation hang off a
//! shared host scalar: each output's backward stores its gradient and sends that scalar a bit, and the scalar's
//! backward, which the engine runs once all of them have finished, sees every gradient that arrived.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

use folo_core::backend::{Conv2dParams, backend};
use folo_core::{DType, Error, Result, Shape, Tensor};

/// Stride 1, no padding: every `1×1` convolution here.
pub(in crate::model::v2) const CONV1X1: Conv2dParams =
    Conv2dParams { stride: [1, 1], padding: [0, 0], dilation: [1, 1], groups: 1 };

/// Gradients of the outputs reached so far by the backward pass running on each thread.
type Arrived<const N: usize> = Arc<Mutex<HashMap<ThreadId, [Option<Tensor>; N]>>>;

/// Records `outputs` as the results of one operation on `inputs`. `backward` receives the gradient of each
/// output that contributed (`None` for the others), dense and in that output's dtype, and returns one gradient per
/// input. `saved` lists the tensors `backward` reads that callers could modify in place.
pub(in crate::model::v2) fn multi_output<const N: usize>(
    name: &'static str,
    inputs: &[&Tensor],
    saved: &[&Tensor],
    outputs: [Tensor; N],
    backward: impl Fn([Option<Tensor>; N]) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
) -> Result<[Tensor; N]> {
    const { assert!(N <= 24, "each output needs its own bit of an f32") };
    let arrived: Arrived<N> = Arc::default();
    let cells = arrived.clone();
    let hub = Tensor::custom_op_only_saved(name, inputs, saved, Tensor::zeros([1]), move |bits| {
        let bits = bits.to_vec::<f32>()?[0] as u32;
        let mut gs = lock(&cells).remove(&std::thread::current().id()).unwrap_or([const { None }; N]);
        // A pass that failed part-way may have left gradients behind; only this pass's bits count.
        for (i, g) in gs.iter_mut().enumerate() {
            if bits & (1 << i) == 0 {
                *g = None;
            }
        }
        backward(gs)
    })?;
    if !hub.requires_grad() {
        return Ok(outputs);
    }
    let mut out = outputs;
    for (i, y) in out.iter_mut().enumerate() {
        let (cells, dt) = (arrived.clone(), y.dtype());
        *y = Tensor::custom_op_no_saved(name, &[&hub], y.detach(), move |g| {
            // Only a root gradient can differ in dtype. The backend's convolution gradients take the bytes they
            // are given, so convert it here.
            let g = match g.dtype() {
                got if got == dt => g.contiguous()?,
                DType::F32 | DType::F16 => g.to_dtype(dt)?.contiguous()?,
                dtype => return Err(Error::UnsupportedDType { op: name, dtype }),
            };
            lock(&cells).entry(std::thread::current().id()).or_insert([const { None }; N])[i] = Some(g);
            Ok(vec![Some(Tensor::full([1], (1u32 << i) as f32))])
        })?;
    }
    Ok(out)
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Gradient of a `shape` weight in `conv2d(x, w)` for output gradient `g`, stored as `F32`.
pub(in crate::model::v2) fn conv_weight_grad(
    x: &Tensor,
    g: &Tensor,
    shape: impl Into<Shape>,
    p: &Conv2dParams,
) -> Result<Tensor> {
    let (shape, be) = (shape.into(), backend(g.device())?);
    let s = Tensor::with_views(&[x, g], |v| be.conv2d_backward_weight_as(v[0], v[1], &shape, p, DType::F32))?;
    Tensor::from_storage(s, shape)
}

/// Input gradient of `conv2d(x, w)` for output gradient `g`; `w` and `g` share a dtype.
pub(in crate::model::v2) fn conv_input_grad(
    g: &Tensor,
    w: &Tensor,
    x: &Tensor,
    p: &Conv2dParams,
) -> Result<Tensor> {
    let (shape, be) = (x.shape().clone(), backend(g.device())?);
    let s = Tensor::with_views(&[g, w], |v| be.conv2d_backward_input(v[0], v[1], &shape, p))?;
    Tensor::from_storage(s, shape)
}

/// Gradient of a per-channel bias: `g` summed over batch and space, as `F32`.
pub(in crate::model::v2) fn bias_grad(g: &Tensor) -> Result<Tensor> {
    g.reduce_sum_as([0, 2, 3], false, DType::F32)
}

/// Sum of two optional gradients.
pub(in crate::model::v2) fn add_opt(a: Option<Tensor>, b: Option<Tensor>) -> Result<Option<Tensor>> {
    match (a, b) {
        (Some(a), Some(b)) => a.add(&b).map(Some),
        (a, b) => Ok(a.or(b)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(a·b, a + b)` as one operation.
    fn mul_and_add(a: &Tensor, b: &Tensor) -> [Tensor; 2] {
        let (x, y) = (a.detach(), b.detach());
        let outs = [x.mul(&y).unwrap(), x.add(&y).unwrap()];
        multi_output("mul_and_add", &[a, b], &[a, b], outs, move |[gm, ga]| {
            let part = |t: &Tensor| add_opt(gm.as_ref().map(|g| g.mul(t)).transpose()?, ga.clone());
            Ok(vec![part(&y)?, part(&x)?])
        })
        .unwrap()
    }

    fn leaf(v: &[f32]) -> Tensor {
        Tensor::from_slice(v, [v.len()]).unwrap().requires_grad_()
    }

    fn vals(t: Option<&Tensor>) -> Vec<f32> {
        t.expect("gradient").to_vec().unwrap()
    }

    #[test]
    fn every_subset_of_outputs_gets_its_own_gradient() {
        let (a, b) = (leaf(&[2.0, 3.0]), leaf(&[5.0, 7.0]));
        let [m, s] = mul_and_add(&a, &b);
        let sum = |t: &Tensor| t.sum_all().unwrap();
        // Repeated passes over one graph, over different outputs, never see each other's gradients.
        for _ in 0..2 {
            let g = sum(&m).backward().unwrap();
            assert_eq!((vals(g.get(&a)), vals(g.get(&b))), (vec![5.0, 7.0], vec![2.0, 3.0]));
            let g = sum(&s).backward().unwrap();
            assert_eq!((vals(g.get(&a)), vals(g.get(&b))), (vec![1.0; 2], vec![1.0; 2]));
            let both = sum(&m).add(&sum(&s.mul_scalar(10.0).unwrap())).unwrap();
            let g = both.backward().unwrap();
            assert_eq!((vals(g.get(&a)), vals(g.get(&b))), (vec![15.0, 17.0], vec![12.0, 13.0]));
        }
        // An output used twice accumulates before it reports.
        let g = sum(&m.add(&m).unwrap()).backward_consuming().unwrap();
        assert_eq!(vals(g.get(&a)), vec![10.0, 14.0]);
        assert!(sum(&s).backward().is_err(), "the shared operation was consumed");
    }

    #[test]
    fn concurrent_passes_and_a_failed_pass_stay_separate() {
        let (a, b) = (leaf(&[2.0]), leaf(&[5.0]));
        let [m, s] = mul_and_add(&a, &b);
        // This pass reaches `m` and then fails before it reaches the shared operation.
        let bad = Tensor::custom_op_no_saved("bad", &[&s], s.detach(), |_| {
            Err(folo_core::Error::Autograd("injected".into()))
        })
        .unwrap();
        for order in [bad.add(&m), m.add(&bad)] {
            assert!(order.unwrap().sum_all().unwrap().backward().is_err());
        }
        assert_eq!(vals(s.sum_all().unwrap().backward().unwrap().get(&a)), vec![1.0]);
        std::thread::scope(|sc| {
            for i in 0..8 {
                let (m, s, a) = (&m, &s, &a);
                sc.spawn(move || {
                    for _ in 0..200 {
                        let (t, want) = if i % 2 == 0 { (m, 5.0) } else { (s, 1.0) };
                        assert_eq!(vals(t.sum_all().unwrap().backward().unwrap().get(a)), vec![want]);
                    }
                });
            }
        });
    }

    #[test]
    fn untracked_and_modified_inputs() {
        let (a, b) = (Tensor::ones([2]), Tensor::ones([2]));
        assert!(mul_and_add(&a, &b).iter().all(|t| !t.requires_grad()));
        let a = a.requires_grad_();
        let [m, _] = mul_and_add(&a, &b);
        folo_core::with_no_grad(|| b.copy_from(&Tensor::zeros([2]))).unwrap();
        let err = m.sum_all().unwrap().backward().unwrap_err();
        assert!(matches!(err, folo_core::Error::ModifiedInPlace { .. }), "{err}");
    }
}
