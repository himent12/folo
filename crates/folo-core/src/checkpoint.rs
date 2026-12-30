//! Activation (gradient) checkpointing: trade compute for memory by recomputing forward segments on backward.

use smallvec::SmallVec;

use crate::autocast::{autocast_dtype, with_autocast};
use crate::autograd::{InputGrads, backward_unshared, with_grad, with_no_grad};
use crate::{Error, Result, Tensor};

/// Run `f(inputs)` without retaining intermediate activations, recomputing `f` during backward to obtain
/// gradients for `inputs` and `params`.
///
/// # Replay & capture contract
/// - Every tensor in `params` must be a leaf (`p.is_leaf()`); non-leaf tensors should be passed in `inputs`
///   and read inside `f` through the supplied `&[Tensor]` slice (do not capture a clone of an `inputs` tensor
///   directly in `f`).
/// - Any `requires_grad` leaf captured directly by `f` must be listed in `params`, otherwise backward returns
///   [`Error::Autograd`] rather than silently dropping gradients.
/// - Every mutable tensor dependency read by `f` — including frozen (`requires_grad == false`) tensors or
///   buffers that may be mutated in place before backward — must also be passed in `inputs` or `params` so
///   storage-version checks catch in-place mutations (`Error::ModifiedInPlace`) before recomputation.
/// - `f` must be deterministic across the forward and backward recomputation passes (for example, any
///   stochastic op inside `f` should use an explicit seeded/counter RNG state rather than mutating shared RNG).
///
/// Nested checkpoints are supported: inner checkpoints run directly under `no_grad` during the outer forward
/// pass and record their own checkpoint nodes during outer backward recomputation.
pub fn checkpoint<F>(inputs: &[&Tensor], params: &[Tensor], f: F) -> Result<Tensor>
where
    F: Fn(&[Tensor]) -> Result<Tensor> + Send + Sync + 'static,
{
    for (i, p) in params.iter().enumerate() {
        if !p.is_leaf() {
            return Err(Error::Autograd(format!(
                "checkpoint: param {i} is not a leaf tensor (grad_fn = {:?}); pass non-leaf tensors in `inputs`",
                p.grad_fn_name()
            )));
        }
    }

    let mut all_inputs: SmallVec<[&Tensor; 8]> = SmallVec::with_capacity(inputs.len() + params.len());
    all_inputs.extend(inputs.iter().copied());
    all_inputs.extend(params.iter());

    if !Tensor::needs_track(&all_inputs) {
        let owned: Vec<Tensor> = inputs.iter().map(|t| (*t).clone()).collect();
        return f(&owned);
    }

    let saved_autocast = autocast_dtype().is_some();
    let detached_inputs: Vec<Tensor> = inputs.iter().map(|t| t.detach()).collect();
    let out = with_no_grad(|| f(&detached_inputs))?.detach();
    let (out_dtype, out_device) = (out.dtype(), out.device());

    let saved_inputs: Vec<(Tensor, bool)> = inputs.iter().map(|t| (t.detach(), t.requires_grad())).collect();
    let saved_params: Vec<Tensor> = params.to_vec();

    Ok(out.track_saved_cells("checkpoint", &all_inputs, SmallVec::new(), move |g| {
        let local_inputs: Vec<Tensor> = saved_inputs
            .iter()
            .map(|(t, req)| {
                let leaf = t.detach();
                if *req {
                    leaf.set_requires_grad(true);
                }
                leaf
            })
            .collect();

        let y = with_grad(|| with_autocast(saved_autocast, || f(&local_inputs)))?;
        if y.shape() != g.shape() {
            return Err(Error::ShapeMismatch {
                op: "checkpoint",
                lhs: y.shape().clone(),
                rhs: g.shape().clone(),
            });
        }
        if y.dtype() != out_dtype {
            return Err(Error::DTypeMismatch { op: "checkpoint", expected: out_dtype, got: y.dtype() });
        }
        if y.device() != out_device {
            return Err(Error::DeviceMismatch { op: "checkpoint", lhs: out_device, rhs: y.device() });
        }
        if !y.requires_grad() {
            return Ok(smallvec::smallvec![None; local_inputs.len() + saved_params.len()]);
        }

        // The replayed segment is walked once, so its activations are freed as the walk passes them. A graph `f`
        // captured from outside keeps its nodes: the outer walk may still reach them.
        let mut inner = backward_unshared(y, g.detach())?;
        let mut out_grads = InputGrads::with_capacity(local_inputs.len() + saved_params.len());
        for li in &local_inputs {
            out_grads.push(inner.remove(li));
        }
        for p in &saved_params {
            out_grads.push(inner.remove(p));
        }
        if !inner.is_empty() {
            return Err(Error::Autograd(format!(
                "checkpoint: closure captured {} unlisted requires_grad leaf tensor(s); pass all captured parameters in `params`",
                inner.len()
            )));
        }
        Ok(out_grads)
    }))
}
