//! Cross-entropy with label smoothing.

use folo_core::{DType, Tensor};

use crate::error::Result;

/// The mean cross-entropy of `logits` `[B, nc]` against one class id per image.
///
/// `label_smoothing` in `[0, 1)` moves that share of the target from the true class to all classes evenly:
/// `-(1 - ε) · log p[label] - ε / nc · Σ log p`. This is the definition of PyTorch's `CrossEntropyLoss`.
pub fn classification_loss(logits: &Tensor, labels: &[u32], label_smoothing: f32) -> Result<Tensor> {
    let (b, nc) = logits.dims2()?;
    config_error_if!(b == 0 || labels.len() != b, "{} labels for a batch of {b} images", labels.len());
    config_error_if!(
        !(0.0..1.0).contains(&label_smoothing),
        "label_smoothing must be in [0, 1), got {label_smoothing}"
    );
    if let Some(bad) = labels.iter().find(|&&l| l as usize >= nc) {
        return Err(crate::Error::Dataset(format!("class id {bad} is out of range for {nc} classes")));
    }
    // The target distribution over the batch, negated and divided by its size.
    let scale = -1.0 / b as f32;
    let mut target = vec![scale * label_smoothing / nc as f32; b * nc];
    for (row, &label) in target.chunks_exact_mut(nc).zip(labels) {
        row[label as usize] += scale * (1.0 - label_smoothing);
    }
    let target = Tensor::from_vec(target, [b, nc])?.to_device(logits.device())?;
    let logits = if logits.dtype() == DType::F32 { logits.clone() } else { logits.to_dtype(DType::F32)? };
    Ok(logits.log_softmax(1)?.mul(&target)?.sum_all()?)
}
