//! Location supervision on the finest detection grid for objects smaller than one cell.

use folo_core::{DType, Tensor, with_autocast};
use folo_vision::decode::AnchorLevel;
use folo_vision::loss::ImageTargets;
use folo_vision::model::v2::HeadOutputV2;

use super::det_loss::HeadDetLoss;
use super::loss_helpers::match_dtype;
use crate::error::{Result, ensure_omni};

/// Add only to the current image loss, preserving the fused loss's non-finite sentinel.
pub(super) fn add(
    loss: &mut HeadDetLoss,
    head: &HeadOutputV2,
    targets: &[ImageTargets],
    weight: f32,
) -> Result<()> {
    if weight > 0. && loss.known_finite {
        with_autocast(false, || -> Result<()> {
            if let Some(extra) = location_loss(&head.cls_raw, &head.anchors.levels[0], targets)? {
                loss.tensor = loss.tensor.add(&extra.mul_scalar(weight)?)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

// Condition on a class being present in one image. A large instance of the same
// class makes the location ambiguous, so omit the whole row in that case.
fn location_loss(logits: &Tensor, grid: &AnchorLevel, targets: &[ImageTargets]) -> Result<Option<Tensor>> {
    let (batch, classes, anchors) = logits.dims3()?;
    let (h, w, stride) = (grid.height, grid.width, grid.stride as f32);
    let cells = h * w;
    let mut rows = vec![0usize; batch * classes];
    let mut present = 0;
    const SKIP: usize = usize::MAX;
    ensure_omni!(targets.len() == batch, "subcell target batch size mismatch");
    for (image, target) in targets.iter().enumerate() {
        for (&label, b) in target.labels.iter().zip(&target.boxes) {
            ensure_omni!((label as usize) < classes, "subcell class id out of bounds");
            let count = &mut rows[image * classes + label as usize];
            if *count == 0 {
                present += 1;
            }
            if !(b.width() > 0. && b.width() < stride && b.height() > 0. && b.height() < stride) {
                *count = SKIP;
            } else if *count != SKIP {
                *count += 1;
            }
        }
    }
    // Reuse the counts as indices into compact storage for eligible rows.
    let mut indices = Vec::new();
    let mut inverse_count = Vec::new();
    for (i, row) in rows.iter_mut().enumerate() {
        if *row == 0 || *row == SKIP {
            *row = SKIP;
        } else {
            inverse_count.push(1. / *row as f32);
            *row = indices.len();
            indices.push(i as u32);
        }
    }
    let n = indices.len();
    if n == 0 {
        return Ok(None);
    }

    let mut mass = vec![0.0f32; n * cells];
    for (image, target) in targets.iter().enumerate() {
        for (&label, b) in target.labels.iter().zip(&target.boxes) {
            let row = rows[image * classes + label as usize];
            if row == SKIP {
                continue;
            }
            // Bilinear weights around the box center on the half-cell anchor grid.
            let x = ((b.x1 + b.x2) / (2. * stride) - 0.5).clamp(0., (w - 1) as f32);
            let y = ((b.y1 + b.y2) / (2. * stride) - 0.5).clamp(0., (h - 1) as f32);
            let (i, j) = (x as usize, y as usize);
            let (u, v) = (x - i as f32, y - j as f32);
            for (col, dx) in [(i, 1. - u), ((i + 1).min(w - 1), u)] {
                for (line, dy) in [(j, 1. - v), ((j + 1).min(h - 1), v)] {
                    mass[row * cells + line * w + col] += dx * dy * inverse_count[row];
                }
            }
        }
    }
    let neg_entropy: Vec<f32> =
        mass.chunks_exact(cells).map(|q| q.iter().filter(|&&v| v > 0.).map(|v| v * v.ln()).sum()).collect();

    // Stop once the residual KL is within a factor of four in effective support.
    // Further sharpening can fight the box and confidence losses.
    let dev = logits.device();
    let ids = Tensor::from_vec(indices, [n])?.to_device(dev)?;
    let selected =
        logits.reshape([batch * classes, anchors])?.index_select(0, &ids)?.narrow(1, grid.start, cells)?;
    let log_p = match_dtype(&selected, DType::F32)?.log_softmax(1)?;
    let q = Tensor::from_vec(mass, [n, cells])?.to_device(dev)?;
    let entropy = Tensor::from_vec(neg_entropy, [n])?.to_device(dev)?;
    let weights = Tensor::from_vec(inverse_count, [n])?.to_device(dev)?;
    let kl = entropy.sub(&q.mul(&log_p)?.sum(1, false)?)?;
    let excess = kl.add_scalar(-4.0f32.ln())?.maximum_scalar(0.)?;
    Ok(Some(excess.mul(&weights)?.sum_all()?.mul_scalar(1. / present as f32)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_vision::boxes::Xyxy;

    #[test]
    fn four_neighbors_get_mass_and_mixed_sizes_disable_only_their_class() {
        let level = AnchorLevel { width: 8, height: 4, stride: 8, start: 0 };
        let small = Xyxy::new(6., 6., 10., 10.);
        let large = Xyxy::new(4., 3., 12., 5.);
        let targets =
            [ImageTargets { labels: vec![0, 1, 1], boxes: vec![small, small, large], weights: None }];
        let x = Tensor::zeros([1, 2, 32]);
        let loss = |x: &Tensor| location_loss(x, &level, &targets).unwrap().unwrap();
        // A target uniform on four cells against a uniform prediction on 32:
        // (ln(32/4) - ln(4)) / two present classes.
        assert!((loss(&x).item::<f32>().unwrap() - 0.5 * std::f32::consts::LN_2).abs() < 1e-5);
        grad_check_with(|xs| Ok(loss(&xs[0])), &[x], &GradCheck::default()).unwrap();
    }
}
