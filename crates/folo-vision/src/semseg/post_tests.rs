use folo_core::rng::Rng;

use super::*;

/// The masks from the definition: every class at every pixel, with the same steps as `class_masks` in the same order, so
/// that the rounding is the same too.
fn every_class_at_every_pixel(logits: &[f32], [_, h, w]: [usize; 3], lb: &Letterbox) -> Vec<u8> {
    let place = |i: u32, axis: usize, n: usize| {
        let to_logits = n as f32 / lb.out[axis] as f32;
        let at =
            (((i as f32 + 0.5) * lb.ratio[axis] + lb.pad[axis]) * to_logits - 0.5).clamp(0.0, (n - 1) as f32);
        (at as usize, (at as usize + 1).min(n - 1), at - (at as usize) as f32)
    };
    let class = |(x, y): (u32, u32)| {
        let ((l, r, tx), (t, b, ty)) = (place(x, 0, w), place(y, 1, h));
        let mut best = (f32::NEG_INFINITY, 0);
        for (c, plane) in logits.chunks_exact(h * w).enumerate() {
            let down = |x: usize| plane[t * w + x] + (plane[b * w + x] - plane[t * w + x]) * ty;
            let v = down(l) + (down(r) - down(l)) * tx;
            if v > best.0 {
                best = (v, c);
            }
        }
        best.1 as u8
    };
    (0..lb.orig[1]).flat_map(|y| (0..lb.orig[0]).map(move |x| (x, y))).map(class).collect()
}

/// Logits that are hard for a shortcut, one kind per number.
fn logits(kind: usize, [nc, h, w]: [usize; 3], rng: &mut Rng) -> Vec<f32> {
    let plane = h * w;
    let large: Vec<f32> = (0..plane).map(|_| rng.below(2000) as f32 - 999.5).collect();
    let mut below = |n: usize| rng.below(n as u64) as usize;
    let value = |i: usize| {
        // Neighbors of `v` among the numbers, so that classes differ by less than the interpolation rounds.
        let mut near = |v: f32| f32::from_bits(v.to_bits() + below(5) as u32);
        match kind {
            0 => near(large[i % plane]),
            1 => near([1000.0, -1000.0, 1.0, -0.001][i % plane % 4]),
            2 => below(60_000) as f32 / 1e4 - 3.0,
            // Exact ties.
            3 => below(3) as f32,
            // One class per region, as from a trained model.
            4 if i / plane == i % w * 3 / w % nc => 8.0,
            4 => below(100) as f32 / 50.0,
            // Too small and too large for exact products and safe sums.
            5 => (below(7) as f32 - 3.0) * 1e-44,
            6 => (below(7) as f32 - 3.0) * 1e36,
            7 => (below(7) as f32 - 3.0) * 1e38,
            // Interpolating between them gives infinity and NaN.
            8 => [3e38, -3e38, 1.0, 2.0][below(4)],
            _ => [3e38, -3e38].get(below(300)).copied().unwrap_or(below(9) as f32),
        }
    };
    (0..nc * plane).map(value).collect()
}

#[test]
fn shortcuts_change_no_pixel() {
    let mut rng = Rng::seed(3);
    let dims = [[1, 3, 4], [2, 1, 1], [3, 5, 1], [5, 6, 9], [9, 1, 7], [80, 5, 6], [256, 3, 4]];
    // Enlarged, shrunk, single pixels and lines, and no pixel at all.
    let sizes = [[37, 22], [50, 5], [6, 29], [5, 3], [1, 1], [17, 1], [0, 4], [4, 0]];
    for kind in 0..10 {
        for dims in dims {
            for orig in sizes {
                let mut unit = || rng.below(1000) as f32 / 1000.0;
                let out = [dims[2] as u32 * 8, dims[1] as u32 * 8];
                // Images that fill the input, leave a border or reach beyond it.
                let ratio = [0, 1].map(|i| out[i] as f32 / orig[i].max(1) as f32 * (0.5 + unit()));
                let pad = [unit() * 20.0 - 10.0, unit() * 20.0 - 10.0];
                let lb = Letterbox { orig, ratio, pad, out, resized: out };
                let values = logits(kind, dims, &mut rng);
                let want = every_class_at_every_pixel(&values, dims, &lb);
                let tensor = Tensor::from_vec(values, [1, dims[0], dims[1], dims[2]]).unwrap();
                let found = class_masks(&tensor, &[lb]).unwrap();
                assert!(found[0].data() == want, "kind {kind}, logits {dims:?}, {lb:?}");
            }
        }
    }
}

#[test]
fn a_logit_that_is_not_finite_is_an_error() {
    let dims = [2, 3, 5, 6];
    let len = dims.iter().product();
    // More and fewer pixels than logits, and none at all. The first image is fine in every case but one.
    for orig in [[37, 22], [3, 2], [0, 4]] {
        let lb = Letterbox { orig, ratio: [1.0; 2], pad: [0.0; 2], out: [48, 40], resized: [48, 40] };
        let masks = |values| class_masks(&Tensor::from_vec(values, dims).unwrap(), &[lb; 2]);
        assert_eq!(masks(vec![1.0; len]).unwrap().len(), 2);
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in [0, len / 2, len - 1] {
                let mut values = vec![1.0; len];
                values[at] = value;
                let e = masks(values).unwrap_err();
                assert!(e.to_string().contains("not finite numbers"), "{value} at {at}, {orig:?}: {e}");
                assert_eq!(e.code(), "internal");
            }
        }
    }
}

#[test]
fn classes_that_cannot_win_are_left_out() {
    // Two regions among 80 classes with 4 x 8 logits each, and a third class that is second everywhere.
    let value = |i: usize| match (i / 32, i % 8 < 4) {
        (7, true) | (70, false) => 9.0,
        (30, _) => 2.0,
        (c, _) => c as f32 / 80.0,
    };
    let values: Vec<f32> = (0..80 * 32).map(value).collect();
    let planes = values.as_chunks::<32>().0;
    let (peaks, largest) = row_peaks(planes.iter().map(|p| &p[..8]), 8);
    assert_eq!(largest, 9.0);
    assert_eq!(peaks.iter().map(|p| p.class).collect::<Vec<_>>(), [7, 7, 7, 7, 70, 70, 70, 70]);
    assert!(peaks.iter().all(|p| p.lead == 7.0));
    let mut rivals = Rivals::default();
    let at = [3, 11, 4, 12];
    let mean = |i: usize| (planes[7][i] + planes[70][i]) / 2.0 - margin(largest);
    rivals.pick(planes.iter().map(|p| &p[..]), at, at.map(mean));
    assert_eq!(rivals.class, [7, 70]);
}

#[test]
fn a_mask_too_large_for_memory_is_an_error() {
    let logits = Tensor::zeros([1, 2, 2, 2]);
    let lb = |orig| Letterbox { orig, ratio: [1.0; 2], pad: [0.0; 2], out: [64; 2], resized: [64; 2] };
    // No machine has 2^62 bytes, and the second mask is larger than a `Vec` may be.
    for orig in [[1 << 31; 2], [u32::MAX; 2]] {
        let e = class_masks(&logits, &[lb(orig)]).unwrap_err().to_string();
        assert_eq!(
            e,
            format!("invalid config: class_masks: not enough memory for a mask of {0} x {0} pixels", orig[0])
        );
    }
    // Without pixels, the long side needs no memory.
    for orig in [[0, u32::MAX], [u32::MAX, 0]] {
        let mask = class_masks(&logits, &[lb(orig)]).unwrap().remove(0);
        assert_eq!([mask.width(), mask.height()], orig.map(|v| v as usize));
    }
    // The places of the pixels take more memory than the mask of an image that is one pixel high.
    assert!(spans(usize::MAX, 2, |v| v).is_none());
}
