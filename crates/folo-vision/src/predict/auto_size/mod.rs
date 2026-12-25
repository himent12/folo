//! Choose one input size from RGB statistics before running the detector.
//! The selector is shared by prediction and validation. It never reads box scores.

use super::{
    Detector, Error, Image, Instant, Letterbox, Prediction, Predictor, Result, area_canvas, rect_opts,
};
use weights::*;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod fit;
mod weights;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AutoSize {
    Nano,
    Small,
}

impl AutoSize {
    pub(crate) fn for_model(model: &Detector) -> Result<Self> {
        match model {
            Detector::V1(m) if m.config().scale == "n" => Ok(Self::Nano),
            Detector::V2(m) if m.config().scale == "s" => Ok(Self::Small),
            _ => Err(Error::Config(format!(
                "auto-size supports folo-n and folo2-s (published as folo-s), got {}",
                model.arch()
            ))),
        }
    }

    fn sizes(self) -> [u32; 5] {
        match self {
            Self::Nano => [448, 544, 640, 800, 960],
            Self::Small => [320, 384, 448, 512, 640],
        }
    }

    pub(crate) fn max_size(self) -> u32 {
        self.sizes()[4]
    }

    pub(crate) fn target(self, img: &Image) -> [u32; 2] {
        let side = self.select(&hidden(&features(img)));
        area_canvas(img.width, img.height, side)
    }

    // The first nine rows estimate counts by object size. Nano additionally uses
    // class, presence and area estimates and the hidden features. A fixed intercept
    // per size sets each family's average pixel budget on the development split.
    fn select(self, h: &[f32; H]) -> u32 {
        let (kernel, bias, cols): (&[f32], _, _) = match self {
            Self::Nano => (&NA, NB, 36),
            Self::Small => (&SA, SB, 9),
        };
        let mut counts = V;
        for (&q, row) in h.iter().zip(U.as_chunks::<36>().0) {
            for (v, w) in counts[..cols].iter_mut().zip(row) {
                *v += q * w;
            }
        }
        for v in &mut counts[..cols] {
            *v = v.clamp(-10., 3.).exp();
        }
        let mut score = bias.map(f64::from);
        for (&v, row) in counts[..cols].iter().chain(h).zip(kernel.as_chunks::<5>().0) {
            for (z, w) in score.iter_mut().zip(row) {
                *z += f64::from(v) * f64::from(*w);
            }
        }
        let mut best = 0;
        for k in 1..score.len() {
            if score[k] > score[best] {
                best = k;
            }
        }
        self.sizes()[best]
    }
}

impl Detector {
    /// Largest nominal side the RGB size selector can request, or an error for
    /// unsupported architectures. It bounds the input area by its square. A
    /// fitted rectangle can have a longer edge than this nominal side.
    pub fn max_auto_size(&self) -> Result<u32> {
        Ok(AutoSize::for_model(self)?.max_size())
    }
}

impl Predictor {
    /// Choose a canvas from the original RGB pixels and run exactly one detector pass.
    /// Returns the prediction and the actual input `[width, height]` after any padding trim.
    /// Replaces `imgsz` and `rect`. Fits the image to the selected pixel budget as in
    /// [`Self::predict_fit_area`]. Nano uses at most 960² pixels and Small at most 640².
    pub fn predict_auto_size(&self, img: &Image, refine_edges: bool) -> Result<(Prediction, [u32; 2])> {
        let start = Instant::now();
        let policy = AutoSize::for_model(&self.model)?;
        crate::tile::check_image(img)?;
        let [w, h] = policy.target(img);
        let canvas = Letterbox::compute(img.width, img.height, w, h, &rect_opts(true)).out;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let mut p = if self.cfg.tta_hflip {
            self.run_chunks_hflip(&[img], true, [w, h], refine_edges)?
        } else {
            self.run_chunks(&[img], true, [w, h], None, false, refine_edges)?
        }
        .pop()
        .expect("one image");
        p.timing.preprocess_ms += ms;
        p.timing.total_ms += ms;
        Ok((p, canvas))
    }
}

const H: usize = 48;

fn hidden(x: &[f32; NF]) -> [f32; H] {
    let mut h = B;
    for (k, row) in W.as_chunks::<H>().0.iter().enumerate() {
        let value = ((x[k] - MU[k]) * INV[k]).clamp(-4., 4.);
        for (v, w) in h.iter_mut().zip(row) {
            *v += w * value;
        }
    }
    for v in &mut h {
        *v *= 1. / (1. + (-*v).clamp(-40., 40.).exp());
    }
    h
}

// Deterministic descriptors from the decoded RGB image, before any detector run.
// 36 regions, 64 probes per region, symmetric horizontal and vertical differences.
const SAMPLES: usize = 48;
const CELLS: usize = 6;
const F: usize = 24;
const NF: usize = 5 * F + 4;
fn features(image: &Image) -> [f32; NF] {
    let (w, h) = (image.width as usize, image.height as usize);
    let mut out = [0.0; NF];
    if w.min(h) == 0 {
        return out;
    }
    let long = w.max(h);
    let d = [1, 4, 12, 32].map(|r| (((long as u64 * r + 320) / 640) as usize).max(1));
    let loc = |n: usize| {
        std::array::from_fn::<_, SAMPLES, _>(|i| {
            let x = (((2 * i + 1) as u64 * n as u64) / (2 * SAMPLES) as u64) as usize;
            (x, d.map(|r| (x.saturating_sub(r), x.saturating_add(r).min(n - 1))))
        })
    };
    let xs = loc(w);
    let ys = loc(h);
    let data = &image.data;
    let pix = |x: usize, y: usize| -> [i32; 3] {
        let j: usize = (y * w + x) * 3;
        [data[j] as i32, data[j + 1] as i32, data[j + 2] as i32]
    };
    let gray = |[r, g, b]: [i32; 3]| (r + 2 * g + b) >> 2;
    let mut local = [[0i32; F]; CELLS * CELLS];
    for (j, &(y, dy)) in ys.iter().enumerate() {
        for (i, &(x, dx)) in xs.iter().enumerate() {
            let u = &mut local[j / 8 * CELLS + i / 8];
            let [r, g, b] = pix(x, y);
            let v = gray([r, g, b]);
            u[0] += v;
            u[1] += v * v;
            u[2] += r.max(g).max(b) - r.min(g).min(b);
            u[3] += (r + g - 2 * b).abs();
            for a in 0..4 {
                let p = 4 + 5 * a;
                let l = gray(pix(dx[a].0, y));
                let t = gray(pix(x, dy[a].0));
                let r = gray(pix(dx[a].1, y));
                let b = gray(pix(x, dy[a].1));
                let ex = (l - r).abs();
                let ey = (t - b).abs();
                let lap = (4 * v - l - t - r - b).abs();
                u[p] += ex + ey;
                u[p + 1] += ex.min(ey);
                u[p + 2] += lap;
                u[p + 3] += i32::from(ex + ey > 12);
                u[p + 4] += i32::from(ex + ey > 56);
            }
        }
    }
    // Keep the global mean, spread, extrema and center-surround contrast.
    let mut sum = [[0.0f32; 5]; F];
    for t in &mut sum {
        t[2] = f32::MAX;
    }
    for (index, row) in local.iter().enumerate() {
        let near = matches!(index % CELLS, 1..=4) && matches!(index / CELLS, 1..=4);
        for (c, z) in sum.iter_mut().enumerate() {
            let mut v = row[c] as f32 * (1. / 64.);
            if c == 1 {
                v = (v - (row[0] as f32 * (1. / 64.)).powi(2)).max(0.).sqrt();
            }
            z[0] += v;
            z[1] += v * v;
            z[2] = z[2].min(v);
            z[3] = z[3].max(v);
            if near {
                z[4] += v;
            }
        }
    }
    for (dst, t) in out.as_chunks_mut::<5>().0.iter_mut().zip(sum) {
        let mu = t[0] / 36.;
        dst.copy_from_slice(&[mu, (t[1] / 36. - mu * mu).max(0.).sqrt(), t[2], t[3], t[4] / 16. - mu]);
    }
    out[5 * F] = w as f32 / h as f32;
    out[5 * F + 1] = w.min(h) as f32 / long as f32;
    out[5 * F + 2] = (long as f32 / 640.).clamp(0.25, 2.);
    out[5 * F + 3] = out[20] / (1. + out[95]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_rgb_patterns_match_the_fitted_selector() {
        // Independent array reference on a solid image and two checkerboard contrasts.
        for (w, h, span, light, nano, small) in [
            (1, 1, 1, [210, 197, 31], 448, 320),
            (639, 359, 32, [210, 197, 31], 448, 384),
            (721, 341, 24, [210, 197, 31], 640, 448),
            (854, 480, 5, [58, 79, 128], 800, 512),
        ] {
            let mut img = Image::new(w, h, [34, 65, 119]);
            for (i, rgb) in img.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let (x, y) = (i as u32 % w, i as u32 / w);
                if (x / span + y / span) % 2 == 1 {
                    rgb.copy_from_slice(&light);
                }
            }
            let hiddens = hidden(&features(&img));
            assert_eq!(AutoSize::Nano.select(&hiddens), nano);
            assert_eq!(AutoSize::Small.select(&hiddens), small);
            assert_eq!(AutoSize::Nano.target(&img), area_canvas(w, h, nano));
            assert_eq!(AutoSize::Small.target(&img), area_canvas(w, h, small));
        }
    }
}
