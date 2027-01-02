//! Features of a predicted color and two preceding RGB frames.
//! The 3×3 stencil is clipped at the border. All energies are channel means.

pub(super) type Rgb = [f32; 3];

crate::short_fns! {
    #[inline] fn read(frame: &[f32], area: usize, i: usize) -> Rgb => [frame[i], frame[i + area], frame[i + 2 * area]];
    #[inline] fn sub(a: Rgb, b: Rgb) -> Rgb => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    #[inline] fn shift(a: Rgb, b: Rgb, t: f32) -> Rgb => [a[0] + t * b[0], a[1] + t * b[1], a[2] + t * b[2]];
    #[inline] fn scale(a: Rgb, t: f32) -> Rgb => a.map(|v| v * t);
    #[inline] fn dot(a: Rgb, b: Rgb) -> f32 => (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / 3.;
    #[inline] fn energy(a: Rgb) -> f32 => dot(a, a);
    fn agreement(a: Rgb, b: Rgb) -> f32 => 2. * dot(a, b) / (0.0004 + energy(a) + energy(b));
    fn log_rms(e: f32) -> f32 => (1. + 64. * e.sqrt()).ln();
    fn limit(a: Rgb, radius: f32) -> Rgb => scale(a, radius / (radius * radius + energy(a)).sqrt());
    fn mean(c: Rgb) -> f32 => (c[0] + c[1] + c[2]) / 3.;
    fn chroma(c: Rgb) -> f32 => log_rms(energy(sub(c, [mean(c); 3])));
}

crate::pub_structs! {
    pub(super) struct Patch { pub(super) features: [f32; 32], pub(super) directions: [Rgb; 8], pub(super) proposal: Rgb, pub(super) prior: Rgb, }
}

/// The current image is a clipped prediction. Neither history frame is mutated.
pub(super) fn patch(frames: [&[f32]; 3], h: usize, w: usize, i: usize) -> Patch {
    let pixel = |j| frames.map(|f| read(f, h * w, j));
    let (y, x) = (i / w, i % w);
    let [cur, prev, old] = pixel(i);
    let delta = sub(prev, cur);
    let velocity = sub(prev, old);
    let mut nearest = delta;
    let mut best = energy(delta);
    let mut older_best = energy(velocity);
    let mut sum = [[0.; 3]; 3];
    let (mut sp, mut sq, mut sa) = (0., 0., 0.);
    let (mut motion, mut past, mut trend) = (0., 0., 0.);
    let (mut coherence, mut older_coherence) = (0., 0.);
    let (mut flat, mut prev_flat, mut still) = (0., 0., 0.);
    let (mut peak, mut contrast, mut prev_contrast) = (0f32, 0f32, 0f32);
    let mut near = [0.; 3];
    let mut restore = [0.; 3];
    let (mut local_weight, mut edge_weight, mut n) = (0., 0., 0.);
    for r in y.saturating_sub(1)..=(y + 1).min(h - 1) {
        for c in x.saturating_sub(1)..=(x + 1).min(w - 1) {
            let [p, q, a] = pixel(r * w + c);
            // Keep the center on ties, then the first match in raster order.
            let err = sub(q, cur);
            if energy(err) < best {
                best = energy(err);
                nearest = err;
            }
            older_best = older_best.min(energy(sub(prev, a)));
            let f = sub(p, cur);
            let g = sub(q, prev);
            let b = sub(a, old);
            let de = sub(q, p);
            let dp = sub(a, q);
            let df = sub(g, f);
            let alpha = 0.005 / (0.005 + energy(f));
            let beta = 0.01 / (0.01 + energy(df) + 0.5 * energy(f));
            near = shift(near, f, alpha);
            restore = shift(restore, df, beta);
            local_weight += alpha;
            edge_weight += beta;
            flat += 0.0025 / (0.0025 + energy(f));
            prev_flat += 0.0001 / (0.0001 + energy(g));
            still += 0.0025 / (0.0025 + energy(de));
            sp += energy(f);
            sq += energy(g);
            sa += energy(b);
            motion += energy(de);
            past += energy(dp);
            peak = peak.max(energy(de));
            contrast = contrast.max(energy(f));
            prev_contrast = prev_contrast.max(energy(g));
            trend += dot(de, dp);
            coherence += dot(f, g);
            older_coherence += dot(g, b);
            for (s, d) in sum.iter_mut().zip([f, g, b]) {
                *s = shift(*s, d, 1.);
            }
            n += 1.;
        }
    }
    let [smooth, edge, older_edge] = sum.map(|s| scale(s, 1. / n));
    let local = scale(near, 1. / local_weight);
    let detail = scale(restore, 1. / edge_weight);
    let features = [
        log_rms(energy(delta)),
        log_rms(energy(velocity)),
        log_rms(best),
        log_rms(older_best),
        log_rms(sp / n),
        log_rms(sq / n),
        log_rms(sa / n),
        log_rms(motion / n),
        log_rms(past / n),
        log_rms(peak),
        log_rms(contrast),
        log_rms(energy(smooth)),
        log_rms(energy(sub(smooth, edge))),
        2. * trend / (0.0004 * n + motion + past),
        2. * coherence / (0.0004 * n + sp + sq),
        2. * older_coherence / (0.0004 * n + sq + sa),
        flat / n,
        agreement(delta, smooth),
        agreement(delta, edge),
        agreement(delta, sub(old, prev)),
        log_rms(energy(local)),
        log_rms(energy(detail)),
        log_rms(prev_contrast),
        mean(cur),
        mean(prev),
        mean(old),
        chroma(cur),
        chroma(prev),
        chroma(delta),
        prev_flat / n,
        still / n,
        agreement(local, detail),
    ];
    let directions = [
        limit(delta, 0.5),
        limit(nearest, 0.23),
        limit(smooth, 0.28),
        limit(edge, 0.35),
        limit(velocity, 0.3),
        limit(sub(edge, older_edge), 0.3),
        limit(local, 0.2),
        limit(detail, 0.25),
    ];
    let sm = scale(smooth, 0.0036 / (0.0036 + sp / n));
    let support = (1. - energy(sub(sm, nearest)) / 0.0144).max(0.);
    let prior = shift(sm, sub(nearest, sm), support * support * 0.0025 / (0.0025 + motion / n));
    Patch { features, directions, proposal: cur, prior }
}
