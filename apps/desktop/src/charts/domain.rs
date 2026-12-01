//! Fitted y axes for 0–1 metrics (matches Studio's `domain.ts`).

/// Fitted axis domain, visible tick values, and uniform decimal precision.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub domain: (f32, f32),
    pub ticks: Vec<f32>,
    pub decimals: usize,
}

const MIN_GAP: f64 = 32.;
pub const MAX_TICKS: usize = 5;
const MIN_TICKS: usize = 3;
const UNIT_STEPS: [f64; 12] = [0.001, 0.002, 0.0025, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5];
const THIN: [usize; 3] = [1, 2, 5];

pub const UNIT_ZOOM_BELOW: f32 = 0.25;
pub const UNIT_ZOOM_NOTE: &str = "zoomed in · full scale 0–1";

/// Decimal places needed to represent `step` cleanly.
pub fn step_decimals(step: f64) -> usize {
    if !step.is_finite() || step <= 0. {
        return 0;
    }
    let first = (-step.log10().floor()).max(0.) as usize;
    (first..=first + 8)
        .find(|&d| {
            let x = step * 10f64.powi(d as i32);
            (x - x.round()).abs() < 1e-6 * x.abs().max(1.)
        })
        .unwrap_or(first + 8)
}

/// Stepped y-axis ceiling for a 0–1 metric (max + 5% headroom quantized to a fifth of its decade, ≤ 1).
pub fn unit_top(max: f32) -> f32 {
    unit_top_f64(max) as f32
}

fn unit_top_f64(max: f32) -> f64 {
    let max = max as f64;
    if !max.is_finite() || max <= 0. {
        return 1.;
    }
    let h = max * 1.05;
    let q = 10f64.powf(h.log10().floor()) / 5.;
    let top = ((h / q - 1e-9).ceil() * q).min(1.);
    let p = 10f64.powi(5 - top.log10().floor() as i32);
    (top * p).round() / p
}

/// Fit a 0–1 metric axis to `max` and `plot_px`, keeping 3–5 round ticks thinned for short plots.
pub fn unit_domain(max: f32, plot_px: f32) -> Fit {
    let top = unit_top_f64(max);
    let mut best: Option<(f64, usize)> = None;
    for step in UNIT_STEPS {
        let n = (top / step + 1e-9).floor() as usize + 1;
        if (MIN_TICKS..=MAX_TICKS).contains(&n)
            && best.is_none_or(|(s, k)| (n - 1) as f64 * step > (k - 1) as f64 * s + 1e-9)
        {
            best = Some((step, n));
        }
    }
    let Some((step, n)) = best else {
        return Fit { domain: (0., top as f32), ticks: vec![0., top as f32], decimals: step_decimals(top) };
    };
    let d = step_decimals(step);
    let scale = 10f64.powi(d as i32);
    let all: Vec<f32> = (0..n).map(|k| ((k as f64 * step * scale).round() / scale) as f32).collect();
    let every = THIN.into_iter().find(|&k| k < n && plot_px as f64 * step * k as f64 / top >= MIN_GAP);
    let ticks = match every {
        Some(k) => all.iter().enumerate().filter(|(i, _)| i % k == 0).map(|(_, v)| *v).collect(),
        None => vec![0., all[n - 1]],
    };
    Fit { domain: (0., top as f32), ticks, decimals: d }
}

/// Whether a 0–1 axis fitted to `max` is zoomed below [`UNIT_ZOOM_BELOW`].
pub fn unit_zoomed(max: f32) -> bool {
    unit_top(max) < UNIT_ZOOM_BELOW - 1e-6
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn fits_a_unit_metric_to_its_data_plus_a_little_headroom() {
        for (m, h, want) in
            [(0.494, 290., 0.52), (0.606, 360., 0.64), (0.803, 122., 0.86), (0.081, 170., 0.086)]
        {
            assert!(close(unit_domain(m, h).domain.1, want));
        }
        for max in [0.004, 0.0099, 0.01, 0.037, 0.081, 0.1, 0.12, 0.27, 0.45, 0.5, 0.63, 0.71, 0.88, 0.97] {
            assert!(max / unit_domain(max, 290.).domain.1 > 0.8, "{max}");
        }
        assert_eq!(unit_top(0.99), 1.);
    }

    #[test]
    fn a_tiny_metric_keeps_its_top() {
        let near = |a: f32, b: f32| ((a - b) / b).abs() < 1e-5;
        for (m, want) in [(0.000_000_37, 0.000_000_4), (0.000_003_3, 0.000_003_6), (0.000_068, 0.000_072)] {
            assert!(near(unit_top(m), want), "{m} -> {}", unit_top(m));
        }
        assert!(close(unit_top(0.494), 0.52));
        assert_eq!(unit_domain(0.000_000_009_4, 290.).decimals, 8);
    }

    #[test]
    fn draws_three_to_five_nice_gridlines_the_highest_near_the_top() {
        assert_eq!(unit_domain(0.494, 290.).ticks, vec![0., 0.25, 0.5]);
        assert_eq!(unit_domain(0.606, 360.).ticks, vec![0., 0.2, 0.4, 0.6]);
        let f = unit_domain(0.803, 290.);
        assert_eq!((f.ticks, f.decimals), (vec![0., 0.2, 0.4, 0.6, 0.8], 1));
        assert_eq!(unit_domain(0.081, 170.).ticks, vec![0., 0.02, 0.04, 0.06, 0.08]);
        for max in [0.004, 0.01, 0.12, 0.27, 0.45, 0.5, 0.63, 0.71, 0.88, 0.97, 1.] {
            let f = unit_domain(max, 360.);
            assert!((MIN_TICKS..=MAX_TICKS).contains(&f.ticks.len()), "{max}: {:?}", f.ticks);
            let top = *f.ticks.last().unwrap();
            assert!(top / f.domain.1 >= 0.7 && top <= f.domain.1 + 1e-6, "{max}");
        }
    }

    #[test]
    fn keeps_one_step_at_every_plot_height_a_short_plot_shows_every_second_tick() {
        assert_eq!(unit_domain(0.803, 122.).ticks, vec![0., 0.4, 0.8]);
        for max in [0.004, 0.0099, 0.037, 0.081, 0.12, 0.27, 0.45, 0.5, 0.63, 0.71, 0.803, 0.88, 0.97, 1.] {
            let wide = unit_domain(max, 360.);
            let step = wide.ticks[1];
            for h in [60., 96., 110., 122., 138., 170., 210., 290.] {
                let f = unit_domain(max, h);
                assert_eq!((f.domain, f.decimals), (wide.domain, wide.decimals), "{max} @ {h}");
                assert!(f.ticks.iter().all(|t| wide.ticks.contains(t)) && f.ticks.len() >= 2, "{max} @ {h}");
                let gap = f.ticks[1] - f.ticks[0];
                assert!(((gap / step).round() * step - gap).abs() < 1e-5, "{max} @ {h}");
                if h * 2. * step / wide.domain.1 >= 32. {
                    assert!(h * gap / wide.domain.1 >= 32. - 1e-3, "{max} @ {h} gap");
                }
            }
        }
    }

    #[test]
    fn says_when_it_is_zoomed_in() {
        assert!(unit_zoomed(0.081) && unit_zoomed(0.2) && !unit_zoomed(0.3));
    }

    #[test]
    fn never_goes_past_1_and_falls_back_to_0_1_without_data() {
        assert_eq!(
            unit_domain(1., 290.),
            Fit { domain: (0., 1.), ticks: vec![0., 0.25, 0.5, 0.75, 1.], decimals: 2 }
        );
        assert_eq!((unit_domain(f32::NAN, 290.).domain, unit_domain(0., 290.).domain), ((0., 1.), (0., 1.)));
    }

    #[test]
    fn is_stable_a_lower_value_never_shrinks_it_a_higher_one_moves_it_in_steps() {
        let mut best = 0f32;
        let seen: Vec<f32> = [0.31, 0.42, 0.48, 0.47, 0.5, 0.55, 0.57]
            .into_iter()
            .map(|v| {
                best = best.max(v);
                unit_domain(best, 290.).domain.1
            })
            .collect();
        let want = [0.34, 0.46, 0.52, 0.52, 0.54, 0.58, 0.6];
        assert!(seen.iter().zip(want).all(|(a, b)| close(*a, b)), "{seen:?}");
    }

    #[test]
    fn counts_the_decimals_a_step_needs() {
        for (s, d) in [(0.25, 2), (0.2, 1), (5., 0), (0.0025, 4), (2e-7, 7)] {
            assert_eq!(step_decimals(s), d);
        }
    }
}
