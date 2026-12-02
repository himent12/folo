//! Axes and fitted domains: nice tick steps, linear/integer/log2 ticks, powers of ten, and 0–1 metric fitting.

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

/// Round tick spacing near `range / n`: 1, 2, 2.5 or 5 × 10^k.
pub fn nice_step(range: f32, n: usize) -> f32 {
    if range <= 0.0 || !range.is_finite() {
        return 1.0;
    }
    let raw = range / n.max(1) as f32;
    let mag = 10f32.powf(raw.log10().floor());
    [1.0, 2.0, 2.5, 5.0].into_iter().find(|&c| raw / mag <= c).unwrap_or(10.0) * mag
}

pub fn ticks(lo: f32, hi: f32, n: usize) -> Vec<f32> {
    if !lo.is_finite() || !hi.is_finite() || hi < lo {
        return Vec::new();
    }
    let step = nice_step(hi - lo, n);
    let (mut v, mut out) = ((lo / step).ceil() * step, Vec::new());
    while v <= hi + step * 1e-3 && out.len() < 20 {
        out.push(if v.abs() < step * 1e-6 { 0.0 } else { v });
        let next = v + step;
        if next <= v {
            break;
        }
        v = next;
    }
    out
}

pub fn even_ticks(lo: f32, hi: f32, max_n: usize) -> Vec<f32> {
    let (max_n, range) = (max_n.max(1), hi - lo);
    if lo.is_finite() && hi.is_finite() && range > 0.0 && range.is_finite() {
        let mag = 10f32.powf((range / max_n as f32).log10().floor());
        for k in [1.0, 10.0, 100.0] {
            for m in [1.0, 2.0, 2.5, 5.0] {
                let step = m * mag * k;
                let n = range / step;
                if n <= max_n as f32
                    && n >= 2.0
                    && (n - n.round()).abs() < 1e-3
                    && (lo / step - (lo / step).round()).abs() < 1e-3
                {
                    return (0..=n.round() as usize).map(|i| lo + step * i as f32).collect();
                }
            }
        }
    }
    ticks(lo, hi, max_n)
}

pub fn int_ticks(lo: f32, hi: f32, max_n: usize) -> Vec<f32> {
    if !lo.is_finite() || !hi.is_finite() {
        return Vec::new();
    }
    let max_n = max_n.max(1);
    let (lo, hi) = (lo.round(), hi.round().max(lo.round() + 1.0));
    let range = hi - lo;
    if !range.is_finite() {
        return Vec::new();
    }
    let even = even_ticks(lo, hi, max_n);
    if even.iter().all(|v| v.fract() == 0.0) && even.last() == Some(&hi) {
        return even;
    }
    let base_exp = ((range / max_n.max(2) as f32).max(1.0)).log10().floor().max(0.0) as i32;
    let find_step = |hi_off: i32, mults: &[f32], pred: &dyn Fn(f32) -> bool| -> Option<f32> {
        for exp in base_exp.saturating_sub(1).max(0)..=base_exp.saturating_add(hi_off) {
            let mag = 10f32.powi(exp);
            if !mag.is_finite() {
                break;
            }
            if let Some(s) = mults.iter().map(|&m| m * mag).find(|&s| pred(s)) {
                return Some(s);
            }
        }
        None
    };
    if let Some(step) = find_step(1, &[1., 2., 3., 4., 5.], &|s| {
        let n = range / s;
        n.fract() == 0.0 && n >= 2.0 && n <= max_n.max(2) as f32 && (lo / s).fract() == 0.0
    }) {
        return (0..=(range / step) as usize).map(|i| lo + step * i as f32).collect();
    }
    let step = nice_step(range, max_n).max(1.0).round();
    if !step.is_finite() || step < 1.0 {
        return vec![lo, hi];
    }
    let step = find_step(2, &[1., 2., 5.], &|s| range / s <= max_n as f32).unwrap_or(step);
    let (mut out, cap, mut v) = (Vec::new(), max_n.saturating_add(4).max(20), (lo / step).ceil() * step);
    while v < hi - 1e-3 && out.len() < cap {
        out.push(v);
        let next = v + step;
        if next <= v {
            break;
        }
        v = next;
    }
    if out.last().is_some_and(|&last| hi - last < step * 0.6) && out.len() > 1 {
        out.pop();
    }
    out.push(hi);
    out
}

pub fn format_step(v: f32, step: f32) -> String {
    if !v.is_finite() {
        return "–".into();
    }
    if !step.is_finite() || step == 0.0 || (step.abs() >= 1000.0 && v.abs() >= 1000.0) {
        return format_tick(v);
    }
    let (mut d, mut s) = (0usize, step.abs());
    while d < 6 && (s - s.round()).abs() > 1e-3 * s.max(1e-9) {
        s *= 10.0;
        d += 1;
    }
    format!("{v:.d$}")
}

fn pow2_bounds(y0: f32, y1: f32) -> Option<(i32, i32)> {
    if !y0.is_finite() || !y1.is_finite() {
        return None;
    }
    let e0 = (f64::from(y0.max(1e-6)).log2().ceil() as i32).clamp(-20, 127);
    let e1 = ((f64::from(y1.max(1e-6)) * 1.0001).log2().floor() as i32).clamp(-20, 127);
    (e1 >= e0).then_some((e0, e1))
}

pub(super) fn pow2_stride(y0: f32, y1: f32, max: usize) -> i32 {
    pow2_bounds(y0, y1).map_or(1, |(e0, e1)| ((e1 - e0 + 1).max(1) as usize).div_ceil(max.max(1)) as i32)
}

#[cfg(test)]
pub fn pow2_ticks(y0: f32, y1: f32, max: usize) -> Vec<f32> {
    pow2_ticks_every(y0, y1, pow2_stride(y0, y1, max))
}

pub fn pow2_ticks_every(y0: f32, y1: f32, k: i32) -> Vec<f32> {
    let Some((e0, e1)) = pow2_bounds(y0, y1) else { return Vec::new() };
    let k = k.max(1);
    (e0..=e1).filter(|e| (e1 - e) % k == 0).map(|e| 2f32.powi(e)).collect()
}

pub fn axis_pow(y0: f32, y1: f32, ticks: usize) -> Option<i32> {
    let (step, top) = (nice_step(y1 - y0, ticks), y0.abs().max(y1.abs()));
    (step > 0. && step < 0.01 && top > 0.).then(|| top.log10().floor() as i32)
}

pub fn label_pow(fitted: bool, formatted: bool, log_y: bool, y0: f32, y1: f32, ticks: usize) -> Option<i32> {
    (!fitted && !formatted && !log_y).then(|| axis_pow(y0, y1, ticks)).flatten()
}

pub fn in_pow(x: f64, p: i32) -> String {
    let v = x * 10f64.powi(-p);
    if !x.is_finite() || !v.is_finite() {
        return "–".into();
    }
    let a = v.abs();
    let digits = if a == 0. || a >= 0.1 { 2 } else { (1 - a.log10().floor() as i32).max(2) as usize };
    format!("{v:.digits$}×10{}", superscript(p))
}

pub fn superscript(p: i32) -> String {
    const DIGITS: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
    p.to_string()
        .chars()
        .map(|c| if c == '-' { '⁻' } else { DIGITS[c.to_digit(10).unwrap_or(9) as usize] })
        .collect()
}

pub fn format_tick(v: f32) -> String {
    if !v.is_finite() {
        return "–".into();
    }
    let a = v.abs();
    if a == 0.0 {
        "0".into()
    } else if a >= 10_000.0 {
        format!("{:.0}k", v / 1000.0)
    } else if a >= 1000.0 {
        format!("{:.1}k", v / 1000.0)
    } else if a >= 10.0 {
        format!("{v:.0}")
    } else if a >= 1.0 {
        format!("{v:.1}")
    } else if a >= 0.01 {
        format!("{v:.2}")
    } else {
        format!("{v:.0e}")
    }
}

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
    fn ticks_powers_and_non_finite_edges() {
        assert_eq!((nice_step(1.0, 4), nice_step(100.0, 5), nice_step(7.0, 4)), (0.25, 20.0, 2.0));
        assert_eq!(ticks(0.0, 1.0, 4), [0.0, 0.25, 0.5, 0.75, 1.0]);
        for (v, s, want) in [(0.5, 0.25, "0.50"), (2.0, 1.0, "2"), (0.004, 0.002, "0.004"), (1.5, 0.5, "1.5")]
        {
            assert_eq!(format_step(v, s), want);
        }
        assert_eq!(even_ticks(0.0, 120.0, 8), [0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0]);
        assert_eq!(even_ticks(0.0, 100.0, 5), [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]);
        assert_eq!(even_ticks(0.0, 5.0, 8), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(even_ticks(0.0, 1.0, 5), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]);
        for (hi, n, want) in [
            (3.0, 3, vec![0.0, 1.0, 2.0, 3.0]),
            (120.0, 8, vec![0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0]),
            (7.0, 3, vec![0.0, 7.0]),
            (120.0, 3, vec![0.0, 40.0, 80.0, 120.0]),
            (100.0, 3, vec![0.0, 50.0, 100.0]),
            (103.0, 6, vec![0.0, 20.0, 40.0, 60.0, 80.0, 103.0]),
        ] {
            assert_eq!(int_ticks(0.0, hi, n), want);
        }
        assert!(int_ticks(0.0, 5.0, 2).iter().all(|v| v.fract() == 0.0));
        assert_eq!(pow2_ticks(0.4, 9., 8), [0.5, 1., 2., 4., 8.]);
        assert_eq!(pow2_ticks(1., 1.5, 8), [1.]);
        assert_eq!(pow2_ticks(0.001, 10., 4), [2f32.powi(-9), 2f32.powi(-5), 0.5, 8.]);
        assert_eq!((pow2_stride(0.25, 8., 3), pow2_ticks(0.25, 8., 3)), (2, vec![0.5, 2., 8.]));
        assert_eq!(pow2_ticks(0.001, 2., 4), [2f32.powi(-8), 2f32.powi(-5), 0.25, 2.]);

        assert!(ticks(f32::NAN, 1.0, 4).is_empty() && ticks(0.0, f32::INFINITY, 4).is_empty());
        assert!(even_ticks(0.0, 10.0, 0).iter().all(|v| v.is_finite()));
        assert!(int_ticks(f32::NAN, 10.0, 4).is_empty() && int_ticks(0.0, f32::INFINITY, 4).is_empty());
        let (big, huge) = (int_ticks(0.0, 1e12, 5), int_ticks(0.0, 1e25, 5));
        assert!(!big.is_empty() && big.len() <= 10 && big.last() == Some(&1e12));
        assert!(!huge.is_empty() && huge.len() <= 25 && huge.iter().all(|v| v.is_finite()));
        assert!(pow2_ticks(f32::NAN, 10.0, 4).is_empty() && pow2_ticks(0.1, f32::INFINITY, 4).is_empty());
        let max_log = pow2_ticks(0.1, f32::MAX, 4);
        assert!(!max_log.is_empty() && max_log.len() <= 6 && max_log.iter().all(|v| v.is_finite()));
        assert_eq!((format_step(f32::NAN, 1.0), format_step(1.5, f32::NAN)), ("–".into(), "1.5".into()));
        assert_eq!((format_tick(f32::INFINITY), in_pow(f64::NAN, -3)), ("–".into(), "–".into()));

        assert_eq!(superscript(-3), "⁻³");
        assert_eq!(
            (axis_pow(0., 0.012, 3), axis_pow(0., 0.0015, 3), axis_pow(0., 1., 4)),
            (Some(-2), Some(-3), None)
        );
        let f = unit_domain(3.9e-5, 200.);
        assert_eq!(axis_pow(f.domain.0, f.domain.1, 4), Some(-5));
        assert_eq!(label_pow(true, false, false, f.domain.0, f.domain.1, 4), None);
        assert_eq!(label_pow(false, false, false, 0., 0.0015, 3), Some(-3));
        assert_eq!(label_pow(false, true, false, 0., 0.0015, 3), None);
        assert_eq!(label_pow(false, false, true, 0., 0.0015, 3), None);
        for (v, want) in
            [(6.71e-4, "0.67×10⁻³"), (1.11e-3, "1.11×10⁻³"), (1.1e-5, "0.011×10⁻³"), (6.7e-6, "0.0067×10⁻³")]
        {
            assert_eq!(in_pow(v, -3), want);
        }
    }

    #[test]
    fn unit_domain_fits_thins_zooms_and_stays_stable() {
        for (m, h, want) in
            [(0.494, 290., 0.52), (0.606, 360., 0.64), (0.803, 122., 0.86), (0.081, 170., 0.086)]
        {
            assert!(close(unit_domain(m, h).domain.1, want));
        }
        for max in [0.004, 0.0099, 0.01, 0.037, 0.081, 0.1, 0.12, 0.27, 0.45, 0.5, 0.63, 0.71, 0.88, 0.97] {
            assert!(max / unit_domain(max, 290.).domain.1 > 0.8, "{max}");
        }
        assert_eq!(unit_top(0.99), 1.);
        let near = |a: f32, b: f32| ((a - b) / b).abs() < 1e-5;
        for (m, want) in [(0.000_000_37, 0.000_000_4), (0.000_003_3, 0.000_003_6), (0.000_068, 0.000_072)] {
            assert!(near(unit_top(m), want), "{m} -> {}", unit_top(m));
        }
        assert!(close(unit_top(0.494), 0.52) && unit_domain(0.000_000_009_4, 290.).decimals == 8);
        assert_eq!(unit_domain(0.494, 290.).ticks, vec![0., 0.25, 0.5]);
        assert_eq!(unit_domain(0.606, 360.).ticks, vec![0., 0.2, 0.4, 0.6]);
        let f = unit_domain(0.803, 290.);
        assert_eq!((f.ticks, f.decimals), (vec![0., 0.2, 0.4, 0.6, 0.8], 1));
        assert_eq!(unit_domain(0.081, 170.).ticks, vec![0., 0.02, 0.04, 0.06, 0.08]);
        assert_eq!(unit_domain(0.803, 122.).ticks, vec![0., 0.4, 0.8]);
        for max in
            [0.004, 0.0099, 0.01, 0.037, 0.081, 0.12, 0.27, 0.45, 0.5, 0.63, 0.71, 0.803, 0.88, 0.97, 1.]
        {
            let wide = unit_domain(max, 360.);
            assert!((MIN_TICKS..=MAX_TICKS).contains(&wide.ticks.len()), "{max}: {:?}", wide.ticks);
            let top = *wide.ticks.last().unwrap();
            assert!(top / wide.domain.1 >= 0.7 && top <= wide.domain.1 + 1e-6, "{max}");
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
        assert!(unit_zoomed(0.081) && unit_zoomed(0.2) && !unit_zoomed(0.3));
        assert_eq!(
            unit_domain(1., 290.),
            Fit { domain: (0., 1.), ticks: vec![0., 0.25, 0.5, 0.75, 1.], decimals: 2 }
        );
        assert_eq!((unit_domain(f32::NAN, 290.).domain, unit_domain(0., 290.).domain), ((0., 1.), (0., 1.)));
        let mut best = 0f32;
        let seen: Vec<f32> = [0.31, 0.42, 0.48, 0.47, 0.5, 0.55, 0.57]
            .into_iter()
            .map(|v| {
                best = best.max(v);
                unit_domain(best, 290.).domain.1
            })
            .collect();
        let want = [0.34, 0.46, 0.52, 0.52, 0.54, 0.58, 0.6];
        assert_eq!(seen.len(), want.len());
        assert!(seen.iter().zip(want).all(|(a, b)| close(*a, b)), "{seen:?}");
        for (s, d) in [(0.25, 2), (0.2, 1), (5., 0), (0.0025, 4), (2e-7, 7)] {
            assert_eq!(step_decimals(s), d);
        }
    }
}
