//! Axes: nice tick steps, linear/integer/log2 tick generation, powers of ten, and formatting.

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_steps() {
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
    }

    #[test]
    fn log_axes_tick_at_powers_of_two() {
        assert_eq!(pow2_ticks(0.4, 9., 8), [0.5, 1., 2., 4., 8.]);
        assert_eq!(pow2_ticks(1., 1.5, 8), [1.]);
        assert_eq!(pow2_ticks(0.001, 10., 4), [2f32.powi(-9), 2f32.powi(-5), 0.5, 8.]);
        assert_eq!((pow2_stride(0.25, 8., 3), pow2_ticks(0.25, 8., 3)), (2, vec![0.5, 2., 8.]));
        assert_eq!(pow2_ticks(0.001, 2., 4), [2f32.powi(-8), 2f32.powi(-5), 0.25, 2.]);
    }

    #[test]
    fn non_finite_and_extreme_ranges_terminate_cleanly() {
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
    }

    #[test]
    fn small_values_share_a_power_of_ten() {
        assert_eq!(superscript(-3), "⁻³");
        assert_eq!(
            (axis_pow(0., 0.012, 3), axis_pow(0., 0.0015, 3), axis_pow(0., 1., 4)),
            (Some(-2), Some(-3), None)
        );
        let f = crate::charts::domain::unit_domain(3.9e-5, 200.);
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
}
