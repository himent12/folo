//! Minimal RFC 3339 (UTC, `Z`) parsing and formatting, plus human durations.

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn ymd_hms(t: i64) -> (i64, i64, i64, i64, i64, i64) {
    let (y, m, d) = civil_from_days(t.div_euclid(86_400));
    let s = t.rem_euclid(86_400);
    (y, m, d, s / 3600, s / 60 % 60, s % 60)
}

/// Parse `YYYY-MM-DDTHH:MM:SS[.fff](Z|±HH:MM)` to Unix seconds.
pub fn parse(s: &str) -> Option<i64> {
    if s.len() < 19 {
        return None;
    }
    let n = |r: std::ops::Range<usize>| s.get(r)?.parse::<i64>().ok();
    let (y, mo, d) = (n(0..4)?, n(5..7)?, n(8..10)?);
    let (h, mi, se) = (n(11..13)?, n(14..16)?, n(17..19)?);
    let mut rest = &s[19..];
    if let Some(r) = rest.strip_prefix('.') {
        rest = r.trim_start_matches(|c: char| c.is_ascii_digit());
    }
    let offset = match rest {
        "Z" | "z" | "" => 0,
        _ => {
            let sign = if rest.starts_with('-') { -1 } else { 1 };
            let oh: i64 = rest.get(1..3)?.parse().ok()?;
            let om: i64 = rest.get(4..6)?.parse().ok()?;
            sign * (oh * 3600 + om * 60)
        }
    };
    Some(days_from_civil(y, mo, d) * 86_400 + h * 3600 + mi * 60 + se - offset)
}

pub fn format(t: i64) -> String {
    let (y, m, d, h, mi, s) = ymd_hms(t);
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

/// Clock time `HH:MM:SS` (UTC).
pub fn clock(t: i64) -> String {
    let s = t.rem_euclid(86_400);
    format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

/// `HH:MM:SS` in the machine's local time for the date of `t`.
pub fn local_clock(t: i64) -> String {
    clock(t + local_offset_at(t))
}

/// `YYYY-MM-DD HH:MM` in local time.
pub fn local_datetime(t: i64) -> String {
    let (y, m, d, h, mi, _) = ymd_hms(t + local_offset_at(t));
    format!("{y:04}-{m:02}-{d:02} {h:02}:{mi:02}")
}

/// Local deadline: `HH:MM` on the same local day as `now`, else `YYYY-MM-DD HH:MM`.
pub fn local_deadline(t: i64, now: i64) -> String {
    let (lt, ln) = (t + local_offset_at(t), now + local_offset_at(now));
    if lt.div_euclid(86_400) != ln.div_euclid(86_400) {
        return local_datetime(t);
    }
    let s = lt.rem_euclid(86_400);
    format!("{:02}:{:02}", s / 3600, s / 60 % 60)
}

#[cfg(windows)]
fn local_offset_at(t: i64) -> i64 {
    use windows_sys::Win32::Foundation::SYSTEMTIME;
    use windows_sys::Win32::System::Time::SystemTimeToTzSpecificLocalTime;
    let (y, mo, d, h, mi, se) = ymd_hms(t);
    let utc = SYSTEMTIME {
        wYear: y as u16,
        wMonth: mo as u16,
        wDayOfWeek: 0,
        wDay: d as u16,
        wHour: h as u16,
        wMinute: mi as u16,
        wSecond: se as u16,
        wMilliseconds: 0,
    };
    // SAFETY: live SYSTEMTIME pointers; null zone selects the local time zone.
    let mut local: SYSTEMTIME = unsafe { std::mem::zeroed() };
    if unsafe { SystemTimeToTzSpecificLocalTime(std::ptr::null(), &utc, &mut local) } == 0 {
        return 0;
    }
    let days = days_from_civil(local.wYear as i64, local.wMonth as i64, local.wDay as i64);
    let lt = days * 86_400 + local.wHour as i64 * 3600 + local.wMinute as i64 * 60 + local.wSecond as i64;
    lt - t
}

#[cfg(not(windows))]
#[allow(clippy::useless_conversion, clippy::unnecessary_fallible_conversions)]
fn local_offset_at(t: i64) -> i64 {
    use std::ffi::{c_char, c_int, c_long};
    #[cfg(not(all(target_env = "musl", target_pointer_width = "32")))]
    type TimeT = c_long;
    #[cfg(all(target_env = "musl", target_pointer_width = "32"))]
    type TimeT = i64;
    #[repr(C)]
    #[allow(dead_code)]
    struct Tm {
        fields: [c_int; 9],
        gmtoff: c_long,
        zone: *const c_char,
    }
    unsafe extern "C" {
        fn localtime_r(t: *const TimeT, out: *mut Tm) -> *mut Tm;
    }
    let Some(tt) = TimeT::try_from(t).ok() else {
        return 0;
    };
    let mut tm = Tm { fields: [0; 9], gmtoff: 0, zone: std::ptr::null() };
    // SAFETY: live C-compatible pointers; only nullness of return value is checked.
    if unsafe { localtime_r(&tt, &mut tm) }.is_null() {
        return 0;
    }
    i64::from(tm.gmtoff)
}

/// Human relative age ("just now", "4 min ago", "3 h ago", "yesterday", "5 d ago", or local date).
pub fn ago(then: i64, now: i64) -> String {
    let d = (now - then).max(0);
    if d < 45 {
        return "just now".into();
    }
    let min = ((d + 30) / 60).max(1);
    if min < 60 {
        return format!("{min} min ago");
    }
    let h = (d + 1800) / 3600;
    if h < 24 {
        return format!("{h} h ago");
    }
    if d < 2 * 86_400 {
        return "yesterday".into();
    }
    let days = (d + 43_200) / 86_400;
    if days < 14 {
        return format!("{days} d ago");
    }
    calendar_date(then, local_offset_at(then))
}

fn calendar_date(t: i64, offset: i64) -> String {
    const MONTHS: [&str; 12] =
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let (y, m, dd) = civil_from_days((t + offset).div_euclid(86_400));
    format!("{} {dd}, {y}", MONTHS[(m - 1) as usize])
}

/// [`ago`] showing exact seconds under a minute (for live run elapsed displays).
pub fn ago_live(then: i64, now: i64) -> String {
    match (now - then).max(0) {
        d @ 0..60 => format!("{d} s ago"),
        _ => ago(then, now),
    }
}

/// Compact duration: "42s", "12m 05s", "3h 20m".
pub fn duration(secs: f64) -> String {
    let s = secs.max(0.0).round() as i64;
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{}h {:02}m", s / 3600, s / 60 % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_live_runs_start_reads_like_its_elapsed_clock() {
        assert_eq!(ago_live(100, 135), "35 s ago");
        assert_eq!(ago(100, 135), "just now");
        assert_eq!(ago_live(100, 190), "2 min ago");
    }

    #[test]
    fn round_trip() {
        let t = parse("2026-11-08T06:00:00Z").unwrap();
        assert_eq!(format(t), "2026-11-08T06:00:00Z");
        assert_eq!(parse("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(parse("2026-11-08T07:00:00+01:00"), Some(t));
        assert_eq!(parse("2026-11-08T06:00:00.250Z"), Some(t));
        assert_eq!(parse("nope"), None);
    }

    #[test]
    fn humanised() {
        assert_eq!(ago(0, 10), "just now");
        assert_eq!(ago(0, 600), "10 min ago");
        assert_eq!(ago(0, 7200), "2 h ago");
        assert_eq!(duration(1840.0), "30m 40s");
        assert_eq!(duration(12_000.0), "3h 20m");
    }

    #[test]
    fn ages_round_like_studio() {
        let (h, day) = (3600, 86_400);
        let now = parse("2026-11-15T12:00:00Z").unwrap();
        assert_eq!(ago(now - (5 * day + 22 * h), now), "6 d ago");
        assert_eq!(ago(now - (h + 40 * 60), now), "2 h ago");
        assert_eq!(ago(now - (59 * 60 + 40), now), "1 h ago");
        assert_eq!(ago(now - (23 * h + 45 * 60), now), "yesterday");
        assert_eq!(ago(now - 30 * h, now), "yesterday");
        assert_eq!(ago(now - 2 * day, now), "2 d ago");
        assert_eq!(ago(now - 10 * day, now), "10 d ago");
        let old = ago(now - (13 * day + 13 * h), now);
        assert!(old.starts_with("Nov ") && old.ends_with(", 2026"), "{old}");
    }

    #[test]
    fn an_old_date_is_the_local_calendar_date() {
        let h = 3600;
        let late = parse("2026-11-01T23:30:00Z").unwrap();
        let early = parse("2026-11-02T04:00:00Z").unwrap();
        assert_eq!(calendar_date(late, 9 * h), "Nov 2, 2026");
        assert_eq!(calendar_date(late, 0), "Nov 1, 2026");
        assert_eq!(calendar_date(early, -8 * h), "Nov 1, 2026");
        assert_eq!(calendar_date(early, 0), "Nov 2, 2026");
        assert_eq!(calendar_date(parse("2027-01-01T02:00:00Z").unwrap(), -5 * h), "Dec 31, 2026");
        let off = local_offset_at(early);
        assert!(off % 900 == 0 && off.abs() <= 14 * h, "{off}");
        assert_eq!(ago(early, early + 30 * 86_400), calendar_date(early, off));
    }

    #[test]
    fn deadlines_name_the_date_only_on_another_day() {
        let now = parse("2026-11-08T07:30:00Z").unwrap();
        let today = local_deadline(now, now);
        assert!(today.len() == 5 && today.as_bytes()[2] == b':', "{today}");
        assert_eq!(local_deadline(now + 3 * 86_400, now), local_datetime(now + 3 * 86_400));
    }
}
