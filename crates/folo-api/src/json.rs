//! JSON presentation helpers shared by the CLI's `--json` records and the MCP results: floats without f32 → f64
//! noise and paths with `/` separators (quoted where needed in a command the user may paste: [`cli_command`]).

use std::path::Path;

use serde::Serialize;
use serde_json::Value;

/// What PowerShell (`"` `$` `` ` `` and the typographic double quotes, which it reads as `"`), cmd (`%`, `!` with
/// delayed expansion) or a POSIX shell (`$` `` ` `` `\`, `!` when interactive) changes inside double quotes.
const UNQUOTABLE: &str = "\"$`%!\\\u{201C}\u{201D}\u{201E}\u{201F}\u{2033}";

/// serde `deserialize_with` for an optional `f64` that must read back as the very value written (`Run.resolved`'s EMA
/// pair): the JSON number parsed by `f64::from_str`, which rounds correctly, not by serde_json's fast path, which can
/// land one ulp off a 17-digit decimal (`0.9090909090909091`). A number that overflows to infinity is refused.
pub fn exact_opt_f64<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    use serde::Deserialize as _;
    let raw = Option::<Box<serde_json::value::RawValue>>::deserialize(d)?;
    raw.map(|r| match r.get().parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(serde::de::Error::custom(format!("{} is not a finite number", r.get()))),
    })
    .transpose()
}

/// `v` as a JSON value whose floats read as they were stored ([`clean_floats`]).
pub fn to_value<T: Serialize + ?Sized>(v: &T) -> serde_json::Result<Value> {
    let mut v = serde_json::to_value(v)?;
    clean_floats(&mut v);
    Ok(v)
}

/// Rewrites every number that is an `f32` widened to `f64` as the shortest decimal of that `f32`, so
/// `0.009999999776482582` (the `f32` 0.01 through `serde_json::to_value` or `json!`) reads `0.01` again and a box
/// coordinate `207.92527770996094` reads `207.92528`. Numbers that are not exactly an `f32` (genuine `f64`s such
/// as durations) are left alone; one that is changes by less than half an `f32` step.
pub fn clean_floats(v: &mut Value) {
    match v {
        Value::Number(n) if n.is_f64() => {
            if let Some(x) = n.as_f64()
                && let f = x as f32
                && f.is_finite()
                && f as f64 == x
                && let Some(clean) = decimal_f32(f)
                && clean != x
                && let Some(num) = serde_json::Number::from_f64(clean)
            {
                *n = num;
            }
        }
        Value::Array(a) => a.iter_mut().for_each(clean_floats),
        Value::Object(o) => o.values_mut().for_each(clean_floats),
        _ => {}
    }
}

/// Match `f.to_string().parse::<f64>()` without allocating a string for every box coordinate.
fn decimal_f32(f: f32) -> Option<f64> {
    use std::io::Write;

    // Below 2^24 every integer is distinct in f32. Above it even an integral value can
    // have a shorter decimal representation that parses to a different f64.
    if f.abs() < 16_777_216.0 && f.trunc() == f {
        return Some(f64::from(f));
    }
    // Even the smallest negative subnormal fits (sign, "0.", 44 zeros and a digit).
    let mut bytes = [0; 64];
    let mut rest = bytes.as_mut_slice();
    write!(rest, "{f}").ok()?;
    let unused = rest.len();
    std::str::from_utf8(&bytes[..bytes.len() - unused]).ok()?.parse().ok()
}

/// A path as FOLO reports it in JSON: `/` separators (Windows accepts them) and no `\\?\` verbatim prefix.
pub fn path(p: impl AsRef<Path>) -> String {
    let s = p.as_ref().to_string_lossy();
    let s = s
        .strip_prefix(r"\\?\UNC\")
        .map(|rest| format!(r"\\{rest}"))
        .unwrap_or_else(|| s.strip_prefix(r"\\?\").unwrap_or(&s).to_string());
    if cfg!(windows) { s.replace('\\', "/") } else { s }
}

/// A command FOLO prints for the user to paste (`folo train --resume {checkpoint}`): each `{name}` in `template` is
/// that name's path in `paths` ([`path`]), bare when it holds only ASCII letters, digits and `-_./:`, else in double
/// quotes, which PowerShell, cmd and POSIX shells all read as one argument. A path that one of those shells changes
/// inside double quotes (`UNQUOTABLE`, or a control character) is never put in the command: `<name>` stands in its
/// place, and a sentence after the command gives the path as it is, for the user to quote for their shell. A `{name}`
/// without a path also prints `<name>`. `template` is FOLO's own text: a path in it could hold a `{name}`.
pub fn cli_command(template: &str, paths: &[(&str, &Path)]) -> String {
    let (mut line, mut notes, mut rest) = (String::new(), String::new(), template);
    while let Some((before, after)) = rest.split_once('{')
        && let Some((name, after)) = after.split_once('}')
    {
        line.push_str(before);
        let p = paths.iter().find(|(n, _)| *n == name).map(|(_, p)| path(p));
        match p.as_deref().and_then(quote_path) {
            Some(quoted) => line.push_str(&quoted),
            None => {
                line.push_str(&format!("<{name}>"));
                if let Some(p) = p {
                    notes.push_str(&format!(
                        ". In place of <{name}>, paste this path quoted for your shell: {p}"
                    ));
                }
            }
        }
        rest = after;
    }
    line + rest + &notes
}

/// A path already written as FOLO writes it ([`path`]; a server's path as the API gives it) as one argument of a
/// command to paste, by [`cli_command`]'s rule: bare when it holds only ASCII letters, digits and `-_./:`, else in
/// double quotes; `None` when one of the shells would change it inside them (`UNQUOTABLE`, a control character), for
/// the caller to show the path as it is instead. The path is taken verbatim: a `\` in it (a POSIX name) is kept.
pub fn quote_path(p: &str) -> Option<String> {
    if !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_./:".contains(c)) {
        Some(p.to_string())
    } else if !p.chars().any(|c| UNQUOTABLE.contains(c) || c.is_control()) {
        Some(format!("\"{p}\""))
    } else {
        None
    }
}

/// A duration in milliseconds as FOLO reports it: rounded to 0.1 µs, so a sum of stage times reads `10.5163` rather
/// than `10.516300000000001`. Timers are not that precise anyway.
pub fn round_ms(ms: f64) -> f64 {
    if ms.is_finite() { (ms * 1e4).round() / 1e4 } else { ms }
}

/// `#[serde(serialize_with = ...)]` for millisecond fields: [`round_ms`].
pub fn serialize_ms<S: serde::Serializer>(ms: &f64, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_f64(round_ms(*ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn clean_floats_matches_display_across_f32_exponents() {
        // Signed zero, subnormals, adjacent powers of two, integral values beyond 2^24 and extrema.
        for exponent in 0..255u32 {
            for mantissa in [0, 1, 0x15_5555, 0x40_0001, 0x7f_ffff] {
                let v = f32::from_bits(exponent << 23 | mantissa);
                for f in [v, -v] {
                    let mut value = json!(f);
                    clean_floats(&mut value);
                    let want = f.to_string().parse::<f64>().unwrap();
                    assert_eq!(value.as_f64().unwrap().to_bits(), want.to_bits(), "{f}");
                }
            }
        }
    }

    #[test]
    fn floats_and_milliseconds_clean_noise() {
        for (raw, want) in [
            (10.516300000000001, 10.5163),
            (0.6174000000000001, 0.6174),
            (81.48469999999999, 81.4847),
            (0.000_04, 0.0),
        ] {
            assert_eq!(round_ms(raw), want);
        }
        assert!(round_ms(f64::NAN).is_nan());
        let (a, b, c) = (10.5163, 3.3925, 0.1 + 0.2);
        let t = crate::Timing { preprocess_ms: a, inference_ms: b, postprocess_ms: c, total_ms: a + b + c };
        assert_eq!(
            serde_json::to_string(&t).unwrap(),
            r#"{"preprocess_ms":10.5163,"inference_ms":3.3925,"postprocess_ms":0.3,"total_ms":14.2088}"#
        );
        let v = crate::ValTiming { total_s: 0.4, per_image_ms: 4.3 * 3.0 };
        assert_eq!(serde_json::to_string(&v).unwrap(), r#"{"total_s":0.4,"per_image_ms":12.9}"#);

        let v = to_value(
            &json!({ "lr0": 0.01f32, "hsv": [0.015f32, 0.7f32], "x": 207.925_28f32, "half": 0.5f32 }),
        )
        .unwrap();
        assert_eq!(v.to_string(), r#"{"lr0":0.01,"hsv":[0.015,0.7],"x":207.92528,"half":0.5}"#);
        let v = to_value(&json!({ "s": 31.2f64, "third": 1.0f64 / 3.0, "n": 7, "big": 1e300 })).unwrap();
        assert_eq!(
            (&v["s"], &v["third"], &v["n"], &v["big"]),
            (&json!(31.2), &json!(1.0f64 / 3.0), &json!(7), &json!(1e300))
        );
    }

    #[test]
    fn paths_and_cli_command_quoting() {
        assert_eq!(path("runs/a/weights/best.folo"), "runs/a/weights/best.folo");
        if cfg!(windows) {
            for (raw, want) in [
                (r"runs\shapes-n\weights/best.folo", "runs/shapes-n/weights/best.folo"),
                (r"\\?\D:\data\x", "D:/data/x"),
                (r"\\?\UNC\server\share\x", "//server/share/x"),
            ] {
                assert_eq!(path(raw), want);
            }
        }
        let cmd = |p: &str| cli_command("folo dataset stats {data}", &[("data", Path::new(p))]);
        let arg = |p: &str| cmd(p).strip_prefix("folo dataset stats ").unwrap().to_string();
        for bare in ["D:/data/shapes-n_2.folo", "C:/", "//server/share/x", "runs/a.b:c"] {
            assert_eq!(arg(bare), bare);
        }
        for (p, quoted) in [
            ("runs/run with space/stop café", "\"runs/run with space/stop café\""),
            ("D:/a,b;c&d(e)#f~g=h", "\"D:/a,b;c&d(e)#f~g=h\""),
            ("'lead/it's", "\"'lead/it's\""),
            ("//server/share/a b", "\"//server/share/a b\""),
            ("{data}/x", "\"{data}/x\""),
            ("", "\"\""),
        ] {
            assert_eq!(arg(p), quoted);
        }
        if cfg!(windows) {
            for (raw, want) in [
                (r"C:\Users\a b\x", "\"C:/Users/a b/x\""),
                (r"\\server\share\a b", "\"//server/share/a b\""),
                (r"C:\", "C:/"),
            ] {
                assert_eq!(arg(raw), want);
            }
        }
        for c in
            ['"', '$', '`', '%', '!', '\u{201C}', '\u{201D}', '\u{201E}', '\u{201F}', '\u{2033}', '\n', '\t']
                .into_iter()
                .chain((!cfg!(windows)).then_some('\\'))
        {
            let p = format!("D:/a{c}PROBE{c}b");
            assert_eq!(
                cmd(&p),
                format!(
                    "folo dataset stats <data>. In place of <data>, paste this path quoted for your shell: {p}"
                ),
                "{c:?}"
            );
        }
        for (raw, want) in [
            ("D:/data/shapes", Some("D:/data/shapes")),
            ("D:/my data", Some("\"D:/my data\"")),
            (r"/data/set\blue", None),
            ("D:/a$b", None),
        ] {
            assert_eq!(quote_path(raw).as_deref(), want);
        }
        assert_eq!(
            cli_command(
                "start: folo train --model {model} --data {dataset}",
                &[("model", Path::new("runs/a$b/best.folo")), ("dataset", Path::new("D:/data/my set"))]
            ),
            "start: folo train --model <model> --data \"D:/data/my set\". In place of <model>, paste this path quoted for your shell: runs/a$b/best.folo"
        );
        assert_eq!(
            cli_command(
                "start: folo train --model {model} --data {dataset}",
                &[("model", Path::new("runs/a/best.folo"))]
            ),
            "start: folo train --model runs/a/best.folo --data <dataset>"
        );
    }
}
