//! WGSL rules that browsers enforce and naga does not, checked by the kernel tests without a GPU.
//!
//! Chrome compiles WGSL with Tint. A kernel can pass every native test and still be refused there, and the model
//! then falls back to the CPU. [`check`] parses and validates a shader with naga, then reports the errors of this
//! kind that our kernels have had:
//! - an infinite or NaN const-expression, such as `bitcast<f32>(0x7f800000u)` or `unpack2x16float(0x7c00u)`. A `let`
//!   operand makes it a run-time expression, which is allowed;
//! - a float literal outside the range of its type, which naga rounds to the largest finite value;
//! - operators that the grammar only mixes with parentheses: `a == b | c`, `a << 1u + b`, `a && b || c`.
//!
//! It does not repeat Tint's uniformity analysis. `tests/tint.mjs` runs Chrome itself over the dumped shaders.

use wgpu::naga::{
    Expression, Function, Handle, Literal, MathFunction, Module, ScalarKind, Span,
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};

/// Violations of the rules above, each with its source line, or naga's own error for a shader it refuses.
pub(crate) fn check(src: &str) -> Result<Vec<String>, String> {
    let module = wgsl::parse_str(src).map_err(|e| e.emit_to_string(src))?;
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| e.emit_to_string(src))?;
    let mut out = const_nonfinite(&module, src);
    let toks = tokens(src);
    out.extend(literals_out_of_range(&toks));
    out.extend(mixed_operators(&toks));
    Ok(out)
}

/// The bits of `h` as 32-bit lanes when it is a const-expression. naga evaluates constant arithmetic itself but
/// leaves `bitcast` alone, and it names the value of every `let`.
fn const_lanes(m: &Module, f: &Function, h: Handle<Expression>) -> Option<Vec<u32>> {
    if f.named_expressions.contains_key(&h) {
        return None;
    }
    match f.expressions[h] {
        Expression::Constant(c) => global_lanes(m, m.constants[c].init),
        ref e => lanes_of(e, |h| const_lanes(m, f, h)),
    }
}

fn global_lanes(m: &Module, h: Handle<Expression>) -> Option<Vec<u32>> {
    match m.global_expressions[h] {
        Expression::Constant(c) => global_lanes(m, m.constants[c].init),
        ref e => lanes_of(e, |h| global_lanes(m, h)),
    }
}

fn lanes_of(e: &Expression, get: impl Fn(Handle<Expression>) -> Option<Vec<u32>>) -> Option<Vec<u32>> {
    match *e {
        Expression::Literal(Literal::U32(v)) => Some(vec![v]),
        Expression::Literal(Literal::I32(v)) => Some(vec![v as u32]),
        Expression::Splat { value, .. } => get(value),
        Expression::Compose { ref components, .. } => {
            components.iter().map(|&c| get(c)).collect::<Option<Vec<_>>>().map(|v| v.concat())
        }
        _ => None,
    }
}

fn const_nonfinite(m: &Module, src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut report = |span: Span, what: &str| {
        out.push(format!("line {}: {what}", span.location(src).line_number));
    };
    let bad_literal = |e: &Expression| matches!(e, Expression::Literal(Literal::F16(v)) if !v.is_finite());
    // Module constants need no check for `bitcast`, which naga refuses there.
    for (h, _) in m.global_expressions.iter().filter(|(_, e)| bad_literal(e)) {
        report(m.global_expressions.get_span(h), "constant outside the range of f16");
    }
    let functions = m.functions.iter().map(|(_, f)| f).chain(m.entry_points.iter().map(|e| &e.function));
    for f in functions {
        for (h, e) in f.expressions.iter() {
            if bad_literal(e) {
                report(f.expressions.get_span(h), "constant outside the range of f16");
            }
            let (arg, finite): (_, fn(u32) -> bool) = match *e {
                Expression::As { expr, kind: ScalarKind::Float, convert: None } => {
                    (expr, |b| f32::from_bits(b).is_finite())
                }
                Expression::Math { fun: MathFunction::Unpack2x16float, arg, .. } => (arg, |b| {
                    [b as u16, (b >> 16) as u16].iter().all(|&b| half::f16::from_bits(b).is_finite())
                }),
                _ => continue,
            };
            if !const_lanes(m, f, arg).unwrap_or_default().into_iter().all(finite) {
                report(f.expressions.get_span(h), "infinite or NaN const-expression");
            }
        }
    }
    out
}

/// A token and the byte offset it starts at. `>` is always one token (see [`mixed_operators`]).
#[derive(Clone, Copy)]
struct Tok<'a> {
    text: &'a str,
    at: usize,
    line: usize,
}

impl Tok<'_> {
    fn is_number(&self) -> bool {
        self.text.trim_start_matches('.').starts_with(|c: char| c.is_ascii_digit())
    }

    /// Whether an expression can end here, so that a following `-`, `*` or `&` is a binary operator.
    fn ends_operand(&self) -> bool {
        let word = self.text.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_');
        self.is_number()
            || matches!(self.text, ")" | "]")
            || (word && !matches!(self.text, "return" | "case"))
    }
}

fn tokens(src: &str) -> Vec<Tok<'_>> {
    const LONG: [&str; 17] = [
        "<<=", "<<", "<=", "==", "!=", "&&", "||", "->", "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
    ];
    let (b, mut out, mut i, mut line) = (src.as_bytes(), Vec::new(), 0, 1);
    let run = |from: usize, ok: &dyn Fn(usize) -> bool| (from..b.len()).find(|&j| !ok(j)).unwrap_or(b.len());
    while i < b.len() {
        let rest = &src[i..];
        let end = if rest.starts_with("//") {
            i += rest.find('\n').unwrap_or(rest.len());
            continue;
        } else if rest.starts_with("/*") {
            // Block comments nest.
            let mut depth = 0;
            while i < b.len() {
                let (open, close) = (b[i..].starts_with(b"/*"), b[i..].starts_with(b"*/"));
                line += usize::from(b[i] == b'\n');
                i += if open || close { 2 } else { 1 };
                depth += i32::from(open) - i32::from(close);
                if depth == 0 {
                    break;
                }
            }
            continue;
        } else if b[i].is_ascii_whitespace() {
            line += usize::from(b[i] == b'\n');
            i += 1;
            continue;
        } else if b[i].is_ascii_digit() || (b[i] == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let hex = rest.starts_with("0x") || rest.starts_with("0X");
            run(i, &|j| {
                b[j].is_ascii_alphanumeric()
                    || b[j] == b'.'
                    || (!hex && matches!(b[j], b'+' | b'-') && matches!(b[j - 1], b'e' | b'E'))
            })
        } else if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            run(i, &|j| b[j].is_ascii_alphanumeric() || b[j] == b'_')
        } else {
            let ch = rest.chars().next().map_or(1, char::len_utf8);
            i + LONG.iter().find(|op| rest.starts_with(**op)).map_or(ch, |op| op.len())
        };
        out.push(Tok { text: &src[i..end], at: i, line });
        i = end;
    }
    out
}

fn literals_out_of_range(toks: &[Tok<'_>]) -> Vec<String> {
    let decimal =
        toks.iter().filter(|t| t.is_number() && !t.text.starts_with("0x") && !t.text.starts_with("0X"));
    decimal
        .filter(|t| {
            let max = if t.text.ends_with('h') { f64::from(half::f16::MAX) } else { f64::from(f32::MAX) };
            let digits = t.text.trim_end_matches(['f', 'h', 'i', 'u']);
            digits.parse::<f64>().is_ok_and(|v| v > max)
        })
        .map(|t| format!("line {}: literal {} is outside the range of its type", t.line, t.text))
        .collect()
}

/// Marks the tokens of template lists (`vec4<f32>`, `array<vec4<u32>, 4>`) as the WGSL specification finds them.
fn template_tokens(toks: &[Tok<'_>]) -> Vec<bool> {
    let (mut inside, mut open, mut depth) = (vec![false; toks.len()], Vec::<(usize, u32)>::new(), 0u32);
    for (i, t) in toks.iter().enumerate() {
        match t.text {
            "<" if i > 0 && toks[i - 1].ends_operand() && !toks[i - 1].is_number() => open.push((i, depth)),
            ">" if open.last().is_some_and(|o| o.1 == depth) => {
                let from = open.pop().map_or(i, |o| o.0);
                inside[from..=i].fill(true);
            }
            "(" | "[" => depth += 1,
            ")" | "]" => {
                open.retain(|o| o.1 < depth);
                depth = depth.saturating_sub(1);
            }
            "&&" | "||" => open.retain(|o| o.1 < depth),
            ";" | "{" | "}" | ":" | "=" => {
                open.clear();
                depth = 0;
            }
            _ => {}
        }
    }
    inside
}

/// Expressions that mix binary operators the grammar keeps apart. Parentheses, brackets, commas and statements
/// each start a new expression.
fn mixed_operators(toks: &[Tok<'_>]) -> Vec<String> {
    let inside = template_tokens(toks);
    let plain: Vec<Tok<'_>> = toks.iter().zip(&inside).filter(|(_, t)| !**t).map(|(t, _)| *t).collect();
    let (mut out, mut stack, mut ops) = (Vec::new(), Vec::new(), Vec::<&str>::new());
    let mut close = |ops: &mut Vec<&str>, line: usize| {
        if let Some((a, b)) = conflict(ops) {
            out.push(format!("line {line}: `{a}` and `{b}` need parentheses"));
        }
        ops.clear();
    };
    let mut i = 0;
    while i < plain.len() {
        let t = plain[i];
        let next = plain.get(i + 1).filter(|n| t.text == ">" && n.at == t.at + 1).map(|n| n.text);
        // `>` was split so that `vec4<vec2<f32>>` closes two lists.
        let op = match next {
            Some(">") => ">>",
            Some("=" | "==") => ">=",
            _ => t.text,
        };
        match op {
            "(" | "[" => stack.push(std::mem::take(&mut ops)),
            ")" | "]" => {
                close(&mut ops, t.line);
                ops = stack.pop().unwrap_or_default();
            }
            "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "&&" | "||" | "<<" | ">>" | "==" | "!=" | "<"
            | "<=" | ">" | ">="
                if i > 0 && plain[i - 1].ends_operand() =>
            {
                ops.push(op);
            }
            "," | ";" | "{" | "}" | ":" | "=" | "return" => close(&mut ops, t.line),
            s if s.len() > 1 && s.ends_with('=') => close(&mut ops, t.line),
            _ => {}
        }
        i += if matches!(op, ">>" | ">=") { 2 } else { 1 };
    }
    out
}

/// The first two operators of one expression that may not meet without parentheses.
fn conflict<'a>(ops: &[&'a str]) -> Option<(&'a str, &'a str)> {
    let other = |ops: &[&'a str], op: &'a str| ops.iter().find(|o| **o != op).map(|o| (op, *o));
    if let Some(&bit) = ops.iter().find(|o| matches!(**o, "&" | "|" | "^")) {
        return other(ops, bit);
    }
    if ops.contains(&"&&") && ops.contains(&"||") {
        return Some(("&&", "||"));
    }
    let relational = |o: &&str| matches!(*o, "==" | "!=" | "<" | "<=" | ">" | ">=");
    for term in ops.split(|o| matches!(*o, "&&" | "||")) {
        let mut rel = term.iter().copied().filter(|o| relational(o));
        if let (Some(a), Some(b)) = (rel.next(), rel.next()) {
            return Some((a, b));
        }
        for side in term.split(|o| relational(o)) {
            if let Some(k) = side.iter().position(|o| matches!(*o, "<<" | ">>"))
                && side.len() > 1
            {
                return Some((side[k], side[usize::from(k == 0)]));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::check;

    fn found(body: &str) -> Vec<String> {
        found_in("", body)
    }

    fn found_in(module: &str, body: &str) -> Vec<String> {
        check(&shader(module, body)).unwrap_or_else(|e| panic!("{module} {body}: {e}"))
    }

    fn shader(module: &str, body: &str) -> String {
        format!(
            "enable f16;\nconst B: u32 = 0x7fc00000u;\n{module}\n@compute @workgroup_size(1)\nfn main() {{ {body} }}"
        )
    }

    /// Every verdict here is the one Chrome 159 gives.
    #[test]
    fn agrees_with_chrome_on_what_naga_lets_through() {
        let refused = [
            "var x = bitcast<f32>(0x7f800000u);",
            "var x = bitcast<f32>(B);",
            "var x = bitcast<f32>((0xffu << 23u) | 1u);",
            "var x = bitcast<vec4<f32>>(vec4<u32>(0xff800000u));",
            "var x = bitcast<vec2<f32>>(vec2<u32>(0u, 0x7f800000u));",
            "var x = unpack2x16float(0x00007c00u);",
            "var x = unpack2x16float(0xfe000000u).y;",
            "var x = -3.40282347e38;",
            "var u = 3u; var b = u == 0u | u > 4u;",
            "var u = 3u; let b = (vec2<u32>(u) == vec2<u32>(0u) | vec2<bool>(true));",
            "var u = 3u; let b = u << 1u + u;",
            "var u = 3u; let b = u & 1u + u;",
            "var u = 3u; let b = u > 1u && u < 4u || u == 9u;",
        ];
        for body in refused {
            assert_eq!(found(body).len(), 1, "{body}: {:?}", found(body));
        }
        let accepted = [
            "let bits = 0x7f800000u; var x = bitcast<f32>(bits);",
            "var u = 3u; var x = bitcast<f32>(u | 0x7f800000u);",
            "var x = bitcast<vec4<f32>>(vec4<u32>(0x7f000000u));",
            "var x = unpack2x16float(0x7bff3c00u);",
            "var u = 0x7c00u; var x = unpack2x16float(u);",
            "var x = -3.4028234663852886e38; var y = 65504.0h; var z = 1e-60;",
            "var u = 3u; let b = (u == 0u) | (u > 4u);",
            "var u = 3u; let b = u >= 1u && (u >> 1u) + 2u <= u << 2u;",
            "var u = 3u; let b = u + 2u * u - 1u > u % 7u;",
            "var a: array<vec2<u32>, 4>; for (var i = 0u; i < 4u; i++) { a[(i & 1u) | (2u >> 1u)] = vec2<u32>(i); }",
            "var i = 3; let j = -i * -2; i -= 1; i = i & -i; if (!(i < j)) { return; }",
        ];
        for body in accepted {
            assert_eq!(found(body), Vec::<String>::new(), "{body}");
        }
    }

    #[test]
    fn checks_module_constants_and_skips_comments() {
        for body in ["", "var x = C;"] {
            let errors = found_in("const C: f16 = f16(70000.0f);", body);
            assert_eq!(errors, ["line 3: constant outside the range of f16"], "{body}");
        }
        // naga refuses these itself, so they need no rule here.
        for (module, body) in [
            ("const C: f32 = bitcast<f32>(0x7f800000u);", ""),
            ("const C: f16 = 65520.0;", ""),
            ("", "var x: vec2<f16> = bitcast<vec2<f16>>(0x7c00u);"),
        ] {
            assert!(check(&shader(module, body)).is_err(), "{module} {body}");
        }
        let comment = "/* a == b | c; 3.5e38\n/* nested */ x << 1u + y */";
        assert_eq!(found(&format!("{comment} var x = 1.0;")), Vec::<String>::new());
        let after = found(&format!("{comment} var x = -3.40282347e38;"));
        assert_eq!(after, ["line 6: literal 3.40282347e38 is outside the range of its type"]);
    }
}
