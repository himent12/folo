//! One error-code vocabulary (`folo_api::codes`): every code the CLI, the server and the MCP server construct is
//! listed there, and the CLI exits with the listed exit code for it.

use std::path::{Path, PathBuf};

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

fn literal_codes<'a>(text: &'a str, prefix: &str) -> Vec<(&'a str, &'a str)> {
    let (mut out, mut rest) = (Vec::new(), text);
    while let Some(i) = rest.find(prefix) {
        rest = &rest[i + prefix.len()..];
        let variant_end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(rest.len());
        let Some(after) = rest[variant_end..].trim_start().strip_prefix(',') else { continue };
        let Some(lit) = after.trim_start().strip_prefix('"') else { continue };
        let Some(end) = lit.find('"') else { continue };
        let code = &lit[..end];
        if !code.is_empty() && code.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
            out.push((&rest[..variant_end], code));
        }
    }
    out
}

fn check_cli_code(file: &Path, code: &str, exit: u8) {
    let entry =
        folo_api::codes::find(code).unwrap_or_else(|| panic!("{}: `{code}` not in CODES", file.display()));
    assert_eq!(exit, entry.exit, "{}: `{code}` exits {exit}, vocabulary says {}", file.display(), entry.exit);
}

fn helper_codes<'a>(file: &Path, text: &'a str, name: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut offset = 0;
    while let Some(rel) = text[offset..].find(name) {
        let start = offset + rel;
        let after_name = start + name.len();
        offset = after_name;
        if start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_') {
            continue;
        }
        let line_start = text[..start].rfind('\n').map_or(0, |i| i + 1);
        if text[line_start..start].trim_start().starts_with("//") {
            continue;
        }
        let Some(after_paren) = text[after_name..].trim_start().strip_prefix('(') else { continue };
        let before = text[..start].trim_end();
        if before.ends_with("fn")
            && before
                .as_bytes()
                .get(before.len().wrapping_sub(3))
                .is_none_or(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        {
            continue;
        }
        let lit = after_paren.trim_start().strip_prefix('"').unwrap_or_else(|| {
            panic!("{}: `{name}(...)` must pass a string literal error code", file.display())
        });
        let end = lit
            .find('"')
            .unwrap_or_else(|| panic!("{}: unterminated string literal in `{name}(...)`", file.display()));
        out.push(&lit[..end]);
    }
    out
}

#[test]
fn every_error_code_is_in_the_shared_vocabulary() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let bench_mod = std::fs::read_to_string(crates.join("folo-cli/src/bench/mod.rs")).unwrap();
    for (helper, variant) in [("rt_err", "ExitCode::Runtime"), ("not_found_err", "ExitCode::NotFound")] {
        let sig = format!("fn {helper}(");
        let start = bench_mod.find(&sig).unwrap_or_else(|| panic!("missing `{sig}` in bench/mod.rs"));
        let body_end = bench_mod[start..].find('}').unwrap();
        assert!(
            bench_mod[start..start + body_end].contains(variant),
            "bench/mod.rs `{helper}` must construct `{variant}`"
        );
    }

    let mut files = Vec::new();
    for c in ["folo-cli", "folo-server", "folo-mcp"] {
        rust_files(&crates.join(c).join("src"), &mut files);
    }
    assert!(files.len() > 20);
    let (mut seen, mut helper_seen) = (0, 0);
    for f in &files {
        let text = std::fs::read_to_string(f).unwrap();
        for (variant, code) in literal_codes(&text, "ExitCode::") {
            let exit = match variant {
                "Runtime" => 1,
                "Usage" => 2,
                "NotFound" => 3,
                "NotImplemented" => 4,
                other => panic!("{}: unexpected ExitCode::{other}", f.display()),
            };
            check_cli_code(f, code, exit);
            seen += 1;
        }
        for (helper, exit) in [("rt_err", 1), ("not_found_err", 3)] {
            for code in helper_codes(f, &text, helper) {
                check_cli_code(f, code, exit);
                seen += 1;
                helper_seen += 1;
            }
        }
        for (_, code) in literal_codes(&text, "StatusCode::") {
            assert!(
                folo_api::codes::find(code).is_some(),
                "{}: `{code}` not in folo_api::codes",
                f.display()
            );
            seen += 1;
        }
    }
    assert!(seen > 50, "the scan found {seen} codes");
    assert!(helper_seen >= 45, "the helper scan found {helper_seen} codes");
    for what in ["dataset", "image", "model", "run", "label_job", "path", "device"] {
        assert_eq!(folo_api::codes::exit_code(&format!("{what}_not_found")), 3, "{what}");
    }
    for code in [
        "invalid_config",
        "invalid_dataset",
        "data_error",
        "io_error",
        "invalid_weights",
        "internal",
        "not_implemented",
        "not_supported",
        "device_not_found",
        "training_failed",
        "gpu_out_of_memory",
    ] {
        assert!(folo_api::codes::find(code).is_some(), "{code}");
    }
}
