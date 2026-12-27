//! `folo cloud`: cloud providers, connections, offers and instances (`docs/CLI.md`, `docs/CLOUD.md`) on the data
//! dir through `folo_server::cloud`. Secrets come from env, file (`file:PATH`), or stdin (`-`), never from the command line.

use std::collections::BTreeMap;
use std::io::{BufRead, Read};

const MAX_SECRET_BYTES: u64 = 1024 * 1024;

use folo_api::{CloudConnection, CloudInstance, CloudOffer, CloudProvider, ConnectCloud};
use folo_server::cloud::Cloud;
use serde::Serialize;
use serde_json::json;

use crate::cli::{CloudCommand, CloudConnectArgs, CloudDirArgs};
use crate::output::{CliError, ExitCode, Out};

fn emit<T: Serialize>(items: &[T], out: Out, render: impl FnOnce(&[T], Out)) {
    for item in items {
        out.record(item);
    }
    render(items, out);
}

pub fn run(cmd: CloudCommand, out: Out) -> Result<(), CliError> {
    match cmd {
        CloudCommand::Providers(dir) => emit(&open(&dir)?.providers(), out, providers_table),
        CloudCommand::Connect(args) => return connect(args, out),
        CloudCommand::Connections(dir) => {
            emit(&open(&dir)?.connections().map_err(api_error)?, out, connections_table)
        }
        CloudCommand::Check(args) => {
            let c = open(&args.dir)?.check(&args.id).map_err(api_error)?;
            emit(std::slice::from_ref(&c), out, connections_table);
        }
        CloudCommand::Disconnect(args) => {
            open(&args.dir)?.disconnect(&args.id).map_err(api_error)?;
            out.record(&json!({ "event": "disconnected", "id": args.id }));
            out.human(format!("disconnected {}", args.id));
        }
        CloudCommand::Offers(args) => {
            let list = open(&args.dir)?.offers(&args.connection, args.refresh).map_err(api_error)?;
            emit(&list.offers, out, offers_table);
        }
        CloudCommand::Instances(dir) => emit(&open(&dir)?.instances(), out, instances_table),
        CloudCommand::Terminate(args) => {
            let i = open(&args.dir)?.terminate(&args.id).map_err(api_error)?;
            emit(std::slice::from_ref(&i), out, instances_table);
        }
    }
    Ok(())
}

fn open(dir: &CloudDirArgs) -> Result<Cloud, CliError> {
    Ok(Cloud::open(&crate::data_dir(dir.data_dir.clone())?))
}

pub(crate) fn api_error(e: folo_server::error::Error) -> CliError {
    let err = CliError::new(ExitCode::of(&e.body.code), &e.body.code, e.body.message);
    match e.body.hint {
        Some(h) => err.hint(h),
        None => err,
    }
}

fn usage(message: impl Into<String>) -> CliError {
    crate::bench::usage_err(message).hint("see `folo cloud connect --help`")
}

fn pair<'a>(flag: &str, s: &'a str) -> Result<(&'a str, &'a str), CliError> {
    s.split_once('=').filter(|(k, _)| !k.trim().is_empty()).map(|(k, v)| (k.trim(), v)).ok_or_else(|| {
        match flag {
            // Never echo `--secret` input: it may be the secret itself.
            "--secret" => usage("--secret takes KEY=env:VAR, KEY=file:PATH, or KEY=-"),
            _ => usage(format!("{flag} takes KEY=VALUE, got `{s}`")),
        }
    })
}

fn check_secret_size(key: &str, label: &str, len: usize, exceed_verb: &str) -> Result<(), CliError> {
    if len as u64 > MAX_SECRET_BYTES {
        return Err(usage(format!("--secret {key}: {label} {exceed_verb} the 1 MiB secret size limit")));
    }
    Ok(())
}

fn finalize_secret(key: &str, label: &str, raw: String, exceed_verb: &str) -> Result<String, CliError> {
    check_secret_size(key, label, raw.len(), exceed_verb)?;
    let val = raw.trim_end_matches(['\r', '\n']).to_string();
    if val.trim().is_empty() {
        return Err(usage(format!("--secret {key}: {label} was empty")));
    }
    Ok(val)
}

fn secret(key: &str, source: &str, stdin_used: &mut bool) -> Result<String, CliError> {
    if let Some(var) = source.strip_prefix("env:") {
        return match std::env::var(var) {
            Ok(v) if !v.trim().is_empty() => Ok(v),
            _ => Err(usage(format!("--secret {key}: the environment variable {var} is not set"))),
        };
    }
    if let Some(path) = source.strip_prefix("file:") {
        if path.trim().is_empty() {
            return Err(usage(format!("--secret {key}: file:PATH requires a file path")));
        }
        let io_err = |e| {
            CliError::new(ExitCode::Runtime, "io_error", format!("reading --secret {key} file '{path}': {e}"))
        };
        let mut buf = Vec::new();
        std::fs::File::open(path)
            .map_err(io_err)?
            .take(MAX_SECRET_BYTES + 1)
            .read_to_end(&mut buf)
            .map_err(io_err)?;
        let label = format!("file '{path}'");
        check_secret_size(key, &label, buf.len(), "exceeds")?;
        let raw = String::from_utf8(buf).map_err(|e| {
            CliError::new(
                ExitCode::Runtime,
                "io_error",
                format!("--secret {key} file '{path}' is not UTF-8: {e}"),
            )
        })?;
        return finalize_secret(key, &label, raw, "exceeds");
    }
    if source == "-" {
        if std::mem::replace(stdin_used, true) {
            return Err(usage("only one --secret can be read from stdin"));
        }
        let mut line = String::new();
        std::io::stdin()
            .lock()
            .take(MAX_SECRET_BYTES + 1)
            .read_line(&mut line)
            .map_err(|e| CliError::new(ExitCode::Runtime, "io_error", format!("reading stdin: {e}")))?;
        return finalize_secret(key, "stdin", line, "exceeded");
    }
    Err(usage(format!(
        "--secret {key} takes env:VAR, file:PATH, or - (stdin), not the secret itself: a command line is visible \
         to other processes and kept in shell history"
    )))
}

fn connect(args: CloudConnectArgs, out: Out) -> Result<(), CliError> {
    let cloud = open(&args.dir)?;
    let provider = cloud.providers().into_iter().find(|p| p.id == args.provider);
    let mut values = BTreeMap::new();
    for s in &args.set {
        let (key, value) = pair("--set", s)?;
        if provider.as_ref().and_then(|p| p.fields.iter().find(|f| f.key == key)).is_some_and(|f| f.secret) {
            return Err(usage(format!(
                "`{key}` is a secret: pass it with --secret {key}=env:VAR, --secret {key}=file:PATH, or --secret {key}=-"
            )));
        }
        if values.insert(key.to_string(), value.to_string()).is_some() {
            return Err(usage(format!("`{key}` was given more than once")));
        }
    }
    let mut stdin_used = false;
    for s in &args.secret {
        let (key, source) = pair("--secret", s)?;
        if values.contains_key(key) {
            return Err(usage(format!("`{key}` was given more than once")));
        }
        values.insert(key.to_string(), secret(key, source, &mut stdin_used)?);
    }
    let c = cloud
        .connect(ConnectCloud { provider: args.provider, name: args.name, values })
        .map_err(api_error)?;
    emit(std::slice::from_ref(&c), out, connections_table);
    Ok(())
}

fn table(header: &[&str], rows: Vec<Vec<String>>) -> String {
    let mut widths: Vec<usize> = header.iter().map(|h| h.chars().count()).collect();
    for row in &rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }
    let line = |cells: Vec<String>| {
        cells
            .iter()
            .zip(&widths)
            .map(|(c, w)| format!("{c:<w$}"))
            .collect::<Vec<_>>()
            .join("  ")
            .trim_end()
            .to_string()
    };
    let mut out = vec![line(header.iter().map(|h| (*h).to_string()).collect())];
    out.extend(rows.into_iter().map(line));
    out.join("\n")
}

fn or_dash(v: Option<String>) -> String {
    v.unwrap_or_else(|| "-".into())
}

fn usd(v: Option<f64>) -> String {
    or_dash(v.map(|v| format!("${v:.2}")))
}

fn word<T: Serialize>(v: T) -> String {
    serde_json::to_value(v).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
}

fn field_word(f: &folo_api::CloudField) -> String {
    let w = if f.secret { format!("{} (secret)", f.key) } else { f.key.clone() };
    if f.required { w } else { format!("[{w}]") }
}

fn memory(bytes: u64) -> String {
    if bytes == 0 { "-".into() } else { format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64) }
}

fn providers_table(providers: &[CloudProvider], out: Out) {
    let rows = providers
        .iter()
        .map(|p| {
            vec![p.id.clone(), p.name.clone(), p.fields.iter().map(field_word).collect::<Vec<_>>().join(", ")]
        })
        .collect();
    out.human(table(&["ID", "NAME", "FIELDS"], rows));
}

fn connections_table(list: &[CloudConnection], out: Out) {
    out.human(connections_text(list));
}

fn connections_text(list: &[CloudConnection]) -> String {
    if list.is_empty() {
        return "no connections; make one with `folo cloud connect <provider>`".into();
    }
    let rows = list
        .iter()
        .map(|c| {
            let status = match &c.error {
                Some(e) => format!("{}: {e}", word(c.status)),
                None => word(c.status),
            };
            vec![
                c.id.clone(),
                c.provider.clone(),
                c.name.clone(),
                or_dash(c.account.clone()),
                usd(c.balance_usd),
                status,
            ]
        })
        .collect();
    let mut text = table(&["ID", "PROVIDER", "NAME", "ACCOUNT", "BALANCE", "STATUS"], rows);
    for c in list {
        if let Some(note) = &c.note {
            if list.len() == 1 {
                text.push_str(&format!("\nnote: {note}"));
            } else {
                text.push_str(&format!("\nnote ({}): {note}", c.id));
            }
        }
    }
    text
}

fn offers_table(offers: &[CloudOffer], out: Out) {
    let rows = offers
        .iter()
        .map(|o| {
            vec![
                o.id.clone(),
                o.gpu.clone(),
                memory(o.vram_bytes),
                or_dash(o.price_per_hour.map(|p| format!("${p:.2}/h"))),
                word(o.availability),
            ]
        })
        .collect();
    out.human(table(&["OFFER", "GPU", "MEMORY", "PRICE", "AVAILABILITY"], rows));
}

fn instances_table(list: &[CloudInstance], out: Out) {
    if list.is_empty() {
        out.human("no instances");
        return;
    }
    let rows = list
        .iter()
        .map(|i| {
            let status = match &i.error {
                Some(e) => format!("{} ({e})", word(i.status)),
                None => word(i.status),
            };
            vec![
                i.id.clone(),
                or_dash(i.run_id.clone()),
                i.offer.gpu.clone(),
                usd(i.cost_usd),
                i.created.clone(),
                status,
            ]
        })
        .collect();
    out.human(table(&["ID", "RUN", "GPU", "COST", "CREATED", "STATUS"], rows));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_connections_note_is_printed_below_the_table() {
        let conn = |id: &str, note: Option<&str>| CloudConnection {
            id: id.into(),
            provider: "remote".into(),
            name: "lab".into(),
            created: "2026-11-20T10:00:00Z".into(),
            status: folo_api::CloudConnectionStatus::Ok,
            account: None,
            balance_usd: None,
            error: None,
            note: note.map(str::to_string),
            checked: None,
            values: BTreeMap::new(),
        };
        let one = connections_text(&[conn("c_1", Some("reached over http://"))]);
        assert_eq!(one.lines().last(), Some("note: reached over http://"), "{one}");
        assert_eq!(connections_text(&[conn("c_1", None)]).lines().count(), 2);

        let text = connections_text(&[
            conn("c_1", None),
            conn("c_2", Some("reached over http://")),
            conn("c_3", None),
        ]);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 5, "{text}");
        assert!(lines[1..4].iter().all(|l| !l.contains("note")), "{text}");
        assert_eq!(lines[4], "note (c_2): reached over http://");
    }

    #[test]
    fn tables_align_and_secrets_stay_off_the_command_line() {
        assert_eq!(
            table(&["A", "LONGER"], vec![vec!["xyz".into(), "1".into()], vec!["q".into(), "".into()]]),
            "A    LONGER\nxyz  1\nq"
        );
        let mut stdin_used = false;
        let e = secret("api_key", "rpa_SECRET", &mut stdin_used).unwrap_err();
        assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "usage"));
        assert!(!e.message.contains("rpa_SECRET") && e.message.contains("env:VAR"), "{}", e.message);
        let e = secret("api_key", "env:FOLO_CLI_TEST_SURELY_UNSET", &mut stdin_used).unwrap_err();
        assert!(e.message.contains("is not set"), "{}", e.message);
        assert_eq!(pair("--set", "url=https://a=b").unwrap(), ("url", "https://a=b"));
        assert!(pair("--set", "=x").is_err() && pair("--set", "nothing").is_err());

        let field = |key: &str, secret, required| folo_api::CloudField {
            key: key.into(),
            label: key.into(),
            secret,
            required,
            placeholder: None,
            help: None,
        };
        let words: Vec<String> = [
            field("api_key", true, true),
            field("token", true, false),
            field("url", false, true),
            field("w", false, false),
        ]
        .iter()
        .map(field_word)
        .collect();
        assert_eq!(words, ["api_key (secret)", "[token (secret)]", "url", "[w]"]);
        assert_eq!(
            (memory(16_824_401_920), memory(24 << 30), memory(0)),
            ("15.7 GiB".into(), "24.0 GiB".into(), "-".into())
        );
        for given in ["rpa_SECRET", "=rpa_SECRET"] {
            let e = pair("--secret", given).unwrap_err();
            assert!(!e.message.contains("rpa_SECRET") && e.message.contains("KEY="), "{}", e.message);
        }
        let dir = folo_test_support::TestDir::new("cli-cloud-secret-file");
        let cred_file = dir.join("adc.json");
        std::fs::write(&cred_file, "{\n  \"type\": \"authorized_user\"\n}\n").unwrap();
        let loaded =
            secret("credentials_key", &format!("file:{}", cred_file.display()), &mut stdin_used).unwrap();
        assert_eq!(loaded, "{\n  \"type\": \"authorized_user\"\n}");
        let empty_file = dir.join("empty.json");
        std::fs::write(&empty_file, "  \n").unwrap();
        assert_eq!(
            secret("credentials_key", &format!("file:{}", empty_file.display()), &mut stdin_used)
                .unwrap_err()
                .exit,
            ExitCode::Usage
        );
        // An oversized file (> 1 MiB) whose bytes are non-UTF-8 (or straddle the cap) must fail with Usage.
        let big_file = dir.join("oversized.bin");
        let mut big = vec![b'a'; MAX_SECRET_BYTES as usize];
        big.extend_from_slice(&[0xE2, 0x82, 0xAC]);
        std::fs::write(&big_file, &big).unwrap();
        let e =
            secret("credentials_key", &format!("file:{}", big_file.display()), &mut stdin_used).unwrap_err();
        assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "usage"));
        assert!(e.message.contains("secret size limit"), "{}", e.message);
    }

    #[test]
    fn connect_rejects_duplicate_fields_across_set_and_secret() {
        let dir = folo_test_support::TestDir::new("cli-cloud-dup");
        let run_connect = |set: &[&str], secret: &[&str]| {
            connect(
                CloudConnectArgs {
                    provider: "remote".into(),
                    name: String::new(),
                    set: set.iter().map(|s| (*s).into()).collect(),
                    secret: secret.iter().map(|s| (*s).into()).collect(),
                    dir: CloudDirArgs { data_dir: Some(dir.to_path_buf()) },
                },
                Out { json: true },
            )
            .unwrap_err()
        };
        for (set, sec) in [
            (&["url=http://a", "url=http://b"][..], &[][..]),
            (&["url=http://a"], &["url=env:FOLO_CLI_TEST_DUP"]),
        ] {
            let e = run_connect(set, sec);
            assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "usage"));
            assert!(e.message.contains("more than once"), "{}", e.message);
        }
    }
}
