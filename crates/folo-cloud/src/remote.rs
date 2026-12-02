//! A FOLO server that already runs (docs/CLOUD.md, `remote`): `folo serve --host 0.0.0.0 --token <secret>` on a
//! machine of yours. Nothing is launched or terminated; the connection is its URL and token, and its one offer is
//! the device it trains on.

use std::net::IpAddr;
use std::time::Duration;

use folo_api::{CloudAvailability, CloudOffer, CloudProvider, Health, SystemResponse};

use crate::{Account, Endpoint, Error, ErrorKind, Provider, Result, Values, cloud_field};

/// The features a server needs to be a worker ([`folo_api::SystemResponse::features`]).
pub const REQUIRED_FEATURES: [&str; 3] =
    [folo_api::FEATURE_UPLOADS, folo_api::FEATURE_RUN_CURSORS, folo_api::FEATURE_RUN_CHECKPOINT];

/// The id of the offer of a server that trains on its GPU, and of one that has none and trains on its CPU.
pub const GPU_OFFER: &str = "gpu";
pub const CPU_OFFER: &str = "cpu";

const URL_FIELD: &str = "url";
const TOKEN_FIELD: &str = "token";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(20);

/// A FOLO server that already runs.
#[derive(Clone, Debug, Default)]
pub struct Remote;

impl Remote {
    /// The provider.
    pub fn new() -> Remote {
        Remote
    }

    fn check_with_ca(&self, values: &Values, tls_ca: Option<&folo_client::TlsCa>) -> Result<Account> {
        let server = Server::of(values)?;
        let (client, custom_ca) = server.client_with_ca(tls_ca);
        let health: Health = client.get("/health").map_err(|e| {
            if e.is_unreachable() { server.unreachable(e, custom_ca) } else { server.not_folo(e) }
        })?;
        if health.status != "ok" {
            return Err(server.not_folo(format!("its health is `{}`", health.status)));
        }
        let system = server.system(&client, custom_ca)?;
        let missing: Vec<&str> =
            REQUIRED_FEATURES.into_iter().filter(|f| !system.features.iter().any(|g| g == f)).collect();
        if !missing.is_empty() {
            return Err(Error::new(
                ErrorKind::Refused,
                format!(
                    "the FOLO server at {} runs version {}, which cannot train cloud runs (it lacks {}); update it \
                     to FOLO {} or later",
                    server.host,
                    server.scrub(&health.version),
                    missing.join(", "),
                    env!("CARGO_PKG_VERSION")
                ),
            ));
        }
        Ok(Account { note: server.note(), label: Some(server.host), balance_usd: None })
    }
}

impl Provider for Remote {
    fn info(&self) -> CloudProvider {
        CloudProvider {
            id: "remote".into(),
            name: "Remote FOLO server".into(),
            about: "A FOLO server you run yourself (`folo serve --host 0.0.0.0 --token …`), on a workstation or a \
                    VM at any cloud."
                .into(),
            docs_url: None,
            fields: vec![
                cloud_field(
                    URL_FIELD,
                    "Server URL",
                    false,
                    true,
                    Some("https://gpu-box.example.com:7878"),
                    "The address of its `folo serve`; use https:// (a TLS proxy or a tunnel) across networks you do \
                     not control.",
                ),
                cloud_field(
                    TOKEN_FIELD,
                    "Token",
                    true,
                    false,
                    None,
                    "Its `--token` (or FOLO_TOKEN); empty when it runs without one.",
                ),
            ],
            provisions: false,
            self_terminates: false,
        }
    }

    fn check(&self, values: &Values) -> Result<Account> {
        let server = Server::of(values)?;
        let tls_ca = if server.https { crate::tls_ca_from_env()? } else { None };
        self.check_with_ca(values, tls_ca.as_ref())
    }

    fn offers(&self, values: &Values) -> Result<Vec<CloudOffer>> {
        let server = Server::of(values)?;
        let (client, custom_ca) = server.client()?;
        let system = server.system(&client, custom_ca)?;
        let mut offer = offer(&system);
        offer.gpu = server.scrub(&offer.gpu);
        offer.detail = offer.detail.map(|d| server.scrub(d));
        Ok(vec![offer])
    }

    fn fixed_endpoint(&self, values: &Values) -> Option<Endpoint> {
        let server = Server::of(values).ok()?;
        Some(Endpoint { url: server.url, token: server.token })
    }
}

/// A connection's server: its URL, checked and normalised.
struct Server {
    url: String,
    host: String,
    https: bool,
    token: String,
}

impl Server {
    fn of(values: &Values) -> Result<Server> {
        let raw = values.require(URL_FIELD)?;
        if let Err(why) = folo_client::check_base_url(raw) {
            return Err(Error::new(ErrorKind::Invalid, format!("`url` is invalid: {why}")));
        }
        let uri: http::Uri = raw.parse().map_err(|_| Error::new(ErrorKind::Invalid, "`url` is not a URL"))?;
        let https = uri.scheme_str().is_some_and(|s| s.eq_ignore_ascii_case("https"));
        let host = uri
            .host()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| Error::new(ErrorKind::Invalid, "`url` has no host"))?
            .trim_matches(['[', ']'])
            .to_string();
        let rest = raw.split_once("://").map_or(raw, |(_, r)| r).trim_end_matches('/');
        let url = format!("{}://{rest}", if https { "https" } else { "http" });
        let token = values.get(TOKEN_FIELD).unwrap_or_default().to_string();
        if !token.is_empty() && http::HeaderValue::from_str(&format!("Bearer {token}")).is_err() {
            return Err(Error::new(
                ErrorKind::Invalid,
                "`token` is not a valid HTTP header value (must not contain control characters)",
            ));
        }
        Ok(Server { url, host, https, token })
    }

    fn note(&self) -> Option<String> {
        (!self.https && !is_local(&self.host)).then(|| {
            format!(
                "{} is reached over http://: the token and your data cross the network unencrypted. Use https:// \
                 (start the server with --tls-cert / --tls-key, or use a TLS proxy or tunnel) unless this network \
                 is yours.",
                self.host
            )
        })
    }

    fn client(&self) -> Result<(folo_client::Client, bool)> {
        let tls_ca = if self.https { crate::tls_ca_from_env()? } else { None };
        Ok(self.client_with_ca(tls_ca.as_ref()))
    }

    fn client_with_ca(&self, tls_ca: Option<&folo_client::TlsCa>) -> (folo_client::Client, bool) {
        let client = match tls_ca {
            Some(ca) if self.https => {
                folo_client::Client::with_tls_ca(&self.url, CONNECT_TIMEOUT, REQUEST_TIMEOUT, ca)
            }
            _ => folo_client::Client::with_timeouts(&self.url, CONNECT_TIMEOUT, REQUEST_TIMEOUT),
        };
        (client.token(self.token.clone()), self.https && tls_ca.is_some())
    }

    fn system(&self, client: &folo_client::Client, custom_ca: bool) -> Result<SystemResponse> {
        client.get("/system").map_err(|e| match e.status.map(|s| s.as_u16()) {
            Some(401) if self.token.is_empty() => Error::new(
                ErrorKind::Auth,
                format!("the server at {} needs a token (it runs with `--token`)", self.host),
            ),
            Some(401) => {
                Error::new(ErrorKind::Auth, format!("the server at {} rejected the token", self.host))
            }
            None => self.unreachable(e, custom_ca),
            Some(_) => {
                Error::new(ErrorKind::Unavailable, format!("the server at {}: {}", self.host, self.scrub(e)))
            }
        })
    }

    fn unreachable(&self, e: impl std::fmt::Display, custom_ca: bool) -> Error {
        let why = self.detail(e);
        let cause = self.unreachable_cause(&why, custom_ca);
        Error::new(
            ErrorKind::Unavailable,
            format!("the server at {} does not answer ({why}); {cause}", self.url),
        )
    }

    fn unreachable_cause(&self, why: &str, custom_ca: bool) -> &'static str {
        if self.https && why.contains("InvalidContentType") {
            "it seems to speak plain HTTP: use http://, start the server with --tls-cert / --tls-key, or put a TLS \
             proxy in front of it"
        } else if !self.https && why.contains("invalid HTTP version") {
            "it may be speaking HTTPS (TLS): use https:// instead of http://, or check that `folo serve --host \
             0.0.0.0` is running there"
        } else if self.https && (why.contains("UnknownIssuer") || (custom_ca && why.contains("BadSignature")))
        {
            if custom_ca {
                "its TLS certificate is not trusted by FOLO_TLS_CA: verify FOLO_TLS_CA points to the CA certificate \
                 that signed the server's certificate"
            } else {
                "its TLS certificate is not trusted by the default roots: if it uses a self-signed or private CA, set \
                 FOLO_TLS_CA=<ca.pem>"
            }
        } else if self.https && (why.contains("NotValidForName") || why.contains("not valid for name")) {
            "its TLS certificate does not match the hostname or IP in the URL"
        } else {
            "is `folo serve --host 0.0.0.0` running there?"
        }
    }

    fn not_folo(&self, why: impl std::fmt::Display) -> Error {
        Error::new(
            ErrorKind::Unavailable,
            format!(
                "the server at {} does not look like a FOLO server (GET /api/health: {})",
                self.url,
                self.detail(why)
            ),
        )
    }

    fn detail(&self, e: impl std::fmt::Display) -> String {
        let text = self.scrub(e);
        text.strip_prefix(&format!("{}: ", self.url)).map(str::to_string).unwrap_or(text)
    }

    fn scrub(&self, text: impl std::fmt::Display) -> String {
        crate::scrub(&text.to_string(), [self.token.as_str()])
    }
}

fn offer(system: &SystemResponse) -> CloudOffer {
    let gpus = &system.system.gpus;
    let ordinal = match &system.capabilities {
        Some(c) => c.device.strip_prefix("gpu:").and_then(|n| n.parse::<u32>().ok()),
        None => gpus.first().map(|g| g.ordinal),
    };
    let (id, gpu, vram_bytes, detail) = match ordinal {
        Some(n) => match gpus.iter().find(|g| g.ordinal == n) {
            Some(g) => (GPU_OFFER, g.name.clone(), g.memory_bytes, None),
            None => (GPU_OFFER, format!("gpu:{n}"), 0, None),
        },
        None => (CPU_OFFER, "CPU".to_string(), 0, Some(system.system.cpu.name.clone())),
    };
    CloudOffer {
        id: id.into(),
        gpu,
        gpu_count: 1,
        vram_bytes,
        price_per_hour: None,
        region: None,
        detail,
        availability: CloudAvailability::High,
    }
}

fn is_local(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private() || ip.is_link_local(),
        Ok(IpAddr::V6(ip)) => match ip.to_ipv4_mapped() {
            Some(v4) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
            None => {
                ip.is_loopback() || ip.segments()[0] & 0xfe00 == 0xfc00 || ip.segments()[0] & 0xffc0 == 0xfe80
            }
        },
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Answer, Fixture, assert_error as check_err, escaped, values as kv};

    const TOKEN: &str = "remote-token-0123456789";
    const ALL_FEATURES: &str = r#"["queue_control","uploads","run_cursors","run_checkpoint","cloud"]"#;
    const ONE_GPU: &str = r#"[{"ordinal":0,"name":"NVIDIA GeForce RTX 4090","backend":"vulkan","memory_bytes":25769803776,"util":null}]"#;
    const ON_GPU: &str = r#"{"device":"gpu:0","shader_f16":true}"#;
    const ON_CPU: &str = r#"{"device":"cpu"}"#;

    fn values(url: &str, token: &str) -> Values {
        kv(&[(URL_FIELD, url), (TOKEN_FIELD, token)])
    }

    fn health(version: &str) -> Answer {
        Answer::json(200, format!(r#"{{"status":"ok","version":"{version}","api":"v1","mock":false}}"#))
    }

    fn system(gpus: &str, capabilities: Option<&str>, features: &str) -> Answer {
        let caps = capabilities.map(|c| format!(r#","capabilities":{c}"#)).unwrap_or_default();
        Answer::json(
            200,
            format!(
                r#"{{"cpu":{{"name":"AMD EPYC 7B13","threads":16,"util":0.1}},"memory":{{"used_bytes":1,"total_bytes":2}},"gpus":{gpus},"features":{features}{caps}}}"#
            ),
        )
    }

    fn assert_error(e: &Error, kind: ErrorKind, part: &str) {
        check_err(e, kind, part, &[TOKEN]);
    }

    #[test]
    fn info_describes_the_connection() {
        let info = Remote::new().info();
        assert_eq!((info.id.as_str(), info.provisions, info.self_terminates), ("remote", false, false));
        let fields: Vec<_> = info.fields.iter().map(|f| (f.key.as_str(), f.secret, f.required)).collect();
        assert_eq!(fields, [("url", false, true), ("token", true, false)]);
    }

    #[test]
    fn what_a_server_answers_never_carries_its_token_into_a_message_or_an_offer() {
        let tok = escaped(TOKEN);
        let cases = [
            (
                vec![Answer::json(
                    200,
                    format!(r#"{{"status":"{tok}","version":"0.1.0","api":"v1","mock":false}}"#),
                )],
                ErrorKind::Unavailable,
                "health",
            ),
            (
                vec![health(&tok), system(ONE_GPU, None, r#"["queue_control"]"#)],
                ErrorKind::Refused,
                "cannot train",
            ),
            (
                vec![
                    health("0.1.0"),
                    Answer::json(
                        500,
                        format!(r#"{{"error":{{"code":"internal","message":"bad {tok}","hint":null}}}}"#),
                    ),
                ],
                ErrorKind::Unavailable,
                "bad",
            ),
        ];
        for (answers, kind, part) in cases {
            let f = Fixture::serve(answers);
            assert_error(&Remote.check(&values(&f.base(), TOKEN)).unwrap_err(), kind, part);
        }
        let gpus =
            format!(r#"[{{"ordinal":0,"name":"{tok}","backend":"vulkan","memory_bytes":1,"util":null}}]"#);
        let f = Fixture::serve(vec![system(&gpus, Some(ON_GPU), ALL_FEATURES)]);
        assert!(!Remote.offers(&values(&f.base(), TOKEN)).unwrap()[0].gpu.contains(TOKEN));
    }

    #[test]
    fn check_accepts_a_current_server_with_a_gpu() {
        let f = Fixture::serve(vec![health("0.1.0"), system(ONE_GPU, Some(ON_GPU), ALL_FEATURES)]);
        assert_eq!(
            Remote.check(&values(&format!("{}/", f.base()), TOKEN)).unwrap(),
            Account { label: Some("127.0.0.1".into()), balance_usd: None, note: None }
        );
        let r = f.requests();
        assert_eq!((r[0].path.as_str(), r[1].path.as_str()), ("/api/health", "/api/system"));
        assert_eq!(r[1].header("authorization"), Some(format!("Bearer {TOKEN}").as_str()));
    }

    #[test]
    fn check_maps_the_token_answers() {
        let unauth = || Answer::json(401, r#"{"error":{"code":"unauthorized","message":"no","hint":null}}"#);
        let f = Fixture::serve(vec![health("0.1.0"), unauth()]);
        assert_error(
            &Remote.check(&values(&f.base(), TOKEN)).unwrap_err(),
            ErrorKind::Auth,
            "rejected the token",
        );
        let f = Fixture::serve(vec![health("0.1.0"), unauth()]);
        assert_error(&Remote.check(&values(&f.base(), "")).unwrap_err(), ErrorKind::Auth, "needs a token");
        assert_eq!(f.requests()[1].header("authorization"), None);
    }

    #[test]
    fn check_names_the_version_of_a_server_that_is_too_old() {
        let f =
            Fixture::serve(vec![health("0.0.9"), system(ONE_GPU, None, r#"["queue_control","uploads"]"#)]);
        let e = Remote.check(&values(&f.base(), TOKEN)).unwrap_err();
        assert_error(&e, ErrorKind::Refused, "runs version 0.0.9");
        assert!(
            e.message.contains("run_cursors, run_checkpoint") && e.message.contains("update it"),
            "{}",
            e.message
        );
    }

    #[test]
    fn check_refuses_what_is_not_folo() {
        for answer in [
            Answer::json(404, "<html>Not Found</html>"),
            Answer::json(200, r#"{"status":"ok"}"#),
            Answer::json(200, r#"{"status":"degraded","version":"0.1.0","api":"v1","mock":false}"#),
        ] {
            let f = Fixture::serve(vec![answer]);
            assert_error(
                &Remote.check(&values(&f.base(), TOKEN)).unwrap_err(),
                ErrorKind::Unavailable,
                "does not look like a FOLO server",
            );
        }
        let silent = Fixture::hang_up();
        let e = Remote.check(&values(&silent.base(), TOKEN)).unwrap_err();
        assert_error(&e, ErrorKind::Unavailable, "does not answer");
        assert!(
            e.message.starts_with("the server at http://") && e.message.matches(&silent.base()).count() == 1
        );
        assert!(e.message.ends_with("is `folo serve --host 0.0.0.0` running there?"));

        let e = check_over_scheme(
            "https",
            b"HTTP/1.1 400 Bad Request\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
        );
        assert_error(&e, ErrorKind::Unavailable, "it seems to speak plain HTTP: use http://");
        let e = check_over_scheme("https", &[0x16, 0x03, 0x03, 0xff, 0xff]);
        assert_error(&e, ErrorKind::Unavailable, "does not answer");
        assert!(!e.message.contains("plain HTTP"));
        let e = check_over_scheme("http", &[0x15, 0x03, 0x03, 0x00, 0x02, 0x02, 0x0a]);
        assert_error(&e, ErrorKind::Unavailable, "use https:// instead of http://");

        let https = Server::of(&values("https://127.0.0.1:7878", TOKEN)).unwrap();
        for (why, custom_ca, want) in [
            ("rustls: invalid peer certificate: UnknownIssuer", false, "FOLO_TLS_CA=<ca.pem>"),
            ("rustls: invalid peer certificate: UnknownIssuer", true, "not trusted by FOLO_TLS_CA"),
            ("io: invalid peer certificate: BadSignature", true, "not trusted by FOLO_TLS_CA"),
            (
                "rustls: invalid peer certificate: certificate not valid for name \"127.0.0.1\"",
                true,
                "does not match the hostname or IP",
            ),
        ] {
            let hint = https.unreachable_cause(why, custom_ca);
            assert!(hint.contains(want), "{hint}");
        }
    }

    fn check_over_scheme(scheme: &str, answer: &'static [u8]) -> Error {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let server = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while std::time::Instant::now() < deadline {
                if let Ok((mut s, _)) = listener.accept() {
                    s.set_nonblocking(false).unwrap();
                    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                    let _ = s.read(&mut [0u8; 1024]);
                    let _ = s.write_all(answer);
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        let e = Remote.check_with_ca(&values(&format!("{scheme}://{addr}"), TOKEN), None).unwrap_err();
        server.join().unwrap();
        e
    }

    #[test]
    fn http_is_noted_only_beyond_private_networks() {
        let note = |url: &str| Server::of(&values(url, "")).unwrap().note();
        let public = note("http://203.0.113.7:7878").unwrap();
        assert!(public.starts_with("203.0.113.7 is reached over http://") && public.contains("unencrypted"));
        assert!(note("http://gpu-box.example.com:7878").is_some_and(|n| n.contains("gpu-box")));
        for quiet in
            ["https://203.0.113.7", "http://127.0.0.1:7878", "http://192.168.1.20:7878", "http://[::1]:7878"]
        {
            assert_eq!(note(quiet), None, "{quiet}");
        }
        for local in [
            "127.0.0.1",
            "localhost",
            "192.168.1.20",
            "10.1.2.3",
            "172.16.0.9",
            "169.254.1.1",
            "::1",
            "fd12:3456::1",
            "fe80::1",
            "::ffff:192.168.0.2",
        ] {
            assert!(is_local(local), "{local}");
        }
        for public in ["203.0.113.7", "8.8.8.8", "gpu-box.example.com", "2001:db8::1", "100.64.0.1"] {
            assert!(!is_local(public), "{public}");
        }
        let f = Fixture::serve(vec![health("0.1.0"), system(ONE_GPU, Some(ON_GPU), ALL_FEATURES)]);
        assert_eq!(Remote.check(&values(&f.base(), TOKEN)).unwrap().note, None);
    }

    #[test]
    fn offers_are_the_device_the_server_trains_on() {
        let f = Fixture::serve(vec![
            system(ONE_GPU, Some(ON_GPU), ALL_FEATURES),
            system("[]", Some(ON_CPU), ALL_FEATURES),
            system(ONE_GPU, None, "[]"),
        ]);
        let v = values(&f.base(), TOKEN);
        let gpu = Remote.offers(&v).unwrap();
        assert_eq!(gpu.len(), 1);
        let o = &gpu[0];
        assert_eq!(
            (o.id.as_str(), o.gpu.as_str(), o.vram_bytes),
            ("gpu", "NVIDIA GeForce RTX 4090", 25769803776)
        );
        assert_eq!((o.price_per_hour, o.availability, o.gpu_count), (None, CloudAvailability::High, 1));
        let cpu = &Remote.offers(&v).unwrap()[0];
        assert_eq!(
            (cpu.id.as_str(), cpu.gpu.as_str(), cpu.detail.as_deref()),
            ("cpu", "CPU", Some("AMD EPYC 7B13"))
        );
        let old = &Remote.offers(&v).unwrap()[0];
        assert_eq!((old.id.as_str(), old.gpu.as_str()), ("gpu", "NVIDIA GeForce RTX 4090"));
    }

    #[test]
    fn urls_are_checked_and_normalised() {
        for (raw, tok, url, host, https) in [
            (
                "https://gpu-box.example.com:7878/folo/",
                TOKEN,
                "https://gpu-box.example.com:7878/folo",
                "gpu-box.example.com",
                true,
            ),
            ("HTTP://127.0.0.1:7878/FoloApi/", "", "http://127.0.0.1:7878/FoloApi", "127.0.0.1", false),
            (
                "HtTpS://gpu-box.example.com:7878/FoloApi/",
                TOKEN,
                "https://gpu-box.example.com:7878/FoloApi",
                "gpu-box.example.com",
                true,
            ),
            ("http://[::1]:7878", "", "http://[::1]:7878", "::1", false),
        ] {
            let s = Server::of(&values(raw, tok)).unwrap();
            assert_eq!((s.url.as_str(), s.host.as_str(), s.https), (url, host, https), "{raw}");
        }
        for bad in [
            "gpu-box:7878",
            "ftp://gpu-box",
            "https://",
            "https://user:pw@gpu-box",
            "https://gpu-box/?a=1",
            "https://gpu-box/#x",
            "https://gpu box",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:65536",
            "http://127.0.0.1:0",
            "http://127.0.0.1:",
            "http://127.0.0.1:7878:80",
            "http://[::1]:abc",
            "http://[::1]:65536",
            "http://[not-ipv6]:7878",
        ] {
            assert_error(
                &Server::of(&values(bad, "")).err().unwrap_or_else(|| panic!("{bad} accepted")),
                ErrorKind::Invalid,
                "`url`",
            );
            let e = Remote.check(&values(bad, "")).unwrap_err();
            assert_eq!((e.kind, e.code()), (ErrorKind::Invalid, "invalid_body"), "{bad}");
        }
        assert_error(&Remote.check(&Values::default()).unwrap_err(), ErrorKind::Invalid, "url");
        for bad_tok in ["tok\n2", "tok\r\nX-Inject: 1", "tok\0nul", "tok\x7fdel", "tok\x1besc"] {
            let e = Remote.check(&values("http://127.0.0.1:9", bad_tok)).unwrap_err();
            check_err(&e, ErrorKind::Invalid, "`token`", &[bad_tok]);
        }
        let spaced = "my secret token";
        let f = Fixture::serve(vec![health("0.1.0"), system(ONE_GPU, Some(ON_GPU), ALL_FEATURES)]);
        assert_eq!(Remote.check(&values(&f.base(), spaced)).unwrap().label.as_deref(), Some("127.0.0.1"));
        assert_eq!(f.requests()[1].header("authorization"), Some(format!("Bearer {spaced}").as_str()));
        assert_eq!(Remote.fixed_endpoint(&values(&f.base(), spaced)).map(|e| e.token), Some(spaced.into()));
    }

    #[test]
    fn the_fixed_endpoint_is_the_url_and_token() {
        let e = Remote.fixed_endpoint(&values("https://gpu-box.example.com/", TOKEN)).unwrap();
        assert_eq!((e.url.as_str(), e.token.as_str()), ("https://gpu-box.example.com", TOKEN));
        assert_eq!(Remote.fixed_endpoint(&values("nope", TOKEN)), None);
        let spec = crate::LaunchSpec {
            name: String::new(),
            offer_id: "gpu".into(),
            disk_gb: 1,
            token: String::new(),
            lifetime_s: 1,
            worker_base_url: String::new(),
        };
        assert_eq!(
            Remote.launch(&values("https://x.example", ""), &spec).unwrap_err().kind,
            ErrorKind::Invalid
        );
    }
}
