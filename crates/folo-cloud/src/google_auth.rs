//! Shared Google OAuth2 authentication for [`crate::colab`] and [`crate::gcp`].
//!
//! Accepts three credential shapes in the connection's `credentials_key` field:
//! 1. **Authorized User JSON** (`type: "authorized_user"`, written by `gcloud auth application-default login`),
//!    exchanged via `grant_type=refresh_token` for short-lived bearer tokens automatically.
//! 2. **Service Account JSON** (`type: "service_account"`, from Google Cloud Console), exchanged via an RS256
//!    JWT (`grant_type=urn:ietf:params:oauth:grant-type:jwt-bearer`) signed with `ring`.
//! 3. **Direct OAuth2 access token** (e.g. `ya29.…` from `gcloud auth print-access-token`), used directly with a
//!    connection note warning that static tokens expire in ~1 hour.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use ring::rand::SystemRandom;
use ring::signature::{RSA_PKCS1_SHA256, RsaKeyPair};
use serde::Deserialize;
use serde_json::json;

use crate::http::Api;
use crate::{Error, ErrorKind, Result, Values};

/// Connection field key for Google credentials (contains `"key"` so secret-field checks enforce masking).
pub(crate) const CREDENTIALS_FIELD: &str = "credentials_key";
/// Default Google OAuth2 token endpoint.
pub(crate) const DEFAULT_TOKEN_URI: &str = "https://oauth2.googleapis.com/token";
/// Refresh cached tokens this many seconds before their reported expiry.
const REFRESH_MARGIN: Duration = Duration::from_secs(60);
/// Default token lifetime when the server omits `expires_in`.
const DEFAULT_EXPIRES_IN_S: u64 = 3600;
/// Maximum cached entries to bound memory across many connections.
const MAX_CACHE_ENTRIES: usize = 64;

/// Parsed Google credentials (redacted in [`std::fmt::Debug`]).
#[derive(Clone)]
pub(crate) enum Credentials {
    AuthorizedUser {
        client_id: String,
        client_secret: String,
        refresh_token: String,
        quota_project_id: Option<String>,
        token_uri: String,
    },
    ServiceAccount {
        client_email: String,
        private_key_pem: String,
        private_key_der: Vec<u8>,
        project_id: Option<String>,
        token_uri: String,
    },
    AccessToken(String),
}

impl std::fmt::Debug for Credentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Credentials::AuthorizedUser { quota_project_id, .. } => f
                .debug_struct("AuthorizedUser")
                .field("quota_project_id", quota_project_id)
                .finish_non_exhaustive(),
            Credentials::ServiceAccount { client_email, project_id, .. } => f
                .debug_struct("ServiceAccount")
                .field("client_email", client_email)
                .field("project_id", project_id)
                .finish_non_exhaustive(),
            Credentials::AccessToken(_) => f.write_str("AccessToken([redacted])"),
        }
    }
}

#[derive(Deserialize)]
struct RawJson {
    #[serde(rename = "type")]
    kind: Option<String>,
    client_id: Option<String>,
    client_secret: Option<String>,
    refresh_token: Option<String>,
    quota_project_id: Option<String>,
    client_email: Option<String>,
    private_key: Option<String>,
    project_id: Option<String>,
    token_uri: Option<String>,
}

impl Credentials {
    /// Parses `credentials_key` from connection `values`, optionally overriding the default OAuth token URL.
    pub fn from_values(values: &Values, default_token_uri: &str) -> Result<Credentials> {
        let raw = values.require(CREDENTIALS_FIELD)?;
        Self::parse(raw, default_token_uri)
    }

    /// Parses raw Google credentials (ADC `authorized_user` JSON, `service_account` JSON, or a raw access token).
    pub fn parse(raw: &str, default_token_uri: &str) -> Result<Credentials> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(Error::new(ErrorKind::Invalid, format!("`{CREDENTIALS_FIELD}` is required")));
        }
        if !trimmed.starts_with('{') {
            if !trimmed.bytes().all(|b| b.is_ascii_graphic()) {
                return Err(Error::new(
                    ErrorKind::Invalid,
                    format!(
                        "`{CREDENTIALS_FIELD}` is not valid Google credentials: pass Application Default \
                         Credentials JSON, a Service Account JSON key, or an OAuth2 access token without spaces"
                    ),
                ));
            }
            return Ok(Credentials::AccessToken(trimmed.to_string()));
        }
        let parsed: RawJson = serde_json::from_str(trimmed).map_err(|_| {
            Error::new(
                ErrorKind::Invalid,
                format!(
                    "`{CREDENTIALS_FIELD}` is not valid JSON: paste the full contents of \
                     application_default_credentials.json or a Google Service Account JSON key"
                ),
            )
        })?;
        let non_empty = |v: Option<String>| v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        let token_uri = non_empty(parsed.token_uri).unwrap_or_else(|| default_token_uri.to_string());
        check_token_uri(&token_uri, default_token_uri)?;
        let req = |kind: &str, name: &str, v: Option<String>| {
            non_empty(v).ok_or_else(|| {
                Error::new(
                    ErrorKind::Invalid,
                    format!("`{CREDENTIALS_FIELD}` {kind} JSON is missing `{name}`"),
                )
            })
        };
        match parsed.kind.as_deref() {
            Some("authorized_user") => Ok(Credentials::AuthorizedUser {
                client_id: req("authorized_user", "client_id", parsed.client_id)?,
                client_secret: req("authorized_user", "client_secret", parsed.client_secret)?,
                refresh_token: req("authorized_user", "refresh_token", parsed.refresh_token)?,
                quota_project_id: non_empty(parsed.quota_project_id),
                token_uri,
            }),
            Some("service_account") => {
                let client_email = req("service_account", "client_email", parsed.client_email)?;
                let private_key_pem = req("service_account", "private_key", parsed.private_key)?;
                let private_key_der = parse_pkcs8_pem(&private_key_pem)?;
                RsaKeyPair::from_pkcs8(&private_key_der).map_err(|_| {
                    Error::new(
                        ErrorKind::Invalid,
                        format!("`{CREDENTIALS_FIELD}` service_account `private_key` is not a valid RSA PKCS#8 key"),
                    )
                })?;
                Ok(Credentials::ServiceAccount {
                    client_email,
                    private_key_pem,
                    private_key_der,
                    project_id: non_empty(parsed.project_id),
                    token_uri,
                })
            }
            Some(_) => Err(Error::new(
                ErrorKind::Invalid,
                format!(
                    "`{CREDENTIALS_FIELD}` has an unsupported Google credential type (expected \
                     `authorized_user` or `service_account`)"
                ),
            )),
            None => Err(Error::new(
                ErrorKind::Invalid,
                format!(
                    "`{CREDENTIALS_FIELD}` JSON is missing `type` (expected `authorized_user` from `gcloud auth \
                     application-default login` or `service_account` from Google Cloud Console)"
                ),
            )),
        }
    }

    /// True when the credential is a static OAuth2 access token (cannot auto-refresh after ~1 hour).
    pub fn is_static_token(&self) -> bool {
        matches!(self, Credentials::AccessToken(_))
    }

    /// True when the credential is a GCP service account (not a consumer Google user account).
    pub fn is_service_account(&self) -> bool {
        matches!(self, Credentials::ServiceAccount { .. })
    }

    /// Optional quota project embedded in `authorized_user` ADC JSON.
    pub fn quota_project_id(&self) -> Option<&str> {
        match self {
            Credentials::AuthorizedUser { quota_project_id, .. } => quota_project_id.as_deref(),
            Credentials::ServiceAccount { project_id, .. } => project_id.as_deref(),
            Credentials::AccessToken(_) => None,
        }
    }

    /// Optional human-readable identity (service account email).
    pub fn email(&self) -> Option<&str> {
        match self {
            Credentials::ServiceAccount { client_email, .. } => Some(client_email.as_str()),
            _ => None,
        }
    }

    /// All secret material inside this credential, for [`crate::scrub`].
    pub fn secrets(&self) -> Vec<&str> {
        match self {
            Credentials::AuthorizedUser { client_secret, refresh_token, .. } => {
                vec![client_secret.as_str(), refresh_token.as_str()]
            }
            Credentials::ServiceAccount { private_key_pem, .. } => vec![private_key_pem.as_str()],
            Credentials::AccessToken(token) => vec![token.as_str()],
        }
    }

    fn cache_key(&self, scope: &str, token_url: &str) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut feed = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        feed(scope.as_bytes());
        feed(token_url.as_bytes());
        match self {
            Credentials::AuthorizedUser { client_id, client_secret, refresh_token, .. } => {
                feed(b"u");
                feed(client_id.as_bytes());
                feed(client_secret.as_bytes());
                feed(refresh_token.as_bytes());
            }
            Credentials::ServiceAccount { client_email, private_key_der, .. } => {
                feed(b"s");
                feed(client_email.as_bytes());
                feed(private_key_der);
            }
            Credentials::AccessToken(t) => {
                feed(b"t");
                feed(t.as_bytes());
            }
        }
        h
    }
}

/// Validates `token_uri` to block non-Google redirect/SSRF targets while permitting test fixtures.
fn check_token_uri(uri: &str, default_token_uri: &str) -> Result<()> {
    if uri == default_token_uri {
        return Ok(());
    }
    let bad = || {
        Error::new(
            ErrorKind::Invalid,
            format!("`{CREDENTIALS_FIELD}` has an untrusted `token_uri` (expected {DEFAULT_TOKEN_URI})"),
        )
    };
    let parsed: http::Uri = uri.parse().map_err(|_| bad())?;
    let https = parsed.scheme_str().is_some_and(|s| s.eq_ignore_ascii_case("https"));
    let no_userinfo = parsed.authority().is_some_and(|a| !a.as_str().contains('@'));
    let default_port = parsed.port_u16().is_none_or(|p| p == 443);
    let host = parsed.host().unwrap_or_default().to_ascii_lowercase();
    let allowed = https
        && no_userinfo
        && default_port
        && matches!(host.as_str(), "oauth2.googleapis.com" | "www.googleapis.com" | "accounts.google.com");
    if allowed { Ok(()) } else { Err(bad()) }
}

/// Decodes a PEM-encoded PKCS#8 private key (`-----BEGIN PRIVATE KEY-----`) to DER bytes.
fn parse_pkcs8_pem(pem: &str) -> Result<Vec<u8>> {
    let invalid = |why: &str| {
        Error::new(ErrorKind::Invalid, format!("`{CREDENTIALS_FIELD}` service_account `private_key` {why}"))
    };
    let begin = "-----BEGIN PRIVATE KEY-----";
    let end = "-----END PRIVATE KEY-----";
    let start = pem.find(begin).ok_or_else(|| invalid("must be a PKCS#8 PEM private key"))? + begin.len();
    let rest = &pem[start..];
    let stop = rest.find(end).ok_or_else(|| invalid("is missing its PEM end marker"))?;
    let b64: String = rest[..stop].chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if b64.is_empty() {
        return Err(invalid("has an empty PEM body"));
    }
    STANDARD.decode(&b64).map_err(|_| invalid("has invalid base64"))
}

struct CachedToken {
    token: String,
    expires_at: Instant,
}

/// Thread-safe in-memory OAuth2 access token cache.
#[derive(Default)]
pub(crate) struct TokenCache(Mutex<HashMap<u64, CachedToken>>);

#[derive(Deserialize)]
struct TokenReply {
    access_token: Option<String>,
    expires_in: Option<u64>,
}

#[derive(Deserialize)]
struct OAuthError {
    error: Option<String>,
    error_description: Option<String>,
}

impl TokenCache {
    /// Returns a valid OAuth2 access token for `creds` and `scope`, refreshing automatically when near expiry.
    pub fn access_token(
        &self,
        api: &Api,
        creds: &Credentials,
        scope: &str,
        token_url_override: Option<&str>,
    ) -> Result<String> {
        let token_url = match creds {
            Credentials::AccessToken(t) => return Ok(t.clone()),
            Credentials::AuthorizedUser { token_uri, .. } | Credentials::ServiceAccount { token_uri, .. } => {
                token_url_override.unwrap_or(token_uri.as_str())
            }
        };
        let key = creds.cache_key(scope, token_url);
        let now = Instant::now();
        {
            let guard = self.0.lock().unwrap();
            if let Some(entry) = guard.get(&key)
                && now + REFRESH_MARGIN < entry.expires_at
            {
                return Ok(entry.token.clone());
            }
        }
        let (token, expires_in) = self.exchange(api, creds, scope, token_url)?;
        let expires_at = Instant::now() + Duration::from_secs(expires_in);
        let mut guard = self.0.lock().unwrap();
        if guard.len() >= MAX_CACHE_ENTRIES {
            let cutoff = Instant::now();
            guard.retain(|_, v| v.expires_at > cutoff);
            if guard.len() >= MAX_CACHE_ENTRIES {
                guard.clear();
            }
        }
        guard.insert(key, CachedToken { token: token.clone(), expires_at });
        Ok(token)
    }

    fn exchange(
        &self,
        api: &Api,
        creds: &Credentials,
        scope: &str,
        token_url: &str,
    ) -> Result<(String, u64)> {
        let mut secrets: Vec<String> = creds.secrets().into_iter().map(str::to_string).collect();
        let form = match creds {
            Credentials::AuthorizedUser { client_id, client_secret, refresh_token, .. } => format!(
                "grant_type=refresh_token&client_id={}&client_secret={}&refresh_token={}",
                folo_client::encode(client_id),
                folo_client::encode(client_secret),
                folo_client::encode(refresh_token),
            ),
            Credentials::ServiceAccount { client_email, private_key_der, .. } => {
                let jwt = sign_rs256_jwt(client_email, scope, token_url, private_key_der)?;
                secrets.push(jwt.clone());
                format!(
                    "grant_type={}&assertion={}",
                    folo_client::encode("urn:ietf:params:oauth:grant-type:jwt-bearer"),
                    folo_client::encode(&jwt),
                )
            }
            Credentials::AccessToken(t) => return Ok((t.clone(), DEFAULT_EXPIRES_IN_S)),
        };
        let secret_refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        let reply = api.post_form(token_url, &form, &secret_refs)?;
        if !reply.is_success() {
            let parsed = serde_json::from_slice::<OAuthError>(&reply.body).ok();
            let detail = parsed
                .as_ref()
                .and_then(|e| match (&e.error, &e.error_description) {
                    (Some(code), Some(desc)) => Some(format!("{code}: {desc}")),
                    (Some(code), None) => Some(code.clone()),
                    (None, Some(desc)) => Some(desc.clone()),
                    (None, None) => None,
                })
                .map(|d| reply.scrub(&d));
            let kind = match reply.status {
                400 | 401 | 403 => ErrorKind::Auth,
                _ => ErrorKind::Unavailable,
            };
            let msg = match detail {
                Some(d) => format!("Google OAuth2 rejected the credentials ({d})"),
                None => format!("Google OAuth2 answered {} while refreshing credentials", reply.status),
            };
            return Err(Error::new(kind, msg));
        }
        let body: TokenReply = reply.json()?;
        let token =
            body.access_token.map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).ok_or_else(|| {
                Error::new(ErrorKind::Unavailable, "Google OAuth2 answered without an access_token")
            })?;
        Ok((token, body.expires_in.unwrap_or(DEFAULT_EXPIRES_IN_S).max(60)))
    }
}

/// Signs an RS256 Google OAuth2 service-account JWT assertion using `ring`.
pub(crate) fn sign_rs256_jwt(
    client_email: &str,
    scope: &str,
    aud: &str,
    private_key_der: &[u8],
) -> Result<String> {
    let key_pair = RsaKeyPair::from_pkcs8(private_key_der).map_err(|_| {
        Error::new(
            ErrorKind::Invalid,
            format!("`{CREDENTIALS_FIELD}` service_account `private_key` is not a valid RSA PKCS#8 key"),
        )
    })?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO).as_secs();
    let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"RS256","typ":"JWT"}"#);
    let claims = json!({
        "iss": client_email,
        "scope": scope,
        "aud": aud,
        "iat": now,
        "exp": now + 3600,
    });
    let payload = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&claims).expect("claims serialize"));
    let signing_input = format!("{header}.{payload}");
    let rng = SystemRandom::new();
    let mut signature = vec![0u8; key_pair.public().modulus_len()];
    key_pair
        .sign(&RSA_PKCS1_SHA256, &rng, signing_input.as_bytes(), &mut signature)
        .map_err(|_| Error::new(ErrorKind::Invalid, "failed to sign Google service account JWT"))?;
    Ok(format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(&signature)))
}

/// Maps a non-2xx Google REST API reply to a scrubbed [`Error`], shared by Colab and Compute Engine.
pub(crate) fn google_failure(
    service: &str,
    reply: &crate::http::Reply,
    creds: &Credentials,
    auth_403_msg: &str,
    is_auth_403: fn(&str) -> bool,
    refused_statuses: &[u16],
) -> Error {
    let detail = parse_google_error(reply, creds);
    let with = |base: &str| match &detail {
        Some(d) => format!("{base}: {d}"),
        None => base.to_string(),
    };
    match reply.status {
        401 => Error::new(ErrorKind::Auth, with(&format!("{service} rejected the credentials"))),
        403 => {
            let lower = detail.as_deref().unwrap_or_default().to_ascii_lowercase();
            if is_auth_403(&lower) {
                Error::new(ErrorKind::Auth, with(auth_403_msg))
            } else {
                Error::new(ErrorKind::Refused, with(&format!("{service} refused the request")))
            }
        }
        429 => Error::new(ErrorKind::Refused, with(&format!("{service} rate-limited the request"))),
        s if refused_statuses.contains(&s) => {
            Error::new(ErrorKind::Refused, with(&format!("{service} refused the request")))
        }
        s => Error::new(ErrorKind::Unavailable, with(&format!("{service} answered {s}"))),
    }
}

/// Extracts a scrubbed error summary from Google's standard `{ "error": { "status", "message" } }` JSON envelope.
pub(crate) fn parse_google_error(reply: &crate::http::Reply, creds: &Credentials) -> Option<String> {
    #[derive(Deserialize)]
    struct Env {
        error: Option<Body>,
    }
    #[derive(Deserialize)]
    struct Body {
        message: Option<String>,
        status: Option<String>,
    }
    let body = serde_json::from_slice::<Env>(&reply.body).ok()?.error?;
    let raw = match (body.status, body.message) {
        (Some(s), Some(m)) if !m.trim().is_empty() => format!("{s}: {}", m.trim()),
        (_, Some(m)) if !m.trim().is_empty() => m.trim().to_string(),
        (Some(s), _) if !s.trim().is_empty() => s.trim().to_string(),
        _ => return None,
    };
    Some(crate::scrub(&reply.scrub(&raw), creds.secrets()))
}

/// Standard warning note when a user connects with a short-lived static access token.
pub(crate) const STATIC_TOKEN_NOTE: &str = "Connected with a static OAuth2 access token (expires in about \
     1 hour). For multi-hour training runs, connect with Application Default Credentials JSON \
     (`gcloud auth application-default login`) or a Service Account JSON key so tokens refresh automatically.";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Answer, Fixture, assert_error};

    const REFRESH: &str = "1//0g_REFRESH_SECRET_TOKEN_987654";
    const SECRET: &str = "GOCSPX-CLIENT_SECRET_12345678";

    fn adc_json(extra: &str) -> String {
        format!(
            r#"{{"type":"authorized_user","client_id":"cid-123","client_secret":"{SECRET}","refresh_token":"{REFRESH}"{extra}}}"#
        )
    }

    #[test]
    fn adc_exchange_caching_errors_and_malformed_inputs() {
        let f = Fixture::serve(vec![
            Answer::json(200, r#"{"access_token":"ya29.fresh_token_1","expires_in":3600}"#),
            Answer::json(
                400,
                format!(r#"{{"error":"invalid_grant","error_description":"revoked {REFRESH} / {SECRET}"}}"#),
            ),
        ]);
        let creds =
            Credentials::parse(&adc_json(r#","quota_project_id":"my-proj""#), DEFAULT_TOKEN_URI).unwrap();
        assert!(
            !creds.is_static_token()
                && !creds.is_service_account()
                && creds.quota_project_id() == Some("my-proj")
        );
        let dbg = format!("{creds:?}");
        assert!(!dbg.contains(REFRESH) && !dbg.contains(SECRET));

        let (api, cache) = (Api::new("Google OAuth2"), TokenCache::default());
        let t1 = cache.access_token(&api, &creds, "scope-a", Some(&f.url("/token"))).unwrap();
        let t2 = cache.access_token(&api, &creds, "scope-a", Some(&f.url("/token"))).unwrap();
        assert_eq!(
            (t1.as_str(), t2.as_str(), f.requests().len()),
            ("ya29.fresh_token_1", "ya29.fresh_token_1", 1)
        );
        let req = &f.requests()[0];
        assert_eq!(
            (req.header("content-type"), req.header("authorization")),
            (Some("application/x-www-form-urlencoded"), None)
        );
        let body = String::from_utf8_lossy(&req.body);
        assert!(body.contains("grant_type=refresh_token") && body.contains("client_id=cid-123"));

        let err = TokenCache::default()
            .access_token(
                &api,
                &Credentials::parse(&adc_json(""), DEFAULT_TOKEN_URI).unwrap(),
                "s",
                Some(&f.url("/token")),
            )
            .unwrap_err();
        assert_error(&err, ErrorKind::Auth, "invalid_grant", &[REFRESH, SECRET]);

        let tok = Credentials::parse("ya29.direct-token-12345678", DEFAULT_TOKEN_URI).unwrap();
        assert!(
            tok.is_static_token()
                && tok.quota_project_id().is_none()
                && !format!("{tok:?}").contains("direct-token")
        );
        assert_eq!(
            cache.access_token(&api, &tok, "s", Some("http://127.0.0.1:1/never")).unwrap(),
            "ya29.direct-token-12345678"
        );

        for (bad, want) in [
            ("", "required"),
            ("ya29.bad space", "without spaces"),
            ("{not json", "valid JSON"),
            (r#"{"foo":1}"#, "missing `type`"),
            (r#"{"type":"external_account"}"#, "unsupported Google credential type"),
            (r#"{"type":"authorized_user","client_id":"a"}"#, "missing `client_secret`"),
            (r#"{"type":"service_account","client_email":"a@b"}"#, "missing `private_key`"),
            (r#"{"type":"service_account","client_email":"a@b","private_key":"not pem"}"#, "PKCS#8 PEM"),
            (
                r#"{"type":"authorized_user","client_id":"a","client_secret":"b","refresh_token":"c","token_uri":"https://evil.example/tok"}"#,
                "untrusted `token_uri`",
            ),
        ] {
            let e = Credentials::parse(bad, DEFAULT_TOKEN_URI).unwrap_err();
            assert_eq!(e.kind, ErrorKind::Invalid, "{bad}");
            assert!(e.message.contains(want), "`{want}` not in `{}`", e.message);
        }
    }
}
