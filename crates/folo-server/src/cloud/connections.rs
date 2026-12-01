//! `cloud/connections.json`: owner-only cloud connections and credentials (never served unredacted).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use axum::http::StatusCode;
use folo_api::{CloudConnection, CloudConnectionStatus, CloudProvider};
use folo_cloud::{Account, Values};
use serde::{Deserialize, Serialize};

use super::files;
use crate::error::{Error, Result};
use crate::util::{fnv1a, rfc3339, unique_id, unix_now};

const MAX_NAME_CHARS: usize = 100;

fn is_plain(provider: Option<&CloudProvider>, key: &str) -> bool {
    provider.and_then(|p| p.fields.iter().find(|f| f.key == key)).is_some_and(|f| !f.secret)
}

/// Stored cloud connection including raw field values (`Debug` prints keys only).
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Stored {
    pub id: String,
    pub provider: String,
    pub name: String,
    pub created: String,
    pub status: CloudConnectionStatus,
    #[serde(default)]
    pub account: Option<String>,
    #[serde(default)]
    pub balance_usd: Option<f64>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub checked: Option<String>,
    values: BTreeMap<String, String>,
}

// Not derived: `values` holds credentials and must never appear in `{:?}`.
impl std::fmt::Debug for Stored {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stored")
            .field("id", &self.id)
            .field("provider", &self.provider)
            .field("values", &self.values.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl Stored {
    pub fn values(&self) -> Values {
        Values::from(self.values.clone())
    }

    /// API view with secret (and unknown-field) values redacted.
    pub fn api(&self, provider: Option<&CloudProvider>) -> CloudConnection {
        let values = self
            .values
            .iter()
            .map(|(k, v)| (k.clone(), if is_plain(provider, k) { v.clone() } else { redact(v) }))
            .collect();
        CloudConnection {
            id: self.id.clone(),
            provider: self.provider.clone(),
            name: self.name.clone(),
            created: self.created.clone(),
            status: self.status,
            account: self.account.clone(),
            balance_usd: self.balance_usd,
            error: self.error.clone(),
            note: self.note.clone(),
            checked: self.checked.clone(),
            values,
        }
    }

    /// Records a credential check outcome, scrubbing stored secrets from any returned text.
    pub fn checked(
        &mut self,
        result: std::result::Result<Account, folo_cloud::Error>,
        provider: Option<&CloudProvider>,
    ) {
        let secrets: Vec<&str> =
            self.values.iter().filter(|(k, _)| !is_plain(provider, k)).map(|(_, v)| v.as_str()).collect();
        let scrub = |s: String| folo_cloud::scrub(&s, secrets.iter().copied());
        self.checked = Some(rfc3339(unix_now()));
        match result {
            Ok(a) => {
                (self.status, self.account, self.balance_usd, self.note, self.error) =
                    (CloudConnectionStatus::Ok, a.label.map(scrub), a.balance_usd, a.note.map(scrub), None);
            }
            Err(e) => (self.status, self.error) = (CloudConnectionStatus::Error, Some(scrub(e.message))),
        }
    }
}

/// Hint for a secret (`••••` + last 4 chars when >= 8 chars, else `••••`).
pub(crate) fn redact(value: &str) -> String {
    let n = value.chars().count();
    if n < 8 {
        "••••".into()
    } else {
        format!("••••{}", value.chars().skip(n - 4).collect::<String>())
    }
}

#[derive(Default, Serialize, Deserialize)]
struct ConnectionsFile {
    connections: Vec<Stored>,
}

/// Persistent cloud connection store under `cloud/connections.json`.
pub(crate) struct Connections {
    path: PathBuf,
    lock: PathBuf,
}

/// `404 connection_not_found`.
pub(crate) fn not_found(id: &str) -> Error {
    Error::not_found("connection", id)
        .hint("GET /api/cloud/connections (`folo cloud connections`, MCP cloud_connections) lists them")
}

impl Connections {
    pub fn new(cloud_dir: &Path, lock: PathBuf) -> Connections {
        Connections { path: cloud_dir.join("connections.json"), lock }
    }

    fn read(&self) -> Result<ConnectionsFile> {
        let bytes = match std::fs::read(&self.path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(ConnectionsFile::default()),
            Err(e) => return Err(Error::io(format!("reading {}: {e}", self.path.display()))),
        };
        serde_json::from_slice(&bytes).map_err(|e| {
            Error::internal(format!("{} is malformed: {e}", self.path.display()))
                .hint("fix the JSON by hand or move the file away; FOLO will not overwrite it")
        })
    }

    fn modify<T>(&self, change: impl FnOnce(&mut ConnectionsFile) -> Result<T>) -> Result<T> {
        let _lock = files::lock_io(&self.lock)?;
        let mut file = self.read()?;
        let out = change(&mut file)?;
        files::write_json_private(&self.path, &file)?;
        Ok(out)
    }

    pub fn list(&self) -> Result<Vec<Stored>> {
        Ok(self.read()?.connections)
    }
    pub fn get(&self, id: &str) -> Result<Stored> {
        self.list()?.into_iter().find(|c| c.id == id).ok_or_else(|| not_found(id))
    }

    pub fn add(
        &self,
        provider: &CloudProvider,
        name: &str,
        values: Values,
        account: Account,
    ) -> Result<Stored> {
        let name = name.trim();
        if name.chars().count() > MAX_NAME_CHARS {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_body",
                format!("name must be at most {MAX_NAME_CHARS} characters"),
            ));
        }
        self.modify(|file| {
            let taken = |n: &str| file.connections.iter().any(|c| c.name == n);
            let name = match name {
                "" => (1..)
                    .map(|i| if i == 1 { provider.name.clone() } else { format!("{} {i}", provider.name) })
                    .find(|n| !taken(n))
                    .expect("some suffix is free"),
                n => n.to_string(),
            };
            let id = unique_id("cc", fnv1a(name.as_bytes()) ^ unix_now().to_bits(), |id| {
                file.connections.iter().any(|c| c.id == id)
            });
            let mut c = Stored {
                id,
                provider: provider.id.clone(),
                name,
                created: rfc3339(unix_now()),
                status: CloudConnectionStatus::Ok,
                account: None,
                balance_usd: None,
                error: None,
                note: None,
                checked: None,
                values: values.as_map().clone(),
            };
            c.checked(Ok(account), Some(provider));
            file.connections.push(c.clone());
            Ok(c)
        })
    }

    pub fn update(&self, id: &str, change: impl FnOnce(&mut Stored)) -> Result<Stored> {
        self.modify(|file| {
            let c = file.connections.iter_mut().find(|c| c.id == id).ok_or_else(|| not_found(id))?;
            change(c);
            Ok(c.clone())
        })
    }

    pub fn remove(&self, id: &str, in_use: impl FnOnce() -> Result<()>) -> Result<()> {
        self.modify(|file| {
            let before = file.connections.len();
            file.connections.retain(|c| c.id != id);
            if file.connections.len() == before {
                return Err(not_found(id));
            }
            in_use()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{test_field, test_provider_info};
    use super::*;
    use folo_test_support::TestDir;

    fn provider() -> CloudProvider {
        CloudProvider {
            fields: vec![test_field("api_key", true, false), test_field("region", false, false)],
            ..test_provider_info("p", "Prov")
        }
    }

    #[test]
    fn short_secrets_are_hidden_whole() {
        for (input, want) in [
            ("rpa_0123456789abcd", "••••abcd"),
            ("12345678", "••••5678"),
            ("1234567", "••••"),
            ("", "••••"),
            ("ééééééééé1", "••••ééé1"),
        ] {
            assert_eq!(redact(input), want);
        }
    }

    #[test]
    fn names_get_numbers_and_values_stay_in_the_file() {
        let dir = TestDir::new("cloud-connections");
        let c = Connections::new(&dir.join("cloud"), dir.join("cloud").join(".lock"));
        let values = |k: &str| {
            Values::from(BTreeMap::from([("api_key".into(), k.into()), ("region".into(), "eu".into())]))
        };
        let p = provider();
        let a = c.add(&p, "", values("secret-aaaa-1111"), Account::default()).unwrap();
        let b = c.add(&p, " ", values("secret-bbbb-2222"), Account::default()).unwrap();
        let own = c.add(&p, "mine", values("secret-cccc-3333"), Account::default()).unwrap();
        assert_eq!((a.name.as_str(), b.name.as_str(), own.name.as_str()), ("Prov", "Prov 2", "mine"));
        assert_ne!(a.id, b.id);
        let shown = b.api(Some(&p));
        assert_eq!((shown.values["api_key"].as_str(), shown.values["region"].as_str()), ("••••2222", "eu"));
        assert!(!format!("{b:?}").contains("secret"));
        assert_eq!(c.get(&b.id).unwrap().values().get("api_key"), Some("secret-bbbb-2222"));

        assert_eq!(
            c.remove(&a.id, || Err(Error::conflict("connection_in_use", "busy"))).unwrap_err().body.code,
            "connection_in_use"
        );
        assert_eq!(c.list().unwrap().len(), 3);
        c.remove(&a.id, || Ok(())).unwrap();
        assert_eq!(c.get(&a.id).unwrap_err().body.code, "connection_not_found");
        assert_eq!(
            c.add(&p, &"x".repeat(MAX_NAME_CHARS + 1), values("k"), Account::default())
                .unwrap_err()
                .body
                .code,
            "invalid_body"
        );

        let path = dir.join("cloud").join("connections.json");
        std::fs::write(&path, b"{ nope").unwrap();
        assert_eq!(c.list().unwrap_err().body.code, "internal");
        assert!(c.add(&p, "", values("k"), Account::default()).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"{ nope");
    }

    #[test]
    fn checked_redacts_stored_secret_values_without_touching_plain_fields() {
        let p = provider();
        let mut stored = Stored {
            id: "cc_1".into(),
            provider: p.id.clone(),
            name: "Prov".into(),
            created: "2026-11-26T00:00:00Z".into(),
            status: CloudConnectionStatus::Ok,
            account: None,
            balance_usd: None,
            error: None,
            note: None,
            checked: None,
            values: BTreeMap::from([
                ("api_key".into(), "rpa_SUPER_SECRET+KEY/99".into()),
                ("region".into(), "eu-west-region-1".into()),
            ]),
        };
        stored.checked(
            Ok(Account {
                label: Some("eu-west-region-1 / rpa_SUPER_SECRET+KEY/99".into()),
                balance_usd: Some(5.0),
                note: Some(format!("note {}", folo_client::encode("rpa_SUPER_SECRET+KEY/99"))),
            }),
            Some(&p),
        );
        assert_eq!(
            (stored.account.as_deref(), stored.note.as_deref()),
            (Some("eu-west-region-1 / [redacted]"), Some("note [redacted]"))
        );
        stored.checked(
            Err(folo_cloud::Error::new(
                folo_cloud::ErrorKind::Auth,
                "rejected rpa_SUPER_SECRET+KEY/99 in eu-west-region-1",
            )),
            Some(&p),
        );
        assert_eq!(stored.error.as_deref(), Some("rejected [redacted] in eu-west-region-1"));
    }
}
