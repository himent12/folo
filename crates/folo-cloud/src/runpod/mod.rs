//! RunPod (docs/CLOUD.md, `runpod`): an on-demand GPU pod per run, rented through RunPod's REST API v2
//! (<https://docs.runpod.io/api-reference-v2>), and the account's email and balance through its GraphQL API (REST
//! v2 has no account endpoint).
//!
//! A pod runs [`IMAGE`] with the [`bootstrap`](crate::bootstrap) script as its command, the worker's token in
//! `FOLO_TOKEN` and `NVIDIA_DRIVER_CAPABILITIES=all`, exposing [`WORKER_PORT`](crate::WORKER_PORT) through RunPod's
//! HTTPS proxy (`https://<pod id>-7878.proxy.runpod.net`). It terminates itself with [`SELF_TERMINATE`].

mod offers;
mod provider;

use std::collections::BTreeMap;

use folo_api::CloudOffer;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize};

use crate::http::{Api, Reply};
use crate::{Account, Error, ErrorKind, Result};
use offers::{Cloud, offer};

/// RunPod's REST API v2.
pub const API_URL: &str = "https://api.runpod.io/v2";
/// RunPod's GraphQL API (the account's email and balance).
pub const GRAPHQL_URL: &str = "https://api.runpod.io/graphql";
/// Where a pod's HTTP port is served: `{id}` is the pod id, `{port}` the port inside the pod.
pub const PROXY_URL: &str = "https://{id}-{port}.proxy.runpod.net";
/// The image a pod starts from.
pub const IMAGE: &str = "ubuntu:22.04";
/// Replaces [`IMAGE`], for experiments.
pub const IMAGE_ENV: &str = "FOLO_CLOUD_RUNPOD_IMAGE";

/// The body of the bootstrap's `self_terminate` for a pod: RunPod sets `RUNPOD_POD_ID` and a pod-scoped
/// `RUNPOD_API_KEY` in every pod; `runpodctl` is the fallback.
pub const SELF_TERMINATE: &str = r#"  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    log "error: RUNPOD_POD_ID is not set"
    return 1
  fi
  curl -fsS --max-time 30 --request DELETE --url "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" \
    --header "Authorization: Bearer ${RUNPOD_API_KEY:-}" \
    || runpodctl pod delete "$RUNPOD_POD_ID" \
    || runpodctl remove pod "$RUNPOD_POD_ID""#;

const API_KEY: &str = "api_key";
const PAGE_SIZE: u32 = 100;
const MAX_PAGES: usize = 100;
const MAX_DETAIL_CHARS: usize = 300;
const REJECTED: &str = "RunPod rejected this API key";
const CANNOT_MANAGE_PODS: &str = "this RunPod API key cannot manage pods: give it read and write access to Pods \
                                  (RunPod console → Settings → API Keys)";

/// RunPod: GPU pods rented per run.
#[derive(Clone, Debug)]
pub struct RunPod {
    api: Api,
    rest: String,
    graphql: String,
    proxy: String,
    probe: bool,
}

impl Default for RunPod {
    fn default() -> RunPod {
        RunPod::new()
    }
}

impl RunPod {
    /// The provider against its real service.
    pub fn new() -> RunPod {
        RunPod { probe: true, ..RunPod::with_urls(API_URL, GRAPHQL_URL, PROXY_URL) }
    }

    /// The provider against other URLs (a test fixture): REST base (`.../v2`), GraphQL endpoint, and proxy pattern.
    pub fn with_urls(rest: &str, graphql: &str, proxy: &str) -> RunPod {
        RunPod {
            api: Api::new("RunPod"),
            rest: rest.trim_end_matches('/').to_string(),
            graphql: graphql.to_string(),
            proxy: proxy.to_string(),
            probe: false,
        }
    }

    fn download_problem(&self, base_url: &str) -> Option<String> {
        self.probe.then(|| crate::worker_download(base_url).problem()).flatten()
    }

    fn get_json<T: DeserializeOwned>(&self, url: &str, key: &str) -> Result<(T, Reply)> {
        let reply = self.api.get(url, key)?;
        if !reply.is_success() {
            return Err(self.failure(&reply));
        }
        Ok((reply.json()?, reply))
    }

    fn failure(&self, reply: &Reply) -> Error {
        let problem = Problem::of(reply);
        let with = |what: &str| match &problem.text {
            Some(detail) => format!("{what}: {detail}"),
            None => what.to_string(),
        };
        match reply.status {
            401 => Error::new(ErrorKind::Auth, REJECTED),
            402 => Error::new(ErrorKind::Refused, with("RunPod refused: the account's balance is too low")),
            403 => Error::new(ErrorKind::Auth, CANNOT_MANAGE_PODS),
            400 | 409 => Error::new(ErrorKind::Refused, with("RunPod refused")),
            422 => {
                let mut msg =
                    with("RunPod did not accept FOLO's request (a FOLO bug or a change of RunPod's API)");
                if !problem.errors.is_empty() {
                    msg = format!("{msg} ({})", problem.errors.join("; "));
                }
                Error::new(
                    ErrorKind::Unavailable,
                    folo_api::codes::cap(&msg, folo_api::codes::MAX_MESSAGE_CHARS),
                )
            }
            429 => Error::new(
                ErrorKind::Unavailable,
                "RunPod is rate limiting this API key; try again in a minute",
            ),
            s => Error::new(ErrorKind::Unavailable, with(&format!("RunPod answered {s}"))),
        }
    }

    fn account(&self, key: &str) -> Option<Account> {
        let query = serde_json::json!({ "query": "query { myself { email clientBalance } }" });
        let reply = self.api.post(&self.graphql, key, &query).ok().filter(Reply::is_success)?;
        let me = reply.json::<Graphql>().ok()?.data?.myself?;
        Some(Account {
            label: me.email.filter(|e| !e.is_empty()).map(|e| reply.scrub(&e)),
            balance_usd: me.client_balance,
            note: None,
        })
    }

    fn pod_url(&self, id: &str) -> String {
        format!("{}/pods/{id}", self.rest)
    }

    fn pods(&self, key: &str, cursor: Option<&str>) -> Result<PodList> {
        let mut url = format!("{}/pods?limit={PAGE_SIZE}", self.rest);
        if let Some(c) = cursor {
            url = format!("{url}&cursor={}", folo_client::encode(c));
        }
        Ok(self.get_json(&url, key)?.0)
    }

    fn catalog(&self, key: &str, cloud: Cloud) -> Result<Vec<CloudOffer>> {
        let url = format!(
            "{}/catalog/gpus?include=AVAILABILITY&product=POD&cloud={}&count=1",
            self.rest,
            cloud.wire()
        );
        let (mut list, reply): (GpuList, _) = self.get_json(&url, key)?;
        for g in &mut list.gpus {
            g.name = reply.scrub(if g.name.is_empty() { &g.id } else { &g.name });
        }
        Ok(list.gpus.iter().filter_map(|g| offer(g, cloud)).collect())
    }
}

/// `POST /v2/pods` body: exactly the documented fields FOLO sets.
#[derive(Serialize)]
struct CreatePod<'a> {
    name: &'a str,
    image: &'a str,
    gpu: GpuRequest<'a>,
    cloud: &'static str,
    disk: u32,
    ports: [&'a str; 1],
    env: BTreeMap<&'static str, &'a str>,
    entrypoint: [&'static str; 2],
    cmd: [&'a str; 1],
}

#[derive(Serialize)]
struct GpuRequest<'a> {
    id: &'a str,
    count: u32,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Pod {
    id: String,
    name: String,
    status: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct PodList {
    pods: Vec<Pod>,
    pagination: Pagination,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Pagination {
    next_cursor: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct GpuList {
    gpus: Vec<GpuType>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct GpuType {
    id: String,
    name: String,
    manufacturer: String,
    #[serde(deserialize_with = "number")]
    memory: Option<f64>,
    secure: bool,
    community: bool,
    price: Prices,
    availability: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Prices {
    #[serde(deserialize_with = "number")]
    secure: Option<f64>,
    #[serde(deserialize_with = "number")]
    community: Option<f64>,
}

/// Scrubbed, capped error text extracted from an `application/problem+json` (or raw) reply.
struct Problem {
    text: Option<String>,
    errors: Vec<String>,
}

impl Problem {
    fn of(reply: &Reply) -> Problem {
        #[derive(Default, Deserialize)]
        #[serde(default)]
        struct Raw {
            title: Option<String>,
            detail: Option<String>,
            errors: Option<Vec<serde_json::Value>>,
        }
        let (raw_doc, fallback) = match serde_json::from_slice::<Raw>(&reply.body) {
            Ok(p) => (p, None),
            Err(_) => (Raw::default(), Some(String::from_utf8_lossy(&reply.body).into_owned())),
        };
        // Scrub the whole text before capping so a credential straddling the cut leaves nothing behind.
        let text = [raw_doc.detail, raw_doc.title, fallback]
            .into_iter()
            .flatten()
            .map(|t| reply.scrub(&t))
            .find(|t| !t.trim().is_empty())
            .map(|t| folo_api::codes::cap(t.trim(), MAX_DETAIL_CHARS));
        let errors = raw_doc
            .errors
            .into_iter()
            .flatten()
            .map(|v| {
                let s = match &v {
                    serde_json::Value::String(s) => reply.scrub(s),
                    other => reply.scrub(&other.to_string()),
                };
                folo_api::codes::cap(&s, MAX_DETAIL_CHARS)
            })
            .collect();
        Problem { text, errors }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Graphql {
    data: Option<GraphqlData>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct GraphqlData {
    myself: Option<Myself>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Myself {
    email: Option<String>,
    #[serde(deserialize_with = "number")]
    client_balance: Option<f64>,
}

/// A finite number that may arrive as a JSON number, a numeric string or `null`.
fn number<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Option<f64>, D::Error> {
    let val = match serde_json::Value::deserialize(d)? {
        serde_json::Value::Number(n) => n.as_f64(),
        serde_json::Value::String(s) => s.trim().parse().ok(),
        _ => None,
    };
    Ok(val.filter(|v| v.is_finite()))
}

#[cfg(test)]
mod tests;
