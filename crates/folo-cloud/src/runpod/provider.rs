//! [`RunPod`] as a [`Provider`]: check a connection, list offers, launch a pod, look it up, find it by name and
//! terminate it.

use std::collections::{BTreeMap, HashSet};

use folo_api::{CloudOffer, CloudProvider};

use super::offers::{Cloud, parse_offer};
use super::{
    API_KEY, CreatePod, GpuRequest, IMAGE, IMAGE_ENV, MAX_PAGES, Pod, Problem, RunPod, SELF_TERMINATE,
};
use crate::bootstrap;
use crate::{
    Account, Error, ErrorKind, InstanceState, LaunchSpec, Provider, Result, Values, WORKER_BASE_URL_FIELD,
    WORKER_PORT, cloud_field,
};

impl Provider for RunPod {
    fn info(&self) -> CloudProvider {
        CloudProvider {
            id: "runpod".into(),
            name: "RunPod".into(),
            about: "Rents an on-demand GPU pod on RunPod for each run and terminates it when the run ends."
                .into(),
            docs_url: Some("https://www.runpod.io/console/user/settings".into()),
            fields: vec![
                cloud_field(
                    API_KEY,
                    "API key",
                    true,
                    true,
                    Some("rpa_…"),
                    "RunPod console → Settings → API Keys; the key needs read and write access to pods.",
                ),
                cloud_field(
                    WORKER_BASE_URL_FIELD,
                    "Worker download URL",
                    false,
                    false,
                    Some("https://example.com/folo"),
                    "Where instances download FOLO from (install.sh and the release archive) when not the public \
                     release of this version: a mirror, or your own build.",
                ),
            ],
            provisions: true,
            self_terminates: true,
        }
    }

    fn check(&self, values: &Values) -> Result<Account> {
        let key = api_key(values)?;
        if let Some(url) = values.get(WORKER_BASE_URL_FIELD) {
            bootstrap::check_base_url(url)?;
        }
        let base_url = crate::worker_base_url(values, env!("CARGO_PKG_VERSION"));
        bootstrap::check_base_url(&base_url)?;
        let reply = self.api.get(&format!("{}/pods?limit=1", self.rest), key)?;
        if !reply.is_success() {
            return Err(self.failure(&reply));
        }
        let mut account = self.account(key).unwrap_or_default();
        account.note = self.download_problem(&base_url).map(|p| sentence(&p));
        Ok(account)
    }

    fn offers(&self, values: &Values) -> Result<Vec<CloudOffer>> {
        let key = api_key(values)?;
        let (secure, community) = std::thread::scope(|s| {
            let community = std::thread::Builder::new()
                .name("folo-runpod-catalog".into())
                .spawn_scoped(s, || self.catalog(key, Cloud::Community))
                .ok();
            let secure = self.catalog(key, Cloud::Secure);
            let community = match community {
                Some(h) => h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)),
                None => self.catalog(key, Cloud::Community),
            };
            (secure, community)
        });
        let mut offers = secure?;
        offers.extend(community?);
        offers.sort_by(|a, b| {
            let price = |o: &CloudOffer| o.price_per_hour.unwrap_or(0.0);
            price(a).total_cmp(&price(b)).then_with(|| a.gpu.cmp(&b.gpu)).then_with(|| a.id.cmp(&b.id))
        });
        Ok(offers)
    }

    fn launch(&self, values: &Values, spec: &LaunchSpec) -> Result<String> {
        let key = api_key(values)?;
        let (gpu, cloud) = parse_offer(&spec.offer_id).ok_or_else(|| {
            Error::new(
                ErrorKind::NoOffer,
                format!(
                    "RunPod has no offer `{}` (offers are `<GPU type>@secure` or `<GPU type>@community`)",
                    spec.offer_id
                ),
            )
        })?;
        if spec.token.is_empty() {
            return Err(Error::new(ErrorKind::Invalid, "a worker needs a token"));
        }
        if spec.disk_gb == 0 {
            return Err(Error::new(ErrorKind::Invalid, "a pod needs at least 1 GB of disk"));
        }
        let script = bootstrap::script(&bootstrap::Spec {
            base_url: &spec.worker_base_url,
            port: WORKER_PORT,
            lifetime_s: spec.lifetime_s,
            terminate: SELF_TERMINATE,
        })?;
        if let Some(problem) = self.download_problem(&spec.worker_base_url) {
            return Err(Error::new(ErrorKind::NoWorker, problem));
        }
        let image = std::env::var(IMAGE_ENV).ok().filter(|i| !i.trim().is_empty());
        let port = format!("{WORKER_PORT}/http");
        let body = CreatePod {
            name: &spec.name,
            image: image.as_deref().unwrap_or(IMAGE).trim(),
            gpu: GpuRequest { id: gpu, count: 1 },
            cloud: cloud.wire(),
            disk: spec.disk_gb,
            ports: [&port],
            env: BTreeMap::from([("FOLO_TOKEN", spec.token.as_str()), ("NVIDIA_DRIVER_CAPABILITIES", "all")]),
            entrypoint: ["/bin/bash", "-c"],
            cmd: [&script],
        };
        let reply = self.api.post_with_secrets(&format!("{}/pods", self.rest), key, &body, &[&spec.token])?;
        match reply.status {
            200..=299 => {
                let pod: Pod = reply.json()?;
                check_pod_id(&pod.id).map_err(|_| {
                    Error::new(ErrorKind::Unavailable, "RunPod created a pod but did not answer with its id")
                })?;
                Ok(pod.id)
            }
            403 => Err(Error::new(
                ErrorKind::Refused,
                match Problem::of(&reply).text {
                    Some(detail) => format!("RunPod refused the pod: {detail}"),
                    None => "RunPod refused the pod".into(),
                },
            )),
            404 => Err(Error::new(ErrorKind::NoOffer, format!("RunPod does not offer the GPU type `{gpu}`"))),
            _ => Err(self.failure(&reply)),
        }
    }

    fn state(&self, values: &Values, provider_ref: &str) -> Result<InstanceState> {
        let key = api_key(values)?;
        check_pod_id(provider_ref)?;
        let reply = self.api.get(&self.pod_url(provider_ref), key)?;
        if reply.status == 404 {
            return Ok(InstanceState::Gone);
        }
        if !reply.is_success() {
            return Err(self.failure(&reply));
        }
        let pod: Pod = reply.json()?;
        match pod.status.as_str() {
            "PROVISIONING" | "STARTING" => Ok(InstanceState::Starting),
            "RUNNING" => Ok(InstanceState::Running {
                url: self.proxy.replace("{id}", provider_ref).replace("{port}", &WORKER_PORT.to_string()),
            }),
            "EXITED" | "ERROR" => Ok(InstanceState::Stopped),
            "TERMINATED" => Ok(InstanceState::Gone),
            other => Err(Error::new(
                ErrorKind::Unavailable,
                format!(
                    "RunPod reports pod {provider_ref} as `{}`, a status FOLO does not know",
                    reply.scrub(other)
                ),
            )),
        }
    }

    fn find(&self, values: &Values, name: &str) -> Result<Vec<String>> {
        let key = api_key(values)?;
        let (mut ids, mut seen_ids, mut seen_cursors, mut cursor) =
            (Vec::new(), HashSet::new(), HashSet::new(), None);
        for _ in 0..MAX_PAGES {
            let page = self.pods(key, cursor.as_deref())?;
            for p in page.pods {
                if p.name == name && p.status != "TERMINATED" {
                    check_pod_id(&p.id).map_err(|_| {
                        Error::new(ErrorKind::Unavailable, "RunPod listed a live pod with an invalid id")
                    })?;
                    if seen_ids.insert(p.id.clone()) {
                        ids.push(p.id);
                    }
                }
            }
            match page.pagination.next_cursor.filter(|c| !c.is_empty()) {
                Some(next) if seen_cursors.insert(next.clone()) => cursor = Some(next),
                Some(_) => {
                    return Err(Error::new(
                        ErrorKind::Unavailable,
                        "RunPod returned a repeated pagination cursor while listing pods",
                    ));
                }
                None => return Ok(ids),
            }
        }
        Err(Error::new(ErrorKind::Unavailable, format!("RunPod listed more than {MAX_PAGES} pages of pods")))
    }

    fn terminate(&self, values: &Values, provider_ref: &str) -> Result<()> {
        let key = api_key(values)?;
        check_pod_id(provider_ref)?;
        let reply = self.api.delete(&self.pod_url(provider_ref), key)?;
        match reply.status {
            200..=299 | 404 => Ok(()),
            _ => Err(self.failure(&reply)),
        }
    }
}

fn sentence(message: &str) -> String {
    let mut chars = message.chars();
    let first = chars.next().map(|c| c.to_uppercase().collect::<String>()).unwrap_or_default();
    format!("{first}{}.", chars.as_str().trim_end_matches('.'))
}

fn api_key(values: &Values) -> Result<&str> {
    let key = values.require(API_KEY)?;
    key.bytes().all(|b| b.is_ascii_graphic()).then_some(key).ok_or_else(|| {
        Error::new(
            ErrorKind::Invalid,
            "`api_key` is not a RunPod API key: it contains spaces or control characters",
        )
    })
}

fn check_pod_id(id: &str) -> Result<()> {
    (!id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'))
        .then_some(())
        .ok_or_else(|| Error::new(ErrorKind::Invalid, format!("`{id}` is not a RunPod pod id")))
}
