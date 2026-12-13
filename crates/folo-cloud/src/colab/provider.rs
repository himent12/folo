//! [`Colab`] as a [`Provider`]: check Colab subscription, list eligible GPU runtime specs, launch/bootstrap,
//! poll readiness, find by name, and delete runtimes via `colaboratory.googleapis.com/v1beta`.

use folo_api::{CloudOffer, CloudProvider};
use serde_json::json;

use super::offers::parse_offer;
use super::ws;
use super::{
    COLAB_SCOPE, CONTENT_PREFIX, Colab, ConnectionInfo, ContentsReply, ListRuntimesResponse, MAX_OP_POLLS,
    MAX_START_CONFIRM_POLLS, Operation, PROXY_TOKEN_HEADER, QUOTA_PROJECT_FIELD, Runtime, Subscription,
    TerminalReply, WORKER_FAILED_FILE, WORKER_SCRIPT_FILE, WORKER_STARTED_FILE, WORKER_TOKEN_FILE,
    WORKER_URL_FILE, bootstrap_script, quota_headers, random_uuid_v4, runtime_id_of,
};
use crate::bootstrap;
use crate::google_auth::{CREDENTIALS_FIELD, Credentials};
use crate::{
    Account, Error, ErrorKind, InstanceState, LaunchSpec, Provider, Result, Values, WORKER_BASE_URL_FIELD,
    WORKER_PORT, cloud_field,
};

impl Provider for Colab {
    fn info(&self) -> CloudProvider {
        CloudProvider {
            id: "colab".into(),
            name: "Google Colab".into(),
            about: "Provisions a GPU runtime through the Google Colab API using your Colab Pro / Pro+ / Google AI \
                    Ultra compute units and deletes it when the run ends."
                .into(),
            docs_url: Some("https://colab.research.google.com/".into()),
            fields: vec![
                cloud_field(
                    CREDENTIALS_FIELD,
                    "Google OAuth ADC JSON",
                    true,
                    true,
                    Some("{\"type\":\"authorized_user\",…}"),
                    "Contents of application_default_credentials.json created with a Desktop OAuth client \
                     (`gcloud auth application-default login --client-id-file=client_secret.json \
                     --scopes=openid,https://www.googleapis.com/auth/cloud-platform,\
                     https://www.googleapis.com/auth/userinfo.email,\
                     https://www.googleapis.com/auth/colaboratory`) after enabling colaboratory.googleapis.com \
                     (refreshable user credentials are required so FOLO can always delete the runtime when a \
                     run ends).",
                ),
                cloud_field(
                    QUOTA_PROJECT_FIELD,
                    "Quota project ID",
                    false,
                    false,
                    Some("my-gcp-project"),
                    "Optional Google Cloud project ID with colaboratory.googleapis.com enabled for the \
                     `x-goog-user-project` header (auto-detected from application_default_credentials.json when \
                     omitted).",
                ),
                cloud_field(
                    WORKER_BASE_URL_FIELD,
                    "Worker download URL",
                    false,
                    false,
                    Some("https://example.com/folo"),
                    "Where runtimes download FOLO from (install.sh and the release archive) when not the public \
                     release of this version: a mirror, or your own build.",
                ),
            ],
            provisions: true,
            self_terminates: false,
        }
    }

    fn check(&self, values: &Values) -> Result<Account> {
        let (creds, quota_project) = self.parse_connection(values)?;
        if let Some(url) = values.get(WORKER_BASE_URL_FIELD) {
            bootstrap::check_base_url(url)?;
        }
        let base_url = crate::worker_base_url(values, env!("CARGO_PKG_VERSION"));
        bootstrap::check_base_url(&base_url)?;
        let token = self.token(&creds)?;
        let headers = quota_headers(quota_project.as_deref());
        let reply = self.api.get_with_headers(
            &format!("{}/v1beta/subscription", self.api_base),
            &token,
            &headers,
            &creds.secrets(),
        )?;
        if !reply.is_success() {
            return Err(self.failure(&reply, &creds));
        }
        let sub: Subscription = reply.json()?;
        let label = match sub.tier.as_str() {
            "SUBSCRIPTION_TIER_PRO_PLUS" => "Colab Pro+ / AI Ultra".into(),
            "SUBSCRIPTION_TIER_PRO" => "Colab Pro".into(),
            "SUBSCRIPTION_TIER_FREE" => "Colab Free".into(),
            "" => "Google Colab".into(),
            other => reply.scrub(other),
        };
        let mut notes = Vec::new();
        let problem = self.download_problem(&base_url);
        if let Some(problem) = &problem {
            notes.push(sentence(problem));
        }
        if needs_source(&base_url, TAGGED, problem.is_some()) {
            notes.push("A GPU swarm needs a public FOLO revision or a matching worker mirror. Building from source uses compute units.".into());
        }
        Ok(Account {
            label: Some(label),
            balance_usd: None,
            note: (!notes.is_empty()).then(|| notes.join(" ")),
        })
    }

    fn offers(&self, values: &Values) -> Result<Vec<CloudOffer>> {
        let (creds, quota_project) = self.parse_connection(values)?;
        let token = self.token(&creds)?;
        self.catalog(&token, &creds, quota_project.as_deref())
    }

    fn supports_swarm(&self) -> bool {
        true
    }

    fn check_swarm_balance(&self, values: &Values) -> Result<()> {
        let (creds, _) = self.parse_connection(values)?;
        let token = self.token(&creds)?;
        // Same usage endpoint as Google's Colab CLI. The subscription endpoint alone cannot tell
        // whether paid compute units remain. Do not include a usage response in errors or logs.
        let host =
            if self.allow_insecure_loopback { &self.api_base } else { "https://colab.research.google.com" };
        let headers = [
            ("Accept", "application/json"),
            ("X-Colab-Client-Agent", concat!("folo/", env!("CARGO_PKG_VERSION"))),
        ];
        let reply = self.api.get_with_headers(
            &format!("{host}/tun/m/ccu-info?authuser=0"),
            &token,
            &headers,
            &creds.secrets(),
        )?;
        let unknown = || {
            Error::new(
                ErrorKind::Unavailable,
                "cannot verify a positive Google Colab compute-unit balance for distributed training",
            )
        };
        if !reply.is_success() {
            return Err(unknown());
        }
        let body = reply.body.strip_prefix(b")]}'").unwrap_or(&reply.body);
        let usage: serde_json::Value = serde_json::from_slice(body).map_err(|_| unknown())?;
        let balance = &usage["currentBalance"];
        let units = balance
            .as_f64()
            .or_else(|| balance.as_str()?.parse::<f64>().ok())
            .filter(|n| n.is_finite())
            .ok_or_else(unknown)?;
        if units <= 0.0 {
            return Err(Error::new(
                ErrorKind::Refused,
                "distributed training requires a positive paid Google Colab compute-unit balance",
            ));
        }
        Ok(())
    }

    fn launch_swarm_worker(
        &self,
        values: &Values,
        spec: &LaunchSpec,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<String> {
        self.launch_worker(values, spec, Some(cancelled))
    }

    fn launch(&self, values: &Values, spec: &LaunchSpec) -> Result<String> {
        self.launch_worker(values, spec, None)
    }

    fn state(&self, values: &Values, provider_ref: &str) -> Result<InstanceState> {
        let (creds, quota_project) = self.parse_connection(values)?;
        check_runtime_id(provider_ref)?;
        let token = self.token(&creds)?;
        let Some(runtime) = self.get_runtime(&token, &creds, quota_project.as_deref(), provider_ref)? else {
            return Ok(InstanceState::Gone);
        };
        let Some(conn) = runtime.connection_info.filter(|c| !c.url.is_empty() && !c.token.is_empty()) else {
            return Ok(InstanceState::Starting);
        };
        validate_proxy_url(&conn.url, self.allow_insecure_loopback)?;
        // Check failure first so a crashed worker with a stale URL file is immediately reported as Stopped.
        if self.read_content(&conn, WORKER_FAILED_FILE)?.is_some() {
            return Ok(InstanceState::Stopped);
        }
        if let Some(raw_url) = self.read_content(&conn, WORKER_URL_FILE)? {
            let url = raw_url.trim().trim_end_matches('/');
            if is_valid_tunnel_url(url) {
                return Ok(InstanceState::running(url));
            }
        }
        Ok(InstanceState::Starting)
    }

    fn find(&self, values: &Values, name: &str) -> Result<Vec<String>> {
        let (creds, quota_project) = self.parse_connection(values)?;
        let token = self.token(&creds)?;
        let headers = quota_headers(quota_project.as_deref());
        let reply = self.api.get_with_headers(
            &format!("{}/v1beta/runtimes", self.api_base),
            &token,
            &headers,
            &creds.secrets(),
        )?;
        if !reply.is_success() {
            return Err(self.failure(&reply, &creds));
        }
        let list: ListRuntimesResponse = reply.json()?;
        let want_id = runtime_id_of(name);
        let want_name = format!("runtimes/{want_id}");
        let mut out = Vec::new();
        for rt in list.runtimes {
            if rt.name == want_name || rt.name == want_id {
                let id = rt.name.strip_prefix("runtimes/").unwrap_or(&rt.name).to_string();
                check_runtime_id(&id)?;
                out.push(id);
            }
        }
        Ok(out)
    }

    fn terminate(&self, values: &Values, provider_ref: &str) -> Result<()> {
        let (creds, quota_project) = self.parse_connection(values)?;
        check_runtime_id(provider_ref)?;
        // Even an OAuth refresh plus DELETE should fit the controller's 30 s
        // shutdown window. Keep the token cache, but use a separate HTTP agent
        // so a busy worker proxy cannot delay deletion.
        let cleanup = Self {
            api: crate::http::Api::with_timeout("Google Colab", std::time::Duration::from_secs(10)),
            ..self.clone()
        };
        let token = cleanup.token(&creds)?;
        cleanup.delete_runtime(&token, &creds, quota_project.as_deref(), provider_ref)
    }
}

const TAGGED: bool = matches!(env!("FOLO_RELEASE_TAGGED").as_bytes(), b"true");

pub(super) fn needs_source(base: &str, tagged: bool, missing: bool) -> bool {
    let official = concat!("https://github.com/himent12/folo/releases/download/v", env!("CARGO_PKG_VERSION"));
    base.trim_end_matches('/') == official && (!tagged || missing)
}

fn check_pending(cancelled: &dyn Fn() -> bool) -> Result<()> {
    if cancelled() {
        return Err(Error::new(ErrorKind::Unavailable, "Colab swarm launch cancelled during allocation"));
    }
    Ok(())
}

impl Colab {
    // Only a tagged build can assume the versioned installer has this worker protocol.
    // For a checkout use the exact public source. Explicit mirrors remain authoritative.
    fn worker_source(&self, base: &str, swarm: bool) -> Result<Option<&'static str>> {
        let problem =
            if swarm && needs_source(base, TAGGED, false) { None } else { self.download_problem(base) };
        if swarm && needs_source(base, TAGGED, problem.is_some()) {
            let sha = env!("FOLO_SOURCE_REVISION");
            if !sha.is_empty()
                && matches!(
                    crate::http::status_of(&format!(
                        "https://raw.githubusercontent.com/himent12/folo/{sha}/crates/folo-server/src/swarm/mod.rs"
                    )),
                    Ok(200)
                )
            {
                return Ok(Some(sha));
            }
            return Err(Error::new(
                ErrorKind::NoWorker,
                "this FOLO revision is not available for Colab swarm workers. Use a public build or set worker_base_url to a matching Linux release",
            ));
        }
        problem.map_or(Ok(None), |message| Err(Error::new(ErrorKind::NoWorker, message)))
    }

    fn launch_worker(
        &self,
        values: &Values,
        spec: &LaunchSpec,
        cancel: Option<&dyn Fn() -> bool>,
    ) -> Result<String> {
        let swarm = cancel.is_some();
        let cancelled = cancel.unwrap_or(&|| false);
        let (creds, quota_project) = self.parse_connection(values)?;
        let (accelerator, shape) = parse_offer(&spec.offer_id).ok_or_else(|| {
            Error::new(ErrorKind::NoOffer, format!("Google Colab has no offer `{}`", spec.offer_id))
        })?;
        if spec.token.is_empty() {
            return Err(Error::new(ErrorKind::Invalid, "a worker needs a token"));
        }
        let source = self.worker_source(&spec.worker_base_url, swarm)?;
        let script = bootstrap_script(&spec.worker_base_url, WORKER_PORT, spec.lifetime_s, swarm, source)?;
        let token = self.token(&creds)?;
        let runtime_id = runtime_id_of(&spec.name);
        let request_id = random_uuid_v4()?;
        let headers = quota_headers(quota_project.as_deref());
        let create_url = format!(
            "{}/v1beta/runtimes?runtimeId={}&requestId={}",
            self.api_base,
            folo_client::encode(&runtime_id),
            folo_client::encode(&request_id),
        );
        // Google's CreateRuntime takes variant/accelerator/shape directly under `runtimeSpec` (no `key` wrapper).
        let body = json!({
            "runtimeSpec": {
                "variant": "VARIANT_GPU",
                "accelerator": accelerator,
                "shape": shape,
            }
        });
        let mut extra = creds.secrets();
        extra.push(&spec.token);
        if cancelled() {
            return Err(Error::new(ErrorKind::Refused, "Colab swarm launch cancelled before allocation"));
        }
        let reply = self.api.post_with_headers(&create_url, &token, &headers, &body, &extra)?;
        if !reply.is_success() {
            return Err(self.failure(&reply, &creds));
        }
        let op: Operation = reply.json()?;
        let runtime = match self.wait_operation(&token, &creds, quota_project.as_deref(), op, cancelled) {
            Ok(rt) => rt,
            Err(err) => {
                // If the operation outcome is unknown (poll error / timeout), best-effort delete the runtime
                // id we requested and keep returning `Unavailable` so the control-plane reaper stays armed.
                if err.kind == ErrorKind::Unavailable
                    && let Ok(fresh) = self.token(&creds)
                {
                    let _ = self.delete_runtime(&fresh, &creds, quota_project.as_deref(), &runtime_id);
                }
                return Err(err);
            }
        };
        let created_id = runtime.name.strip_prefix("runtimes/").unwrap_or(&runtime_id).to_string();
        if let Err(err) = check_runtime_id(&created_id) {
            return Err(self.cleanup_after_bootstrap_failure(
                &creds,
                quota_project.as_deref(),
                &runtime_id,
                err,
            ));
        }

        let fresh_token = self.token(&creds).unwrap_or(token);
        let conn = match runtime.connection_info {
            Some(c) if !c.url.is_empty() && !c.token.is_empty() => c,
            _ => match self
                .get_runtime(&fresh_token, &creds, quota_project.as_deref(), &created_id)
                .ok()
                .flatten()
                .and_then(|r| r.connection_info)
                .filter(|c| !c.url.is_empty() && !c.token.is_empty())
            {
                Some(c) => c,
                None => {
                    return Err(self.cleanup_after_bootstrap_failure(
                        &creds,
                        quota_project.as_deref(),
                        &created_id,
                        Error::new(
                            ErrorKind::Unavailable,
                            "Google Colab created a runtime without connectionInfo",
                        ),
                    ));
                }
            },
        };
        if let Err(err) = self.bootstrap_runtime(&conn, &spec.token, &script, cancelled) {
            return Err(self.cleanup_after_bootstrap_failure(
                &creds,
                quota_project.as_deref(),
                &created_id,
                err,
            ));
        }
        Ok(created_id)
    }

    fn parse_connection(&self, values: &Values) -> Result<(Credentials, Option<String>)> {
        let creds = Credentials::from_values(values, self.default_token_uri())?;
        if creds.is_service_account() || creds.is_static_token() {
            return Err(Error::new(
                ErrorKind::Invalid,
                "Google Colab requires refreshable user OAuth credentials (application_default_credentials.json, \
                 not a service account or short-lived static access token) so FOLO can always delete the runtime \
                 when a run ends; enable colaboratory.googleapis.com, create a Desktop OAuth client, run `gcloud \
                 auth application-default login --client-id-file=client_secret.json \
                 --scopes=openid,https://www.googleapis.com/auth/cloud-platform,\
                 https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`, \
                 or use colab/folo_worker.ipynb from https://github.com/himent12/folo-examples with the `remote` provider",
            ));
        }
        let quota_project =
            values.get(QUOTA_PROJECT_FIELD).or_else(|| creds.quota_project_id()).map(str::to_string);
        if let Some(p) = &quota_project
            && (!p.bytes().all(|b| b.is_ascii_graphic()) || p.is_empty())
        {
            return Err(Error::new(
                ErrorKind::Invalid,
                format!("`{QUOTA_PROJECT_FIELD}` must not contain spaces or control characters"),
            ));
        }
        Ok((creds, quota_project))
    }

    fn token(&self, creds: &Credentials) -> Result<String> {
        self.tokens.access_token(&self.api, creds, COLAB_SCOPE, self.token_url_override.as_deref())
    }

    /// Best-effort deletes a newly created runtime after a bootstrap error. If deletion fails, returns
    /// `ErrorKind::Unavailable` so the control plane keeps its ledger entry armed for the reaper instead of
    /// forgetting a live Colab runtime.
    fn cleanup_after_bootstrap_failure(
        &self,
        creds: &Credentials,
        quota_project: Option<&str>,
        runtime_id: &str,
        err: Error,
    ) -> Error {
        let deleted =
            self.token(creds).and_then(|token| self.delete_runtime(&token, creds, quota_project, runtime_id));
        match deleted {
            Ok(()) => err,
            Err(del_err) => Error::new(
                ErrorKind::Unavailable,
                format!(
                    "{}; cleanup of Colab runtime {runtime_id} also failed ({del_err}); FOLO will retry \
                     termination in the background",
                    err.message
                ),
            ),
        }
    }

    fn wait_operation(
        &self,
        initial_token: &str,
        creds: &Credentials,
        quota_project: Option<&str>,
        mut op: Operation,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Runtime> {
        let headers = quota_headers(quota_project);
        let mut last_token = initial_token.to_string();
        for _ in 0..MAX_OP_POLLS {
            check_pending(cancelled)?;
            if op.done {
                let mut all_secrets = creds.secrets();
                all_secrets.push(last_token.as_str());
                if let Some(err) = op.error {
                    let kind = match err.code {
                        7 | 16 => ErrorKind::Auth,
                        6 | 8 | 9 => ErrorKind::Refused,
                        _ => ErrorKind::Unavailable,
                    };
                    let msg = if err.message.trim().is_empty() {
                        format!("Google Colab runtime creation failed (code {})", err.code)
                    } else {
                        format!(
                            "Google Colab runtime creation failed: {}",
                            crate::scrub(err.message.trim(), all_secrets.iter().copied())
                        )
                    };
                    return Err(Error::new(kind, msg));
                }
                let raw = op.response.ok_or_else(|| {
                    Error::new(
                        ErrorKind::Unavailable,
                        "Google Colab completed CreateRuntime without a runtime",
                    )
                })?;
                return serde_json::from_value(raw).map_err(|e| {
                    Error::new(
                        ErrorKind::Unavailable,
                        format!(
                            "Google Colab answered an invalid runtime: {}",
                            crate::scrub(&e.to_string(), all_secrets.iter().copied())
                        ),
                    )
                });
            }
            if op.name.is_empty() {
                return Err(Error::new(
                    ErrorKind::Unavailable,
                    "Google Colab returned an unfinished operation without a name",
                ));
            }
            let mut remaining = self.op_poll_interval;
            while !remaining.is_zero() {
                let step = remaining.min(std::time::Duration::from_millis(100));
                std::thread::sleep(step);
                check_pending(cancelled)?;
                remaining -= step;
            }
            // Refresh OAuth token inside the poll loop and always return `Unavailable` on poll failures
            // so the control plane keeps its ledger entry armed when CreateRuntime's outcome is unknown.
            last_token = self.token(creds).map_err(|e| Error::new(ErrorKind::Unavailable, e.message))?;
            let op_path = op.name.trim_start_matches('/');
            if op_path.is_empty()
                || op_path.contains("..")
                || op_path.contains('?')
                || op_path.contains('#')
                || !op_path.bytes().all(|b| b.is_ascii_graphic())
            {
                return Err(Error::new(
                    ErrorKind::Unavailable,
                    "Google Colab returned an invalid operation path",
                ));
            }
            let url = format!("{}/v1/{op_path}", self.api_base);
            let reply = self.api.get_with_headers(&url, &last_token, &headers, &creds.secrets())?;
            if !reply.is_success() {
                let err = self.failure(&reply, creds);
                return Err(Error::new(ErrorKind::Unavailable, err.message));
            }
            op = reply.json()?;
        }
        Err(Error::new(ErrorKind::Unavailable, "Google Colab runtime creation timed out"))
    }

    fn get_runtime(
        &self,
        token: &str,
        creds: &Credentials,
        quota_project: Option<&str>,
        id: &str,
    ) -> Result<Option<Runtime>> {
        let headers = quota_headers(quota_project);
        let url = format!("{}/v1beta/runtimes/{}", self.api_base, folo_client::encode(id));
        let reply = self.api.get_with_headers(&url, token, &headers, &creds.secrets())?;
        if reply.status == 404 {
            return Ok(None);
        }
        if !reply.is_success() {
            return Err(self.failure(&reply, creds));
        }
        Ok(Some(reply.json()?))
    }

    fn delete_runtime(
        &self,
        token: &str,
        creds: &Credentials,
        quota_project: Option<&str>,
        id: &str,
    ) -> Result<()> {
        let headers = quota_headers(quota_project);
        let url = format!("{}/v1beta/runtimes/{}", self.api_base, folo_client::encode(id));
        let reply = self.api.delete_with_headers(&url, token, &headers, &creds.secrets())?;
        match reply.status {
            200..=299 | 404 => Ok(()),
            _ => Err(self.failure(&reply, creds)),
        }
    }

    fn bootstrap_runtime(
        &self,
        conn: &ConnectionInfo,
        worker_token: &str,
        script: &str,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        check_pending(cancelled)?;
        validate_proxy_url(&conn.url, self.allow_insecure_loopback)?;
        let base = conn.url.trim_end_matches('/');
        let hdrs = [(PROXY_TOKEN_HEADER, conn.token.as_str())];
        let secrets = [conn.token.as_str(), worker_token];
        // 1. Write the worker bearer token to /content/folo-token (deleted immediately by the script).
        let tok_body = json!({ "type": "file", "format": "text", "content": worker_token });
        let r1 = self.api.put_with_headers(
            &format!("{base}/api/contents/{CONTENT_PREFIX}/{WORKER_TOKEN_FILE}"),
            "",
            &hdrs,
            &tok_body,
            &secrets,
        )?;
        if !r1.is_success() {
            return Err(Error::new(
                ErrorKind::Unavailable,
                format!("uploading worker token to Colab runtime failed (HTTP {})", r1.status),
            ));
        }
        // 2. Write the bootstrap script to /content/folo-worker.sh.
        check_pending(cancelled)?;
        let script_body = json!({ "type": "file", "format": "text", "content": script });
        let r2 = self.api.put_with_headers(
            &format!("{base}/api/contents/{CONTENT_PREFIX}/{WORKER_SCRIPT_FILE}"),
            "",
            &hdrs,
            &script_body,
            &secrets,
        )?;
        if !r2.is_success() {
            return Err(Error::new(
                ErrorKind::Unavailable,
                format!("uploading bootstrap script to Colab runtime failed (HTTP {})", r2.status),
            ));
        }
        // 3. Create a Jupyter terminal and launch the script in the background over WebSocket.
        check_pending(cancelled)?;
        let r3 =
            self.api.post_with_headers(&format!("{base}/api/terminals"), "", &hdrs, &json!({}), &secrets)?;
        if !r3.is_success() {
            return Err(Error::new(
                ErrorKind::Unavailable,
                format!("creating a terminal on the Colab runtime failed (HTTP {})", r3.status),
            ));
        }
        let term: TerminalReply = r3.json()?;
        let cmd = format!(
            "chmod 600 /{CONTENT_PREFIX}/{WORKER_TOKEN_FILE} && nohup bash \
             /{CONTENT_PREFIX}/{WORKER_SCRIPT_FILE} > /{CONTENT_PREFIX}/folo-worker.log 2>&1 &\n"
        );
        ws::send_terminal_command(base, &term.name, &conn.token, &cmd, self.allow_insecure_loopback)?;
        // 4. Confirm the bootstrap script actually started executing before returning success.
        for _ in 0..MAX_START_CONFIRM_POLLS {
            check_pending(cancelled)?;
            if self.read_content(conn, WORKER_FAILED_FILE)?.is_some() {
                return Err(Error::new(
                    ErrorKind::Unavailable,
                    "Colab bootstrap script exited immediately after launch",
                ));
            }
            if self.read_content(conn, WORKER_STARTED_FILE)?.is_some()
                || self.read_content(conn, WORKER_URL_FILE)?.is_some()
            {
                return Ok(());
            }
            std::thread::sleep(self.op_poll_interval.min(std::time::Duration::from_millis(500)));
        }
        Err(Error::new(
            ErrorKind::Unavailable,
            "Colab bootstrap script did not start within the launch confirmation window",
        ))
    }

    fn read_content(&self, conn: &ConnectionInfo, file: &str) -> Result<Option<String>> {
        let base = conn.url.trim_end_matches('/');
        let hdrs = [(PROXY_TOKEN_HEADER, conn.token.as_str())];
        let url = format!("{base}/api/contents/{CONTENT_PREFIX}/{file}?content=1");
        let reply = self.api.get_with_headers(&url, "", &hdrs, &[conn.token.as_str()])?;
        if reply.status == 404 || !reply.is_success() {
            return Ok(None);
        }
        let body: ContentsReply = reply.json()?;
        Ok(body.content)
    }
}

/// Validates `connectionInfo.url` before sending proxy credentials or worker tokens.
fn validate_proxy_url(url: &str, allow_insecure_loopback: bool) -> Result<()> {
    if folo_client::check_base_url(url).is_err() {
        return Err(Error::new(ErrorKind::Unavailable, "Colab returned an invalid runtime proxy URL"));
    }
    let uri: http::Uri = url
        .parse()
        .map_err(|_| Error::new(ErrorKind::Unavailable, "Colab returned an invalid runtime proxy URL"))?;
    let host = uri.host().unwrap_or_default().trim_matches(['[', ']']);
    let allowed = match uri.scheme_str() {
        Some(s) if s.eq_ignore_ascii_case("https") => true,
        Some(s) if s.eq_ignore_ascii_case("http") && allow_insecure_loopback && ws::is_loopback(host) => true,
        _ => false,
    };
    allowed
        .then_some(())
        .ok_or_else(|| Error::new(ErrorKind::Unavailable, "Colab runtime proxy URL must use https://"))
}

/// Constrains worker URLs read from Colab's readiness file to `https://<slug>.trycloudflare.com`.
pub fn is_valid_tunnel_url(url: &str) -> bool {
    if !url.starts_with("https://") || folo_client::check_base_url(url).is_err() {
        return false;
    }
    let Ok(uri) = url.parse::<http::Uri>() else { return false };
    let host = uri.host().unwrap_or_default().to_ascii_lowercase();
    let Some(slug) = host.strip_suffix(".trycloudflare.com") else { return false };
    !slug.is_empty()
        && slug.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && uri.port().is_none()
        && matches!(uri.path(), "" | "/")
}

fn check_runtime_id(id: &str) -> Result<()> {
    let valid = !id.is_empty()
        && id.len() <= 63
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    valid
        .then_some(())
        .ok_or_else(|| Error::new(ErrorKind::Invalid, format!("`{id}` is not a Colab runtime id")))
}

fn sentence(message: &str) -> String {
    let mut chars = message.chars();
    let first = chars.next().map(|c| c.to_uppercase().collect::<String>()).unwrap_or_default();
    format!("{first}{}.", chars.as_str().trim_end_matches('.'))
}
