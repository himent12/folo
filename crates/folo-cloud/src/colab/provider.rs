//! [`Colab`] as a [`Provider`]: check Colab subscription, list eligible GPU runtime specs, launch/bootstrap,
//! poll readiness, find by name, and delete runtimes via `colaboratory.googleapis.com/v1beta`.

use folo_api::{CloudOffer, CloudProvider};
use serde_json::json;

use super::offers::parse_offer;
use super::ws;
use super::{
    COLAB_SCOPE, Colab, ConnectionInfo, ContentsReply, ListRuntimesResponse, MAX_OP_POLLS, Operation,
    PROXY_TOKEN_HEADER, QUOTA_PROJECT_FIELD, Runtime, Subscription, TerminalReply, WORKER_FAILED_FILE,
    WORKER_SCRIPT_FILE, WORKER_TOKEN_FILE, WORKER_URL_FILE, bootstrap_script, quota_headers, random_uuid_v4,
    runtime_id_of,
};
use crate::bootstrap;
use crate::google_auth::{CREDENTIALS_FIELD, Credentials, STATIC_TOKEN_NOTE};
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
                    "Google OAuth JSON or token",
                    true,
                    true,
                    Some("{\"type\":\"authorized_user\",…}"),
                    "Contents of application_default_credentials.json from `gcloud auth application-default login \
                     --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory` \
                     (or an OAuth2 access token with the colaboratory scope).",
                ),
                cloud_field(
                    QUOTA_PROJECT_FIELD,
                    "Quota project ID",
                    false,
                    false,
                    Some("my-gcp-project"),
                    "Optional Google Cloud project ID for the `x-goog-user-project` header (auto-detected from \
                     application_default_credentials.json when omitted).",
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
        if creds.is_static_token() {
            notes.push(STATIC_TOKEN_NOTE.to_string());
        }
        if let Some(problem) = self.download_problem(&base_url) {
            notes.push(sentence(&problem));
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

    fn launch(&self, values: &Values, spec: &LaunchSpec) -> Result<String> {
        let (creds, quota_project) = self.parse_connection(values)?;
        let (accelerator, shape) = parse_offer(&spec.offer_id).ok_or_else(|| {
            Error::new(ErrorKind::NoOffer, format!("Google Colab has no offer `{}`", spec.offer_id))
        })?;
        if spec.token.is_empty() {
            return Err(Error::new(ErrorKind::Invalid, "a worker needs a token"));
        }
        let script = bootstrap_script(&spec.worker_base_url, WORKER_PORT, spec.lifetime_s)?;
        if let Some(problem) = self.download_problem(&spec.worker_base_url) {
            return Err(Error::new(ErrorKind::NoWorker, problem));
        }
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
        let body = json!({
            "runtimeSpec": {
                "key": {
                    "variant": "VARIANT_GPU",
                    "accelerator": accelerator,
                    "shape": shape,
                }
            }
        });
        let mut extra = creds.secrets();
        extra.push(&spec.token);
        let reply = self.api.post_with_headers(&create_url, &token, &headers, &body, &extra)?;
        if !reply.is_success() {
            return Err(self.failure(&reply, &creds));
        }
        let op: Operation = reply.json()?;
        let runtime = self.wait_operation(&token, &creds, quota_project.as_deref(), op)?;
        let created_id = runtime.name.strip_prefix("runtimes/").unwrap_or(&runtime_id).to_string();
        check_runtime_id(&created_id)?;

        let conn = match runtime.connection_info {
            Some(c) if !c.url.is_empty() && !c.token.is_empty() => c,
            _ => self
                .get_runtime(&token, &creds, quota_project.as_deref(), &created_id)?
                .and_then(|r| r.connection_info)
                .ok_or_else(|| {
                    let _ = self.delete_runtime(&token, &creds, quota_project.as_deref(), &created_id);
                    Error::new(
                        ErrorKind::Unavailable,
                        "Google Colab created a runtime without connectionInfo",
                    )
                })?,
        };
        if let Err(err) = self.bootstrap_runtime(&conn, &spec.token, &script) {
            let _ = self.delete_runtime(&token, &creds, quota_project.as_deref(), &created_id);
            return Err(err);
        }
        Ok(created_id)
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
        if let Some(raw_url) = self.read_content(&conn, WORKER_URL_FILE)? {
            let url = raw_url.trim().trim_end_matches('/');
            if url.starts_with("https://") && folo_client::check_base_url(url).is_ok() {
                return Ok(InstanceState::running(url));
            }
        }
        if self.read_content(&conn, WORKER_FAILED_FILE)?.is_some() {
            return Ok(InstanceState::Stopped);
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
        let token = self.token(&creds)?;
        self.delete_runtime(&token, &creds, quota_project.as_deref(), provider_ref)
    }
}

impl Colab {
    fn parse_connection(&self, values: &Values) -> Result<(Credentials, Option<String>)> {
        let creds = Credentials::from_values(values, self.default_token_uri())?;
        if creds.is_service_account() {
            return Err(Error::new(
                ErrorKind::Invalid,
                "Google Colab compute units belong to a Google user account, not a service account; run `gcloud \
                 auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,\
                 https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory` \
                 and connect with application_default_credentials.json",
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

    fn wait_operation(
        &self,
        token: &str,
        creds: &Credentials,
        quota_project: Option<&str>,
        mut op: Operation,
    ) -> Result<Runtime> {
        let headers = quota_headers(quota_project);
        for _ in 0..MAX_OP_POLLS {
            if op.done {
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
                            crate::scrub(err.message.trim(), creds.secrets())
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
                        format!("Google Colab answered an invalid runtime: {e}"),
                    )
                });
            }
            if op.name.is_empty() {
                return Err(Error::new(
                    ErrorKind::Unavailable,
                    "Google Colab returned an unfinished operation without a name",
                ));
            }
            std::thread::sleep(self.op_poll_interval);
            let op_path = op.name.trim_start_matches('/');
            let url = format!("{}/v1/{op_path}", self.api_base);
            let reply = self.api.get_with_headers(&url, token, &headers, &creds.secrets())?;
            if !reply.is_success() {
                return Err(self.failure(&reply, creds));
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

    fn bootstrap_runtime(&self, conn: &ConnectionInfo, worker_token: &str, script: &str) -> Result<()> {
        let base = conn.url.trim_end_matches('/');
        let hdrs = [(PROXY_TOKEN_HEADER, conn.token.as_str())];
        let secrets = [conn.token.as_str(), worker_token];
        // 1. Write the worker bearer token to /content/.folo-token (deleted immediately by the script).
        let tok_body = json!({ "type": "file", "format": "text", "content": worker_token });
        let r1 = self.api.put_with_headers(
            &format!("{base}/api/contents/{WORKER_TOKEN_FILE}"),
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
        let script_body = json!({ "type": "file", "format": "text", "content": script });
        let r2 = self.api.put_with_headers(
            &format!("{base}/api/contents/{WORKER_SCRIPT_FILE}"),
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
            "chmod 600 /content/{WORKER_TOKEN_FILE} && nohup bash /content/{WORKER_SCRIPT_FILE} > \
             /content/folo-worker.log 2>&1 &\n"
        );
        ws::send_terminal_command(base, &term.name, &conn.token, &cmd)
    }

    fn read_content(&self, conn: &ConnectionInfo, file: &str) -> Result<Option<String>> {
        let base = conn.url.trim_end_matches('/');
        let hdrs = [(PROXY_TOKEN_HEADER, conn.token.as_str())];
        let url = format!("{base}/api/contents/{file}?content=1");
        let reply = self.api.get_with_headers(&url, "", &hdrs, &[conn.token.as_str()])?;
        if reply.status == 404 {
            return Ok(None);
        }
        if !reply.is_success() {
            return Ok(None);
        }
        let body: ContentsReply = reply.json()?;
        Ok(body.content)
    }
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
