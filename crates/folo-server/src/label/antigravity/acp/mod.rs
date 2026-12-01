//! Single-turn ACP v1 JSON-RPC session orchestration, live session state, and mode/model/effort invariant enforcement.

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::process::unexpected_exit;
use super::protocol::{
    ConfigOption, UsageTracker, find_effort_option, find_mode_option, find_model_option, is_effort_option,
    is_restricted_mode, match_option_value, parse_config_options, parse_legacy_models, pick_safe_mode,
    prompt_blocks, reject_permission, resolve_effort_value, resolve_model_and_effort, rpc_failure,
    suffix_matches_effort,
};
use super::split_effort_suffix;
use crate::label::agent::{AgentError, AgentReply, AgentRequest, Failure, POLL};

pub(super) const CANCEL_GRACE: Duration = Duration::from_millis(500);
pub(super) const EXIT_DRAIN: Duration = Duration::from_millis(250);
const MAX_DRAIN_LINES: usize = 256;
const DRAIN_BUDGET: Duration = Duration::from_millis(250);

pub(super) struct DriveOutcome {
    pub result: Result<AgentReply, AgentError>,
    pub kill_immediately: bool,
}

#[derive(Clone)]
pub(super) enum StdoutLine {
    Line(String),
    Error(String),
}

#[allow(clippy::too_many_arguments)]
pub(super) fn drive_acp_inner(
    req: &AgentRequest<'_>,
    work: &Path,
    timeout: Duration,
    cancel_grace: Duration,
    send: &mut dyn FnMut(&Value) -> bool,
    recv: &mpsc::Receiver<StdoutLine>,
    stderr_text: &dyn Fn() -> String,
    parent_exited: &mut dyn FnMut() -> bool,
) -> DriveOutcome {
    let mut s = SessionState {
        pin_default_model: req.model.map(str::trim).is_none_or(str::is_empty),
        ..Default::default()
    };
    let mut sess = AcpSession {
        req,
        deadline: Instant::now() + timeout,
        cancel_grace,
        next_id: 1,
        send,
        recv,
        stderr_text,
        parent_exited,
        s: &mut s,
    };
    let result = sess.run(work);
    DriveOutcome { result, kill_immediately: s.kill_immediately }
}

#[derive(Default)]
struct SessionState {
    sid: String,
    config_options: Vec<ConfigOption>,
    mode_option_seen: bool,
    model_option_seen: bool,
    effort_option_seen: bool,
    legacy_mode: Option<String>,
    mode_notified: bool,
    config_updated: bool,
    enforce_mode: bool,
    enforce_config: bool,
    pin_default_model: bool,
    expected_model: Option<String>,
    expected_effort: Option<String>,
    effort_on_model: bool,
    usage: UsageTracker,
    reply_text: String,
    kill_immediately: bool,
}

struct AcpSession<'a> {
    req: &'a AgentRequest<'a>,
    deadline: Instant,
    cancel_grace: Duration,
    next_id: u64,
    send: &'a mut dyn FnMut(&Value) -> bool,
    recv: &'a mpsc::Receiver<StdoutLine>,
    stderr_text: &'a dyn Fn() -> String,
    parent_exited: &'a mut dyn FnMut() -> bool,
    s: &'a mut SessionState,
}

impl AcpSession<'_> {
    fn kill_err(&mut self, err: AgentError) -> AgentError {
        self.s.kill_immediately = true;
        err
    }
    fn cancel_err(&mut self) -> AgentError {
        let u = self.s.usage.to_usage(0);
        self.kill_err(AgentError::Cancelled(u))
    }
    fn fail_err(&mut self, msg: impl Into<String>) -> AgentError {
        let f = Failure { used: self.s.usage.to_usage(0), ..Failure::new(msg) };
        self.kill_err(AgentError::Failed(f))
    }
    fn exit_err(&mut self, kill: bool) -> AgentError {
        self.s.kill_immediately |= kill;
        unexpected_exit(&self.s.usage, self.stderr_text)
    }
    fn check_active(&mut self) -> Result<(), AgentError> {
        if self.req.cancel.load(Ordering::Relaxed) {
            return Err(self.cancel_err());
        }
        if Instant::now() >= self.deadline {
            let u = self.s.usage.to_usage(0);
            return Err(self.kill_err(AgentError::Timeout(u)));
        }
        Ok(())
    }
    fn send_cancel(&mut self) {
        if !self.s.sid.is_empty() {
            let _ = (self.send)(
                &json!({ "jsonrpc": "2.0", "method": "session/cancel", "params": { "sessionId": self.s.sid } }),
            );
        }
    }
    fn abort_policy(&mut self, msg: impl Into<String>) -> AgentError {
        self.send_cancel();
        self.fail_err(msg)
    }
    fn current_model(&self) -> Option<&str> {
        find_model_option(&self.s.config_options).and_then(|o| o.current_value.as_deref())
    }

    fn apply_config_snapshot(&mut self, opts: Vec<ConfigOption>) {
        self.s.mode_option_seen |= find_mode_option(&opts).is_some();
        if let Some(m) = find_model_option(&opts) {
            self.s.model_option_seen = true;
            if self.s.pin_default_model && self.s.expected_model.is_none() {
                self.s.expected_model = m.current_value.clone();
            }
        }
        self.s.effort_option_seen |= find_effort_option(&opts).is_some();
        self.s.config_options = opts;
    }

    fn verify_mode(&self) -> Result<(), AgentError> {
        let bad = |c: &str| {
            AgentError::Unavailable(format!(
                "`agy acp` is in non-restricted mode `{c}`; refusing to run in labeling mode"
            ))
        };
        if let Some(opt) = find_mode_option(&self.s.config_options) {
            match opt.current_value.as_deref() {
                Some(c) if is_restricted_mode(c) => {}
                Some(c) => return Err(bad(c)),
                None => {
                    return Err(AgentError::Unavailable(
                        "`agy acp` advertised a mode selector without a current restricted mode".into(),
                    ));
                }
            }
        } else if self.s.mode_option_seen {
            return Err(AgentError::Unavailable(
                "`agy acp` omitted `mode` from its updated `configOptions`; refusing to run in labeling mode"
                    .into(),
            ));
        }
        if let Some(c) = self.s.legacy_mode.as_deref().filter(|m| !is_restricted_mode(m)) {
            return Err(bad(c));
        }
        Ok(())
    }

    fn verify_expected_config(&self) -> Result<(), String> {
        if let Some(w) = self.s.expected_model.as_deref() {
            verify_option("model", w, find_model_option(&self.s.config_options), self.s.model_option_seen)?;
        }
        if let Some(w) = self.s.expected_effort.as_deref() {
            let opt = find_effort_option(&self.s.config_options);
            if opt.is_none() && !self.s.effort_option_seen && !self.s.effort_on_model {
                return Err(format!(
                    "`agy acp` does not report or allow setting reasoning effort `{w}` in this session"
                ));
            }
            verify_option("effort", w, opt, self.s.effort_option_seen)?;
        }
        Ok(())
    }

    fn check_policy(&self) -> Result<(), AgentError> {
        if self.s.enforce_mode {
            self.verify_mode()?;
        }
        if self.s.enforce_config {
            self.verify_expected_config().map_err(AgentError::failed)?;
        }
        Ok(())
    }

    fn handle_line(
        &mut self,
        line: &str,
        expected_id: Option<u64>,
        collect: bool,
        cancelling: bool,
    ) -> Result<Option<Value>, AgentError> {
        let Ok(msg) = serde_json::from_str::<Value>(line) else { return Ok(None) };
        if let (Some(req_id), Some(method)) = (msg.get("id"), msg["method"].as_str()) {
            let resp = if method == "session/request_permission" {
                reject_permission(req_id, &msg["params"])
            } else {
                json!({ "jsonrpc": "2.0", "id": req_id, "error": { "code": -32601, "message": "Method not supported in labeling mode" } })
            };
            let _ = (self.send)(&resp);
            return Ok(None);
        }
        if msg["method"].as_str() == Some("session/update") {
            let u = &msg["params"]["update"];
            match u["sessionUpdate"].as_str() {
                Some("agent_message_chunk") if collect && !cancelling => {
                    if u["content"]["type"] == "text"
                        && let Some(t) = u["content"]["text"].as_str()
                    {
                        self.s.reply_text.push_str(t);
                    }
                }
                Some("usage_update") => self.s.usage.observe(u, true),
                Some("tool_call" | "tool_call_update") => {
                    return Err(self.abort_policy("Antigravity attempted to invoke a tool in labeling mode"));
                }
                Some("current_mode_update") => {
                    let mode = u["currentModeId"].as_str().unwrap_or("");
                    (self.s.legacy_mode, self.s.mode_notified) = (Some(mode.to_string()), true);
                    if self.s.enforce_mode && !is_restricted_mode(mode) {
                        return Err(self.abort_policy(format!(
                            "Antigravity switched to non-restricted mode `{mode}` in labeling mode"
                        )));
                    }
                }
                Some("config_option_update") => {
                    self.s.config_updated = true;
                    self.apply_config_snapshot(parse_config_options(u.get("configOptions")));
                    if self.s.enforce_mode
                        && let Err(AgentError::Unavailable(why)) = self.verify_mode()
                    {
                        return Err(self.abort_policy(why));
                    }
                    if self.s.enforce_config
                        && let Err(why) = self.verify_expected_config()
                    {
                        return Err(self.abort_policy(why));
                    }
                }
                _ => {}
            }
            return Ok(None);
        }
        Ok((expected_id.is_some() && msg.get("id").and_then(Value::as_u64) == expected_id).then_some(msg))
    }

    fn flood_or_exit(&mut self) -> AgentError {
        if (self.parent_exited)() {
            self.exit_err(true)
        } else {
            self.fail_err("`agy acp` flooded stdout before the next request")
        }
    }

    fn drain(&mut self) -> Result<(), AgentError> {
        let drain_dl = (Instant::now() + DRAIN_BUDGET).min(self.deadline);
        let mut drained = 0usize;
        loop {
            self.check_active()?;
            match self.recv.try_recv() {
                Ok(StdoutLine::Error(why)) => return Err(self.fail_err(why)),
                Ok(StdoutLine::Line(line)) => {
                    if drained >= MAX_DRAIN_LINES || Instant::now() >= drain_dl {
                        return Err(self.flood_or_exit());
                    }
                    drained += 1;
                    let _ = self.handle_line(&line, None, false, false)?;
                    self.check_active()?;
                    if Instant::now() >= drain_dl {
                        return Err(self.flood_or_exit());
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {
                    return if (self.parent_exited)() { Err(self.exit_err(true)) } else { Ok(()) };
                }
                Err(mpsc::TryRecvError::Disconnected) => return Err(self.exit_err(false)),
            }
        }
    }

    fn call(&mut self, method: &str, params: Value, collect: bool) -> Result<Value, AgentError> {
        let id = self.next_id;
        self.next_id += 1;
        self.drain()?;
        self.check_policy()?;
        self.check_active()?;
        (self.s.mode_notified, self.s.config_updated) = (false, false);
        let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        if !(self.send)(&msg) {
            return Err(self.exit_err(false));
        }
        let (mut cancel_dl, mut exit_dl, mut next_poll) = (None, None, Instant::now());
        loop {
            if cancel_dl.is_none() && self.req.cancel.load(Ordering::Relaxed) {
                self.s.kill_immediately = true;
                self.send_cancel();
                if !self.s.sid.is_empty() && collect && !self.cancel_grace.is_zero() {
                    cancel_dl = Some(Instant::now() + self.cancel_grace);
                } else {
                    return Err(self.cancel_err());
                }
            }
            let now = Instant::now();
            if exit_dl.is_none() && now >= next_poll {
                if (self.parent_exited)() {
                    exit_dl = Some(now + EXIT_DRAIN);
                } else {
                    next_poll = now + POLL;
                }
            }
            let rem = [Some(self.deadline), cancel_dl, exit_dl]
                .into_iter()
                .flatten()
                .min()
                .unwrap()
                .saturating_duration_since(now);
            if rem.is_zero() {
                if cancel_dl.is_some_and(|e| now >= e) {
                    return Err(self.cancel_err());
                }
                if exit_dl.is_some_and(|e| now >= e) {
                    return Err(self.exit_err(true));
                }
                self.send_cancel();
                let u = self.s.usage.to_usage(0);
                return Err(self.kill_err(AgentError::Timeout(u)));
            }
            let poll_wait = if exit_dl.is_none() {
                rem.min(POLL).min(next_poll.saturating_duration_since(now))
            } else {
                rem.min(POLL)
            };
            let cancelling = cancel_dl.is_some();
            match self.recv.recv_timeout(poll_wait) {
                Ok(StdoutLine::Error(why)) => {
                    return Err(if cancelling { self.cancel_err() } else { self.fail_err(why) });
                }
                Ok(StdoutLine::Line(line)) => {
                    if let Some(resp) = self.handle_line(&line, Some(id), collect, cancelling)? {
                        if collect && let Some(res) = resp.get("result") {
                            self.s.usage.observe(res, false);
                        }
                        if cancelling {
                            return Err(self.cancel_err());
                        }
                        if let Some(err) = resp.get("error") {
                            return Err(AgentError::Failed(rpc_failure(err, self.s.usage.to_usage(0))));
                        }
                        return Ok(resp.get("result").cloned().unwrap_or(Value::Null));
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(if cancelling {
                        AgentError::Cancelled(self.s.usage.to_usage(0))
                    } else {
                        self.exit_err(false)
                    });
                }
            }
        }
    }

    fn set_config(&mut self, config_id: &str, value: &str, empty_err: AgentError) -> Result<(), AgentError> {
        let updated = self.call(
            "session/set_config_option",
            json!({ "sessionId": self.s.sid, "configId": config_id, "value": value }),
            false,
        )?;
        let refreshed = parse_config_options(updated.get("configOptions"));
        if refreshed.is_empty() {
            return Err(empty_err);
        }
        self.apply_config_snapshot(refreshed);
        Ok(())
    }

    fn run(&mut self, work: &Path) -> Result<AgentReply, AgentError> {
        let init = self.call("initialize", json!({ "protocolVersion": 1, "clientCapabilities": {}, "clientInfo": { "name": "folo", "version": env!("CARGO_PKG_VERSION") } }), false)?;
        if init["protocolVersion"].as_u64() != Some(1) {
            return Err(AgentError::Unavailable(format!(
                "`agy acp` negotiated unsupported ACP protocol version ({}); expected 1",
                init["protocolVersion"]
            )));
        }
        let caps = &init["agentCapabilities"];
        if !self.req.images.is_empty() && caps["promptCapabilities"]["image"].as_bool() != Some(true) {
            return Err(AgentError::Unavailable(
                "`agy acp` does not advertise inline image prompt support".into(),
            ));
        }
        let sys_append = caps["_meta"]["antigravity"]["systemPrompt"]["append"].as_bool() == Some(true);
        let close_supported = caps["sessionCapabilities"].get("close").is_some_and(|v| !v.is_null());

        let cwd = super::protocol::abs_dir(work)
            .map_err(|e| AgentError::Unavailable(format!("resolving session cwd: {e}")))?;
        let mut new_params = json!({ "cwd": folo_api::json::path(&cwd), "mcpServers": [] });
        if sys_append {
            let append = format!(
                "{}\nDo not call any tools or read any files; every image is already attached inline. Reply with one JSON object and nothing else.",
                self.req.system
            );
            new_params["_meta"] = json!({ "antigravity": { "systemPrompt": { "append": append } } });
        }
        let session = self.call("session/new", new_params, false)?;
        self.s.sid = session["sessionId"]
            .as_str()
            .ok_or_else(|| AgentError::Unavailable("`agy acp` returned no sessionId".into()))?
            .into();
        self.apply_config_snapshot(parse_config_options(session.get("configOptions")));
        if self.s.pin_default_model
            && self.s.expected_model.is_none()
            && let Some(cur) = session.get("models").and_then(|m| m["currentModelId"].as_str())
        {
            self.s.expected_model = Some(cur.into());
        }
        if !self.s.mode_notified && !self.s.mode_option_seen {
            self.s.legacy_mode =
                session.get("modes").and_then(|m| m["currentModeId"].as_str()).map(str::to_string);
        }
        self.drain()?;
        self.enforce_restricted_mode(&session)?;
        self.configure_model_and_effort(&session)?;

        self.s.enforce_config = true;
        self.drain()?;
        self.check_policy()?;
        self.check_active()?;

        let prompt_res = self.call(
            "session/prompt",
            json!({ "sessionId": self.s.sid, "prompt": prompt_blocks(self.req, sys_append) }),
            true,
        )?;
        if close_supported {
            let _ = (self.send)(
                &json!({ "jsonrpc": "2.0", "id": self.next_id, "method": "session/close", "params": { "sessionId": self.s.sid } }),
            );
        }
        match prompt_res["stopReason"].as_str().unwrap_or("end_turn") {
            "cancelled" => Err(self.cancel_err()),
            "refusal" => Err(AgentError::Failed(Failure {
                used: self.s.usage.to_usage(1),
                ..Failure::new("Antigravity refused the prompt")
            })),
            _ if self.s.reply_text.trim().is_empty() => Err(if self.s.usage.seen() {
                AgentError::Failed(Failure {
                    used: self.s.usage.to_usage(0),
                    ..Failure::new("`agy` printed no reply")
                })
            } else {
                AgentError::Unavailable("`agy` printed no reply".into())
            }),
            _ => Ok(AgentReply {
                text: std::mem::take(&mut self.s.reply_text),
                usage: self.s.usage.to_usage(1),
            }),
        }
    }

    fn enforce_restricted_mode(&mut self, session: &Value) -> Result<(), AgentError> {
        let no_safe = |c: &str| {
            AgentError::Unavailable(format!(
                "`agy acp` started in non-restricted mode `{c}` and offers no restricted mode"
            ))
        };
        if let Some(opt) = find_mode_option(&self.s.config_options).cloned() {
            if !opt.current_value.as_deref().is_some_and(is_restricted_mode) {
                let safe = pick_safe_mode(&opt.values)
                    .ok_or_else(|| no_safe(opt.current_value.as_deref().unwrap_or("<unset>")))?;
                self.set_config(
                    &opt.id,
                    &safe,
                    AgentError::Unavailable(
                        "`agy acp` did not return updated `configOptions` after setting mode".into(),
                    ),
                )?;
            }
        } else if let Some(modes) = session.get("modes").filter(|m| !m.is_null()) {
            let cur = self.s.legacy_mode.as_deref().unwrap_or("<unset>");
            if !is_restricted_mode(cur) {
                let avail: Vec<_> = modes["availableModes"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|m| {
                        Some((m["id"].as_str()?.into(), m["name"].as_str().or(m["id"].as_str())?.into()))
                    })
                    .collect();
                let safe = pick_safe_mode(&avail).ok_or_else(|| no_safe(cur))?;
                let _ =
                    self.call("session/set_mode", json!({ "sessionId": self.s.sid, "modeId": safe }), false)?;
                if !self.s.mode_notified {
                    self.s.legacy_mode = Some(safe);
                }
            }
        }
        self.verify_mode()?;
        self.s.enforce_mode = true;
        self.drain()
    }

    fn configure_model_and_effort(&mut self, session: &Value) -> Result<(), AgentError> {
        let legacy_opt = find_model_option(&self.s.config_options)
            .is_none()
            .then(|| {
                session.get("models").filter(|m| !m.is_null()).map(|models| ConfigOption {
                    id: "model".into(),
                    category: Some("model".into()),
                    current_value: models["currentModelId"].as_str().map(str::to_string),
                    values: parse_legacy_models(models),
                })
            })
            .flatten();
        let (want_model, desired_effort) = resolve_model_and_effort(
            self.req.model,
            self.req.effort,
            find_model_option(&self.s.config_options).or(legacy_opt.as_ref()),
            find_effort_option(&self.s.config_options).is_some(),
        );
        let (mut verified_legacy, mut legacy_switched) =
            (legacy_opt.as_ref().and_then(|o| o.current_value.clone()), None);
        let no_confirm = |kind: &str, v: &str| {
            AgentError::failed(format!(
                "`agy acp` did not return updated `configOptions` confirming {kind} `{v}`"
            ))
        };

        if let Some(model) = want_model {
            if let Some(opt) = find_model_option(&self.s.config_options).cloned() {
                self.s.expected_model = Some(model.clone());
                if !opt.is_current(&model) {
                    self.set_config(&opt.id, &model, no_confirm("model", &model))?;
                    self.verify_mode()?;
                }
            } else if let Some(lopt) = legacy_opt.as_ref() {
                let target = match match_option_value(&lopt.values, &model) {
                    Some(m) => m.to_string(),
                    None if lopt.values.is_empty() => model.clone(),
                    None => {
                        return Err(AgentError::failed(format!(
                            "`agy acp` does not offer model `{model}` in this session"
                        )));
                    }
                };
                self.s.expected_model = Some(target.clone());
                if !lopt.is_current(&target) {
                    let _ = self.call(
                        "session/set_model",
                        json!({ "sessionId": self.s.sid, "modelId": target }),
                        false,
                    )?;
                    legacy_switched = Some(target.clone());
                }
                verified_legacy = Some(target);
            } else {
                return Err(AgentError::failed(format!(
                    "`agy acp` does not allow selecting model `{model}` in this session"
                )));
            }
        } else if self.s.expected_model.is_none()
            && let Some(cur) = self.current_model().or(verified_legacy.as_deref())
        {
            self.s.expected_model = Some(cur.into());
        }
        self.drain()?;

        if let Some(target) = legacy_switched.as_deref()
            && !(self.s.config_updated
                && self.current_model().is_some_and(|m| m.eq_ignore_ascii_case(target)))
        {
            self.s
                .config_options
                .iter_mut()
                .filter(|o| is_effort_option(o))
                .for_each(|o| o.current_value = None);
        }

        if let Some(opt) = find_effort_option(&self.s.config_options).cloned() {
            let effort = resolve_effort_value(&desired_effort, &opt).map_err(AgentError::failed)?;
            self.s.expected_effort = Some(effort.clone());
            if !opt.is_current(&effort) {
                self.set_config(&opt.id, &effort, no_confirm("effort", &effort))?;
            }
        } else if self.s.effort_option_seen {
            return Err(AgentError::failed(format!(
                "`agy acp` omitted reasoning effort `{desired_effort}` from its updated `configOptions`"
            )));
        } else {
            let encoded = self.current_model().or(verified_legacy.as_deref())
                .and_then(|m| split_effort_suffix(m).filter(|(_, s)| suffix_matches_effort(s, &desired_effort)).map(|_| m.to_string()))
                .ok_or_else(|| AgentError::failed(format!("`agy acp` does not report or allow setting reasoning effort `{desired_effort}` in this session")))?;
            self.s.expected_model.get_or_insert(encoded);
            self.s.expected_effort = Some(desired_effort);
            self.s.effort_on_model = true;
        }
        Ok(())
    }
}

fn verify_option(kind: &str, want: &str, opt: Option<&ConfigOption>, seen: bool) -> Result<(), String> {
    if let Some(opt) = opt {
        match opt.current_value.as_deref() {
            Some(actual) if actual.eq_ignore_ascii_case(want) => Ok(()),
            Some(actual) => {
                Err(format!("`agy acp` selected {kind} `{actual}` instead of requested `{want}`"))
            }
            None => Err(format!("`agy acp` omitted current {kind} value for requested `{want}`")),
        }
    } else if seen {
        Err(format!("`agy acp` omitted {kind} `{want}` from its latest `configOptions`"))
    } else {
        Ok(())
    }
}
