//! `folo label` with `--json`: flags, JSON records, and exit codes in-process and through `folo serve`
//! using scripted fake `claude` and `agy` CLIs.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use common::{
    argv, assert_match, folo_cmd_clean, json_lines, run_cmd_timeout, s as ps, spawn_serve, varr, vs as s,
    vstr, write_rgb,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};

const DEADLINE: Duration = Duration::from_secs(60);
const REPLY: &str = r#"{"type":"result","subtype":"success","is_error":false,"result":"{\"images\":[{\"image\":1,\"boxes\":[[\"car\",16,4.8,48,28.8]]}]}","usage":{"input_tokens":600,"output_tokens":40},"total_cost_usd":0.001}"#;

#[cfg(unix)]
fn make_exec(p: &Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn fake_claude(dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    if cfg!(windows) {
        let p = dir.join("claude.cmd");
        let txt = format!(
            "@echo off\r\nif \"%~1\"==\"--version\" (\r\n  echo 9.9.9 Claude Code\r\n  exit /b 0\r\n)\r\necho {REPLY}\r\n"
        );
        std::fs::write(&p, txt).unwrap();
        p
    } else {
        let p = dir.join("claude");
        let txt = format!(
            "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo '9.9.9 (Claude Code)'; exit 0; fi\nprintf '%s\\n' '{REPLY}'\n"
        );
        std::fs::write(&p, txt).unwrap();
        #[cfg(unix)]
        make_exec(&p);
        p
    }
}

fn photos(dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    for i in 0..5u8 {
        image::RgbImage::from_fn(64, 48, |x, y| image::Rgb([x as u8 * 4, y as u8 * 5, i * 40]))
            .save(dir.join(format!("p{i}.png")))
            .unwrap();
    }
    dir.to_path_buf()
}

struct Env {
    claude: PathBuf,
    no_codex: PathBuf,
    antigravity: PathBuf,
    user_home: PathBuf,
    after: Vec<String>,
}

impl Env {
    fn new(root: &Path) -> Env {
        let user_home = root.join("user-home");
        std::fs::create_dir_all(&user_home).unwrap();
        Env {
            claude: fake_claude(&root.join("bin")),
            no_codex: root.join("bin/no-codex"),
            antigravity: root.join("bin/no-antigravity"),
            user_home,
            after: vec![],
        }
    }

    fn with_antigravity(mut self, bin: PathBuf) -> Env {
        self.antigravity = bin;
        self
    }

    fn after(&self, args: &[&str]) -> Env {
        Env {
            claude: self.claude.clone(),
            no_codex: self.no_codex.clone(),
            antigravity: self.antigravity.clone(),
            user_home: self.user_home.clone(),
            after: self.after.iter().cloned().chain(args.iter().map(|a| (*a).into())).collect(),
        }
    }

    fn cmd(&self) -> Command {
        let mut c = folo_cmd_clean();
        c.env("HOME", &self.user_home)
            .env("USERPROFILE", &self.user_home)
            .env("FOLO_CLAUDE_BIN", &self.claude);
        c.env("FOLO_CODEX_BIN", &self.no_codex).env("FOLO_ANTIGRAVITY_BIN", &self.antigravity);
        c.env("FOLO_GPU_ADAPTER", "folo-cli-tests-no-such-adapter");
        c
    }

    fn label(&self, args: &[&str]) -> (i32, Vec<Value>, String) {
        let mut c = self.cmd();
        c.arg("label").args(args).args(&self.after).arg("--json");
        let (code, stdout, stderr) = run_cmd_timeout(c, DEADLINE);
        (code, json_lines(&stdout), stderr)
    }

    fn ok(&self, args: &[&str]) -> Value {
        let (code, mut records, err) = self.label(args);
        assert_eq!((code, records.len()), (0, 1), "{args:?}: {err} {records:?}");
        records.remove(0)
    }

    fn ok_f(&self, prefix: &[&str], flags: &str) -> Value {
        self.ok(&argv(prefix, flags))
    }

    fn error(&self, args: &[&str], exit: i32) -> Value {
        let (code, records, err) = self.label(args);
        assert_eq!(code, exit, "{args:?}: {err}");
        records.last().unwrap()["error"].clone()
    }

    fn fails(&self, args: &[&str], exit: i32) -> String {
        vstr(&self.error(args, exit)["code"])
    }
}

#[test]
fn label_review_and_export_in_this_process() {
    let t = TestDir::new("cli-label");
    let (home, dir) = (t.join("home"), photos(&t.join("photos")));
    let env = Env::new(&t).after(&["--data-dir", ps(&home)]);

    let agents_v = env.ok(&["agents"]);
    let agents = varr(&agents_v["agents"]);
    assert_eq!(agents.len(), 3);
    assert_match(&agents[0], json!({"id": "claude", "version": "9.9.9"}));
    assert!(agents[1]["available"] == false && s(&agents[1]["hint"]).contains("FOLO_CODEX_BIN"));
    assert!(agents[2]["id"] == "antigravity" && agents[2]["available"] == false);
    assert!(s(&agents[2]["hint"]).contains("FOLO_ANTIGRAVITY_BIN"));

    let made = env.ok(&["create", "cars", "--classes", "car,person", "--path", ps(&dir)]);
    let job = vstr(&made["job_id"]);
    assert_match(&made, json!({"added": 5, "images": 5}));

    let (code, events, err) = env.label(&["start", &job, "--agent", "claude", "--batch", "1"]);
    assert_eq!(code, 0, "{err}");
    assert_match(&events[0], json!({"event": "started", "total": 5}));
    let fin =
        json!({"event": "finished", "counts": {"labeled": 5}, "run": {"outcome": "completed"}, "calls": 5});
    assert_match(events.last().unwrap(), fin);
    let e = env.error(&["start", &job, "--agent", "claude"], 2);
    assert!(e["code"] == "usage" && s(&e["hint"]).contains("--all"));

    let page = env.ok(&["images", &job, "--boxes", "--limit", "2"]);
    assert!(page["total"] == 5 && varr(&page["items"]).len() == 2 && page["next_offset"] == 2);
    assert_match(&page["items"][0], json!({"size": [64, 48], "boxes": [[0, 16, 5, 48, 29]]}));
    let (a, b) = (vstr(&page["items"][0]["id"]), vstr(&page["items"][1]["id"]));

    let out = t.join("view.jpg");
    let view = env.ok(&["view", &job, "-o", ps(&out), "--size", "256"]);
    assert!(
        view["image"]["id"] == a && view["to_review"] == 5 && Path::new(s(&view["path"])) == out.as_path()
    );
    let jpeg = image::open(&out).unwrap();
    assert_eq!((jpeg.width(), jpeg.height()), (64, 48));
    let rev = vstr(&view["image"]["revision"]);

    let source = std::fs::read(dir.join("p4.png")).unwrap();
    let spelled = dir.join("../photos").join(if cfg!(windows) { "P4.PNG" } else { "p4.png" });
    assert_eq!(env.fails(&["view", &job, &a, "-o", ps(&spelled)], 2), "usage");
    assert_eq!(std::fs::read(dir.join("p4.png")).unwrap(), source);

    let edit = ["set", &job, &a, "--relabel", "1=person", "--add", "car,0,0,16,12", "--size", "32x24"];
    assert_eq!(env.fails(&edit, 2), "usage");
    let set = env.ok(&[&edit[..], &["--expect", &rev]].concat());
    let want = json!({"boxes": [[1, 8, 2, 24, 14], [0, 0, 0, 16, 12]], "reviewed": true, "source": "manual"});
    assert_match(&set, want);
    assert_eq!(env.fails(&[&edit[..], &["--expect", &rev]].concat(), 1), "label_boxes_changed");
    let now = vstr(&set["revision"]);
    for extra in [
        "--add car,1,2 --size 64x48",
        "--box truck,0,0,9,9 --size 64x48",
        "--box car,0,0,9,9 --size 9",
        "--box car,0,0,9,9",
    ] {
        assert_eq!(env.fails(&argv(&["set", &job, &a, "--expect", &now], extra), 2), "usage");
    }

    let reviewed = env.ok(&["review", &job, &b, "nope"]);
    assert_match(&reviewed, json!({"updated": 1, "to_review": 3, "failed_total": 1}));
    assert_eq!(reviewed["failed"][0]["id"], "nope");
    assert_eq!(env.fails(&["review", &job, "nope", "--expect", "x"], 2), "usage");
    assert_eq!(env.fails(&["review", &job, "p", "--expect", "p=1-00000000"], 3), "image_not_found");
    let status = env.ok(&["status", &job, "--log", "0"]);
    assert!(status["reviewed"] == 2 && varr(&status["log"]).is_empty());

    let ds = env.ok(&["export", &job, "--name", "cars-v1", "--val-fraction", "0.2"]);
    assert_match(&ds, json!({"name": "cars-v1", "train": 4, "val": 1}));
    assert!(Path::new(s(&ds["path"])).join("data.yaml").is_file());
    assert_eq!(env.ok(&["jobs"])["jobs"][0]["dataset_id"], ds["dataset_id"]);

    let nf = json!({"code": "label_job_not_found", "hint": "`folo label jobs` lists the jobs"});
    assert_match(&env.error(&["status", "lb_nope"], 3), nf);
    let e = env.error(&["start", &job, "--agent", "codex", "--all"], 4);
    assert!(
        e["code"] == "not_supported"
            && s(&e["hint"]).contains("--agent")
            && s(&e["hint"]).contains("antigravity")
    );
    for (args, exit, code) in [
        (&["view", &job, "nope"][..], 3, "image_not_found"),
        (&["view", &job, "--from", "0"], 2, "usage"),
        (&["images", &job, "--limit", "0"], 2, "usage"),
    ] {
        assert_eq!(env.fails(args, exit), code);
    }

    view_keeps_the_photos(&env, &t, &[], None);
}

#[test]
fn label_through_a_folo_serve() {
    let t = TestDir::new("cli-label-serve");
    let env = Env::new(&t);
    let (home, dir) = (t.join("home"), photos(&t.join("photos")));
    let mut cmd = env.cmd();
    cmd.args(["serve", "--port", "0", "--json", "--data-dir", ps(&home)]).env("RUST_LOG", "warn");
    let (served, _) = spawn_serve(cmd, DEADLINE, false);
    let warm = folo_client::Client::with_timeouts(&served.url, Duration::from_secs(5), DEADLINE);
    warm.get::<Value>("/system").expect("folo serve answers /api/system");

    let (env_d, env_s) = (env.after(&["--data-dir", ps(&home)]), env.after(&["--server", &served.url]));
    let job = vstr(&env_d.ok(&["create", "cars", "--classes", "car", "--path", ps(&dir)])["job_id"]);

    let (code, events, err) = env_s.label(&["start", &job, "--agent", "claude", "--batch", "1", "--wait"]);
    assert_eq!(code, 0, "{err}");
    assert_match(events.last().unwrap(), json!({"event": "finished", "counts": {"labeled": 5}}));

    let a = vstr(&env_s.ok(&["images", &job, "--limit", "1"])["items"][0]["id"]);
    let p4 = dir.join("p4.png");
    let source = std::fs::read(&p4).unwrap();
    assert_eq!(env_s.fails(&["view", &job, &a, "-o", ps(&p4)], 2), "usage");
    assert_eq!(std::fs::read(&p4).unwrap(), source);
    view_keeps_the_photos(&env, &t, &["--server", &served.url], Some(&warm));

    let seen = vstr(&env_s.ok(&["images", &job, "--limit", "1", "--boxes"])["items"][0]["revision"]);
    let set = env_s.ok(&["set", &job, &a, "--clear", "--expect", &seen]);
    assert_match(&set, json!({"num_boxes": 0, "reviewed": true}));
    let exp = format!("{a}={}", s(&set["revision"]));
    assert_eq!(env_d.ok(&["review", &job, &a, "--undo", "--expect", &exp])["updated"], 1);
    assert_eq!(env_s.fails(&["status", "lb_nope"], 3), "label_job_not_found");

    let st = env_s.ok(&["start", &job, "--agent", "claude", "--images", &a, "--note", "again"]);
    assert_match(&st, json!({"job_id": job, "total": 1}));
    let start = Instant::now();
    loop {
        let st = env_s.ok(&["status", &job, "--log", "0"]);
        if st["status"] == "idle" {
            assert_eq!(st["run"]["outcome"], "completed");
            break;
        }
        assert!(start.elapsed() < DEADLINE, "never ended: {st}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn view_keeps_the_photos(env: &Env, t: &Path, args: &[&str], server: Option<&folo_client::Client>) {
    let env = env.after(args);
    let photos = [
        t.join("first/photo.png"),
        t.join("second/photo.png"),
        t.join("long").join(format!("{}.png", "a".repeat(115))),
    ];
    for p in &photos {
        write_rgb(p, 64, 48, [9, 9, 9]);
    }
    let job = vstr(&env.ok(&["create", "keep", "--classes", "car"])["job_id"]);
    let paths: Vec<&str> = photos.iter().map(|p| ps(p)).collect();
    env.ok(&[&["add", job.as_str()][..], &paths[..]].concat());
    let page = env.ok(&["images", &job]);
    let (id, file) = (|i: usize| s(&page["items"][i]["id"]), |i: usize| s(&page["items"][i]["file"]));
    assert_eq!((file(0), file(1)), ("photo.png", "photo-2.png"));
    if let Some(srv) = server {
        srv.delete(&format!("/label/jobs/{job}/images/{}", id(0))).unwrap();
    }
    let view = ["view", job.as_str(), id(2), "-o"];
    let before: Vec<_> = photos.iter().map(|p| std::fs::read(p).unwrap()).collect();
    let mut refused = vec![paths[1].to_string(), paths[2].to_string()];
    if cfg!(windows) {
        refused.push(format!("{}.", paths[1]));
    }
    for p in &refused {
        assert_eq!(env.fails(&[&view[..], &[p.as_str()]].concat(), 2), "usage", "{p}");
    }
    assert_eq!(photos.iter().map(|p| std::fs::read(p).unwrap()).collect::<Vec<_>>(), before);

    let preview = t.join("previews/photo-2.png");
    std::fs::create_dir_all(preview.parent().unwrap()).unwrap();
    for _ in 0..2 {
        std::fs::write(&preview, b"old").unwrap();
        env.ok(&[&view[..], &[ps(&preview)]].concat());
        assert_eq!(&std::fs::read(&preview).unwrap()[..2], [0xff, 0xd8]);
    }
    let new = t.join("previews/new.jpg");
    env.ok(&[&view[..], &[ps(&new)]].concat());
    assert!(new.is_file());
    assert_eq!(env.fails(&[&view[..], &[ps(&t.join("previews"))]].concat(), 1), "io_error");
    let e = env.error(&[&view[..], &[ps(&t.join("missing/x.jpg"))]].concat(), 1);
    assert!(e["code"] == "io_error" && s(&e["message"]).contains("missing/x.jpg: "));
}

fn fake_agy(dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    if cfg!(windows) {
        let ps1 = dir.join("fake_agy.ps1");
        std::fs::write(&ps1, r#"[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$curModel = 'gemini-3.8-flash'; $curThought = 'high'
function ConfigOptions { @(@{ id='model'; category='model'; currentValue=$curModel; options=@(@{ value='gemini-4-neon'; name='Gemini 4 Neon' }, @{ value='gemini-3.8-flash'; name='Gemini 3.8 Flash' }) }, @{ id='thought_level'; category='thought_level'; currentValue=$curThought; options=@(@{ value='low'; name='Low' }, @{ value='medium'; name='Medium' }, @{ value='high'; name='High' }, @{ value='xhigh'; name='XHigh' }) }) }
function Emit($obj) { [Console]::Out.WriteLine(($obj | ConvertTo-Json -Depth 12 -Compress)); [Console]::Out.Flush() }
while ($null -ne ($line = [Console]::In.ReadLine())) {
  if ([string]::IsNullOrWhiteSpace($line)) { continue }
  $msg = $line | ConvertFrom-Json
  switch ($msg.method) {
    'initialize' { Emit @{ jsonrpc='2.0'; id=$msg.id; result=@{ protocolVersion=1; agentCapabilities=@{ promptCapabilities=@{ image=$true }; sessionCapabilities=@{ close=@{} }; _meta=@{ antigravity=@{ systemPrompt=@{ append=$true } } } } } } }
    'session/new' { Emit @{ jsonrpc='2.0'; id=$msg.id; result=@{ sessionId='sess_fake_1'; configOptions=(ConfigOptions) } } }
    'session/set_config_option' { if ($msg.params.configId -eq 'model') { $curModel = $msg.params.value } elseif ($msg.params.configId -eq 'thought_level') { $curThought = $msg.params.value }; Emit @{ jsonrpc='2.0'; id=$msg.id; result=@{ configOptions=(ConfigOptions) } } }
    'session/prompt' {
      $hasImg = $false; foreach ($b in $msg.params.prompt) { if ($b.type -eq 'image' -and $b.mimeType -eq 'image/jpeg' -and -not [string]::IsNullOrEmpty($b.data)) { $hasImg = $true } }
      if (-not $hasImg -or $curModel -ne 'gemini-4-neon' -or $curThought -ne 'low') { Emit @{ jsonrpc='2.0'; id=$msg.id; error=@{ code=-32602; message="unexpected prompt state: img=$hasImg model=$curModel thought=$curThought" } } }
      else {
        [Console]::Out.WriteLine('{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"sess_fake_1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"{\"images\":[{\"image\":1,\"boxes\":[[\"car\",16,4.8,48,28.8]]}]}"}}}}')
        [Console]::Out.WriteLine('{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"sess_fake_1","update":{"sessionUpdate":"usage_update","used":600,"size":1000000,"inputTokens":600,"outputTokens":40,"cachedReadTokens":120}}}')
        [Console]::Out.Flush()
        Emit @{ jsonrpc='2.0'; id=$msg.id; result=@{ stopReason='end_turn'; usage=@{ inputTokens=600; cachedReadTokens=120; outputTokens=40; totalTokens=640 } } }
      }
    }
    'session/close' { Emit @{ jsonrpc='2.0'; id=$msg.id; result=@{} }; exit 0 }
  }
}
"#).unwrap();
        let cmd = dir.join("agy.cmd");
        std::fs::write(&cmd, "@echo off\r\nif \"%~1\"==\"--version\" (\r\n  echo 1.5.13\r\n  exit /b 0\r\n)\r\nif \"%~1\"==\"models\" (\r\n  echo gemini-4-neon-xhigh   Gemini 4 Neon ^(XHigh^)\r\n  echo gemini-3.8-flash-high   Gemini 3.8 Flash ^(High^)\r\n  exit /b 0\r\n)\r\nif \"%~1\"==\"acp\" (\r\n  powershell -NoProfile -ExecutionPolicy Bypass -File \"%~dp0fake_agy.ps1\"\r\n  exit /b %ERRORLEVEL%\r\n)\r\nexit /b 1\r\n").unwrap();
        cmd
    } else {
        let sh = dir.join("agy");
        std::fs::write(&sh, r#"#!/bin/sh
if [ "$1" = "--version" ]; then echo "1.5.13"; exit 0; fi
if [ "$1" = "models" ]; then printf 'gemini-4-neon-xhigh   Gemini 4 Neon (XHigh)\ngemini-3.8-flash-high   Gemini 3.8 Flash (High)\n'; exit 0; fi
if [ "$1" != "acp" ]; then exit 1; fi
cur_model="gemini-3.8-flash"; cur_thought="high"
cfg() { printf '[{"id":"model","category":"model","currentValue":"%s","options":[{"value":"gemini-4-neon","name":"Gemini 4 Neon"},{"value":"gemini-3.8-flash","name":"Gemini 3.8 Flash"}]},{"id":"thought_level","category":"thought_level","currentValue":"%s","options":[{"value":"low","name":"Low"},{"value":"medium","name":"Medium"},{"value":"high","name":"High"},{"value":"xhigh","name":"XHigh"}]}]' "$cur_model" "$cur_thought"; }
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1,"agentCapabilities":{"promptCapabilities":{"image":true},"sessionCapabilities":{"close":{}},"_meta":{"antigravity":{"systemPrompt":{"append":true}}}}}}\n' "$id" ;;
    *'"method":"session/new"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"sess_fake_1","configOptions":%s}}\n' "$id" "$(cfg)" ;;
    *'"method":"session/set_config_option"'*)
      case "$line" in *'"configId":"model"'*'"value":"gemini-4-neon"'*) cur_model="gemini-4-neon" ;; esac
      case "$line" in *'"configId":"thought_level"'*'"value":"low"'*) cur_thought="low" ;; esac
      printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":%s}}\n' "$id" "$(cfg)" ;;
    *'"method":"session/prompt"'*)
      case "$line" in
        *'"type":"image"'*'"mimeType":"image/jpeg"'*)
          if [ "$cur_model" = "gemini-4-neon" ] && [ "$cur_thought" = "low" ]; then
            printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"sess_fake_1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"{\\"images\\":[{\\"image\\":1,\\"boxes\\":[[\\"car\\",16,4.8,48,28.8]]}]}"}}}}\n'
            printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"sess_fake_1","update":{"sessionUpdate":"usage_update","used":600,"size":1000000,"inputTokens":600,"outputTokens":40,"cachedReadTokens":120}}}\n'
            printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"end_turn","usage":{"inputTokens":600,"cachedReadTokens":120,"outputTokens":40,"totalTokens":640}}}\n' "$id"
          else printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32602,"message":"unexpected config"}}\n' "$id"; fi ;;
        *) printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32602,"message":"missing image block"}}\n' "$id" ;;
      esac ;;
    *'"method":"session/close"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id"; exit 0 ;;
  esac
done
"#).unwrap();
        #[cfg(unix)]
        make_exec(&sh);
        sh
    }
}

#[test]
fn antigravity_labels_via_acp() {
    let t = TestDir::new("cli-label-agy");
    let (home, dir) = (t.join("home"), t.join("photos"));
    write_rgb(&dir.join("p0.png"), 64, 48, [80, 120, 160]);
    let env = Env::new(&t).with_antigravity(fake_agy(&t.join("bin"))).after(&["--data-dir", ps(&home)]);

    let agy_res = env.ok(&["agents"]);
    let agy = &agy_res["agents"][2];
    let want = json!({"id": "antigravity", "available": true, "version": "1.5.13", "default_model": null, "default_effort": "low"});
    assert_match(agy, want);
    let models: Vec<&str> = varr(&agy["models"]).iter().map(s).collect();
    assert!(models.contains(&"gemini-4-neon") && models.contains(&"gemini-3.8-flash"));

    let job = vstr(&env.ok(&["create", "street", "--classes", "car,person", "--path", ps(&dir)])["job_id"]);
    let fl = "--agent antigravity --model gemini-4-neon --batch 1 --wait";
    let (code, events, err) = env.label(&argv(&["start", &job], fl));
    assert!(code == 0 && events[0]["event"] == "started", "{err}");
    let fin = json!({"event": "finished", "counts": {"labeled": 1}, "calls": 1, "input_tokens": 600, "output_tokens": 40, "run": {"agent": "antigravity", "model": "gemini-4-neon", "outcome": "completed"}});
    assert_match(events.last().unwrap(), fin);
    assert_eq!(env.ok(&["images", &job, "--boxes"])["items"][0]["boxes"], json!([[0, 16, 5, 48, 29]]));
    let settings =
        std::fs::read_to_string(t.join("user-home/.gemini/antigravity-cli/folo-label/settings.json"))
            .unwrap();
    assert!(settings.contains("\"toolPermission\": \"strict\"") && settings.contains("\"read_file(*)\""));
    let bad = argv(&["start", &job], "--agent antigravity --model gemini-4-neon-xhigh --effort low --all");
    assert_eq!(env.fails(&bad, 2), "usage");
}

#[test]
fn numeric_class_name_round_trips_and_rejects_ambiguous_bare_token() {
    let t = TestDir::new("cli-label-numeric-class");
    let (home, dir) = (t.join("home"), t.join("photos"));
    write_rgb(&dir.join("p0.png"), 64, 48, [40, 80, 120]);
    let env = Env::new(&t).after(&["--data-dir", ps(&home)]);

    let job = vstr(&env.ok(&["create", "numeric", "--classes", "circle,0", "--path", ps(&dir)])["job_id"]);
    let item = env.ok(&["images", &job, "--boxes"])["items"][0].clone();
    let (img, rev) = (s(&item["id"]), s(&item["revision"]));

    let set = env
        .ok_f(&["set", &job, img, "--expect", rev], "--size 64x48 --box circle,1,1,10,10 --box 1,2,2,20,20");
    assert_eq!(set["boxes"], json!([[0, 1, 1, 10, 10], [1, 2, 2, 20, 20]]));
    let rev2 = s(&set["revision"]);

    let mut view_cmd = env.cmd();
    view_cmd.args(["label", "view", &job, img, "--data-dir", ps(&home), "-o", ps(&t.join("view.jpg"))]);
    let (code, stdout, stderr) = run_cmd_timeout(view_cmd, DEADLINE);
    assert!(code == 0 && stdout.contains("Boxes (n class-id x1,y1,x2,y2):"), "{stderr}\n{stdout}");
    let displayed: Vec<String> = stdout
        .lines()
        .skip_while(|l| *l != "Boxes (n class-id x1,y1,x2,y2):")
        .skip(1)
        .take_while(|l| !l.starts_with("Classes:"))
        .map(|l| {
            let p: Vec<_> = l.split_whitespace().collect();
            assert_eq!(p.len(), 3);
            format!("{},{}", p[1], p[2])
        })
        .collect();
    assert_eq!(displayed, vec!["id:0,1,1,10,10", "id:1,2,2,20,20"]);

    let rt = env.ok(&[
        "set",
        &job,
        img,
        "--expect",
        rev2,
        "--size",
        "64x48",
        "--box",
        &displayed[0],
        "--box",
        &displayed[1],
    ]);
    assert_eq!(rt["boxes"], json!([[0, 1, 1, 10, 10], [1, 2, 2, 20, 20]]));
    let rev3 = s(&rt["revision"]);
    let amb = env.error(&argv(&["set", &job, img, "--expect", rev3], "--size 64x48 --box 0,2,2,20,20"), 2);
    assert!(amb["code"] == "usage" && s(&amb["message"]).contains("ambiguous"));
    let named = env.ok_f(&["set", &job, img, "--expect", rev3], "--size 64x48 --box name:0,2,2,20,20");
    assert_eq!(named["boxes"], json!([[1, 2, 2, 20, 20]]));

    let hash_job =
        vstr(&env.ok(&["create", "hash-names", "--classes", "circle,#0", "--path", ps(&dir)])["job_id"]);
    let hitem = env.ok(&["images", &hash_job, "--boxes"])["items"][0].clone();
    let r = env.ok_f(
        &["set", &hash_job, s(&hitem["id"]), "--expect", s(&hitem["revision"])],
        "--size 64x48 --box #0,2,2,20,20",
    );
    assert_eq!(r["boxes"], json!([[1, 2, 2, 20, 20]]));
}
