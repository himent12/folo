//! Subprocess lifecycle and descendant-cleanup tests for `agy acp` using cross-platform fake executables.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use folo_api::LabelEffort;
use folo_test_support::TestDir;
use serde_json::json;

use crate::label::agent::{Agent, AgentError, cancel_when, test_req};
use crate::label::antigravity::Antigravity;
use crate::label::antigravity::process::run_acp_checked;

const OUT_MARK: &str = "helper-stdout-acquired";
const ERR_MARK: &str = "helper-stderr-acquired";
const TIMEOUT: Duration = Duration::from_secs(90);
const MAX_ELAPSED: Duration = Duration::from_secs(60);
const CHUNK_JSON: &str = r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"{\"images\":[{\"image\":1,\"boxes\":[[\"car\",1,2,30,40]]}]}"}}}}"#;

#[derive(Copy, Clone)]
enum FakeMode {
    Clean,
    EarlyExit,
    Wedged,
}

#[test]
fn subprocess_acp_handles_clean_exit_early_exit_with_helper_and_wedged_cancel() {
    let (dir, schema, cancel) =
        (TestDir::new("label-agy-subproc"), json!({ "type": "object" }), AtomicBool::new(false));
    let (home, imgs) = (dir.join("user-home"), vec![vec![0xff, 0xd8, 0xff, 0xd9]]);

    let bin = write_fake_agy(&dir.join("clean"), FakeMode::Clean);
    let agy = Antigravity::new();
    agy.cli.remember(bin.to_str().unwrap(), "1.5.13");
    let info = agy.info();
    assert!(info.available && info.version.as_deref() == Some("1.5.13"));
    assert_eq!(
        (info.models[0].id.as_str(), info.models[0].label.as_str()),
        ("gemini-4-neon", "Gemini 4 Neon")
    );

    let (s_clean, t0) = (dir.join("s-clean"), Instant::now());
    let req = test_req(&s_clean, &imgs, Some("gemini-4-neon"), LabelEffort::Low, &schema, &cancel);
    let c = run_acp_checked(&bin, &req, TIMEOUT, Some(&home), Some(OUT_MARK));
    let reply = c.result.unwrap();
    assert!(
        c.saw_stdout_marker && c.stderr.contains(ERR_MARK) && c.pipes_closed && t0.elapsed() < MAX_ELAPSED
    );
    assert_eq!(reply.text, r#"{"images":[{"image":1,"boxes":[["car",1,2,30,40]]}]}"#);
    assert_eq!((reply.usage.calls, reply.usage.input_tokens, reply.usage.output_tokens), (1, 512, 32));

    let (early_bin, s_early, t1) =
        (write_fake_agy(&dir.join("early"), FakeMode::EarlyExit), dir.join("s-early"), Instant::now());
    let req = test_req(&s_early, &[], None, LabelEffort::Low, &schema, &cancel);
    let c = run_acp_checked(&early_bin, &req, TIMEOUT, Some(&home), Some(OUT_MARK));
    assert!(
        matches!(c.result, Err(AgentError::Failed(ref f)) if f.message.contains("early crash")),
        "{:?}",
        c.result
    );
    assert!(
        c.saw_stdout_marker && c.stderr.contains(ERR_MARK) && c.pipes_closed && t1.elapsed() < MAX_ELAPSED
    );

    let (wedged_bin, s_wedged, t2) =
        (write_fake_agy(&dir.join("wedged"), FakeMode::Wedged), dir.join("s-wedged"), Instant::now());
    let c_flag = cancel_when(s_wedged.join("work/wedged"));
    let req = test_req(&s_wedged, &[], None, LabelEffort::Low, &schema, &c_flag);
    let c = run_acp_checked(&wedged_bin, &req, TIMEOUT, Some(&home), None);
    assert!(
        matches!(c.result, Err(AgentError::Cancelled(_))) && c.pipes_closed && t2.elapsed() < MAX_ELAPSED
    );
}

fn write_fake_agy(dir: &Path, mode: FakeMode) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    if cfg!(windows) {
        let ps1 = dir.join("fake_agy.ps1");
        let spawn = format!(
            "$evName = 'Local\\folo-helper-' + [Guid]::NewGuid().ToString('N')\n\
             $ev = [Threading.EventWaitHandle]::new($false, [Threading.EventResetMode]::ManualReset, $evName)\n\
             $psi = [Diagnostics.ProcessStartInfo]::new('powershell.exe', \"-NoProfile -Command `\"[Console]::Out.WriteLine('{OUT_MARK}'); [Console]::Out.Flush(); [Console]::Error.WriteLine('{ERR_MARK}'); [Console]::Error.Flush(); [void][Threading.EventWaitHandle]::OpenExisting('$evName').Set(); Start-Sleep -Seconds 120`\"\")\n\
             $psi.UseShellExecute = $false; [Diagnostics.Process]::Start($psi) | Out-Null\n\
             $ready = $ev.WaitOne(45000); $ev.Dispose()\n\
             if (-not $ready) {{ [Console]::Error.WriteLine('helper failed to signal ready'); [Console]::Error.Flush(); exit 2 }}"
        );
        let prompt = match mode {
            FakeMode::Clean => format!(
                "{spawn}\nWrite-Output '{CHUNK_JSON}'\nWrite-Output (@{{ jsonrpc='2.0'; id=$msg.id; result=@{{ stopReason='end_turn'; usage=@{{ inputTokens=512; outputTokens=32 }} }} }} | ConvertTo-Json -Depth 5 -Compress)"
            ),
            FakeMode::EarlyExit => format!(
                "{spawn}\n[Console]::Error.WriteLine('early crash'); [Console]::Error.Flush(); exit 1"
            ),
            FakeMode::Wedged => "[IO.File]::WriteAllText('wedged', '1'); Start-Sleep -Seconds 120".into(),
        };
        let close = match mode {
            FakeMode::Clean => {
                "Write-Output (@{ jsonrpc='2.0'; id=$msg.id; result=@{} } | ConvertTo-Json -Compress); exit 0"
            }
            _ => "exit 0",
        };
        std::fs::write(&ps1, format!(
            r#"[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$curModel = 'gemini-3.8-flash'; $curThought = 'high'
function ConfigOptions {{ @(
    @{{ id='model'; category='model'; currentValue=$curModel; options=@(@{{ value='gemini-4-neon'; name='Gemini 4 Neon' }}, @{{ value='gemini-3.8-flash'; name='Gemini 3.8 Flash' }}) }},
    @{{ id='thought_level'; category='thought_level'; currentValue=$curThought; options=@(@{{ value='low'; name='Low' }}, @{{ value='high'; name='High' }}) }}
) }}
while ($null -ne ($line = [Console]::In.ReadLine())) {{
    if ([string]::IsNullOrWhiteSpace($line)) {{ continue }}
    $msg = $line | ConvertFrom-Json
    switch ($msg.method) {{
        'initialize' {{ Write-Output (@{{ jsonrpc='2.0'; id=$msg.id; result=@{{ protocolVersion=1; agentCapabilities=@{{ promptCapabilities=@{{ image=$true }}; sessionCapabilities=@{{ close=@{{}} }}; _meta=@{{ antigravity=@{{ systemPrompt=@{{ append=$true }} }} }} }} }} }} | ConvertTo-Json -Depth 10 -Compress) }}
        'session/new' {{ Write-Output (@{{ jsonrpc='2.0'; id=$msg.id; result=@{{ sessionId='s1'; configOptions=(ConfigOptions) }} }} | ConvertTo-Json -Depth 10 -Compress) }}
        'session/set_config_option' {{
            if ($msg.params.configId -eq 'model') {{ $curModel = $msg.params.value }} elseif ($msg.params.configId -eq 'thought_level') {{ $curThought = $msg.params.value }}
            Write-Output (@{{ jsonrpc='2.0'; id=$msg.id; result=@{{ configOptions=(ConfigOptions) }} }} | ConvertTo-Json -Depth 10 -Compress)
        }}
        'session/prompt' {{ {prompt} }}
        'session/close' {{ {close} }}
    }}
}}"#
        )).unwrap();
        let cmd = dir.join("agy.cmd");
        std::fs::write(&cmd, format!(
            "@echo off\r\nif \"%~1\"==\"--version\" goto ver\r\nif \"%~1\"==\"models\" goto models\r\n\
             powershell -NoProfile -ExecutionPolicy Bypass -File \"{}\" %*\r\nexit /b %ERRORLEVEL%\r\n\
             :ver\r\necho 1.5.13\r\nexit /b 0\r\n\
             :models\r\necho gemini-4-neon-xhigh   Gemini 4 Neon (XHigh)\r\necho gemini-3.8-flash-high Gemini 3.8 Flash (High)\r\nexit /b 0\r\n",
            ps1.display()
        )).unwrap();
        cmd
    } else {
        let sh = dir.join("agy");
        let spawn = format!(
            "fifo=\"$PWD/helper_ready.fifo\"; rm -f \"$fifo\"; mkfifo \"$fifo\"\n( printf '{OUT_MARK}\\n'; printf '{ERR_MARK}\\n' >&2; printf 'ready\\n' > \"$fifo\"; exec sleep 120 ) &\nread -r _ < \"$fifo\""
        );
        let prompt = match mode {
            FakeMode::Clean => format!(
                "{spawn}\nprintf '%s\\n' '{CHUNK_JSON}'\nprintf '{{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{{\"stopReason\":\"end_turn\",\"usage\":{{\"inputTokens\":512,\"outputTokens\":32}}}}}}\\n' \"$id\""
            ),
            FakeMode::EarlyExit => format!("{spawn}\nprintf 'early crash\\n' >&2; exit 1"),
            FakeMode::Wedged => "touch wedged; sleep 120".into(),
        };
        let close = match mode {
            FakeMode::Clean => "printf '{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{}}\\n' \"$id\"; exit 0",
            _ => "exit 0",
        };
        let cfg = r#"[{"id":"model","category":"model","currentValue":"%s","options":[{"value":"gemini-4-neon","name":"Gemini 4 Neon"},{"value":"gemini-3.8-flash","name":"Gemini 3.8 Flash"}]},{"id":"thought_level","category":"thought_level","currentValue":"%s","options":[{"value":"low","name":"Low"},{"value":"high","name":"High"}]}]"#;
        std::fs::write(&sh, format!(
            "#!/bin/sh\n\
             if [ \"$1\" = \"--version\" ]; then echo \"1.5.13\"; exit 0; fi\n\
             if [ \"$1\" = \"models\" ]; then printf 'gemini-4-neon-xhigh   Gemini 4 Neon (XHigh)\\ngemini-3.8-flash-high Gemini 3.8 Flash (High)\\n'; exit 0; fi\n\
             cur_model=\"gemini-3.8-flash\"; cur_thought=\"high\"\n\
             while IFS= read -r line; do\n\
               id=$(printf '%s' \"$line\" | sed -n 's/.*\"id\":\\([0-9][0-9]*\\).*/\\1/p')\n\
               case \"$line\" in\n\
                 *'\"method\":\"initialize\"'*) printf '{{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{{\"protocolVersion\":1,\"agentCapabilities\":{{\"promptCapabilities\":{{\"image\":true}},\"sessionCapabilities\":{{\"close\":{{}}}},\"_meta\":{{\"antigravity\":{{\"systemPrompt\":{{\"append\":true}}}}}}}}}}}}\\n' \"$id\" ;;\n\
                 *'\"method\":\"session/new\"'*) printf '{{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{{\"sessionId\":\"s1\",\"configOptions\":{cfg}}}}}\\n' \"$id\" \"$cur_model\" \"$cur_thought\" ;;\n\
                 *'\"method\":\"session/set_config_option\"'*)\n\
                   case \"$line\" in *'\"configId\":\"model\"'*'\"value\":\"gemini-4-neon\"'*) cur_model=\"gemini-4-neon\" ;; esac\n\
                   case \"$line\" in *'\"configId\":\"thought_level\"'*'\"value\":\"low\"'*) cur_thought=\"low\" ;; *'\"configId\":\"thought_level\"'*'\"value\":\"high\"'*) cur_thought=\"high\" ;; esac\n\
                   printf '{{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{{\"configOptions\":{cfg}}}}}\\n' \"$id\" \"$cur_model\" \"$cur_thought\" ;;\n\
                 *'\"method\":\"session/prompt\"'*) {prompt} ;;\n\
                 *'\"method\":\"session/close\"'*) {close} ;;\n\
               esac\n\
             done\n"
        )).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&sh, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        sh
    }
}
