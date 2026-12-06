//! Self-contained interactive HTML5 replay & neural dream viewers (zero external CDN links, pure
//! inline HTML/CSS/JS + inline base64 PNG frames) and PNG contact-sheet rendering.

use std::path::Path;

use folo_data::{Image, ImageFormat, encode, write_image};
use folo_world::{Result, WorldError};
use serde::Serialize;

/// One captured transition frame pair for the interactive `play` HTML5 replay viewer.
pub struct PlayReplayFrame {
    pub step: usize,
    pub action_label: String,
    pub real_frame: Image,
    pub pred_frame: Image,
    pub real_reward: f32,
    pub pred_reward: Option<f32>,
    pub done_prob: Option<f32>,
    pub real_done: bool,
    pub cumulative_return: f32,
}

/// Summary comparison numbers embedded as an inline SVG bar chart in the `play` replay viewer.
#[derive(Debug, Clone, Serialize)]
pub struct PolicyComparisonChart {
    pub mpc_mean: f32,
    pub random_mean: f32,
    pub scripted_mean: f32,
    pub oracle_pct: Option<f32>,
}

/// One captured frame for the pure neural `dream` HTML5 viewer.
pub struct DreamViewerFrame {
    pub step: usize,
    pub is_seed: bool,
    pub action_label: String,
    pub frame: Image,
    pub pred_reward: Option<f32>,
    pub done_prob: Option<f32>,
    pub cumulative_pred_reward: f32,
}

/// Minimal zero-dependency RFC 4648 base64 encoder.
pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn image_to_data_uri(img: &Image) -> Result<String> {
    let png = encode(img, ImageFormat::Png).map_err(|e| WorldError::Invalid(e.to_string()))?;
    Ok(format!("data:image/png;base64,{}", encode_base64(&png)))
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Tile `frames` onto a dark-bordered grid contact sheet and write it as a PNG file.
pub fn write_contact_sheet(frames: &[Image], cols: usize, path: &Path) -> Result<()> {
    if frames.is_empty() {
        return Err(WorldError::Invalid("write_contact_sheet requires at least one frame".into()));
    }
    let fw = frames[0].width as usize;
    let fh = frames[0].height as usize;
    let cols = cols.max(1).min(frames.len());
    let rows = frames.len().div_ceil(cols);
    let pad = 4usize;
    let out_w = cols * fw + (cols + 1) * pad;
    let out_h = rows * fh + (rows + 1) * pad;
    let mut sheet = Image::new(out_w as u32, out_h as u32, [16, 18, 24]);

    for (idx, img) in frames.iter().enumerate() {
        let r = idx / cols;
        let c = idx % cols;
        let ox = pad + c * (fw + pad);
        let oy = pad + r * (fh + pad);
        let copy_w = fw.min(img.width as usize);
        let copy_h = fh.min(img.height as usize);
        for y in 0..copy_h {
            let src_row = &img.data[(y * img.width as usize) * 3..(y * img.width as usize + copy_w) * 3];
            let dst_off = ((oy + y) * out_w + ox) * 3;
            sheet.data[dst_off..dst_off + copy_w * 3].copy_from_slice(src_row);
        }
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    write_image(&sheet, path, ImageFormat::Png).map_err(|e| WorldError::Invalid(e.to_string()))?;
    Ok(())
}

fn build_comparison_svg(chart: &PolicyComparisonChart) -> String {
    let entries = [
        ("MPC World Model", chart.mpc_mean, "#38bdf8"),
        ("Scripted Oracle", chart.scripted_mean, "#34d399"),
        ("Random Baseline", chart.random_mean, "#94a3b8"),
    ];
    let max_abs = entries.iter().map(|(_, v, _)| v.abs()).fold(1.0f32, f32::max);
    let mut bars = String::new();
    for (idx, (label, val, color)) in entries.iter().enumerate() {
        let y = 24 + idx * 36;
        let frac = (val.abs() / max_abs).clamp(0.02, 1.0);
        let bar_w = (frac * 260.0).round() as i32;
        let sign_note = if *val < 0.0 { " (neg)" } else { "" };
        bars.push_str(&format!(
            r##"<text x="10" y="{ty}" fill="#cbd5e1" font-size="12" font-family="ui-monospace,monospace">{label}</text>
               <rect x="155" y="{ry}" width="{bar_w}" height="18" rx="4" fill="{color}" opacity="0.9"/>
               <text x="{vx}" y="{ty}" fill="#f8fafc" font-size="12" font-family="ui-monospace,monospace">{val:+.2}{sign_note}</text>"##,
            ty = y + 13,
            ry = y,
            vx = 165 + bar_w,
        ));
    }
    let oracle_badge = match chart.oracle_pct {
        Some(p) => format!("{p:.1}% of Scripted Oracle"),
        None => "Oracle comparison N/A".into(),
    };
    format!(
        r##"<svg viewBox="0 0 520 145" width="100%" style="max-width:560px;background:#0f172a;border:1px solid #1e293b;border-radius:10px">
             <text x="10" y="16" fill="#94a3b8" font-size="11" font-family="ui-monospace,monospace">RETURN COMPARISON ({oracle_badge})</text>
             {bars}
           </svg>"##
    )
}

#[derive(Serialize)]
struct JsPlayFrame {
    step: usize,
    action: String,
    real: String,
    pred: String,
    real_reward: f32,
    pred_reward: Option<f32>,
    done_prob: Option<f32>,
    real_done: bool,
    cum_return: f32,
}

#[derive(Serialize)]
struct JsDreamFrame {
    step: usize,
    is_seed: bool,
    action: String,
    img: String,
    pred_reward: Option<f32>,
    done_prob: Option<f32>,
    cum_reward: f32,
}

/// Write a self-contained HTML5 side-by-side Real vs World-Model Play Replay viewer.
#[allow(clippy::too_many_arguments)]
pub fn write_play_html(
    path: &Path,
    title: &str,
    subtitle: &str,
    fps: f32,
    frames: &[PlayReplayFrame],
    chart: &PolicyComparisonChart,
    value_bootstrapped_mpc: bool,
    value_weight: f32,
) -> Result<()> {
    let mut js_frames = Vec::with_capacity(frames.len());
    for f in frames {
        js_frames.push(JsPlayFrame {
            step: f.step,
            action: f.action_label.clone(),
            real: image_to_data_uri(&f.real_frame)?,
            pred: image_to_data_uri(&f.pred_frame)?,
            real_reward: f.real_reward,
            pred_reward: f.pred_reward,
            done_prob: f.done_prob,
            real_done: f.real_done,
            cum_return: f.cumulative_return,
        });
    }
    let data_json = serde_json::to_string(&js_frames)
        .map_err(|e| WorldError::Invalid(e.to_string()))?
        .replace("</", "<\\/");
    let svg_chart = build_comparison_svg(chart);
    let mpc_badge = if value_bootstrapped_mpc {
        format!(r#"<span class="vbadge on">DreamerV3 Value-Bootstrapped MPC (w={value_weight:.2})</span>"#)
    } else {
        r#"<span class="vbadge off">Standard Horizon MPC</span>"#.to_string()
    };
    let html = format!(
        r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
  *{{box-sizing:border-box}} body{{margin:0;padding:24px;background:#020617;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif}}
  .wrap{{max-width:980px;margin:0 auto}} .hdr{{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-bottom:4px}}
  h1{{margin:0;font-size:22px}} .sub{{color:#94a3b8;font-size:13px;margin-bottom:18px}}
  .vbadge{{display:inline-block;padding:3px 10px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.04em}}
  .vbadge.on{{background:#064e3b;color:#6ee7b7;border:1px solid #059669}}
  .vbadge.off{{background:#1e293b;color:#94a3b8;border:1px solid #334155}}
  .stage{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:14px}}
  .card{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:12px;text-align:center}}
  .card h2{{margin:0 0 8px;font-size:13px;color:#94a3b8;text-transform:uppercase;letter-spacing:.06em}}
  .frame{{width:100%;max-width:360px;height:auto;image-rendering:pixelated;border-radius:8px;border:1px solid #334155;background:#000}}
  .hud{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:14px}}
  .stat{{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:10px}}
  .stat .k{{font-size:11px;color:#64748b;text-transform:uppercase}} .stat .v{{font-size:16px;font-weight:600;font-family:ui-monospace,monospace;margin-top:2px}}
  .controls{{display:flex;flex-wrap:wrap;align-items:center;gap:10px;background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:12px;margin-bottom:18px}}
  button{{background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:8px;padding:7px 14px;cursor:pointer;font-weight:600}}
  button:hover{{background:#334155}} input[type=range]{{accent-color:#38bdf8}} .scrub{{flex:1;min-width:180px}}
  .chart{{margin-top:8px}}
</style></head><body><div class="wrap">
  <div class="hdr"><h1>{title}</h1>{mpc_badge}</div><div class="sub">{subtitle}</div>
  <div class="stage">
    <div class="card"><h2>Real Game</h2><img id="imgReal" class="frame" alt="Real Game"></div>
    <div class="card"><h2>World Model 1-Step Prediction</h2><img id="imgPred" class="frame" alt="World Model Prediction"></div>
  </div>
  <div class="hud">
    <div class="stat"><div class="k">Step</div><div class="v" id="stStep">0</div></div>
    <div class="stat"><div class="k">MPC Action</div><div class="v" id="stAct">-</div></div>
    <div class="stat"><div class="k">Real / Pred Rew</div><div class="v" id="stRew">0.00</div></div>
    <div class="stat"><div class="k">Pred Done Prob</div><div class="v" id="stDone">-</div></div>
    <div class="stat"><div class="k">Cumulative Score</div><div class="v" id="stCum">0.00</div></div>
  </div>
  <div class="controls">
    <button id="btnPlay">Pause</button>
    <button id="btnPrev">&larr; Step</button>
    <button id="btnNext">Step &rarr;</button>
    <input id="scrub" class="scrub" type="range" min="0" max="0" value="0">
    <label style="font-size:13px;color:#cbd5e1">Speed <span id="spdVal">1</span>x <input id="speed" type="range" min="1" max="10" value="1"></label>
  </div>
  <div class="chart">{svg_chart}</div>
</div>
<script>
const FRAMES = {data_json};
const BASE_FPS = {base_fps};
let idx = 0, playing = true, timer = null;
const el = id => document.getElementById(id);
function fmt(v){{ return v === null || v === undefined ? 'n/a' : Number(v).toFixed(2); }}
function render(){{
  if(!FRAMES.length) return;
  const f = FRAMES[idx];
  el('imgReal').src = f.real; el('imgPred').src = f.pred;
  el('stStep').textContent = f.step + ' / ' + FRAMES.length + (f.real_done ? ' [DONE]' : '');
  el('stAct').textContent = f.action;
  el('stRew').textContent = fmt(f.real_reward) + ' / ' + fmt(f.pred_reward);
  el('stDone').textContent = f.done_prob === null ? 'n/a' : (f.done_prob * 100).toFixed(1) + '%';
  el('stCum').textContent = fmt(f.cum_return);
  el('scrub').value = idx;
}}
function restart(){{
  if(timer) clearInterval(timer);
  const spd = Number(el('speed').value);
  el('spdVal').textContent = spd;
  if(playing && FRAMES.length > 1){{
    timer = setInterval(() => {{ idx = (idx + 1) % FRAMES.length; render(); }}, Math.max(16, Math.round(1000 / (BASE_FPS * spd))));
  }}
}}
el('scrub').max = Math.max(0, FRAMES.length - 1);
el('btnPlay').onclick = () => {{ playing = !playing; el('btnPlay').textContent = playing ? 'Pause' : 'Play'; restart(); }};
el('btnPrev').onclick = () => {{ playing = false; el('btnPlay').textContent = 'Play'; idx = (idx - 1 + FRAMES.length) % Math.max(1, FRAMES.length); restart(); render(); }};
el('btnNext').onclick = () => {{ playing = false; el('btnPlay').textContent = 'Play'; idx = (idx + 1) % Math.max(1, FRAMES.length); restart(); render(); }};
el('scrub').oninput = e => {{ idx = Number(e.target.value); render(); }};
el('speed').oninput = restart;
window.addEventListener('keydown', e => {{
  if(e.code === 'Space'){{ e.preventDefault(); el('btnPlay').click(); }}
  else if(e.code === 'ArrowLeft') el('btnPrev').click();
  else if(e.code === 'ArrowRight') el('btnNext').click();
}});
render(); restart();
</script></body></html>"#,
        title = escape_html(title),
        subtitle = escape_html(subtitle),
        base_fps = fps.max(1.0),
    );
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, html)?;
    Ok(())
}

/// Write a self-contained HTML5 Pure Neural Dream viewer.
pub fn write_dream_html(
    path: &Path,
    title: &str,
    subtitle: &str,
    fps: f32,
    frames: &[DreamViewerFrame],
    value_bootstrapped_mpc: bool,
    value_weight: f32,
) -> Result<()> {
    let mut js_frames = Vec::with_capacity(frames.len());
    for f in frames {
        js_frames.push(JsDreamFrame {
            step: f.step,
            is_seed: f.is_seed,
            action: f.action_label.clone(),
            img: image_to_data_uri(&f.frame)?,
            pred_reward: f.pred_reward,
            done_prob: f.done_prob,
            cum_reward: f.cumulative_pred_reward,
        });
    }
    let data_json = serde_json::to_string(&js_frames)
        .map_err(|e| WorldError::Invalid(e.to_string()))?
        .replace("</", "<\\/");
    let mpc_badge = if value_bootstrapped_mpc {
        format!(r#"<span class="vbadge on">DreamerV3 Value-Bootstrapped MPC (w={value_weight:.2})</span>"#)
    } else {
        r#"<span class="vbadge off">Standard Horizon</span>"#.to_string()
    };
    let html = format!(
        r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
  *{{box-sizing:border-box}} body{{margin:0;padding:24px;background:#020617;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif}}
  .wrap{{max-width:760px;margin:0 auto}} .hdr{{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-bottom:4px}}
  h1{{margin:0;font-size:22px}} .sub{{color:#94a3b8;font-size:13px;margin-bottom:18px}}
  .vbadge{{display:inline-block;padding:3px 10px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.04em}}
  .vbadge.on{{background:#064e3b;color:#6ee7b7;border:1px solid #059669}}
  .vbadge.off{{background:#1e293b;color:#94a3b8;border:1px solid #334155}}
  .card{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:16px;text-align:center;margin-bottom:14px}}
  .badge{{display:inline-block;padding:3px 10px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.06em;margin-bottom:10px}}
  .seed{{background:#1e3a8a;color:#bfdbfe}} .dream{{background:#581c87;color:#e9d5ff}}
  .frame{{width:100%;max-width:440px;height:auto;image-rendering:pixelated;border-radius:8px;border:1px solid #334155;background:#000}}
  .hud{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}}
  .stat{{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:10px}}
  .stat .k{{font-size:11px;color:#64748b;text-transform:uppercase}} .stat .v{{font-size:16px;font-weight:600;font-family:ui-monospace,monospace;margin-top:2px}}
  .controls{{display:flex;flex-wrap:wrap;align-items:center;gap:10px;background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:12px}}
  button{{background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:8px;padding:7px 14px;cursor:pointer;font-weight:600}}
  button:hover{{background:#334155}} input[type=range]{{accent-color:#a855f7}} .scrub{{flex:1;min-width:160px}}
</style></head><body><div class="wrap">
  <div class="hdr"><h1>{title}</h1>{mpc_badge}</div><div class="sub">{subtitle}</div>
  <div class="card">
    <div id="badge" class="badge seed">SEED</div><br>
    <img id="imgDream" class="frame" alt="Neural Dream Frame">
  </div>
  <div class="hud">
    <div class="stat"><div class="k">Frame</div><div class="v" id="stStep">0</div></div>
    <div class="stat"><div class="k">Action</div><div class="v" id="stAct">-</div></div>
    <div class="stat"><div class="k">Pred Reward</div><div class="v" id="stRew">0.00</div></div>
    <div class="stat"><div class="k">Pred Cumul. / Done</div><div class="v" id="stCum">0.00</div></div>
  </div>
  <div class="controls">
    <button id="btnPlay">Pause</button>
    <button id="btnPrev">&larr; Step</button>
    <button id="btnNext">Step &rarr;</button>
    <input id="scrub" class="scrub" type="range" min="0" max="0" value="0">
    <label style="font-size:13px;color:#cbd5e1">Speed <span id="spdVal">1</span>x <input id="speed" type="range" min="1" max="10" value="1"></label>
  </div>
</div>
<script>
const FRAMES = {data_json};
const BASE_FPS = {base_fps};
let idx = 0, playing = true, timer = null;
const el = id => document.getElementById(id);
function fmt(v){{ return v === null || v === undefined ? 'n/a' : Number(v).toFixed(2); }}
function render(){{
  if(!FRAMES.length) return;
  const f = FRAMES[idx];
  el('imgDream').src = f.img;
  const b = el('badge');
  b.textContent = f.is_seed ? 'REAL SEED CONTEXT' : 'PURE NEURAL DREAM';
  b.className = 'badge ' + (f.is_seed ? 'seed' : 'dream');
  el('stStep').textContent = f.step + ' / ' + (FRAMES.length - 1);
  el('stAct').textContent = f.action;
  el('stRew').textContent = fmt(f.pred_reward);
  const dp = f.done_prob === null ? 'n/a' : (f.done_prob * 100).toFixed(0) + '%';
  el('stCum').textContent = fmt(f.cum_reward) + ' | ' + dp;
  el('scrub').value = idx;
}}
function restart(){{
  if(timer) clearInterval(timer);
  const spd = Number(el('speed').value);
  el('spdVal').textContent = spd;
  if(playing && FRAMES.length > 1){{
    timer = setInterval(() => {{ idx = (idx + 1) % FRAMES.length; render(); }}, Math.max(16, Math.round(1000 / (BASE_FPS * spd))));
  }}
}}
el('scrub').max = Math.max(0, FRAMES.length - 1);
el('btnPlay').onclick = () => {{ playing = !playing; el('btnPlay').textContent = playing ? 'Pause' : 'Play'; restart(); }};
el('btnPrev').onclick = () => {{ playing = false; el('btnPlay').textContent = 'Play'; idx = (idx - 1 + FRAMES.length) % Math.max(1, FRAMES.length); restart(); render(); }};
el('btnNext').onclick = () => {{ playing = false; el('btnPlay').textContent = 'Play'; idx = (idx + 1) % Math.max(1, FRAMES.length); restart(); render(); }};
el('scrub').oninput = e => {{ idx = Number(e.target.value); render(); }};
el('speed').oninput = restart;
window.addEventListener('keydown', e => {{
  if(e.code === 'Space'){{ e.preventDefault(); el('btnPlay').click(); }}
  else if(e.code === 'ArrowLeft') el('btnPrev').click();
  else if(e.code === 'ArrowRight') el('btnNext').click();
}});
render(); restart();
</script></body></html>"#,
        title = escape_html(title),
        subtitle = escape_html(subtitle),
        base_fps = fps.max(1.0),
    );
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, html)?;
    Ok(())
}
