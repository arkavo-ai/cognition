"""Zero-dependency asyncio HTTP + SSE live multi-camera dashboard & dataset curation feed.

Serves on http://127.0.0.1:8765 (and LAN IP) alongside `perception/live_vjepa_demo.py`:
  - GET /                 : Multi-camera grid + V-JEPA 2.1 heatmaps + System One + Policy Gate + Dataset Curation Feed
  - GET /frame/<id>.jpg   : Latest JPEG frame for camera <id>
  - GET /frame.jpg        : Latest JPEG frame from the first active camera
  - GET /events           : Server-Sent Events stream of fused multi-camera & curation JSON
"""
from __future__ import annotations

import asyncio
import urllib.parse

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Arkavo Multi-Camera Environment &amp; Real-Time Dataset Curation</title>
<style>
  :root {
    --bg: #07090d; --card: #111622; --border: #20293d; --text: #eef2ff; --muted: #8b97b4;
    --calm: #22c55e; --ego: #06b6d4; --surprise: #ef4444; --corrob: #f43f5e; --warn: #f59e0b; --accent: #3b82f6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif;
    background: var(--bg); color: var(--text); padding: 16px;
  }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    margin-bottom: 14px; padding: 12px 18px; background: var(--card);
    border: 1px solid var(--border); border-radius: 16px;
  }
  .title { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
  .sub { font-size: 11px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, monospace; }
  .pill {
    padding: 6px 12px; border-radius: 999px; font-weight: 700; font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, monospace; border: 1px solid currentColor; white-space: nowrap;
  }
  .cam-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 14px; margin-bottom: 14px;
  }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 16px; padding: 14px;
  }
  .card h3 {
    margin: 0 0 10px; font-size: 11px; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--muted); display: flex; justify-content: space-between;
  }
  .cam-wrap {
    position: relative; width: 100%; aspect-ratio: 4 / 3; border-radius: 12px;
    overflow: hidden; background: #000; border: 2px solid var(--border);
  }
  .cam-wrap img, .cam-wrap canvas {
    position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover;
  }
  .cam-wrap canvas { pointer-events: none; }
  .cam-meta {
    display: flex; justify-content: space-between; margin-top: 8px;
    font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace;
  }
  .lower-grid { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 14px; }
  @media (max-width: 1024px) { .lower-grid { grid-template-columns: 1fr; } }
  .stack { display: flex; flex-direction: column; gap: 14px; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .bar-row { display: flex; align-items: center; gap: 8px; margin: 6px 0; font-size: 11px; font-family: ui-monospace, monospace; }
  .bar-lbl { width: 96px; color: var(--muted); }
  .bar-track { flex: 1; height: 9px; background: #0b0f18; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--accent); transition: width 0.12s linear; }
  .bar-val { width: 40px; text-align: right; }
  .buckets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  .bucket {
    background: #0b0f18; border: 1px solid var(--border); border-radius: 10px;
    padding: 6px 10px; font-size: 11px; font-family: ui-monospace, monospace;
  }
  .bucket strong { color: #93c5fd; font-size: 13px; margin-left: 6px; }
  .feed {
    max-height: 240px; overflow-y: auto; font-family: ui-monospace, monospace; font-size: 11px;
    background: #090c14; border: 1px solid var(--border); border-radius: 10px; padding: 10px;
  }
  .feed-row { padding: 6px 0; border-bottom: 1px solid #161d2e; }
  .feed-top { display: flex; justify-content: space-between; gap: 8px; margin-bottom: 2px; }
  .tag {
    padding: 2px 7px; border-radius: 6px; font-size: 10px; font-weight: 700;
    background: rgba(59,130,246,0.18); color: #93c5fd;
  }
  .spark { width: 100%; height: 76px; background: #090c14; border: 1px solid var(--border); border-radius: 10px; }
</style>
</head>
<body>
<header>
  <div>
    <div class="title">Arkavo Multi-Camera Environment Hub &amp; Real-Time Dataset Curation</div>
    <div id="envSummary" class="sub">Discovering iPhone / iPad (_arkavo-sensor._tcp) &amp; local cameras…</div>
  </div>
  <div style="display:flex;gap:10px;align-items:center;">
    <span id="camCountPill" class="pill" style="color:var(--accent)">0 CAMS</span>
    <span id="envPill" class="pill" style="color:var(--calm)">STANDBY</span>
  </div>
</header>

<div id="camGrid" class="cam-grid">
  <div class="card"><h3>Waiting for cameras…</h3><div class="sub">Launch Arkavo Perception on iPhone / iPad or pass --local-camera 0</div></div>
</div>

<div class="lower-grid">
  <div class="stack">
    <div class="card">
      <h3>Real-Time Interesting Dataset Curation <span id="clipTotal">0 clips</span></h3>
      <div id="bucketList" class="buckets"></div>
      <div id="curationFeed" class="feed">Watching multi-camera environment for corroborated anomalies, hard-negative pans, ANE/V-JEPA divergence, System One uncertainty, and Policy Gate conflicts…</div>
    </div>

    <div class="card">
      <h3>Fused Environment Surprise Timeline</h3>
      <canvas id="sparkCanvas" class="spark" width="640" height="76"></canvas>
    </div>
  </div>

  <div class="stack">
    <div class="row2">
      <div class="card">
        <h3>System One <span id="s1Source">h256-base-int8</span></h3>
        <div style="display:flex;justify-content:space-between;margin-bottom:8px;font-size:12px;">
          <span>Action: <strong id="s1Action">—</strong></span>
          <span>Esc p: <strong id="s1Esc">—</strong></span>
          <span id="s1Ms" style="color:var(--muted)">— ms</span>
        </div>
        <div id="s1Bars"></div>
      </div>

      <div class="card">
        <h3>Deterministic Policy Gate</h3>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <span id="gateBadge" class="pill" style="color:var(--calm)">IDLE</span>
          <span id="quietBadge" style="font-size:11px;color:var(--muted);font-family:ui-monospace,monospace;">Quiet: OFF</span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin-bottom:5px;">
          Executed: <strong id="gateExec" style="color:var(--text)">—</strong>
        </div>
        <div style="font-size:10px;color:var(--muted);font-family:ui-monospace,monospace;word-break:break-all;">
          SHA-256: <span id="gateHash">—</span>
        </div>
      </div>
    </div>

    <div class="card">
      <h3>Cryptographic Audit Log (decision-record/0.1)</h3>
      <div id="auditLog" class="feed" style="max-height:175px">Waiting for fused environment decisions…</div>
    </div>
  </div>
</div>

<script>
const camGrid = document.getElementById('camGrid');
const camCards = new Map();
const sparkCanvas = document.getElementById('sparkCanvas');
const sctx = sparkCanvas.getContext('2d');
const history = [];
const auditRows = [];

function stateColor(s) {
  if (s === 'CORROBORATED_SURPRISE') return '#f43f5e';
  if (s === 'SURPRISE') return '#ef4444';
  if (s === 'EGO_MOTION') return '#06b6d4';
  return '#22c55e';
}

function catColor(cat) {
  if (cat === 'corroborated_anomaly') return '#f43f5e';
  if (cat === 'ego_vs_scene_disagreement') return '#06b6d4';
  if (cat === 'ane_jepa_divergence') return '#a855f7';
  if (cat === 'high_s1_uncertainty') return '#3b82f6';
  return '#f59e0b';
}

function esc(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function ensureCamCard(camId, label) {
  if (camCards.has(camId)) return camCards.get(camId);
  if (camCards.size === 0) camGrid.innerHTML = '';
  const el = document.createElement('div');
  el.className = 'card';
  el.innerHTML = `
    <h3><span class="cname">${esc(label)}</span><span class="cbadge" style="color:#22c55e">CALM</span></h3>
    <div class="cam-wrap">
      <img class="cimg" alt="${esc(label)}" />
      <canvas class="cheat" width="384" height="288"></canvas>
    </div>
    <div class="cam-meta">
      <span class="cm1">Sur 0% • Gyro 0.00</span>
      <span class="cm2">ANE 0P/0F • — ms</span>
    </div>`;
  camGrid.appendChild(el);
  const rec = {
    el,
    badge: el.querySelector('.cbadge'),
    wrap: el.querySelector('.cam-wrap'),
    img: el.querySelector('.cimg'),
    canvas: el.querySelector('.cheat'),
    ctx: el.querySelector('.cheat').getContext('2d'),
    m1: el.querySelector('.cm1'),
    m2: el.querySelector('.cm2'),
  };
  camCards.set(camId, rec);
  return rec;
}

function drawHeatmap(ctx, canvas, hm, peak, state) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!Array.isArray(hm) || hm.length !== 16) return;
  const cw = canvas.width / 4, ch = canvas.height / 4;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const v = Math.max(0, Math.min(1, hm[r * 4 + c]));
      if (v > 0.10) {
        ctx.fillStyle = state === 'EGO_MOTION'
          ? `rgba(6, 182, 212, ${v * 0.42})`
          : `rgba(239, 68, 68, ${v * 0.56})`;
        ctx.fillRect(c * cw + 2, r * ch + 2, cw - 4, ch - 4);
      }
      ctx.strokeStyle = 'rgba(255,255,255,0.08)';
      ctx.strokeRect(c * cw, r * ch, cw, ch);
    }
  }
  if (Array.isArray(peak) && peak.length === 2 && state === 'SURPRISE') {
    const [pr, pc] = peak;
    ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 4;
    ctx.strokeRect(pc * cw + 4, pr * ch + 4, cw - 8, ch - 8);
    ctx.lineWidth = 1;
  }
}

function drawSpark() {
  const w = sparkCanvas.width, h = sparkCanvas.height;
  sctx.clearRect(0, 0, w, h);
  if (history.length < 2) return;
  const step = w / Math.max(history.length - 1, 1);
  sctx.strokeStyle = 'rgba(239,68,68,0.35)'; sctx.setLineDash([4,4]);
  sctx.beginPath(); sctx.moveTo(0, h * 0.55); sctx.lineTo(w, h * 0.55); sctx.stroke();
  sctx.setLineDash([]);
  sctx.strokeStyle = '#ef4444'; sctx.lineWidth = 2.4;
  sctx.beginPath();
  history.forEach((v, i) => {
    const x = i * step, y = h * (1 - Math.max(0, Math.min(1, v)));
    if (i === 0) sctx.moveTo(x, y); else sctx.lineTo(x, y);
  });
  sctx.stroke();
}

setInterval(() => {
  const ts = Date.now();
  for (const [camId, rec] of camCards.entries()) {
    rec.img.src = '/frame/' + encodeURIComponent(camId) + '.jpg?ts=' + ts;
  }
}, 240);

const es = new EventSource('/events');
es.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  const env = d.environment || {};
  const cams = env.cameras || {};
  const camIds = Object.keys(cams);

  // Remove stale cards
  for (const existing of Array.from(camCards.keys())) {
    if (!cams[existing]) {
      camCards.get(existing).el.remove();
      camCards.delete(existing);
    }
  }

  for (const cid of camIds) {
    const c = cams[cid];
    const rec = ensureCamCard(cid, c.label);
    const col = stateColor(c.state);
    rec.badge.textContent = `${c.state} (${c.fps.toFixed(1)}Hz)`;
    rec.badge.style.color = col;
    rec.wrap.style.borderColor = col;
    rec.m1.textContent = `Sur ${Math.round(c.surprise_score*100)}% • Vis ${c.visual_delta.toFixed(3)} • Gyro ${c.gyro_rad_s.toFixed(2)}`;
    rec.m2.textContent = `ANE ${c.ane_people}P/${c.ane_faces}F • JEPA ${c.encode_ms.toFixed(0)}ms`;
    drawHeatmap(rec.ctx, rec.canvas, c.heatmap, c.peak_cell, c.state);
  }

  const ecol = stateColor(env.env_state || 'CALM');
  document.getElementById('camCountPill').textContent = `${camIds.length} CAM${camIds.length === 1 ? '' : 'S'}`;
  const ep = document.getElementById('envPill');
  ep.textContent = env.env_state || 'STANDBY';
  ep.style.color = ecol;
  document.getElementById('envSummary').textContent = env.summary_text || 'Waiting for streams…';

  history.push(env.env_surprise_score || 0);
  if (history.length > 90) history.shift();
  drawSpark();

  // System One + Policy Gate
  const s1 = d.system_one || {};
  document.getElementById('s1Source').textContent = s1.s1_source || 'uninitialized';
  document.getElementById('s1Action').textContent = s1.s1_action || '—';
  document.getElementById('s1Esc').textContent = s1.s1_escalate_p != null ? Math.round(s1.s1_escalate_p * 100) + '%' : '—';
  document.getElementById('s1Ms').textContent = s1.s1_ms != null ? s1.s1_ms.toFixed(1) + ' ms' : '— ms';
  if (s1.s1_probs) {
    document.getElementById('s1Bars').innerHTML = Object.entries(s1.s1_probs).map(([k, v]) => `
      <div class="bar-row">
        <span class="bar-lbl">${esc(k)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round(v*100)}%"></div></div>
        <span class="bar-val">${Math.round(v*100)}%</span>
      </div>`).join('');
  }
  const gBadge = document.getElementById('gateBadge');
  gBadge.textContent = s1.policy_verdict || 'IDLE';
  gBadge.style.color = (s1.policy_verdict || '').includes('DENIED') ? '#f59e0b' : ecol;
  document.getElementById('quietBadge').textContent = 'Quiet: ' + (d.quiet_hours ? 'ON' : 'OFF');
  document.getElementById('quietBadge').style.color = d.quiet_hours ? '#f59e0b' : '#8b97b4';
  document.getElementById('gateExec').textContent = s1.executed_action || '—';
  document.getElementById('gateHash').textContent = s1.audit_digest || '—';

  if (s1.audit_digest && (!auditRows.length || auditRows[0].hash !== s1.audit_digest)) {
    auditRows.unshift({ state: env.env_state, verdict: s1.policy_verdict, action: s1.executed_action, hash: s1.audit_digest });
    if (auditRows.length > 25) auditRows.pop();
    document.getElementById('auditLog').innerHTML = auditRows.map(r => `
      <div class="feed-row" style="display:flex;gap:8px;justify-content:space-between;">
        <span style="color:${stateColor(r.state)}">${esc(r.state)}</span>
        <span style="color:${(r.verdict||'').includes('DENIED') ? '#f59e0b' : '#eef2ff'}">${esc(r.verdict)}</span>
        <span style="color:#93c5fd">${esc(r.action)}</span>
        <span style="color:#64748b">${esc(String(r.hash).slice(0,18))}…</span>
      </div>`).join('');
  }

  // Real-time Dataset Curation panel
  const cur = d.curation || {};
  document.getElementById('clipTotal').textContent = `${cur.total_interesting_clips || 0} interesting clips`;
  const bCounts = cur.counts_by_dataset || {};
  document.getElementById('bucketList').innerHTML = Object.entries(bCounts).map(([ds, cnt]) =>
    `<div class="bucket">${esc(ds)}<strong>${Number(cnt) || 0}</strong></div>`
  ).join('') || '<div class="sub">No interesting clips flagged yet — pan a camera, wave an object, or toggle Quiet Hours.</div>';

  const recent = cur.recent_clips || [];
  if (recent.length) {
    document.getElementById('curationFeed').innerHTML = recent.map(c => `
      <div class="feed-row">
        <div class="feed-top">
          <span><strong style="color:${catColor(c.category)}">${esc(c.clip_id)}</strong> <span class="tag">${esc(c.recommended_dataset)}</span></span>
          <span style="color:#93c5fd">curiosity ${Math.round(c.curiosity_score*100)}% • ${Number(c.t_start).toFixed(1)}s–${Number(c.t_end).toFixed(1)}s</span>
        </div>
        <div style="color:#cbd5e1">${esc(c.reason)}</div>
      </div>`).join('');
  }
};
</script>
</body>
</html>
"""


class LiveDashboardServer:
    """Lightweight asyncio HTTP + SSE server sharing multi-camera JPEGs & fused telemetry."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self.frames_by_cam: dict[str, bytes] = {}
        self.latest_json: bytes = b"{}"
        self._subscribers: set[asyncio.Queue[bytes]] = set()
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        print(f"Live Multi-Camera Dashboard ready -> http://127.0.0.1:{self.port}", flush=True)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    def update_frame(self, jpeg_bytes: bytes, cam_id: str = "default") -> None:
        self.frames_by_cam[cam_id] = jpeg_bytes

    def remove_camera(self, cam_id: str) -> None:
        self.frames_by_cam.pop(cam_id, None)

    def publish_feedback(self, json_bytes: bytes) -> None:
        self.latest_json = json_bytes
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(json_bytes)
            except asyncio.QueueFull:
                pass

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not req_line:
                return
            parts = req_line.decode("utf-8", errors="ignore").split()
            path = parts[1].split("?")[0] if len(parts) >= 2 else "/"
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not line or line in (b"\r\n", b"\n"):
                    break

            if path == "/" or path == "/index.html":
                body = DASHBOARD_HTML.encode("utf-8")
                hdr = (
                    f"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                    f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(hdr + body)
                await writer.drain()
            elif path == "/frame.jpg" or (path.startswith("/frame/") and path.endswith(".jpg")):
                if path == "/frame.jpg":
                    body = next(iter(self.frames_by_cam.values()), b"")
                else:
                    cid = urllib.parse.unquote(path[len("/frame/") : -len(".jpg")])
                    body = self.frames_by_cam.get(cid, b"")
                if body:
                    hdr = (
                        f"HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\n"
                        f"Cache-Control: no-store\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                    ).encode("ascii")
                    writer.write(hdr + body)
                else:
                    writer.write(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
                await writer.drain()
            elif path == "/events":
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n"
                )
                await writer.drain()
                q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=4)
                self._subscribers.add(q)
                try:
                    if self.latest_json and self.latest_json != b"{}":
                        writer.write(b"data: " + self.latest_json + b"\n\n")
                        await writer.drain()
                    while True:
                        payload = await q.get()
                        writer.write(b"data: " + payload + b"\n\n")
                        await writer.drain()
                except Exception:
                    pass
                finally:
                    self._subscribers.discard(q)
            else:
                writer.write(b"HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n")
                await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
