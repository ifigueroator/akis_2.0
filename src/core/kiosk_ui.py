"""Interfaz web modo kiosko y panel de control para tablet (Lenovo TB-8505F 1280x800).

Se sirve en ``GET /kiosk`` sin incrustar secretos en el HTML. La tablet recibe el
token vía ``?token=...`` (almacenado en ``localStorage`` y limpiado de la URL) o
mediante un diálogo de ingreso, y lo envía en ``x-akis-token`` en todas las
peticiones a la API.
"""

from __future__ import annotations

KIOSK_HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>AKIS 2.0 — Kiosko y Panel de Control</title>
<style>
  :root {
    --bg: #081018;
    --panel: #101c29;
    --panel-alt: #152536;
    --border: #22384e;
    --cyan: #22d3ee;
    --cyan-soft: rgba(34, 211, 238, 0.16);
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --purple: #a855f7;
    --text: #f1f5f9;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body {
    margin: 0; padding: 0;
    background: radial-gradient(circle at 25% 20%, #102436 0%, var(--bg) 70%);
    color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    min-height: 100%; overflow-y: auto;
    user-select: none;
  }
  .app {
    display: grid;
    grid-template-rows: 54px minmax(0, 1fr) 68px;
    min-height: 100dvh;
    padding: 10px 14px;
    gap: 10px;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; padding: 0 18px;
  }
  .brand { display: flex; align-items: center; gap: 12px; font-weight: 700; font-size: 20px; letter-spacing: 0.5px; }
  .dot {
    width: 12px; height: 12px; border-radius: 50%; background: var(--cyan);
    box-shadow: 0 0 12px var(--cyan);
  }
  .dot.offline { background: var(--red); box-shadow: 0 0 12px var(--red); }
  .badges { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .badge {
    background: var(--panel-alt); border: 1px solid var(--border);
    border-radius: 999px; padding: 6px 14px; font-size: 13px; color: var(--muted);
    display: inline-flex; align-items: center; gap: 6px;
  }
  .badge.ok { border-color: rgba(34,197,94,.45); color: #86efac; }
  .badge.cyan { border-color: rgba(34,211,238,.45); color: #67e8f9; }
  .badge.purple { border-color: rgba(168,85,247,.5); color: #d8b4fe; }
  .badge.warn { border-color: rgba(245,158,11,.5); color: #fde68a; }

  main {
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 14px;
    min-height: 0;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 18px; padding: 18px;
    display: flex; flex-direction: column; min-height: 0;
  }
  .face-card {
    position: relative;
    align-items: center; justify-content: space-between; text-align: center;
    background: radial-gradient(circle at 50% 35%, rgba(34,211,238,0.10), var(--panel) 70%);
    gap: 8px; padding: 14px;
  }
  .cam-preview {
    position: absolute; top: 12px; right: 12px;
    width: 84px; height: 63px; border-radius: 10px;
    object-fit: cover; border: 3px solid var(--border);
    background: #000; display: none; transform: scaleX(-1);
    transition: border-color .2s ease;
  }
  .cam-preview.active { display: block; }
  .cam-preview.rear { transform: none; }
  .cam-preview.cam-recognized { border-color: var(--green); }
  .cam-preview.cam-too_dark, .cam-preview.cam-low_quality { border-color: var(--amber); }
  .cam-preview.cam-no_face, .cam-preview.cam-unknown { border-color: var(--muted); }
  .mic-row {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    background: var(--panel-alt); border: 1px solid var(--border);
    border-radius: 12px; padding: 8px 12px; font-size: 12px; color: var(--muted);
  }
  .mic-meter {
    flex: 1; min-width: 70px; height: 8px; background: var(--bg);
    border-radius: 999px; overflow: hidden; border: 1px solid var(--border);
  }
  .mic-meter-fill { height: 100%; width: 0%; background: var(--green); transition: width .08s linear; }
  .mini-sel {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 4px 8px; font-size: 12px;
  }
  .orb-wrap {
    position: relative; width: 92px; height: 92px;
    display: flex; align-items: center; justify-content: center;
    margin-top: 0; flex-shrink: 0;
  }
  .orb {
    width: 78px; height: 78px; border-radius: 50%;
    border: 5px solid var(--cyan);
    box-shadow: 0 0 24px rgba(34,211,238,0.45), inset 0 0 20px rgba(34,211,238,0.22);
    transition: all .25s ease;
  }
  .orb.listening { border-color: var(--green); box-shadow: 0 0 34px rgba(34,197,94,0.6); transform: scale(1.05); }
  .orb.thinking, .orb.analyzing { border-color: var(--amber); box-shadow: 0 0 34px rgba(245,158,11,0.55); animation: pulse 1.1s infinite; }
  .orb.speaking { border-color: var(--purple); box-shadow: 0 0 34px rgba(168,85,247,0.6); animation: pulse .8s infinite; }
  @keyframes pulse { 0%,100% { transform: scale(1); } 50% { transform: scale(1.07); } }

  .mode-title { font-size: 22px; font-weight: 800; letter-spacing: 1px; margin: 2px 0; }
  .user-label { font-size: 16px; color: #67e8f9; font-weight: 600; margin-bottom: 4px; }

  .reply-box {
    width: 100%; flex: 1; min-height: 70px; max-height: 180px;
    background: var(--panel-alt); border: 1px solid var(--border);
    border-radius: 14px; padding: 10px 14px; text-align: left;
    overflow-y: auto; display: flex; flex-direction: column; gap: 4px;
  }
  .reply-meta {
    display: flex; justify-content: space-between; font-size: 12px; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.6px;
  }
  .reply-text { font-size: 17px; line-height: 1.45; color: var(--text); white-space: pre-wrap; user-select: text; }
  .query-text { font-size: 13px; color: var(--muted); font-style: italic; }

  .fb-row {
    display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; width: 100%; margin-top: 10px;
  }

  .controls-card { gap: 12px; justify-content: space-between; }
  .section-title { font-size: 12px; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); margin-bottom: 6px; }

  .toggle-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .btn {
    border: 1px solid var(--border); background: var(--panel-alt); color: var(--text);
    border-radius: 14px; padding: 14px 12px; font-size: 15px; font-weight: 700;
    cursor: pointer; display: flex; align-items: center; justify-content: center; gap: 8px;
    transition: transform .08s ease, border-color .2s ease, background .2s ease;
    min-height: 54px;
  }
  .btn:active { transform: scale(0.97); }
  .btn.active-on { background: rgba(34,197,94,0.18); border-color: var(--green); color: #bbf7d0; }
  .btn.active-off { background: rgba(148,163,184,0.10); border-color: var(--border); color: var(--muted); }
  .btn.good { background: rgba(34,197,94,0.16); border-color: rgba(34,197,94,0.55); color: #86efac; }
  .btn.bad { background: rgba(239,68,68,0.16); border-color: rgba(239,68,68,0.55); color: #fca5a5; }
  .btn.warn { background: rgba(245,158,11,0.16); border-color: rgba(245,158,11,0.55); color: #fde68a; }
  .btn.danger { background: rgba(239,68,68,0.22); border-color: var(--red); color: #fecaca; }
  .btn.primary { background: rgba(34,211,238,0.18); border-color: var(--cyan); color: #a5f3fc; }

  .periph-switch {
    display: grid; grid-template-columns: 1fr 1fr; gap: 4px;
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 14px; padding: 4px; min-height: 54px;
  }
  .sw-opt {
    border: none; border-radius: 10px; background: transparent; color: var(--muted);
    font-size: 14px; font-weight: 800; cursor: pointer;
    display: flex; align-items: center; justify-content: center; gap: 6px;
    transition: background .2s ease, color .2s ease;
  }
  .sw-opt.active-radxa { background: rgba(34,211,238,0.22); color: #67e8f9; border: 1px solid var(--cyan); }
  .sw-opt.active-tablet { background: rgba(34,197,94,0.24); color: #bbf7d0; border: 1px solid var(--green); }

  .chat-form { display: flex; gap: 8px; }
  .chat-input {
    flex: 1; background: var(--bg); border: 1px solid var(--border); color: var(--text);
    border-radius: 12px; padding: 12px 14px; font-size: 15px; outline: none;
  }
  .chat-input:focus { border-color: var(--cyan); }

  footer {
    display: grid; grid-template-columns: 120px 1fr 120px 150px 170px;
    gap: 10px; align-items: center;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; padding: 10px 14px;
  }
  .vol-bar-wrap { display: flex; align-items: center; gap: 12px; padding: 0 8px; }
  .vol-track { flex: 1; height: 12px; background: var(--bg); border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .vol-fill { height: 100%; width: 50%; background: linear-gradient(90deg, var(--cyan), #38bdf8); transition: width .2s ease; }
  .vol-pct { font-size: 18px; font-weight: 800; min-width: 52px; text-align: right; color: #67e8f9; }

  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(4, 9, 14, 0.85);
    display: none; align-items: center; justify-content: center; z-index: 50; padding: 24px;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    background: var(--panel); border: 1px solid var(--border); border-radius: 18px;
    width: min(920px, 96vw); max-height: 86vh; display: flex; flex-direction: column; padding: 18px; gap: 12px;
  }
  .modal-header { display: flex; justify-content: space-between; align-items: center; }
  .photos-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
    gap: 12px; overflow-y: auto; padding-right: 4px;
  }
  .photo-card {
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 12px;
    overflow: hidden; cursor: pointer; display: flex; flex-direction: column;
  }
  .photo-card img { width: 100%; height: 130px; object-fit: cover; display: block; }
  .photo-card span { padding: 6px 8px; font-size: 11px; color: var(--muted); word-break: break-all; }
  .photo-preview { display: none; flex-direction: column; gap: 10px; align-items: center; }
  .photo-preview img { max-height: 60vh; max-width: 100%; border-radius: 12px; border: 1px solid var(--border); }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <div id="connDot" class="dot"></div>
      <span>AKIS 2.0</span>
      <span id="tempBadge" class="badge">-- °C</span>
    </div>
    <div class="badges">
      <span id="wifiBadge" class="badge">
        <svg width="18" height="14" viewBox="0 0 18 14" aria-hidden="true">
          <rect id="wifiBar1" x="0" y="10" width="3" height="4" rx="1" fill="#64748b"/>
          <rect id="wifiBar2" x="5" y="7" width="3" height="7" rx="1" fill="#64748b"/>
          <rect id="wifiBar3" x="10" y="4" width="3" height="10" rx="1" fill="#64748b"/>
          <rect id="wifiBar4" x="15" y="0" width="3" height="14" rx="1" fill="#64748b"/>
        </svg>
        <span id="wifiText">WiFi: --</span>
      </span>
      <span id="btBadge" class="badge">BT: --</span>
      <span id="sourceBadge" class="badge purple">IA: --</span>
      <span id="odoBadge" class="badge">Odonato: --</span>
      <button class="btn" style="min-height:36px;padding:6px 12px;font-size:12px" onclick="askToken(true)">Token</button>
    </div>
  </header>

  <main>
    <section class="card face-card">
      <video id="tabletCamPreview" class="cam-preview" autoplay playsinline muted></video>
      <div class="orb-wrap"><div id="orb" class="orb"></div></div>
      <div>
        <div id="modeTitle" class="mode-title">EN ESPERA</div>
        <div id="userLabel" class="user-label">Hola</div>
      </div>
      <div class="reply-box">
        <div class="reply-meta">
          <span id="replySource">Última respuesta</span>
          <span id="feedbackState"></span>
        </div>
        <div id="queryText" class="query-text"></div>
        <div id="replyText" class="reply-text">Esperando interacción...</div>
      </div>
      <div class="fb-row">
        <button id="btnGood" class="btn good" onclick="sendAction('feedback', 1)">👍 BIEN</button>
        <button id="btnBad" class="btn bad" onclick="sendAction('feedback', -1)">👎 MAL</button>
        <button class="btn warn" onclick="silenceAll()">🔇 SILENCIAR</button>
      </div>
    </section>

    <section class="card controls-card">
      <div>
        <div class="section-title">Panel de Control de Funcionalidades</div>
        <div class="toggle-grid">
          <button id="btnProactive" class="btn active-off" onclick="toggleProactive()">🤖 Proactivo: OFF</button>
          <button id="btnOdonatoDirect" class="btn active-off" onclick="toggleOdonatoDirect()">🧠 Odonato directo: OFF</button>
          <div class="periph-switch" role="group" aria-label="Selector de periféricos">
            <button id="swRadxa" class="sw-opt active-radxa" onclick="setPeripheralsMode(false)">🖥️ RADXA</button>
            <button id="swTablet" class="sw-opt" onclick="setPeripheralsMode(true)">📱 TABLET</button>
          </div>
          <button id="btnTalkTablet" class="btn primary" onclick="manualTalkTrigger()" disabled style="opacity:0.45">🎙️ Hablar (Tablet)</button>
        </div>
        <div class="mic-row" style="margin-top:8px">
          <span>Mic:</span>
          <div class="mic-meter"><div id="micBarFill" class="mic-meter-fill"></div></div>
          <select id="micSens" class="mini-sel" onchange="saveAudioPrefs()">
            <option value="0.060">Sens: Baja</option>
            <option value="0.038" selected>Sens: Media</option>
            <option value="0.022">Sens: Alta</option>
          </select>
          <label style="display:flex;align-items:center;gap:4px;cursor:pointer">
            <input id="wakeOnlyToggle" type="checkbox" onchange="saveAudioPrefs()">
            Solo "Robot"
          </label>
        </div>
      </div>

      <div>
        <div class="section-title">Enviar mensaje o prueba al robot</div>
        <form class="chat-form" onsubmit="sendChat(event)">
          <input id="chatInput" class="chat-input" type="text" placeholder="Escribe una pregunta para AKIS..." autocomplete="off">
          <button class="btn primary" type="submit" style="min-width:110px">Enviar</button>
        </form>
        <label style="display:flex;align-items:center;gap:8px;margin-top:8px;font-size:13px;color:var(--muted);cursor:pointer">
          <input id="speakToggle" type="checkbox" checked style="width:18px;height:18px">
          Hablar respuesta por el parlante Bluetooth
        </label>
      </div>

      <div>
        <div class="section-title">Herramientas rápidas</div>
        <div class="toggle-grid">
          <button class="btn primary" onclick="openPhotos()">📷 Galería</button>
          <button class="btn" onclick="lookNow()">👁️ Mirar ahora</button>
          <button id="btnFlipCam" class="btn" onclick="flipTabletCamera()" disabled style="opacity:0.45">🔄 Cám: Frontal</button>
          <button class="btn good" onclick="openEnroll()">➕ Enrolar usuario</button>
        </div>
      </div>
    </section>
  </main>

  <footer>
    <button class="btn" onclick="sendAction('volume_delta', -10)">🔉 - VOL</button>
    <div class="vol-bar-wrap">
      <div class="vol-track"><div id="volFill" class="vol-fill"></div></div>
      <div id="volPct" class="vol-pct">50%</div>
    </div>
    <button class="btn" onclick="sendAction('volume_delta', 10)">🔊 + VOL</button>
    <button id="btnScreen" class="btn" onclick="toggleFullscreen()">⛶ Pantalla</button>
    <button id="btnPower" class="btn danger" onclick="confirmShutdown()">⏻ APAGAR</button>
  </footer>
</div>

<div id="enrollModal" class="modal-backdrop" onclick="if(event.target===this) closeEnroll()">
  <div class="modal" style="width:min(480px,94vw)">
    <div class="modal-header">
      <strong style="font-size:18px">Enrolar Nuevo Usuario</strong>
      <button class="btn" style="min-height:40px;padding:6px 14px" onclick="closeEnroll()">Cerrar</button>
    </div>
    <input id="enrollName" class="chat-input" type="text" placeholder="Nombre de la persona (ej. Carolina)" maxlength="40" autocomplete="off">
    <video id="enrollVideo" autoplay playsinline muted style="width:100%;max-height:240px;border-radius:12px;background:#000;object-fit:cover;transform:scaleX(-1)"></video>
    <div id="enrollStatus" style="font-size:13px;color:var(--muted);min-height:18px">Mira de frente con buena luz y presiona capturar.</div>
    <button id="btnCaptureEnroll" class="btn good" onclick="startEnrollment()">📸 Capturar 3 fotos y Guardar</button>
  </div>
</div>

<div id="photosModal" class="modal-backdrop" onclick="if(event.target===this) closePhotos()">
  <div class="modal">
    <div class="modal-header">
      <strong style="font-size:18px">Capturas de Visión (Radxa)</strong>
      <button class="btn" style="min-height:40px;padding:6px 14px" onclick="closePhotos()">Cerrar</button>
    </div>
    <div id="photosGrid" class="photos-grid"></div>
    <div id="photoPreview" class="photo-preview">
      <img id="previewImg" alt="Captura">
      <div style="display:flex;gap:10px">
        <span id="previewName" class="badge"></span>
        <button class="btn" style="min-height:40px" onclick="backToGrid()">Volver a galería</button>
      </div>
    </div>
  </div>
</div>

<script>
const TOKEN_KEY = "akis_kiosk_token";
let stateCache = {};
let shutdownArmed = false;
let shutdownTimer = null;
let tabletActive = false;
let tabletStream = null;
let tabletFrameTimer = null;
let tabletHeartbeatTimer = null;
let tabletAudioCtx = null;
let tabletProcessor = null;
let tabletPlayingAudio = false;
let tabletFetchingAudio = false;
let tabletMuteUntil = 0;
let tabletManualListening = false;
let tabletPcmChunks = [];
let tabletSpeaking = false;
let tabletSilenceSince = 0;
let tabletSpeechStart = 0;
let tabletSpeechFrames = 0;
let tabletPreRoll = [];
let tabletWakeLock = null;
let currentTabletAudio = null;
let currentTabletAudioUrl = null;
let tabletAudioQueue = [];
let tabletVolume = 0.5;
let tabletLastFrameSentAt = 0;
let tabletCamStatus = "unknown";
let tabletWorkletNode = null;
let tabletEventSource = null;
let tabletFacingMode = "user";
let enrollTempStream = null;
let switchingPeripherals = false;
const tabletVideo = document.getElementById("tabletCamPreview");
const tabletCanvas = document.createElement("canvas");
tabletCanvas.width = 640;
tabletCanvas.height = 480;

function getToken() {
  const params = new URLSearchParams(window.location.search);
  const urlToken = params.get("token");
  if (urlToken) {
    localStorage.setItem(TOKEN_KEY, urlToken);
    params.delete("token");
    const cleanUrl = window.location.pathname + (params.toString() ? "?" + params.toString() : "");
    window.history.replaceState({}, "", cleanUrl);
    return urlToken;
  }
  return localStorage.getItem(TOKEN_KEY) || "";
}

function askToken(force = false) {
  let tok = getToken();
  if (!tok || force) {
    const entered = window.prompt("Ingresa el token de AKIS (AKIS_API_TOKEN):", tok || "");
    if (entered !== null && entered.trim()) {
      tok = entered.trim();
      localStorage.setItem(TOKEN_KEY, tok);
      refreshStatus();
    }
  }
  return tok;
}

async function apiFetch(path, options = {}) {
  const tok = getToken();
  const headers = Object.assign({}, options.headers || {}, tok ? { "x-akis-token": tok } : {});
  const res = await fetch(path, Object.assign({}, options, { headers }));
  if (res.status === 401) {
    document.getElementById("connDot").classList.add("offline");
    throw new Error("Token inválido o faltante");
  }
  if (!res.ok) throw new Error("HTTP " + res.status);
  return res;
}

function renderState(data) {
  stateCache = data;
  document.getElementById("connDot").classList.remove("offline");
  const k = data.kiosk || {};
  const tel = data.telemetry || {};

  const temp = tel.max_temp_c != null ? tel.max_temp_c.toFixed(1) + " °C" : "-- °C";
  document.getElementById("tempBadge").textContent = temp;

  const wifiEl = document.getElementById("wifiBadge");
  const wifiTxt = document.getElementById("wifiText");
  const wOn = !!k.wifi_connected;
  const wSig = k.wifi_signal != null ? k.wifi_signal : 0;
  let wBars = 0;
  if (wOn) {
    if (wSig >= 75) wBars = 4;
    else if (wSig >= 50) wBars = 3;
    else if (wSig >= 25) wBars = 2;
    else if (wSig > 0) wBars = 1;
  }
  for (let i = 1; i <= 4; i++) {
    const bar = document.getElementById("wifiBar" + i);
    if (bar) {
      bar.setAttribute("fill", (wOn && i <= wBars) ? "#22d3ee" : (wOn ? "#334155" : "#7f1d1d"));
    }
  }
  if (wOn) {
    wifiTxt.textContent = (k.wifi_ssid || "Wi-Fi") + " (" + wSig + "%)";
    wifiEl.className = "badge cyan";
  } else {
    wifiTxt.textContent = "Sin Wi-Fi";
    wifiEl.className = "badge warn";
  }

  const btEl = document.getElementById("btBadge");
  if (k.bt_speaker_connected) {
    btEl.textContent = "BT: " + (k.bt_speaker_name || "Conectado");
    btEl.className = "badge ok";
  } else {
    btEl.textContent = "BT: Desconectado";
    btEl.className = "badge warn";
  }

  const src = k.response_source || "--";
  const srcEl = document.getElementById("sourceBadge");
  srcEl.textContent = "IA: " + src;
  srcEl.className = src === "ODONATO" ? "badge purple" : "badge cyan";

  const odoEl = document.getElementById("odoBadge");
  const odoOn = k.odonato_online;
  odoEl.textContent = odoOn === true ? "Odonato: Online" : (odoOn === false ? "Odonato: Offline" : "Odonato: --");
  odoEl.className = odoOn ? "badge ok" : "badge warn";

  const mode = (k.mode || "EN ESPERA").toUpperCase();
  document.getElementById("modeTitle").textContent = mode;
  document.getElementById("userLabel").textContent = k.user_label || "Hola";

  const orb = document.getElementById("orb");
  orb.className = "orb";
  if (mode.includes("ESCUCH")) orb.classList.add("listening");
  else if (mode.includes("PENS") || mode.includes("ANALIZ")) orb.classList.add("thinking");
  else if (mode.includes("HABLANDO")) orb.classList.add("speaking");

  document.getElementById("queryText").textContent = k.last_query ? "Tú: " + k.last_query : "";
  document.getElementById("replyText").textContent = k.last_reply || k.subtitle || "Esperando interacción...";
  document.getElementById("feedbackState").textContent = k.feedback_state || "";

  const vol = k.volume_percent != null ? k.volume_percent : 50;
  tabletVolume = Math.max(0.05, Math.min(1.0, vol / 100.0));
  if (currentTabletAudio) {
    try { currentTabletAudio.volume = tabletVolume; } catch (e) {}
  }
  document.getElementById("volFill").style.width = vol + "%";
  document.getElementById("volPct").textContent = vol + "%";

  const pBtn = document.getElementById("btnProactive");
  const pOn = !!k.proactive_enabled;
  pBtn.textContent = "🤖 Proactivo: " + (pOn ? "ON" : "OFF");
  pBtn.className = "btn " + (pOn ? "active-on" : "active-off");

  const oBtn = document.getElementById("btnOdonatoDirect");
  const oOn = !!k.odonato_direct_enabled;
  oBtn.textContent = "🧠 Odonato directo: " + (oOn ? "ON" : "OFF");
  oBtn.className = "btn " + (oOn ? "active-on" : "active-off");

  const swR = document.getElementById("swRadxa");
  const swT = document.getElementById("swTablet");
  const tBtn = document.getElementById("btnTalkTablet");
  if (!switchingPeripherals) {
    const tMode = tabletActive || !!k.tablet_mode;
    swR.className = "sw-opt" + (!tMode ? " active-radxa" : "");
    swT.className = "sw-opt" + (tMode ? " active-tablet" : "");
  }
  tBtn.disabled = !tabletActive;
  tBtn.style.opacity = tabletActive ? "1" : "0.45";
  const flipBtn = document.getElementById("btnFlipCam");
  if (flipBtn) {
    flipBtn.disabled = !tabletActive;
    flipBtn.style.opacity = tabletActive ? "1" : "0.45";
    flipBtn.textContent = "🔄 Cám: " + (tabletFacingMode === "environment" ? "Trasera" : "Frontal");
  }
}

async function refreshStatus() {
  try {
    const res = await apiFetch("/akis/status");
    const data = await res.json();
    renderState(data);
  } catch (e) {
    document.getElementById("connDot").classList.add("offline");
  }
}

async function sendAction(action, value = null) {
  try {
    const res = await apiFetch("/akis/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, value })
    });
    const out = await res.json();
    if (out.kiosk) renderState(Object.assign({}, stateCache, { kiosk: out.kiosk }));
    else refreshStatus();
  } catch (e) {
    console.error(e);
  }
}

function toggleProactive() {
  const current = !!(stateCache.kiosk && stateCache.kiosk.proactive_enabled);
  sendAction("set_proactive", !current);
}

function toggleOdonatoDirect() {
  const current = !!(stateCache.kiosk && stateCache.kiosk.odonato_direct_enabled);
  sendAction("set_odonato_direct", !current);
}

async function sendChat(ev) {
  ev.preventDefault();
  const input = document.getElementById("chatInput");
  const text = input.value.trim();
  if (!text) return;
  const speak = document.getElementById("speakToggle").checked;
  input.value = "";
  document.getElementById("replyText").textContent = "Consultando...";
  try {
    if (tabletActive) await sendTabletFrameSync();
    const res = await apiFetch("/akis/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, speak })
    });
    const data = await res.json();
    if (data.audio_wav_b64) {
      playBase64Wav(data.audio_wav_b64);
    }
    await refreshStatus();
  } catch (e) {
    document.getElementById("replyText").textContent = "Error al enviar consulta.";
  }
}

function stopTabletAudio() {
  tabletAudioQueue = [];
  if (currentTabletAudio) {
    try {
      currentTabletAudio.pause();
      currentTabletAudio.src = "";
    } catch (e) {}
    currentTabletAudio = null;
  }
  if (currentTabletAudioUrl) {
    try { URL.revokeObjectURL(currentTabletAudioUrl); } catch (e) {}
    currentTabletAudioUrl = null;
  }
  tabletPlayingAudio = false;
  tabletSpeaking = false;
  tabletPcmChunks = [];
}

function silenceAll() {
  stopTabletAudio();
  sendAction("stop_tts");
}

function saveAudioPrefs() {
  localStorage.setItem("akis_mic_sens", document.getElementById("micSens").value);
  localStorage.setItem("akis_wake_only", document.getElementById("wakeOnlyToggle").checked ? "1" : "0");
}

function loadAudioPrefs() {
  const s = localStorage.getItem("akis_mic_sens");
  if (s && document.getElementById("micSens")) document.getElementById("micSens").value = s;
  const w = localStorage.getItem("akis_wake_only");
  if (w && document.getElementById("wakeOnlyToggle")) document.getElementById("wakeOnlyToggle").checked = (w === "1");
}

function playNextTabletWav() {
  if (!tabletAudioQueue.length) {
    tabletMuteUntil = Date.now() + 700;
    setTimeout(() => {
      if (!tabletAudioQueue.length && !currentTabletAudio) {
        tabletPlayingAudio = false;
        tabletSpeaking = false;
        tabletPcmChunks = [];
      }
    }, 700);
    return;
  }
  const b64 = tabletAudioQueue.shift();
  if (!b64) return playNextTabletWav();
  try {
    tabletPlayingAudio = true;
    tabletSpeaking = false;
    tabletPcmChunks = [];
    const binStr = atob(b64);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
    const url = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
    const audio = new Audio(url);
    audio.volume = tabletVolume;
    currentTabletAudio = audio;
    currentTabletAudioUrl = url;
    let settled = false;
    const watchdog = setTimeout(() => done(), 25000);
    const done = () => {
      if (settled) return;
      settled = true;
      clearTimeout(watchdog);
      if (currentTabletAudio === audio) currentTabletAudio = null;
      if (currentTabletAudioUrl === url) {
        try { URL.revokeObjectURL(url); } catch (e) {}
        currentTabletAudioUrl = null;
      }
      playNextTabletWav();
    };
    audio.onended = done;
    audio.onerror = done;
    audio.play().catch(done);
  } catch (e) {
    playNextTabletWav();
  }
}

function enqueueTabletWav(b64) {
  if (!b64) return;
  tabletAudioQueue.push(b64);
  if (!currentTabletAudio) {
    playNextTabletWav();
  }
}

function playBase64Wav(b64) {
  if (!b64) return;
  stopTabletAudio();
  enqueueTabletWav(b64);
}

function downsampleTo16k(float32Arr, inRate) {
  if (inRate === 16000) {
    const out = new Int16Array(float32Arr.length);
    for (let i = 0; i < float32Arr.length; i++) {
      const s = Math.max(-1, Math.min(1, float32Arr[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = inRate / 16000;
  const newLen = Math.floor(float32Arr.length / ratio);
  const out = new Int16Array(newLen);
  for (let i = 0; i < newLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(float32Arr.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    const count = Math.max(1, end - start);
    for (let j = start; j < end; j++) sum += float32Arr[j];
    const s = Math.max(-1, Math.min(1, sum / count));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

async function flushTabletAudio() {
  if (!tabletPcmChunks.length || tabletFetchingAudio) return;
  const chunks = tabletPcmChunks;
  tabletPcmChunks = [];
  let total = 0;
  for (const c of chunks) total += c.length;
  if (total < 3200) return;
  const merged = new Int16Array(total);
  let off = 0;
  for (const c of chunks) { merged.set(c, off); off += c.length; }
  tabletFetchingAudio = true;
  document.getElementById("modeTitle").textContent = "PENSANDO...";
  try {
    await sendTabletFrameSync();
    const wakeOnly = document.getElementById("wakeOnlyToggle")?.checked ? "1" : "0";
    const res = await apiFetch("/akis/audio_stream?sample_rate=16000&require_wake=" + wakeOnly, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: merged.buffer
    });
    if (res.body && res.body.getReader) {
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let liveReply = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          try {
            const ev = JSON.parse(line);
            if (ev.type === "heard" && ev.heard) {
              document.getElementById("queryText").textContent = "Tú: " + ev.heard;
            } else if (ev.type === "sentence") {
              liveReply = (liveReply ? liveReply + " " : "") + (ev.text || "");
              document.getElementById("replyText").textContent = liveReply;
              document.getElementById("modeTitle").textContent = "HABLANDO";
              if (ev.audio_wav_b64) enqueueTabletWav(ev.audio_wav_b64);
            } else if (ev.type === "done" && ev.reply) {
              document.getElementById("replyText").textContent = ev.reply;
            }
          } catch (e) {}
        }
      }
    }
    await refreshStatus();
  } catch (e) {
    console.error("Error audio tablet:", e);
  } finally {
    tabletFetchingAudio = false;
  }
}

function manualTalkTrigger() {
  if (!tabletActive) return;
  stopTabletAudio();
  const btn = document.getElementById("btnTalkTablet");
  if (!tabletManualListening) {
    tabletManualListening = true;
    tabletPcmChunks = [];
    tabletSpeaking = true;
    tabletSpeechStart = Date.now();
    btn.textContent = "⏹ Enviar voz";
    btn.className = "btn warn";
  } else {
    tabletManualListening = false;
    tabletSpeaking = false;
    btn.textContent = "🎙️ Hablar (Tablet)";
    btn.className = "btn primary";
    flushTabletAudio();
  }
}

function sendTabletFrameSync() {
  return new Promise((resolve) => {
    if (!tabletActive || !tabletVideo.videoWidth || !tabletVideo.videoHeight) return resolve();
    const maxDim = 640;
    const scale = Math.min(1, maxDim / Math.max(tabletVideo.videoWidth, tabletVideo.videoHeight));
    const w = Math.max(160, Math.round(tabletVideo.videoWidth * scale));
    const h = Math.max(120, Math.round(tabletVideo.videoHeight * scale));
    if (tabletCanvas.width !== w || tabletCanvas.height !== h) {
      tabletCanvas.width = w;
      tabletCanvas.height = h;
    }
    const ctx = tabletCanvas.getContext("2d");
    ctx.drawImage(tabletVideo, 0, 0, w, h);
    tabletCanvas.toBlob(async (blob) => {
      if (!blob || !tabletActive) return resolve();
      try {
        const recParam = tabletFacingMode === "environment" ? "0" : "1";
        const res = await apiFetch("/akis/vision/frame?recognize=" + recParam, {
          method: "POST",
          headers: { "Content-Type": "image/jpeg" },
          body: blob
        });
        tabletLastFrameSentAt = Date.now();
        const data = await res.json();
        if (data.user_label) {
          document.getElementById("userLabel").textContent = data.user_label;
        }
        if (data.cam_status && tabletVideo) {
          tabletCamStatus = data.cam_status;
          const rearCls = tabletFacingMode === "environment" ? " rear" : "";
          tabletVideo.className = "cam-preview active" + rearCls + " cam-" + data.cam_status;
        }
      } catch (e) {}
      resolve();
    }, "image/jpeg", 0.85);
  });
}

function sendTabletFrame() {
  const isRear = tabletFacingMode === "environment";
  const minInterval = (isRear || tabletCamStatus === "recognized") ? 10000 : 2500;
  if (Date.now() - tabletLastFrameSentAt < minInterval) return;
  sendTabletFrameSync();
}

async function lookNow() {
  if (tabletActive) {
    await sendTabletFrameSync();
    const inp = document.getElementById("chatInput");
    inp.value = "Describe lo que ves frente a ti";
    await sendChat(new Event("submit"));
  } else {
    refreshStatus();
  }
}

async function flipTabletCamera() {
  if (!tabletActive || !navigator.mediaDevices?.getUserMedia) return;
  const nextFacing = tabletFacingMode === "user" ? "environment" : "user";
  let currentDeviceId = "";
  if (tabletStream) {
    for (const oldTr of tabletStream.getVideoTracks()) {
      currentDeviceId = oldTr.getSettings?.().deviceId || currentDeviceId;
      oldTr.stop();
      tabletStream.removeTrack(oldTr);
    }
  }
  tabletVideo.srcObject = null;
  await new Promise((r) => setTimeout(r, 180));

  let videoConstraint = { facingMode: { ideal: nextFacing }, width: { ideal: 640 }, height: { ideal: 480 } };
  try {
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    if (devs.length > 1) {
      const rx = nextFacing === "environment" ? /back|rear|traser|env|0/i : /front|user|frontal|1/i;
      const match = devs.find((d) => d.deviceId !== currentDeviceId && rx.test(d.label || ""))
        || devs.find((d) => d.deviceId !== currentDeviceId);
      if (match && match.deviceId) {
        videoConstraint = { deviceId: { exact: match.deviceId }, width: { ideal: 640 }, height: { ideal: 480 } };
      }
    }
  } catch (e) {}

  try {
    const newCam = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
    const newTrack = newCam.getVideoTracks()[0];
    if (!newTrack) throw new Error("Sin pista de video");
    if (tabletStream) tabletStream.addTrack(newTrack);
    tabletFacingMode = nextFacing;
    tabletVideo.srcObject = tabletStream;
    if (tabletFacingMode === "environment") tabletVideo.classList.add("rear");
    else tabletVideo.classList.remove("rear");
    await tabletVideo.play();
    sendTabletFrame();
    refreshStatus();
  } catch (e) {
    try {
      const fallback = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: tabletFacingMode }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
      const fbTrack = fallback.getVideoTracks()[0];
      if (fbTrack && tabletStream) tabletStream.addTrack(fbTrack);
      tabletVideo.srcObject = tabletStream;
      await tabletVideo.play();
    } catch (_) {}
    alert("No se pudo cambiar a la cámara " + (nextFacing === "environment" ? "trasera" : "frontal") + ": " + e.message);
  }
}

async function openEnroll() {
  document.getElementById("enrollModal").classList.add("open");
  document.getElementById("enrollStatus").textContent = "Mira de frente con buena luz y presiona capturar.";
  const vid = document.getElementById("enrollVideo");
  try {
    if (tabletActive && tabletStream && tabletStream.getVideoTracks().length) {
      vid.srcObject = tabletStream;
    } else if (navigator.mediaDevices?.getUserMedia) {
      enrollTempStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
      vid.srcObject = enrollTempStream;
    }
    await vid.play();
  } catch (e) {
    document.getElementById("enrollStatus").textContent = "No se pudo abrir la cámara: " + e.message;
  }
}

function closeEnroll() {
  document.getElementById("enrollModal").classList.remove("open");
  const vid = document.getElementById("enrollVideo");
  if (vid) vid.srcObject = null;
  if (enrollTempStream) {
    for (const tr of enrollTempStream.getTracks()) tr.stop();
    enrollTempStream = null;
  }
}

async function startEnrollment() {
  const name = (document.getElementById("enrollName").value || "").trim();
  const statusEl = document.getElementById("enrollStatus");
  const btn = document.getElementById("btnCaptureEnroll");
  if (name.length < 2) {
    statusEl.textContent = "Ingresa un nombre de al menos 2 letras.";
    return;
  }
  const vid = document.getElementById("enrollVideo");
  if (!vid || !vid.videoWidth) {
    statusEl.textContent = "La cámara aún no está lista.";
    return;
  }
  btn.disabled = true;
  const frames = [];
  const capCanvas = document.createElement("canvas");
  const scale = Math.min(1, 640 / Math.max(vid.videoWidth, vid.videoHeight));
  capCanvas.width = Math.max(160, Math.round(vid.videoWidth * scale));
  capCanvas.height = Math.max(120, Math.round(vid.videoHeight * scale));
  const ctx = capCanvas.getContext("2d");
  for (let i = 1; i <= 3; i++) {
    statusEl.textContent = "Capturando foto " + i + " de 3...";
    ctx.drawImage(vid, 0, 0, capCanvas.width, capCanvas.height);
    frames.push(capCanvas.toDataURL("image/jpeg", 0.88));
    if (i < 3) await new Promise((r) => setTimeout(r, 450));
  }
  statusEl.textContent = "Procesando rostro en Radxa...";
  try {
    const res = await apiFetch("/akis/enroll", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ display_name: name, images_b64: frames })
    });
    const out = await res.json();
    statusEl.textContent = "✅ Usuario '" + out.display_name + "' guardado (" + out.samples_saved + " muestras).";
  } catch (e) {
    statusEl.textContent = "❌ No se pudo enrolar. Acércate con buena luz e intenta de nuevo.";
  } finally {
    btn.disabled = false;
  }
}

async function setPeripheralsMode(useTablet) {
  if (switchingPeripherals) return;
  switchingPeripherals = true;
  try {
    if (!useTablet) {
      stopTabletPeripherals();
      await sendAction("set_tablet_mode", false);
      await refreshStatus();
      return;
    }
    if (!tabletActive) {
      await toggleTabletPeripherals();
    }
  } finally {
    switchingPeripherals = false;
    refreshStatus();
  }
}

async function requestTabletWakeLock() {
  if (!("wakeLock" in navigator) || tabletWakeLock) return;
  try {
    tabletWakeLock = await navigator.wakeLock.request("screen");
    tabletWakeLock.addEventListener("release", () => { tabletWakeLock = null; });
  } catch (e) {}
}

function releaseTabletWakeLock() {
  if (tabletWakeLock) {
    try { tabletWakeLock.release(); } catch (e) {}
    tabletWakeLock = null;
  }
}

function handleAudioFrame(input, sampleRate) {
  let sum = 0;
  for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
  const rms = Math.sqrt(sum / input.length);
  const bar = document.getElementById("micBarFill");
  if (bar) bar.style.width = Math.min(100, Math.round(rms * 900)) + "%";
  if (!tabletActive || tabletPlayingAudio || tabletFetchingAudio || Date.now() < tabletMuteUntil) return;
  const threshold = parseFloat(document.getElementById("micSens")?.value || "0.038") || 0.038;
  const pcm16 = downsampleTo16k(input, sampleRate);
  const now = Date.now();
  if (tabletManualListening) {
    tabletPcmChunks.push(pcm16);
    if (now - tabletSpeechStart > 10000) manualTalkTrigger();
    return;
  }
  if (rms > threshold) {
    tabletSpeechFrames += 1;
    if (!tabletSpeaking && tabletSpeechFrames >= 2) {
      tabletSpeaking = true;
      tabletSpeechStart = now;
      tabletPcmChunks = tabletPreRoll.slice();
    }
    if (tabletSpeaking) {
      tabletSilenceSince = 0;
      tabletPcmChunks.push(pcm16);
    } else {
      tabletPreRoll.push(pcm16);
      if (tabletPreRoll.length > 4) tabletPreRoll.shift();
    }
  } else if (tabletSpeaking) {
    tabletSpeechFrames = 0;
    tabletPcmChunks.push(pcm16);
    if (!tabletSilenceSince) tabletSilenceSince = now;
    if (now - tabletSilenceSince > 520 || now - tabletSpeechStart > 9000) {
      tabletSpeaking = false;
      tabletSilenceSince = 0;
      flushTabletAudio();
    }
  } else {
    tabletSpeechFrames = 0;
    tabletPreRoll.push(pcm16);
    if (tabletPreRoll.length > 4) tabletPreRoll.shift();
  }
}

async function setupTabletAudioCapture(stream) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  tabletAudioCtx = new AudioCtx();
  const src = tabletAudioCtx.createMediaStreamSource(stream);
  const muteGain = tabletAudioCtx.createGain();
  muteGain.gain.value = 0;
  if (tabletAudioCtx.audioWorklet) {
    try {
      const workletCode = `
        class AkisMicProcessor extends AudioWorkletProcessor {
          constructor() { super(); this._buf = []; this._len = 0; }
          process(inputs) {
            const ch = inputs[0] && inputs[0][0];
            if (ch && ch.length) {
              this._buf.push(new Float32Array(ch));
              this._len += ch.length;
              if (this._len >= 4096) {
                const out = new Float32Array(this._len);
                let off = 0;
                for (const b of this._buf) { out.set(b, off); off += b.length; }
                this._buf = []; this._len = 0;
                this.port.postMessage(out, [out.buffer]);
              }
            }
            return true;
          }
        }
        registerProcessor("akis-mic-processor", AkisMicProcessor);
      `;
      const modUrl = URL.createObjectURL(new Blob([workletCode], { type: "application/javascript" }));
      await tabletAudioCtx.audioWorklet.addModule(modUrl);
      URL.revokeObjectURL(modUrl);
      tabletWorkletNode = new AudioWorkletNode(tabletAudioCtx, "akis-mic-processor");
      tabletWorkletNode.port.onmessage = (e) => handleAudioFrame(e.data, tabletAudioCtx.sampleRate);
      src.connect(tabletWorkletNode);
      tabletWorkletNode.connect(muteGain);
      muteGain.connect(tabletAudioCtx.destination);
      return;
    } catch (e) {}
  }
  tabletProcessor = tabletAudioCtx.createScriptProcessor(4096, 1, 1);
  tabletProcessor.onaudioprocess = (ev) => {
    const out = ev.outputBuffer.getChannelData(0);
    if (out) out.fill(0);
    handleAudioFrame(ev.inputBuffer.getChannelData(0), tabletAudioCtx.sampleRate);
  };
  src.connect(tabletProcessor);
  tabletProcessor.connect(muteGain);
  muteGain.connect(tabletAudioCtx.destination);
}

async function toggleTabletPeripherals() {
  if (tabletActive) {
    stopTabletPeripherals();
    await sendAction("set_tablet_mode", false);
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    if (window.location.protocol === "http:") {
      const target = "https://" + window.location.hostname + ":8443/kiosk?token=" + encodeURIComponent(getToken());
      if (window.confirm("Para usar cámara y micrófono de la tablet se requiere HTTPS. ¿Abrir ahora " + target + "?")) {
        window.location.href = target;
      }
      return;
    }
    alert("Tu navegador bloqueó cámara/micrófono. Asegúrate de abrir la página por HTTPS en el puerto 8443.");
    return;
  }
  try {
    tabletStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: tabletFacingMode }, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
    });
    tabletVideo.srcObject = tabletStream;
    tabletVideo.classList.add("active");
    if (tabletFacingMode === "environment") tabletVideo.classList.add("rear");
    else tabletVideo.classList.remove("rear");
    tabletVideo.onloadeddata = () => { sendTabletFrame(); };
    await tabletVideo.play();
    await setupTabletAudioCapture(tabletStream);
    await requestTabletWakeLock();

    tabletActive = true;
    await sendAction("set_tablet_mode", true);
    sendTabletFrame();
    tabletFrameTimer = setInterval(sendTabletFrame, 2500);
    tabletHeartbeatTimer = setInterval(() => sendAction("tablet_heartbeat", true), 8000);
    refreshStatus();
  } catch (e) {
    stopTabletPeripherals();
    alert("No se pudo activar cámara/micrófono de la tablet: " + e.message);
  }
}

function stopTabletPeripherals() {
  tabletActive = false;
  tabletManualListening = false;
  tabletSpeaking = false;
  tabletPcmChunks = [];
  tabletPreRoll = [];
  releaseTabletWakeLock();
  stopTabletAudio();
  if (tabletFrameTimer) { clearInterval(tabletFrameTimer); tabletFrameTimer = null; }
  if (tabletHeartbeatTimer) { clearInterval(tabletHeartbeatTimer); tabletHeartbeatTimer = null; }
  if (tabletWorkletNode) { try { tabletWorkletNode.disconnect(); } catch (e) {} tabletWorkletNode = null; }
  if (tabletProcessor) { try { tabletProcessor.disconnect(); } catch (e) {} tabletProcessor = null; }
  if (tabletAudioCtx) { try { tabletAudioCtx.close(); } catch (e) {} tabletAudioCtx = null; }
  if (tabletStream) {
    for (const tr of tabletStream.getTracks()) tr.stop();
    tabletStream = null;
  }
  if (tabletVideo) {
    tabletVideo.srcObject = null;
    tabletVideo.className = "cam-preview";
  }
  const bar = document.getElementById("micBarFill");
  if (bar) bar.style.width = "0%";
  const btn = document.getElementById("btnTalkTablet");
  if (btn) { btn.textContent = "🎙️ Hablar (Tablet)"; btn.className = "btn primary"; }
}

function confirmShutdown() {
  const btn = document.getElementById("btnPower");
  if (!shutdownArmed) {
    shutdownArmed = true;
    btn.textContent = "⚠ CONFIRMAR";
    clearTimeout(shutdownTimer);
    shutdownTimer = setTimeout(() => {
      shutdownArmed = false;
      btn.textContent = "⏻ APAGAR";
    }, 5000);
    return;
  }
  clearTimeout(shutdownTimer);
  shutdownArmed = false;
  btn.textContent = "Apagando...";
  sendAction("shutdown", true);
}

function toggleFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}

async function openPhotos() {
  document.getElementById("photosModal").classList.add("open");
  backToGrid();
  const grid = document.getElementById("photosGrid");
  grid.innerHTML = "<span style='color:var(--muted)'>Cargando fotos...</span>";
  try {
    const res = await apiFetch("/akis/photos");
    const data = await res.json();
    const files = data.photos || [];
    if (!files.length) {
      grid.innerHTML = "<span style='color:var(--muted)'>No hay capturas guardadas todavía.</span>";
      return;
    }
    grid.innerHTML = "";
    const tok = encodeURIComponent(getToken());
    for (const name of files) {
      const card = document.createElement("div");
      card.className = "photo-card";
      const img = document.createElement("img");
      img.src = "/akis/photos/" + encodeURIComponent(name) + "?token=" + tok;
      const lbl = document.createElement("span");
      lbl.textContent = name;
      card.appendChild(img);
      card.appendChild(lbl);
      card.onclick = () => showPreview(name, img.src);
      grid.appendChild(card);
    }
  } catch (e) {
    grid.innerHTML = "<span style='color:var(--red)'>No se pudieron cargar las fotos.</span>";
  }
}

function showPreview(name, src) {
  document.getElementById("photosGrid").style.display = "none";
  document.getElementById("photoPreview").style.display = "flex";
  document.getElementById("previewImg").src = src;
  document.getElementById("previewName").textContent = name;
}

function backToGrid() {
  document.getElementById("photoPreview").style.display = "none";
  document.getElementById("photosGrid").style.display = "grid";
}

function closePhotos() {
  document.getElementById("photosModal").classList.remove("open");
}

function startEventStream() {
  if (tabletEventSource) {
    try { tabletEventSource.close(); } catch (e) {}
    tabletEventSource = null;
  }
  const tok = getToken();
  if (!tok || typeof EventSource === "undefined") return;
  tabletEventSource = new EventSource("/akis/events?token=" + encodeURIComponent(tok));
  tabletEventSource.onmessage = (ev) => {
    try {
      const payload = JSON.parse(ev.data);
      renderState(Object.assign({}, stateCache, payload));
    } catch (e) {}
  };
  tabletEventSource.onerror = () => {
    document.getElementById("connDot").classList.add("offline");
  };
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && tabletActive) {
    requestTabletWakeLock();
  }
});

window.addEventListener("pagehide", () => {
  if (tabletActive) {
    const tok = getToken();
    try {
      fetch("/akis/action", {
        method: "POST",
        keepalive: true,
        headers: Object.assign({ "Content-Type": "application/json" }, tok ? { "x-akis-token": tok } : {}),
        body: JSON.stringify({ action: "set_tablet_mode", value: false })
      });
    } catch (e) {}
    stopTabletPeripherals();
  }
});

if (!getToken()) askToken(false);
loadAudioPrefs();
refreshStatus();
startEventStream();
setInterval(refreshStatus, 5000);
</script>
</body>
</html>
"""
