import argparse
import asyncio
import json
import random
import sqlite3
import threading
import time
import webbrowser
from collections import Counter
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import sqrt
from pathlib import Path
from urllib.parse import parse_qs, urlparse


TARGET_NAME = "HARU-NANO"
TARGET_ADDRESS = "3C:1B:85:25:FB:28"
SERVICE_UUID = "7e1f1000-6a72-4e31-8f19-2f6b02e79100"
SENSOR_CHAR_UUID = "7e1f1001-6a72-4e31-8f19-2f6b02e79100"

DEFAULT_DB_PATH = Path("uno_q_board.db")
DEFAULT_DASHBOARD_HOST = "127.0.0.1"
DEFAULT_DASHBOARD_PORT = 8765
BLE_SCAN_TIMEOUT_SECONDS = 20.0
BLE_CONNECT_TIMEOUT_SECONDS = 20.0
BLE_RETRY_DELAY_SECONDS = 5.0
APP_DIR = Path(__file__).resolve().parent
MASCOT_ASSET_PATH = APP_DIR / "assets" / "mascot.gif"
HARU_IDLE_PATH  = APP_DIR / "assets" / "haru_idle.gif"
HARU_ANGRY_PATH = APP_DIR / "assets" / "haru_angry.gif"
HARU_HAPPY_PATH = APP_DIR / "assets" / "huru_happy.gif"   # filename is "huru" not "haru"

# BLE button state — shared between asyncio loop and HTTP handler threads
_ble = {"status": "idle", "device": "", "address": "", "error": ""}
_ble_lock = threading.Lock()
_ble_task = None   # asyncio.Task
_event_loop = None

# ---- EEG blink detector (server-side, sample-to-sample change) -----------
# A blink causes a fast deflection in the raw EEG signal; we threshold on
# |v[n] - v[n-1]| and require BLINK_BURST_N consecutive big jumps before
# counting one. BLINK_REFRAC_SAMPLES gate between counted blinks. Tune via
# env vars without redeploying.
import os as _os
BLINK_THRESHOLD      = int(_os.environ.get("BLINK_THRESHOLD", "500"))
BLINK_BURST_N        = int(_os.environ.get("BLINK_BURST_N", "3"))
BLINK_REFRAC_SAMPLES = int(_os.environ.get("BLINK_REFRAC_SAMPLES", "150"))
BLINK_WINDOW_MS      = int(_os.environ.get("BLINK_WINDOW_MS", "60000"))

_blink_lock = threading.Lock()
_blink_state = {
    "window_start_ts":     None,
    "blinks_in_window":    0,
    "consec":              0,
    "armed":               True,
    "samples_since_blink": 10**9,
    "prev_v":              None,
}

def _extract_raw_samples(payload_hex):
    """Pull 0x80 RAW_WAVE values out of one ThinkGear payload (hex string)."""
    try:
        b = bytes.fromhex(payload_hex)
    except ValueError:
        return []
    out, i, n = [], 0, len(b)
    while i < n:
        code = b[i]; i += 1
        if code >= 0x80:
            if i >= n: break
            vlen = b[i]; i += 1
            if i + vlen > n: break
            if code == 0x80 and vlen == 2:
                out.append(int.from_bytes(b[i:i + 2], "big", signed=True))
            i += vlen
        else:
            i += 1   # single-byte value follows the code
    return out

def _process_chunk_for_blinks(client_ts, packets):
    """Update detector state with this chunk's raw samples. Returns
    (bpm, window_ts) when a window completes, else (None, None)."""
    with _blink_lock:
        s = _blink_state
        if s["window_start_ts"] is None:
            s["window_start_ts"] = client_ts
        prev = s["prev_v"]
        for p in packets:
            hex_s = p.get("hex") if isinstance(p, dict) else None
            if not hex_s: continue
            for v in _extract_raw_samples(hex_s):
                s["samples_since_blink"] += 1
                if prev is None:
                    prev = v; continue
                diff = abs(v - prev)
                prev = v
                if diff >= BLINK_THRESHOLD:
                    s["consec"] += 1
                    if (s["armed"]
                            and s["consec"] >= BLINK_BURST_N
                            and s["samples_since_blink"] >= BLINK_REFRAC_SAMPLES):
                        s["blinks_in_window"]    += 1
                        s["samples_since_blink"]  = 0
                        s["armed"]                = False
                else:
                    s["consec"] = 0
                    s["armed"]  = True
        s["prev_v"] = prev
        if client_ts - s["window_start_ts"] >= BLINK_WINDOW_MS:
            bpm        = s["blinks_in_window"]
            window_ts  = s["window_start_ts"]
            s["window_start_ts"]  = client_ts
            s["blinks_in_window"] = 0
            return bpm, window_ts
        return None, None


DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS sensor_readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    captured_at TEXT NOT NULL,
    prox REAL,
    raw_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS anomalies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reading_id INTEGER NOT NULL,
    captured_at TEXT NOT NULL,
    severity TEXT NOT NULL,
    metric TEXT NOT NULL,
    message TEXT NOT NULL,
    feedback TEXT NOT NULL,
    FOREIGN KEY (reading_id) REFERENCES sensor_readings (id)
);

CREATE INDEX IF NOT EXISTS idx_sensor_readings_captured_at
    ON sensor_readings (captured_at);
CREATE INDEX IF NOT EXISTS idx_anomalies_captured_at
    ON anomalies (captured_at);

-- EEG: per-minute blink counts derived by the server from streamed raw chunks.
CREATE TABLE IF NOT EXISTS blinks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,          -- client ts at window start (epoch ms)
    bpm INTEGER NOT NULL,         -- blinks counted in that 60s window
    received_at INTEGER NOT NULL  -- server wall clock (epoch ms)
);

-- EEG: streamed raw payload buckets from the Mac browser (eeg/webserial.html).
-- packets_json is the original JSON array of {t_ms, codes, hex} packets,
-- stored as a single BLOB for cheap inserts and whole-chunk replay.
CREATE TABLE IF NOT EXISTS eeg_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    bucket_start_ms INTEGER NOT NULL,
    bucket_end_ms INTEGER NOT NULL,
    packet_count INTEGER NOT NULL,
    byte_size INTEGER NOT NULL,
    packets_json BLOB NOT NULL,
    received_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eeg_chunks_ts ON eeg_chunks (ts);
CREATE INDEX IF NOT EXISTS idx_blinks_ts     ON blinks (ts);
"""


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Haru-si-né</title>
  <style>
    :root {
      --ink: #111813; --muted: #5b665d; --paper: #f7f4ec; --panel: #fffdf7;
      --line: #d9d1c3; --green: #1d6b4f; --blue: #22577a; --amber: #ad6200;
      --red: #a83232; --shadow: 0 18px 44px rgba(37,31,22,0.12);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; min-height: 100vh;
      font-family: ui-serif, Georgia, Cambria, "Times New Roman", serif;
      color: var(--ink);
      background:
        linear-gradient(90deg, rgba(17,24,19,0.045) 1px, transparent 1px) 0 0 / 42px 42px,
        linear-gradient(rgba(17,24,19,0.035) 1px, transparent 1px) 0 0 / 42px 42px,
        var(--paper);
    }
    header {
      display: grid; grid-template-columns: 1fr auto; align-items: end;
      gap: 24px; max-width: 1280px; margin: 0 auto;
      padding: 28px 20px 18px; border-bottom: 2px solid var(--ink);
    }
    h1 { margin: 0; font-size: clamp(1.8rem, 4vw, 3.6rem); line-height: 0.95; }
    .status {
      padding: 10px 12px; border: 2px solid var(--ink);
      background: var(--panel); box-shadow: 3px 3px 0 var(--ink);
      font-family: ui-monospace, Menlo, monospace; font-size: 0.78rem;
      text-transform: uppercase; white-space: nowrap;
    }
    main { max-width: 1280px; margin: 0 auto; padding: 22px 20px 48px; display: flex; flex-direction: column; gap: 20px; }

    /* Mascot */
    .mascot-panel {
      display: grid; grid-template-columns: 1fr minmax(180px, 280px); grid-template-rows: 1fr auto;
      gap: 0 24px; align-items: end;
      border: 2px solid var(--ink);
      background: linear-gradient(135deg, #fffdf7 0%, #fff2dd 100%);
      box-shadow: 3px 3px 0 var(--ink); padding: 18px 0 0 22px; overflow: hidden;
    }
    .mascot { width: 100%; max-height: 300px; object-fit: contain; object-position: bottom center; align-self: end; filter: drop-shadow(0 14px 20px rgba(120,69,20,0.22)); }
    .lux-bar { grid-column: 1 / -1; border-top: 1px solid var(--ink); padding: 8px 22px; display: flex; align-items: center; gap: 12px; background: rgba(255,253,247,0.92); flex-wrap: wrap; }
    .lux-divider { width: 1px; height: 28px; background: var(--line); flex-shrink: 0; }
    .lux-icon { font-size: 1.3rem; line-height: 1; flex-shrink: 0; }
    .lux-text { display: flex; flex-direction: column; gap: 1px; }
    .lux-text b { font-family: ui-monospace, Menlo, monospace; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .lux-text small { font-family: ui-monospace, Menlo, monospace; font-size: 0.6rem; text-transform: uppercase; color: var(--muted); }
    .mascot-panel--break { border-color: var(--amber) !important; box-shadow: 3px 3px 0 var(--amber) !important; }
    .speech--break { border-color: var(--amber) !important; background: #fffbf0 !important; }
    .speech--break strong { color: var(--amber); }
    .mascot-panel--happy { border-color: var(--green) !important; box-shadow: 3px 3px 0 var(--green) !important; }
    .speech--happy { border-color: var(--green) !important; background: #f1faf4 !important; }
    .speech--happy strong { color: var(--green); }

    /* Break popup overlay */
    .break-overlay { display: none; position: fixed; inset: 0; background: rgba(17,24,19,0.55); z-index: 999; align-items: center; justify-content: center; }
    .break-overlay.show { display: flex; animation: fade-in 0.3s ease; }
    .break-popup {
      background: linear-gradient(135deg, #fffdf7 0%, #fff3cc 100%);
      border: 2px solid var(--amber); box-shadow: 6px 6px 0 var(--amber);
      max-width: 900px; width: 92%; padding: 0; overflow: hidden;
      animation: popup-in 0.4s cubic-bezier(0.34,1.56,0.64,1);
      display: grid; grid-template-columns: 320px 1fr;
    }
    .break-popup-mascot { background: linear-gradient(180deg,#fff8e6,#ffe8a0); display: flex; align-items: flex-end; justify-content: center; padding-top: 12px; min-height: 380px; }
    .break-popup-mascot img { width: 300px; object-fit: contain; animation: popup-bounce 0.6s cubic-bezier(0.34,1.56,0.64,1) 0.15s both; }
    .break-popup-body { padding: 40px 36px 36px; display: flex; flex-direction: column; gap: 16px; justify-content: center; }
    .break-popup-label { font-family: ui-monospace, Menlo, monospace; font-size: 0.82rem; text-transform: uppercase; color: var(--amber); letter-spacing: 0.06em; }
    .break-popup-title { font-size: clamp(1.9rem, 3.5vw, 3rem); font-weight: 700; line-height: 1.15; margin: 0; }
    .break-popup-body p { margin: 0; color: var(--muted); line-height: 1.5; font-size: 1.2rem; }
    .break-popup-countdown { font-family: ui-monospace, Menlo, monospace; font-size: 3.6rem; font-weight: 700; color: var(--amber); }
    .break-popup-dismiss { align-self: flex-start; margin-top: 4px; }
    @keyframes fade-in { from{opacity:0} to{opacity:1} }
    @keyframes popup-in { from{transform:scale(0.85) translateY(20px);opacity:0} to{transform:scale(1) translateY(0);opacity:1} }
    @keyframes popup-bounce { from{transform:translateY(30px)} to{transform:translateY(0)} }
    .speech {
      position: relative; align-self: center; margin-bottom: 22px;
      padding: 22px 24px; border: 2px solid var(--ink);
      background: #fffdf7; border-radius: 6px; min-height: 140px;
    }
    .speech::before {
      content: ""; position: absolute; right: -18px; bottom: 28px;
      width: 24px; height: 24px; background: #fffdf7;
      border-right: 2px solid var(--ink); border-bottom: 2px solid var(--ink);
      transform: rotate(-45deg);
    }
    .speech-label { display: block; font-family: ui-monospace, Menlo, monospace; text-transform: uppercase; color: var(--muted); font-size: 0.72rem; margin-bottom: 10px; }
    .speech strong { display: block; font-size: clamp(1.4rem, 2.8vw, 2.4rem); line-height: 1.1; margin-bottom: 10px; }
    .speech p { margin: 0; color: var(--muted); line-height: 1.5; font-size: 1.05rem; }

    /* Section */
    .section-block { border: 2px solid var(--ink); background: var(--panel); box-shadow: 3px 3px 0 var(--ink); padding: 16px; }
    .section-head { display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }
    .section-head h2, .section-block > h2 { margin: 0 0 12px; font-family: ui-monospace, Menlo, monospace; text-transform: uppercase; font-size: 0.76rem; color: var(--muted); }
    .badge { font-family: ui-monospace, Menlo, monospace; font-size: 0.66rem; text-transform: uppercase; padding: 3px 8px; border: 1.5px solid var(--amber); color: var(--amber); border-radius: 3px; }

    /* EEG */
    .eeg-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
    .daily-kpi { display: inline-flex; align-items: baseline; gap: 6px; }
    .daily-kpi strong { font-family: ui-monospace, Menlo, monospace; font-size: 1.8rem; font-weight: 700; color: var(--ink); line-height: 1; }
    .daily-kpi em { font-style: normal; font-family: ui-monospace, Menlo, monospace; font-size: 0.7rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; }
    .daily-kpi.good strong { color: var(--green); }
    .daily-kpi.warn strong { color: var(--amber); }
    .daily-kpi.bad  strong { color: var(--red); }
    .eeg-card { border: 1px solid var(--ink); background: var(--paper); overflow: hidden; }
    .eeg-card span { display: block; font-family: ui-monospace, Menlo, monospace; font-size: 0.68rem; text-transform: uppercase; color: var(--muted); padding: 5px 8px 3px; }
    .eeg-card canvas { width: 100%; height: 72px; display: block; }

    /* Sensor grid */
    .sensor-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
    .panel { border: 2px solid var(--ink); background: var(--panel); box-shadow: 2px 2px 0 var(--ink); padding: 13px; min-width: 0; }
    .panel h3 { margin: 0 0 8px; font-family: ui-monospace, Menlo, monospace; text-transform: uppercase; font-size: 0.7rem; color: var(--muted); }
    .panel canvas { width: 100%; height: 150px; display: block; border: 1px solid var(--ink); background: #fffaf0; }

    /* Anomaly feed */
    .feedback { display: flex; flex-direction: column; gap: 8px; max-height: 210px; overflow-y: auto; }
    .event { border-left: 5px solid var(--blue); padding: 8px 10px 8px 11px; background: #fffaf0; }
    .event.warning { border-color: var(--amber); } .event.critical { border-color: var(--red); }
    .event strong { display: block; font-size: 0.88rem; margin-bottom: 3px; }
    .event p { margin: 0; color: var(--muted); font-size: 0.82rem; line-height: 1.3; }
    .empty { display: grid; place-items: center; min-height: 80px; border: 1px dashed var(--line); color: var(--muted); font-size: 0.84rem; }

    /* Log table */
    .log-panel { border: 2px solid var(--ink); background: var(--panel); box-shadow: 3px 3px 0 var(--ink); padding: 14px; overflow-x: auto; }
    .log-panel h2 { margin: 0 0 12px; font-family: ui-monospace, Menlo, monospace; text-transform: uppercase; font-size: 0.76rem; color: var(--muted); }
    table { width: 100%; border-collapse: collapse; font-family: ui-monospace, Menlo, monospace; font-size: 0.78rem; }
    th, td { text-align: left; padding: 7px 6px; border-bottom: 1px solid var(--line); white-space: nowrap; }
    th { color: var(--muted); text-transform: uppercase; }
    td.raw { max-width: 280px; overflow: hidden; text-overflow: ellipsis; }

    /* 20-20-20 Timer */
    .timer-section { border: 2px solid var(--ink); box-shadow: 3px 3px 0 var(--ink); padding: 16px 20px; background: var(--panel); transition: border-color 0.4s; }
    .timer-section--break { border-color: var(--amber) !important; box-shadow: 8px 8px 0 var(--amber) !important; }
    .timer-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; flex-wrap: wrap; gap: 10px; }
    .timer-top h2 { margin: 0; font-family: ui-monospace, Menlo, monospace; text-transform: uppercase; font-size: 0.78rem; color: var(--muted); }
    .timer-badge-pill { font-family: ui-monospace, Menlo, monospace; font-size: 0.7rem; text-transform: uppercase; padding: 4px 12px; border: 2px solid var(--ink); background: var(--paper); transition: background 0.3s; }
    .timer-badge-pill--working { background: var(--green); color: #fff; border-color: var(--green); }
    .timer-badge-pill--break { background: var(--amber); color: #fff; border-color: var(--amber); animation: blink 0.8s infinite; }
    .timer-body { display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 24px; }
    .timer-inputs { display: grid; grid-template-columns: max-content 64px max-content; gap: 8px 10px; align-items: center; }
    .timer-row { display: contents; }
    .timer-row span { font-family: ui-monospace, Menlo, monospace; font-size: 0.74rem; text-transform: uppercase; color: var(--muted); }
    .timer-row input[type=number] { width: 64px; padding: 5px 8px; border: 2px solid var(--ink); background: var(--paper); font-family: ui-monospace, Menlo, monospace; font-size: 0.88rem; text-align: center; -moz-appearance: textfield; }
    .timer-row input::-webkit-outer-spin-button, .timer-row input::-webkit-inner-spin-button { -webkit-appearance: none; }
    .timer-row input:disabled { opacity: 0.45; }
    .timer-display { text-align: center; }
    .timer-label { font-family: ui-monospace, Menlo, monospace; font-size: 0.7rem; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }
    .timer-clock { font-family: ui-monospace, Menlo, monospace; font-size: clamp(2.2rem, 5vw, 3.8rem); font-weight: 700; line-height: 1; letter-spacing: 0.02em; }
    .timer-actions { display: flex; flex-direction: column; gap: 8px; }
    .timer-progress { height: 6px; background: var(--line); margin-top: 14px; overflow: hidden; }
    .timer-fill { height: 100%; width: 0%; background: var(--green); transition: width 1s linear, background 0.4s; }
    .timer-fill--break { background: var(--amber); }
    @media (max-width: 700px) { .timer-body { grid-template-columns: 1fr; } .timer-display { order: -1; } }

    /* Connection bar */
    .conn-bar { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .conn-card {
      border: 2px solid var(--ink); background: var(--panel);
      box-shadow: 3px 3px 0 var(--ink); padding: 14px 18px;
      display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
    }
    .conn-card--disabled { opacity: 0.5; }
    .conn-info { display: flex; align-items: center; gap: 10px; }
    .conn-dot { width: 11px; height: 11px; border-radius: 50%; background: var(--line); flex-shrink: 0; }
    .conn-dot--scanning { background: var(--amber); animation: blink 0.9s infinite; }
    .conn-dot--connected { background: var(--green); }
    .conn-dot--error { background: var(--red); }
    @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.2} }
    .conn-label { font-family: ui-monospace, Menlo, monospace; font-size: 0.8rem; text-transform: uppercase; font-weight: 700; letter-spacing: 0.02em; }
    .conn-status { font-family: ui-monospace, Menlo, monospace; font-size: 0.7rem; color: var(--muted); max-width: 220px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .conn-actions { display: flex; align-items: center; gap: 8px; }
    .btn { font-family: ui-monospace, Menlo, monospace; font-size: 0.74rem; text-transform: uppercase; padding: 8px 16px; cursor: pointer; border: 2px solid var(--ink); transition: background 0.1s, color 0.1s; }
    .btn-primary { background: var(--ink); color: var(--paper); box-shadow: 3px 3px 0 rgba(17,24,19,0.2); }
    .btn-primary:hover:not(:disabled) { background: var(--green); border-color: var(--green); }
    .btn-secondary { background: transparent; color: var(--ink); }
    .btn-secondary:hover:not(:disabled) { background: var(--red); border-color: var(--red); color: var(--paper); }
    button:disabled { opacity: 0.35; cursor: not-allowed; box-shadow: none; }

    @media (max-width: 920px) { .sensor-grid, .eeg-grid { grid-template-columns: repeat(2, 1fr); } .mascot-panel { grid-template-columns: 1fr; padding-left: 16px; } .speech::before { display: none; } .conn-bar { grid-template-columns: 1fr; } }
    @media (max-width: 560px) { .sensor-grid, .eeg-grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>Haru-si-né</h1>
    <div class="status" id="status">Waiting for readings</div>
  </header>
  <main>

    <!-- Connection controls -->
    <section class="conn-bar">
      <div class="conn-card">
        <div class="conn-info">
          <span class="conn-dot" id="nano-dot"></span>
          <span class="conn-label">NANO BLE</span>
          <span class="conn-status" id="nano-status">idle</span>
        </div>
        <div class="conn-actions">
          <button class="btn btn-primary" id="btn-connect" onclick="bleStart()">Connect Nano</button>
          <button class="btn btn-secondary" id="btn-disconnect" onclick="bleStop()" disabled>Disconnect</button>
        </div>
      </div>
      <div class="conn-card" id="eeg-conn-card">
        <div class="conn-info">
          <span class="conn-dot" id="eeg-conn-dot"></span>
          <span class="conn-label">EEG</span>
          <span class="conn-status" id="eeg-conn-status">awaiting stream</span>
        </div>
      </div>
    </section>

    <!-- 20-20-20 Timer -->
    <section class="timer-section" id="timer-section">
      <div class="timer-top">
        <h2>20 · 20 · 20 Eye Rest</h2>
        <span class="timer-badge-pill" id="timer-pill">Idle</span>
      </div>
      <div class="timer-body">
        <div class="timer-inputs">
          <div class="timer-row">
            <span>Focus</span>
            <input type="number" id="work-min" value="20" min="1" max="120" />
            <span>min</span>
          </div>
          <div class="timer-row">
            <span>Break</span>
            <input type="number" id="break-sec" value="20" min="5" max="300" />
            <span>sec</span>
          </div>
        </div>
        <div class="timer-display">
          <div class="timer-label" id="timer-label">Press Start to begin</div>
          <div class="timer-clock" id="timer-clock">--:--</div>
        </div>
        <div class="timer-actions">
          <button class="btn btn-primary" id="btn-timer-start" onclick="timerStart()">Start</button>
          <button class="btn btn-secondary" id="btn-timer-stop" onclick="timerStop()" disabled>Stop</button>
        </div>
      </div>
      <div class="timer-progress"><div class="timer-fill" id="timer-fill"></div></div>
    </section>

    <!-- Mascot + Speech -->
    <section class="mascot-panel" id="mascot-panel">
      <div class="speech" id="mascotSpeech">
        <span class="speech-label">Board companion</span>
        <strong>Hi, I am watching the HARU board.</strong>
        <p>When something unusual happens, I will explain it here.</p>
      </div>
      <img class="mascot" id="haru-img" src="/assets/haru_idle.gif" alt="HARU mascot" />
      <div class="lux-bar" id="lux-bar">
        <span class="lux-icon" id="lux-icon">—</span>
        <div class="lux-text">
          <b id="lux-status-label">no data</b>
          <small>ambient light</small>
        </div>
        <div class="lux-divider"></div>
        <span class="lux-icon" id="prox-icon">—</span>
        <div class="lux-text">
          <b id="prox-status-label">no data</b>
          <small>proximity</small>
        </div>
        <div class="lux-divider"></div>
        <span class="lux-icon" id="posture-icon">🪑</span>
        <div class="lux-text">
          <b id="posture-status-label">waiting</b>
          <small>posture · knn</small>
        </div>
      </div>
    </section>

    <!-- Daily Log -->
    <section class="section-block" style="padding:10px 14px">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        <span style="font-family:ui-monospace,Menlo,monospace;font-size:0.7rem;
                     text-transform:uppercase;color:var(--muted);letter-spacing:0.06em">Daily</span>
        <button onclick="_dailyShift(-1)" style="padding:2px 8px;border:1px solid var(--line);
                border-radius:3px;background:transparent;cursor:pointer;font-size:0.7rem">◀</button>
        <input type="date" id="daily-date" style="font-family:ui-monospace,Menlo,monospace;
               font-size:0.78rem;padding:2px 6px;border:1px solid var(--line);
               border-radius:3px;background:var(--paper);color:var(--ink)">
        <button onclick="_dailyShift(1)" style="padding:2px 8px;border:1px solid var(--line);
                border-radius:3px;background:transparent;cursor:pointer;font-size:0.7rem">▶</button>
        <span class="grow" style="flex:1"></span>
        <div id="daily-stats-row" style="display:flex;gap:22px;align-items:baseline;flex-wrap:wrap">
          <div class="daily-kpi"><strong id="kpi-blinks">0</strong><em>blinks</em></div>
          <div class="daily-kpi"><strong id="kpi-healthy">0</strong><em>healthy min</em></div>
          <div class="daily-kpi"><strong id="kpi-eeg-min">0</strong><em>EEG min</em></div>
          <div class="daily-kpi"><strong id="kpi-anom">0</strong><em>anomalies</em></div>
        </div>
      </div>
    </section>

    <!-- EEG / Blink Activity -->
    <section class="section-block">
      <div class="section-head" style="gap:12px;flex-wrap:wrap">
        <h2 style="margin:0">EEG · Eye Activity</h2>
        <button id="eeg-pause-btn" onclick="_toggleEegPause()"
                style="padding:5px 12px;border:1.5px solid var(--green);border-radius:4px;
                       background:transparent;color:var(--green);cursor:pointer;
                       font-family:ui-monospace,Menlo,monospace;font-size:0.72rem;
                       text-transform:uppercase">⏸ Pause</button>
      </div>
      <div class="eeg-grid">
        <div class="eeg-card" style="grid-column: span 2;">
          <span>Blinks · last minute</span>
          <div style="display:flex;align-items:baseline;gap:14px;margin-top:6px">
            <div id="blink-bpm" style="font-size:48px;font-weight:700;line-height:1;color:#7df0c2">—</div>
            <div id="blink-bpm-tag" style="font-size:13px;color:#9aa6b2">no data yet</div>
          </div>
          <div style="font-size:12px;color:#9aa6b2;margin-top:6px">
            avg <span id="blink-bpm-avg">—</span> · in-flight <span id="blink-in-flight">0</span>
          </div>
        </div>
        <div class="eeg-card" style="grid-column: span 4;">
          <span>Recent blink history (newer →)</span>
          <canvas id="blink-history" width="800" height="110"
                  style="width:100%;height:110px;display:block;margin-top:6px"></canvas>
        </div>
        <div class="eeg-card" style="grid-column: span 2;">
          <span>Raw EEG</span>
          <canvas id="band-canvas-raw"   width="600" height="72"></canvas>
        </div>
        <div class="eeg-card" style="grid-column: span 2;">
          <span>Gamma · Γ &nbsp; 30–80 Hz</span>
          <canvas id="band-canvas-gamma" width="600" height="72"></canvas>
        </div>
        <div class="eeg-card" style="grid-column: span 2;">
          <span>Beta · β &nbsp; 13–30 Hz</span>
          <canvas id="band-canvas-beta"  width="600" height="72"></canvas>
        </div>
        <div class="eeg-card" style="grid-column: span 2;">
          <span>Alpha · α &nbsp; 8–12 Hz</span>
          <canvas id="band-canvas-alpha" width="600" height="72"></canvas>
        </div>
        <div class="eeg-card" style="grid-column: span 2;">
          <span>Theta · θ &nbsp; 4–7 Hz</span>
          <canvas id="band-canvas-theta" width="600" height="72"></canvas>
        </div>
        <div class="eeg-card" style="grid-column: span 2;">
          <span>Delta · δ &nbsp; 0.5–3 Hz</span>
          <canvas id="band-canvas-delta" width="600" height="72"></canvas>
        </div>
      </div>
    </section>

    <!-- Sensor Streams -->
    <section class="section-block">
      <h2>Sensor Streams</h2>
      <div class="sensor-grid">
        <div class="panel"><h3>Accelerometer (g)</h3><canvas id="chart-accel" width="600" height="240"></canvas></div>
        <div class="panel"><h3>Gyroscope (°/s)</h3><canvas id="chart-gyro" width="600" height="240"></canvas></div>
        <div class="panel"><h3>Proximity</h3><canvas id="chart-prox" width="600" height="240"></canvas></div>
        <div class="panel"><h3>Light — lc &amp; lux</h3><canvas id="chart-light" width="600" height="240"></canvas></div>
        <div class="panel"><h3>Color (R · G · B)</h3><canvas id="chart-color" width="600" height="240"></canvas></div>
        <div class="panel">
          <h3>Anomaly Feed</h3>
          <div class="feedback" id="feedback"><div class="empty">No anomalies logged yet.</div></div>
        </div>
      </div>
    </section>

    <!-- Posture warning popup -->
    <div class="break-overlay" id="posture-overlay" onclick="_postureOverlayClick(event)">
      <div class="break-popup" id="posture-popup">
        <div class="break-popup-mascot" style="background:linear-gradient(180deg,#fff0f0,#ffd0d0)">
          <img src="/assets/haru_angry.gif" alt="HARU" />
        </div>
        <div class="break-popup-body">
          <span class="break-popup-label" style="color:var(--red)">Posture Warning</span>
          <p class="break-popup-title" id="posture-popup-title">Bad posture detected!</p>
          <p id="posture-popup-body">You have been sitting poorly for most of the last 5 minutes.</p>
          <div class="break-popup-countdown" id="posture-popup-score" style="color:var(--red)"></div>
          <button class="btn btn-secondary break-popup-dismiss" onclick="_dismissPostureOverlay()">Got it, fixing now</button>
        </div>
      </div>
    </div>

    <!-- Proximity popup overlay -->
    <div class="break-overlay" id="prox-overlay" onclick="_proxOverlayClick(event)">
      <div class="break-popup" id="prox-popup">
        <div class="break-popup-mascot" style="background:linear-gradient(180deg,#fff0f0,#ffd0d0)">
          <img src="/assets/haru_angry.gif" alt="HARU" />
        </div>
        <div class="break-popup-body">
          <span class="break-popup-label" style="color:var(--red)">Too Close!</span>
          <p class="break-popup-title" id="prox-popup-title">You are too close to the screen!</p>
          <p id="prox-popup-body">Move back to a comfortable distance. Your eyes need space.</p>
          <button class="btn btn-secondary break-popup-dismiss" onclick="_dismissProxOverlay()">Got it</button>
        </div>
      </div>
    </div>

    <!-- Break popup overlay -->
    <div class="break-overlay" id="break-overlay" onclick="_overlayClick(event)">
      <div class="break-popup" id="break-popup">
        <div class="break-popup-mascot">
          <img src="/assets/haru_idle.gif" alt="HARU" />
        </div>
        <div class="break-popup-body">
          <span class="break-popup-label">Break time!</span>
          <p class="break-popup-title" id="popup-title">Time to rest your eyes!</p>
          <p id="popup-body">Look at something 20 feet away.</p>
          <div class="break-popup-countdown" id="popup-countdown">0:20</div>
          <button class="btn btn-secondary break-popup-dismiss" onclick="_dismissOverlay()">Dismiss</button>
        </div>
      </div>
    </div>

    <div style="text-align:right">
      <a href="/log" class="btn btn-secondary" style="display:inline-block;text-decoration:none;font-family:ui-monospace,Menlo,monospace;font-size:0.74rem;text-transform:uppercase;padding:8px 16px;border:2px solid var(--ink);color:var(--ink);">Recent Log &rarr;</a>
    </div>
  </main>

  <script>
    const fmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    const state = { readings: [], anomalies: [], blinks: [], eegStats: null, eegRaw: null, daily: null };

    // ---- Daily Log -------------------------------------------------------
    function _todayIso(){ return new Date().toISOString().slice(0,10); }
    let _dailyDate = _todayIso();
    function _setDailyDate(iso){
      _dailyDate = iso;
      const el = document.getElementById("daily-date");
      if(el) el.value = iso;
      const badge = document.getElementById("daily-badge");
      if(badge) badge.textContent = (iso === _todayIso()) ? "today" : iso;
      fetchDailySummary();
    }
    function _dailyShift(deltaDays){
      const d = new Date(_dailyDate + "T00:00:00Z");
      d.setUTCDate(d.getUTCDate() + deltaDays);
      _setDailyDate(d.toISOString().slice(0,10));
    }
    async function fetchDailySummary(){
      try{
        const r = await fetch("/api/summary?date=" + encodeURIComponent(_dailyDate));
        state.daily = await r.json();
        renderDailyLog();
      } catch(e){}
    }
    function _fmtSecondsAsMinHr(seconds){
      if(!seconds) return "0 min";
      const m = Math.round(seconds / 60);
      if(m < 60) return `${m} min`;
      return `${Math.floor(m/60)}h ${m%60}m`;
    }
    function renderDailyLog(){
      const d = state.daily; if(!d) return;
      // All four KPIs are counts. Empty days display "0" -- never "—" or NaN.
      const setKpi = (id, count, cls, tip) => {
        const el = document.getElementById(id);
        if(!el) return;
        el.parentElement.className = "daily-kpi " + (cls || "");
        el.parentElement.title = tip || "";
        el.textContent = (count == null) ? "0" : Number(count).toLocaleString();
      };
      const b = d.blinks    || {};
      const e = d.eeg       || {};
      const a = d.anomalies || {};
      const sev = a.by_severity || {};

      // 1. Total blinks (sum of bpm over the day)
      setKpi("kpi-blinks", b.total_blinks, b.total_blinks > 0 ? "good" : "",
             b.avg != null ? `avg ${b.avg}/min · range ${b.min}-${b.max}` : "no blinks recorded");

      // 2. Healthy minutes (windows in 8-25 band)
      setKpi("kpi-healthy", b.healthy_min, b.healthy_min > 0 ? "good" : "",
             `${b.windows_total||0} min recorded · low ${b.low_min||0} · high ${b.high_min||0}`);

      // 3. EEG capture minutes (chunks × 2 s -> minutes)
      const eegMin = Math.round((e.seconds_captured || 0) / 60);
      setKpi("kpi-eeg-min", eegMin, eegMin > 0 ? "good" : "",
             `${(e.chunks||0).toLocaleString()} chunks · ${e.mb||0} MB`);

      // 4. Anomalies (total count, colour-coded by worst severity)
      const anomCls = sev.critical ? "bad" : sev.warning ? "warn" : (a.total > 0 ? "" : "good");
      setKpi("kpi-anom", a.total, anomCls,
             `${sev.critical||0} critical · ${sev.warning||0} warning · ${sev.info||0} info`);
    }

    // wire date picker + initialise today
    document.addEventListener("DOMContentLoaded", () => {
      const dateEl = document.getElementById("daily-date");
      if(dateEl){
        dateEl.value = _dailyDate;
        dateEl.addEventListener("change", e => _setDailyDate(e.target.value));
      }
    });

    function value(v) { return v === null || v === undefined ? "--" : `${Number(v).toFixed(Number.isInteger(Number(v)) ? 0 : 1)}`; }

    function get(r, key) {
      if (r[key] !== undefined && r[key] !== null) return r[key];
      if (r.raw && r.raw[key] !== undefined && r.raw[key] !== null) return r.raw[key];
      return null;
    }

    // ---- Mascot override (timer takes over speech) ----
    let _mascotOverride = null;

    const _breakLines = [
      { title: "Time to rest your eyes!", body: "Look at something 20 feet away. Just 20 seconds — I will wait." },
      { title: "Hey! Eyes up.", body: "Pick a spot far away and stare at it. Your eyes deserve this break." },
      { title: "Break time arrived.", body: "Stand up, stretch, and gaze into the distance for a moment." },
      { title: "20 seconds, that is all.", body: "Look out a window or across the room. Let your eyes relax." },
      { title: "Focus break!", body: "Step away from the screen. I will keep watching the board for you." },
    ];
    const _workLines = [
      { title: "Welcome back!", body: "Eyes refreshed. I will remind you again in a little while." },
      { title: "Back to focus.", body: "Good break. The board is all clear — let us get back to it." },
      { title: "Ready when you are.", body: "Your next break is already counting down. Focus!" },
    ];

    const _LS = {
      too_dark:   { icon: "🌑", label: "Too Dark",   color: "#5b665d" },
      dim:        { icon: "🌤", label: "Dim",        color: "#5b665d" },
      good:       { icon: "☀️",  label: "Good",       color: "#1d6b4f" },
      bright:     { icon: "✨",  label: "Bright",     color: "#ad6200" },
      glare_risk: { icon: "⚠️",  label: "Glare Risk", color: "#a83232" },
    };
    const _PROX = [
      { max: 15,  icon: "🚨", label: "Too Close",  color: "#a83232", key: "too_close" },
      { max: 30,  icon: "😟", label: "Close",      color: "#ad6200", key: "close"     },
      { max: 80,  icon: "😐", label: "Near",       color: "#ad6200", key: "near"      },
      { max: 255, icon: "😊", label: "Normal",     color: "#1d6b4f", key: "normal"    },
    ];
    const _CLOSE_THRESHOLD = 30;
    const _CLOSE_REACT_MS  = 20000;
    let _proxCloseStart = null;
    let _proxReacted    = false;
    let _lightGlareActive = false;
    const _tooCloseLines = [
      { title: "Hey! You're too close!", body: "Step back from the screen. Your eyes need at least arm's length distance." },
      { title: "Back up a little!", body: "You've been too close for a while. Give your eyes some breathing room." },
      { title: "Screen distance warning!", body: "Move back — staying this close strains your eyes over time." },
    ];
    const _glareLines = [
      { title: "Glare risk detected.", body: "The light sensor is seeing harsh brightness. Reduce glare or change the screen angle." },
      { title: "Too much glare.", body: "Bright light can strain your eyes. Move the light source or dim the display." },
      { title: "Lighting check.", body: "This looks like glare risk. Soften the light before continuing." },
    ];

    function updateLuxBadge(ls) {
      const icon  = document.getElementById("lux-icon");
      const label = document.getElementById("lux-status-label");
      if (!ls || ls === "") { icon.textContent = "—"; label.textContent = "no data"; return; }
      const cfg = _LS[ls];
      if (!cfg) return;
      icon.textContent  = cfg.icon;
      label.textContent = cfg.label;
      icon.style.filter = ls === "glare_risk" ? "drop-shadow(0 0 4px #a83232)" : "";
      if (ls === "glare_risk") {
        if (!_lightGlareActive && (!_mascotOverride || _mascotOverride._source === "glare")) {
          _lightGlareActive = true;
          _haruGlareRisk();
        }
      } else {
        _lightGlareActive = false;
        if (_mascotOverride && _mascotOverride._source === "glare") {
          _mascotOverride = null;
          _setHaruMood("idle");
        } else if (!_mascotOverride) {
          _setHaruMood("idle");
        }
      }
    }

    function updateProxBadge(pr) {
      const icon  = document.getElementById("prox-icon");
      const label = document.getElementById("prox-status-label");
      if (pr === null || pr === undefined) { icon.textContent = "—"; label.textContent = "no data"; return; }
      const cfg = _PROX.find(p => pr <= p.max) || _PROX[_PROX.length - 1];
      icon.textContent  = cfg.icon;
      label.textContent = cfg.label;
      icon.style.filter = cfg.key === "too_close" ? "drop-shadow(0 0 4px #a83232)" : "";

      const isClose = pr <= _CLOSE_THRESHOLD;
      if (isClose) {
        if (_proxCloseStart === null) _proxCloseStart = Date.now();
        const elapsed = Date.now() - _proxCloseStart;
        if (elapsed >= _CLOSE_REACT_MS && !_proxReacted && !_mascotOverride) {
          _proxReacted = true;
          _proxTooClose();
        }
      } else {
        _proxCloseStart = null;
        if (_proxReacted) {
          _proxReacted = false;
          _dismissProxOverlay();
          if (_mascotOverride && _mascotOverride._source === "prox") {
            _mascotOverride = null;
            _setHaruMood("idle");
          }
        }
      }
    }

    function _proxTooClose() {
      const line = _tooCloseLines[Math.floor(Math.random() * _tooCloseLines.length)];
      _mascotOverride = { ...line, mode: "prox", _source: "prox" };
      _setHaruMood("angry");
      _renderMascotOverride();
      document.getElementById("prox-popup-title").textContent = line.title;
      document.getElementById("prox-popup-body").textContent  = line.body;
      document.getElementById("prox-overlay").classList.add("show");
    }

    function _haruGlareRisk() {
      const line = _glareLines[Math.floor(Math.random() * _glareLines.length)];
      _mascotOverride = { ...line, mode: "glare", _source: "glare" };
      _setHaruMood("angry");
      _renderMascotOverride();
    }

    function _dismissProxOverlay() {
      document.getElementById("prox-overlay").classList.remove("show");
    }

    function _proxOverlayClick(e) {
      if (e.target === document.getElementById("prox-overlay")) _dismissProxOverlay();
    }

    function _setHaruMood(mood) {
      const img = document.getElementById("haru-img");
      if (!img) return;
      const src = mood === "angry" ? "/assets/haru_angry.gif"
                : mood === "happy" ? "/assets/haru_happy.gif"
                : "/assets/haru_idle.gif";
      if (!img.src.endsWith(src)) img.src = src;
    }

    function _haruBreak() {
      const line = _breakLines[Math.floor(Math.random() * _breakLines.length)];
      _mascotOverride = { ...line, mode: "break", _source: "timer" };
      // show popup
      document.getElementById("popup-title").textContent = line.title;
      document.getElementById("popup-body").textContent = line.body;
      document.getElementById("break-overlay").classList.add("show");
      _setHaruMood("angry");
      document.getElementById("mascot-panel").classList.add("mascot-panel--break");
      document.getElementById("mascotSpeech").classList.add("speech--break");
      _renderMascotOverride();
    }

    function _haruWork() {
      const line = _workLines[Math.floor(Math.random() * _workLines.length)];
      _mascotOverride = { ...line, mode: "work", _source: "timer" };
      _setHaruMood("idle");
      _dismissOverlay();
      document.getElementById("mascot-panel").classList.remove("mascot-panel--break");
      document.getElementById("mascotSpeech").classList.remove("speech--break");
      _renderMascotOverride();
      setTimeout(() => {
        if (_mascotOverride && _mascotOverride._source === "timer") {
          _mascotOverride = null;
        }
      }, 12000);
    }

    // ---- EEG blink feedback ----
    // Healthy band 8-25 bpm. Rest-baseline literature puts spontaneous
    // blink rate at ~15-20/min, but screen-focused users typically drop
    // to 8-12/min during deep focus (Bentivoglio et al. 1997). <8 sustained
    // is a dry-eye / strain risk; >25 sustained correlates with fatigue,
    // cognitive overload, or arousal.
    const _BLINK_HEALTHY_LO = 8;
    const _BLINK_HEALTHY_HI = 25;
    const _BLINK_FEEDBACK_MS = 10000; // how long Haru keeps blink feedback
    const _complimentLines = [
      { title: "Nice blinking!",        body: "Tear film is staying fresh. Eyes are well-lubricated." },
      { title: "Steady rhythm.",        body: "Healthy pace for the kind of work you're doing." },
      { title: "Eyes are comfy.",       body: "You're in the strain-free zone." },
      { title: "Great pace.",           body: "Not staring, not over-blinking. Right in the pocket." },
      { title: "Sustainable focus.",    body: "This is the rate that keeps eyes happy through a long session." },
    ];
    const _blinkLowLines = [
      { title: "Blink rate is low.", body: "You may be staring. Blink slowly a few times to refresh your eyes." },
      { title: "Eyes need moisture.", body: "Your blink pace dropped below the healthy range. Take a short eye reset." },
    ];
    const _blinkHighLines = [
      { title: "Blinking too fast.", body: "Your blink pace is high. This can happen with fatigue or irritation." },
      { title: "Blink rhythm changed.", body: "Your blink rate is outside the comfortable range for screen work." },
    ];

    function _haruBlinkFeedback(bpm, isHealthy) {
      if (_mascotOverride && _mascotOverride.mode !== "blink") return;
      const lines = isHealthy ? _complimentLines
                  : bpm < _BLINK_HEALTHY_LO ? _blinkLowLines
                  : _blinkHighLines;
      const line = lines[Math.floor(Math.random() * lines.length)];
      _mascotOverride = {
        title: line.title,
        body: line.body + ` (${bpm}/min)`,
        mode: "blink",
        _source: "blink",
      };
      _setHaruMood(isHealthy ? "happy" : "angry");
      document.getElementById("mascot-panel").classList.toggle("mascot-panel--happy", isHealthy);
      document.getElementById("mascotSpeech").classList.toggle("speech--happy", isHealthy);
      _renderMascotOverride();
      setTimeout(() => {
        if (_mascotOverride && _mascotOverride.mode === "blink") {
          _mascotOverride = null;
          _setHaruMood("idle");
          document.getElementById("mascot-panel").classList.remove("mascot-panel--happy");
          document.getElementById("mascotSpeech").classList.remove("speech--happy");
        }
      }, _BLINK_FEEDBACK_MS);
    }

    // remember the newest blink-window ts we've seen so a fresh window can fire ONCE
    let _lastSeenBlinkTs = 0;

    function _dismissOverlay() {
      document.getElementById("break-overlay").classList.remove("show");
    }

    function _overlayClick(e) {
      if (e.target === document.getElementById("break-overlay")) _dismissOverlay();
    }

    function _renderMascotOverride() {
      if (!_mascotOverride) return;
      const { title, body, mode } = _mascotOverride;
      const label = mode === "break"  ? "Break time!"
                  : mode === "prox"   ? "Too close!"
                  : mode === "glare"  ? "Glare risk!"
                  : mode === "blink"  ? "Blink feedback"
                  : mode === "posture" ? "Posture warning"
                  : "Focus mode";
      document.getElementById("mascotSpeech").innerHTML =
        '<span class="speech-label">' + label + "</span>" +
        "<strong>" + title + "</strong>" +
        "<p>" + body + "</p>";
    }

    // ---- Mascot ----
    function mascotLine(event, latest) {
      if (!event) {
        if (!latest) return { title: "Waiting for the board.", body: "I will speak up when the first live packet arrives." };
        return { title: "Everything looks steady.", body: "I am watching motion, light, and proximity for anything unusual." };
      }
      const lines = {
        motion: {
          critical: ["Big shake detected!", "The gyro jumped hard. Check whether the board was bumped or moved quickly."],
          warning: ["I felt that spin.", "The board rotated faster than usual."],
        },
        acceleration: { warning: ["The posture changed.", "Acceleration moved away from a steady 1 g resting position."] },
        proximity: {
          critical: ["Something is very close!", "The proximity sensor sees a near-contact. Check for obstruction."],
          warning: ["Something moved nearby.", "The proximity sensor sees something close to the board."],
        },
        light: {
          warning: ["It is dim here.", "Ambient light dropped low."],
          info: ["Bright light detected.", "The light sensor is seeing a strong source."],
        },
      };
      const ml = lines[event.metric] || {};
      const fallback = [event.message, event.feedback];
      const picked = ml[event.severity] || ml.info || fallback;
      return { title: picked[0], body: picked[1] };
    }

    function renderMascot(latest, anomalies) {
      if (_mascotOverride) { _renderMascotOverride(); return; }
      _setHaruMood("idle");
    }

    // ---- EEG placeholders ----
    function drawEEGPlaceholder(id) {
      const canvas = document.getElementById(id);
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#f7f4ec";
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = "#ccc6bb";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 5]);
      ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#b0a898";
      ctx.font = "12px ui-monospace, Menlo, monospace";
      ctx.fillText("awaiting EEG sensor", 12, h / 2 - 9);
    }

    // ---- Sensor charts ----
    function drawSeries(canvas, series, readings) {
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#fffaf0"; ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = "#d9d1c3"; ctx.lineWidth = 1;
      for (let i = 1; i < 4; i++) {
        const y = (h / 4) * i;
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      }
      if (!readings.length) {
        ctx.fillStyle = "#5b665d"; ctx.font = "13px Georgia";
        ctx.fillText("Waiting for data", 12, h / 2); return;
      }
      const pad = { l: 6, r: 6, t: 8, b: 24 };
      const xFor = (i) => pad.l + (i / Math.max(1, readings.length - 1)) * (w - pad.l - pad.r);
      for (const s of series) {
        ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath();
        let started = false;
        readings.forEach((r, i) => {
          const raw = get(r, s.key);
          if (raw === null || raw === undefined) return;
          const clamped = Math.max(s.min, Math.min(s.max, Number(raw)));
          const y = pad.t + (1 - ((clamped - s.min) / (s.max - s.min))) * (h - pad.t - pad.b);
          const x = xFor(i);
          if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
      ctx.font = "11px ui-monospace, Menlo, monospace";
      let lx = 8;
      for (const s of series) {
        ctx.fillStyle = s.color;
        ctx.fillRect(lx, h - 14, 12, 3);
        ctx.fillText(s.label, lx + 16, h - 6);
        lx += 70;
      }
    }

    function drawAllCharts() {
      drawSeries(document.getElementById("chart-accel"), [
        { key: "ax", color: "#1d6b4f", label: "ax", min: -2, max: 2 },
        { key: "ay", color: "#22577a", label: "ay", min: -2, max: 2 },
        { key: "az", color: "#ad6200", label: "az", min: -2, max: 2 },
      ], state.readings);
      drawSeries(document.getElementById("chart-gyro"), [
        { key: "gx", color: "#1d6b4f", label: "gx", min: -200, max: 200 },
        { key: "gy", color: "#22577a", label: "gy", min: -200, max: 200 },
        { key: "gz", color: "#ad6200", label: "gz", min: -200, max: 200 },
      ], state.readings);
      drawSeries(document.getElementById("chart-prox"), [
        { key: "pr", color: "#1d6b4f", label: "proximity", min: 0, max: 255 },
      ], state.readings);
      drawSeries(document.getElementById("chart-light"), [
        { key: "lc", color: "#22577a", label: "lc", min: 0, max: 255 },
        { key: "ex", color: "#ad6200", label: "lux", min: 0, max: 500 },
      ], state.readings);
      drawSeries(document.getElementById("chart-color"), [
        { key: "r", color: "#a83232", label: "R", min: 0, max: 255 },
        { key: "g", color: "#1d6b4f", label: "G", min: 0, max: 255 },
        { key: "b", color: "#22577a", label: "B", min: 0, max: 255 },
      ], state.readings);
      ["eeg-raw","eeg-gamma","eeg-beta","eeg-alpha","eeg-theta","eeg-delta"].forEach(drawEEGPlaceholder);
    }

    // ---- Render ----
    function render() {
      const latest = state.readings[state.readings.length - 1];
      document.getElementById("status").textContent = latest
        ? `Last packet ${fmt.format(new Date(latest.captured_at))}`
        : "Waiting for readings";
      const ls = latest ? (latest.ls || (latest.raw && latest.raw.ls) || "") : "";
      const pr = latest ? latest.prox : null;
      updateLuxBadge(ls);
      updateProxBadge(pr);
      _collectPostureReading(state.readings);
      renderMascot(latest, state.anomalies);
      const feedback = document.getElementById("feedback");
      feedback.innerHTML = "";
      if (!state.anomalies.length) {
        feedback.innerHTML = '<div class="empty">No anomalies logged yet.</div>';
      } else {
        state.anomalies.slice(0, 15).forEach((ev) => {
          const div = document.createElement("div");
          div.className = `event ${ev.severity}`;
          div.innerHTML = `<strong>${ev.metric}: ${ev.message}</strong><p>${ev.feedback}</p><p>${fmt.format(new Date(ev.captured_at))}</p>`;
          feedback.appendChild(div);
        });
      }
      drawAllCharts();
    }

    async function refresh() {
      try {
        // Always fetch HARU sensor data; EEG endpoints are gated by _eegPaused
        const tasks = [
          fetch("/api/readings?limit=120").then(r => r.json()),
          fetch("/api/anomalies?limit=50").then(r => r.json()),
        ];
        if(!_eegPaused){
          tasks.push(
            fetch("/api/blinks?limit=30").then(r => r.json()).catch(() => []),
            fetch("/api/eeg-stream/stats").then(r => r.json()).catch(() => null),
            fetch("/api/eeg-stream?limit=1&decode=1").then(r => r.json()).catch(() => []),
          );
        }
        const results = await Promise.all(tasks);
        const [readings, anomalies] = results;
        state.readings = readings.reverse();
        state.anomalies = anomalies;
        if(!_eegPaused){
          const [, , blinks, eegStats, eegRaw] = results;
          state.blinks   = blinks || [];
          state.eegStats = eegStats;
          state.eegRaw   = (eegRaw && eegRaw.length) ? eegRaw[0] : null;
        }
        render();
        if(!_eegPaused){ renderEegPanel(); renderRawEeg(); }
        _syncEegStatusUi();
        fetchDailySummary();   // refresh the day card too (cheap aggregates)
      } catch (error) {
        document.getElementById("status").textContent = `Error: ${error.message}`;
      }
    }

    // pause flag for EEG-related polling -- HARU NANO readings keep flowing
    let _eegPaused = false;
    function _toggleEegPause(){
      _eegPaused = !_eegPaused;
      const btn = document.getElementById("eeg-pause-btn");
      if(_eegPaused){
        btn.textContent = "▶ Resume";
        btn.style.borderColor = "var(--amber)";
        btn.style.color = "var(--amber)";
      } else {
        btn.textContent = "⏸ Pause";
        btn.style.borderColor = "var(--green)";
        btn.style.color = "var(--green)";
      }
      _syncEegStatusUi();
    }

    // Sync top conn-bar status from the polled stream stats.
    function _syncEegStatusUi(){
      const dot    = document.getElementById("eeg-conn-dot");
      const status = document.getElementById("eeg-conn-status");
      if(!dot || !status) return;
      if(_eegPaused){
        const s = state.eegStats;
        status.textContent = s && s.chunks > 0
          ? `paused · ${s.chunks} chunks (frozen)` : "paused";
        dot.style.background = "#ad6200";
        return;
      }
      const s = state.eegStats;
      if(s && s.chunks > 0){
        const age = s.last_ts ? Math.round((Date.now() - s.last_ts) / 1000) : null;
        status.textContent = age !== null && age < 10
          ? `streaming · ${s.chunks} chunks`
          : `stale · ${s.chunks} chunks (${age}s ago)`;
        dot.style.background = (age !== null && age < 10) ? "#1d6b4f" : "#ad6200";
      } else {
        status.textContent = "awaiting stream";
        dot.style.background = "#9aa6b2";
      }
    }

    // ---- Six-band waveform display (Raw + Γ β α θ δ via RBJ biquads) ----
    // Ported from eeg/webserial.html: each band gets a one-biquad bandpass
    // tuned to its (lo, hi) range (geometric-mean f0, Q = f0/(hi-lo)), driven
    // sample-by-sample. State is persistent in BT mode (continuous live feed)
    // and reset per polled chunk in DB mode (each chunk is its own short take).
    const BAND_FS  = 512;          // assumed TGAM raw rate
    const BAND_BUF = 1024;         // ~2s window per band
    const BAND_DEFS = [
      { key:"raw",   color:"#1d6b4f", lo:null,  hi:null  },   // unfiltered
      { key:"gamma", color:"#a83232", lo:30,    hi:80    },
      { key:"beta",  color:"#7d4ea3", lo:13,    hi:30    },
      { key:"alpha", color:"#1d6b4f", lo:8,     hi:12    },
      { key:"theta", color:"#22577a", lo:4,     hi:7     },
      { key:"delta", color:"#0f5283", lo:0.5,   hi:3     },
    ];

    function _makeBandpass(Fs, lo, hi){
      // RBJ cookbook bandpass (constant-skirt), DF-II-transposed
      const f0=Math.sqrt(lo*hi);
      const Q =f0/Math.max(0.0001,(hi-lo));
      const w =2*Math.PI*f0/Fs, sw=Math.sin(w), cw=Math.cos(w);
      const alpha=sw/(2*Q);
      const a0=1+alpha;
      const b0=alpha/a0, b2=-alpha/a0;
      const a1=-2*cw/a0, a2=(1-alpha)/a0;
      let z1=0, z2=0;
      return function(x){
        const y = b0*x + z1;
        z1 = -a1*y + z2;            // b1 is 0
        z2 = b2*x - a2*y;
        return y;
      };
    }
    const _bandState = {};
    function _resetBands(){
      for(const def of BAND_DEFS){
        _bandState[def.key] = {
          buf: new Float32Array(BAND_BUF),
          idx: 0, count: 0,
          filter: (def.lo==null) ? null : _makeBandpass(BAND_FS, def.lo, def.hi),
        };
      }
    }
    _resetBands();

    function _feedSampleToBands(v){
      for(const def of BAND_DEFS){
        const s = _bandState[def.key];
        const out = s.filter ? s.filter(v) : v;
        s.buf[s.idx] = out;
        s.idx = (s.idx + 1) % BAND_BUF;
        if(s.count < BAND_BUF) s.count++;
      }
    }

    let _lastProcessedChunkId = -1;
    function _processDbChunkIfNew(chunk){
      // Called from refresh() when a polled chunk lands. Each polled chunk is
      // independent (we may be looking at archived data), so reset filters
      // and feed this chunk's samples fresh. ~50-100 sample biquad transient
      // settles inside the chunk; the trailing 900+ samples display cleanly.
      if(!chunk || chunk.id === _lastProcessedChunkId) return;
      _lastProcessedChunkId = chunk.id;
      _resetBands();
      for(const p of (chunk.packets || [])){
        const xs = _extractRawSamples(p.hex);
        for(let i=0;i<xs.length;i++) _feedSampleToBands(xs[i]);
      }
    }

    function _renderOneBand(canvasId, color, buf, count, idx){
      const canvas = document.getElementById(canvasId);
      if(!canvas) return;
      const ctx = canvas.getContext("2d");
      const W = canvas.width, H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      // zero line
      ctx.strokeStyle = "#d9d1c3"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(0, H/2); ctx.lineTo(W, H/2); ctx.stroke();
      if(count < 16){
        ctx.fillStyle = "#9aa6b2"; ctx.font = "10px ui-monospace,Menlo,monospace";
        ctx.fillText("waiting for samples…", 8, H/2 - 4);
        return;
      }
      // unroll the ring chronologically (oldest -> newest)
      // earliest sample is at (idx - count + BAND_BUF) % BAND_BUF
      const start = (idx - count + BAND_BUF) % BAND_BUF;
      let absMax = 1;
      for(let k=0;k<count;k++){
        const v = buf[(start + k) % BAND_BUF];
        const a = Math.abs(v); if(a > absMax) absMax = a;
      }
      ctx.strokeStyle = color; ctx.lineWidth = 1.1;
      ctx.beginPath();
      const step = W / Math.max(1, count - 1);
      const yScale = (H/2 - 4) / absMax;
      for(let k=0;k<count;k++){
        const v = buf[(start + k) % BAND_BUF];
        const x = k * step;
        const y = H/2 - v * yScale;
        if(k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    function renderBands(){
      for(const def of BAND_DEFS){
        const s = _bandState[def.key];
        _renderOneBand("band-canvas-" + def.key, def.color, s.buf, s.count, s.idx);
      }
    }

    // entry point called from refresh() each tick
    function renderRawEeg(){
      _processDbChunkIfNew(state.eegRaw);
      renderBands();
    }
    function _extractRawSamples(hex) {
      // walk ThinkGear payload: codes >=0x80 carry [vlen][data], code 0x80 v=2 -> int16 BE
      const out = [];
      if (!hex || hex.length < 2) return out;
      const bytes = new Uint8Array(hex.length / 2);
      for (let i = 0, j = 0; i < hex.length; i += 2, j++) {
        bytes[j] = parseInt(hex.substr(i, 2), 16);
      }
      let i = 0, n = bytes.length;
      while (i < n) {
        const code = bytes[i++];
        if (code >= 0x80) {
          if (i >= n) break;
          const vlen = bytes[i++];
          if (i + vlen > n) break;
          if (code === 0x80 && vlen === 2) {
            let v = (bytes[i] << 8) | bytes[i + 1];
            if (v >= 32768) v -= 65536;
            out.push(v);
          }
          i += vlen;
        } else {
          i++;   // 1-byte value follows
        }
      }
      return out;
    }

    function renderEegPanel() {
      const blinks = state.blinks || [];
      const stats  = state.eegStats || null;
      const bpmEl    = document.getElementById("blink-bpm");
      const tagEl    = document.getElementById("blink-bpm-tag");
      const avgEl    = document.getElementById("blink-bpm-avg");
      const flightEl = document.getElementById("blink-in-flight");
      // (eeg-badge + eeg-stats removed; pause button + top conn-bar carry that)

      // newest entry is last in the array (the server returns newest-last)
      const last = blinks.length ? blinks[blinks.length - 1] : null;
      if (last) {
        bpmEl.textContent = String(last.bpm);
        const ageMs = Date.now() - last.ts;
        const ageMin = ageMs / 60000;
        tagEl.textContent = ageMin < 1 ? "just now"
          : ageMin < 60 ? `${ageMin.toFixed(0)} min ago`
          : `${(ageMin/60).toFixed(1)} h ago`;
        const avg = blinks.reduce((s, r) => s + r.bpm, 0) / blinks.length;
        avgEl.textContent = avg.toFixed(1);
        // colour the headline number by health zone
        bpmEl.style.color = (last.bpm >= _BLINK_HEALTHY_LO && last.bpm <= _BLINK_HEALTHY_HI)
                          ? "#1d6b4f"       // green: healthy
                          : last.bpm < _BLINK_HEALTHY_LO ? "#22577a"  // blue: low (strain)
                                                        : "#ad6200"; // amber: high (fatigue)
        // Brand-new blink window -> Haru speaks once for good or bad blink rates.
        if (last.ts > _lastSeenBlinkTs) {
          const healthy = last.bpm >= _BLINK_HEALTHY_LO && last.bpm <= _BLINK_HEALTHY_HI;
          _haruBlinkFeedback(last.bpm, healthy);
          _lastSeenBlinkTs = last.ts;
        }
      } else {
        bpmEl.textContent = "—"; tagEl.textContent = "no data yet"; avgEl.textContent = "—";
      }

      if (stats) {
        flightEl.textContent = String(stats.in_flight_blinks || 0);
      }

      // sparkline of last N bpm values
      const canvas = document.getElementById("blink-history");
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const W = canvas.width, H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      if (!blinks.length) {
        ctx.fillStyle = "#5b6675"; ctx.font = "12px ui-monospace,Menlo,monospace";
        ctx.fillText("no committed windows yet", 10, H/2);
        return;
      }
      const maxBpm = Math.max(20, ...blinks.map(r => r.bpm));
      const bw = W / blinks.length;
      blinks.forEach((r, i) => {
        const h = (r.bpm / maxBpm) * (H - 22);
        ctx.fillStyle = r.bpm > 25 ? "#f0a957"
                      : r.bpm < 8  ? "#79c0ff"
                      : "#7df0c2";
        ctx.fillRect(i*bw + 2, H - h - 18, Math.max(2, bw - 3), h);
        if (i === blinks.length - 1) {
          ctx.fillStyle = "#cfd6df"; ctx.font = "11px ui-monospace,Menlo,monospace";
          ctx.fillText(`${r.bpm}`, i*bw, H - h - 22);
        }
      });
      // baseline label
      ctx.fillStyle = "#5b6675"; ctx.font = "10px ui-monospace,Menlo,monospace";
      ctx.fillText(`${blinks.length} windows · max ${maxBpm}/min`, 6, H - 4);
    }

    // ---- 20-20-20 Timer ----
    let _timerInterval = null;
    let _timerState = "idle"; // idle | working | break
    let _timerRemaining = 0;
    let _timerTotal = 0;

    function timerStart() {
      if (_timerState !== "idle") return;
      if ("Notification" in window && Notification.permission === "default") {
        Notification.requestPermission();
      }
      const workMin = Math.max(1, parseInt(document.getElementById("work-min").value) || 20);
      _timerTotal = workMin * 60;
      _timerRemaining = _timerTotal;
      _timerState = "working";
      _setTimerInputs(true);
      document.getElementById("btn-timer-start").disabled = true;
      document.getElementById("btn-timer-stop").disabled = false;
      _timerTick();
      _timerInterval = setInterval(_timerTick, 1000);
    }

    function timerStop() {
      clearInterval(_timerInterval);
      _timerInterval = null;
      _timerState = "idle";
      _setTimerInputs(false);
      document.getElementById("btn-timer-start").disabled = false;
      document.getElementById("btn-timer-stop").disabled = true;
      _updateTimerUI();
    }

    function _timerTick() {
      _timerRemaining = Math.max(0, _timerRemaining - 1);
      if (_timerRemaining === 0) {
        if (_timerState === "working") {
          const breakSec = Math.max(5, parseInt(document.getElementById("break-sec").value) || 20);
          _timerTotal = breakSec;
          _timerRemaining = breakSec;
          _timerState = "break";
          _haruBreak();
          _notify("Break time!", "Look at something 20 ft away for " + breakSec + " seconds.");
        } else {
          const workMin = Math.max(1, parseInt(document.getElementById("work-min").value) || 20);
          _timerTotal = workMin * 60;
          _timerRemaining = _timerTotal;
          _timerState = "working";
          _haruWork();
          _notify("Back to work", "Break over — resume focus.");
        }
      }
      _updateTimerUI();
    }

    function _updateTimerUI() {
      const pill = document.getElementById("timer-pill");
      const label = document.getElementById("timer-label");
      const clock = document.getElementById("timer-clock");
      const fill = document.getElementById("timer-fill");
      const section = document.getElementById("timer-section");
      if (_timerState === "idle") {
        pill.textContent = "Idle"; pill.className = "timer-badge-pill";
        label.textContent = "Press Start to begin";
        clock.textContent = "--:--";
        fill.style.width = "0%"; fill.className = "timer-fill";
        section.className = "timer-section"; return;
      }
      const elapsed = _timerTotal - _timerRemaining;
      fill.style.width = Math.min(100, (elapsed / _timerTotal) * 100) + "%";
      const m = Math.floor(_timerRemaining / 60);
      const s = _timerRemaining % 60;
      const timeStr = String(m).padStart(2,"0") + ":" + String(s).padStart(2,"0");
      clock.textContent = timeStr;
      const cd = document.getElementById("popup-countdown");
      if (cd && _timerState === "break") cd.textContent = timeStr;
      if (_timerState === "working") {
        pill.textContent = "Working"; pill.className = "timer-badge-pill timer-badge-pill--working";
        label.textContent = "Focus — break in";
        fill.className = "timer-fill";
        section.className = "timer-section";
      } else {
        pill.textContent = "BREAK"; pill.className = "timer-badge-pill timer-badge-pill--break";
        label.textContent = "Look 20 ft away";
        fill.className = "timer-fill timer-fill--break";
        section.className = "timer-section timer-section--break";
      }
    }

    function _setTimerInputs(disabled) {
      document.getElementById("work-min").disabled = disabled;
      document.getElementById("break-sec").disabled = disabled;
    }

    function _notify(title, body) {
      if ("Notification" in window && Notification.permission === "granted") {
        new Notification(title, { body, icon: "/assets/mascot.gif" });
      }
    }

    // ---- LDA + KNN Posture Classifier ----
    const KNN_LDA_COEF      = [-1.87325666,-2.38811649,-0.65759473,-0.61546266,5.75593988,1.12327367,-0.51008454,0.28538077,0.95927989,-1.24977159,0.97460629,-1.33514541];
    const KNN_LDA_INTERCEPT = -0.0;
    const KNN_FEAT_MEANS    = [0.602809,1.369246,1.125097,-0.033189,0.296069,-0.429483,4.218806,6.152959,3.669693,0.056957,0.044635,0.06409];
    const KNN_FEAT_STDS     = [0.699962,0.818578,0.830528,0.209685,0.775085,0.30663,4.812647,8.231955,3.684808,0.071025,0.054609,0.059114];
    const KNN_K             = 3;
    const KNN_TRAINING      = [{"label":"good","score":-0.40871917},{"label":"good","score":-1.02897912},{"label":"good","score":0.51410716},{"label":"good","score":-0.59018523},{"label":"good","score":0.64546205},{"label":"good","score":0.54689648},{"label":"good","score":0.75644353},{"label":"good","score":0.81402046},{"label":"good","score":0.3940511},{"label":"good","score":0.57986996},{"label":"good","score":-0.07275831},{"label":"good","score":2.93714717},{"label":"good","score":1.31117591},{"label":"good","score":0.20482117},{"label":"good","score":0.85162164},{"label":"good","score":1.06329049},{"label":"good","score":-0.08992023},{"label":"good","score":0.21161314},{"label":"bad","score":-1.28419205},{"label":"bad","score":-0.65543245},{"label":"bad","score":-0.50208678},{"label":"bad","score":-0.31729667},{"label":"bad","score":0.07447916},{"label":"bad","score":0.04213719},{"label":"bad","score":0.92232913},{"label":"bad","score":0.05484811},{"label":"bad","score":-0.14847595},{"label":"bad","score":-1.26785255},{"label":"bad","score":-0.47566548},{"label":"bad","score":-0.70455243},{"label":"bad","score":-2.22143615},{"label":"bad","score":-1.39432454},{"label":"bad","score":-0.1219239},{"label":"bad","score":-0.43242394},{"label":"bad","score":-0.96426462},{"label":"bad","score":-0.09227485},{"label":"bad","score":-1.51986825},{"label":"bad","score":-2.51413427},{"label":"bad","score":-3.79683272},{"label":"bad","score":1.39755733},{"label":"bad","score":-1.52457797},{"label":"bad","score":-2.43427531},{"label":"bad","score":-1.98654466},{"label":"bad","score":-2.08980184},{"label":"bad","score":-2.84717977},{"label":"bad","score":0.67673866},{"label":"bad","score":0.06576603},{"label":"bad","score":0.02549819},{"label":"bad","score":-0.98622853},{"label":"bad","score":-0.77508776},{"label":"bad","score":-2.41624209},{"label":"bad","score":-1.52407454},{"label":"bad","score":-2.202385},{"label":"bad","score":-2.81846778},{"label":"bad","score":-2.19434011},{"label":"bad","score":-0.73732723},{"label":"bad","score":0.38315392},{"label":"bad","score":-0.62086205},{"label":"bad","score":-1.35321825},{"label":"bad","score":-2.51438649},{"label":"bad","score":-0.56739082},{"label":"bad","score":1.87773284},{"label":"bad","score":-4.47886295},{"label":"bad","score":-0.69086457},{"label":"bad","score":0.05425489},{"label":"bad","score":-0.55498998},{"label":"bad","score":-0.97957581},{"label":"bad","score":1.21445665},{"label":"bad","score":-0.92517227},{"label":"bad","score":-0.62016899},{"label":"bad","score":-0.50436383},{"label":"bad","score":-0.65798838},{"label":"bad","score":0.88770149},{"label":"bad","score":0.05416389},{"label":"bad","score":-2.41648075},{"label":"bad","score":-0.47156314},{"label":"bad","score":-2.13466046},{"label":"bad","score":0.55441641},{"label":"bad","score":-1.90296335},{"label":"bad","score":-0.81336651},{"label":"bad","score":-0.1373714},{"label":"bad","score":-0.58282767},{"label":"bad","score":-0.20361508},{"label":"bad","score":-0.14288833},{"label":"bad","score":-0.53451406},{"label":"bad","score":0.07261417},{"label":"bad","score":-1.53059352},{"label":"good","score":1.06281367},{"label":"good","score":1.63091901},{"label":"good","score":1.17340167},{"label":"good","score":0.75358981},{"label":"good","score":1.14779299},{"label":"good","score":1.15267171},{"label":"good","score":1.14452364},{"label":"good","score":1.36258929},{"label":"good","score":0.13542914},{"label":"good","score":1.53648541},{"label":"good","score":1.01034847},{"label":"good","score":1.52696718},{"label":"good","score":-0.21461151},{"label":"good","score":0.1332688},{"label":"good","score":0.16529903},{"label":"good","score":1.24182657},{"label":"good","score":1.82641411},{"label":"good","score":0.76885278},{"label":"good","score":2.04599248},{"label":"good","score":2.38626681},{"label":"good","score":1.5030283},{"label":"good","score":0.75972973},{"label":"good","score":1.04471074},{"label":"good","score":0.68296042},{"label":"good","score":1.79234782},{"label":"good","score":1.73571104},{"label":"good","score":2.82637982},{"label":"good","score":0.31927766},{"label":"good","score":1.12387592},{"label":"good","score":0.23344528},{"label":"good","score":-0.1613732},{"label":"good","score":0.7231112},{"label":"good","score":-0.49490548},{"label":"good","score":-0.09719845},{"label":"good","score":1.05101859},{"label":"good","score":0.82541311},{"label":"good","score":1.58177155},{"label":"good","score":1.87191468},{"label":"good","score":1.64470245},{"label":"good","score":0.30271062},{"label":"good","score":0.59311139},{"label":"good","score":0.16505099},{"label":"good","score":0.46593378},{"label":"good","score":1.04563217},{"label":"good","score":0.81619101},{"label":"good","score":1.04212487},{"label":"good","score":1.18456367},{"label":"good","score":1.50981452},{"label":"good","score":0.87512368},{"label":"good","score":1.54753478},{"label":"good","score":0.78589886}];

    const POSTURE_WINDOW_MS    = 60000; // 1 minute per window
    const POSTURE_WINDOW_COUNT = 5;     // warn only after 5 consecutive bad minutes

    let _postureWindow      = [];
    let _postureWindowStart = null;
    let _postureResults     = [];

    const _badPostureLines = [
      { title: "Bad posture detected!", body: "You have been sitting poorly for most of the last 5 minutes. Sit up straight and relax your shoulders." },
      { title: "Straighten up!", body: "Your posture has been off. Check your chair height, back support, and screen distance." },
      { title: "Posture check!", body: "Looks like you have been slouching. Take a moment to adjust before continuing." },
    ];

    function _knnLdaPredict(features) {
      const z = features.map((v, i) => (v - KNN_FEAT_MEANS[i]) / KNN_FEAT_STDS[i]);
      let score = KNN_LDA_INTERCEPT;
      z.forEach((v, i) => { score += v * KNN_LDA_COEF[i]; });
      const ranked = KNN_TRAINING
        .map(s => ({ label: s.label, dist: Math.abs(score - s.score) }))
        .sort((a, b) => a.dist - b.dist)
        .slice(0, KNN_K);
      const votes = { good: 0, bad: 0 };
      ranked.forEach(s => votes[s.label]++);
      return votes.bad > votes.good ? "bad" : "good";
    }

    function _extractPostureFeatures(readings) {
      // Map live fields → classifier axes: gx=roll, gy=pitch, gz=yaw, ax, ay, az
      const axes = [
        readings.map(r => get(r, "gx")), readings.map(r => get(r, "gy")), readings.map(r => get(r, "gz")),
        readings.map(r => get(r, "ax")), readings.map(r => get(r, "ay")), readings.map(r => get(r, "az")),
      ].map(arr => arr.filter(v => v !== null && v !== undefined));
      if (axes.some(a => a.length < 5)) return null;
      const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
      const std  = a => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length); };
      return [...axes.map(mean), ...axes.map(std)];
    }

    function _updatePostureIndicator() {
      const icon  = document.getElementById("posture-icon");
      const label = document.getElementById("posture-status-label");
      const n = _postureResults.length;
      if (n === 0) { icon.textContent = "🪑"; label.textContent = "watching"; return; }
      const badCount  = _postureResults.filter(r => r === "bad").length;
      const goodCount = n - badCount;
      icon.textContent  = badCount > goodCount ? "⚠️" : "✅";
      label.textContent = goodCount + "g / " + badCount + "b  " + n + "/" + POSTURE_WINDOW_COUNT;
    }

    function _collectPostureReading(readings) {
      if (!readings.length || !state.readings.length) return;
      const now = Date.now();
      if (_postureWindowStart === null) _postureWindowStart = now;

      // Buffer all latest readings into current window
      state.readings.forEach(r => _postureWindow.push(r));

      if (now - _postureWindowStart >= POSTURE_WINDOW_MS) {
        const features = _extractPostureFeatures(_postureWindow);
        if (features) {
          const pred = _knnLdaPredict(features);
          _postureResults.push(pred);
          if (_postureResults.length > POSTURE_WINDOW_COUNT) _postureResults.shift();

          if (_postureResults.length === POSTURE_WINDOW_COUNT) {
            const badCount = _postureResults.filter(r => r === "bad").length;
            if (badCount === POSTURE_WINDOW_COUNT) _showPostureWarning(badCount);
          }
        }
        _postureWindow      = [];
        _postureWindowStart = now;
        _updatePostureIndicator();
      }
    }

    function _showPostureWarning(badCount) {
      const line = _badPostureLines[Math.floor(Math.random() * _badPostureLines.length)];
      document.getElementById("posture-popup-title").textContent  = line.title;
      document.getElementById("posture-popup-body").textContent   = line.body;
      document.getElementById("posture-popup-score").textContent  = badCount + " / " + POSTURE_WINDOW_COUNT + " windows bad";
      document.getElementById("posture-overlay").classList.add("show");
      _mascotOverride = { ...line, mode: "posture", _source: "posture" };
      _setHaruMood("angry");
      _renderMascotOverride();
      _postureResults = []; // reset after warning
      _updatePostureIndicator();
    }

    function _dismissPostureOverlay() {
      document.getElementById("posture-overlay").classList.remove("show");
      if (_mascotOverride && _mascotOverride._source === "posture") {
        _mascotOverride = null;
      }
      if (!_mascotOverride) _setHaruMood("idle");
    }

    function _postureOverlayClick(e) {
      if (e.target === document.getElementById("posture-overlay")) _dismissPostureOverlay();
    }

    // ---- BLE controls ----
    async function bleStart() {
      document.getElementById("btn-connect").disabled = true;
      await fetch("/api/ble/start", { method: "POST" }).catch(() => {});
      await updateBleStatus();
    }

    async function bleStop() {
      document.getElementById("btn-disconnect").disabled = true;
      await fetch("/api/ble/stop", { method: "POST" }).catch(() => {});
      await updateBleStatus();
    }

    async function updateBleStatus() {
      try {
        const s = await fetch("/api/ble/status").then(r => r.json());
        const dot = document.getElementById("nano-dot");
        const statusEl = document.getElementById("nano-status");
        const connectBtn = document.getElementById("btn-connect");
        const disconnectBtn = document.getElementById("btn-disconnect");
        dot.className = "conn-dot conn-dot--" + s.status;
        statusEl.textContent = s.status === "connected"
          ? `${s.device}  ${s.address}`
          : s.error || s.status;
        const active = s.status === "scanning" || s.status === "connected";
        connectBtn.disabled = active;
        disconnectBtn.disabled = !active;
      } catch (_) {}
    }

    refresh();
    setInterval(refresh, 2000);
    setInterval(updateBleStatus, 2000);
    updateBleStatus();
  </script>
</body>
</html>
"""

LOG_PAGE_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Recent Log — HARU</title>
  <style>
    :root { --ink:#111813;--muted:#5b665d;--paper:#f7f4ec;--panel:#fffdf7;--line:#d9d1c3;--shadow:0 18px 44px rgba(37,31,22,0.12); }
    * { box-sizing:border-box; }
    body { margin:0; min-height:100vh; font-family:ui-serif,Georgia,serif; color:var(--ink);
      background: linear-gradient(90deg,rgba(17,24,19,0.045) 1px,transparent 1px) 0 0/42px 42px,
                  linear-gradient(rgba(17,24,19,0.035) 1px,transparent 1px) 0 0/42px 42px, var(--paper); }
    header { display:flex; align-items:center; justify-content:space-between; gap:20px;
      max-width:1280px; margin:0 auto; padding:24px 20px 16px; border-bottom:2px solid var(--ink); }
    h1 { margin:0; font-size:clamp(1.4rem,3vw,2.4rem); line-height:1; }
    .back { font-family:ui-monospace,Menlo,monospace; font-size:0.74rem; text-transform:uppercase;
      padding:8px 16px; border:2px solid var(--ink); color:var(--ink); text-decoration:none;
      background:transparent; }
    .back:hover { background:var(--ink); color:var(--paper); }
    .status-bar { max-width:1280px; margin:0 auto; padding:10px 20px;
      font-family:ui-monospace,Menlo,monospace; font-size:0.74rem; color:var(--muted); display:flex; gap:16px; }
    main { max-width:1280px; margin:0 auto; padding:16px 20px 48px; }
    .log-wrap { border:2px solid var(--ink); background:var(--panel); box-shadow:3px 3px 0 var(--ink); overflow-x:auto; }
    table { width:100%; border-collapse:collapse; font-family:ui-monospace,Menlo,monospace; font-size:0.78rem; }
    th,td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }
    th { color:var(--muted); text-transform:uppercase; background:rgba(247,244,236,0.9); position:sticky; top:0; }
    tr:hover td { background:rgba(255,248,220,0.5); }
    td.raw { max-width:320px; overflow:hidden; text-overflow:ellipsis; font-size:0.7rem; color:var(--muted); }
    .empty { padding:40px; text-align:center; color:var(--muted); }
  </style>
</head>
<body>
  <header>
    <h1>Recent Log</h1>
    <a class="back" href="/">&larr; Dashboard</a>
  </header>
  <div class="status-bar">
    <span id="count">— readings</span>
    <span id="last-update"></span>
  </div>
  <main>
    <div class="log-wrap">
      <table>
        <thead><tr><th>Time</th><th>Device</th><th>Seq</th><th>Prox</th><th>Gyro</th><th>ax</th><th>ay</th><th>az</th><th>Lux</th><th>R·G·B</th><th>Raw</th></tr></thead>
        <tbody id="rows"><tr><td colspan="11" class="empty">Loading…</td></tr></tbody>
      </table>
    </div>
  </main>
  <script>
    const fmt = new Intl.DateTimeFormat(undefined,{hour:"2-digit",minute:"2-digit",second:"2-digit"});
    function val(v){return v===null||v===undefined?"--":Number(v).toFixed(Number.isInteger(Number(v))?0:1);}
    function get(r,k){if(r[k]!=null)return r[k];if(r.raw&&r.raw[k]!=null)return r.raw[k];return null;}
    async function load(){
      const rows=document.getElementById("rows");
      try{
        const data=await fetch("/api/readings?limit=200").then(r=>r.json());
        document.getElementById("count").textContent=data.length+" readings";
        document.getElementById("last-update").textContent="Updated "+fmt.format(new Date());
        if(!data.length){rows.innerHTML='<tr><td colspan="11" class="empty">No readings yet.</td></tr>';return;}
        rows.innerHTML=data.map(r=>{
          const raw=r.raw||{};
          const rgb=r.rgb?val(r.rgb.r)+"·"+val(r.rgb.g)+"·"+val(r.rgb.b):"--";
          const rawStr=JSON.stringify(raw);
          return "<tr>"+
            "<td>"+fmt.format(new Date(r.captured_at))+"</td>"+
            "<td>"+(raw.device_id||"--")+"</td>"+
            "<td>"+val(raw.s)+"</td>"+
            "<td>"+val(r.prox)+"</td>"+
            "<td>"+val(r.gyro_mag)+"</td>"+
            "<td>"+val(get(r,"ax"))+"</td>"+
            "<td>"+val(get(r,"ay"))+"</td>"+
            "<td>"+val(get(r,"az"))+"</td>"+
            "<td>"+val(r.ex)+"</td>"+
            "<td>"+rgb+"</td>"+
            '<td class="raw" title="'+rawStr.replaceAll('"','&quot;')+'">'+rawStr+"</td>"+
            "</tr>";
        }).join("");
      }catch(e){rows.innerHTML='<tr><td colspan="11" class="empty">Error: '+e.message+'</td></tr>';}
    }
    load();
    setInterval(load,3000);
  </script>
</body>
</html>
"""


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_db(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.executescript(DB_SCHEMA)
        conn.commit()


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def first_present(packet, *keys):
    for key in keys:
        if key in packet and packet[key] is not None:
            return packet[key]
    return None


def vector_magnitude(packet, *keys):
    values = [as_float(packet.get(key)) for key in keys]
    if any(value is None for value in values):
        return None
    return sqrt(sum(value * value for value in values))


def normalize_packet(packet):
    prox = first_present(packet, "pr", "prox")
    light = first_present(packet, "lc", "light")

    normalized = {
        "prox": as_float(prox),
        "light": as_float(light),
        "ex": as_float(packet.get("ex")),
        "ls": str(packet.get("ls", "")),
        "gyro_mag": vector_magnitude(packet, "gx", "gy", "gz"),
        "accel_mag": vector_magnitude(packet, "ax", "ay", "az"),
        "rgb": {
            "r": as_float(packet.get("r")),
            "g": as_float(packet.get("g")),
            "b": as_float(packet.get("b")),
        },
    }
    return normalized


def detect_anomalies(packet):
    anomalies = []
    normalized = normalize_packet(packet)
    prox_value = normalized["prox"]
    gyro_mag = normalized["gyro_mag"]
    accel_mag = normalized["accel_mag"]
    light = normalized["light"]
    light_status = normalized["ls"]

    if prox_value is not None:
        if prox_value <= 15:
            anomalies.append(("critical", "proximity", "object very close", "Check for obstruction or an intentional near-field interaction."))
        elif prox_value <= 30:
            anomalies.append(("warning", "proximity", "object close", "Something is close to the proximity sensor."))

    if gyro_mag is not None:
        if gyro_mag >= 180:
            anomalies.append(("critical", "motion", "rapid rotation", "Gyroscope activity is very high; check for a shake, impact, or fast movement."))
        elif gyro_mag >= 90:
            anomalies.append(("warning", "motion", "rotation detected", "Gyroscope activity is elevated."))

    if accel_mag is not None and (accel_mag <= 0.55 or accel_mag >= 1.45):
        anomalies.append(("warning", "acceleration", "acceleration shifted", "Accelerometer magnitude moved away from a steady 1 g posture."))

    if light_status in ("too_dark", "dim"):
        anomalies.append(("warning", "light", "low light", "Ambient light level is low."))
    elif light_status == "glare_risk":
        anomalies.append(("info", "light", "bright light", "Ambient light level is high."))
    elif light_status in ("good", "bright"):
        pass
    elif light is not None:
        if light <= 10:
            anomalies.append(("warning", "light", "low light", "Ambient light level is low."))
        elif light >= 95:
            anomalies.append(("info", "light", "bright light", "Ambient light level is high."))

    return anomalies


def store_packet(db_path, packet, captured_at=None):
    captured_at = captured_at or utc_timestamp()
    raw_json = json.dumps(packet, sort_keys=True)
    normalized = normalize_packet(packet)
    anomalies = detect_anomalies(packet)

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO sensor_readings (captured_at, prox, raw_json)
            VALUES (?, ?, ?)
            """,
            (
                captured_at,
                normalized["prox"],
                raw_json,
            ),
        )
        reading_id = cursor.lastrowid
        conn.executemany(
            """
            INSERT INTO anomalies (reading_id, captured_at, severity, metric, message, feedback)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [(reading_id, captured_at, severity, metric, message, feedback) for severity, metric, message, feedback in anomalies],
        )
        conn.commit()

    return reading_id, anomalies


def parse_packets(data):
    text = data.decode("utf-8").strip("\x00").strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    if isinstance(parsed, list):
        return parsed
    return [parsed]


def parse_packet(data):
    packets = parse_packets(data)
    if len(packets) != 1:
        raise ValueError(f"expected exactly one packet, got {len(packets)}")
    return packets[0]


# ---- BLE button state helpers ----

def _ble_update(**kw):
    with _ble_lock:
        _ble.update(kw)


def ble_status_dict():
    with _ble_lock:
        return dict(_ble)


async def _run_ble_button(db_path):
    _ble_update(status="scanning", error="", device="", address="")
    try:
        while True:
            try:
                device = await find_haru_nano()
            except Exception as exc:
                _ble_update(status="error", error=str(exc))
                await asyncio.sleep(BLE_RETRY_DELAY_SECONDS)
                continue

            if device is None:
                _ble_update(status="error", error="Device not found — check power and BLE sketch")
                await asyncio.sleep(BLE_RETRY_DELAY_SECONDS)
                continue

            _ble_update(status="connected", device=device.name or TARGET_NAME, address=device.address, error="")

            from bleak import BleakClient
            disc = asyncio.Event()

            def _handler(_c, data: bytearray):
                try:
                    for packet in parse_packets(data):
                        store_packet(db_path, packet)
                except Exception:
                    pass

            async with BleakClient(
                device,
                disconnected_callback=lambda _: disc.set(),
                timeout=BLE_CONNECT_TIMEOUT_SECONDS,
            ) as client:
                try:
                    await client.read_gatt_char(SENSOR_CHAR_UUID)
                except Exception:
                    pass
                await client.start_notify(SENSOR_CHAR_UUID, _handler)
                await disc.wait()

            _ble_update(status="scanning", device="", address="")

    except asyncio.CancelledError:
        _ble_update(status="idle", device="", address="", error="")
        raise


def ble_start(db_path):
    global _ble_task, _event_loop
    if _event_loop is None:
        return

    async def _launch():
        global _ble_task
        if _ble_task and not _ble_task.done():
            return
        _ble_task = asyncio.create_task(_run_ble_button(db_path))
        try:
            await _ble_task
        except asyncio.CancelledError:
            pass

    asyncio.run_coroutine_threadsafe(_launch(), _event_loop)


def ble_stop():
    global _ble_task, _event_loop
    with _ble_lock:
        task = _ble_task
    if task and _event_loop and not task.done():
        _event_loop.call_soon_threadsafe(task.cancel)


def print_feedback(packet, anomalies):
    print(f"{datetime.now().isoformat(timespec='seconds')} RX: {packet}")
    for _severity, _metric, message, feedback in anomalies:
        print(f"HARU hint: {message}; {feedback}")


def reading_payload(row):
    raw = json.loads(row["raw_json"])
    normalized = normalize_packet(raw)
    payload = dict(row)
    payload["raw"] = raw
    payload["prox"] = payload["prox"] if payload["prox"] is not None else normalized["prox"]
    payload["light"] = normalized["light"]
    payload["ex"] = normalized["ex"]
    payload["ls"] = normalized["ls"]
    payload["gyro_mag"] = normalized["gyro_mag"]
    payload["accel_mag"] = normalized["accel_mag"]
    payload["rgb"] = normalized["rgb"]
    return payload


class UnoQDashboardHandler(BaseHTTPRequestHandler):
    db_path = DEFAULT_DB_PATH

    def log_message(self, format, *args):
        return

    def _cors(self):
        # The Mac browser POSTs from eeg/webserial.html on a different origin
        # (e.g. http://localhost:8000), so we open CORS for the EEG/blink
        # ingest paths. Safe on LAN; not exposed to the public internet.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        # CORS preflight for the JSON POST endpoints
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        gif_routes = {
            "/assets/mascot.gif":     MASCOT_ASSET_PATH,
            "/assets/haru_idle.gif":  HARU_IDLE_PATH,
            "/assets/haru_angry.gif": HARU_ANGRY_PATH,
            "/assets/haru_happy.gif": HARU_HAPPY_PATH,
        }
        if parsed.path in gif_routes:
            asset = gif_routes[parsed.path]
            if not asset.exists():
                self.send_json({"error": "asset not found"}, status=404)
                return
            body = asset.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/gif")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/readings":
            limit = min(int(parse_qs(parsed.query).get("limit", ["120"])[0]), 500)
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT id, captured_at, prox, raw_json
                    FROM sensor_readings
                    ORDER BY captured_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            self.send_json([reading_payload(row) for row in rows])
            return

        if parsed.path == "/api/anomalies":
            limit = min(int(parse_qs(parsed.query).get("limit", ["50"])[0]), 200)
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT id, reading_id, captured_at, severity, metric, message, feedback
                    FROM anomalies
                    ORDER BY captured_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            self.send_json([dict(row) for row in rows])
            return

        if parsed.path == "/log":
            body = LOG_PAGE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/ble/status":
            self.send_json(ble_status_dict())
            return

        # ---- EEG / blink endpoints (GET) ----
        if parsed.path == "/api/blinks":
            limit = min(int(parse_qs(parsed.query).get("limit", ["60"])[0]), 10000)
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT ts, bpm FROM blinks ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            self.send_json([{"ts": r[0], "bpm": r[1]} for r in reversed(rows)])
            return

        if parsed.path == "/api/eeg-stream":
            qs = parse_qs(parsed.query)
            limit  = min(int(qs.get("limit",  ["20"])[0]), 1000)
            since  = int(qs.get("since", ["0"])[0])
            decode = qs.get("decode", ["0"])[0] == "1"
            cols = ("id, ts, bucket_start_ms, bucket_end_ms, "
                    "packet_count, byte_size, received_at"
                    + (", packets_json" if decode else ""))
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    f"SELECT {cols} FROM eeg_chunks WHERE id > ? "
                    "ORDER BY id DESC LIMIT ?", (since, limit)
                ).fetchall()
            out = []
            for r in rows:
                rec = {"id": r[0], "ts": r[1],
                       "bucket_start_ms": r[2], "bucket_end_ms": r[3],
                       "packet_count": r[4], "byte_size": r[5], "received_at": r[6]}
                if decode:
                    try: rec["packets"] = json.loads(bytes(r[7]))
                    except Exception: rec["packets"] = []
                out.append(rec)
            self.send_json(out)
            return

        if parsed.path == "/api/summary":
            # Daily aggregate across blinks / eeg / sensors / anomalies.
            # date= is interpreted as a UTC calendar day (close enough to local
            # for Bangkok-area users; matches the UTC isoformat stored in
            # captured_at). Default = today UTC.
            qs = parse_qs(parsed.query)
            today_str = datetime.now(timezone.utc).date().isoformat()
            date_str = qs.get("date", [today_str])[0]
            try:
                d = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
                start_ms = int(d.timestamp() * 1000)
                end_ms   = int((d + timedelta(days=1)).timestamp() * 1000)
            except Exception:
                self.send_json({"error": "bad date (expect YYYY-MM-DD)"}, 400); return
            LIKE = date_str + "%"
            with sqlite3.connect(self.db_path) as conn:
                bpms = [r[0] for r in conn.execute(
                    "SELECT bpm FROM blinks WHERE ts >= ? AND ts < ?",
                    (start_ms, end_ms)).fetchall()]
                eeg_row = conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(packet_count),0), "
                    "COALESCE(SUM(byte_size),0) FROM eeg_chunks "
                    "WHERE ts >= ? AND ts < ?", (start_ms, end_ms)).fetchone()
                sensor_row = conn.execute(
                    "SELECT COUNT(*), AVG(prox), MIN(prox), MAX(prox), "
                    "SUM(CASE WHEN prox <= 30 THEN 1 ELSE 0 END), "
                    "SUM(CASE WHEN prox <= 15 THEN 1 ELSE 0 END) "
                    "FROM sensor_readings WHERE captured_at LIKE ?",
                    (LIKE,)).fetchone()
                anomalies_rows = conn.execute(
                    "SELECT severity, metric, message, captured_at FROM anomalies "
                    "WHERE captured_at LIKE ? ORDER BY id DESC", (LIKE,)).fetchall()
            HEALTHY_LO, HEALTHY_HI = 8, 25
            blinks_summary = {
                "total_blinks":  int(sum(bpms)),
                "windows_total": len(bpms),
                "healthy_min":   sum(1 for b in bpms if HEALTHY_LO <= b <= HEALTHY_HI),
                "low_min":       sum(1 for b in bpms if b < HEALTHY_LO),
                "high_min":      sum(1 for b in bpms if b > HEALTHY_HI),
                # kept for tooltips, but never the headline number
                "avg": round(sum(bpms)/len(bpms), 1) if bpms else None,
                "min": min(bpms) if bpms else None,
                "max": max(bpms) if bpms else None,
            }
            sev_counter    = Counter(r[0] for r in anomalies_rows)
            metric_counter = Counter(r[1] for r in anomalies_rows)
            self.send_json({
                "date": date_str,
                "blinks": blinks_summary,
                "eeg": {
                    "chunks": eeg_row[0], "packets": eeg_row[1],
                    "mb": round(eeg_row[2] / 1048576, 2),
                    "seconds_captured": eeg_row[0] * 2,
                },
                "sensors": {
                    "readings": sensor_row[0] or 0,
                    "prox_avg": round(sensor_row[1], 1) if sensor_row[1] is not None else None,
                    "prox_min": sensor_row[2], "prox_max": sensor_row[3],
                    "close":    sensor_row[4] or 0,
                    "critical": sensor_row[5] or 0,
                },
                "anomalies": {
                    "total": len(anomalies_rows),
                    "by_severity": dict(sev_counter),
                    "by_metric":   dict(metric_counter.most_common(5)),
                    "recent": [{"severity": r[0], "metric": r[1],
                                "message": r[2], "captured_at": r[3]}
                               for r in anomalies_rows[:8]],
                },
            })
            return

        if parsed.path == "/api/eeg-stream/stats":
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(packet_count),0), "
                    "COALESCE(SUM(byte_size),0), MIN(ts), MAX(ts) FROM eeg_chunks"
                ).fetchone()
            with _blink_lock:
                in_flight = _blink_state["blinks_in_window"]
                window_start = _blink_state["window_start_ts"]
            self.send_json({
                "chunks": row[0], "packets": row[1], "bytes": row[2],
                "first_ts": row[3], "last_ts": row[4],
                "in_flight_blinks": in_flight,
                "window_start_ts": window_start,
                "threshold": BLINK_THRESHOLD,
                "burst_n": BLINK_BURST_N,
                "refractory_samples": BLINK_REFRAC_SAMPLES,
                "window_ms": BLINK_WINDOW_MS,
            })
            return

        self.send_json({"error": "not found"}, status=404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/ble/start":
            ble_start(self.db_path)
            self.send_json(ble_status_dict())
            return
        if parsed.path == "/api/ble/stop":
            ble_stop()
            self.send_json(ble_status_dict())
            return

        # ---- EEG / blink endpoints (POST) ----
        if parsed.path == "/api/blinks":
            # legacy: client-derived bpm. Server-side derivation via /api/eeg-stream
            # is preferred, but this still works for compatibility.
            try:
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(n) or b"{}")
                ts  = int(data["ts"])
                bpm = int(data["blinks_per_minute"])
            except Exception:
                self.send_json({"error": "need {ts:int, blinks_per_minute:int}"}, status=400)
                return
            now_ms = int(time.time() * 1000)
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("INSERT INTO blinks (ts, bpm, received_at) VALUES (?,?,?)",
                             (ts, bpm, now_ms))
            self.send_json({"ok": True, "ts": ts, "bpm": bpm})
            return

        if parsed.path == "/api/eeg-stream":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n)
                data = json.loads(raw)
                ts            = int(data["ts"])
                bstart        = int(data["bucket_start_ms"])
                bend          = int(data["bucket_end_ms"])
                packets       = data.get("packets") or []
                packet_count  = int(data.get("packet_count", len(packets)))
            except Exception as e:
                self.send_json({"error": f"bad payload: {e}"}, status=400)
                return
            packets_blob = json.dumps(packets, separators=(",", ":")).encode()
            bpm_done, bpm_ts = _process_chunk_for_blinks(ts, packets)
            now_ms = int(time.time() * 1000)
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO eeg_chunks "
                    "(ts, bucket_start_ms, bucket_end_ms, packet_count, "
                    " byte_size, packets_json, received_at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (ts, bstart, bend, packet_count, len(packets_blob),
                     sqlite3.Binary(packets_blob), now_ms))
                if bpm_done is not None:
                    conn.execute(
                        "INSERT INTO blinks (ts, bpm, received_at) VALUES (?,?,?)",
                        (bpm_ts, bpm_done, now_ms))
            resp = {"ok": True, "packet_count": packet_count,
                    "byte_size": len(packets_blob)}
            if bpm_done is not None:
                resp["blink_window_committed"] = {"ts": bpm_ts, "bpm": bpm_done}
            self.send_json(resp)
            return

        self.send_json({"error": "not found"}, status=404)


def start_dashboard(db_path, host, port, open_browser=False):
    init_db(db_path)
    UnoQDashboardHandler.db_path = db_path
    server = ThreadingHTTPServer((host, port), UnoQDashboardHandler)
    url = f"http://{host}:{port}"
    print(f"Dashboard: {url}")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, url


async def find_haru_nano(scan_timeout=BLE_SCAN_TIMEOUT_SECONDS):
    from bleak import BleakScanner

    print("Scanning for HARU-NANO...")

    def match(device, advertisement_data):
        name_match = device.name == TARGET_NAME
        address_match = device.address.upper() == TARGET_ADDRESS.upper()
        service_match = SERVICE_UUID.lower() in [
            uuid.lower() for uuid in advertisement_data.service_uuids
        ]
        return name_match or address_match or service_match

    return await BleakScanner.find_device_by_filter(match, timeout=scan_timeout)


async def run_ble_session(db_path, connect_timeout):
    from bleak import BleakClient

    device = await find_haru_nano()
    if device is None:
        print("Could not find HARU-NANO. Check Nano power and BLE sketch.")
        return

    print(f"Found {device.name} at {device.address}")
    disconnected = asyncio.Event()
    loop = asyncio.get_running_loop()

    def on_disconnect(_client):
        loop.call_soon_threadsafe(disconnected.set)

    def notification_handler(_characteristic, data: bytearray):
        try:
            packets = parse_packets(data)
        except Exception as exc:
            print(f"Bad packet: {data!r} error={exc}")
            return
        for packet in packets:
            _reading_id, anomalies = store_packet(db_path, packet)
            print_feedback(packet, anomalies)

    async with BleakClient(device, disconnected_callback=on_disconnect, timeout=connect_timeout) as client:
        print("Connected:", client.is_connected)
        try:
            initial = await client.read_gatt_char(SENSOR_CHAR_UUID)
            print("Initial value:", initial.decode("utf-8", errors="replace"))
        except Exception as exc:
            print("Initial read skipped/error:", exc)
        await client.start_notify(SENSOR_CHAR_UUID, notification_handler)
        print("Listening for BLE notifications. Press Ctrl+C to stop.")
        await disconnected.wait()
        print("BLE disconnected; reconnecting...")


async def run_ble_receiver(db_path, connect_timeout=BLE_CONNECT_TIMEOUT_SECONDS, retry_delay=BLE_RETRY_DELAY_SECONDS):
    while True:
        try:
            await run_ble_session(db_path, connect_timeout)
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            print(f"BLE connection timed out: {exc!r}")
        except Exception as exc:
            print(f"BLE receiver error: {type(exc).__name__}: {exc}")

        print(f"Retrying BLE connection in {retry_delay:g}s...")
        await asyncio.sleep(retry_delay)


async def run_simulator(db_path):
    print("Simulating Uno Q packets. Press Ctrl+C to stop.")
    sample_number = 0
    while True:
        sample_number += 1
        gyro_spike = random.random() < 0.14
        light_count = max(0, random.gauss(2920, 35))
        lux_estimate = max(0, random.gauss(400, 12))
        packet = {
            "s": sample_number,
            "t": int(time.monotonic() * 1000),
            "ax": random.gauss(0.02, 0.03),
            "ay": random.gauss(-0.30, 0.04),
            "az": random.gauss(0.97, 0.03),
            "gx": random.gauss(0.8, 1.2),
            "gy": random.gauss(0.0, 0.8),
            "gz": random.gauss(-0.5, 0.8),
            "pr": random.randint(245, 255),
            "lc": light_count,
            "ex": lux_estimate,
            "ls": "good",
        }
        if gyro_spike:
            packet["gx"] = random.choice([-1, 1]) * random.uniform(90, 190)
            packet["gy"] = random.choice([-1, 1]) * random.uniform(20, 80)
            packet["gz"] = random.choice([-1, 1]) * random.uniform(5, 40)
        if random.random() < 0.16:
            packet["pr"] = random.uniform(4, 28)
        if random.random() < 0.10:
            if random.random() < 0.5:
                packet["lc"] = random.uniform(0, 80)
                packet["ex"] = random.uniform(0, 10)
                packet["ls"] = "too_dark"
            else:
                packet["lc"] = random.uniform(3800, 4095)
                packet["ex"] = random.uniform(950, 1300)
                packet["ls"] = "glare_risk"
        if random.random() < 0.08:
            packet["ax"] = random.uniform(-0.4, 0.4)
            packet["ay"] = random.uniform(-0.3, 0.3)
            packet["az"] = random.uniform(-0.3, 0.3)

        _reading_id, anomalies = store_packet(db_path, packet)
        print_feedback(packet, anomalies)
        await asyncio.sleep(1.5)


async def main():
    parser = argparse.ArgumentParser(description="Uno Q BLE receiver with SQLite logging and dashboard.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    parser.add_argument("--dashboard", action="store_true", help="Start the web dashboard while receiving BLE data.")
    parser.add_argument("--dashboard-only", action="store_true", help="Start the web dashboard without BLE.")
    parser.add_argument("--simulate", action="store_true", help="Generate demo packets instead of connecting to BLE.")
    parser.add_argument("--host", default=DEFAULT_DASHBOARD_HOST, help="Dashboard host.")
    parser.add_argument("--port", type=int, default=DEFAULT_DASHBOARD_PORT, help="Dashboard port.")
    parser.add_argument("--open", action="store_true", help="Open dashboard in the default browser.")
    parser.add_argument("--ble-connect-timeout", type=float, default=BLE_CONNECT_TIMEOUT_SECONDS, help="BLE connect timeout in seconds.")
    parser.add_argument("--ble-retry-delay", type=float, default=BLE_RETRY_DELAY_SECONDS, help="Delay before retrying BLE connection.")
    args = parser.parse_args()

    global _event_loop
    db_path = Path(args.db)
    init_db(db_path)

    server = None
    if args.dashboard or args.dashboard_only or args.simulate:
        server, _url = start_dashboard(db_path, args.host, args.port, args.open)

    _event_loop = asyncio.get_running_loop()

    try:
        if args.dashboard_only or args.dashboard:
            print("Dashboard ready. Use the Connect button to start BLE. Press Ctrl+C to stop.")
            while True:
                await asyncio.sleep(3600)
        elif args.simulate:
            await run_simulator(db_path)
        else:
            await run_ble_receiver(db_path, args.ble_connect_timeout, args.ble_retry_delay)
    finally:
        if server is not None:
            server.shutdown()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Stopped by user")
