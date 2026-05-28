# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

**Haru-si-né** — a single-file Python application (`uno_q_ble_receiver.py`) that:
1. Connects to **HARU-NANO**, an Arduino BLE sensor board, via GATT notifications (JSON packets)
2. Persists sensor readings and anomalies in SQLite
3. Serves a self-contained web dashboard at `http://127.0.0.1:8765`

The board is paired with an **Arduino Uno Q** (companion Linux board, `SPAI5.local`, `arduino@SPAI5.local`) running the App Lab environment. SSH key auth is configured with `~/.ssh/id_ed25519`.

## Running the app

```bash
# BLE + dashboard (requires HARU-NANO powered on)
python3 uno_q_ble_receiver.py --dashboard --open

# Dashboard only — BLE controlled via UI Connect button
python3 uno_q_ble_receiver.py --dashboard --open

# Simulate packets (no board needed, for UI development)
python3 uno_q_ble_receiver.py --simulate --dashboard --open

# Custom DB / port
python3 uno_q_ble_receiver.py --dashboard --db mydata.db --port 9000
```

Default: `http://127.0.0.1:8765` · DB: `uno_q_board.db`

**BLE is not auto-started** when `--dashboard` is used. The user clicks **Connect Nano** in the UI, which calls `POST /api/ble/start`.

## Dependencies

```bash
pip install bleak   # only non-stdlib dependency; lazily imported inside async BLE functions
```

## Architecture

Everything lives in `uno_q_ble_receiver.py`. Key sections:

### Constants & global state
- BLE target: `TARGET_NAME = "HARU-NANO"`, `TARGET_ADDRESS`, `SERVICE_UUID`, `SENSOR_CHAR_UUID`
- Dashboard default host/port, BLE timeouts
- `_ble` dict + `_ble_lock` + `_event_loop` — thread-safe BLE state shared between the asyncio loop and HTTP handler threads
- `HARU_IDLE_PATH` / `HARU_ANGRY_PATH` — two mascot GIF files served dynamically

### DB layer
`init_db` creates `sensor_readings` and `anomalies` tables. `store_packet(db_path, packet)` normalizes, detects anomalies, and writes both tables atomically.

### Packet pipeline
`parse_packets(data)` decodes UTF-8 JSON from the BLE characteristic. It accepts a single JSON object, a JSON array, or newline-delimited JSON objects. `normalize_packet(packet)` maps field names (`pr`→`prox`, `lc`→`light`, etc.) and computes `gyro_mag`, `accel_mag`. `detect_anomalies` runs threshold checks and returns `(severity, metric, message, feedback)` tuples.

### Payload fields (HARU-NANO)
`s`, `t`, `ax`, `ay`, `az` (accel g), `gx`, `gy`, `gz` (gyro °/s), `pr` (proximity 0–255, lower=closer), `lc` (ambient raw), `ex` (lux estimate), `ls` (light status: `too_dark`/`dim`/`good`/`bright`/`glare_risk`)

### HTTP server
`UnoQDashboardHandler` (subclasses `BaseHTTPRequestHandler`) serves:
- `GET /` → `DASHBOARD_HTML`
- `GET /log` → `LOG_PAGE_HTML` (separate recent-log page)
- `GET /assets/haru_idle.gif`, `/assets/haru_angry.gif`, `/assets/mascot.gif`
- `GET /api/readings?limit=N` → JSON array (with computed fields: `gyro_mag`, `accel_mag`, `light`, `ex`, `ls`, `rgb`)
- `GET /api/anomalies?limit=N`
- `GET /api/ble/status`
- `POST /api/ble/start` → calls `ble_start(db_path)` (thread-safe, submits asyncio task)
- `POST /api/ble/stop` → cancels the task

### BLE button control
`ble_start(db_path)` / `ble_stop()` use `asyncio.run_coroutine_threadsafe` + `_event_loop` to create/cancel `_run_ble_button(db_path)`, a coroutine that scans, connects, notifies, and auto-reconnects. Status is written to `_ble` dict and polled by the frontend every 2 s.

### BLE receiver (CLI mode)
`run_ble_receiver` → `run_ble_session` — traditional GATT connect + `start_notify` loop, used when running without `--dashboard` flag.

### Dashboard HTML
`DASHBOARD_HTML` and `LOG_PAGE_HTML` are Python raw strings (`r"""..."""`) embedded in the file. The frontend is pure vanilla JS + canvas — no build step, no external libraries.

**Frontend polling** — every 2 s fetches `/api/readings?limit=120` and `/api/anomalies?limit=50`. Canvas charts are drawn per sensor group (accel, gyro, proximity, light, color).

**Mascot system** — `haru_idle.gif` / `haru_angry.gif` swap via `_setHaruMood()`. Haru goes angry on: break time, critical anomaly, `glare_risk` light, `pr ≤ 30` for 20 s, or majority-bad posture window.

**20-20-20 timer** — focus/break countdown with configurable durations. On break start: modal popup with idle Haru GIF, amber border, speech override. On work resume: speech bubble updates for ~12 s.

**Proximity 20-sec alert** — if `pr ≤ 30` persists for 20 s, a separate modal popup appears with angry Haru. Auto-dismisses when user moves away.

**Posture KNN classifier** — LDA + KNN model (138 samples, K=3, ~78% accuracy) embedded entirely in JS constants. Every 60 s the dashboard extracts mean+std of 6 IMU axes (`gx→roll`, `gy→pitch`, `gz→yaw`, `ax/ay/az`) from buffered readings and runs `_knnLdaPredict()`. After 5 windows, if ≥ 3 are "bad", a posture warning popup fires and results reset.

## Anomaly thresholds

| Metric | Warning | Critical |
|--------|---------|----------|
| Proximity (`pr`) | ≤ 30 | ≤ 15 |
| Gyro magnitude | ≥ 90 | ≥ 180 |
| Accel magnitude | < 0.55 or > 1.45 | — |
| Light (`lc`) | ≤ 10 | ≥ 95 (info) |

## BLE hardware

- Device: `HARU-NANO` at `3C:1B:85:25:FB:28`
- Service UUID: `7e1f1000-6a72-4e31-8f19-2f6b02e79100`
- Characteristic UUID: `7e1f1001-6a72-4e31-8f19-2f6b02e79100`

## KNN posture model (`knn/`)

Training data: `knn/Fulldata/` — `good_posture_*.csv` and `bad_posture_*.csv` from nano33ble.  
CSV columns: `roll_dps`, `pitch_dps`, `yaw_dps`, `accel_x_g`, `accel_y_g`, `accel_z_g` (+ `distance_cm` dropped).

To rebuild the browser classifier (requires `numpy`, `scikit-learn`):
```bash
cd knn/3_knn_lda_classifier_web_reportUpda
python build_lda_knn_classifier.py          # uses ../Fulldata, writes posture_classifier_lda_knn.html
python analyze_data_folder_lda_knn.py --data-dir ../Fulldata --output-dir ./fulldata_analysis_output
```

The LDA coefficients and training scores are extracted from the built HTML and hardcoded into `DASHBOARD_HTML` as JS constants (`KNN_LDA_COEF`, `KNN_TRAINING`, etc.). When retraining, those constants must be updated manually in `uno_q_ble_receiver.py`.

## Arduino Uno Q (SPAI5 companion)

The Uno Q runs an App Lab environment at `SPAI5.local`. Apps live in `/home/arduino/ArduinoApps/<name>/` with `sketch/`, `python/`, `app.yaml` structure. The `arduino-app-cli` manages them:

```bash
ssh arduino@SPAI5.local
arduino-app-cli app list
arduino-app-cli app start user:ble_module
arduino-app-cli app logs  user:ble_module
```

The `ble_module` app runs `uno_q_ble_receiver.py` on SPAI5 with `--dashboard` so the dashboard is accessible at `http://SPAI5.local:8765`. Requirements: `python/requirements.txt` must contain `bleak`.

Modulino sensors available on the Uno Q: `ModulinoMovement` (accel/gyro), `ModulinoThermo`, `ModulinoLight`, `ModulinoDistance`. Sketches use `Bridge.notify("fn", args...)` to push data to Python; Python side uses `Bridge.provide("fn", callback)` via `arduino.app_utils`.
