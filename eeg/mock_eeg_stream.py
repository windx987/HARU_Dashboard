#!/usr/bin/env python3
"""Replay an EEG payload CSV into the HARU dashboard's /api/eeg-stream.

Streams at real-time pace (2 s per chunk). Used to test the dashboard
without the sichiray hardware. Cancel with Ctrl-C.

Usage:
    python3 mock_eeg_stream.py                              # uses the clean 16-04 CSV
    python3 mock_eeg_stream.py /path/to/other.csv           # any other CSV log
    URL=http://localhost:8765/api/eeg-stream python3 mock_eeg_stream.py
"""
import csv, json, os, sys, time, urllib.request
from pathlib import Path

URL = os.environ.get("URL", "http://127.0.0.1:8765/api/eeg-stream")
DEFAULT_CSV = Path("/Users/howlinglight/Downloads/eeg_payload_2026-05-27T16-04-20-688Z.csv")
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV

if not CSV.exists():
    print(f"ERR: CSV not found: {CSV}", file=sys.stderr); sys.exit(1)

buckets = {}
with CSV.open() as f:
    r = csv.reader(f); next(r)
    for t_ms, codes, hexpl in r:
        t = int(t_ms); b = t // 2000
        buckets.setdefault(b, []).append({"t_ms": t, "codes": codes, "hex": hexpl})

sorted_b = sorted(buckets)
print(f"replaying {len(sorted_b)} chunks "
      f"(≈{len(sorted_b)*2/60:.1f} min) → {URL}")
print(f"from: {CSV.name}\n")

for i, b in enumerate(sorted_b, 1):
    pkts = buckets[b]
    body = json.dumps({"ts": int(time.time()*1000),
                       "bucket_start_ms": b*2000,
                       "bucket_end_ms":   (b+1)*2000,
                       "packet_count":    len(pkts),
                       "packets":         pkts}).encode()
    t0 = time.time()
    try:
        resp = urllib.request.urlopen(
            urllib.request.Request(URL, data=body,
                                   headers={"Content-Type": "application/json"}),
            timeout=10).read().decode()
        tag = "  ★ blink window closed" if "blink_window_committed" in resp else ""
        print(f"  #{i:3d}/{len(sorted_b)}  {len(pkts):4d} pkts  "
              f"{len(body)//1024:>3} KB  {(time.time()-t0)*1000:4.0f}ms{tag}",
              flush=True)
    except KeyboardInterrupt:
        raise
    except Exception as e:
        print(f"  #{i:3d}/{len(sorted_b)}  ERROR: {e}", flush=True)
    time.sleep(max(0, 2 - (time.time() - t0)))

print("\ndone.")
