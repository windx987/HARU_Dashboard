#!/usr/bin/env python3
"""
Build a browser-ready LDA + KNN posture classifier.

This version is aligned with the mixed Fulldata/DATA analysis workflow:
- one sample per round
- 6 shared IMU axes only
- no dependency on distance_cm
- compatible with nano33ble CSV files
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from analyze_data_folder_lda_knn import COMMON_SENSOR_COLS, K_OPTIONS, evaluate_best_k, load_dataset


PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
DEFAULT_DATA_DIR = ROOT_DIR / "Fulldata"
OUTPUT = PROJECT_DIR / "posture_classifier_lda_knn.html"

FEATURE_NAMES = [f"{col}_mean" for col in COMMON_SENSOR_COLS] + [f"{col}_std" for col in COMMON_SENSOR_COLS]
FEATURE_LABELS = [
    "Roll Mean",
    "Pitch Mean",
    "Yaw Mean",
    "Accel X Mean",
    "Accel Y Mean",
    "Accel Z Mean",
    "Roll Std",
    "Pitch Std",
    "Yaw Std",
    "Accel X Std",
    "Accel Y Std",
    "Accel Z Std",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a browser classifier that supports nano33ble CSV files.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Dataset folder to use for the browser classifier. Default: {DEFAULT_DATA_DIR}",
    )
    return parser.parse_args()


def class_avg(samples: list[dict[str, object]], label: str) -> list[float]:
    subset = [sample for sample in samples if sample["label"] == label]
    return [round(float(np.mean([sample["f"][idx] for sample in subset])), 6) for idx in range(len(FEATURE_NAMES))]


def choose_reference_samples(samples: list[dict[str, object]], per_class: int = 3) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    for label in ("good", "bad"):
        subset = sorted((sample for sample in samples if sample["label"] == label), key=lambda sample: sample["score"])
        if not subset:
            continue
        if len(subset) <= per_class:
            selected.extend(subset)
            continue
        positions = np.linspace(0, len(subset) - 1, per_class)
        used_indexes: set[int] = set()
        for position in positions:
            idx = int(round(float(position)))
            while idx in used_indexes and idx + 1 < len(subset):
                idx += 1
            used_indexes.add(idx)
            selected.append(subset[idx])
    return selected


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()

    raw_samples, dataset_summary = load_dataset(data_dir)
    X = np.array([sample.features for sample in raw_samples], dtype=float)
    y = np.array([sample.label for sample in raw_samples])

    best_cv = evaluate_best_k(X, y)
    best_k = int(best_cv["k"])

    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    lda = LinearDiscriminantAnalysis(solver="svd").fit(X_scaled, y)
    lda_coef = [round(float(value), 8) for value in lda.coef_[0].tolist()]
    lda_intercept = round(float(lda.intercept_[0]), 8)
    scores = lda.transform(X_scaled).reshape(-1)

    samples: list[dict[str, object]] = []
    for sample, score in zip(raw_samples, scores):
        samples.append(
            {
                "label": sample.label,
                "name": sample.sample_id,
                "round_id": sample.round_id,
                "source": sample.source,
                "file_name": sample.file_name,
                "f": [round(float(value), 6) for value in sample.features],
                "score": round(float(score), 8),
            }
        )

    feat_means = [round(float(value), 6) for value in scaler.mean_.tolist()]
    feat_stds = [round(float(value if value > 1e-6 else 1e-6), 6) for value in scaler.scale_.tolist()]
    good_avg = class_avg(samples, "good")
    bad_avg = class_avg(samples, "bad")
    reference_samples = choose_reference_samples(samples)

    html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>LDA + KNN Posture Classifier</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;min-height:100vh;padding:24px 16px}
.page{max-width:1180px;margin:0 auto}
h1{font-size:2rem;color:#f8fafc;margin-bottom:6px}
.subtitle{color:#94a3b8;margin-bottom:24px;font-size:.95rem}
.card{background:#1e293b;border:1px solid #334155;border-radius:14px;padding:22px;margin-bottom:16px}
.card-title{font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:#64748b;margin-bottom:16px}
.stats-row{display:flex;gap:18px;flex-wrap:wrap}
.stat-box{text-align:center;background:#0f172a;border:1px solid #334155;border-radius:12px;padding:14px 16px;min-width:140px}
.stat-num{font-size:2rem;font-weight:800;line-height:1}
.stat-label{font-size:.68rem;text-transform:uppercase;letter-spacing:.05em;color:#64748b;margin-top:5px}
.green{color:#4ade80}.red{color:#f87171}.blue{color:#60a5fa}.amber{color:#facc15}
.tag{display:inline-block;background:#0f172a;border:1px solid #334155;border-radius:999px;padding:3px 10px;font-size:.74rem;color:#94a3b8;margin:2px 6px 0 0}
.dropzone{border:2px dashed #334155;border-radius:10px;padding:34px;text-align:center;cursor:pointer;transition:all .2s}
.dropzone:hover,.dropzone.drag{border-color:#60a5fa;background:rgba(96,165,250,.05)}
.dz-main{font-size:.95rem;color:#f8fafc;margin-bottom:4px}
.dz-sub{font-size:.8rem;color:#64748b;line-height:1.5}
.or{position:relative;text-align:center;color:#475569;font-size:.8rem;margin:18px 0}
.or::before,.or::after{content:'';position:absolute;top:50%;width:44%;height:1px;background:#334155}
.or::before{left:0}.or::after{right:0}
.inp-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.inp-group label{display:block;font-size:.78rem;color:#94a3b8;margin-bottom:4px}
.inp-group input{width:100%;background:#0f172a;border:1px solid #334155;border-radius:7px;padding:8px 12px;color:#f8fafc;font-size:.9rem}
.inp-group input:focus{outline:none;border-color:#60a5fa}
.k-row{display:flex;align-items:center;gap:12px;margin-top:14px}
.k-row label{color:#94a3b8;font-size:.85rem}
.k-row select{background:#0f172a;border:1px solid #334155;border-radius:6px;padding:5px 10px;color:#f8fafc;font-size:.85rem}
.btn{width:100%;margin-top:14px;background:#2563eb;color:#fff;border:none;border-radius:9px;padding:12px;font-size:.95rem;font-weight:600;cursor:pointer}
.btn:hover{background:#1d4ed8}
.btn-sm{width:auto;margin:0;padding:8px 14px;font-size:.84rem}
.result-banner{border-radius:12px;padding:22px;text-align:center;margin-bottom:14px}
.result-banner.good{background:rgba(74,222,128,.12);border:2px solid #4ade80}
.result-banner.bad{background:rgba(248,113,113,.12);border:2px solid #f87171}
.result-label{font-size:2rem;font-weight:800;margin-bottom:4px}
.result-label.good{color:#4ade80}.result-label.bad{color:#f87171}
.result-sub{color:#94a3b8;font-size:.85rem}
.vote-row{display:flex;gap:10px;align-items:center;margin-bottom:7px}
.vote-name{width:90px;font-size:.82rem}
.vote-track{flex:1;height:8px;background:#334155;border-radius:4px;overflow:hidden}
.vote-fill{height:8px;border-radius:4px}
.vote-pct{width:40px;font-size:.75rem;color:#64748b;text-align:right}
table{width:100%;border-collapse:collapse;font-size:.86rem}
th{text-align:left;padding:8px 12px;color:#64748b;font-size:.72rem;text-transform:uppercase;letter-spacing:.04em;border-bottom:1px solid #334155}
td{padding:8px 12px;border-bottom:1px solid #1e293b;vertical-align:top}
tr:last-child td{border-bottom:none}
.badge{display:inline-block;padding:2px 9px;border-radius:4px;font-size:.74rem;font-weight:700}
.badge.good{background:rgba(74,222,128,.18);color:#4ade80}
.badge.bad{background:rgba(248,113,113,.18);color:#f87171}
.badge.export{background:rgba(96,165,250,.18);color:#93c5fd}
.badge.nano{background:rgba(250,204,21,.18);color:#fde68a}
.hidden{display:none}
.btn-row{display:flex;flex-wrap:wrap;gap:8px}
.two-col{display:grid;grid-template-columns:1fr 1fr;gap:16px}
canvas{display:block;width:100%;max-width:100%;border-radius:10px;background:#0f172a}
@media (max-width:900px){.two-col{grid-template-columns:1fr}.inp-grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="page">
  <h1>LDA + KNN Posture Classifier</h1>
  <p class="subtitle">Browser classifier rebuilt from __DATASET_NAME__ using 6 shared IMU axes. CSV uploads from nano33ble are supported.</p>

  <div class="card">
    <div class="card-title">Training Data</div>
    <div class="stats-row">
      <div class="stat-box"><div class="stat-num green" id="ng">0</div><div class="stat-label">Good Samples</div></div>
      <div class="stat-box"><div class="stat-num red" id="nb">0</div><div class="stat-label">Bad Samples</div></div>
      <div class="stat-box"><div class="stat-num blue">12</div><div class="stat-label">Input Features</div></div>
      <div class="stat-box"><div class="stat-num amber">1</div><div class="stat-label">LDA Axis</div></div>
    </div>
    <div style="margin-top:14px">
      <span class="tag">6 means</span><span class="tag">6 std values</span>
      <span class="tag">z-score normalize</span><span class="tag">LDA projection</span><span class="tag">KNN on 1-D score</span>
      <span class="tag">best K = __DEFAULT_K__</span>
    </div>
    <div style="margin-top:14px;padding:14px 16px;background:rgba(96,165,250,.08);border:1px solid #1d4ed8;border-radius:9px">
      <div style="font-size:.82rem;color:#93c5fd;font-weight:600;margin-bottom:6px">Reference Samples</div>
      <div style="font-size:.74rem;color:#94a3b8;margin-bottom:12px">Click a known sample to project it onto the learned LDA axis and verify the browser classifier.</div>
      <div id="test-btns" class="btn-row"></div>
      <div id="test-summary" style="margin-top:10px;font-size:.8rem;color:#94a3b8"></div>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <div class="card-title">Classify Unknown Posture</div>
      <div class="dropzone" id="dz" onclick="document.getElementById('fi').click()">
        <div class="dz-main">Drop a CSV recording here, or click to browse</div>
        <div class="dz-sub">Expected columns: roll_dps, pitch_dps, yaw_dps, accel_x_g, accel_y_g, accel_z_g. The classifier ignores distance_cm.</div>
      </div>
      <input type="file" id="fi" accept=".csv" style="display:none">

      <div class="or">OR enter engineered features manually</div>
      <div class="inp-grid" id="manual-grid"></div>
      <div class="k-row">
        <label>K neighbours:</label>
        <select id="ksel"></select>
      </div>
      <button class="btn" onclick="classifyManual()">Classify Manual Input</button>
    </div>

    <div class="card">
      <div class="card-title">Projection Notes</div>
      <p style="font-size:.85rem;color:#cbd5e1;line-height:1.65">
        Each recording is summarized into a 12-dimensional Mean + Std feature vector from the 6 shared IMU axes.
        LDA learns one direction that best separates labeled samples, then KNN compares neighbors on that 1-D score.
      </p>
      <table style="margin-top:14px">
        <thead><tr><th>Stage</th><th>Meaning</th></tr></thead>
        <tbody>
          <tr><td>Mean + Std</td><td>Captures center point and within-recording variation.</td></tr>
          <tr><td>LDA score</td><td>Compresses 12 features into one discriminative axis.</td></tr>
          <tr><td>KNN</td><td>Finds nearest scores and votes good/bad.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <div id="res" class="hidden">
    <div class="card">
      <div class="card-title">Result</div>
      <div class="result-banner" id="banner">
        <div class="result-label" id="rlabel"></div>
        <div class="result-sub" id="rsub"></div>
      </div>
      <div id="votes"></div>
    </div>

    <div class="card">
      <div class="card-title">LDA Projection View</div>
      <canvas id="plot" width="980" height="280"></canvas>
    </div>

    <div class="card">
      <div class="card-title">Feature Comparison</div>
      <table>
        <thead><tr><th>Feature</th><th>Your Input</th><th>Good Avg</th><th>Bad Avg</th><th>Closer To</th></tr></thead>
        <tbody id="ftbl"></tbody>
      </table>
    </div>

    <div class="card">
      <div class="card-title">Nearest Neighbours (K = <span id="kdisp">__DEFAULT_K__</span>)</div>
      <table>
        <thead><tr><th>#</th><th>Label</th><th>Source</th><th>LDA Distance</th><th>LDA Score</th><th>Round</th></tr></thead>
        <tbody id="ntbl"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const TRAINING = __TRAINING__;
const FEAT_MEANS = __FEAT_MEANS__;
const FEAT_STDS = __FEAT_STDS__;
const GOOD_AVG = __GOOD_AVG__;
const BAD_AVG = __BAD_AVG__;
const SENSOR_COLS = __SENSOR_COLS__;
const FEATURE_NAMES = __FEATURE_NAMES__;
const FEATURE_LABELS = __FEATURE_LABELS__;
const TEST_SAMPLES = __TEST_SAMPLES__;
const LDA_COEF = __LDA_COEF__;
const LDA_INTERCEPT = __LDA_INTERCEPT__;
const K_OPTIONS = __K_OPTIONS__;
const DEFAULT_K = __DEFAULT_K__;

document.getElementById('ng').textContent = TRAINING.filter(s => s.label === 'good').length;
document.getElementById('nb').textContent = TRAINING.filter(s => s.label === 'bad').length;

function buildManualGrid(){
  const grid = document.getElementById('manual-grid');
  FEATURE_NAMES.forEach((name, idx) => {
    const group = document.createElement('div');
    group.className = 'inp-group';
    group.innerHTML = `<label>${FEATURE_LABELS[idx]}</label><input type="number" id="f${idx}" step="0.0001" value="0">`;
    grid.appendChild(group);
  });
}

function buildKSelect(){
  const select = document.getElementById('ksel');
  K_OPTIONS.forEach(value => {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = value;
    if(value === DEFAULT_K){ option.selected = true; }
    select.appendChild(option);
  });
}

function mean(values){ return values.length ? values.reduce((a,b)=>a+b,0)/values.length : 0; }
function std(values){
  if(!values.length) return 0;
  const m = mean(values);
  return Math.sqrt(values.reduce((sum,v)=>sum+(v-m)*(v-m),0)/values.length);
}
function znorm(features){ return features.map((v,i)=>(v-FEAT_MEANS[i])/FEAT_STDS[i]); }
function ldaScore(features){
  const z = znorm(features);
  let score = LDA_INTERCEPT;
  z.forEach((value, idx) => { score += value * LDA_COEF[idx]; });
  return score;
}

function knn(features, k){
  const score = ldaScore(features);
  const ranked = TRAINING.map(sample => ({...sample, dist: Math.abs(score - sample.score)}))
    .sort((a,b)=>a.dist-b.dist);
  const topK = ranked.slice(0,k);
  const votes = {good:0,bad:0};
  topK.forEach(sample => votes[sample.label]++);
  const label = votes.good >= votes.bad ? 'good' : 'bad';
  return {label, confidence: Math.max(votes.good, votes.bad) / k, votes, neighbors: topK, score};
}

function parseCSV(text){
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if(lines.length < 2) return {error:'CSV has no data rows'};
  const header = lines[0].split(',').map(h=>h.trim());
  const idx = SENSOR_COLS.map(col=>header.indexOf(col));
  const missing = SENSOR_COLS.filter((_,i)=>idx[i]===-1);
  if(missing.length) return {error:'Missing columns: ' + missing.join(', ')};

  const series = SENSOR_COLS.map(()=>[]);
  let count = 0;
  for(let i=1;i<lines.length;i++){
    const parts = lines[i].split(',');
    const values = idx.map(colIdx=>parseFloat((parts[colIdx] || '').trim()));
    if(values.some(Number.isNaN)) continue;
    values.forEach((value, j)=>series[j].push(value));
    count++;
  }
  if(!count) return {error:'No valid rows with the 6 required IMU columns'};

  const features = [];
  series.forEach(values=>features.push(mean(values)));
  series.forEach(values=>features.push(std(values)));
  return {features, count};
}

function drawProjection(queryScore, neighbors){
  const canvas = document.getElementById('plot');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const pad = {l:50,r:40,t:30,b:45};
  ctx.clearRect(0,0,W,H);

  const allScores = TRAINING.map(sample => sample.score).concat([queryScore]);
  const minScore = Math.min(...allScores);
  const maxScore = Math.max(...allScores);
  const x = score => pad.l + ((score - minScore) / (maxScore - minScore || 1)) * (W - pad.l - pad.r);
  const yGood = H * 0.34;
  const yBad = H * 0.68;

  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(pad.l, yGood);
  ctx.lineTo(W-pad.r, yGood);
  ctx.moveTo(pad.l, yBad);
  ctx.lineTo(W-pad.r, yBad);
  ctx.stroke();

  ctx.fillStyle = '#94a3b8';
  ctx.font = '12px sans-serif';
  ctx.fillText('good lane', 10, yGood+4);
  ctx.fillText('bad lane', 14, yBad+4);

  TRAINING.forEach(sample => {
    ctx.fillStyle = sample.label === 'good' ? '#22c55e' : '#ef4444';
    ctx.beginPath();
    ctx.arc(x(sample.score), sample.label === 'good' ? yGood : yBad, 5, 0, Math.PI*2);
    ctx.fill();
  });

  neighbors.forEach(sample => {
    const px = x(sample.score);
    const py = sample.label === 'good' ? yGood : yBad;
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(px, py, 9, 0, Math.PI*2);
    ctx.stroke();
  });

  ctx.fillStyle = '#facc15';
  ctx.beginPath();
  ctx.moveTo(x(queryScore), yGood-28);
  ctx.lineTo(x(queryScore)-11, yGood-10);
  ctx.lineTo(x(queryScore)+11, yGood-10);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#e2e8f0';
  ctx.fillText('Query', x(queryScore)-14, yGood-35);
}

function renderResult(features, sourceLabel, expectedLabel=''){
  const k = Number(document.getElementById('ksel').value);
  const result = knn(features, k);
  const isGood = result.label === 'good';
  const banner = document.getElementById('banner');
  banner.className = `result-banner ${result.label}`;
  document.getElementById('rlabel').className = `result-label ${result.label}`;
  document.getElementById('rlabel').textContent = result.label.toUpperCase();

  const expectedText = expectedLabel ? ` | expected ${expectedLabel}` : '';
  document.getElementById('rsub').textContent =
    `${sourceLabel} | confidence ${(result.confidence*100).toFixed(1)}% | LDA score ${result.score.toFixed(4)}${expectedText}`;

  document.getElementById('votes').innerHTML = `
    <div class="vote-row"><div class="vote-name">Good votes</div><div class="vote-track"><div class="vote-fill" style="width:${100*result.votes.good/k}%;background:#22c55e"></div></div><div class="vote-pct">${result.votes.good}/${k}</div></div>
    <div class="vote-row"><div class="vote-name">Bad votes</div><div class="vote-track"><div class="vote-fill" style="width:${100*result.votes.bad/k}%;background:#ef4444"></div></div><div class="vote-pct">${result.votes.bad}/${k}</div></div>
  `;

  const tbody = document.getElementById('ftbl');
  tbody.innerHTML = '';
  FEATURE_NAMES.forEach((name, idx) => {
    const inputVal = features[idx];
    const goodVal = GOOD_AVG[idx];
    const badVal = BAD_AVG[idx];
    const closer = Math.abs(inputVal - goodVal) <= Math.abs(inputVal - badVal) ? 'good' : 'bad';
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${FEATURE_LABELS[idx]}</td>
      <td>${inputVal.toFixed(4)}</td>
      <td>${goodVal.toFixed(4)}</td>
      <td>${badVal.toFixed(4)}</td>
      <td><span class="badge ${closer}">${closer}</span></td>
    `;
    tbody.appendChild(tr);
  });

  const ntbl = document.getElementById('ntbl');
  ntbl.innerHTML = '';
  result.neighbors.forEach((sample, idx) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${idx+1}</td>
      <td><span class="badge ${sample.label}">${sample.label}</span></td>
      <td><span class="badge ${sample.source}">${sample.source}</span></td>
      <td>${sample.dist.toFixed(4)}</td>
      <td>${sample.score.toFixed(4)}</td>
      <td>${sample.round_id}</td>
    `;
    ntbl.appendChild(tr);
  });
  document.getElementById('kdisp').textContent = k;
  document.getElementById('res').classList.remove('hidden');
  drawProjection(result.score, result.neighbors);
}

function classifyManual(){
  const features = FEATURE_NAMES.map((_, idx) => Number(document.getElementById(`f${idx}`).value));
  if(features.some(value => Number.isNaN(value))){
    alert('Please fill in all feature values.');
    return;
  }
  renderResult(features, 'manual feature vector');
}

function handleFile(file){
  if(!file) return;
  const reader = new FileReader();
  reader.onload = e => {
    const parsed = parseCSV(e.target.result);
    if(parsed.error){ alert('CSV error: ' + parsed.error); return; }
    renderResult(parsed.features, `${file.name} (${parsed.count} valid rows)`);
  };
  reader.readAsText(file);
}

function buildTestButtons(){
  const container = document.getElementById('test-btns');
  const summary = document.getElementById('test-summary');
  TEST_SAMPLES.forEach(sample => {
    const btn = document.createElement('button');
    btn.className = 'btn btn-sm';
    btn.style.width = 'auto';
    btn.style.marginTop = '0';
    btn.style.background = sample.label === 'good' ? '#166534' : '#991b1b';
    btn.textContent = `${sample.label} | ${sample.source} | r${sample.round_id}`;
    btn.onclick = () => {
      renderResult(sample.f, `${sample.file_name}`, sample.label);
      summary.textContent = `${sample.name} projected from the embedded training set.`;
    };
    container.appendChild(btn);
  });
}

buildManualGrid();
buildKSelect();
buildTestButtons();

const dz = document.getElementById('dz');
const fi = document.getElementById('fi');
fi.onchange = e => handleFile(e.target.files[0]);
dz.ondragover = e => { e.preventDefault(); dz.classList.add('drag'); };
dz.ondragleave = () => dz.classList.remove('drag');
dz.ondrop = e => { e.preventDefault(); dz.classList.remove('drag'); handleFile(e.dataTransfer.files[0]); };
</script>
</body>
</html>
"""

    html = html.replace("__TRAINING__", json.dumps(samples, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__FEAT_MEANS__", json.dumps(feat_means, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__FEAT_STDS__", json.dumps(feat_stds, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__GOOD_AVG__", json.dumps(good_avg, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__BAD_AVG__", json.dumps(bad_avg, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__SENSOR_COLS__", json.dumps(COMMON_SENSOR_COLS, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__FEATURE_NAMES__", json.dumps(FEATURE_NAMES, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__FEATURE_LABELS__", json.dumps(FEATURE_LABELS, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__TEST_SAMPLES__", json.dumps(reference_samples, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__LDA_COEF__", json.dumps(lda_coef, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__LDA_INTERCEPT__", json.dumps(lda_intercept, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__K_OPTIONS__", json.dumps(K_OPTIONS, separators=(",", ":"), ensure_ascii=False))
    html = html.replace("__DEFAULT_K__", json.dumps(best_k))
    html = html.replace("__DATASET_NAME__", data_dir.name)

    OUTPUT.write_text(html, encoding="utf-8")
    print(f"Dataset: {data_dir}")
    print(f"Samples: {dataset_summary['sample_count']} ({dataset_summary['class_counts']})")
    print(f"Best K : {best_k}")
    print(f"Output : {OUTPUT}")


if __name__ == "__main__":
    main()
