"""FastAPI application and responsive web UI for Credit Card Fraud Detection.

Run from the project root after training and evaluating a model:
    uvicorn app.main:app --reload

Expected artifacts:
    models/selected_model.joblib
    models/selected_model_config.json

The app reuses src.predict.score_dataframe so the API follows the exact feature
order, score semantics, and threshold saved by src/evaluate.py.
"""

from __future__ import annotations

import io
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response

from src.predict import load_selected_artifacts, score_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_BATCH_ROWS = 10_000

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("fraud_detection_api")

app = FastAPI(
    title="Sentinel — Credit Card Fraud Detection",
    description=(
        "Educational fraud-risk scoring API. Uses the selected model and threshold "
        "saved by this project's src/evaluate.py."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_model_artifacts() -> tuple[Any, dict[str, Any]]:
    """Load the selected model/config once per application process."""
    return load_selected_artifacts(MODELS_DIR)


def score_transactions(transactions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score transactions using the shared project prediction implementation."""
    try:
        model, config = get_model_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "The selected model is not ready. Run `python src/evaluate.py` "
                "from the project root, then restart the API."
            ),
        ) from exc
    except Exception as exc:  # corrupted/incompatible artifact, wrong package version, etc.
        logger.exception("Could not load model artifacts")
        raise HTTPException(
            status_code=503,
            detail="Model artifacts could not be loaded. Check the models folder and Python environment.",
        ) from exc

    try:
        scored = score_dataframe(transactions, model=model, config=config, models_dir=MODELS_DIR)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return scored, config


def expected_features() -> list[str]:
    """Return saved model feature order, or the Kaggle schema before setup."""
    try:
        _, config = get_model_artifacts()
        return list(config["feature_columns"])
    except Exception:
        return ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    try:
        _, config = get_model_artifacts()
        return {
            "status": "online",
            "model_loaded": True,
            "selected_model": config.get("selected_model", "unknown"),
            "threshold": float(config.get("threshold", 0.5)),
        }
    except FileNotFoundError:
        return {
            "status": "needs_setup",
            "model_loaded": False,
            "message": "Run preprocessing.py, train.py and evaluate.py first.",
        }
    except Exception:
        logger.exception("Health check could not load model")
        return {
            "status": "error",
            "model_loaded": False,
            "message": "Model artifacts could not be loaded. Check the server terminal.",
        }


@app.get("/api/model-info")
async def model_info() -> dict[str, Any]:
    try:
        _, config = get_model_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="No selected model found. Run `python src/evaluate.py` first.",
        ) from exc
    except Exception as exc:
        logger.exception("Model info request failed")
        raise HTTPException(status_code=503, detail="Model artifacts could not be loaded.") from exc

    return {
        "selected_model": config.get("selected_model", "unknown"),
        "threshold": float(config["threshold"]),
        "feature_columns": list(config["feature_columns"]),
        "score_semantics": config.get("score_semantics", "model score"),
        "threshold_selection": config.get("threshold_selection", "Saved validation threshold"),
    }


@app.get("/api/template")
async def download_template() -> Response:
    """Download a one-row CSV template with the selected model's exact schema."""
    columns = expected_features()
    template = pd.DataFrame([{column: 0.0 for column in columns}])
    csv_content = template.to_csv(index=False)
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="fraud_transaction_template.csv"'},
    )


@app.post("/api/predict")
async def predict_one(transaction: dict[str, float]) -> dict[str, Any]:
    """Score one transaction. JSON keys must include all trained feature columns."""
    if not transaction:
        raise HTTPException(status_code=422, detail="Transaction JSON cannot be empty.")

    scored, config = score_transactions(pd.DataFrame([transaction]))
    row = scored.iloc[0]
    prediction = int(row["prediction"])
    return {
        "prediction": prediction,
        "prediction_label": str(row["prediction_label"]),
        "risk_score": float(row["risk_score"]),
        "threshold": float(config["threshold"]),
        "selected_model": config.get("selected_model", "unknown"),
        "score_semantics": config.get("score_semantics", "model score"),
        "message": (
            "Flagged for fraud review. This is a model prediction, not a confirmed fraud finding."
            if prediction == 1
            else "Not flagged by this model. This does not guarantee that the transaction is genuine."
        ),
    }


@app.post("/api/predict/batch")
async def predict_batch(file: UploadFile = File(...)) -> dict[str, Any]:
    """Score a CSV in memory and return compact results suitable for the dashboard."""
    filename = (file.filename or "").lower()
    if not filename.endswith(".csv"):
        raise HTTPException(status_code=415, detail="Please upload a .csv file.")

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV is too large. Maximum upload size is 25 MB.")
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded CSV is empty.")

    try:
        transactions = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}") from exc

    if transactions.empty:
        raise HTTPException(status_code=400, detail="The uploaded CSV has no transaction rows.")
    if len(transactions) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"The CSV contains {len(transactions):,} rows. Limit: {MAX_BATCH_ROWS:,} rows per upload.",
        )

    scored, config = score_transactions(transactions)
    flagged = int((scored["prediction"] == 1).sum())
    total = int(len(scored))

    # Return compact rows; original uploaded features are not persisted by this API.
    visible_columns = [column for column in ("Time", "Amount") if column in scored.columns]
    results: list[dict[str, Any]] = []
    for index, row in scored.iterrows():
        item: dict[str, Any] = {"row": int(index) + 1}
        for column in visible_columns:
            item[column] = float(row[column])
        item.update(
            {
                "risk_score": float(row["risk_score"]),
                "prediction": int(row["prediction"]),
                "prediction_label": str(row["prediction_label"]),
            }
        )
        results.append(item)

    logger.info("Batch scored %s transactions; %s flagged.", total, flagged)
    return {
        "total_transactions": total,
        "flagged_transactions": flagged,
        "not_flagged_transactions": total - flagged,
        "flagged_rate": flagged / total if total else 0.0,
        "threshold": float(config["threshold"]),
        "selected_model": config.get("selected_model", "unknown"),
        "score_semantics": config.get("score_semantics", "model score"),
        "results": results,
        "note": "Uploads are processed in memory and are not saved by this application.",
    }


INDEX_HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#0b1220" />
  <title>Sentinel — Fraud Intelligence</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root{--bg:#0a1120;--panel:#111c2e;--panel2:#142238;--line:rgba(164,188,220,.12);--muted:#8b9bb3;--text:#edf4ff;--mint:#62e6bd;--mint2:#27bd91;--red:#ff7185;--amber:#f3c46a;--blue:#7ba9ff;--shadow:0 18px 55px rgba(0,0,0,.24)}
    *{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:radial-gradient(900px 520px at 80% -10%,rgba(55,113,157,.19),transparent 60%),var(--bg);color:var(--text);font-family:'DM Sans',sans-serif;min-height:100vh}button,input{font:inherit}button{cursor:pointer}.shell{display:grid;grid-template-columns:252px minmax(0,1fr);min-height:100vh}.sidebar{border-right:1px solid var(--line);padding:26px 18px;display:flex;flex-direction:column;gap:32px;background:rgba(9,16,30,.72)}.brand{display:flex;align-items:center;gap:12px;padding:0 8px}.brand-mark{width:39px;height:39px;border-radius:13px;background:linear-gradient(145deg,#8bf2d1,#2dbb9b);display:grid;place-items:center;color:#08251f;box-shadow:0 8px 28px rgba(57,213,171,.2)}.brand-name{font:800 16px Manrope,sans-serif;letter-spacing:.5px}.brand-sub{font-size:10px;color:#8b9bb3;letter-spacing:1.7px;margin-top:2px}.nav-label{font-size:10px;font-weight:700;letter-spacing:1.6px;color:#63748c;padding:0 12px;margin-bottom:9px}.nav{display:grid;gap:6px}.nav button{border:0;background:transparent;color:#9babc1;text-align:left;padding:12px;border-radius:11px;display:flex;align-items:center;gap:12px;font-size:13px;transition:.2s}.nav button:hover,.nav button.active{color:#eaf7f4;background:rgba(89,222,185,.10)}.nav button.active{box-shadow:inset 2px 0 var(--mint)}.nav svg{width:17px;height:17px;opacity:.9}.side-card{margin-top:auto;border:1px solid var(--line);border-radius:15px;padding:15px;background:linear-gradient(145deg,rgba(91,220,183,.09),rgba(91,220,183,.02))}.side-card .dot{display:inline-block;width:7px;height:7px;background:var(--mint);border-radius:50%;box-shadow:0 0 12px var(--mint);margin-right:7px}.side-card strong{font-size:12px}.side-card p{font-size:11px;line-height:1.6;color:var(--muted);margin:9px 0 0}.main{padding:25px clamp(18px,3.2vw,48px) 48px;max-width:1600px;width:100%;margin:0 auto}.topbar{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:31px}.crumb{font-size:12px;color:var(--muted)}.crumb b{color:#dbe7f8;font-weight:600}.top-actions{display:flex;align-items:center;gap:10px}.model-pill,.status-pill{display:flex;align-items:center;gap:8px;border:1px solid var(--line);background:rgba(18,30,49,.8);padding:9px 12px;border-radius:30px;font-size:11px;color:#b8c7da}.status-dot{width:7px;height:7px;background:var(--amber);border-radius:50%}.status-dot.online{background:var(--mint);box-shadow:0 0 10px var(--mint)}.hero{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;margin-bottom:25px}.eyebrow{font-size:10px;text-transform:uppercase;letter-spacing:2px;color:var(--mint);font-weight:700;margin-bottom:11px}.hero h1{font:800 clamp(27px,3vw,39px)/1.15 Manrope,sans-serif;letter-spacing:-1.2px;margin:0}.hero p{font-size:13px;color:var(--muted);margin:11px 0 0;line-height:1.7;max-width:590px}.hero-tag{border:1px solid rgba(98,230,189,.22);background:rgba(98,230,189,.07);border-radius:12px;padding:11px 14px;color:#a8f0d9;font-size:11px;white-space:nowrap}.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:27px 0}.stat{background:linear-gradient(145deg,rgba(21,36,58,.93),rgba(15,26,43,.93));border:1px solid var(--line);border-radius:15px;padding:17px 18px;box-shadow:var(--shadow);min-height:116px}.stat-top{display:flex;justify-content:space-between;align-items:center;color:#93a4bb;font-size:11px}.stat-icon{width:28px;height:28px;border-radius:9px;display:grid;place-items:center;background:rgba(98,230,189,.10);color:var(--mint);font-size:14px}.stat-value{font:800 25px Manrope,sans-serif;margin-top:13px;letter-spacing:-.6px}.stat-foot{font-size:10px;color:#71839c;margin-top:3px}.workspace{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(270px,.75fr);gap:16px;align-items:start}.panel{background:linear-gradient(145deg,rgba(18,31,51,.97),rgba(14,25,42,.97));border:1px solid var(--line);border-radius:17px;box-shadow:var(--shadow);overflow:hidden}.panel-head{padding:19px 21px 15px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;gap:15px}.panel-title{font:700 14px Manrope,sans-serif}.panel-sub{font-size:11px;color:var(--muted);margin-top:5px}.panel-body{padding:21px}.tabs{display:flex;gap:5px;background:#0b1627;padding:5px;border-radius:11px;width:max-content;margin-bottom:18px}.tab{border:0;background:transparent;color:#8d9eb5;padding:9px 13px;border-radius:8px;font-size:11px}.tab.active{background:#20364d;color:#dffcf2;box-shadow:0 2px 9px rgba(0,0,0,.2)}.view{display:none}.view.active{display:block}.form-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px}.field label{font-size:10px;color:#a9b8cc;display:block;margin:0 0 7px}.field input{width:100%;height:40px;background:#0a1525;border:1px solid rgba(157,184,218,.16);border-radius:9px;color:#eaf3ff;padding:0 11px;outline:none;font:12px 'DM Mono',monospace;transition:.2s}.field input:focus{border-color:rgba(98,230,189,.7);box-shadow:0 0 0 3px rgba(98,230,189,.08)}.field input::placeholder{color:#53657e}.section-label{font-size:10px;text-transform:uppercase;letter-spacing:1.4px;color:#7588a2;font-weight:700;margin:21px 0 11px}.advanced{border:1px solid var(--line);border-radius:11px;margin-top:17px;background:rgba(5,14,26,.25)}.advanced summary{padding:13px 14px;color:#c1d0e4;font-size:11px;cursor:pointer;list-style:none;display:flex;justify-content:space-between}.advanced summary::-webkit-details-marker{display:none}.advanced summary:after{content:'＋';color:var(--mint);font-size:15px}.advanced[open] summary:after{content:'−'}.advanced .form-grid{padding:0 13px 14px;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}.advanced .field input{height:35px;font-size:11px}.actions{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:18px}.btn{border:1px solid transparent;border-radius:9px;padding:11px 15px;font-size:11px;font-weight:700;transition:.2s}.btn-primary{background:linear-gradient(110deg,#7bf0ca,#43d2ae);color:#08231d;box-shadow:0 7px 20px rgba(56,205,164,.13)}.btn-primary:hover{transform:translateY(-1px);filter:brightness(1.05)}.btn-secondary{background:#172940;border-color:var(--line);color:#c7d5e8}.btn-secondary:hover{background:#203650}.result-box{display:none;margin-top:17px;padding:16px;border:1px solid var(--line);border-radius:12px;background:#0c1929}.result-box.show{display:block}.result-top{display:flex;align-items:center;justify-content:space-between;gap:12px}.result-status{font:700 14px Manrope,sans-serif}.result-status.fraud{color:var(--red)}.result-status.genuine{color:var(--mint)}.score{font:700 12px 'DM Mono',monospace;color:#c9d8ec}.result-note{color:#95a7bf;font-size:11px;line-height:1.6;margin-top:10px}.upload-zone{border:1px dashed rgba(130,163,201,.34);background:rgba(8,20,36,.52);border-radius:14px;padding:30px 18px;text-align:center;transition:.2s}.upload-zone.drag{border-color:var(--mint);background:rgba(98,230,189,.06)}.upload-icon{width:48px;height:48px;margin:0 auto 13px;border-radius:14px;display:grid;place-items:center;background:rgba(98,230,189,.1);color:var(--mint);font-size:22px}.upload-zone h3{font:700 14px Manrope;margin:0}.upload-zone p{font-size:11px;color:var(--muted);line-height:1.6;margin:8px auto 15px;max-width:400px}.file-meta{font-size:10px;color:#a9bad0;margin-top:12px}.hidden{display:none}.batch-summary{display:none;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:16px}.batch-summary.show{display:grid}.mini-stat{padding:13px;background:#0b1929;border:1px solid var(--line);border-radius:10px}.mini-stat span{display:block;font-size:10px;color:var(--muted)}.mini-stat b{display:block;font:700 19px Manrope;margin-top:7px}.table-wrap{overflow:auto;margin-top:17px;border:1px solid var(--line);border-radius:11px;display:none}.table-wrap.show{display:block}table{border-collapse:collapse;width:100%;font-size:10px;white-space:nowrap}th{text-align:left;color:#8498b3;background:#0d1a2c;padding:12px;font-weight:600}td{padding:11px 12px;border-top:1px solid var(--line);color:#c3d0e2}tr:hover td{background:rgba(255,255,255,.015)}.chip{padding:5px 8px;border-radius:30px;font-size:9px;font-weight:700}.chip.fraud{background:rgba(255,113,133,.12);color:#ff91a0}.chip.genuine{background:rgba(98,230,189,.1);color:#7fe7c6}.right-stack{display:grid;gap:16px}.model-card{padding:20px}.model-orb{width:47px;height:47px;border-radius:15px;background:linear-gradient(145deg,rgba(123,169,255,.23),rgba(98,230,189,.12));border:1px solid rgba(123,169,255,.2);display:grid;place-items:center;color:#a6c6ff;font-size:21px;margin-bottom:14px}.model-name{font:700 16px Manrope;margin:0}.model-desc{font-size:11px;color:var(--muted);line-height:1.7;margin:8px 0 17px}.detail-row{display:flex;justify-content:space-between;gap:12px;padding:10px 0;border-top:1px solid var(--line);font-size:10px}.detail-row span{color:#8497b0}.detail-row b{color:#dce8f7;font:500 10px 'DM Mono',monospace;text-align:right;overflow-wrap:anywhere}.notice{padding:15px 16px;border:1px solid rgba(243,196,106,.17);background:rgba(243,196,106,.055);border-radius:13px;color:#d7c69f;font-size:10px;line-height:1.7}.notice b{color:#f1d28f}.notice strong{color:#f1d28f}.notice-title{display:flex;gap:8px;align-items:center;font-size:11px;font-weight:700;margin-bottom:6px}.footer{padding:25px 2px 0;color:#687b95;font-size:10px;line-height:1.7;text-align:center}.toast{position:fixed;right:22px;bottom:22px;background:#1b2b40;color:#eaf5ff;border:1px solid var(--line);box-shadow:var(--shadow);padding:13px 16px;border-radius:11px;font-size:11px;opacity:0;transform:translateY(10px);pointer-events:none;transition:.25s;z-index:10;max-width:min(420px,calc(100vw - 44px))}.toast.show{opacity:1;transform:translateY(0)}.loading{opacity:.65;pointer-events:none}.muted{color:var(--muted)}
    @media(max-width:1100px){.workspace{grid-template-columns:1fr}.right-stack{grid-template-columns:repeat(2,minmax(0,1fr))}.advanced .form-grid{grid-template-columns:repeat(4,minmax(0,1fr))}}
    @media(max-width:760px){.shell{grid-template-columns:1fr}.sidebar{padding:13px 15px;border-right:0;border-bottom:1px solid var(--line);gap:13px}.brand{padding:0 3px}.nav-section-label,.side-card{display:none}.nav{display:flex;overflow:auto}.nav button{white-space:nowrap;padding:9px 11px}.main{padding:19px 15px 34px}.topbar{margin-bottom:25px}.hero{display:block}.hero-tag{display:inline-block;margin-top:16px}.stats{grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}.stat{padding:13px;min-height:102px}.stat-value{font-size:22px}.right-stack{grid-template-columns:1fr}.advanced .form-grid{grid-template-columns:repeat(3,minmax(0,1fr))}}
    @media(max-width:430px){.top-actions .model-pill{display:none}.form-grid{grid-template-columns:1fr 1fr}.advanced .form-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.panel-head{padding:15px}.panel-body{padding:15px}.tabs{width:100%}.tab{flex:1;padding:9px 6px}.batch-summary{gap:6px}.mini-stat{padding:10px}.mini-stat b{font-size:16px}}
  </style>
</head>
<body>
<div class="shell">
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-mark"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2.8 20 7v10l-8 4.2L4 17V7l8-4.2Z"/><path d="m8.2 12.2 2.4 2.4 5.3-5.5"/></svg></div>
      <div><div class="brand-name">SENTINEL</div><div class="brand-sub">FRAUD INTELLIGENCE</div></div>
    </div>
    <div>
      <div class="nav-label nav-section-label">WORKSPACE</div>
      <nav class="nav">
        <button class="active" data-target="overview"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/><rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/></svg> Overview</button>
        <button data-target="single"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3v3m0 12v3M3 12h3m12 0h3M5.6 5.6l2.1 2.1m8.6 8.6 2.1 2.1m0-12.8-2.1 2.1m-8.6 8.6-2.1 2.1"/><circle cx="12" cy="12" r="5"/></svg> Single transaction</button>
        <button data-target="batch"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 16V4m-4 4 4-4 4 4"/><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/></svg> Batch analysis</button>
      </nav>
    </div>
    <div class="side-card"><div><span class="dot" id="sideDot"></span><strong id="sideStatus">Checking model</strong></div><p>Local inference workspace. Transaction files are processed in memory and are not stored by this app.</p></div>
  </aside>

  <main class="main" id="overview">
    <div class="topbar">
      <div class="crumb">Workspace <span class="muted">/</span> <b>Fraud monitoring</b></div>
      <div class="top-actions">
        <div class="model-pill">MODEL <b id="topModel">Loading…</b></div>
        <div class="status-pill"><span class="status-dot" id="topDot"></span><span id="topStatus">Connecting</span></div>
      </div>
    </div>

    <section class="hero">
      <div><div class="eyebrow">CREDIT RISK · TRANSACTION MONITORING</div><h1>Transaction intelligence<span style="color:var(--mint)">.</span></h1><p>Score individual transactions or inspect a CSV batch with your trained fraud detection model. Review model signals, decision thresholds and flagged activity in one place.</p></div>
      <div class="hero-tag">✦ &nbsp; ML-powered risk scoring</div>
    </section>

    <section class="stats" aria-label="Prediction summary">
      <div class="stat"><div class="stat-top">Transactions analyzed <span class="stat-icon">⌁</span></div><div class="stat-value" id="statTotal">—</div><div class="stat-foot">Current session</div></div>
      <div class="stat"><div class="stat-top">Flagged for review <span class="stat-icon" style="color:var(--red);background:rgba(255,113,133,.10)">!</span></div><div class="stat-value" id="statFlagged">—</div><div class="stat-foot">Model-positive predictions</div></div>
      <div class="stat"><div class="stat-top">Flagged rate <span class="stat-icon" style="color:var(--blue);background:rgba(123,169,255,.10)">◒</span></div><div class="stat-value" id="statRate">—</div><div class="stat-foot">Share of analyzed rows</div></div>
      <div class="stat"><div class="stat-top">Decision threshold <span class="stat-icon" style="color:var(--amber);background:rgba(243,196,106,.10)">⌖</span></div><div class="stat-value" id="statThreshold">—</div><div class="stat-foot">Selected on validation data</div></div>
    </section>

    <section class="workspace">
      <div class="panel">
        <div class="panel-head"><div><div class="panel-title">Transaction workspace</div><div class="panel-sub">Run a single prediction or score multiple transactions.</div></div><span style="font-size:10px;color:var(--mint)">● LIVE INFERENCE</span></div>
        <div class="panel-body">
          <div class="tabs">
            <button class="tab active" data-view="singleView">Single transaction</button>
            <button class="tab" data-view="batchView">CSV batch upload</button>
          </div>

          <div class="view active" id="singleView">
            <div class="section-label" style="margin-top:0">Transaction details</div>
            <div class="form-grid" id="primaryFields">
              <div class="field"><label for="field-Time">Time</label><input id="field-Time" type="number" step="any" value="0" /></div>
              <div class="field"><label for="field-Amount">Amount</label><input id="field-Amount" type="number" step="any" value="0" /></div>
            </div>
            <details class="advanced" open>
              <summary><span>Advanced transaction features <span class="muted">· V1–V28</span></span><span class="muted">30 model inputs</span></summary>
              <div class="form-grid" id="advancedFields"></div>
            </details>
            <div class="actions"><button class="btn btn-primary" id="predictBtn">Analyze transaction &nbsp; ↗</button><button class="btn btn-secondary" id="resetBtn">Reset values</button><a class="btn btn-secondary" href="/api/template" style="text-decoration:none">Download CSV template ↓</a></div>
            <div class="result-box" id="singleResult" aria-live="polite"></div>
          </div>

          <div class="view" id="batchView">
            <div class="upload-zone" id="dropZone">
              <div class="upload-icon">⇧</div>
              <h3>Drop your transaction CSV here</h3>
              <p>Upload a CSV containing Time, V1–V28 and Amount. A Class column is not required. Files are scored in memory and are not saved.</p>
              <input class="hidden" type="file" id="csvInput" accept=".csv,text/csv" />
              <button class="btn btn-secondary" id="chooseFileBtn">Choose CSV file</button>
              <div class="file-meta" id="fileMeta">Maximum 25 MB · Up to 10,000 rows per upload</div>
            </div>
            <div class="actions"><button class="btn btn-primary" id="batchBtn" disabled>Analyze CSV batch &nbsp; ↗</button><a class="btn btn-secondary" href="/api/template" style="text-decoration:none">Download template ↓</a><button class="btn btn-secondary" id="downloadBtn" disabled>Download results ↓</button></div>
            <div class="batch-summary" id="batchSummary">
              <div class="mini-stat"><span>Transactions</span><b id="batchTotal">—</b></div>
              <div class="mini-stat"><span>Flagged</span><b id="batchFlagged" style="color:var(--red)">—</b></div>
              <div class="mini-stat"><span>Not flagged</span><b id="batchClear" style="color:var(--mint)">—</b></div>
            </div>
            <div class="table-wrap" id="tableWrap"><table><thead><tr><th>ROW</th><th>TIME</th><th>AMOUNT</th><th>MODEL SCORE</th><th>DECISION</th></tr></thead><tbody id="resultsBody"></tbody></table></div>
          </div>
        </div>
      </div>

      <div class="right-stack">
        <div class="panel model-card">
          <div class="model-orb">◈</div>
          <h2 class="model-name" id="modelName">Selected ML model</h2>
          <p class="model-desc">The application uses the exact model artifact and decision threshold saved by <code>src/evaluate.py</code>.</p>
          <div class="detail-row"><span>Model</span><b id="detailModel">Loading…</b></div>
          <div class="detail-row"><span>Threshold</span><b id="detailThreshold">—</b></div>
          <div class="detail-row"><span>Input features</span><b id="detailFeatures">—</b></div>
          <div class="detail-row"><span>Scoring mode</span><b id="detailScoring">—</b></div>
          <div class="detail-row"><span>API docs</span><b><a href="/docs" target="_blank" style="color:var(--mint);text-decoration:none">Open Swagger ↗</a></b></div>
        </div>
        <div class="notice"><div class="notice-title">ⓘ &nbsp; Model score is not a verdict</div>The score is a model signal. For Logistic Regression, Random Forest or XGBoost it may be a ranking score rather than a calibrated probability. Isolation Forest returns an anomaly score. A transaction not flagged by the model is not guaranteed to be genuine. This is an educational project, not a live banking decision system.</div>
      </div>
    </section>
    <div class="footer">SENTINEL FRAUD INTELLIGENCE · LOCAL EDUCATIONAL DEMO<br/>No uploaded transaction data is persisted by this application.</div>
  </main>
</div>
<div class="toast" id="toast" role="status"></div>
<script>
  const $ = (id) => document.getElementById(id);
  let modelInfo = null;
  let chosenFile = null;
  let latestRows = [];

  function toast(message) {
    const el = $('toast'); el.textContent = message; el.classList.add('show');
    clearTimeout(window.__toastTimer); window.__toastTimer = setTimeout(() => el.classList.remove('show'), 3600);
  }
  function fmt(value) { return Number(value).toLocaleString(undefined, {maximumFractionDigits: 5}); }
  function escapeHtml(value) { return String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
  async function api(url, options={}) {
    const response = await fetch(url, options);
    let body = {};
    try { body = await response.json(); } catch (_) {}
    if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`);
    return body;
  }
  function setModelOffline(message) {
    $('topStatus').textContent = 'Model not ready'; $('topDot').classList.remove('online');
    $('sideStatus').textContent = 'Model not ready'; $('sideDot').style.background = 'var(--amber)';
    $('topModel').textContent = 'Not loaded';
    if (message) toast(message);
  }
  function renderFields(columns) {
    const primary = ['Time', 'Amount'];
    $('primaryFields').innerHTML = primary.filter(name => columns.includes(name)).map(name => `
      <div class="field"><label for="field-${name}">${name === 'Time' ? 'Elapsed time (seconds)' : 'Transaction amount'}</label><input id="field-${name}" type="number" step="any" value="0" /></div>`).join('');
    const advanced = columns.filter(name => !primary.includes(name));
    $('advancedFields').innerHTML = advanced.map(name => `
      <div class="field"><label for="field-${name}">${name}</label><input id="field-${name}" type="number" step="any" value="0" /></div>`).join('');
    $('detailFeatures').textContent = `${columns.length} columns`;
  }
  async function initialize() {
    try {
      const info = await api('/api/model-info'); modelInfo = info;
      $('topStatus').textContent = 'Model online'; $('topDot').classList.add('online');
      $('sideStatus').textContent = 'Inference ready'; $('sideDot').style.background = 'var(--mint)';
      $('topModel').textContent = info.selected_model;
      $('modelName').textContent = info.selected_model.replaceAll('_', ' ');
      $('detailModel').textContent = info.selected_model;
      $('detailThreshold').textContent = Number(info.threshold).toFixed(6);
      $('statThreshold').textContent = Number(info.threshold).toFixed(4);
      $('detailScoring').textContent = info.selected_model === 'isolation_forest' ? 'Anomaly score' : 'Positive-class score';
      renderFields(info.feature_columns);
    } catch (error) {
      setModelOffline(error.message);
      const fallback = ['Time', ...Array.from({length:28}, (_,i) => `V${i+1}`), 'Amount'];
      renderFields(fallback);
      $('modelName').textContent = 'Model not loaded'; $('detailModel').textContent = 'Unavailable';
      $('detailScoring').textContent = 'Unavailable';
      $('statThreshold').textContent = '—';
    }
  }
  function navigate(target) {
    document.querySelectorAll('.nav button').forEach(button => button.classList.toggle('active', button.dataset.target === target));
    if (target === 'single') activateTab('singleView');
    if (target === 'batch') activateTab('batchView');
    if (target === 'overview') activateTab('singleView');
    $('overview').scrollIntoView({behavior:'smooth', block:'start'});
  }
  function activateTab(viewId) {
    document.querySelectorAll('.view').forEach(view => view.classList.toggle('active', view.id === viewId));
    document.querySelectorAll('.tab').forEach(tab => tab.classList.toggle('active', tab.dataset.view === viewId));
    document.querySelectorAll('.nav button').forEach(button => button.classList.toggle('active', (viewId === 'singleView' && button.dataset.target === 'single') || (viewId === 'batchView' && button.dataset.target === 'batch')));
  }
  document.querySelectorAll('.nav button').forEach(button => button.addEventListener('click', () => navigate(button.dataset.target)));
  document.querySelectorAll('.tab').forEach(tab => tab.addEventListener('click', () => activateTab(tab.dataset.view)));

  $('predictBtn').addEventListener('click', async () => {
    if (!modelInfo) return toast('The model is not loaded. Run the training and evaluation scripts first.');
    const payload = {};
    for (const name of modelInfo.feature_columns) {
      const input = $(`field-${name}`);
      const value = input ? Number(input.value) : NaN;
      if (!Number.isFinite(value)) return toast(`Enter a valid numeric value for ${name}.`);
      payload[name] = value;
    }
    const button = $('predictBtn'); button.classList.add('loading'); button.textContent = 'Analyzing…';
    try {
      const result = await api('/api/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
      const fraud = result.prediction === 1;
      $('singleResult').className = 'result-box show';
      $('singleResult').innerHTML = `<div class="result-top"><div class="result-status ${fraud?'fraud':'genuine'}">${fraud?'⚠ Flagged for fraud review':'✓ Not flagged by model'}</div><div class="score">Score ${fmt(result.risk_score)}</div></div><div class="result-note">Decision threshold: ${fmt(result.threshold)} · Model: ${escapeHtml(result.selected_model)}<br/>${escapeHtml(result.message)}</div>`;
      $('statTotal').textContent = '1'; $('statFlagged').textContent = fraud ? '1' : '0'; $('statRate').textContent = fraud ? '100%' : '0%';
      toast('Transaction analysis completed.');
    } catch (error) { toast(error.message); }
    finally { button.classList.remove('loading'); button.textContent = 'Analyze transaction  ↗'; }
  });
  $('resetBtn').addEventListener('click', () => {
    document.querySelectorAll('#singleView input[type="number"]').forEach(input => input.value = '0');
    $('singleResult').className = 'result-box'; $('singleResult').innerHTML = '';
  });

  function setFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.csv')) return toast('Please choose a CSV file.');
    if (file.size > 25 * 1024 * 1024) return toast('File is larger than 25 MB.');
    chosenFile = file; latestRows = [];
    $('fileMeta').textContent = `${file.name} · ${(file.size/1024/1024).toFixed(2)} MB`;
    $('batchBtn').disabled = false; $('downloadBtn').disabled = true;
    $('batchSummary').classList.remove('show'); $('tableWrap').classList.remove('show');
  }
  $('chooseFileBtn').addEventListener('click', () => $('csvInput').click());
  $('csvInput').addEventListener('change', event => setFile(event.target.files[0]));
  const drop = $('dropZone');
  ['dragenter','dragover'].forEach(name => drop.addEventListener(name, event => {event.preventDefault(); drop.classList.add('drag');}));
  ['dragleave','drop'].forEach(name => drop.addEventListener(name, event => {event.preventDefault(); drop.classList.remove('drag');}));
  drop.addEventListener('drop', event => setFile(event.dataTransfer.files[0]));

  $('batchBtn').addEventListener('click', async () => {
    if (!chosenFile) return toast('Choose a CSV file first.');
    const button = $('batchBtn'); button.classList.add('loading'); button.textContent = 'Scoring transactions…';
    const form = new FormData(); form.append('file', chosenFile);
    try {
      const result = await api('/api/predict/batch', {method:'POST', body:form});
      latestRows = result.results || [];
      $('batchTotal').textContent = fmt(result.total_transactions);
      $('batchFlagged').textContent = fmt(result.flagged_transactions);
      $('batchClear').textContent = fmt(result.not_flagged_transactions);
      $('batchSummary').classList.add('show'); $('tableWrap').classList.add('show');
      $('resultsBody').innerHTML = latestRows.slice(0, 100).map(row => `<tr><td>${row.row}</td><td>${row.Time === undefined ? '—' : fmt(row.Time)}</td><td>${row.Amount === undefined ? '—' : fmt(row.Amount)}</td><td>${fmt(row.risk_score)}</td><td><span class="chip ${row.prediction===1?'fraud':'genuine'}">${row.prediction===1?'FLAGGED':'NOT FLAGGED'}</span></td></tr>`).join('');
      $('downloadBtn').disabled = latestRows.length === 0;
      $('statTotal').textContent = fmt(result.total_transactions);
      $('statFlagged').textContent = fmt(result.flagged_transactions);
      $('statRate').textContent = (result.flagged_rate*100).toFixed(2)+'%';
      $('statThreshold').textContent = Number(result.threshold).toFixed(4);
      toast(`Scored ${fmt(result.total_transactions)} transactions. ${fmt(result.flagged_transactions)} flagged for review.`);
    } catch (error) { toast(error.message); }
    finally { button.classList.remove('loading'); button.textContent = 'Analyze CSV batch  ↗'; }
  });
  $('downloadBtn').addEventListener('click', () => {
    if (!latestRows.length) return;
    const columns = ['row','Time','Amount','risk_score','prediction','prediction_label'];
    const quote = value => `"${String(value ?? '').replaceAll('"','""')}"`;
    const csv = [columns.join(','), ...latestRows.map(row => columns.map(column => quote(row[column])).join(','))].join('\r\n');
    const blob = new Blob([csv], {type:'text/csv;charset=utf-8;'});
    const link = document.createElement('a'); link.href = URL.createObjectURL(blob); link.download = 'fraud_predictions.csv'; link.click(); URL.revokeObjectURL(link.href);
  });
  initialize();
</script>
</body>
</html>'''
