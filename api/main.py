"""
api/main.py
-----------
FastAPI backend for the RCA Complaint Router.

Routes
------
POST /columns       – upload CSV → get column names for picker
POST /onboard       – upload company CSV + pick columns → trains model in background
GET  /status        – poll training progress
GET  /departments   – list departments the model knows
POST /predict       – single complaint → predicted department
POST /upload        – bulk CSV prediction
POST /summarize     – summarise a long complaint
GET  /download      – download latest batch results CSV
GET  /docs          – Swagger UI (auto)

Run with:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import io
import json
import pickle
import tempfile
import threading
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

from rca.embedder import embed_texts, summarise_text
from rca.ner import extract_entities, entities_to_string
from rca.predict import predict_one, predict_dataframe
from rca.preprocess import load_dataframe
from rca.train import ComplaintMLP, MODELS_DIR, WEIGHTS_PATH, ENCODER_PATH, CONFIG_PATH

app = FastAPI(
    title="RCA Complaint Router",
    description="Upload your company complaint data, train a model, route complaints to departments.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_RESULTS_FILE    = Path(tempfile.gettempdir()) / "rca_batch_results.csv"
# Auto-detect existing trained model on startup
if WEIGHTS_PATH.exists() and CONFIG_PATH.exists():
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    _training_status = {
        "state":        "ready",
        "message":      "Model loaded from disk.",
        "val_accuracy": "N/A (pre-trained)",
        "departments":  cfg.get("departments", []),
        "num_classes":  cfg.get("num_classes"),
        "trained_on":   "N/A (pre-trained)",
    }
else:
    _training_status = {"state": "idle", "message": "No model trained yet."}

class PredictRequest(BaseModel):
    text: str
    extract_ner: bool = True

class SummarizeRequest(BaseModel):
    text: str


def _run_training(df: pd.DataFrame, text_col: str, label_col: str, top_n: int, epochs: int):
    global _training_status
    try:
        _training_status = {"state": "training", "message": "Preprocessing data ..."}
        MODELS_DIR.mkdir(exist_ok=True)

        clean_df = load_dataframe(df, text_col=text_col, label_col=label_col, top_n=top_n)

        _training_status["message"] = f"Generating embeddings for {len(clean_df):,} complaints ..."
        X = embed_texts(clean_df["cleaned_text"].tolist(), auto_summarise=False,
                        batch_size=64, show_progress=True)

        le = LabelEncoder()
        y  = le.fit_transform(clean_df["label"])
        num_classes = len(le.classes_)

        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y)

        def make_loader(X_, y_, shuffle=True):
            ds = TensorDataset(torch.tensor(X_, dtype=torch.float32),
                               torch.tensor(y_, dtype=torch.long))
            return DataLoader(ds, batch_size=256, shuffle=shuffle)

        tr_loader  = make_loader(X_tr, y_tr)
        val_loader = make_loader(X_val, y_val, shuffle=False)

        dev     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model   = ComplaintMLP(input_dim=768, num_classes=num_classes).to(dev)
        opt     = torch.optim.Adam(model.parameters(), lr=1e-3)
        sched   = torch.optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.5)
        loss_fn = nn.CrossEntropyLoss()

        best_val_acc = 0.0
        for epoch in range(1, epochs + 1):
            _training_status["message"] = f"Training epoch {epoch}/{epochs} ..."
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss_fn(model(xb), yb).backward()
                opt.step()

            model.eval()
            correct = total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(dev), yb.to(dev)
                    preds = model(xb).argmax(dim=1)
                    correct += (preds == yb).sum().item()
                    total   += len(yb)
            val_acc = correct / total
            sched.step()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), WEIGHTS_PATH)

        with open(ENCODER_PATH, "wb") as f: pickle.dump(le, f)
        with open(CONFIG_PATH, "w") as f:
            json.dump({"num_classes": num_classes, "dropout": 0.3,
                       "departments": le.classes_.tolist()}, f, indent=2)

        _training_status = {
            "state":        "ready",
            "message":      f"Model trained. Best val accuracy: {best_val_acc:.4f}",
            "val_accuracy": round(best_val_acc, 4),
            "departments":  le.classes_.tolist(),
            "num_classes":  num_classes,
            "trained_on":   len(clean_df),
        }
    except Exception as e:
        _training_status = {"state": "error", "message": str(e)}


@app.get("/")
def root():
    return {"message": "RCA Complaint Router API. Visit /docs for Swagger UI."}


@app.get("/status")
def status():
    return _training_status


@app.get("/departments")
def departments():
    if not CONFIG_PATH.exists():
        raise HTTPException(status_code=404, detail="No model trained yet.")
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    return {"departments": cfg.get("departments", [])}


@app.post("/columns")
async def get_columns(file: UploadFile = File(...)):
    """Upload a CSV and get back column names + 5-row preview for the column picker."""
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content), nrows=5, low_memory=False)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {e}")
    return {"columns": list(df.columns), "preview": df.fillna("").to_dict(orient="records")}


@app.post("/onboard")
async def onboard(
    background_tasks: BackgroundTasks,
    file:      UploadFile = File(...),
    text_col:  str        = Form(...),
    label_col: str        = Form(...),
    top_n:     int        = Form(20),
    epochs:    int        = Form(20),
):
    """
    Upload your company complaints CSV and select columns.
    Training runs in the background — poll GET /status for progress.
    """
    global _training_status

    if _training_status["state"] == "training":
        raise HTTPException(status_code=409, detail="Training already in progress.")
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content), low_memory=False)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {e}")

    if text_col not in df.columns:
        raise HTTPException(status_code=422,
            detail=f"text_col '{text_col}' not found. Columns: {list(df.columns)}")
    if label_col not in df.columns:
        raise HTTPException(status_code=422,
            detail=f"label_col '{label_col}' not found. Columns: {list(df.columns)}")

    _training_status = {"state": "training", "message": "Starting ..."}
    background_tasks.add_task(_run_training, df, text_col, label_col, top_n, epochs)

    return {"message": "Training started in background.", "rows": len(df),
            "text_col": text_col, "label_col": label_col, "poll": "GET /status"}


@app.post("/predict")
def predict(req: PredictRequest):
    """Single complaint → predicted department + confidence + NER."""
    if _training_status.get("state") != "ready":
        raise HTTPException(status_code=503, detail="No trained model. Use POST /onboard first.")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="'text' must not be empty.")

    result = predict_one(req.text)
    if req.extract_ner:
        entities = extract_entities(req.text)
        result["ner_entities"] = entities
        result["ner_string"]   = entities_to_string(entities)
    else:
        result["ner_entities"] = {}
        result["ner_string"]   = ""
    return JSONResponse(content=result)


@app.post("/upload")
async def upload(file: UploadFile = File(...), text_col: str = Form(...)):
    """Bulk predict a CSV of complaints."""
    if _training_status.get("state") != "ready":
        raise HTTPException(status_code=503, detail="No trained model. Use POST /onboard first.")
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    content = await file.read()
    df = pd.read_csv(io.BytesIO(content), low_memory=False)

    if text_col not in df.columns:
        raise HTTPException(status_code=422,
            detail=f"text_col '{text_col}' not found. Columns: {list(df.columns)}")

    result_df = predict_dataframe(df, text_col=text_col)
    result_df["ner_entities"] = result_df["original_text"].apply(
        lambda t: entities_to_string(extract_entities(t)))
    result_df.to_csv(_RESULTS_FILE, index=False)

    vc = result_df["predicted_root_cause"].value_counts().to_dict()
    return {"rows_processed": len(result_df), "department_counts": vc,
            "low_confidence_count": int((result_df["predicted_root_cause"] == "Low Confidence").sum()),
            "download_url": "/download"}


@app.post("/summarize")
def summarize(req: SummarizeRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="'text' must not be empty.")
    word_count = len(req.text.split())
    if word_count <= 512:
        return {"summary": req.text, "summarised": False, "original_word_count": word_count}
    summary = summarise_text(req.text)
    return {"summary": summary, "summarised": True,
            "original_word_count": word_count, "summary_word_count": len(summary.split())}


@app.get("/download")
def download():
    if not _RESULTS_FILE.exists():
        raise HTTPException(status_code=404, detail="No batch results yet. Run POST /upload first.")
    return FileResponse(path=str(_RESULTS_FILE), media_type="text/csv",
                        filename="rca_predictions.csv")