# RCA Complaint Router

An end-to-end AI system that routes customer complaints to the correct internal department using NLP and deep learning. Built for companies to train on their own complaint data — upload a CSV, pick columns, train, and route.

---

## Demo

| Input | Output |
|---|---|
| *"My credit report is showing a delinquent account from 2019 that I already paid off..."* | **Incorrect information on your report** — 84.2% confidence |
| *"A debt collector keeps calling me claiming I owe $1400 on an account I never opened..."* | **Attempts to collect debt not owed** — 91.7% confidence |
| *"I am very unhappy with the service I received."* | **Low Confidence** — TF-IDF fallback keywords shown |

---

## Architecture

```
Customer complaint text
        │
        ▼
  [Preprocessing]       lowercase, strip punctuation, normalise
        │
        ▼
  [Summariser]          DistilBART (only if > 512 tokens)
        │
        ▼
  [Embedder]            all-mpnet-base-v2  →  768-D vector
        │
        ▼
  [MLP Classifier]      768 → 512 → 256 → N departments
        │                ReLU + Dropout(0.3)
        ▼
  [Confidence check]    ≥ 0.35 → predicted department
        │                < 0.35 → try metadata classifier
        ▼
  [Metadata Classifier] LightGBM on Product/Company/State/Tags
        │                (uses complaints with no narrative text)
        ▼
  [TF-IDF Fallback]     top-5 keywords if both models low confidence
        │
        ▼
  [SpaCy NER]           ORG, PERSON, DATE, MONEY, GPE extracted
```

---

## Features

- **Company onboarding** — upload any CSV, pick text + label columns via dropdown, train on your data
- **MLP on complaint text** — sentence embeddings (all-mpnet-base-v2) + 3-layer MLP, 63.8% val accuracy on 20 classes
- **Metadata classifier** — LightGBM on structured fields (no text needed), 93% accuracy — uses the 73% of complaints with no narrative
- **Confidence fallback chain** — MLP → metadata classifier → TF-IDF keywords
- **Named Entity Recognition** — SpaCy extracts organisations, dates, amounts, people
- **Bulk routing** — upload CSV of new complaints, download annotated results
- **Analytics dashboard** — monthly trends, company risk profiles, state heatmap, batch charts

---

## Project Structure

```
rca_project/
├── rca/
│   ├── preprocess.py       # Column-agnostic text cleaning
│   ├── embedder.py         # SentenceTransformer + DistilBART summariser
│   ├── train.py            # MLP definition + training loop
│   ├── train_meta.py       # LightGBM metadata classifier
│   ├── predict.py          # Inference with fallback chain
│   └── ner.py              # SpaCy NER
├── api/
│   └── main.py             # FastAPI (8 routes)
├── ui/
│   └── app.py              # Streamlit (4 tabs)
├── data/                   # CSVs (gitignored)
├── models/                 # Saved model weights (gitignored)
├── .streamlit/
│   └── config.toml         # Upload size config
├── pyproject.toml          # uv project config
├── .python-version         # Python version pin
└── .gitignore
```

---

## Setup

### Requirements
- Python 3.11+
- CUDA-capable GPU recommended (trains on CPU too)
- [uv](https://github.com/astral-sh/uv)

### Install

```bash
git clone https://github.com/NishikVarma/rca_project.git
cd rca_project

uv venv .venv --python 3.11
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac

uv pip install torch --index-url https://download.pytorch.org/whl/cu121
uv pip install sentence-transformers transformers scikit-learn
uv pip install pandas numpy fastapi "uvicorn[standard]" python-multipart
uv pip install streamlit matplotlib requests lightgbm
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

---

## Training

### Option A — Via Streamlit UI (recommended)
1. Start the API and UI (see Running section below)
2. Go to **Company Onboarding** tab
3. Upload your complaints CSV
4. Select text column and department/label column
5. Set epochs and hit **Start Training**

### Option B — CLI

```bash
python -m rca.train \
  --csv data/complaints_clean.csv \
  --text_col "Consumer complaint narrative" \
  --label_col "Issue" \
  --epochs 30 \
  --top_n 20
```

### Train metadata classifier (no-narrative rows)

```bash
python -m rca.train_meta
```

---

## Running

```bash
# Terminal 1 — API
uvicorn api.main:app --reload --port 8000

# Terminal 2 — UI
streamlit run ui/app.py
```

- API: http://localhost:8000
- Swagger docs: http://localhost:8000/docs
- UI: http://localhost:8501

---

## API Routes

| Method | Route | Description |
|---|---|---|
| POST | `/columns` | Upload CSV → get column names for picker |
| POST | `/onboard` | Upload CSV + column names → train model in background |
| GET | `/status` | Poll training progress |
| GET | `/departments` | List departments the model can route to |
| POST | `/predict` | Single complaint → department + confidence + NER |
| POST | `/upload` | Bulk CSV → annotated predictions |
| POST | `/summarize` | Summarise long complaint (DistilBART) |
| GET | `/download` | Download latest batch results CSV |

### Example — single prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "My bank charged me twice for the same transaction and will not refund me.", "extract_ner": true}'
```

---

## Dataset

Trained on the [CFPB Consumer Complaints dataset](https://www.consumerfinance.gov/data-research/consumer-complaints/) — 13.9M real consumer complaints filed with the US Consumer Financial Protection Bureau.

For demo purposes, a 100k balanced sample (5,000 per class, top 20 issue classes) is used for MLP training, and 200k no-narrative rows are used for the metadata classifier.

**The system is designed to be retrained on any company's internal complaint data** — the CFPB dataset is just the demo. Upload your own CSV with complaint text and department labels to train a company-specific model.

---

## Results

| Model | Data used | Accuracy |
|---|---|---|
| MLP (all-mpnet-base-v2 + 3-layer net) | 100k narrative complaints | 63.8% val (20 classes) |
| LightGBM metadata classifier | 200k no-narrative rows | 93.0% val (20 classes) |

The MLP accuracy is limited by semantic overlap between classes (e.g. *"Incorrect information on credit report"* vs *"Incorrect information on your report"*). The metadata classifier achieves higher accuracy because structured fields like `Product` and `Sub-product` are strong deterministic signals for most classes.

---

## Tech Stack

| Component | Technology |
|---|---|
| Embeddings | `sentence-transformers/all-mpnet-base-v2` (768-D) |
| Summarisation | `sshleifer/distilbart-cnn-12-6` |
| MLP | PyTorch |
| Metadata classifier | LightGBM |
| NER | SpaCy `en_core_web_sm` |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Data | Pandas, NumPy, scikit-learn |

---

## Future Scope

- [ ] Confusion matrix per-class breakdown in UI
- [ ] Complaint volume spike detection and alerting
- [ ] BERT/DeBERTa variants for richer embeddings
- [ ] Retraining with incremental new data
- [ ] Docker containerisation
- [ ] API key authentication
- [ ] Power BI REST API integration