"""
train_meta.py
-------------
Trains a LightGBM classifier on metadata columns (no narrative needed).
Uses the no-narrative rows — the 73% of data the MLP cannot touch.

Usage
-----
    python -m rca.train_meta
"""

import pickle
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

META_CSV     = Path("data/complaints_meta.csv")
MODELS_DIR   = Path("models")
META_MODEL   = MODELS_DIR / "meta_classifier.pkl"
META_ENCODER = MODELS_DIR / "meta_label_encoder.pkl"
META_COLS    = MODELS_DIR / "meta_columns.pkl"

MODELS_DIR.mkdir(exist_ok=True)

if not META_CSV.exists():
    raise FileNotFoundError(f"Missing {META_CSV}. Run data preparation first.")

print(f"[train_meta] Loading {META_CSV} ...")
df = pd.read_csv(META_CSV)

feature_cols = [c for c in df.columns if c.lower() != "issue"]
print(f"[train_meta] Features : {feature_cols}")
print(f"[train_meta] Rows     : {len(df):,}  |  Classes: {df['Issue'].nunique()}")

# Encode features
oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X  = oe.fit_transform(df[feature_cols].astype(str))

# Encode labels
le = LabelEncoder()
y  = le.fit_transform(df["Issue"])

X_tr, X_val, y_tr, y_val = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

print("[train_meta] Training LightGBM classifier ...")
clf = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=63,
    n_jobs=-1,          # use all CPU cores
    random_state=42,
    verbose=-1,         # suppress LightGBM output spam
)
clf.fit(
    X_tr, y_tr,
    eval_set=[(X_val, y_val)],
)

preds = clf.predict(X_val)
print("\n[train_meta] Classification report:")
print(classification_report(y_val, preds, target_names=le.classes_))

# Save
with open(META_MODEL,   "wb") as f: pickle.dump(clf, f)
with open(META_ENCODER, "wb") as f: pickle.dump(le,  f)
with open(META_COLS,    "wb") as f:
    pickle.dump({"feature_cols": feature_cols, "ordinal_encoder": oe}, f)

print(f"\n[train_meta] Saved to {MODELS_DIR}/")