from typing import Dict

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

artifact = joblib.load("fraud_model.joblib")
model        = artifact["model"]
scaler       = artifact["scaler"]
FEATURE_COLS = artifact["feature_cols"]
V_COLS       = artifact["v_cols"]
THRESHOLD    = artifact["threshold"]


def build_features(df_raw):
    out = pd.DataFrame(index=df_raw.index)
    for c in V_COLS:
        out[c] = df_raw[c].values
    out["Amount_log"] = np.log1p(df_raw["Amount"].values)
    scaled = scaler.transform(df_raw[["Amount", "Time"]])
    out["Amount_scaled"] = scaled[:, 0]
    out["Time_scaled"]   = scaled[:, 1]
    out["Hour"] = (df_raw["Time"].values // 3600) % 24
    return out[FEATURE_COLS]


app = FastAPI(title="Credit Card Fraud Detection API")


class Transaction(BaseModel):
    # Must contain: Time, Amount, V1..V28
    features: Dict[str, float]


@app.get("/")
def health():
    return {"status": "ok", "threshold": THRESHOLD}


@app.post("/predict")
def predict(txn: Transaction):
    row = pd.DataFrame([txn.features])
    X = build_features(row)
    proba = float(model.predict_proba(X)[:, 1][0])
    return {
        "fraud_probability": proba,
        "is_fraud": bool(proba >= THRESHOLD),
        "threshold": THRESHOLD,
    }
