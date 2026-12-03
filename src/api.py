import os
import json
import joblib
import numpy as np
import pandas as pd
import shap
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from xgboost import XGBClassifier
from feats import make_feats, BASE, INFO

here = os.path.dirname(os.path.abspath(__file__))
mdir = os.path.join(here, "..", "models")

meta = json.load(open(os.path.join(mdir, "meta.json")))
cols = meta["cols"]
model = XGBClassifier()
model.load_model(os.path.join(mdir, "xgb_final.json"))
iso = joblib.load(os.path.join(mdir, "calib.joblib"))
expl = shap.TreeExplainer(model)

app = FastAPI(title="ICU Sepsis Early Warning")


class Req(BaseModel):
    rows: List[Dict[str, Optional[float]]]


def level(p):
    if p >= meta["thr98"]:
        return "high"
    if p >= meta["thr95"]:
        return "medium"
    if p >= meta["thr90"]:
        return "watch"
    return "low"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: Req):
    if len(req.rows) == 0:
        raise HTTPException(400, "no rows")
    d = pd.DataFrame(req.rows)
    for c in ["ICULOS", "Age", "Gender"]:
        if c not in d.columns or d[c].isna().any():
            raise HTTPException(400, c + " is required in every row")
    d = d.reindex(columns=BASE + INFO).astype("float64")
    full = make_feats(d)
    f = full[cols].astype("float32")
    p = model.predict_proba(f)[:, 1]
    q = iso.predict(p)
    trend = []
    for i in range(len(f)):
        trend.append({"icu_hour": float(full["ICULOS"].iloc[i]), "score": round(float(p[i]), 4), "risk": round(float(q[i]), 4), "level": level(p[i])})
    last = f.iloc[[len(f) - 1]]
    sv = expl.shap_values(last)[0]
    order = np.argsort(-np.abs(sv))[:5]
    why = []
    for j in order:
        v = last.iloc[0, j]
        why.append({"feature": cols[j], "value": None if np.isnan(v) else round(float(v), 2), "effect": round(float(sv[j]), 3)})
    return {"latest": trend[-1], "trend": trend, "top_factors": why, "disclaimer": "Research prototype trained on public data. Not for clinical use."}