import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

df = pd.read_pickle("data/feat.pkl")
cols = [c for c in df.columns if c not in ["pid", "hosp", "SepsisLabel"]]

a = df[df["hosp"] == "A"]
b = df[df["hosp"] == "B"].copy()
gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
i1, i2 = next(gs.split(a, groups=a["pid"]))
va = a.iloc[i2].copy()

m = XGBClassifier()
m.load_model("data/xgb_best.json")
va["p"] = m.predict_proba(va[cols])[:, 1]
b["p"] = m.predict_proba(b[cols])[:, 1]

def report(d, thr):
    first = d[d["SepsisLabel"] == 1].groupby("pid")["ICULOS"].min()
    al = d[d["p"] >= thr].groupby("pid")["ICULOS"].min()
    sick = first.index
    hit = sick.isin(al.index)
    lead = first[hit] - al[sick[hit]]
    neg = d[~d["pid"].isin(sick)]
    nids = neg["pid"].unique()
    fa = np.isin(nids, al.index).mean()
    ah = (neg["p"] >= thr).mean() * 24
    print("  septic patients alerted", round(hit.mean(), 3))
    print("  median hours of first alert before first positive label", lead.median())
    print("  non-septic patients with any alert", round(fa, 3))
    print("  alert hours per 24h in non-septic stays", round(ah, 2))

neg_a = va[va["SepsisLabel"] == 0]["p"]
for sp in [0.90, 0.95, 0.98]:
    thr = neg_a.quantile(sp)
    print("threshold at row specificity", sp, "=", round(thr, 3))
    print(" A val")
    report(va, thr)
    print(" B test")
    report(b, thr)