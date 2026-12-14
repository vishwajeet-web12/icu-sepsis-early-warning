import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

df = pd.read_pickle("data/feat.pkl")
meta = json.load(open("models/meta.json"))
cols = meta["cols"]
a = df[df["hosp"] == "A"]
b = df[df["hosp"] == "B"].copy()
gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
i1, i2 = next(gs.split(a, groups=a["pid"]))
va = a.iloc[i2].copy()

m = XGBClassifier()
m.load_model("models/xgb_final.json")
iso = joblib.load("models/calib.joblib")
for d in [va, b]:
    d["p"] = m.predict_proba(d[cols])[:, 1]
    d["q"] = iso.predict(d["p"])


def rep(name, d):
    g = d.groupby("pid")
    sick = g["SepsisLabel"].max() == 1
    mx = g["p"].max()
    mq = g["q"].max()
    print(name, "patients", len(sick), "septic", int(sick.sum()))
    print("  mean calibrated risk per hour", round(d["q"].mean(), 4), "observed rate", round(d["SepsisLabel"].mean(), 4))
    for nm, thr in [("watch", meta["thr90"]), ("medium", meta["thr95"]), ("high", meta["thr98"])]:
        print("  ", nm, "threshold", round(thr, 3), "| septic ever alerted", round((mx[sick] >= thr).mean(), 3), "| non-septic ever alerted", round((mx[~sick] >= thr).mean(), 3))
    print("  highest calibrated risk reached, median: septic", round(mq[sick].median(), 3), "non-septic", round(mq[~sick].median(), 3))
    print("  highest calibrated risk reached, 90th percentile: septic", round(mq[sick].quantile(0.9), 3), "non-septic", round(mq[~sick].quantile(0.9), 3))
    print("  patients whose risk ever reached 10 percent: septic", round((mq[sick] >= 0.10).mean(), 3), "non-septic", round((mq[~sick] >= 0.10).mean(), 3))


rep("A val", va)
rep("B", b)