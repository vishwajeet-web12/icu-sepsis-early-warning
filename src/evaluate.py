import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

df = pd.read_pickle("data/feat.pkl")
cols = json.load(open("models/meta.json"))["cols"]

a = df[df["hosp"] == "A"]
b = df[df["hosp"] == "B"]
gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
i1, i2 = next(gs.split(a, groups=a["pid"]))
tr = a.iloc[i1]
va = a.iloc[i2]

xg = XGBClassifier()
xg.load_model("models/xgb_final.json")

lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced"))
lr.fit(tr[cols], tr["SepsisLabel"])


def qs(d):
    return ((d["Resp"] >= 22).astype(int) + (d["SBP"] <= 100).astype(int)).values


def ci(v):
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def run(name, d, reps=100):
    y = d["SepsisLabel"].values
    sc = {"XGBoost": xg.predict_proba(d[cols])[:, 1], "LogReg": lr.predict_proba(d[cols])[:, 1], "qSOFA-like": qs(d)}
    _, start, cnt = np.unique(d["pid"].values, return_index=True, return_counts=True)
    rng = np.random.default_rng(0)
    res = {k: [] for k in sc}
    for _ in range(reps):
        pick = rng.integers(0, len(start), len(start))
        idx = np.concatenate([np.arange(start[i], start[i] + cnt[i]) for i in pick])
        yy = y[idx]
        for k, s in sc.items():
            res[k].append((roc_auc_score(yy, s[idx]), average_precision_score(yy, s[idx])))
    print(name)
    for k, s in sc.items():
        r = np.array(res[k])
        print(" ", k, "AUROC", round(roc_auc_score(y, s), 3), ci(r[:, 0]), "AUPRC", round(average_precision_score(y, s), 3), ci(r[:, 1]))
    d1 = np.array(res["XGBoost"]) - np.array(res["LogReg"])
    print("  XGBoost minus LogReg  AUROC diff", ci(d1[:, 0]), "AUPRC diff", ci(d1[:, 1]))


run("A val", va)
run("B test", b)