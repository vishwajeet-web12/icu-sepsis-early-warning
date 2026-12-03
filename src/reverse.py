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
i1, i2 = next(gs.split(b, groups=b["pid"]))
tr = b.iloc[i1]
va = b.iloc[i2]
yt = tr["SepsisLabel"]
yv = va["SepsisLabel"]
w = (yt == 0).sum() / (yt == 1).sum()

m = XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=w, tree_method="hist", n_jobs=-1, eval_metric="aucpr", early_stopping_rounds=30)
m.fit(tr[cols], yt, eval_set=[(va[cols], yv)], verbose=False)
k = m.best_iteration + 1
print("trees", k)

xg = XGBClassifier(n_estimators=k, max_depth=5, learning_rate=0.05, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=w, tree_method="hist", n_jobs=-1)
xg.fit(tr[cols], yt)

lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced"))
lr.fit(tr[cols], yt)


def qs(d):
    return ((d["Resp"] >= 22).astype(int) + (d["SBP"] <= 100).astype(int)).values


def ci(v):
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def run(name, d, reps=100):
    y = d["SepsisLabel"].values
    sc = {"XGBoost": xg.predict_proba(d[cols])[:, 1], "LogReg": lr.predict_proba(d[cols])[:, 1], "qSOFA-like": qs(d)}
    _, start, cnt = np.unique(d["pid"].values, return_index=True, return_counts=True)
    rng = np.random.default_rng(0)
    res = {k2: [] for k2 in sc}
    for _ in range(reps):
        pick = rng.integers(0, len(start), len(start))
        idx = np.concatenate([np.arange(start[i], start[i] + cnt[i]) for i in pick])
        yy = y[idx]
        for k2, s in sc.items():
            res[k2].append((roc_auc_score(yy, s[idx]), average_precision_score(yy, s[idx])))
    print(name, "base rate", round(y.mean(), 4))
    for k2, s in sc.items():
        r = np.array(res[k2])
        print(" ", k2, "AUROC", round(roc_auc_score(y, s), 3), ci(r[:, 0]), "AUPRC", round(average_precision_score(y, s), 3), ci(r[:, 1]))
    d1 = np.array(res["XGBoost"]) - np.array(res["LogReg"])
    print("  XGBoost minus LogReg  AUROC diff", ci(d1[:, 0]), "AUPRC diff", ci(d1[:, 1]))


run("B val (internal)", va)
run("A test (external)", a)