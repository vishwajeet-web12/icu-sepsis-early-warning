import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

df = pd.read_pickle("data/feat.pkl")
cols = [c for c in df.columns if c not in ["pid", "hosp", "SepsisLabel"]]

a = df[df["hosp"] == "A"]
b = df[df["hosp"] == "B"]

gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
i1, i2 = next(gs.split(a, groups=a["pid"]))
tr = a.iloc[i1]
va = a.iloc[i2]

xt, yt = tr[cols], tr["SepsisLabel"]
xv, yv = va[cols], va["SepsisLabel"]
xb, yb = b[cols], b["SepsisLabel"]

def show(name, m):
    pv = m.predict_proba(xv)[:, 1]
    pb = m.predict_proba(xb)[:, 1]
    print(name)
    print("A val  AUROC", round(roc_auc_score(yv, pv), 3), "AUPRC", round(average_precision_score(yv, pv), 3))
    print("B test AUROC", round(roc_auc_score(yb, pb), 3), "AUPRC", round(average_precision_score(yb, pb), 3))

print("base rate A val", round(yv.mean(), 4), "B test", round(yb.mean(), 4))

lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced"))
lr.fit(xt, yt)
show("LogReg", lr)

w = (yt == 0).sum() / (yt == 1).sum()
xg = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=w, tree_method="hist", n_jobs=-1, eval_metric="aucpr")
xg.fit(xt, yt)
show("XGBoost", xg)