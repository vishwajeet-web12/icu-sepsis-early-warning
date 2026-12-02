import os
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

df = pd.read_pickle("data/feat.pkl")
cols = [c for c in df.columns if c not in ["pid", "hosp", "SepsisLabel"]]
unit = ["Unit1", "Unit2", "HospAdmTime", "ICULOS"]
cols2 = [c for c in cols if c not in unit]

a = df[df["hosp"] == "A"]
b = df[df["hosp"] == "B"]
gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
i1, i2 = next(gs.split(a, groups=a["pid"]))
tr = a.iloc[i1]
va = a.iloc[i2]
yt = tr["SepsisLabel"]
yv = va["SepsisLabel"]
yb = b["SepsisLabel"]
w = (yt == 0).sum() / (yt == 1).sum()

m0 = XGBClassifier()
m0.load_model("data/xgb_best.json")
print("saved model A val AUROC", round(roc_auc_score(yv, m0.predict_proba(va[cols])[:, 1]), 3))

def build():
    return XGBClassifier(n_estimators=131, max_depth=5, learning_rate=0.05, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=w, tree_method="hist", n_jobs=-1)

def show(name, m, c):
    pv = m.predict_proba(va[c])[:, 1]
    pb = m.predict_proba(b[c])[:, 1]
    print(name, len(c))
    print("  A val ", round(roc_auc_score(yv, pv), 3), round(average_precision_score(yv, pv), 3))
    print("  B test", round(roc_auc_score(yb, pb), 3), round(average_precision_score(yb, pb), 3))

m1 = build()
m1.fit(tr[cols], yt)
m1.save_model("data/xgb_final.json")
show("all features", m1, cols)

m2 = build()
m2.fit(tr[cols2], yt)
show("without unit and time features", m2, cols2)

xs = va[cols].sample(5000, random_state=1)
sv = shap.TreeExplainer(m1).shap_values(xs)
imp = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
print(imp.head(15).round(4))

os.makedirs("figs", exist_ok=True)
shap.summary_plot(sv, xs, plot_type="bar", max_display=15, show=False)
plt.tight_layout()
plt.savefig("figs/shap_bar.png", dpi=150)