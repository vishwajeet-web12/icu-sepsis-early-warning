import os
import json
import shutil
import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

if not os.path.exists("models/xgb_full.json"):
    shutil.copy("models/xgb_final.json", "models/xgb_full.json")
    shutil.copy("models/calib.joblib", "models/calib_full.joblib")
    shutil.copy("models/meta.json", "models/meta_full.json")

df = pd.read_pickle("data/feat.pkl")
drop = ["pid", "hosp", "SepsisLabel", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
cols = [c for c in df.columns if c not in drop]

a = df[df["hosp"] == "A"]
b = df[df["hosp"] == "B"].copy()
gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
i1, i2 = next(gs.split(a, groups=a["pid"]))
tr = a.iloc[i1]
va = a.iloc[i2].copy()
yt = tr["SepsisLabel"]
yv = va["SepsisLabel"]
yb = b["SepsisLabel"]
w = (yt == 0).sum() / (yt == 1).sum()

m = XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=w, tree_method="hist", n_jobs=-1, eval_metric="aucpr", early_stopping_rounds=30)
m.fit(tr[cols], yt, eval_set=[(va[cols], yv)], verbose=False)
k = m.best_iteration + 1
print("trees", k)

m2 = XGBClassifier(n_estimators=k, max_depth=5, learning_rate=0.05, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=w, tree_method="hist", n_jobs=-1)
m2.fit(tr[cols], yt)

va["p"] = m2.predict_proba(va[cols])[:, 1]
b["p"] = m2.predict_proba(b[cols])[:, 1]

g2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=7)
j1, j2 = next(g2.split(va, groups=va["pid"]))
c1 = va.iloc[j1]
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
iso.fit(c1["p"], c1["SepsisLabel"])

neg = va[va["SepsisLabel"] == 0]["p"]
meta = {"cols": cols, "thr90": float(neg.quantile(0.90)), "thr95": float(neg.quantile(0.95)), "thr98": float(neg.quantile(0.98))}

m2.save_model("models/xgb_final.json")
joblib.dump(iso, "models/calib.joblib")
with open("models/meta.json", "w") as f:
    json.dump(meta, f)

print("features", len(cols))
print("thresholds", round(meta["thr90"], 3), round(meta["thr95"], 3), round(meta["thr98"], 3))
print("A val  AUROC", round(roc_auc_score(yv, va["p"]), 3), "AUPRC", round(average_precision_score(yv, va["p"]), 3))
print("B test AUROC", round(roc_auc_score(yb, b["p"]), 3), "AUPRC", round(average_precision_score(yb, b["p"]), 3))