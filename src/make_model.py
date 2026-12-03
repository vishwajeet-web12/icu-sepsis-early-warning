import json
import joblib
import shutil
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier

df = pd.read_pickle("data/feat.pkl")
cols = [c for c in df.columns if c not in ["pid", "hosp", "SepsisLabel"]]
a = df[df["hosp"] == "A"]
gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
i1, i2 = next(gs.split(a, groups=a["pid"]))
va = a.iloc[i2].copy()

m = XGBClassifier()
m.load_model("data/xgb_final.json")
va["p"] = m.predict_proba(va[cols])[:, 1]

g2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=7)
j1, j2 = next(g2.split(va, groups=va["pid"]))
c1 = va.iloc[j1]

iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
iso.fit(c1["p"], c1["SepsisLabel"])

neg = va[va["SepsisLabel"] == 0]["p"]
meta = {"cols": cols, "thr90": float(neg.quantile(0.90)), "thr95": float(neg.quantile(0.95)), "thr98": float(neg.quantile(0.98))}

shutil.copy("data/xgb_final.json", "models/xgb_final.json")
joblib.dump(iso, "models/calib.joblib")
with open("models/meta.json", "w") as f:
    json.dump(meta, f)

print(meta["thr90"], meta["thr95"], meta["thr98"])
print(len(cols))