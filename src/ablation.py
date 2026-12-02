import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

df = pd.read_pickle("data/feat.pkl")
allc = df.columns.tolist()

vit = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
wc = [c for c in allc if c.endswith(("_mean6", "_min6", "_max6", "_std6", "_d6"))]
vc = vit + wc
labs = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
hs = [c for c in allc if c.endswith("_hs")]
demo = ["Age", "Gender"]
unit = ["Unit1", "Unit2", "HospAdmTime", "ICULOS"]

sets = {
    "vitals": vc,
    "vitals+labs": vc + labs,
    "+demo": vc + labs + demo,
    "+hs": vc + labs + demo + hs,
    "+unit/time": vc + labs + demo + hs + unit,
}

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

for name, cols in sets.items():
    m = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=w, tree_method="hist", n_jobs=-1)
    m.fit(tr[cols], yt)
    pv = m.predict_proba(va[cols])[:, 1]
    pb = m.predict_proba(b[cols])[:, 1]
    print(name, len(cols))
    print("  A val ", round(roc_auc_score(yv, pv), 3), round(average_precision_score(yv, pv), 3))
    print("  B test", round(roc_auc_score(yb, pb), 3), round(average_precision_score(yb, pb), 3))