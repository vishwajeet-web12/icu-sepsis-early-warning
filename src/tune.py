import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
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
w = (yt == 0).sum() / (yt == 1).sum()

best = None
for d in [3, 4, 5]:
    for mc in [1, 20]:
        m = XGBClassifier(n_estimators=600, max_depth=d, learning_rate=0.05, min_child_weight=mc, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=w, tree_method="hist", n_jobs=-1, eval_metric="aucpr", early_stopping_rounds=30)
        m.fit(xt, yt, eval_set=[(xv, yv)], verbose=False)
        pv = m.predict_proba(xv)[:, 1]
        ap = average_precision_score(yv, pv)
        print(d, mc, m.best_iteration, round(roc_auc_score(yv, pv), 3), round(ap, 3))
        if best is None or ap > best[0]:
            best = (ap, d, mc, m)

ap, d, mc, m = best
print("chosen", d, mc)
m.save_model("data/xgb_best.json")
yb = b["SepsisLabel"]
pb = m.predict_proba(b[cols])[:, 1]
print("B test", round(roc_auc_score(yb, pb), 3), round(average_precision_score(yb, pb), 3))