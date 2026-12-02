import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score
from xgboost import XGBClassifier

df = pd.read_pickle("data/feat.pkl")
cols = [c for c in df.columns if c not in ["pid", "hosp", "SepsisLabel"]]
a = df[df["hosp"] == "A"]
b = df[df["hosp"] == "B"].copy()
gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
i1, i2 = next(gs.split(a, groups=a["pid"]))
va = a.iloc[i2].copy()

m = XGBClassifier()
m.load_model("data/xgb_final.json")
va["p"] = m.predict_proba(va[cols])[:, 1]
b["p"] = m.predict_proba(b[cols])[:, 1]

g2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=7)
j1, j2 = next(g2.split(va, groups=va["pid"]))
c1 = va.iloc[j1]
c2 = va.iloc[j2].copy()

iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
iso.fit(c1["p"], c1["SepsisLabel"])
c2["q"] = iso.predict(c2["p"])
b["q"] = iso.predict(b["p"])

for name, d in [("A holdout half", c2), ("B test", b)]:
    y = d["SepsisLabel"]
    base = y.mean() * (1 - y.mean())
    print(name)
    print("  base rate", round(y.mean(), 4), "brier of constant", round(base, 5))
    print("  brier raw", round(brier_score_loss(y, d["p"]), 5), "calibrated", round(brier_score_loss(y, d["q"]), 5))
    print("  AUROC raw", round(roc_auc_score(y, d["p"]), 3), "calibrated", round(roc_auc_score(y, d["q"]), 3))
    print("  mean calibrated risk", round(d["q"].mean(), 4))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for k, (name, d) in enumerate([("A holdout half", c2), ("B test", b)]):
    fo, mp = calibration_curve(d["SepsisLabel"], d["q"], n_bins=10, strategy="quantile")
    ax[k].plot(mp, fo, marker="o")
    top = max(mp.max(), fo.max())
    ax[k].plot([0, top], [0, top], linestyle="--")
    ax[k].set_title(name)
    ax[k].set_xlabel("predicted risk")
    ax[k].set_ylabel("observed rate")
plt.tight_layout()
plt.savefig("figs/calibration.png", dpi=150)

thr = va[va["SepsisLabel"] == 0]["p"].quantile(0.95)
print("threshold", round(thr, 3))

def sub(d, name):
    d = d.copy()
    d["ageg"] = pd.cut(d["Age"], [0, 40, 65, 200], labels=["<40", "40-65", "65+"], right=False)
    print(name)
    for col in ["ageg", "Gender"]:
        for k, s in d.groupby(col, observed=True):
            y = s["SepsisLabel"]
            if y.nunique() < 2:
                continue
            rec = ((s["p"] >= thr) & (y == 1)).sum() / (y == 1).sum()
            fpr = ((s["p"] >= thr) & (y == 0)).sum() / (y == 0).sum()
            print(" ", col, k, "pts", s["pid"].nunique(), "base", round(y.mean(), 4), "AUROC", round(roc_auc_score(y, s["p"]), 3), "AUPRC", round(average_precision_score(y, s["p"]), 3), "recall", round(rec, 3), "fpr", round(fpr, 3))

sub(va, "A val")
sub(b, "B test")