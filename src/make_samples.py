import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier
from feats import BASE, INFO

meta = json.load(open("models/meta.json"))
cols = meta["cols"]
t90 = meta["thr90"]
t95 = meta["thr95"]
t98 = meta["thr98"]

f = pd.read_pickle("data/feat.pkl")
raw = pd.read_pickle("data/all.pkl")
m = XGBClassifier()
m.load_model("models/xgb_final.json")

a = f[f["hosp"] == "A"]
gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
i1, i2 = next(gs.split(a, groups=a["pid"]))
va = a.iloc[i2].copy()
b = f[f["hosp"] == "B"].copy()


def stats(d):
    d["p"] = m.predict_proba(d[cols])[:, 1]
    g = d.groupby("pid")
    return pd.DataFrame({"sick": g["SepsisLabel"].max() == 1, "mx": g["p"].max(), "n": g.size()})


sa = stats(va)
sb = stats(b)
rng = np.random.default_rng(11)


def choose(s, cond, label):
    ok = s[cond & (s["n"] >= 40) & (s["n"] <= 100)].index.tolist()
    if len(ok) == 0:
        print("none for", label)
        return None
    return str(rng.choice(ok))


plan = [
    (sa, "A", sa["sick"] & (sa["mx"] >= t98), "Septic, and the high alert fires"),
    (sa, "A", sa["sick"] & (sa["mx"] < t90), "Septic, but it never reaches even the watch level"),
    (sa, "A", (~sa["sick"]) & (sa["mx"] < t90), "No sepsis, and it stays quiet"),
    (sa, "A", (~sa["sick"]) & (sa["mx"] >= t95), "No sepsis, but a false alarm"),
    (sb, "B", sb["sick"] & (sb["mx"] >= t95), "Septic, and the medium or high alert fires"),
    (sb, "B", sb["sick"] & (sb["mx"] < t90), "Septic, but it never reaches even the watch level"),
]

chosen = []
for s, h, cond, story in plan:
    p = choose(s, cond, story)
    if p is not None:
        chosen.append((p, h, story))

out = {}
for k in rng.permutation(len(chosen)):
    p, h, story = chosen[k]
    d = raw[raw["pid"] == p].sort_values("ICULOS")
    x = d[BASE + INFO]
    x = x.astype(object).where(x.notna(), None)
    septic = bool(d["SepsisLabel"].max() == 1)
    fl = float(d[d["SepsisLabel"] == 1]["ICULOS"].min()) if septic else None
    out["Patient " + p] = {"septic": septic, "first_label": fl, "hosp": h, "story": story + ".", "rows": x.to_dict("records")}

json.dump(out, open("samples.json", "w"))
print([(k, v["hosp"], v["story"]) for k, v in out.items()])
print("done")