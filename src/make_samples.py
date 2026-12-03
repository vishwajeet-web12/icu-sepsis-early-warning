import json
import pandas as pd
from feats import BASE, INFO

raw = pd.read_pickle("data/all.pkl")
b = raw[raw["hosp"] == "B"]
n = b.groupby("pid").size()
sick = b.groupby("pid")["SepsisLabel"].max()
ok = n[(n >= 40) & (n <= 100)].index
s = [p for p in ok if sick[p] == 1]
h = [p for p in ok if sick[p] == 0]
pick = pd.Series(s).sample(3, random_state=5).tolist() + pd.Series(h).sample(3, random_state=5).tolist()
pick = pd.Series(pick).sample(6, random_state=9).tolist()

out = {}
for p in pick:
    d = b[b["pid"] == p].sort_values("ICULOS")
    x = d[BASE + INFO]
    x = x.astype(object).where(x.notna(), None)
    septic = bool(sick[p] == 1)
    fl = float(d[d["SepsisLabel"] == 1]["ICULOS"].min()) if septic else None
    out["Patient " + p] = {"septic": septic, "first_label": fl, "rows": x.to_dict("records")}

json.dump(out, open("samples.json", "w"))
print(list(out.keys()))