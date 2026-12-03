import json
import pandas as pd
from feats import BASE, INFO

raw = pd.read_pickle("data/all.pkl")
n = raw.groupby("pid").size()
sick = raw.groupby("pid")["SepsisLabel"].max()
ids = [p for p in n.index if sick[p] == 1 and 40 <= n[p] <= 70]
p = ids[0]
d = raw[raw["pid"] == p][BASE + INFO]
d = d.astype(object).where(d.notna(), None)
json.dump({"rows": d.to_dict("records")}, open("sample.json", "w"))
print(p, len(d))