import json
import numpy as np
import pandas as pd
from feats import make_feats

cols = json.load(open("models/meta.json"))["cols"]
raw = pd.read_pickle("data/all.pkl")
feat = pd.read_pickle("data/feat.pkl")

ids = raw["pid"].drop_duplicates().sample(150, random_state=3).tolist()
bad = 0
for p in ids:
    r = raw[raw["pid"] == p]
    a = make_feats(r)[cols].astype("float32").values
    b = feat[feat["pid"] == p][cols].astype("float32").values
    if a.shape != b.shape or not np.allclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True):
        bad += 1
        print("mismatch", p)

print("checked", len(ids), "mismatches", bad)