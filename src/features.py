import pandas as pd

df = pd.read_pickle("data/all.pkl")
df = df.sort_values(["pid", "ICULOS"]).reset_index(drop=True)

base = df.columns[:34].tolist()
vit = base[:8]
pid = df["pid"]

ff = df.groupby("pid")[base].ffill()

hs = {}
for c in base:
    t = df["ICULOS"].where(df[c].notna())
    t = t.groupby(pid).ffill()
    hs[c + "_hs"] = df["ICULOS"] - t
hs = pd.DataFrame(hs)

rl = {}
for c in vit:
    r = ff[c].groupby(pid).rolling(6, min_periods=1)
    rl[c + "_mean6"] = r.mean().reset_index(level=0, drop=True)
    rl[c + "_min6"] = r.min().reset_index(level=0, drop=True)
    rl[c + "_max6"] = r.max().reset_index(level=0, drop=True)
    rl[c + "_std6"] = r.std().reset_index(level=0, drop=True)
    rl[c + "_d6"] = ff[c] - ff[c].groupby(pid).shift(6)
rl = pd.DataFrame(rl)

keep = ["pid", "hosp", "SepsisLabel", "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
feat = pd.concat([df[keep], ff, hs, rl], axis=1)

for c in feat.columns:
    if feat[c].dtype == "float64":
        feat[c] = feat[c].astype("float32")

feat.to_pickle("data/feat.pkl")
print(feat.shape)
print(feat["SepsisLabel"].mean())
print(feat.groupby("hosp")["SepsisLabel"].mean())