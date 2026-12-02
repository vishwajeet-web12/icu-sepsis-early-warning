import glob
import os
import pandas as pd

rows = []
for h in ["A", "B"]:
    files = glob.glob("data/raw/**/training_set" + h + "/*.psv", recursive=True)
    for f in files:
        d = pd.read_csv(f, sep="|")
        d["pid"] = os.path.basename(f).replace(".psv", "")
        d["hosp"] = h
        rows.append(d)

df = pd.concat(rows, ignore_index=True)
df.to_pickle("data/all.pkl")

print(df.shape)
print(df.groupby("hosp")["pid"].nunique())

g = df.groupby("pid")["SepsisLabel"].max()
print(g.value_counts())

x = df.groupby(["hosp", "pid"])["SepsisLabel"].max().reset_index()
print(x.groupby("hosp")["SepsisLabel"].mean())

lens = df.groupby("pid").size()
print(lens.describe())

print(df.isna().mean().sort_values(ascending=False).head(15).round(2))

sp = g[g == 1].index[0]
p = df[df["pid"] == sp][["ICULOS", "HR", "Temp", "SepsisLabel"]]
first = p[p["SepsisLabel"] == 1]["ICULOS"].min()
print(sp, first)
print(p[(p["ICULOS"] >= first - 3) & (p["ICULOS"] <= first + 3)])