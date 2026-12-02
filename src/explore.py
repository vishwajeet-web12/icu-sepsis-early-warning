import glob
import pandas as pd

fa = glob.glob("data/raw/**/training_setA/*.psv", recursive=True)
fb = glob.glob("data/raw/**/training_setB/*.psv", recursive=True)
print(len(fa), len(fb))

df = pd.read_csv(fa[0], sep="|")
print(df.shape)
print(df.columns.tolist())
print(df.head())
print(df["SepsisLabel"].value_counts())