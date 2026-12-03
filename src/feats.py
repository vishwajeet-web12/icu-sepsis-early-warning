import pandas as pd

BASE = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
VIT = BASE[:8]
INFO = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]

def make_feats(d):
    d = d.sort_values("ICULOS").reset_index(drop=True)
    ff = d[BASE].ffill()
    out = {}
    for c in INFO:
        out[c] = d[c]
    for c in BASE:
        out[c] = ff[c]
        t = d["ICULOS"].where(d[c].notna()).ffill()
        out[c + "_hs"] = d["ICULOS"] - t
    for c in VIT:
        r = ff[c].rolling(6, min_periods=1)
        out[c + "_mean6"] = r.mean()
        out[c + "_min6"] = r.min()
        out[c + "_max6"] = r.max()
        out[c + "_std6"] = r.std()
        out[c + "_d6"] = ff[c] - ff[c].shift(6)
    return pd.DataFrame(out)