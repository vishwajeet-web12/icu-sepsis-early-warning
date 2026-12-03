import os
import sys
import json
import requests
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import BASE, INFO

st.set_page_config(page_title="ICU Sepsis Early Warning", layout="wide")
st.title("ICU Sepsis Early Warning")
st.caption("Research prototype trained on public PhysioNet/CinC 2019 data. Not for clinical use.")

samples = json.load(open("samples.json"))
meta = json.load(open("models/meta.json"))
api = st.sidebar.text_input("API address", "http://127.0.0.1:8000")
icons = {"low": "🟢", "watch": "🟡", "medium": "🟠", "high": "🔴"}


def render(rows, h, marker):
    try:
        r = requests.post(api + "/predict", json={"rows": rows[:h]}, timeout=60)
    except Exception:
        st.error("Cannot reach the API. Start it with: uvicorn --app-dir src api:app")
        return
    if r.status_code != 200:
        st.error(r.text)
        return

    out = r.json()
    last = out["latest"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alert level", icons[last["level"]] + " " + last["level"])
    c2.metric("Estimated risk this hour", str(round(last["risk"] * 100, 1)) + "%")
    c3.metric("Model score", round(last["score"], 3))
    c4.metric("ICU hour", int(last["icu_hour"]))

    t = pd.DataFrame(out["trend"])
    left, right = st.columns(2)

    with left:
        st.subheader("Model score over the stay")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(t["icu_hour"], t["score"])
        ax.axhline(meta["thr90"], linestyle="--", color="gold")
        ax.axhline(meta["thr95"], linestyle="--", color="orange")
        ax.axhline(meta["thr98"], linestyle="--", color="red")
        if marker is not None:
            ax.axvline(marker, linestyle=":", color="black")
        ax.set_ylim(0, 1)
        ax.set_xlabel("ICU hour")
        ax.set_ylabel("score")
        st.pyplot(fig)
        st.caption("Dashed lines: watch, medium and high alert thresholds. Dotted black line: where the sepsis label starts (sample patients only, when revealed).")

    with right:
        st.subheader("Estimated risk per hour")
        st.line_chart(t.set_index("icu_hour")["risk"])
        st.caption("Calibrated probability. Calibrated on hospital A, so it underestimates risk at other hospitals.")

    f = pd.DataFrame(out["top_factors"])
    f["direction"] = ["raises risk" if x > 0 else "lowers risk" for x in f["effect"]]
    st.subheader("Top factors for the latest hour")
    st.bar_chart(f.set_index("feature")["effect"])
    st.dataframe(f, hide_index=True)
    st.caption("Effect is in model log-odds units. Positive pushes risk up. Features ending in _hs are hours since last measured, _6 features are 6-hour window statistics.")
    st.info(out["disclaimer"])


tab1, tab2 = st.tabs(["Sample patients", "Upload your own data"])

with tab1:
    pick = st.selectbox("Patient", list(samples.keys()))
    rows = samples[pick]["rows"]
    h = st.slider("Hours of data available", 6, len(rows), len(rows), key="s1")
    st.caption("Move the slider to replay the stay as if monitoring live.")
    show = st.checkbox("Reveal what happened in the dataset")
    septic = samples[pick]["septic"]
    marker = None
    if show:
        if septic:
            marker = samples[pick]["first_label"]
            st.write("Sepsis label starts at ICU hour", marker)
        else:
            st.write("No sepsis label in this stay")
    render(rows, h, marker)

with tab2:
    st.warning("Do not upload real patient information. This is a research demo.")
    st.write("Upload one patient's stay as a CSV or PSV file, with one row per ICU hour. ICULOS (the hour number), Age and Gender are required. Any other column from the template can be left empty.")

    t = pd.DataFrame({"ICULOS": [1, 2, 3], "Age": [60, 60, 60], "Gender": [0, 0, 0]})
    t = t.reindex(columns=BASE + INFO)
    st.download_button("Download template CSV", t.to_csv(index=False), file_name="template.csv")

    up = st.file_uploader("Upload patient file", type=["csv", "psv", "txt"])
    if up is not None:
        d = None
        try:
            d = pd.read_csv(up, sep=None, engine="python")
        except Exception:
            st.error("Could not read this file. Use a CSV or PSV file with a header row.")
        if d is not None:
            miss = [c for c in ["ICULOS", "Age", "Gender"] if c not in d.columns]
            if len(miss) > 0:
                st.error("Missing required columns: " + ", ".join(miss))
            else:
                known = [c for c in BASE + INFO if c in d.columns]
                st.write("Recognised", len(known), "of", len(BASE + INFO), "model columns. Other columns are ignored.")
                x = d.reindex(columns=BASE + INFO)
                for c in x.columns:
                    x[c] = pd.to_numeric(x[c], errors="coerce")
                x = x.sort_values("ICULOS")
                x["Age"] = x["Age"].ffill().bfill()
                x["Gender"] = x["Gender"].ffill().bfill()
                if x[["ICULOS", "Age", "Gender"]].isna().any().any():
                    st.error("ICULOS, Age and Gender must have numeric values.")
                else:
                    with st.expander("Preview of the data sent to the model"):
                        st.dataframe(x, hide_index=True)
                    x = x.astype(object).where(x.notna(), None)
                    rows2 = x.to_dict("records")
                    n = len(rows2)
                    h2 = n
                    if n > 6:
                        h2 = st.slider("Hours of data available", 6, n, n, key="s2")
                    render(rows2, h2, None)