import os
import sys
import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from feats import BASE, INFO
from predictor import predict_rows, meta

st.set_page_config(page_title="ICU Sepsis Early Warning", layout="wide")
st.title("ICU Sepsis Early Warning")
st.caption("Research prototype trained on public PhysioNet/CinC 2019 data. Not for clinical use.")

samples = json.load(open(os.path.join(here, "..", "samples.json")))
icons = {"low": "🟢", "watch": "🟡", "medium": "🟠", "high": "🔴"}
AVG = 0.018


def render(rows, h, marker):
    try:
        out = predict_rows(rows[:h])
    except ValueError as e:
        st.error(str(e))
        return

    last = out["latest"]
    t = pd.DataFrame(out["trend"])
    pk = t.loc[t["risk"].idxmax()]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alert level now", icons[last["level"]] + " " + last["level"])
    c2.metric("Estimated risk this hour", str(round(last["risk"] * 100, 1)) + "%")
    c3.metric("Highest risk so far", str(round(pk["risk"] * 100, 1)) + "%")
    c4.metric("ICU hour", int(last["icu_hour"]))
    st.caption("The average ICU hour in this dataset has a risk of about 1.8%. This hour is " + str(round(last["risk"] / AVG, 1)) + " times that. The peak so far (ICU hour " + str(int(pk["icu_hour"])) + ") is " + str(round(pk["risk"] / AVG, 1)) + " times that.")
    st.info("Why the percentages look small: only about 1.8% of ICU hours here are labeled sepsis, so even a patient who triggers an alert rarely shows a risk above 50%. Compare a number with the average hour, not with 100%.")

    left, right = st.columns(2)
    with left:
        st.subheader("Model score over the stay")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(t["icu_hour"], t["score"])
        ax.axhline(meta["thr90"], linestyle="--", color="gold")
        ax.axhline(meta["thr95"], linestyle="--", color="orange")
        ax.axhline(meta["thr98"], linestyle="--", color="red")
        x0 = float(t["icu_hour"].min())
        ax.text(x0, meta["thr90"] + 0.01, "watch", fontsize=8)
        ax.text(x0, meta["thr95"] + 0.01, "medium", fontsize=8)
        ax.text(x0, meta["thr98"] + 0.01, "high", fontsize=8)
        if marker is not None:
            ax.axvline(marker, linestyle=":", color="black")
        ax.set_ylim(0, 1)
        ax.set_xlabel("ICU hour")
        ax.set_ylabel("score")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Dashed lines are the watch, medium and high alert levels. The dotted black line marks where the sepsis label starts (sample patients only, when revealed).")

    with right:
        st.subheader("Estimated risk per hour")
        st.line_chart(t.set_index("icu_hour")["risk"])
        st.caption("Calibrated on hospital A, so it underestimates risk at other hospitals.")

    f = pd.DataFrame(out["top_factors"])
    f["direction"] = ["raises risk" if x > 0 else "lowers risk" for x in f["effect"]]
    st.subheader("Top factors for the latest hour")
    st.bar_chart(f.set_index("feature")["effect"])
    st.dataframe(f, hide_index=True)
    st.caption("Effect is in model log-odds units. Positive pushes risk up. Features ending in _hs are hours since last measured, _6 features are 6-hour window statistics.")
    st.info(out["disclaimer"])


tab1, tab2, tab3 = st.tabs(["Sample patients", "Upload your own data", "How well does it work?"])

with tab1:
    pick = st.selectbox("Patient", list(samples.keys()))
    s = samples[pick]
    rows = s["rows"]
    h = st.slider("Hours of data available", 6, len(rows), len(rows), key="s1")
    st.caption("Move the slider to replay the stay as if monitoring live. The six samples mix both hospitals and include misses and false alarms.")
    show = st.checkbox("Reveal what happened in the dataset")
    marker = None
    if show:
        st.write("Hospital " + s["hosp"] + ". " + s["story"])
        if s["septic"]:
            marker = s["first_label"]
    render(rows, h, marker)

with tab2:
    st.warning("Do not upload real patient information. This is a research demo.")
    st.write("Upload one patient's stay as a CSV or PSV file, with one row per ICU hour. ICULOS (the hour number), Age and Gender are required. Any other column from the template can be left empty.")

    t0 = pd.DataFrame({"ICULOS": [1, 2, 3], "Age": [60, 60, 60], "Gender": [0, 0, 0]})
    t0 = t0.reindex(columns=BASE + INFO)
    st.download_button("Download template CSV", t0.to_csv(index=False), file_name="template.csv")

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

with tab3:
    st.markdown("These numbers answer one question: does the alert catch sepsis? They are for the model used in this demo (110 features, without ICU hours and unit type). An alert counts as fired if at least one hour of the stay reached that level.")
    md = "| Alert level | Septic patients, hospital A | Septic patients, hospital B | No sepsis, hospital A | No sepsis, hospital B |\n|---|---|---|---|---|\n"
    md += "| Watch | 73% | 36% | 23% | 8% |\n| Medium | 55% | 22% | 11% | 2.5% |\n| High | 35% | 11% | 3.7% | 0.4% |\n"
    st.markdown(md)
    st.markdown("**What this shows**")
    st.markdown("- At hospital A, septic patients reached a median peak risk of 8.0%, against 3.1% for patients without sepsis. 32% of septic patients reached 10% at some point, against 2.8% of the others.\n- At hospital B, which the model never saw in training, the same figures were 3.7% against 1.4%, and 8.9% against 0.3%. Most septic patients there never reach an alert.\n- An alert is a rough filter, not a verdict. At hospital A, about 1 in 4 patients without sepsis reached the watch level at some point.\n- The risk is calibrated on hospital A. Its average estimate matches reality there (2.07% estimated, 2.14% observed per hour), but at hospital B it was 0.96% against 1.41%.\n- The score ranks patients moderately well: AUROC 0.80 at hospital A and 0.71 at hospital B.")
    st.markdown("**What I would not claim**")
    st.markdown("- That the alert levels work at another hospital. They were set on hospital A and would need resetting elsewhere.\n- That the hospital A figures are final. The same patients chose the number of trees, the calibrator and the alert levels, so they are a little optimistic.\n- That any of this is ready for patients. It is one public dataset and one split.")

st.divider()
st.caption("Data: PhysioNet/Computing in Cardiology Challenge 2019 (open access). [Source code](https://github.com/vishwajeet-web12/icu-sepsis-early-warning)")