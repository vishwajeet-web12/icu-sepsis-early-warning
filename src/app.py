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

# Edit these in your own words. Empty entries are hidden.
ABOUT = {
    "name": "Vishwajeet",
    "why": (
        "Sepsis can become dangerous quickly, and ICU teams watch many numbers at once. "
        "I wanted to test how much warning those routine readings can give, and how well "
        "a model holds up at a hospital it has never seen."
    ),
    "hardest": (
        "My best-scoring model relied most on how long the patient had been in the ICU. "
        "That reflects the stay more than the patient's body, so the demo uses a model "
        "without it and accepts a lower score."
    ),
    "next": (
        "Recalibrate for each hospital, check how early the warnings really arrive, and "
        "compare with models that read the whole sequence of readings."
    ),
    "github": "https://github.com/vishwajeet-web12/icu-sepsis-early-warning",
    "linkedin": "",
}

AVG = 0.018  # share of ICU hours labeled sepsis in this dataset

LEVELS = {
    "low": ("🟢 Low", "Below every alert line. This does not rule out sepsis."),
    "watch": ("🟡 Watch", "Above the first alert line. Worth another look."),
    "medium": ("🟠 Medium", "Above the second alert line."),
    "high": ("🔴 High", "Above the strictest alert line."),
}
NAMES = {
    "HR": "Heart rate", "O2Sat": "Oxygen saturation", "Temp": "Temperature",
    "SBP": "Systolic blood pressure", "MAP": "Mean arterial pressure",
    "DBP": "Diastolic blood pressure", "Resp": "Breathing rate", "EtCO2": "End-tidal CO2",
    "BaseExcess": "Base excess", "HCO3": "Bicarbonate", "FiO2": "Inspired oxygen (FiO2)",
    "pH": "Blood pH", "PaCO2": "Arterial CO2", "SaO2": "Arterial oxygen saturation",
    "AST": "AST (liver enzyme)", "BUN": "Blood urea nitrogen",
    "Alkalinephos": "Alkaline phosphatase", "Bilirubin_direct": "Direct bilirubin",
    "Bilirubin_total": "Total bilirubin", "TroponinI": "Troponin I", "Hct": "Haematocrit",
    "Hgb": "Haemoglobin", "PTT": "Clotting time (PTT)", "WBC": "White cell count",
}
SUFFIXES = {
    "_mean6": "average, last 6 hours", "_min6": "lowest, last 6 hours",
    "_max6": "highest, last 6 hours", "_std6": "variation, last 6 hours",
    "_d6": "change over 6 hours",
}


def plain_name(feature):
    if feature.endswith("_hs"):
        base = feature[:-3]
        return "Hours since last reading: " + NAMES.get(base, base)
    for end, words in SUFFIXES.items():
        if feature.endswith(end):
            base = feature[: -len(end)]
            return NAMES.get(base, base) + " (" + words + ")"
    return NAMES.get(feature, feature)


st.set_page_config(page_title="ICU Sepsis Early Warning", page_icon="🩺", layout="wide")


@st.cache_data
def load_samples():
    with open(os.path.join(here, "..", "samples.json")) as fh:
        return json.load(fh)


def score_chart(t, marker):
    bg, grey = "#0b0e11", "#8b949e"
    fig, ax = plt.subplots(figsize=(6, 3.6))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.plot(t["icu_hour"], t["score"], color="#60a5fa", linewidth=2)
    # Each alert line has its own style and label, so colour is not the only cue.
    for key, name, color, dash in (("thr90", "Watch", "#facc15", ":"),
                                   ("thr95", "Medium", "#fb923c", "--"),
                                   ("thr98", "High", "#f87171", "-")):
        ax.axhline(meta[key], color=color, linestyle=dash, linewidth=1)
        ax.text(1.01, meta[key], name, color=color, fontsize=8, va="center",
                transform=ax.get_yaxis_transform())
    if marker is not None:
        ax.axvline(marker, color="#e8eaed", linestyle="-.", linewidth=1.2)
        ax.text(marker, 0.97, " sepsis label starts", color="#e8eaed", fontsize=8, va="top")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Hour in ICU", color=grey)
    ax.set_ylabel("Model score", color=grey)
    ax.tick_params(colors=grey)
    for spine in ax.spines.values():
        spine.set_color("#2a3036")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render(rows, h, marker):
    try:
        out = predict_rows(rows[:h])
    except ValueError as e:
        st.error(str(e))
        return

    last = out["latest"]
    label, meaning = LEVELS[last["level"]]

    t = pd.DataFrame(out["trend"])
    peak = t.loc[t["risk"].idxmax()]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alert level now", label)
    c2.metric("Chance this hour", f"{last['risk']:.1%}")
    c3.metric("Highest chance so far", f"{peak['risk']:.1%}")
    c4.metric("Hour in ICU", int(last["icu_hour"]))
    st.write(meaning)
    st.write(
        f"An average ICU hour in this dataset has about a {AVG:.1%} chance. This hour is "
        f"**{last['risk'] / AVG:.1f} times** that. The peak, at ICU hour {int(peak['icu_hour'])}, "
        f"was **{peak['risk'] / AVG:.1f} times** that.")
    with st.expander("Why do the percentages look so small?"):
        st.write(
            f"Only about {AVG:.1%} of ICU hours here are labeled sepsis, so even a patient who "
            "triggers an alert rarely shows a chance above 50%. Compare a number with the "
            "average hour, not with 100%.")

    left, right = st.columns(2)
    with left:
        st.subheader("Score across the stay")
        score_chart(t, marker)
        st.caption("The score ranks hours from less to more concerning. It is not a probability.")
    with right:
        st.subheader("Estimated chance, hour by hour")
        st.line_chart(t.assign(percent=t["risk"] * 100), x="icu_hour", y="percent",
                      x_label="Hour in ICU", y_label="Chance (%)")
        st.caption("Calibrated on hospital A, so it reads too low at other hospitals.")

    st.subheader("What moved the score this hour")
    f = pd.DataFrame(out["top_factors"])
    f["Reading"] = f["feature"].map(plain_name)
    f["Effect"] = ["Raises it" if x > 0 else "Lowers it" for x in f["effect"]]
    f["Value"] = ["Not measured" if pd.isna(v) else f"{v:g}" for v in f["value"]]
    st.bar_chart(f, x="Reading", y="effect", horizontal=True, x_label="", y_label="Pull on the score")
    st.dataframe(f[["Reading", "Value", "Effect"]], hide_index=True)
    st.caption("Bars right of zero push the score up. These describe the model, not the cause of illness.")


st.title("Can routine ICU readings warn of sepsis?")
st.write(
    "Replay a patient's stay hour by hour and watch the model's concern rise or fall. "
    "It only sees what had been recorded up to that hour."
)
st.warning("Research prototype trained on public data. Not for clinical use.")

replay, upload, results, about = st.tabs(
    ["Replay a patient", "Try your own data", "How well does it work?", "About"])

with replay:
    st.caption("Six sample stays from both hospitals, including missed cases and a false alarm.")
    samples = load_samples()
    pick = st.selectbox("1. Choose a patient", list(samples.keys()))
    patient = samples[pick]
    rows = patient["rows"]
    h = st.slider("2. Move through the stay (hours of data available)", 6, len(rows),
                  len(rows), key="hours_" + pick)
    marker = None
    if st.checkbox("3. Reveal what happened in the dataset", key="reveal_" + pick):
        st.info(f"Hospital {patient['hosp']}. {patient['story']}")
        if patient["septic"]:
            marker = patient["first_label"]
            st.caption(f"The dataset's sepsis label starts at ICU hour {int(marker)}.")
    render(rows, h, marker)

with upload:
    st.warning("Do not upload real patient information.")
    st.write(
        "Upload one stay as a CSV or PSV file with one row per ICU hour. ICULOS (the hour "
        "number), Age and Gender are required. Other template columns can be left empty.")
    template = pd.DataFrame({"ICULOS": [1, 2, 3], "Age": [60, 60, 60], "Gender": [0, 0, 0]})
    template = template.reindex(columns=BASE + INFO)
    st.download_button("Download template CSV", template.to_csv(index=False), file_name="template.csv")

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
                st.write("Recognised", len(known), "of", len(BASE + INFO),
                         "model columns. Other columns are ignored.")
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
                        h2 = st.slider("Hours of data available", 6, n, n, key="upload_hours")
                    render(rows2, h2, None)

with results:
    st.subheader("Does the alert catch sepsis?")
    st.write(
        "Share of patient stays where at least one hour reached each alert level, using the "
        "model in this demo (without hour in ICU and unit type).")
    st.dataframe(pd.DataFrame({
        "Alert level": ["Watch", "Medium", "High"],
        "Sepsis, hospital A": ["73%", "55%", "35%"],
        "Sepsis, hospital B": ["36%", "22%", "11%"],
        "No sepsis, hospital A": ["23%", "11%", "3.7%"],
        "No sepsis, hospital B": ["8%", "2.5%", "0.4%"],
    }), hide_index=True)
    st.caption(
        "The model was trained on hospital A and never saw hospital B. Columns marked "
        "'No sepsis' are false alarms. This does not show how early an alert came.")

    st.subheader("What this shows")
    st.markdown(
        "- An alert is a rough filter, not a verdict. At hospital A, about 1 in 4 patients "
        "without sepsis reached the watch level.\n"
        "- At hospital B, most patients with sepsis never reach an alert.\n"
        "- The model ranks hours moderately well: AUROC 0.80 at hospital A and 0.71 at "
        "hospital B, where 0.5 is a coin toss and 1.0 is perfect.")
    with st.expander("Risk levels and calibration"):
        st.markdown(
            "- Median peak chance at hospital A: 8.0% with sepsis, 3.1% without. At "
            "hospital B: 3.7% and 1.4%.\n"
            "- Stays that reached 10% at hospital A: 32% with sepsis, 2.8% without. At "
            "hospital B: 8.9% and 0.3%.\n"
            "- The chance is calibrated on hospital A, where the average estimate (2.07%) is "
            "close to what was observed (2.14% of hours). At hospital B it reads low "
            "(0.96% against 1.41%).")

    st.subheader("What I would not claim")
    st.markdown(
        "- That these alert levels work at another hospital. They were set on hospital A.\n"
        "- That the hospital A figures are final. The same patients chose the number of trees, "
        "the calibrator and the alert levels, so they are a little optimistic.\n"
        "- That any of this is ready for patients. It is one public dataset and one split.")

with about:
    for key, title in (("why", "Why I built it"), ("hardest", "The hardest decision"),
                       ("next", "What I would do next")):
        if ABOUT[key]:
            st.subheader(title)
            st.write(ABOUT[key])
    st.subheader("Data")
    st.write("PhysioNet/Computing in Cardiology Challenge 2019, about 40,000 ICU stays "
             "from two hospital systems.")
    st.caption("Built by " + ABOUT["name"])
    for key, label in (("github", "Code on GitHub"), ("linkedin", "LinkedIn")):
        if ABOUT[key]:
            st.link_button(label, ABOUT[key])

st.divider()
st.caption("Data: PhysioNet/Computing in Cardiology Challenge 2019 (open access).")
