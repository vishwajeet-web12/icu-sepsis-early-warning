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

    c1, c2, c3 = st.columns(3)
    c1.metric("Alert level", label)
    c2.metric("Estimated chance of a sepsis hour", f"{last['risk']:.1%}")
    c3.metric("Hour in ICU", int(last["icu_hour"]))
    st.write(meaning)

    t = pd.DataFrame(out["trend"])
    left, right = st.columns(2)
    with left:
        st.subheader("Score across the stay")
        score_chart(t, marker)
        st.caption("The score ranks hours from less to more concerning. It is not a probability.")
    with right:
        st.subheader("Estimated chance, hour by hour")
        st.line_chart(t.assign(percent=t["risk"] * 100), x="icu_hour", y="percent",
                      x_label="Hour in ICU", y_label="Chance (%)")
        st.caption("Adjusted using one hospital's data. It tends to read too low elsewhere.")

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

replay, results, upload, about = st.tabs(
    ["Replay a patient", "How well it works", "Try your own data", "About"])

with replay:
    samples = load_samples()
    pick = st.selectbox("1. Choose a patient", list(samples.keys()))
    rows = samples[pick]["rows"]
    h = st.slider("2. Move through the stay (hours of data available)", 6, len(rows),
                  len(rows), key="hours_" + pick)
    marker = None
    if st.checkbox("3. Reveal what happened in the dataset", key="reveal_" + pick):
        if samples[pick]["septic"]:
            marker = samples[pick]["first_label"]
            st.info(f"The dataset's sepsis label starts at ICU hour {int(marker)}.")
        else:
            st.info("This stay has no sepsis label.")
    render(rows, h, marker)

with results:
    st.write("Tested by training on one hospital and scoring patients from another.")
    c1, c2, c3 = st.columns(3)
    c1.metric("This model, new hospital", "0.71", help="AUROC, about the same in both directions.")
    c2.metric("Simple bedside-style rule", "0.58", help="An approximation of qSOFA.")
    c3.metric("This model, same hospital", "0.80", help="Validation AUROC.")
    st.caption(
        "These are AUROC scores. Given one sepsis hour and one non-sepsis hour, it is how often "
        "the sepsis hour gets the higher score. 0.5 is a coin toss and 1.0 is perfect.")
    st.subheader("Where it falls short")
    st.markdown(
        "- Sepsis hours are rare, so many alerts are false alarms.\n"
        "- Alert lines set at one hospital do not carry over to another.\n"
        "- Some signals reflect when tests were ordered, not only the patient's condition.\n"
        "- It has not been tested on patients in real time.")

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
