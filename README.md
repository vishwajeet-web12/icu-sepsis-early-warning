# ICU Sepsis Early Warning

**Live demo:** https://icu-sepsis-early-warning-ftnez9kdtetqsnm7b53ick.streamlit.app/

A machine-learning pipeline that estimates, hour by hour, the risk that an ICU patient is developing sepsis. It is trained on about 40,000 ICU stays from two hospital systems and validated on a **held-out second hospital** in both directions. It ships with a Streamlit app where you can replay sample stays or upload your own file, and an optional FastAPI backend.

> **Research prototype trained on public data. Not for clinical use.**

## Highlights

- **Two-hospital design.** The model is trained on one hospital and tested on the other, then the experiment is reversed. Splits are always by patient, never by row.
- **Cross-hospital AUROC of about 0.71 in both directions**, against about 0.58 for a qSOFA-style rule. Internal AUROC is about 0.80.
- **XGBoost vs logistic regression, with patient-level bootstrap confidence intervals.** XGBoost is clearly better in one direction and not distinguishable in the other (see Results).
- **Honest evaluation.** AUPRC against the base rate, calibration, subgroup checks, an ablation study, SHAP, and a limitations section.
- **Interpretability-driven model choice.** The best-scoring model leaned on ICU-hour and unit-type features, so the demo serves a version without them.
- **End to end.** Feature pipeline, an app with per-prediction SHAP explanations and an upload tab, and a FastAPI endpoint built on the same prediction code.



## Dataset

[PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) (open access, CC BY 4.0).

| | |
|---|---|
| Patients | 40,336 (hospital A: 20,336, hospital B: 20,000) |
| Hourly rows | 1,552,210 |
| Patients who develop sepsis | 2,932 (7.3%); A 8.8%, B 5.7% |
| Hourly rows labeled sepsis | about 1.8% (A about 2.2%, B about 1.4%) |
| Median stay | 38 hours |
| Inputs | 8 vitals, 26 lab values, age, gender, ICU unit type, hours from hospital admission, hours in ICU |

Most lab values are missing most of the time (for example, lactate is 97% missing), while vitals are mostly present. The sepsis label is used exactly as provided by the challenge. I did not independently verify how far the label start precedes clinical onset.

## Approach

**Task.** At each ICU hour, using only data up to that hour, predict the dataset's `SepsisLabel` for that hour.

**Features (114 in total).**
- Last known value of each of the 34 vitals and labs (forward-filled within a stay)
- Hours since each of those 34 variables was last measured
- 6-hour window statistics (mean, min, max, standard deviation, change over 6 hours) for the 8 vitals
- Age, gender, ICU unit type, hours from hospital admission, hours in ICU

All features use past information only. The batch feature code and the single-patient code used by the app are checked against each other (`src/check_feats.py`, 150 random patients, 0 mismatches).

**Demo model (110 features).** Drops ICU hour, unit type and hospital admission time. See "Why the demo model drops four features" below.

**Splits.** Within the training hospital, 80% of patients train and 20% validate (grouped by patient, so no patient is on both sides). The other hospital is the external test set.

**Models.**
- XGBoost: depth 5, minimum child weight 20, learning rate 0.05, row and column subsampling 0.8, class-imbalance weighting, number of trees chosen by early stopping (146 trees for the demo model).
- Logistic regression: median imputation, standardization, balanced class weights.
- qSOFA-style rule: one point for respiratory rate of 22 or more, one point for systolic BP of 100 or less. This is an approximation, because the dataset has no mental-status data.

**Metrics.** AUROC and AUPRC, with 95% confidence intervals from 100 patient-level bootstrap resamples (patients are resampled, not rows, because hours from one patient are correlated). A random scorer has an AUPRC equal to the base rate (about 0.014 to 0.022).

## Results

### Train on hospital A, test on hospital B

| Model | Internal (A val) AUROC | Internal AUPRC | External (B test) AUROC | External AUPRC |
|---|---|---|---|---|
| XGBoost | 0.802 [0.786, 0.821] | 0.087 [0.074, 0.103] | 0.711 [0.699, 0.724] | 0.044 [0.039, 0.049] |
| Logistic regression | 0.736 [0.711, 0.762] | 0.067 [0.058, 0.082] | 0.699 [0.686, 0.713] | 0.047 [0.042, 0.054] |
| qSOFA-style rule | 0.588 [0.572, 0.606] | 0.027 [0.025, 0.030] | 0.578 [0.569, 0.591] | 0.018 [0.017, 0.020] |

### Train on hospital B, test on hospital A

| Model | Internal (B val) AUROC | Internal AUPRC | External (A test) AUROC | External AUPRC |
|---|---|---|---|---|
| XGBoost | 0.804 [0.777, 0.832] | 0.083 [0.072, 0.103] | 0.715 [0.706, 0.724] | 0.057 [0.053, 0.061] |
| Logistic regression | 0.734 [0.707, 0.761] | 0.058 [0.048, 0.072] | 0.645 [0.634, 0.656] | 0.040 [0.038, 0.045] |
| qSOFA-style rule | 0.588 [0.563, 0.609] | 0.019 [0.016, 0.022] | 0.573 [0.565, 0.581] | 0.026 [0.025, 0.027] |

**What this shows**
- Both ML models beat the qSOFA-style rule on every comparison.
- XGBoost's external AUROC is almost the same in both directions (0.711 and 0.715).
- Paired bootstrap difference, XGBoost minus logistic regression, external AUROC: **[-0.005, 0.025]** when training on A (no clear difference) and **[0.061, 0.077]** when training on B (XGBoost clearly better). The gap comes mostly from logistic regression transferring very differently by direction (0.699 vs 0.645). I did not investigate why.
- Absolute precision is modest. AUPRC is about 3 times the base rate, and many alerts at sensitive thresholds will be false alarms.

### Caveats on these numbers

- The validation set also chose the number of trees, the calibrator and the alert thresholds, so internal scores are slightly optimistic.
- Hyperparameters were tuned in the A-to-B direction and reused in the reverse direction.
- Confidence intervals reflect test-set resampling only, not variation from retraining.

### Ablation: what each feature group adds

Exploratory single run (XGBoost, depth 4, 200 trees, trained on hospital A). Differences below about 0.01 are within noise.

| Features (cumulative) | Count | A val AUROC | B test AUROC |
|---|---|---|---|
| Vitals and 6-hour window statistics | 48 | 0.713 | 0.634 |
| + labs | 74 | 0.770 | 0.640 |
| + age, gender | 76 | 0.774 | 0.659 |
| + hours since last measured | 110 | 0.802 | 0.677 |
| + ICU hour, unit type, hospital admission time | 114 | 0.826 | 0.695 |

### Why the demo model drops four features

The 114-feature model scored higher (A val AUROC 0.830, B test AUROC 0.736), but SHAP showed that **hours in ICU** was its single biggest driver, followed by how recently labs such as FiO2 and lactate had been measured. Ordering of tests can reflect a clinician already suspecting sepsis, so the model may partly learn care patterns rather than physiology. The demo model removes ICU hour, unit type and hospital admission time, costing about 0.025 AUROC. Hours-since-measured features are still included, so that effect is reduced but not eliminated.

![shap](figs/shap_bar.png)

*SHAP importance for the 114-feature model.*

### Calibration (measured on the 114-feature model)

Raw model scores are not probabilities, because of class weighting. I calibrated with isotonic regression fitted on half of the validation patients.

- Brier score on held-out hospital A patients: 0.139 raw, 0.0205 calibrated. On hospital B: 0.073 raw, 0.0137 calibrated.
- The improvement over a constant base-rate prediction is small (0.0216 and 0.0140 respectively), because the outcome is rare.
- **The calibrator does not transfer.** At hospital B the average calibrated risk was 0.9% against an observed 1.4%, an underestimate of about one third. A deployment would need local recalibration.

![calibration](figs/calibration.png)

The calibrator for the demo model was refit the same way. Its average estimate is close to the observed rate on hospital A (2.07% against 2.14% per hour) and too low on hospital B (0.96% against 1.41%). The Brier scores above were not re-run for it.

### Subgroups (measured on the 114-feature model)

AUROC by age group (under 40, 40 to 65, 65 and over): 0.828 to 0.831 on hospital A and 0.723 to 0.749 on hospital B. By gender code (0 and 1): 0.835 and 0.826 on A, 0.752 and 0.724 on B. The B gaps are about 0.03. These have no confidence intervals and were not tested for significance. The youngest group is small (379 validation patients on A).

### Alert thresholds (demo model)

Thresholds were set on hospital A so that 90% (watch), 95% (medium) and 98% (high) of non-septic hours stay below them. The table shows the share of patients with at least one hour at or above each level, as calculated by `src/check_risk.py`. Hospital A figures are for the validation patients.

| Alert level | Septic patients alerted (A / B) | Non-septic patients with any alert (A / B) |
|---|---|---|
| Watch | 73% / 36% | 23% / 8% |
| Medium | 55% / 22% | 11% / 2.5% |
| High | 35% / 11% | 3.7% / 0.4% |

Thresholds chosen at one hospital do not carry over: scores sit lower at the other hospital, so far fewer alerts fire. These figures count an alert at any hour of the stay, so they do not show how early it came. I do not report alert lead time, because the offset between label start and clinical onset was not verified.

## Limitations and ethics

- **Not clinically validated.** Retrospective data from two hospital systems in one public dataset, with no prospective validation. Do not use for patient care.
- **Modest precision.** AUPRC is 0.04 to 0.09 against a base rate of 1.4% to 2.2%.
- **Label timing not verified.** Labels are used as provided.
- **Care-process signals.** Several important features reflect when tests were ordered, not just patient physiology.
- **Hospital shift.** Sepsis rates differ (A about 2.2% of hours, B about 1.4%), calibration and thresholds do not transfer, and one baseline's transfer varied sharply by direction.
- **Limited fairness analysis.** Only age and gender are available. No race or ethnicity data, and no significance testing.
- **Tuning and evaluation overlap.** See the caveats above.
- **Not covered.** The challenge's official utility score, sequence models, prospective or silent-mode evaluation.
- **Demo upload tab.** Do not upload real patient information.

## Project structure

```
src/
  download_data.py   download the challenge data from the public S3 bucket
  load_data.py       merge all patient files into one table
  features.py        batch feature engineering
  feats.py           same features for one patient (used at prediction time)
  check_feats.py     checks feats.py against features.py
  train.py           baseline models
  ablation.py        feature-group ablation
  tune.py            XGBoost tuning with early stopping
  clinical.py        alert-threshold evaluation
  explain.py         SHAP and feature-group comparison
  calib.py           calibration and subgroup analysis
  make_model.py      saves the 114-feature model, calibrator and thresholds
  make_model12.py    saves the 110-feature demo model (backs up the first)
  evaluate.py        bootstrap evaluation, A to B
  reverse.py         bootstrap evaluation, B to A
  make_samples.py    builds samples.json for the demo
  check_risk.py      per-patient alert rates and risk levels for the demo model
  predictor.py       shared prediction code used by the app and the API
  app.py             Streamlit app (runs predictions directly)
  api.py             optional FastAPI backend that wraps predictor.py
models/              demo model, calibrator, thresholds (plus *_full backups)
figs/                figures used in this README
samples.json         six demo patients from hospitals A and B
requirements.txt     minimal packages to run the app
requirements-full.txt  every package used for the experiments
```

## Quick start

Tested on Windows with Python 3.13. The trained model and sample patients are in the repo, so no data download is needed to run the demo.

```
git clone https://github.com/vishwajeet-web12/icu-sepsis-early-warning.git
cd icu-sepsis-early-warning
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run src\app.py
```

Open http://localhost:8501.

The same prediction code is also available as an optional API:

```
pip install fastapi uvicorn
uvicorn --app-dir src api:app
```

API docs are at http://127.0.0.1:8000/docs.

## Reproducing the experiments

Install `requirements-full.txt` instead of `requirements.txt`, then run from the project folder, in this order:

```
python src\download_data.py
python src\load_data.py
python src\features.py
python src\train.py
python src\ablation.py
python src\tune.py
python src\explain.py
python src\clinical.py
python src\calib.py
python src\make_model.py
python src\make_model12.py
python src\evaluate.py
python src\reverse.py
python src\make_samples.py
python src\check_risk.py
```

The download is tens of thousands of small files and takes a while. Data and intermediate tables go in `data/`, which is not committed.

## API

`GET /health` returns `{"status": "ok"}`.

`POST /predict` takes one patient's hourly rows, oldest to latest:

```json
{"rows": [{"ICULOS": 1, "Age": 60, "Gender": 0, "HR": 88, "Resp": 20}, {"ICULOS": 2, "Age": 60, "Gender": 0, "HR": 95}]}
```

`ICULOS` (ICU hour), `Age` and `Gender` are required in every row. Any other column of the 34 vitals and labs can be omitted or null. The response contains the latest hour's raw score, calibrated risk and alert level (low, watch, medium, high), the full per-hour trend, and the top five SHAP factors for the latest hour.

## Data and references

- Reyna MA, et al. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 2020. PMID 31939789.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 2000.

## Author

Vishwajeet, B.Tech Computer Science Engineering. 
