from importlib.metadata import version

names = ["streamlit", "pandas", "numpy", "scikit-learn", "xgboost", "shap", "matplotlib", "joblib"]
with open("requirements.txt", "w") as f:
    for n in names:
        f.write(n + "==" + version(n) + "\n")