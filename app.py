import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Obesity Risk Predictor", page_icon="⚖️", layout="wide")

@st.cache_data
def load_and_clean(path):
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[-1]: "obesity_level"})
    df["obesity_level"] = df["obesity_level"].replace({"0rmal_Weight": "Normal_Weight"})
    df["CAEC"] = df["CAEC"].replace({"0": "no"})
    df["CALC"] = df["CALC"].replace({"0": "no"})
    habit = ["FCVC", "NCP", "CH2O", "FAF", "TUE"]
    df[habit] = df[habit].round().astype(int)
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    df = df.drop_duplicates().reset_index(drop=True)
    df["BMI"] = (df["Weight"] / df["Height"] ** 2).round(2)
    df["obese"] = (df["BMI"] >= 30).astype(int)
    return df

@st.cache_resource
def train_obese_model(df):
    caec_map = {"no": 0, "Sometimes": 1, "Frequently": 2, "Always": 3}
    calc_map = {"no": 0, "Sometimes": 1, "Frequently": 2}
    drop_cols = ["obesity_level", "Height", "Weight", "BMI", "obese"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = pd.get_dummies(X, columns=["Gender", "MTRANS"], drop_first=True)
    X["CAEC"] = X["CAEC"].map(caec_map)
    X["CALC"] = X["CALC"].map(calc_map)
    feature_cols = list(X.columns)

    poly = PolynomialFeatures(degree=2, include_bias=False)
    Xp = pd.DataFrame(poly.fit_transform(X))
    y_obese = df["obese"]

    itr, ite = train_test_split(df.index, test_size=0.2, random_state=42)
    model = LinearRegression().fit(Xp.loc[itr], y_obese.loc[itr])
    preds = (model.predict(Xp.loc[ite]) >= 0.5).astype(int)
    acc = accuracy_score(y_obese.loc[ite], preds)
    cm = confusion_matrix(y_obese.loc[ite], preds)

    return model, poly, feature_cols, caec_map, calc_map, acc, cm

df = load_and_clean("obesity_level.csv")
model, poly, feature_cols, caec_map, calc_map, acc, cm = train_obese_model(df)

st.title("Obesity Risk Predictor")
st.caption(
    "Interactive demo of the Linear Regression model with interaction terms "
    "(predicts Obese: BMI ≥ 30 from habits only, without Height, Weight, or BMI)."
)

m1, m2, m3 = st.columns(3)
m1.metric("Test Accuracy", f"{acc:.1%}")
m2.metric("Clean Records", f"{len(df):,}")
m3.metric("Model Features", f"{poly.n_output_features_}")

st.divider()

with st.form("predict_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.slider("Age", 14, 70, 24)
        fam = st.radio("Family history with overweight?", [1, 0], format_func=lambda x: "Yes" if x else "No", horizontal=True)
        favc = st.radio("Frequent high-calorie food (FAVC)?", [1, 0], format_func=lambda x: "Yes" if x else "No", horizontal=True)
        smoke = st.radio("Smokes (SMOKE)?", [0, 1], format_func=lambda x: "Yes" if x else "No", horizontal=True)
        scc = st.radio("Monitors calories (SCC)?", [0, 1], format_func=lambda x: "Yes" if x else "No", horizontal=True)
    with c2:
        fcvc = st.select_slider("Vegetable consumption (FCVC)", [1, 2, 3], value=2)
        ncp = st.select_slider("Main meals per day (NCP)", [1, 2, 3, 4], value=3)
        ch2o = st.select_slider("Daily water intake (CH2O)", [1, 2, 3], value=2)
        faf = st.select_slider("Physical activity (FAF)", [0, 1, 2, 3], value=1)
        tue = st.select_slider("Daily tech time (TUE)", [0, 1, 2], value=1)
    with c3:
        caec = st.selectbox("Food between meals (CAEC)", ["no", "Sometimes", "Frequently", "Always"], index=1)
        calc = st.selectbox("Alcohol consumption (CALC)", ["no", "Sometimes", "Frequently"], index=1)
        mtrans = st.selectbox("Transportation (MTRANS)", ["Automobile", "Bike", "Motorbike", "Public_Transportation", "Walking"], index=3)

    submitted = st.form_submit_button("Predict Risk", type="primary", use_container_width=True)

if submitted:
    row = {col: 0 for col in feature_cols}
    row.update({
        "Age": age,
        "family_history_with_overweight": fam,
        "FAVC": favc,
        "FCVC": fcvc,
        "NCP": ncp,
        "CAEC": caec_map[caec],
        "SMOKE": smoke,
        "CH2O": ch2o,
        "SCC": scc,
        "FAF": faf,
        "TUE": tue,
        "CALC": calc_map[calc],
    })
    if "Gender_Male" in row:
        row["Gender_Male"] = 1 if gender == "Male" else 0
    mcol = f"MTRANS_{mtrans}"
    if mcol in row:
        row[mcol] = 1

    raw = float(model.predict(poly.transform(pd.DataFrame([row])[feature_cols]))[0])
    pct = float(np.clip(raw, 0.0, 1.0)) * 100

    left, right = st.columns([1.2, 1])
    with left:
        if raw >= 0.5:
            st.error("### Prediction: **Obese (BMI ≥ 30)**")
        else:
            st.success("### Prediction: **Not Obese (BMI < 30)**")
        st.write(f"**Estimated Risk Score:** `{pct:.1f}%` *(raw model output: `{raw:.3f}`, cutoff: `0.500`)*")
        st.progress(int(round(pct)))
    with right:
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Not Obese", "Obese"], yticklabels=["Not Obese", "Obese"], ax=ax
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        plt.tight_layout()
        st.pyplot(fig)
