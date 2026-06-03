"""
Веб-приложение Streamlit для демонстрации модели регрессии (НИРС, шаг 12).
Запуск: streamlit run app.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "student_placement_career_success_dataset_2026.csv"
TARGET = "Salary_LPA"

CAT_COLS = ["Gender", "College_Tier", "Specialization"]
NUM_COLS = [
    "Age", "CGPA", "DSA_Problems_Solved", "Internships", "Certifications",
    "Projects_Count", "Communication_Skills", "Aptitude_Test_Score",
    "LeetCode_Rating", "GitHub_Contributions", "Hackathons_Participated",
    "AI_ML_Skill_Level", "System_Design_Knowledge", "Resume_Score",
    "Mock_Interview_Score", "skill_index",
]


@st.cache_data
def load_and_split():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["Placement_Status"], errors="ignore")
    df["skill_index"] = (
        df["AI_ML_Skill_Level"]
        + df["System_Design_Knowledge"]
        + df["Communication_Skills"] / 20
        + df["LeetCode_Rating"] / 500
    )
    feature_cols = [c for c in df.columns if c != TARGET]
    X = df[feature_cols]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_pipeline(n_estimators: int, max_depth: int):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )
    depth = None if max_depth <= 0 else max_depth
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=depth,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("prep", preprocessor), ("model", model)])


def metrics_dict(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


st.set_page_config(page_title="НИРС: прогноз зарплаты", layout="wide")
st.title("Прогноз зарплаты выпускника (Salary_LPA)")
st.markdown(
    "Демонстрация **Random Forest** для задачи регрессии. "
    "При изменении гиперпараметров в боковой панели модель **переобучается** на обучающей выборке."
)

st.sidebar.header("Гиперпараметры Random Forest")
n_estimators = st.sidebar.slider(
    "n_estimators (число деревьев)",
    min_value=10,
    max_value=300,
    value=100,
    step=10,
)
max_depth = st.sidebar.slider(
    "max_depth (0 = без ограничения)",
    min_value=0,
    max_value=40,
    value=15,
    step=1,
)

with st.spinner("Обучение модели..."):
    X_train, X_test, y_train, y_test = load_and_split()
    pipe = build_pipeline(n_estimators, max_depth)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    m = metrics_dict(y_test, y_pred)

col1, col2, col3 = st.columns(3)
col1.metric("MAE", f"{m['MAE']:.3f} LPA")
col2.metric("RMSE", f"{m['RMSE']:.3f} LPA")
col3.metric("R²", f"{m['R2']:.4f}")

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(y_test, y_pred, alpha=0.3, s=10)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
ax.plot(lims, lims, "r--", lw=2, label="Идеальный прогноз")
ax.set_xlabel("Фактическая зарплата (LPA)")
ax.set_ylabel("Прогноз (LPA)")
ax.set_title(f"Random Forest: n_estimators={n_estimators}, max_depth={max_depth or 'None'}")
ax.legend()
st.pyplot(fig)

st.subheader("Пример прогноза для одной записи")
sample = X_test.iloc[0:1]
pred_one = pipe.predict(sample)[0]
st.write(f"Факт: **{y_test.iloc[0]:.2f}** LPA → Прогноз: **{pred_one:.2f}** LPA")
