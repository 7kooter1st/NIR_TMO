"""
Скрипт обучения моделей для НИРС (регрессия: предсказание Salary_LPA).
Запуск: python train_pipeline.py
Сохраняет метрики в results/metrics.json и графики в results/
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = Path(__file__).parent / "student_placement_career_success_dataset_2026.csv"
RESULTS_DIR = Path(__file__).parent / "results"
TARGET = "Salary_LPA"
DROP_COLS = ["Placement_Status"]  # константа в датасете

CAT_COLS = ["Gender", "College_Tier", "Specialization"]
NUM_COLS = [
    "Age", "CGPA", "DSA_Problems_Solved", "Internships", "Certifications",
    "Projects_Count", "Communication_Skills", "Aptitude_Test_Score",
    "LeetCode_Rating", "GitHub_Contributions", "Hackathons_Participated",
    "AI_ML_Skill_Level", "System_Design_Knowledge", "Resume_Score",
    "Mock_Interview_Score", "skill_index",
]

MODELS_BASELINE = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "KNN": KNeighborsRegressor(n_neighbors=5),
    "SVR": SVR(C=1.0, epsilon=0.1),
    "DecisionTree": DecisionTreeRegressor(random_state=42),
    "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
}

PARAM_GRIDS = {
    "LinearRegression": {},
    "Ridge": {"model__alpha": [0.1, 1.0, 10.0]},
    "KNN": {"model__n_neighbors": [3, 5, 11, 21]},
    "SVR": {"model__C": [0.5, 1.0, 2.0], "model__epsilon": [0.05, 0.1, 0.2]},
    "DecisionTree": {"model__max_depth": [5, 10, 15, None]},
    "RandomForest": {
        "model__n_estimators": [50, 100, 200],
        "model__max_depth": [10, 20, None],
    },
    "GradientBoosting": {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.05, 0.1],
    },
}


def load_and_prepare():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=DROP_COLS, errors="ignore")
    df["skill_index"] = (
        df["AI_ML_Skill_Level"]
        + df["System_Design_Knowledge"]
        + df["Communication_Skills"] / 20
        + df["LeetCode_Rating"] / 500
    )
    feature_cols = [c for c in df.columns if c != TARGET]
    X = df[feature_cols]
    y = df[TARGET]
    return X, y


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )


def evaluate_model(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse,
        "R2": float(r2_score(y_true, y_pred)),
    }


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    X, y = load_and_prepare()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor()
    baseline_metrics = {}
    tuned_metrics = {}
    best_params = {}

    for name, model in MODELS_BASELINE.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        baseline_metrics[name] = evaluate_model(y_test, pred)

        grid = PARAM_GRIDS.get(name, {})
        if grid:
            gs = GridSearchCV(
                pipe,
                grid,
                cv=3,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            gs.fit(X_train, y_train)
            best_pipe = gs.best_estimator_
            best_params[name] = gs.best_params_
            pred_tuned = best_pipe.predict(X_test)
            tuned_metrics[name] = evaluate_model(y_test, pred_tuned)
        else:
            best_params[name] = {}
            tuned_metrics[name] = baseline_metrics[name]

    # Сравнительный график R2
    names = list(MODELS_BASELINE.keys())
    r2_base = [baseline_metrics[n]["R2"] for n in names]
    r2_tuned = [tuned_metrics[n]["R2"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w / 2, r2_base, w, label="Baseline")
    ax.bar(x + w / 2, r2_tuned, w, label="После подбора ГП")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("R2")
    ax.set_title("Сравнение R2 на тестовой выборке")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "r2_comparison.png", dpi=120)
    plt.close()

    out = {
        "baseline": baseline_metrics,
        "tuned": tuned_metrics,
        "best_params": {k: {str(pk): pv for pk, pv in v.items()} for k, v in best_params.items()},
        "test_size": 0.2,
        "random_state": 42,
        "target": TARGET,
    }
    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    best_name = max(tuned_metrics, key=lambda n: tuned_metrics[n]["R2"])
    print(f"Лучшая модель после подбора: {best_name}, R2={tuned_metrics[best_name]['R2']:.4f}")
    print(f"Метрики сохранены в {RESULTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
