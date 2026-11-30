"""Reusable data and machine-learning engine for Diabetes Insight."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

APP_DIR = Path(__file__).resolve().parent
DATA_FILENAME = "diabetes_012_health_indicators_BRFSS2021.csv"
DATA_PATH = APP_DIR / "data" / DATA_FILENAME
TARGET = "Diabetes_012"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

CLASS_NAMES = {
    0: "Tidak Diabetes",
    1: "Prediabetes",
    2: "Diabetes",
}
CLASS_COLORS = {
    "Tidak Diabetes": "#20BFA5",
    "Prediabetes": "#F4AE45",
    "Diabetes": "#F16B83",
}

FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

LABELS = {
    "HighBP": "Tekanan darah tinggi",
    "HighChol": "Kolesterol tinggi",
    "CholCheck": "Pemeriksaan kolesterol",
    "BMI": "Indeks massa tubuh (BMI)",
    "Smoker": "Riwayat merokok",
    "Stroke": "Riwayat stroke",
    "HeartDiseaseorAttack": "Penyakit jantung / serangan jantung",
    "PhysActivity": "Aktivitas fisik",
    "Fruits": "Konsumsi buah",
    "Veggies": "Konsumsi sayur",
    "HvyAlcoholConsump": "Konsumsi alkohol berat",
    "AnyHealthcare": "Akses layanan kesehatan",
    "NoDocbcCost": "Tidak berobat karena biaya",
    "GenHlth": "Kondisi kesehatan umum",
    "MentHlth": "Hari kesehatan mental kurang baik",
    "PhysHlth": "Hari kesehatan fisik kurang baik",
    "DiffWalk": "Kesulitan berjalan",
    "Sex": "Jenis kelamin (kode dataset)",
    "Age": "Kelompok usia (kode 1–13)",
    "Education": "Tingkat pendidikan (kode 1–6)",
    "Income": "Kelompok pendapatan (kode 1–11)",
}

BINARY_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk",
]

DATA_DICTIONARY = [
    (TARGET, "Kategori integer (0–2)", "Target", "0 = tidak diabetes; 1 = prediabetes; 2 = diabetes."),
    ("HighBP", "Biner (0/1)", "Fitur", "Indikator tekanan darah tinggi."),
    ("HighChol", "Biner (0/1)", "Fitur", "Indikator kolesterol tinggi."),
    ("CholCheck", "Biner (0/1)", "Fitur", "Indikator pemeriksaan kolesterol dalam 5 tahun."),
    ("BMI", "Numerik", "Fitur", "Body Mass Index / indeks massa tubuh."),
    ("Smoker", "Biner (0/1)", "Fitur", "Pernah merokok sedikitnya 100 batang sepanjang hidup."),
    ("Stroke", "Biner (0/1)", "Fitur", "Indikator pernah mengalami stroke."),
    ("HeartDiseaseorAttack", "Biner (0/1)", "Fitur", "Indikator penyakit jantung koroner atau serangan jantung."),
    ("PhysActivity", "Biner (0/1)", "Fitur", "Indikator aktivitas fisik dalam 30 hari terakhir."),
    ("Fruits", "Biner (0/1)", "Fitur", "Konsumsi buah minimal satu kali per hari."),
    ("Veggies", "Biner (0/1)", "Fitur", "Konsumsi sayuran minimal satu kali per hari."),
    ("HvyAlcoholConsump", "Biner (0/1)", "Fitur", "Indikator konsumsi alkohol berat."),
    ("AnyHealthcare", "Biner (0/1)", "Fitur", "Indikator memiliki cakupan layanan kesehatan."),
    ("NoDocbcCost", "Biner (0/1)", "Fitur", "Tidak dapat menemui dokter karena biaya."),
    ("GenHlth", "Ordinal (1–5)", "Fitur", "Penilaian kesehatan umum; kode lebih tinggi menunjukkan kondisi lebih buruk."),
    ("MentHlth", "Numerik (0–30)", "Fitur", "Jumlah hari kesehatan mental tidak baik dalam 30 hari."),
    ("PhysHlth", "Numerik (0–30)", "Fitur", "Jumlah hari kesehatan fisik tidak baik dalam 30 hari."),
    ("DiffWalk", "Biner (0/1)", "Fitur", "Indikator kesulitan serius berjalan atau menaiki tangga."),
    ("Sex", "Biner (0/1)", "Fitur", "Kode dataset: 0 = perempuan; 1 = laki-laki."),
    ("Age", "Ordinal (1–13)", "Fitur", "Kelompok usia dalam bentuk kode kategori."),
    ("Education", "Ordinal (1–6)", "Fitur", "Tingkat pendidikan dalam bentuk kode kategori."),
    ("Income", "Ordinal (1–11)", "Fitur", "Kelompok pendapatan dalam bentuk kode kategori."),
]


def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the supplied BRFSS dataset without dropping duplicates."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}. Pastikan file CSV berada di folder data/."
        )
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str).str.strip()
    required = FEATURES + [TARGET]
    missing_columns = [column for column in required if column not in df.columns]
    if missing_columns:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(missing_columns))
    if df[TARGET].isna().any():
        raise ValueError("Kolom target Diabetes_012 mengandung nilai kosong.")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    observed = set(df[TARGET].unique())
    if not observed.issubset(set(CLASS_NAMES)):
        raise ValueError(f"Label target tidak sesuai. Nilai yang ditemukan: {sorted(observed)}")
    # Intentionally do not remove identical rows: the project notebook retains them
    # because the dataset has no respondent identifier to verify duplicate people.
    return df


def split_model_cohort(
    df: pd.DataFrame,
    sample_size: int = 15_000,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """Create the stratified modeling sample and holdout split used in the project."""
    work = df
    effective_size = min(int(sample_size), len(work))
    if len(work) > effective_size:
        work, _ = train_test_split(
            work,
            train_size=effective_size,
            random_state=random_state,
            stratify=work[TARGET],
        )
    X = work[FEATURES].copy()
    y = work[TARGET].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, effective_size


def build_models(random_state: int = RANDOM_STATE, knn_neighbors: int = 11):
    """Return the five estimators used by the integrated Pekan 1–5 notebook."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1200,
                class_weight="balanced",
                solver="lbfgs",
            )),
        ]),
        f"KNN (k={knn_neighbors})": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=knn_neighbors,
                weights="distance",
                n_jobs=-1,
            )),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Logistic Regression + PCA 90%": Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.90, svd_solver="full")),
            ("model", LogisticRegression(
                max_iter=1200,
                class_weight="balanced",
                solver="lbfgs",
            )),
        ]),
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
    }


def run_benchmark(
    df: pd.DataFrame,
    sample_size: int = 15_000,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    cv_folds: int = CV_FOLDS,
    knn_neighbors: int = 11,
) -> dict[str, Any]:
    """Run stratified CV and one holdout evaluation for all five models."""
    X_train, X_test, y_train, y_test, effective_size = split_model_cohort(
        df, sample_size, test_size, random_state
    )
    models = build_models(random_state, knn_neighbors)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "f1_macro": "f1_macro",
    }

    cv_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, estimator in models.items():
        started = time.perf_counter()
        scores = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        cv_seconds = time.perf_counter() - started
        cv_rows.append({
            "Model": name,
            "Accuracy CV": float(np.mean(scores["test_accuracy"])),
            "Balanced Accuracy CV": float(np.mean(scores["test_balanced_accuracy"])),
            "Macro F1 CV": float(np.mean(scores["test_f1_macro"])),
            "Std Macro F1": float(np.std(scores["test_f1_macro"], ddof=1)),
            "Waktu CV (detik)": cv_seconds,
        })

        estimator.fit(X_train, y_train)
        predicted = estimator.predict(X_test)
        fitted_models[name] = estimator
        predictions[name] = np.asarray(predicted)
        holdout_rows.append({
            "Model": name,
            "Accuracy test": accuracy_score(y_test, predicted),
            "Balanced accuracy test": balanced_accuracy_score(y_test, predicted),
            "Macro F1 test": f1_score(y_test, predicted, average="macro", zero_division=0),
            "Weighted F1 test": f1_score(y_test, predicted, average="weighted", zero_division=0),
        })

    cv_results = pd.DataFrame(cv_rows).sort_values(
        "Macro F1 CV", ascending=False
    ).reset_index(drop=True)
    holdout_results = pd.DataFrame(holdout_rows).sort_values(
        "Macro F1 test", ascending=False
    ).reset_index(drop=True)
    best_name = str(cv_results.iloc[0]["Model"])

    pca_estimator = fitted_models.get("Logistic Regression + PCA 90%")
    pca_components = None
    pca_variance = None
    if pca_estimator is not None:
        pca_obj = pca_estimator.named_steps["pca"]
        pca_components = int(pca_obj.n_components_)
        pca_variance = float(pca_obj.explained_variance_ratio_.sum())

    return {
        "cv_results": cv_results,
        "holdout_results": holdout_results,
        "fitted_models": fitted_models,
        "predictions": predictions,
        "y_test": y_test.to_numpy(),
        "best_name": best_name,
        "pca_components": pca_components,
        "pca_variance": pca_variance,
        "config": {
            "sample_size": effective_size,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "test_fraction": test_size,
            "random_state": random_state,
            "cv_folds": cv_folds,
            "knn_neighbors": knn_neighbors,
            "features": len(FEATURES),
        },
    }


def build_pca_profile(
    df: pd.DataFrame,
    sample_size: int = 15_000,
    random_state: int = RANDOM_STATE,
    visual_sample_size: int = 2_500,
) -> dict[str, Any]:
    """Fit exploratory PCA on training data only and prepare a light 2D sample."""
    X_train, _, y_train, _, effective_size = split_model_cohort(
        df, sample_size, TEST_SIZE, random_state
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    pca_full = PCA(svd_solver="full")
    pca_full.fit(X_scaled)
    explained = pca_full.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    def component_count(threshold: float) -> tuple[int, float]:
        idx = min(int(np.searchsorted(cumulative, threshold, side="left")), len(cumulative) - 1)
        return idx + 1, float(cumulative[idx])

    n90, v90 = component_count(0.90)
    n95, v95 = component_count(0.95)

    # A separate two-component projection is fitted only on X_train.
    pca_2d = PCA(n_components=2, svd_solver="full")
    pca_2d.fit(X_scaled)
    visual_n = min(visual_sample_size, len(X_train))
    if len(X_train) > visual_n:
        _, X_visual, _, y_visual = train_test_split(
            X_train,
            y_train,
            test_size=visual_n,
            random_state=random_state,
            stratify=y_train,
        )
    else:
        X_visual, y_visual = X_train, y_train
    projected = pca_2d.transform(scaler.transform(X_visual))
    projection = pd.DataFrame({
        "PC1": projected[:, 0],
        "PC2": projected[:, 1],
        "Kategori": y_visual.map(CLASS_NAMES).to_numpy(),
    })

    return {
        "explained": explained,
        "cumulative": cumulative,
        "n90": n90,
        "v90": v90,
        "n95": n95,
        "v95": v95,
        "projection": projection,
        "pca2_variance": float(pca_2d.explained_variance_ratio_.sum()),
        "sample_size": effective_size,
        "train_size": len(X_train),
    }
