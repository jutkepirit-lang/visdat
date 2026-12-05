from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_recall_fscore_support, r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import streamlit as st


@st.cache_resource
def train_ml_models(df: pd.DataFrame) -> Dict[str, object]:
    cluster_features = [
        "skor_kerawanan", "curah_hujan", "kepadatan_penduduk",
        "rth_persen", "kemiringan_lereng",
    ]
    X_cluster = df[cluster_features].copy()
    cluster_scaler = StandardScaler()
    X_cluster_scaled = cluster_scaler.fit_transform(X_cluster)

    elbow = []
    silhouette = []
    cluster_range = range(2, min(8, len(df)))
    for k in cluster_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X_cluster_scaled)
        elbow.append(model.inertia_)
        from sklearn.metrics import silhouette_score
        silhouette.append(silhouette_score(X_cluster_scaled, labels))

    optimal_k = int(cluster_range[np.argmax(silhouette)])
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=20)
    cluster_labels = kmeans.fit_predict(X_cluster_scaled)
    df = df.copy()
    df["klaster"] = cluster_labels
    df["klaster"] = df["klaster"].astype(str)

    cluster_profiles = df.groupby("klaster")[cluster_features].mean().round(2)

    regression_features = [
        "rth_persen", "curah_hujan", "kepadatan_penduduk",
        "kemiringan_lereng", "elevasi",
    ]
    X_reg = df[regression_features]
    y_reg = df["skor_kerawanan"]
    X_train, X_test, y_train, y_test = train_test_split(
        X_reg, y_reg, test_size=0.25, random_state=42
    )
    regression = LinearRegression()
    regression.fit(X_train, y_train)
    y_pred = regression.predict(X_test)
    regression_metrics = {
        "R2": r2_score(y_test, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "MAE": mean_absolute_error(y_test, y_pred),
    }
    df["prediksi_dampak"] = np.round(regression.predict(X_reg).clip(0, 100), 2)

    conditions = (
        (df["skor_kerawanan"] >= 58) | (
            (df["skor_kerawanan"] >= 45) & (df["kapasitas_ruang_hijau"] >= 55)
        )
    )
    df["prioritas"] = np.select(
        [conditions, df["skor_kerawanan"] >= 35],
        ["Prioritas Tinggi", "Prioritas Sedang"],
        default="Prioritas Rendah",
    )

    svm_features = [
        "skor_kerawanan", "curah_hujan", "kepadatan_penduduk",
        "kemiringan_lereng", "rth_persen", "kapasitas_ruang_hijau",
    ]
    X_svm = df[svm_features]
    y_svm = df["prioritas"]
    X_train, X_test, y_train, y_test = train_test_split(
        X_svm, y_svm, test_size=0.25, random_state=42, stratify=y_svm
    )
    svm_scaler = StandardScaler()
    X_train_scaled = svm_scaler.fit_transform(X_train)
    X_test_scaled = svm_scaler.transform(X_test)
    svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
    svm.fit(X_train_scaled, y_train)
    svm_pred = svm.predict(X_test_scaled)
    df["prioritas_svm"] = svm.predict(svm_scaler.transform(X_svm))

    labels = ["Prioritas Tinggi", "Prioritas Sedang", "Prioritas Rendah"]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, svm_pred, labels=labels, zero_division=0
    )
    svm_metrics = {
        "Accuracy": accuracy_score(y_test, svm_pred),
        "Precision": float(np.mean(precision)),
        "Recall": float(np.mean(recall)),
        "F1": float(np.mean(f1)),
        "labels": labels,
        "per_class": pd.DataFrame({
            "Prioritas": labels,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Support": support,
        }),
        "confusion_matrix": confusion_matrix(y_test, svm_pred, labels=labels),
    }

    df["selisih_prediksi"] = np.round(df["prediksi_dampak"] - df["skor_kerawanan"], 2)
    return {
        "df": df,
        "cluster_features": cluster_features,
        "cluster_scaler": cluster_scaler,
        "kmeans": kmeans,
        "elbow": list(elbow),
        "silhouette": list(silhouette),
        "cluster_range": list(cluster_range),
        "cluster_profiles": cluster_profiles,
        "optimal_k": optimal_k,
        "regression_features": regression_features,
        "regression": regression,
        "regression_metrics": regression_metrics,
        "svm_features": svm_features,
        "svm_scaler": svm_scaler,
        "svm": svm,
        "svm_metrics": svm_metrics,
    }


def simulate_green_infrastructure(
    model: Dict[str, object],
    row: pd.Series,
    additional_rth: float,
) -> Tuple[float, float]:
    features = model["regression_features"]
    values = row[features].copy()
    values["rth_persen"] = min(100.0, float(values["rth_persen"]) + additional_rth)
    prediction = float(model["regression"].predict(pd.DataFrame([values[features]])[features])[0])
    prediction = float(np.clip(prediction, 0, 100))
    baseline = float(row["skor_kerawanan"])
    return prediction, baseline - prediction
