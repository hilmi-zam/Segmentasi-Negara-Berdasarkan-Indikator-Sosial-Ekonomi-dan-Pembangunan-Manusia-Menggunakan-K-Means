"""Logika prediksi deployment K-Means, terpisah dari UI Streamlit.

Dipakai oleh `app.py` dan dapat diuji langsung tanpa menjalankan Streamlit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = HERE / "model" / "kmeans_country_model.joblib"

# Batas input yang wajar untuk validasi; bukan batas statistik dataset.
INPUT_BOUNDS = {
    "NY.GDP.PCAP.PP.KD": (100.0, 300_000.0),
    "SP.DYN.LE00.IN": (10.0, 100.0),
    "MYS": (0.0, 25.0),
    "SL.UEM.TOTL.ZS": (0.0, 100.0),
    "EG.ELC.ACCS.ZS": (0.0, 100.0),
}


def load_model(path: str | Path | None = None) -> dict[str, Any]:
    model_path = Path(path) if path else DEFAULT_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(
            f"Artefak model tidak ditemukan: {model_path}. "
            "Jalankan `python 08_Deployment_Model/train_model.py` terlebih dahulu."
        )
    bundle = joblib.load(model_path)
    # Kunci hasil groupby pandas dapat kembali sebagai string setelah serialisasi;
    # normalkan ke int agar UI dan logika prediksi memakai indeks yang sama.
    for key in ("cluster_names", "profiles_mean", "profiles_median", "cluster_sizes"):
        if key in bundle:
            bundle[key] = {int(k): v for k, v in bundle[key].items()}
    return bundle


def validate_values(bundle: dict[str, Any], values: dict[str, float]) -> None:
    for feature in bundle["features"]:
        if feature not in values:
            raise ValueError(f"Nilai untuk fitur {feature} belum diisi.")
        value = float(values[feature])
        low, high = INPUT_BOUNDS[feature]
        if not np.isfinite(value):
            raise ValueError(f"Nilai {feature} tidak valid.")
        if not low <= value <= high:
            raise ValueError(
                f"Nilai {feature} = {value:g} di luar rentang wajar {low:g}-{high:g}."
            )


def transform_input(bundle: dict[str, Any], values: dict[str, float]) -> np.ndarray:
    """Ubah input mentah menjadi matriks terstandardisasi (1 x n_fitur)."""
    validate_values(bundle, values)
    features = bundle["features"]
    frame = pd.DataFrame([[float(values[f]) for f in features]], columns=features)
    frame["NY.GDP.PCAP.PP.KD"] = np.log1p(frame["NY.GDP.PCAP.PP.KD"])
    return bundle["scaler"].transform(frame)


def predict(bundle: dict[str, Any], values: dict[str, float]) -> dict[str, Any]:
    """Tentukan cluster untuk satu profil indikator.

    Mengembalikan cluster, label, jarak ke tiap centroid (skala terstandardisasi),
    profil pembanding, koordinat PCA, dan negara terdekat dari data latih.
    """
    features = bundle["features"]
    X = transform_input(bundle, values)

    cluster = int(bundle["kmeans"].predict(X)[0])
    distances = bundle["kmeans"].transform(X)[0]
    order = np.argsort(distances)
    nearest_cluster = int(order[0])
    second_cluster = int(order[1])
    margin = float(distances[second_cluster] - distances[nearest_cluster])

    reference = bundle["reference"]
    ref_scaled = np.asarray(bundle["reference_scaled"], dtype=float)
    point_distances = np.linalg.norm(ref_scaled - X[0], axis=1)
    nearest_idx = np.argsort(point_distances)[:5]
    nearest = reference.iloc[nearest_idx][
        ["country_code", "country_name", "region", "income_level", "cluster_label"]
    ].copy()
    nearest["jarak"] = point_distances[nearest_idx].round(3)
    nearest = nearest.rename(
        columns={
            "country_code": "Kode",
            "country_name": "Negara",
            "region": "Region",
            "income_level": "Klasifikasi pendapatan",
            "cluster_label": "Cluster model",
        }
    )

    pca_point = bundle["pca"].transform(X)[0]
    profiles = bundle["profiles_mean"]
    profile = {
        f: float(profiles[str(cluster)][f]) if str(cluster) in profiles else float(profiles[cluster][f])
        for f in features
    }

    return {
        "cluster": cluster,
        "cluster_label": bundle["cluster_names"][str(cluster)]
        if str(cluster) in bundle["cluster_names"]
        else bundle["cluster_names"][cluster],
        "distance": float(distances[cluster]),
        "distance_margin": margin,
        "distances": {str(k): float(v) for k, v in enumerate(distances)},
        "nearest_cluster": nearest_cluster,
        "second_cluster": second_cluster,
        "cluster_size": int(
            bundle["cluster_sizes"].get(str(cluster), bundle["cluster_sizes"].get(cluster, 0))
        ),
        "profile": profile,
        "global_mean": {f: float(bundle["global_mean"][f]) for f in features},
        "pca_point": pca_point,
        "nearest_countries": nearest,
        "input": {f: float(values[f]) for f in features},
    }


def profile_table(bundle: dict[str, Any], prediction: dict[str, Any]) -> pd.DataFrame:
    """Tabel perbandingan input, rata-rata cluster, dan rata-rata global."""
    labels = bundle["feature_labels"]
    rows = []
    for feature in bundle["features"]:
        value = prediction["input"][feature]
        cluster_mean = prediction["profile"][feature]
        global_mean = prediction["global_mean"][feature]
        rows.append(
            {
                "Indikator": labels.get(feature, feature),
                "Input": value,
                "Rata-rata cluster": cluster_mean,
                "Rata-rata global": global_mean,
                "Selisih vs cluster": value - cluster_mean,
            }
        )
    return pd.DataFrame(rows)


def profile_frame(bundle: dict[str, Any]) -> pd.DataFrame:
    """Rata-rata indikator tiap cluster dalam satuan asli, plus ukuran cluster."""
    features = bundle["features"]
    rows = []
    for cluster_id, label in sorted(bundle["cluster_names"].items(), key=lambda item: int(item[0])):
        profile = bundle["profiles_mean"]
        values = profile[str(cluster_id)] if str(cluster_id) in profile else profile[cluster_id]
        row = {"cluster": int(cluster_id), "label": label}
        row.update({f: float(values[f]) for f in features})
        row["jumlah_negara"] = int(
            bundle["cluster_sizes"].get(str(cluster_id), bundle["cluster_sizes"].get(cluster_id, 0))
        )
        rows.append(row)
    return pd.DataFrame(rows)
