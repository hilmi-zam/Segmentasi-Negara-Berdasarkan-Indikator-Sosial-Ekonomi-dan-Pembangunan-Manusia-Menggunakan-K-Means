"""Latih ulang model K-Means dan simpan artefak siap-deploy.

Skrip ini mereplikasi preprocessing dan pemodelan pada
`04_Notebooks/03_data_preparation.ipynb` dan `04_kmeans_evaluation.ipynb`
(GDP log1p -> StandardScaler -> K-Means K=4, random_state=42, n_init=20),
lalu membungkus scaler, model, profil cluster, dan PCA ke satu file joblib.

Jalankan dari folder mana pun:
    python 08_Deployment_Model/train_model.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from native_ml import (
    NativeKMeans as KMeans,
    NativePCA as PCA,
    NativeStandardScaler as StandardScaler,
    native_adjusted_rand_score as adjusted_rand_score,
    native_normalized_mutual_info_score as normalized_mutual_info_score,
    native_silhouette_score as silhouette_score,
)

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
DATA_DIR = PROJECT_DIR / "03_Dataset"
MODEL_DIR = HERE / "model"
MODEL_PATH = MODEL_DIR / "kmeans_country_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

SELECTED_K = 4
RANDOM_STATE = 42
N_INIT = 20

FEATURES = [
    "NY.GDP.PCAP.PP.KD",
    "SP.DYN.LE00.IN",
    "MYS",
    "SL.UEM.TOTL.ZS",
    "EG.ELC.ACCS.ZS",
]

FEATURE_LABELS = {
    "NY.GDP.PCAP.PP.KD": "GDP per kapita (PPP, US$ konstan 2021)",
    "SP.DYN.LE00.IN": "Angka harapan hidup saat lahir (tahun)",
    "MYS": "Rata-rata lama sekolah (tahun)",
    "SL.UEM.TOTL.ZS": "Tingkat pengangguran (%)",
    "EG.ELC.ACCS.ZS": "Akses listrik (%)",
}


def load_training_data() -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    candidate_path = DATA_DIR / "candidate_dataset_2019_2022_undp_mys.csv"
    scaled_path = DATA_DIR / "features_scaled_2019_2022_undp_mys.csv"
    if not candidate_path.exists() or not scaled_path.exists():
        raise FileNotFoundError(
            "Dataset 03_Dataset tidak ditemukan. Jalankan skrip ini dari dalam "
            "folder proyek Tugas Akhir."
        )

    candidate = pd.read_csv(candidate_path)
    scaled = pd.read_csv(scaled_path)

    missing = set(FEATURES + ["country_code", "country_name", "region", "income_level"]) - set(
        candidate.columns
    )
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing)}")
    if candidate[FEATURES].isna().any().any():
        raise ValueError("Dataset kandidat masih memiliki missing value pada fitur.")
    if len(scaled) != len(candidate):
        raise ValueError("Jumlah baris features_scaled dan candidate tidak sama.")

    # Preprocessing identik dengan notebook 03: log1p pada GDP, lalu standardisasi.
    transformed = candidate[FEATURES].copy()
    transformed["NY.GDP.PCAP.PP.KD"] = np.log1p(transformed["NY.GDP.PCAP.PP.KD"])
    scaler = StandardScaler()
    X = scaler.fit_transform(transformed)

    # Pastikan hasil training ulang sama dengan artefak notebook (tidak menyimpang).
    saved_scaled = scaled.set_index("country_code").loc[candidate["country_code"], FEATURES]
    max_diff = float(np.abs(X - saved_scaled.to_numpy(dtype=float)).max())
    if max_diff > 1e-8:
        raise ValueError(
            f"Preprocessing menyimpang dari features_scaled notebook (selisih {max_diff:.2e})."
        )
    print(f"Preprocessing cocok dengan notebook (selisih maksimum {max_diff:.2e}).")

    return candidate, X, scaler


def derive_cluster_names(frame: pd.DataFrame) -> dict[int, str]:
    """Beri label deskriptif dari profil data, bukan ID cluster yang di-hardcode."""
    mean_gdp = frame.groupby("cluster")["NY.GDP.PCAP.PP.KD"].mean()
    low_cluster = int(mean_gdp.idxmin())
    high_cluster = int(mean_gdp.idxmax())
    middle = [int(c) for c in mean_gdp.index if int(c) not in (low_cluster, high_cluster)]
    if len(middle) != 2:
        raise ValueError(
            f"Pelabelan otomatis mengasumsikan dua cluster menengah, diperoleh {len(middle)}."
        )
    mean_unemployment = frame.groupby("cluster")["SL.UEM.TOTL.ZS"].mean()
    middle.sort(key=lambda c: mean_unemployment[c])
    return {
        low_cluster: "Pembangunan rendah",
        high_cluster: "Pembangunan tinggi",
        middle[0]: "Pembangunan menengah - pengangguran lebih rendah",
        middle[1]: "Pembangunan menengah - pengangguran lebih tinggi",
    }


def main() -> None:
    candidate, X, scaler = load_training_data()

    kmeans = KMeans(n_clusters=SELECTED_K, random_state=RANDOM_STATE, n_init=N_INIT)
    labels = kmeans.fit_predict(X)

    results = candidate[
        ["country_code", "country_name", "region", "income_level"] + FEATURES
    ].copy()
    results["cluster"] = labels
    cluster_names = derive_cluster_names(results)
    results["cluster_label"] = results["cluster"].map(cluster_names)

    # Sanitasi: ID cluster hasil fit ulang harus sama dengan output notebook.
    notebook_path = DATA_DIR / "country_clusters_2019_2022_undp_mys.csv"
    if notebook_path.exists():
        reference = pd.read_csv(notebook_path)
        same_cluster = (reference["cluster"].to_numpy() == labels).mean()
        if same_cluster < 1.0:
            print(
                "PERINGATAN: ID cluster berbeda dari output notebook "
                f"({same_cluster:.1%} sama); label tetap diturunkan dari profil data."
            )
        else:
            print("ID cluster identik dengan country_clusters notebook.")
        if "cluster_label" in reference.columns:
            ref_label = reference.set_index("country_code")["cluster_label"]
            aligned = results.set_index("country_code")["cluster_label"].reindex(ref_label.index)
            agree = float((aligned == ref_label).mean())
            print(f"Kesesuaian label deskriptif dengan notebook: {agree:.2%}")

    profiles_mean = results.groupby("cluster")[FEATURES].mean()
    profiles_median = results.groupby("cluster")[FEATURES].median()
    global_mean = candidate[FEATURES].mean()

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_coordinates = pca.fit_transform(X)

    silhouette = float(silhouette_score(X, labels))
    ari_income = float(adjusted_rand_score(results["income_level"], labels))
    nmi_income = float(normalized_mutual_info_score(results["income_level"], labels))
    income_crosstab = pd.crosstab(results["cluster_label"], results["income_level"])
    purity = float(income_crosstab.max(axis=1).sum() / len(results))

    bundle = {
        "features": FEATURES,
        "feature_labels": FEATURE_LABELS,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "cluster_names": cluster_names,
        "profiles_mean": profiles_mean.to_dict(orient="index"),
        "profiles_median": profiles_median.to_dict(orient="index"),
        "global_mean": global_mean.to_dict(),
        "cluster_sizes": results.groupby("cluster").size().to_dict(),
        "reference": results,
        "reference_scaled": X,
        "reference_pca": pca_coordinates,
        "training": {
            "n_countries": int(len(results)),
            "k": SELECTED_K,
            "random_state": RANDOM_STATE,
            "n_init": N_INIT,
            "silhouette": silhouette,
            "adjusted_rand_income": ari_income,
            "nmi_income": nmi_income,
            "majority_purity_income": purity,
            "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
            "data_period": "2019-2022",
            "trained_on": date.today().isoformat(),
        },
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)

    metadata = {
        "model_file": MODEL_PATH.name,
        "algorithm": "K-Means Clustering",
        "features": FEATURES,
        "feature_labels": FEATURE_LABELS,
        "cluster_names": {str(k): v for k, v in cluster_names.items()},
        "cluster_sizes": {str(k): int(v) for k, v in bundle["cluster_sizes"].items()},
        "training": bundle["training"],
        "library_versions": {
            "implementation": "native Python + NumPy",
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nModel tersimpan: {MODEL_PATH}")
    print(f"Metadata tersimpan: {METADATA_PATH}")
    print(f"Silhouette K={SELECTED_K}: {silhouette:.4f}")
    print("Ukuran cluster:")
    for cluster_id in sorted(cluster_names):
        print(
            f"  {cluster_id} -> {cluster_names[cluster_id]} "
            f"({int((labels == cluster_id).sum())} negara)"
        )


if __name__ == "__main__":
    main()
