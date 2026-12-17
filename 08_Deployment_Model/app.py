"""Aplikasi Streamlit untuk menampilkan hasil segmentasi K-Means pembangunan negara.

Jalankan:
    streamlit run 08_Deployment_Model/app.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi halaman & pemuatan artefak
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Segmentasi Pembangunan Negara - K-Means",
    page_icon="🌍",
    layout="wide",
)

from deployment_utils import load_model, profile_frame  # noqa: E402

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model" / "kmeans_country_model.joblib"

COLORS = {0: "#4C78A8", 1: "#F58518", 2: "#54A24B", 3: "#E45756"}

GDP = "NY.GDP.PCAP.PP.KD"
LIFE = "SP.DYN.LE00.IN"
MYS = "MYS"
UNEMP = "SL.UEM.TOTL.ZS"
ELEC = "EG.ELC.ACCS.ZS"

SHORT_LABELS = {
    GDP: "GDP per kapita (US$)",
    LIFE: "Harapan hidup (thn)",
    MYS: "Lama sekolah (thn)",
    UNEMP: "Pengangguran (%)",
    ELEC: "Akses listrik (%)",
}


@st.cache_resource(show_spinner="Memuat model K-Means...")
def get_bundle():
    return load_model(MODEL_PATH)


def format_value(feature: str, value: float) -> str:
    if feature == GDP:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def render_pca_overview(bundle: dict) -> None:
    reference = bundle["reference"]
    coords = np.asarray(bundle["reference_pca"])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for cluster_id in sorted(bundle["cluster_names"], key=lambda c: int(c)):
        mask = reference["cluster"].to_numpy() == int(cluster_id)
        label_text = bundle["cluster_names"][int(cluster_id)].replace(" - ", " – ")
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=42,
            alpha=0.78,
            color=COLORS.get(int(cluster_id), "#888888"),
            edgecolor="white",
            linewidth=0.4,
            label=f"Segmen {cluster_id}: {label_text} (n={int(mask.sum())})",
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Persebaran 173 Negara Berdasarkan Segmen pada Ruang PCA")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8.5, loc="best", frameon=True)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_segment_directory_tab(bundle: dict) -> None:
    reference = bundle["reference"].copy()
    total_countries = len(reference)

    st.subheader("Ringkasan Anggota Setiap Segmen")
    sorted_ids = sorted(bundle["cluster_names"], key=lambda c: int(c))
    cols = st.columns(len(sorted_ids))
    for col, cid in zip(cols, sorted_ids):
        count = int(bundle["cluster_sizes"][int(cid)])
        pct = (count / total_countries) * 100
        label = bundle["cluster_names"][int(cid)].replace(" - ", " – ")
        with col:
            st.metric(
                label=f"Segmen {cid}",
                value=f"{count} negara",
                delta=f"{pct:.1f}% dari total",
                delta_color="off",
            )
            st.caption(label)

    st.divider()
    st.subheader("Daftar Lengkap Negara per Segmen")

    # Kontrol filter opsional untuk memudahkan eksplorasi daftar
    f_col1, f_col2, f_col3 = st.columns([1.2, 1.2, 1.4])
    segment_options = ["Semua Segmen"] + [
        f"Segmen {cid} — {bundle['cluster_names'][int(cid)].replace(' - ', ' – ')}"
        for cid in sorted_ids
    ]
    with f_col1:
        selected_segment = st.selectbox("Filter Segmen", segment_options)
    with f_col2:
        regions = ["Semua Region"] + sorted(reference["region"].dropna().unique().tolist())
        selected_region = st.selectbox("Filter Region", regions)
    with f_col3:
        search_query = st.text_input(
            "Cari Negara (opsional)",
            placeholder="Ketik nama atau kode negara, misal: Indonesia",
        ).strip()

    filtered = reference.copy()
    if selected_segment != "Semua Segmen":
        chosen_id = int(selected_segment.split(" — ")[0].replace("Segmen ", ""))
        filtered = filtered[filtered["cluster"] == chosen_id]
    if selected_region != "Semua Region":
        filtered = filtered[filtered["region"] == selected_region]
    if search_query:
        mask_name = filtered["country_name"].str.contains(search_query, case=False, na=False)
        mask_code = filtered["country_code"].str.contains(search_query, case=False, na=False)
        filtered = filtered[mask_name | mask_code]

    filtered = filtered.sort_values(["cluster", "country_name"]).reset_index(drop=True)

    display = filtered[
        [
            "country_code",
            "country_name",
            "cluster",
            "cluster_label",
            "region",
            "income_level",
            GDP,
            LIFE,
            MYS,
            UNEMP,
            ELEC,
        ]
    ].copy()
    display["cluster_label"] = display["cluster_label"].str.replace(" - ", " – ", regex=False)
    display = display.rename(
        columns={
            "country_code": "Kode",
            "country_name": "Negara",
            "cluster": "ID Segmen",
            "cluster_label": "Nama Segmen",
            "region": "Region",
            "income_level": "Kategori Pendapatan",
            **SHORT_LABELS,
        }
    )

    st.caption(f"Menampilkan **{len(display)}** dari **{total_countries}** negara.")
    st.dataframe(
        display,
        hide_index=True,
        use_container_width=True,
        column_config={
            "ID Segmen": st.column_config.NumberColumn(format="%d", width="small"),
            SHORT_LABELS[GDP]: st.column_config.NumberColumn(format="%,.0f"),
            SHORT_LABELS[LIFE]: st.column_config.NumberColumn(format="%.2f"),
            SHORT_LABELS[MYS]: st.column_config.NumberColumn(format="%.2f"),
            SHORT_LABELS[UNEMP]: st.column_config.NumberColumn(format="%.2f"),
            SHORT_LABELS[ELEC]: st.column_config.NumberColumn(format="%.2f"),
        },
    )

    csv_bytes = display.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh Daftar Segmen (CSV)",
        data=csv_bytes,
        file_name="daftar_segmen_pembangunan_negara.csv",
        mime="text/csv",
    )


def render_profile_tab(bundle: dict) -> None:
    st.subheader("Profil Rata-Rata Setiap Segmen")
    profiles = profile_frame(bundle)
    display = profiles.copy()
    display["label"] = display["label"].str.replace(" - ", " – ", regex=False)
    for feature in bundle["features"]:
        display[feature] = [format_value(feature, value) for value in display[feature]]
    display = display.rename(
        columns={
            "cluster": "Segmen",
            "label": "Nama Segmen",
            "jumlah_negara": "Jumlah Negara",
            **SHORT_LABELS,
        }
    )
    st.dataframe(display, hide_index=True, use_container_width=True)

    st.divider()
    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        st.subheader("Peta Persebaran Segmen (PCA 2D)")
        render_pca_overview(bundle)
        explained = bundle["training"]["pca_explained_variance"]
        st.caption(
            f"PC1 + PC2 menjelaskan {sum(explained) * 100:.2f}% varians data. "
            "PCA digunakan khusus untuk visualisasi 2D."
        )

    with col_right:
        st.subheader("Jumlah Negara per Segmen")
        sizes = pd.DataFrame(
            {
                "Segmen": [
                    f"Segmen {c}: {bundle['cluster_names'][int(c)].replace(' - ', ' – ')}"
                    for c in sorted(bundle["cluster_names"], key=lambda c: int(c))
                ],
                "Jumlah Negara": [
                    int(bundle["cluster_sizes"][int(c)])
                    for c in sorted(bundle["cluster_names"], key=lambda c: int(c))
                ],
            }
        )
        st.bar_chart(sizes.set_index("Segmen"), height=390)

    st.divider()
    st.subheader("Perbandingan Profil dalam Skor Standar (Z-Score)")
    features = bundle["features"]
    raw = pd.DataFrame(
        [
            {
                feature: profiles.loc[profiles["cluster"] == int(cluster_id), feature].iloc[0]
                for feature in features
            }
            for cluster_id in sorted(bundle["cluster_names"], key=lambda c: int(c))
        ]
    )
    raw[GDP] = np.log1p(raw[GDP])
    scaled = pd.DataFrame(
        bundle["scaler"].transform(raw),
        columns=features,
    )
    scaled.insert(
        0,
        "Segmen",
        [
            f"Segmen {cluster_id}: {bundle['cluster_names'][int(cluster_id)].replace(' - ', ' – ')}"
            for cluster_id in sorted(bundle["cluster_names"], key=lambda c: int(c))
        ],
    )
    scaled = scaled.rename(columns=SHORT_LABELS).set_index("Segmen")
    st.bar_chart(scaled, height=400)
    st.caption(
        "Nilai 0 menunjukkan rata-rata seluruh 173 negara. Nilai positif/negatif "
        "menunjukkan posisi relatif segmen terhadap rata-rata global pada skala terstandardisasi."
    )


def render_about_tab(bundle: dict) -> None:
    info = bundle["training"]
    st.subheader("Tentang Model Segmentasi")
    st.markdown(
        f"""
Model ini merupakan hasil **K-Means Clustering ($K={info['k']}$)** terhadap profil rata-rata
**{info['n_countries']} negara** pada periode **{info['data_period']}**. Aplikasi ini
berfungsi untuk menampilkan hasil segmentasi ketimpangan pembangunan secara deskriptif
berdasarkan lima indikator sosial-ekonomi.

**Alur Pemrosesan & Pemilihan $K$**

1. Nilai GDP per kapita ditransformasi menggunakan `log1p` untuk mengurangi kemencengan (*skewness*).
2. Kelima indikator distandardisasi menggunakan `StandardScaler`.
3. Evaluasi $K=2$ hingga $K=10$ menunjukkan lonjakan positif **Silhouette Score** yang paling
   signifikan pada transisi $K=3 \\to K=4$ ($+0.0244$) disertai penurunan tajam pada kurva Elbow,
   sehingga $K=4$ dipilih sebagai jumlah segmen paling efisien.
4. Label setiap segmen diturunkan dari karakteristik rata-rata GDP per kapita dan tingkat pengangguran.

**Indikator yang Digunakan**

| Indikator | Kode | Satuan |
|---|---|---|
| GDP per kapita PPP | `NY.GDP.PCAP.PP.KD` | US$ konstan 2021 |
| Angka harapan hidup | `SP.DYN.LE00.IN` | tahun |
| Rata-rata lama sekolah | `MYS` | tahun |
| Tingkat pengangguran | `SL.UEM.TOTL.ZS` | persen |
| Akses listrik | `EG.ELC.ACCS.ZS` | persen |

**Metrik Evaluasi Model**

| Metrik | Nilai |
|---|---|
| Silhouette Score ($K={info['k']}$) | {info['silhouette']:.4f} |
| ARI vs klasifikasi pendapatan Bank Dunia | {info['adjusted_rand_income']:.4f} |
| NMI vs klasifikasi pendapatan Bank Dunia | {info['nmi_income']:.4f} |
| Majority purity vs klasifikasi pendapatan | {info['majority_purity_income'] * 100:.2f}% |
| Varians dijelaskan PC1 + PC2 | {sum(info['pca_explained_variance']) * 100:.2f}% |

**Keterbatasan**

- Data merupakan agregat periode 2019–2022 sehingga tidak otomatis merepresentasikan tahun di luar periode tersebut.
- Segmentasi bersifat deskriptif untuk pemetaan profil pembangunan dan tidak menunjukkan hubungan sebab-akibat.
"""
    )
    st.caption(
        f"Artefak: `{MODEL_PATH.name}` · dilatih {info['trained_on']} · "
        f"random_state={info['random_state']}, n_init={info['n_init']}"
    )


def main() -> None:
    bundle = get_bundle()
    training = bundle["training"]

    st.title("🌍 Dashboard Segmentasi Pembangunan Negara")
    st.markdown(
        "**Segmentasi ketimpangan pembangunan menggunakan metode K-Means** berdasarkan "
        "lima indikator sosial-ekonomi dan pembangunan manusia (periode 2019–2022)."
    )

    top1, top2, top3, top4 = st.columns(4)
    top1.metric("Jumlah Segmen (K)", training["k"])
    top2.metric("Total Negara", training["n_countries"])
    top3.metric("Silhouette Score", f"{training['silhouette']:.4f}")
    top4.metric("Varians PCA (2D)", f"{sum(training['pca_explained_variance']) * 100:.2f}%")

    tab_directory, tab_profile, tab_about = st.tabs(
        ["📋 Daftar Segmen & Negara", "📊 Profil & Visualisasi Segmen", "ℹ️ Tentang Model"]
    )

    with tab_directory:
        render_segment_directory_tab(bundle)

    with tab_profile:
        render_profile_tab(bundle)

    with tab_about:
        render_about_tab(bundle)

    st.divider()
    st.caption(
        "Tugas Akhir SPK & KTI · Segmentasi Pembangunan Negara (K-Means) · "
        "Sumber data: World Bank WDI dan UNDP HDR (periode 2019–2022)."
    )


if __name__ == "__main__":
    main()
