# Segmentasi Negara Berdasarkan Indikator Sosial-Ekonomi dan Pembangunan Manusia Menggunakan K-Means

Proyek ini melakukan **segmentasi ketimpangan pembangunan terhadap 173 negara** pada periode **2019–2022** menggunakan algoritma **K-Means Clustering** yang diimplementasikan secara **native dengan Python + NumPy** (tanpa `scikit-learn`). Data bersumber dari *World Development Indicators* (WDI) Bank Dunia dan *Human Development Report* (HDR) UNDP dengan lima indikator utama:

1. **GDP per kapita PPP** (`NY.GDP.PCAP.PP.KD`)
2. **Angka harapan hidup saat lahir** (`SP.DYN.LE00.IN`)
3. **Rata-rata lama sekolah / *Mean Years of Schooling*** (`MYS`)
4. **Tingkat pengangguran** (`SL.UEM.TOTL.ZS`)
5. **Akses listrik** (`EG.ELC.ACCS.ZS`)

Berdasarkan evaluasi $K=2$ hingga $K=10$, **$K=4$** dipilih karena menunjukkan lonjakan positif *Silhouette Score* paling signifikan pada transisi $K=3 \to K=4$ (`0,3341` $\to$ `0,3574`, $\Delta = +0,0233$) disertai penurunan kurva Elbow yang tajam. Keempat segmen yang terbentuk adalah:
- **Segmen 0:** Pembangunan menengah – pengangguran lebih tinggi (20 negara)
- **Segmen 1:** Pembangunan menengah – pengangguran lebih rendah (57 negara)
- **Segmen 2:** Pembangunan tinggi (58 negara)
- **Segmen 3:** Pembangunan rendah (38 negara)

---

## Hal yang Bisa Dilakukan Pengunjung di Repository Ini

1. **Menjelajahi Analisis & Kode Native (`04_Notebooks/`)**
   - Membuka dan menjalankan 4 notebook berurutan (`01_import_data.ipynb` s.d. `04_kmeans_evaluation.ipynb`) secara lokal maupun di Google Colab.
   - Melihat implementasi native `NativeStandardScaler`, `NativeKMeans` (K-Means++), `NativePCA`, serta perhitungan metrik evaluasi (*Silhouette Score*, *Davies-Bouldin*, *Calinski-Harabasz*, ARI, dan NMI).
2. **Mengakses Dataset & Hasil Evaluasi (`03_Dataset/`)**
   - Melihat dataset bersih, hasil standardisasi, daftar segmen 173 negara (`country_clusters_2019_2022_undp_mys.csv`), tabel metrik evaluasi (`kmeans_evaluation_metrics.csv`), serta grafik Elbow, Silhouette, dan PCA 2D.
3. **Menjalankan Dashboard Segmentasi Interaktif (`08_Deployment_Model/`)**
   - Melihat ringkasan jumlah dan persentase anggota pada keempat segmen.
   - Menelusuri **daftar lengkap 173 negara beserta segmennya** dengan filter **Segmen**, **Region**, dan kolom pencarian nama/kode negara.
   - Mengunduh tabel daftar segmen hasil filter dalam format **CSV**.
   - Membandingkan profil indikator antar-segmen melalui grafik **skor standar (*z-score*)** dan **peta persebaran PCA 2D**.

---

## Cara Menjalankan Dashboard Streamlit Secara Lokal

```bash
pip install -r 08_Deployment_Model/requirements-deployment.txt
streamlit run 08_Deployment_Model/app.py
```

---

## Struktur Folder Utama

- `03_Dataset/` — Dataset mentah terintegrasi, fitur terstandardisasi, hasil segmentasi, dan visualisasi grafik.
- `04_Notebooks/` — Notebook tahapan proyek (`01_import_data.ipynb` hingga `04_kmeans_evaluation.ipynb`).
- `08_Deployment_Model/` — Aplikasi dashboard Streamlit (`app.py`), modul ML native (`native_ml.py`), skrip pelatihan (`train_model.py`), dan artefak model (`model/`).
