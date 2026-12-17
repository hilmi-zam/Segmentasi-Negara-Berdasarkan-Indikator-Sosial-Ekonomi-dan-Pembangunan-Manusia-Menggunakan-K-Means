# 08 — Deployment Model

Paket deployment untuk model **K-Means Clustering** penelitian:

> Pengelompokan Negara Berdasarkan Indikator Sosial-Ekonomi dan Pembangunan Manusia
> Menggunakan K-Means

Aplikasi dibuat dengan **Streamlit** dan memakai artefak **`.joblib`** (pilihan format
yang diperbolehkan materi untuk model scikit-learn). Model neural network/Keras tidak
digunakan, sehingga tidak ada file `.h5`.

---

## 1. Apakah proyek ini perlu dan bisa di-deploy?

**Perlu.** Materi *Deployment Model* menyatakan bahwa model SPK yang sudah dievaluasi
masih berupa model dan belum layak dipakai end-user sampai diimplementasikan. Latihan di
akhir materi juga secara eksplisit meminta deployment model final proyek dengan
Streamlit.

**Bisa.** Model penelitian ini adalah K-Means dengan lima fitur numerik dan empat
cluster. Pola input → preprocessing → prediksi cluster bersifat deterministik dan ringan,
sehingga dapat dibungkus menjadi aplikasi web interaktif. Pengguna non-teknis cukup
memasukkan lima indikator dan langsung memperoleh profil cluster, pembanding rata-rata,
posisi PCA, serta negara terdekat.

Yang **tidak** dilakukan deployment ini: prediksi deret waktu, klasifikasi risiko, atau
klaim kausal. K-Means hanya menempatkan profil pada cluster terdekat dari model yang
sudah dilatih.

---

## 2. Isi folder

| File / folder | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit: form input, hasil cluster, profil, PCA, negara terdekat |
| `deployment_utils.py` | Logika validasi input, transformasi, dan prediksi (dapat diuji tanpa UI) |
| `train_model.py` | Melatih ulang K-Means dan membuat artefak deployment |
| `model/kmeans_country_model.joblib` | Scaler, K-Means, PCA, profil cluster, dan data referensi |
| `model/model_metadata.json` | Model card ringkas: fitur, metrik, versi library |
| `requirements-deployment.txt` | Dependensi aplikasi |
| `Dockerfile` | Kemasan container opsional |
| `.streamlit/config.toml` | Tema dan konfigurasi server |

Folder `03_Dataset` **tidak diperlukan saat runtime**. Data referensi untuk pencarian
negara terdekat sudah dibundel di artefak model (±22 KB), sehingga folder deployment
dapat dipindahkan atau diunggah sendiri.

---

## 3. Cara menjalankan

### 3.1 Lingkungan lokal (Windows PowerShell)

```powershell
cd "08_Deployment_Model"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-deployment.txt
streamlit run app.py
```

Browser akan membuka `http://localhost:8501`.

Artefak model sudah disertakan. Latih ulang hanya jika data atau konfigurasi berubah:

```powershell
python train_model.py
```

Skrip tersebut memverifikasi bahwa preprocessing menghasilkan nilai yang sama dengan
`03_Dataset/features_scaled_2019_2022_undp_mys.csv` (selisih < 1e-8) dan bahwa ID cluster
identik dengan output notebook. Metrik yang dihasilkan juga sama dengan paper:

- Silhouette K=4 = **0,3574**
- ARI vs klasifikasi pendapatan = **0,469**
- NMI = **0,513**
- Majority purity = **67,63%**
- PCA PC1+PC2 = **86,98%**

### 3.2 Docker (opsional)

Dari dalam folder `08_Deployment_Model`:

```powershell
docker build -t kmeans-negara .
docker run --rm -p 8501:8501 kmeans-negara
```

Buka `http://localhost:8501`.

### 3.3 Streamlit Community Cloud (opsional)

1. Unggah folder ini (minimal `app.py`, `deployment_utils.py`, `model/`, dan
   `requirements-deployment.txt`) ke repositori GitHub.
2. Buka <https://share.streamlit.io>, pilih repositori dan branch.
3. Isi *Main file path*: `08_Deployment_Model/app.py` (sesuaikan dengan lokasi folder).
4. Deploy. File model sudah ikut repositori, jadi tidak perlu dataset mentah.

---

## 4. Alur kerja aplikasi

1. Pengguna memilih negara contoh (opsional) atau mengisi lima indikator manual.
2. Input divalidasi terhadap rentang wajar.
3. GDP per kapita ditransformasi `log1p`, lalu kelima fitur distandardisasi dengan
   `StandardScaler` yang sama dengan data latih.
4. K-Means menghitung jarak ke empat centroid; cluster terdekat dipilih.
5. Aplikasi menampilkan label cluster, jarak, perbandingan dengan rata-rata cluster dan
   global, posisi pada bidang PCA, serta lima negara terdekat.

Label cluster diturunkan dari profil data (GDP terendah/tertinggi dan pengangguran pada
dua cluster menengah), bukan dari nomor cluster yang di-hardcode. Karena itu label tetap
konsisten meskipun urutan ID berubah.

---

## 5. Model card ringkas

| Item | Detail |
|---|---|
| Algoritma | K-Means Clustering, K=4, `random_state=42`, `n_init=20` |
| Data latih | 173 negara, rata-rata indikator 2019–2022 |
| Fitur | GDP per kapita PPP; harapan hidup; rata-rata lama sekolah (MYS); pengangguran; akses listrik |
| Preprocessing | `log1p` GDP, lalu `StandardScaler` pada lima fitur |
| Ukuran cluster | 38 / 58 / 57 / 20 negara |
| Evaluasi | Silhouette 0,3574; stabilitas 10 seed ARI 0,993 (lihat paper) |
| Format artefak | `joblib` (berisi scaler, KMeans, PCA, profil, data referensi) |
| Keluaran | Label cluster + jarak ke centroid, bukan probabilitas |

### Batasan

- Data berupa agregat periode 2019–2022; tidak otomatis berlaku untuk tahun lain.
- Clustering bergantung pada pemilihan indikator, standardisasi, dan K.
- Input ekstrem dapat berjarak jauh dari semua centroid; aplikasi menampilkan peringatan
  bila dua cluster terdekat berjarak dekat.
- Hasil bersifat deskriptif dan bukan penilaian normatif atau bukti kausalitas.
- Nilai *life expectancy* CAF 2022 yang tidak plausibel tetap ada di data latih (dampak
  sekitar 0,7 tahun pada cluster rendah), sebagaimana dicatat pada laporan audit.

---

## 6. Pemetaan ke materi perkuliahan

| Tahapan materi | Implementasi di folder ini |
|---|---|
| Persiapan model | Model dilatih ulang dan diekspor ke `model/kmeans_country_model.joblib` |
| Format model Python | `.joblib` untuk scikit-learn (materi juga menyebut `.pkl`/`.joblib`) |
| Infrastruktur | Streamlit lokal; Dockerfile disediakan |
| Integrasi | Logika prediksi dipisah di `deployment_utils.py`, siap dipanggil UI/API lain |
| Monitoring & evaluasi | Metrik dan tanggal latih tersimpan di `model_metadata.json`; halaman **Tentang model** |
| Pembaruan/retraining | Jalankan ulang `train_model.py` dengan dataset baru |

---

## 7. Troubleshooting

- **`FileNotFoundError` model** — jalankan `python train_model.py` dari folder ini.
- **Peringatan versi scikit-learn saat memuat joblib** — gunakan versi pada
  `requirements-deployment.txt`; artefak dibuat dengan scikit-learn 1.9.1.
- **Port 8501 dipakai** — `streamlit run app.py --server.port 8502`.
- **Ingin memakai model dari notebook** — jalankan `train_model.py`, bukan menyimpan
  `final_model` notebook secara terpisah, agar scaler dan label ikut tersimpan.
