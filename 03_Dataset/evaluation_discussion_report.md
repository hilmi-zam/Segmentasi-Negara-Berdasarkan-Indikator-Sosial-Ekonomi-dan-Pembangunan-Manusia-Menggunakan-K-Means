# Laporan Evaluasi dan Diskusi — Hasil Final Notebook

**Tanggal pembaruan:** 23 November 2026  
**Dataset:** Empat indikator WDI + UNDP Mean Years of Schooling, periode 2019–2022  
**Jumlah negara:** 173  
**Metode:** K-Means, lima fitur terstandardisasi  
**K terpilih:** 4

## 1. Pemilihan K

Notebook final yang dijalankan ulang menghasilkan Silhouette tertinggi pada K=2 (0,472), dengan kelompok berukuran 122 dan 51 negara. K=2 adalah pemisahan paling kompak menurut metrik Silhouette, tetapi menghasilkan pembagian biner yang terlalu umum untuk tujuan penelitian memetakan profil pembangunan multidimensi.

Di antara K=3 sampai K=10, K=4 memiliki Silhouette tertinggi (0,357), sedikit lebih tinggi dari K=5 (0,356). K=4 membentuk empat kelompok berukuran 38, 58, 57, dan 20. Mean ARI lintas sepuluh seed adalah 0,993 (minimum 0,984, maksimum 1,000). K=4 dipilih sebagai kompromi: mempertahankan pemisahan lebih rinci daripada K=2, memperbaiki Silhouette dibanding K=3, dan memisahkan dua profil pembangunan menengah yang terutama berbeda pada pengangguran.

Pemilihan ini tetap keputusan analitis, bukan nilai K yang unik atau pasti benar. K=2 tetap perlu dilaporkan sebagai alternatif dengan Silhouette tertinggi.

## 2. Profil Empat Cluster

| Label deskriptif | Jumlah negara | GDP PPP rata-rata | Harapan hidup | MYS | Pengangguran | Akses listrik |
|---|---:|---:|---:|---:|---:|---:|
| Pembangunan rendah | 38 | 3.370,640 | 61,994 tahun | 4,795 tahun | 5,515% | 45,082% |
| Pembangunan tinggi | 58 | 53.098,251 | 79,219 tahun | 12,161 tahun | 5,717% | 99,904% |
| Menengah – pengangguran lebih rendah | 57 | 13.275,042 | 72,066 tahun | 8,540 tahun | 6,588% | 96,810% |
| Menengah – pengangguran lebih tinggi | 20 | 14.051,970 | 70,154 tahun | 8,900 tahun | 20,071% | 87,595% |

Label merupakan ringkasan deskriptif dari profil rata-rata, bukan kategori pembangunan resmi.

## 3. Profil Median

| Label deskriptif | GDP PPP median | Harapan hidup median | MYS median | Pengangguran median | Akses listrik median |
|---|---:|---:|---:|---:|---:|
| Pembangunan rendah | 2.839,004 | 62,380 tahun | 4,769 tahun | 4,070% | 46,900% |
| Pembangunan tinggi | 47.604,238 | 80,928 tahun | 12,414 tahun | 5,039% | 100,000% |
| Menengah – pengangguran lebih rendah | 12.810,382 | 71,846 tahun | 8,800 tahun | 5,670% | 99,625% |
| Menengah – pengangguran lebih tinggi | 13.619,462 | 71,248 tahun | 9,066 tahun | 19,380% | 96,188% |

## 4. Perbandingan dengan Kategori Pendapatan

| Cluster | High income | Low income | Lower middle income | Upper middle income |
|---|---:|---:|---:|---:|
| Pembangunan rendah | 0 | 19 | 19 | 0 |
| Pembangunan tinggi | 52 | 0 | 0 | 6 |
| Menengah – pengangguran lebih rendah | 3 | 0 | 20 | 34 |
| Menengah – pengangguran lebih tinggi | 1 | 1 | 6 | 12 |

ARI = 0,469; NMI = 0,513; majority purity = 67,63%. Kategori pendapatan merupakan pembanding deskriptif, bukan label kebenaran. Jika metadata income level tidak merujuk tepat pada tahun analisis, metrik kesesuaian tidak boleh disebut validasi temporal.

## 5. Temuan

- Cluster tinggi memiliki rata-rata GDP, harapan hidup, MYS, dan akses listrik tertinggi.
- Cluster rendah memiliki capaian rata-rata terendah pada indikator tersebut.
- Dua cluster menengah memiliki GDP dan MYS yang berdekatan, tetapi perbedaan pengangguran rata-rata sekitar 13,5 poin persentase.
- Silhouette K=4 sebesar 0,357 menunjukkan pemisahan moderat, sedangkan stabilitas seed yang tinggi menunjukkan hasil algoritma relatif konsisten pada konfigurasi yang digunakan.
- PCA PC1 dan PC2 menjelaskan 66,71% dan 20,27% varians; total 86,98%. PCA hanya digunakan untuk visualisasi.

## 6. Limitasi

1. Clustering mengidentifikasi kemiripan, bukan sebab-akibat.
2. K-Means peka terhadap skala, outlier, dan bentuk cluster.
3. Outlier IQR ditandai tetapi dipertahankan; sensitivity test outlier belum dilakukan.
4. Pengeluaran negara tanpa imputasi mengurangi risiko nilai sintetis pada jarak, tetapi dapat menimbulkan bias cakupan.
5. Rata-rata 2019–2022 menyembunyikan variasi tahunan dan meliputi pandemi serta periode pemulihan.
6. Gini dan poverty headcount tidak digunakan karena coverage rendah.
7. Kategori pendapatan digunakan sebagai metadata pembanding, bukan ground truth dan belum tentu historis untuk seluruh periode.
8. Silhouette 0,357 berarti cluster masih tumpang tindih; keanggotaan bukan batas alami yang tegas.

## 7. Rekomendasi

Uji sensitivitas terhadap outlier dan pilihan periode; bandingkan K-Means dengan metode lain; serta verifikasi tahun referensi kategori pendapatan. Penggunaan Gini atau poverty headcount dapat dicoba sebagai analisis tambahan pada sampel yang lebih kecil, dengan menyatakan konsekuensi cakupan.
