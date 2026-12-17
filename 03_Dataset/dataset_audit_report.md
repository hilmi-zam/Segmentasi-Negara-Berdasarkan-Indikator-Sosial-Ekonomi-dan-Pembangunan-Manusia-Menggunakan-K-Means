# Laporan Audit Dataset WDI

Tanggal audit: 18 November 2026
Periode kandidat: 2019-2023
Jumlah entitas negara nyata setelah penghapusan agregat: 217

## Ringkasan Coverage

- **SP.DYN.LE00.IN — Life expectancy at birth, total (years)**: rata-rata 217.0 negara/tahun (100.0% coverage).
- **EG.ELC.ACCS.ZS — Access to electricity (% of population)**: rata-rata 215.0 negara/tahun (99.08% coverage).
- **NY.GDP.PCAP.PP.KD — GDP per capita, PPP (constant 2021 international $)**: rata-rata 198.6 negara/tahun (91.52% coverage).
- **SL.UEM.TOTL.ZS — Unemployment, total (% of total labor force)**: rata-rata 186.2 negara/tahun (85.81% coverage).
- **SE.SEC.ENRR — School enrollment, secondary (% gross)**: rata-rata 144.2 negara/tahun (66.45% coverage).
- **SI.POV.GINI — Gini index**: rata-rata 72.4 negara/tahun (33.36% coverage).
- **SI.POV.DDAY — Poverty headcount ratio at $2.15/day (2017 PPP, % population)**: rata-rata 72.4 negara/tahun (33.36% coverage).

## Keputusan Dataset Kandidat

- Lima indikator dipilih: life expectancy, access to electricity, GDP per capita PPP, unemployment, dan secondary school enrollment.
- Gini index dan poverty headcount tidak dipilih untuk dataset utama karena coverage rata-rata hanya sekitar 33%, yang berisiko mengurangi sampel secara besar.
- Periode rata-rata: 2019-2023.
- Aturan agregasi tahap audit: minimal 3 tahun observasi untuk setiap indikator pada setiap negara.
- Negara lengkap pada lima indikator kandidat setelah aturan tersebut: 130 dari 217 negara (sekitar 59.91%).
- Duplikasi country-indicator-year yang ditemukan: 0.
- Catatan nilai rentang yang perlu ditinjau: 1 baris.

## Alasan Pemilihan Lima Indikator

- Mewakili dimensi kesehatan, infrastruktur, ekonomi, ketenagakerjaan, dan pendidikan.
- Keempat dimensi selain pendidikan memiliki coverage di atas 85%.
- Secondary enrollment memiliki coverage terendah di antara lima indikator (sekitar 66%), tetapi tetap representatif dan relevan.
- Gini dan poverty headcount dipertahankan sebagai kandidat tambahan untuk audit, bukan fitur utama pada tahap ini.

## Aturan Audit

- Agregat regional, income group, dan entitas non-negara dikeluarkan.
- Data mentah disimpan dalam format long.
- Nilai tahun yang tersedia dipertahankan; rata-rata belum menjadi dataset final.
- Periode disaring dengan coverage 2019-2023.
- Negara dengan kurang dari 3 indikator terobservasi tidak dipakai untuk kandidat 4-7 indikator.
- Outlier tidak dihapus otomatis pada tahap audit.

## Output

- `raw_wdi_2019_2023.csv`: data mentah WDI 2019-2023.
- `coverage_by_indicator_year.csv`: coverage per indikator per tahun.
- `coverage_by_indicator.csv`: ringkasan coverage per indikator.
- `data_dictionary.csv`: kamus indikator.
- `candidate_dataset_2019_2023.csv`: rata-rata kandidat lima indikator dengan minimal 3 tahun observasi.
- `potential_invalid_values.csv`: nilai yang berada di luar rentang plausibility awal.

## Dataset Utama Terpilih: WDI + UNDP Mean Years of Schooling

Tanggal uji: 18 November 2026

Dataset utama dipilih menggunakan empat indikator WDI non-pendidikan dan UNDP Mean Years of Schooling (MYS) sebagai indikator pendidikan. Penggabungan memakai kode ISO3 (`country_code` WDI dan `iso3` UNDP). Karena seri MYS pada berkas UNDP tersedia sampai 2022, semua fitur diringkas pada periode bersama 2019–2022. Setiap fitur diwajibkan memiliki sedikitnya tiga tahun observasi.

| Dataset pada periode 2019–2022 | Negara lengkap | Low-income |
|---|---:|---:|
| Lima fitur WDI, termasuk secondary school enrollment | 120 | 5 |
| Empat fitur WDI + MYS UNDP | 173 | 20 |

Dataset WDI + MYS memiliki 173 negara tanpa kode negara duplikat atau nilai kosong pada fitur. Distribusi kelas pendapatannya adalah 56 high-income, 52 upper-middle-income, 45 lower-middle-income, dan 20 low-income. Hasil ini meningkatkan cakupan, khususnya negara low-income, tetapi tidak menghilangkan bias ketersediaan data sepenuhnya.

Pada 160 negara yang memiliki kedua indikator pendidikan, korelasi Pearson antara secondary enrollment dan MYS adalah 0,77 (Spearman 0,713). Korelasi positif tersebut tidak menjadikan keduanya indikator yang setara: MYS mengukur rata-rata lama sekolah yang telah ditempuh, sedangkan secondary enrollment mengukur partisipasi pendidikan.

Dataset utama disimpan sebagai `candidate_dataset_2019_2022_undp_mys.csv`; dataset WDI-only 2019–2023 tetap tersedia sebagai pembanding. Angka 130 negara dari dataset lama tidak sepenuhnya sebanding karena periodenya berbeda.

### Preprocessing awal

Notebook import, data understanding, preprocessing, dan input notebook evaluasi K-Means telah disesuaikan ke dataset utama. Preprocessing menghasilkan:

- `prepared_dataset_2019_2022_undp_mys.csv`: 173 negara, metadata dan fitur asli, serta kolom GDP `log1p`.
- `features_scaled_2019_2022_undp_mys.csv`: 173 negara dengan lima fitur terstandardisasi.

Tidak ada nilai fitur kosong atau kode negara duplikat pada kandidat. Aturan yang diterapkan sementara adalah minimal tiga tahun observasi per fitur, tanpa imputasi; GDP per capita ditransformasikan dengan `log1p`; lima fitur distandardisasi dengan `StandardScaler`; dan nilai outlier IQR tidak dihapus otomatis. Terdapat 32 flag IQR (GDP 5, harapan hidup 1, MYS 0, pengangguran 12, akses listrik 14).

Aturan preprocessing tersebut masih perlu dikonfirmasi sebelum menjadi keputusan final metodologi. Definisi dan sifat seri tahunan MYS perlu dirujuk pada dokumentasi UNDP saat menulis laporan. Notebook evaluasi sudah diarahkan ke dataset dan fitur baru, tetapi eksperimen K-Means belum dijalankan.