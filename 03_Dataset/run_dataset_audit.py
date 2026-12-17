"""Audit dataset WDI 2019-2023 (skrip arsip).

PERINGATAN
- Skrip ini mengunduh ulang data dari API WDI dan menimpa `raw_wdi_2019_2023.csv`.
- Laporan yang dihasilkan ditulis ke `dataset_audit_report_auto.md`, bukan
  `dataset_audit_report.md`, agar catatan manual pada laporan utama tidak hilang.
Jalankan hanya jika data mentah memang ingin diperbarui.
"""

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PERIOD_START = 2019
PERIOD_END = 2023

INDICATORS = {
    "NY.GDP.PCAP.PP.KD": "GDP per capita, PPP (constant 2021 international $)",
    "SP.DYN.LE00.IN": "Life expectancy at birth, total (years)",
    "SE.SEC.ENRR": "School enrollment, secondary (% gross)",
    "SL.UEM.TOTL.ZS": "Unemployment, total (% of total labor force)",
    "EG.ELC.ACCS.ZS": "Access to electricity (% of population)",
    "SI.POV.GINI": "Gini index",
    "SI.POV.DDAY": "Poverty headcount ratio at $2.15/day (2017 PPP, % population)",
}


def fetch_json(url):
    last_error = None
    for attempt in range(5):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Tugas-Akhir-WDI-Audit)"},
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as error:
            last_error = error
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"API request failed after 5 attempts: {url}") from last_error


def fetch_countries():
    payload = fetch_json(
        "https://api.worldbank.org/v2/country?format=json&per_page=400"
    )
    countries = payload[1]
    country_rows = []
    for country in countries:
        region = country.get("region", {})
        income = country.get("incomeLevel", {})
        country_rows.append(
            {
                "country_code": country["id"],
                "country_name": country["name"],
                "region": region.get("value", ""),
                "income_level": income.get("value", ""),
                "is_aggregate": region.get("id") == "NA",
            }
        )
    return pd.DataFrame(country_rows)


def fetch_indicator(indicator_code):
    url = (
        "https://api.worldbank.org/v2/country/all/indicator/"
        + urllib.parse.quote(indicator_code)
        + "?format=json&per_page=20000&date="
        + f"{PERIOD_START}:{PERIOD_END}"
    )
    payload = fetch_json(url)
    if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
        return pd.DataFrame(columns=["country_code", "year", "value", "indicator"])

    rows = []
    for item in payload[1]:
        rows.append(
            {
                "indicator": indicator_code,
                "country_code": item["countryiso3code"],
                "country_name": item["country"]["value"],
                "year": int(item["date"]),
                "value": item["value"],
            }
        )
    return pd.DataFrame(rows)


countries = fetch_countries()
country_metadata = countries[countries["country_code"].str.len() == 3].copy()
country_metadata = country_metadata[
    ~country_metadata["is_aggregate"]
    & country_metadata["region"].str.strip().ne("")
    & ~country_metadata["income_level"].isin(["Aggregates"])
].copy()

raw_parts = []
for code in INDICATORS:
    raw_parts.append(fetch_indicator(code))

raw = pd.concat(raw_parts, ignore_index=True)
raw = raw.merge(
    country_metadata[
        ["country_code", "country_name", "region", "income_level"]
    ],
    on=["country_code", "country_name"],
    how="left",
)
raw = raw[
    raw["country_code"].isin(country_metadata["country_code"])
].copy()
raw = raw.sort_values(["country_code", "indicator", "year"])
raw.to_csv(
    BASE_DIR / "raw_wdi_2019_2023.csv",
    index=False,
)

coverage_rows = []
for code, label in INDICATORS.items():
    values = raw[raw["indicator"] == code]
    for year in range(PERIOD_START, PERIOD_END + 1):
        yearly = values[values["year"] == year]
        coverage_rows.append(
            {
                "indicator_code": code,
                "indicator_label": label,
                "year": year,
                "countries_with_value": yearly["value"].notna().sum(),
                "countries_expected": len(country_metadata),
                "coverage_percent": round(
                    100 * yearly["value"].notna().sum() / len(country_metadata),
                    2,
                ),
            }
        )

coverage_year = pd.DataFrame(coverage_rows)
coverage_year.to_csv(
    BASE_DIR / "coverage_by_indicator_year.csv",
    index=False,
)

coverage_indicator = (
    coverage_year.groupby(["indicator_code", "indicator_label"], as_index=False)
    .agg(
        min_countries=("countries_with_value", "min"),
        max_countries=("countries_with_value", "max"),
        mean_countries=("countries_with_value", "mean"),
        mean_coverage_percent=("coverage_percent", "mean"),
    )
)
coverage_indicator["mean_countries"] = (
    coverage_indicator["mean_countries"].round(1)
)
coverage_indicator["mean_coverage_percent"] = (
    coverage_indicator["mean_coverage_percent"].round(2)
)
coverage_indicator = coverage_indicator.sort_values(
    "mean_coverage_percent",
    ascending=False,
)
coverage_indicator.to_csv(
    BASE_DIR / "coverage_by_indicator.csv",
    index=False,
)

wide = raw.pivot_table(
    index=["country_code", "country_name", "region", "income_level"],
    columns="indicator",
    values="value",
    aggfunc="mean",
)
wide.columns.name = None
wide = wide.reset_index()

candidate_codes = [
    "SP.DYN.LE00.IN",
    "EG.ELC.ACCS.ZS",
    "NY.GDP.PCAP.PP.KD",
    "SL.UEM.TOTL.ZS",
    "SE.SEC.ENRR",
]

aggregated = (
    raw[raw["indicator"].isin(candidate_codes)]
    .groupby(
        ["country_code", "country_name", "region", "income_level", "indicator"],
        as_index=False,
        dropna=False,
    )
    .agg(value_mean=("value", "mean"), observed_years=("value", "count"))
)

candidate_wide = aggregated.pivot(
    index=["country_code", "country_name", "region", "income_level"],
    columns="indicator",
    values="value_mean",
).reset_index()
candidate_wide.columns.name = None

for code in candidate_codes:
    observed = (
        aggregated[aggregated["indicator"] == code]
        .set_index("country_code")["observed_years"]
    )
    candidate_wide[f"{code}_observed_years"] = (
        candidate_wide["country_code"].map(observed).fillna(0).astype(int)
    )

candidate_complete = candidate_wide[
    candidate_wide[candidate_codes].notna().all(axis=1)
].copy()
for code in candidate_codes:
    observed_column = f"{code}_observed_years"
    candidate_complete = candidate_complete[
        candidate_complete[observed_column] >= 3
    ].copy()

candidate_complete.to_csv(
    BASE_DIR / "candidate_dataset_2019_2023.csv",
    index=False,
)

duplicate_count = int(
    raw.duplicated(
        subset=["country_code", "indicator", "year"],
        keep=False,
    ).sum()
)

value_range_rules = {
    "SP.DYN.LE00.IN": (20, 100),
    "EG.ELC.ACCS.ZS": (0, 100),
    "NY.GDP.PCAP.PP.KD": (0, None),
    "SL.UEM.TOTL.ZS": (0, 100),
    "SE.SEC.ENRR": (0, 250),
}
outlier_rows = []
for code, (minimum, maximum) in value_range_rules.items():
    subset = raw[raw["indicator"] == code]
    invalid = subset[
        (subset["value"] < minimum)
        | (subset["value"].notna() if maximum is None else (subset["value"] > maximum))
    ]
    if maximum is None:
        invalid = subset[subset["value"] < minimum]
    for _, row in invalid.iterrows():
        outlier_rows.append(
            {
                "indicator_code": code,
                "country_code": row["country_code"],
                "country_name": row["country_name"],
                "year": row["year"],
                "value": row["value"],
            }
        )
pd.DataFrame(outlier_rows).to_csv(
    BASE_DIR / "potential_invalid_values.csv",
    index=False,
)

# Evaluate how many countries remain if candidates are averaged/selected.
for minimum_observed in (3, 4, 5):
    for indicator_count in (4, 5, 6, 7):
        indicator_codes = coverage_indicator.head(indicator_count)["indicator_code"].tolist()
        subset = wide[
            ["country_code", "country_name", "region", "income_level"]
            + indicator_codes
        ].copy()
        observed = subset[indicator_codes].notna().sum(axis=1)
        remaining = subset[observed >= minimum_observed].shape[0]
        if minimum_observed == 3:
            record = {
                "minimum_observed_indicators": minimum_observed,
                "candidate_indicator_count": indicator_count,
                "countries_remaining": remaining,
                "indicator_codes": ", ".join(indicator_codes),
            }

indicator_codes_all = list(INDICATORS)

# Use all years as observations, then require at least 3 indicators and at least 3 years for GDP/Life in the final analysis.
observed_counts = wide[indicator_codes_all].notna().sum(axis=1)
wide["number_observed_indicators"] = observed_counts

data_dictionary = [
    {
        "indicator_code": code,
        "indicator_name": label,
        "unit": (
            "percent"
            if code in ("EG.ELC.ACCS.ZS", "SL.UEM.TOTL.ZS", "SE.SEC.ENRR", "SI.POV.DDAY")
            else "years"
            if code == "SP.DYN.LE00.IN"
            else "index"
            if code == "SI.POV.GINI"
            else "constant 2021 international dollars per person"
        ),
        "source": "World Bank World Development Indicators (WDI)",
        "period": f"{PERIOD_START}-{PERIOD_END}",
        "aggregation": "Arithmetic mean across available years",
        "role": "candidate clustering feature",
    }
    for code, label in INDICATORS.items()
]
pd.DataFrame(data_dictionary).to_csv(
    BASE_DIR / "data_dictionary.csv",
    index=False,
)

report_lines = [
    "# Laporan Audit Dataset WDI",
    "",
    "> Laporan ini dihasilkan otomatis oleh `run_dataset_audit.py`. Catatan manual dan keputusan dataset utama ada di `dataset_audit_report.md`.",
    "",
    f"Tanggal audit: 18 November 2026",
    f"Periode kandidat: {PERIOD_START}-{PERIOD_END}",
    f"Jumlah entitas negara nyata setelah penghapusan agregat: {len(country_metadata)}",
    "",
    "## Ringkasan Coverage",
    "",
]

for _, row in coverage_indicator.iterrows():
    report_lines.append(
        f"- **{row['indicator_code']} — {row['indicator_label']}**: "
        f"rata-rata {row['mean_countries']} negara/tahun "
        f"({row['mean_coverage_percent']}% coverage)."
    )

report_lines += [
    "",
    "## Keputusan Dataset Kandidat",
    "",
    f"- Lima indikator dipilih: life expectancy, access to electricity, GDP per capita PPP, unemployment, dan secondary school enrollment.",
    f"- Gini index dan poverty headcount tidak dipilih untuk dataset utama karena coverage rata-rata hanya sekitar 33%, yang berisiko mengurangi sampel secara besar.",
    f"- Periode rata-rata: {PERIOD_START}-{PERIOD_END}.",
    f"- Aturan agregasi tahap audit: minimal 3 tahun observasi untuk setiap indikator pada setiap negara.",
    f"- Negara lengkap pada lima indikator kandidat setelah aturan tersebut: {len(candidate_complete)} dari {len(country_metadata)} negara (sekitar {round(100 * len(candidate_complete) / len(country_metadata), 2)}%).",
    f"- Duplikasi country-indicator-year yang ditemukan: {duplicate_count}.",
    f"- Catatan nilai rentang yang perlu ditinjau: {len(outlier_rows)} baris.",
    "",
    "## Alasan Pemilihan Lima Indikator",
    "",
    "- Mewakili dimensi kesehatan, infrastruktur, ekonomi, ketenagakerjaan, dan pendidikan.",
    "- Keempat dimensi selain pendidikan memiliki coverage di atas 85%.",
    "- Secondary enrollment memiliki coverage terendah di antara lima indikator (sekitar 66%), tetapi tetap representatif dan relevan.",
    "- Gini dan poverty headcount dipertahankan sebagai kandidat tambahan untuk audit, bukan fitur utama pada tahap ini.",
    "",
    "## Aturan Audit",
    "",
    "- Agregat regional, income group, dan entitas non-negara dikeluarkan.",
    "- Data mentah disimpan dalam format long.",
    "- Nilai tahun yang tersedia dipertahankan; rata-rata belum menjadi dataset final.",
    "- Periode disaring dengan coverage 2019-2023.",
    "- Negara dengan kurang dari 3 indikator terobservasi tidak dipakai untuk kandidat 4-7 indikator.",
    "- Outlier tidak dihapus otomatis pada tahap audit.",
    "",
    "## Output",
    "",
    "- `raw_wdi_2019_2023.csv`: data mentah WDI 2019-2023.",
    "- `coverage_by_indicator_year.csv`: coverage per indikator per tahun.",
    "- `coverage_by_indicator.csv`: ringkasan coverage per indikator.",
    "- `data_dictionary.csv`: kamus indikator.",
    "- `candidate_dataset_2019_2023.csv`: rata-rata kandidat lima indikator dengan minimal 3 tahun observasi.",
    "- `potential_invalid_values.csv`: nilai yang berada di luar rentang plausibility awal.",
]

(BASE_DIR / "dataset_audit_report_auto.md").write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)

print(
    json.dumps(
        {
            "countries": len(country_metadata),
            "raw_rows": len(raw),
            "coverage": coverage_indicator.to_dict(orient="records"),
        },
        ensure_ascii=False,
        indent=2,
    )
)
