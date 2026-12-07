import argparse
import re
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from config import TESLA_CSV, REPORTS_DIR

def clean_columns(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    # Remove spreadsheet-only unnamed columns; keep meaningful source fields.
    df = df.loc[:, ~pd.Index(df.columns).str.match(r"^Unnamed")]
    return df

def numeric_clean(series):
    return pd.to_numeric(series.astype(str).str.strip().replace({"-": pd.NA, "": pd.NA, "nan": pd.NA}), errors="coerce")

def run_analysis(csv_path=TESLA_CSV, out_dir=REPORTS_DIR):
    csv_path, out_dir = Path(csv_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(csv_path)
    df = clean_columns(raw)
    # Retain a clean copy; do not silently drop all non-case rows until inspected.
    df = df.dropna(how="all").copy()
    if "Case #" in df.columns:
        df["Case #"] = numeric_clean(df["Case #"])
        df = df[df["Case #"].notna()].copy()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if "Year" in df.columns:
        df["Year"] = numeric_clean(df["Year"])
        # Correct year only when it is clearly a 3-digit truncation (e.g. 202 -> 2020 is NOT inferred).
        # Invalid years remain missing and are reported for manual review.
        df.loc[~df["Year"].between(1900, 2100), "Year"] = pd.NA
    numeric_cols = [
        "Deaths", "Tesla driver", "Tesla occupant", "Other vehicle",
        "Cyclists/ Peds", "TSLA+cycl / peds",
        "Verified Tesla Autopilot Deaths",
        "Verified Tesla Autopilot Deaths + All Deaths Reported to NHTSA SGO"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = numeric_clean(df[col])

    # Exact duplicates are counted and removed from analysis only.
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Trim string fields.
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype("string").str.strip().replace({"": pd.NA, "-": pd.NA})

    # Data quality report before/after cleaning.
    quality = pd.DataFrame({
        "column": df.columns,
        "dtype_after_cleaning": [str(df[c].dtype) for c in df.columns],
        "missing_values": [int(df[c].isna().sum()) for c in df.columns],
        "missing_percent": [round(float(df[c].isna().mean() * 100), 2) for c in df.columns],
    })
    quality.to_csv(out_dir / "tesla_data_quality.csv", index=False)

    # Summary metrics are calculated only where the relevant fields exist.
    summary = {
        "source_rows": int(len(raw)),
        "rows_after_blank_and_non_case_filter": int(len(df)),
        "exact_duplicates_removed": duplicate_count,
        "date_parse_failures": int(df["Date"].isna().sum()) if "Date" in df else None,
        "invalid_or_missing_years": int(df["Year"].isna().sum()) if "Year" in df else None,
    }
    (out_dir / "tesla_cleaning_summary.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in summary.items()), encoding="utf-8"
    )
    df.to_csv(out_dir / "tesla_deaths_cleaned.csv", index=False)

    def save_bar(series, title, xlabel, filename, rotate=45):
        s = series.dropna()
        if s.empty:
            return
        counts = s.value_counts().sort_index()
        plt.figure(figsize=(11, 6))
        counts.plot(kind="bar")
        plt.title(title); plt.xlabel(xlabel); plt.ylabel("Accident records")
        plt.xticks(rotation=rotate, ha="right"); plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=160); plt.close()

    if "Year" in df:
        save_bar(df["Year"].astype("Int64").astype("string"), "Tesla fatal crash records by year", "Year", "tesla_accidents_by_year.png", 45)
    if "Country" in df:
        save_bar(df["Country"], "Records by country", "Country", "tesla_accidents_by_country.png")
    if "State" in df:
        save_bar(df["State"], "Records by state", "State", "tesla_accidents_by_state.png")
    if "Model" in df:
        save_bar(df["Model"], "Records by Tesla model", "Model", "tesla_records_by_model.png")
    if "Date" in df:
        by_date = df.dropna(subset=["Date"]).assign(DateOnly=lambda x: x["Date"].dt.date).groupby("DateOnly").size()
        if not by_date.empty:
            plt.figure(figsize=(12, 5)); by_date.plot()
            plt.title("Tesla fatal crash records over time"); plt.xlabel("Date"); plt.ylabel("Records")
            plt.tight_layout(); plt.savefig(out_dir / "tesla_records_over_time.png", dpi=160); plt.close()

    # Casualty distributions: numeric coercion leaves dashes/missing as NA.
    for col, title, filename in [
        ("Deaths", "Deaths per reported crash", "deaths_per_crash.png"),
        ("Tesla driver", "Tesla driver deaths", "tesla_driver_deaths.png"),
        ("Tesla occupant", "Tesla occupant deaths", "tesla_occupant_deaths.png"),
        ("Cyclists/ Peds", "Cyclist and pedestrian deaths", "cyclist_pedestrian_deaths.png"),
        ("Verified Tesla Autopilot Deaths", "Verified Tesla Autopilot deaths", "verified_autopilot_deaths.png"),
    ]:
        if col in df and df[col].notna().any():
            vals = df[col].dropna()
            plt.figure(figsize=(8, 5)); vals.value_counts().sort_index().plot(kind="bar")
            plt.title(title); plt.xlabel(col); plt.ylabel("Accident records")
            plt.tight_layout(); plt.savefig(out_dir / filename, dpi=160); plt.close()

    # Compact factual findings, avoiding causal claims.
    findings = [
        "Tesla fatal-crash dataset analysis",
        f"Source rows: {len(raw)}",
        f"Case records retained after blank/non-case filtering: {len(df)}",
        f"Exact duplicate records removed: {duplicate_count}",
    ]
    if "Year" in df:
        findings.append("Records by year:\n" + df["Year"].dropna().astype(int).value_counts().sort_index().to_string())
    if "Country" in df:
        findings.append("Records by country:\n" + df["Country"].dropna().value_counts().to_string())
    if "Model" in df:
        findings.append("Records by model:\n" + df["Model"].dropna().value_counts().to_string())
    if "Deaths" in df:
        findings.append(f"Known recorded deaths total (sum of non-missing Deaths): {df['Deaths'].sum(min_count=1)}")
    if "Verified Tesla Autopilot Deaths" in df:
        findings.append(f"Known verified Autopilot deaths total: {df['Verified Tesla Autopilot Deaths'].sum(min_count=1)}")
    (out_dir / "tesla_findings.txt").write_text("\n\n".join(findings), encoding="utf-8")
    print("\n".join(findings))
    print(f"\nOutputs saved to: {out_dir.resolve()}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(TESLA_CSV))
    p.add_argument("--output", default=str(REPORTS_DIR))
    args = p.parse_args()
    run_analysis(args.csv, args.output)

if __name__ == "__main__":
    main()
