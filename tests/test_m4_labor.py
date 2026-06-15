from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path("/content/drive/MyDrive/AIDEOM_VN")
OUTPUT_DIR = BASE_DIR / "outputs"


def test_m4_outputs_exist():
    assert (OUTPUT_DIR / "labor_by_scenario.csv").exists()
    assert (OUTPUT_DIR / "m4_labor_summary_by_scenario.csv").exists()


def test_labor_has_all_scenarios():
    df = pd.read_csv(OUTPUT_DIR / "labor_by_scenario.csv")
    scenarios = set(df["scenario"].unique())
    assert {"S1", "S2", "S3", "S4", "S5"}.issubset(scenarios)


def test_labor_has_all_years():
    df = pd.read_csv(OUTPUT_DIR / "labor_by_scenario.csv")
    years = sorted(df["year"].unique().tolist())
    assert years == [2026, 2027, 2028, 2029, 2030]


def test_labor_has_8_sectors():
    df = pd.read_csv(OUTPUT_DIR / "labor_by_scenario.csv")
    assert df["sector_name_vi"].nunique() == 8


def test_job_columns_non_negative_where_required():
    df = pd.read_csv(OUTPUT_DIR / "labor_by_scenario.csv")
    for col in ["new_jobs", "upgrade_jobs", "displaced_jobs", "retraining_capacity"]:
        assert (df[col] >= -1e-9).all()


def test_summary_has_net_jobs():
    df = pd.read_csv(OUTPUT_DIR / "m4_labor_summary_by_scenario.csv")
    assert "net_jobs" in df.columns
    assert df["net_jobs"].notna().all()


def test_s3_displaced_jobs_exist():
    df = pd.read_csv(OUTPUT_DIR / "m4_labor_summary_by_scenario.csv")
    s3 = df[df["scenario"] == "S3"].iloc[0]
    assert s3["jobs_displaced"] > 0
