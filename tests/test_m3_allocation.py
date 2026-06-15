from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path("/content/drive/MyDrive/AIDEOM_VN")
OUTPUT_DIR = BASE_DIR / "outputs"
PROCESSED_DIR = BASE_DIR / "data/processed"


def test_m3_outputs_exist():
    assert (OUTPUT_DIR / "allocation_by_scenario.csv").exists()
    assert (OUTPUT_DIR / "m3_summary_by_scenario.csv").exists()
    assert (OUTPUT_DIR / "m3_s5_shares.csv").exists()


def test_allocation_has_all_scenarios():
    df = pd.read_csv(OUTPUT_DIR / "allocation_by_scenario.csv")
    scenarios = set(df["scenario"].unique())
    assert {"S1", "S2", "S3", "S4", "S5"}.issubset(scenarios)


def test_allocation_has_all_years():
    df = pd.read_csv(OUTPUT_DIR / "allocation_by_scenario.csv")
    years = sorted(df["year"].unique().tolist())
    assert years == [2026, 2027, 2028, 2029, 2030]


def test_total_budget_per_scenario():
    df = pd.read_csv(OUTPUT_DIR / "allocation_by_scenario.csv")
    total = df.groupby("scenario")["allocation"].sum()
    for value in total:
        assert abs(value - 50000) < 1e-4


def test_no_negative_allocation():
    df = pd.read_csv(OUTPUT_DIR / "allocation_by_scenario.csv")
    assert (df["allocation"] >= -1e-9).all()


def test_s5_not_nan_in_scenario_config():
    df = pd.read_csv(PROCESSED_DIR / "scenario_config.csv")
    s5 = df[df["scenario"] == "S5"].iloc[0]
    for col in ["K_share", "D_share", "AI_share", "H_share"]:
        assert pd.notna(s5[col])


def test_shares_sum_to_one():
    summary = pd.read_csv(OUTPUT_DIR / "m3_summary_by_scenario.csv")
    share_cols = ["K_share", "D_share", "AI_share", "H_share"]
    summary["share_sum"] = summary[share_cols].sum(axis=1)
    assert np.allclose(summary["share_sum"], 1.0, atol=1e-6)
