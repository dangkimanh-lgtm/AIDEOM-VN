from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path("/content/drive/MyDrive/AIDEOM_VN")
OUTPUT_DIR = BASE_DIR / "outputs"


def test_scenario_summary_exists():
    assert (OUTPUT_DIR / "scenario_summary.csv").exists()


def test_scenario_summary_has_5_scenarios():
    df = pd.read_csv(OUTPUT_DIR / "scenario_summary.csv")
    scenarios = set(df["scenario"].unique())
    assert {"S1", "S2", "S3", "S4", "S5"}.issubset(scenarios)
    assert len(df) == 5


def test_required_columns_exist():
    df = pd.read_csv(OUTPUT_DIR / "scenario_summary.csv")
    required_cols = [
        "GDP_2030",
        "total_budget",
        "total_expected_gain",
        "K_budget",
        "D_budget",
        "AI_budget",
        "H_budget",
        "jobs_created",
        "jobs_displaced",
        "net_jobs",
        "total_risk_score",
        "composite_regret_score",
        "shock_loss",
        "GDP_after_shock",
        "policy_recommendation",
    ]

    for col in required_cols:
        assert col in df.columns


def test_total_budget_is_50000():
    df = pd.read_csv(OUTPUT_DIR / "scenario_summary.csv")
    assert np.allclose(df["total_budget"], 50000, atol=1e-4)


def test_risk_score_valid():
    df = pd.read_csv(OUTPUT_DIR / "scenario_summary.csv")
    assert ((df["total_risk_score"] >= 0) & (df["total_risk_score"] <= 1)).all()


def test_gdp_after_shock_lower():
    df = pd.read_csv(OUTPUT_DIR / "scenario_summary.csv")
    assert (df["GDP_after_shock"] < df["GDP_2030"]).all()


def test_recommendation_not_empty():
    df = pd.read_csv(OUTPUT_DIR / "scenario_summary.csv")
    assert df["policy_recommendation"].notna().all()
    assert (df["policy_recommendation"].str.len() > 20).all()
