from pathlib import Path
import pandas as pd

BASE_DIR = Path("/content/drive/MyDrive/AIDEOM_VN")
OUTPUT_DIR = BASE_DIR / "outputs"
DASHBOARD_DIR = BASE_DIR / "dashboard"


def test_dashboard_app_exists():
    assert (DASHBOARD_DIR / "app_safe.py").exists() or (DASHBOARD_DIR / "app.py").exists()


def test_dashboard_data_files_exist():
    required_files = [
        "scenario_summary.csv",
        "m1_forecast_by_scenario.csv",
        "allocation_by_scenario.csv",
        "labor_by_scenario.csv",
        "risk_by_scenario.csv",
    ]

    for file in required_files:
        assert (OUTPUT_DIR / file).exists()


def test_has_five_policy_scenarios():
    df = pd.read_csv(OUTPUT_DIR / "scenario_summary.csv")
    assert set(df["scenario"]) == {"S1", "S2", "S3", "S4", "S5"}
    assert len(df) == 5


def test_dashboard_core_kpi_columns():
    df = pd.read_csv(OUTPUT_DIR / "scenario_summary.csv")
    required_cols = [
        "GDP_2030",
        "GDP_after_shock",
        "total_budget",
        "K_budget",
        "D_budget",
        "AI_budget",
        "H_budget",
        "jobs_created",
        "jobs_displaced",
        "net_jobs",
        "cyber_risk",
        "environmental_risk",
        "dependency_risk",
        "labor_risk",
        "total_risk_score",
        "composite_regret_score",
        "policy_recommendation",
    ]

    for col in required_cols:
        assert col in df.columns


def test_all_scenarios_have_policy_recommendation():
    df = pd.read_csv(OUTPUT_DIR / "scenario_summary.csv")
    assert df["policy_recommendation"].notna().all()
    assert (df["policy_recommendation"].str.len() > 20).all()


def test_allocation_has_year_region_sector_item():
    df = pd.read_csv(OUTPUT_DIR / "allocation_by_scenario.csv")
    required_cols = [
        "scenario",
        "year",
        "region_name_vi",
        "sector_name_vi",
        "item",
        "allocation",
        "expected_gain",
    ]

    for col in required_cols:
        assert col in df.columns

    assert set(df["scenario"].unique()) == {"S1", "S2", "S3", "S4", "S5"}
    assert sorted(df["year"].unique().tolist()) == [2026, 2027, 2028, 2029, 2030]


def test_labor_and_risk_data_ready_for_dashboard():
    labor = pd.read_csv(OUTPUT_DIR / "labor_by_scenario.csv")
    risk = pd.read_csv(OUTPUT_DIR / "risk_by_scenario.csv")

    assert "net_jobs" in labor.columns
    assert "labor_risk_flag" in labor.columns
    assert "total_risk_score" in risk.columns
    assert "shock_loss" in risk.columns
