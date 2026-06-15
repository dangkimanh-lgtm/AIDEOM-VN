from pathlib import Path
import pandas as pd

BASE_DIR = Path("/content/drive/MyDrive/AIDEOM_VN")
OUTPUT_DIR = BASE_DIR / "outputs"


def test_m5_outputs_exist():
    assert (OUTPUT_DIR / "risk_by_scenario.csv").exists()
    assert (OUTPUT_DIR / "m5_policy_summary.csv").exists()


def test_risk_has_all_scenarios():
    df = pd.read_csv(OUTPUT_DIR / "risk_by_scenario.csv")
    scenarios = set(df["scenario"].unique())
    assert {"S1", "S2", "S3", "S4", "S5"}.issubset(scenarios)


def test_risk_score_between_0_and_1():
    df = pd.read_csv(OUTPUT_DIR / "risk_by_scenario.csv")
    assert ((df["total_risk_score"] >= 0) & (df["total_risk_score"] <= 1)).all()


def test_shock_loss_positive():
    df = pd.read_csv(OUTPUT_DIR / "risk_by_scenario.csv")
    assert (df["shock_loss"] > 0).all()


def test_gdp_after_shock_lower_than_before():
    df = pd.read_csv(OUTPUT_DIR / "risk_by_scenario.csv")
    assert (df["GDP_2030_after_shock"] < df["GDP_2030"]).all()


def test_policy_summary_has_rank():
    df = pd.read_csv(OUTPUT_DIR / "m5_policy_summary.csv")
    assert "overall_rank" in df.columns
    assert sorted(df["overall_rank"].tolist()) == [1, 2, 3, 4, 5]


def test_policy_recommendation_not_empty():
    df = pd.read_csv(OUTPUT_DIR / "risk_by_scenario.csv")
    assert df["policy_recommendation"].notna().all()
    assert (df["policy_recommendation"].str.len() > 20).all()
