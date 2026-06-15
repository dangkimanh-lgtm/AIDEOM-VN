from pathlib import Path
import pandas as pd

BASE_DIR = Path("/content/drive/MyDrive/AIDEOM_VN")


def test_m1_outputs_exist():
    assert (BASE_DIR / "outputs/m1_tfp_history.csv").exists()
    assert (BASE_DIR / "outputs/m1_forecast_by_scenario.csv").exists()
    assert (BASE_DIR / "outputs/m1_summary_by_scenario.csv").exists()


def test_tfp_has_2020_2025():
    df = pd.read_csv(BASE_DIR / "outputs/m1_tfp_history.csv")
    assert sorted(df["year"].tolist()) == [2020, 2021, 2022, 2023, 2024, 2025]
    assert "TFP_A" in df.columns
    assert (df["TFP_A"] > 0).all()


def test_forecast_years():
    df = pd.read_csv(BASE_DIR / "outputs/m1_forecast_by_scenario.csv")
    assert sorted(df["year"].unique().tolist()) == [2026, 2027, 2028, 2029, 2030]


def test_forecast_positive_gdp():
    df = pd.read_csv(BASE_DIR / "outputs/m1_forecast_by_scenario.csv")
    assert (df["GDP_forecast"] > 0).all()


def test_summary_has_gdp_2030():
    df = pd.read_csv(BASE_DIR / "outputs/m1_summary_by_scenario.csv")
    assert "GDP_2030" in df.columns
    assert (df["GDP_2030"] > 0).all()


def test_scenarios_s1_to_s4_exist():
    df = pd.read_csv(BASE_DIR / "outputs/m1_forecast_by_scenario.csv")
    scenarios = set(df["scenario"].unique())
    assert {"S1", "S2", "S3", "S4"}.issubset(scenarios)
