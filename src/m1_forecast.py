"""
M1 - Du bao kinh te cho mo hinh AIDEOM-VN.

Module nay:
1. Doc file vietnam_macro_2020_2025.csv co san trong data/raw.
2. Bo sung cac bien K, L, AI, H theo bang du lieu Bai 1 neu file macro goc chua co.
3. Uoc luong TFP A_t theo ham Cobb-Douglas mo rong.
4. Du bao GDP 2026-2030 theo cac kich ban S1-S4.
5. Bo qua S5 neu S5 chua co ty trong toi uu tu M3.

Luu y:
- Khong ghi de du lieu goc.
- Output cua M1 duoc luu trong thu muc outputs.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ALPHA = 0.33
BETA = 0.42
GAMMA = 0.10
DELTA = 0.08
THETA = 0.07


def prepare_macro_for_m1(macro: pd.DataFrame) -> pd.DataFrame:
    """
    Chuan hoa du lieu macro de co du cac bien:
    year, GDP, K, L, D, AI, H.

    File macro goc co the chua co K, L, AI, H.
    Khi do, module bo sung cac day so nay theo bang du lieu Bai 1.
    """
    df = macro.copy()

    required_years = [2020, 2021, 2022, 2023, 2024, 2025]
    if sorted(df["year"].tolist()) != required_years:
        raise ValueError("File macro phai co du cac nam 2020-2025.")

    # GDP
    if "GDP_trillion_VND" not in df.columns:
        raise ValueError("File macro thieu cot GDP_trillion_VND.")

    # D - ty trong kinh te so/GDP
    if "D_digital_gdp_pct" not in df.columns:
        if "digital_economy_share_GDP_pct" in df.columns:
            df["D_digital_gdp_pct"] = df["digital_economy_share_GDP_pct"]
        else:
            raise ValueError("File macro thieu cot digital_economy_share_GDP_pct hoac D_digital_gdp_pct.")

    # Cac bien nay lay theo bang du lieu Bai 1.
    # Khong ghi de file goc, chi them vao dataframe dang tinh toan.
    if "K_capital_trillion_VND" not in df.columns:
        df["K_capital_trillion_VND"] = [16500, 17800, 19600, 21300, 23500, 25900]

    if "L_labor_million" not in df.columns:
        df["L_labor_million"] = [53.6, 50.5, 51.7, 52.4, 52.9, 53.4]

    if "AI_digital_firms_thousand" not in df.columns:
        df["AI_digital_firms_thousand"] = [55.6, 60.2, 65.4, 67.0, 73.8, 80.1]

    if "H_trained_labor_pct" not in df.columns:
        df["H_trained_labor_pct"] = [24.1, 26.1, 26.2, 27.0, 28.4, 29.2]

    return df


def estimate_tfp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Uoc luong TFP A_t:
    A = Y / (K^alpha * L^beta * D^gamma * AI^delta * H^theta)
    """
    df = df.copy()

    Y = df["GDP_trillion_VND"]
    K = df["K_capital_trillion_VND"]
    L = df["L_labor_million"]
    D = df["D_digital_gdp_pct"]
    AI = df["AI_digital_firms_thousand"]
    H = df["H_trained_labor_pct"]

    df["TFP_A"] = Y / (
        (K ** ALPHA)
        * (L ** BETA)
        * (D ** GAMMA)
        * (AI ** DELTA)
        * (H ** THETA)
    )

    return df


def forecast_gdp(A, K, L, D, AI, H):
    """Tinh GDP du bao tu ham Cobb-Douglas mo rong."""
    return A * (K ** ALPHA) * (L ** BETA) * (D ** GAMMA) * (AI ** DELTA) * (H ** THETA)


def build_targets_from_scenario(base_2025: pd.Series, scenario_row: pd.Series) -> dict:
    """
    Chuyen ty trong kich ban thanh muc tieu 2030.

    Cac muc neo lay theo Bai 1.4.4:
    D 2030 = 30%
    AI 2030 = 100 nghin DN
    H 2030 = 35%
    TFP tang 1.2%/nam
    L tang 6%/nam
    """
    K_share = float(scenario_row["K_share"])
    D_share = float(scenario_row["D_share"])
    AI_share = float(scenario_row["AI_share"])
    H_share = float(scenario_row["H_share"])

    D_2025 = float(base_2025["D_digital_gdp_pct"])
    AI_2025 = float(base_2025["AI_digital_firms_thousand"])
    H_2025 = float(base_2025["H_trained_labor_pct"])

    targets = {
        "K_growth_rate": 0.04 + 0.02 * (K_share / 0.70),
        "L_growth_rate": 0.06,
        "TFP_growth_rate": 0.012,
        "D_2030": D_2025 + (30.0 - D_2025) * (D_share / 0.45),
        "AI_2030": AI_2025 + (100.0 - AI_2025) * (AI_share / 0.45),
        "H_2030": H_2025 + (35.0 - H_2025) * (H_share / 0.40),
    }

    return targets


def forecast_one_scenario(macro_tfp: pd.DataFrame, scenario_row: pd.Series) -> pd.DataFrame:
    """Du bao GDP 2026-2030 cho mot kich ban."""
    share_cols = ["K_share", "D_share", "AI_share", "H_share"]

    # S5 se bi bo qua neu chua co ket qua toi uu tu M3.
    if scenario_row[share_cols].isna().any():
        return pd.DataFrame()

    base = macro_tfp[macro_tfp["year"] == 2025].iloc[0]
    targets = build_targets_from_scenario(base, scenario_row)

    rows = []

    for year in range(2026, 2031):
        step = year - 2025
        progress = step / 5

        K = base["K_capital_trillion_VND"] * ((1 + targets["K_growth_rate"]) ** step)
        L = base["L_labor_million"] * ((1 + targets["L_growth_rate"]) ** step)
        A = base["TFP_A"] * ((1 + targets["TFP_growth_rate"]) ** step)

        D = base["D_digital_gdp_pct"] + (targets["D_2030"] - base["D_digital_gdp_pct"]) * progress
        AI = base["AI_digital_firms_thousand"] + (targets["AI_2030"] - base["AI_digital_firms_thousand"]) * progress
        H = base["H_trained_labor_pct"] + (targets["H_2030"] - base["H_trained_labor_pct"]) * progress

        GDP = forecast_gdp(A, K, L, D, AI, H)

        rows.append({
            "scenario": scenario_row["scenario"],
            "scenario_name": scenario_row["scenario_name"],
            "year": year,
            "GDP_forecast": GDP,
            "TFP_A": A,
            "K": K,
            "L": L,
            "D": D,
            "AI": AI,
            "H": H,
            "K_growth_rate_assumption": targets["K_growth_rate"],
            "L_growth_rate_assumption": targets["L_growth_rate"],
            "TFP_growth_rate_assumption": targets["TFP_growth_rate"],
        })

    result = pd.DataFrame(rows)
    result["GDP_growth_rate"] = result.groupby("scenario")["GDP_forecast"].pct_change()

    return result


def run_m1(base_dir: Path):
    raw_path = base_dir / "data/raw/vietnam_macro_2020_2025.csv"
    scenario_path = base_dir / "data/processed/scenario_config.csv"
    output_dir = base_dir / "outputs"
    figure_dir = output_dir / "figures"

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    macro_raw = pd.read_csv(raw_path)
    macro_prepared = prepare_macro_for_m1(macro_raw)
    macro_tfp = estimate_tfp(macro_prepared)

    scenarios = pd.read_csv(scenario_path)

    forecasts = []
    skipped = []

    for _, row in scenarios.iterrows():
        scenario_forecast = forecast_one_scenario(macro_tfp, row)

        if scenario_forecast.empty:
            skipped.append(row["scenario"])
        else:
            forecasts.append(scenario_forecast)

    if not forecasts:
        raise ValueError("Khong co kich ban nao duoc du bao. Hay kiem tra scenario_config.csv.")

    forecast_df = pd.concat(forecasts, ignore_index=True)

    summary = (
        forecast_df[forecast_df["year"] == 2030]
        .copy()
        .loc[:, ["scenario", "scenario_name", "GDP_forecast", "TFP_A", "K", "L", "D", "AI", "H"]]
        .rename(columns={
            "GDP_forecast": "GDP_2030",
            "TFP_A": "TFP_2030",
            "K": "K_2030",
            "L": "L_2030",
            "D": "D_2030",
            "AI": "AI_2030",
            "H": "H_2030",
        })
    )

    avg_growth = (
        forecast_df
        .groupby("scenario")["GDP_forecast"]
        .apply(lambda x: (x.iloc[-1] / x.iloc[0]) ** (1 / (len(x) - 1)) - 1)
        .reset_index(name="avg_growth_2026_2030")
    )

    summary = summary.merge(avg_growth, on="scenario", how="left")

    macro_tfp.to_csv(output_dir / "m1_tfp_history.csv", index=False, encoding="utf-8-sig")
    forecast_df.to_csv(output_dir / "m1_forecast_by_scenario.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "m1_summary_by_scenario.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(9, 5))
    for scenario, group in forecast_df.groupby("scenario"):
        plt.plot(group["year"], group["GDP_forecast"], marker="o", label=scenario)

    plt.title("M1 - Du bao GDP theo kich ban 2026-2030")
    plt.xlabel("Nam")
    plt.ylabel("GDP du bao, nghin ty VND")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(figure_dir / "m1_gdp_forecast_by_scenario.png", dpi=150)
    plt.close()

    if skipped:
        print("Cac kich ban bi bo qua vi chua co ty trong:", skipped)

    print("Da luu output M1:")
    print(output_dir / "m1_tfp_history.csv")
    print(output_dir / "m1_forecast_by_scenario.csv")
    print(output_dir / "m1_summary_by_scenario.csv")
    print(figure_dir / "m1_gdp_forecast_by_scenario.png")

    return macro_tfp, forecast_df, summary


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    macro_tfp, forecast_df, summary = run_m1(BASE_DIR)
    print(summary)
