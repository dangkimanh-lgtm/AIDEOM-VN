"""
Tao scenario_summary.csv cho dashboard M6.

File nay tong hop ket qua tu:
- M1: du bao GDP
- M3: phan bo ngan sach
- M4: lao dong va NetJob
- M5: rui ro, regret, shock loss va khuyen nghi
"""

from pathlib import Path
import pandas as pd
import numpy as np


def build_scenario_summary(base_dir: Path) -> pd.DataFrame:
    output_dir = base_dir / "outputs"

    m1 = pd.read_csv(output_dir / "m1_summary_by_scenario.csv")
    m3 = pd.read_csv(output_dir / "m3_summary_by_scenario.csv")
    m4 = pd.read_csv(output_dir / "m4_labor_summary_by_scenario.csv")
    risk = pd.read_csv(output_dir / "risk_by_scenario.csv")
    policy = pd.read_csv(output_dir / "m5_policy_summary.csv")

    m1_cols = [
        "scenario",
        "scenario_name",
        "GDP_2030",
        "avg_growth_2026_2030",
        "TFP_2030",
        "K_2030",
        "L_2030",
        "D_2030",
        "AI_2030",
        "H_2030",
    ]

    m3_cols = [
        "scenario",
        "total_allocation",
        "total_expected_gain",
        "K_budget",
        "D_budget",
        "AI_budget",
        "H_budget",
        "K_share",
        "D_share",
        "AI_share",
        "H_share",
    ]

    m4_cols = [
        "scenario",
        "jobs_created",
        "upgrade_jobs",
        "jobs_displaced",
        "retraining_capacity",
        "uncovered_displaced_jobs",
        "net_jobs",
        "risky_sector_count",
        "labor_risk_score",
    ]

    risk_cols = [
        "scenario",
        "policy_label",
        "cyber_risk",
        "environmental_risk",
        "dependency_risk",
        "labor_risk",
        "total_risk_score",
        "GDP_regret",
        "expected_gain_regret",
        "net_jobs_regret",
        "composite_regret_score",
        "shock_loss_rate",
        "shock_loss",
        "GDP_2030_after_shock",
        "policy_recommendation",
    ]

    policy_cols = [
        "scenario",
        "overall_rank",
    ]

    summary = (
        m1[m1_cols]
        .merge(m3[m3_cols], on="scenario", how="left")
        .merge(m4[m4_cols], on="scenario", how="left")
        .merge(risk[risk_cols], on="scenario", how="left")
        .merge(policy[policy_cols], on="scenario", how="left")
    )

    summary = summary.rename(columns={
        "total_allocation": "total_budget",
        "GDP_2030_after_shock": "GDP_after_shock",
    })

    # Tao nhan xet ngan gon cho dashboard
    def make_dashboard_note(row):
        s = row["scenario"]

        if s == "S1":
            return "Kịch bản cơ sở, rủi ro công nghệ thấp hơn nhưng tăng trưởng và NetJob không nổi bật."
        if s == "S2":
            return "GDP 2030 cao nhất, phù hợp nếu ưu tiên tăng trưởng và số hóa nhanh."
        if s == "S3":
            return "AI dẫn dắt mạnh nhưng rủi ro lao động và phụ thuộc công nghệ cao."
        if s == "S4":
            return "Phù hợp mục tiêu bao trùm xã hội, tạo NetJob cao và rủi ro tổng thấp."
        if s == "S5":
            return "Phương án cân bằng do mô hình sinh ra, có expected_gain và NetJob rất cao."
        return "Cần phân tích thêm."

    summary["dashboard_note"] = summary.apply(make_dashboard_note, axis=1)

    ordered_cols = [
        "overall_rank",
        "scenario",
        "scenario_name",
        "policy_label",
        "GDP_2030",
        "avg_growth_2026_2030",
        "GDP_after_shock",
        "shock_loss",
        "shock_loss_rate",
        "total_budget",
        "total_expected_gain",
        "K_budget",
        "D_budget",
        "AI_budget",
        "H_budget",
        "K_share",
        "D_share",
        "AI_share",
        "H_share",
        "jobs_created",
        "upgrade_jobs",
        "jobs_displaced",
        "retraining_capacity",
        "uncovered_displaced_jobs",
        "net_jobs",
        "risky_sector_count",
        "labor_risk_score",
        "cyber_risk",
        "environmental_risk",
        "dependency_risk",
        "labor_risk",
        "total_risk_score",
        "GDP_regret",
        "expected_gain_regret",
        "net_jobs_regret",
        "composite_regret_score",
        "TFP_2030",
        "K_2030",
        "L_2030",
        "D_2030",
        "AI_2030",
        "H_2030",
        "dashboard_note",
        "policy_recommendation",
    ]

    summary = summary[ordered_cols].sort_values("scenario")

    output_path = output_dir / "scenario_summary.csv"
    summary.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("Đã tạo file:")
    print(output_path)

    return summary


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    summary = build_scenario_summary(BASE_DIR)

    print("\nScenario summary:")
    print(summary)
