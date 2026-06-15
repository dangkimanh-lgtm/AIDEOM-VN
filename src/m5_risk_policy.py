"""
M5 - Danh gia rui ro, regret, shock loss va khuyen nghi chinh sach.

Module nay:
1. Doc ket qua M1, M3, M4.
2. Tinh cac rui ro: cyber, environmental, dependency, labor.
3. Tinh total_risk_score.
4. Tinh regret theo GDP va expected_gain.
5. Mo phong shock loss.
6. Dua ra khuyen nghi chinh sach theo tung kich ban.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def minmax(x: pd.Series) -> pd.Series:
    """Chuan hoa min-max ve [0, 1]."""
    if x.max() == x.min():
        return pd.Series([0.0] * len(x), index=x.index)
    return (x - x.min()) / (x.max() - x.min())


def calculate_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tinh rui ro tong hop theo kich ban.

    Giai thich logic:
    - cyber_risk tang khi D_share va AI_share cao.
    - environmental_risk tang khi K_share va AI_share cao.
    - dependency_risk tang manh khi AI_share cao.
    - labor_risk lay tu M4.
    """
    result = df.copy()

    result["cyber_risk"] = (
        0.15
        + 0.45 * result["AI_share"]
        + 0.35 * result["D_share"]
        + 0.05 * result["K_share"]
    ).clip(0, 1)

    result["environmental_risk"] = (
        0.10
        + 0.45 * result["K_share"]
        + 0.25 * result["AI_share"]
        + 0.10 * result["D_share"]
        - 0.10 * result["H_share"]
    ).clip(0, 1)

    result["dependency_risk"] = (
        0.10
        + 0.65 * result["AI_share"]
        + 0.20 * result["D_share"]
        - 0.10 * result["H_share"]
    ).clip(0, 1)

    result["labor_risk"] = result["labor_risk_score"].clip(0, 1)

    result["total_risk_score"] = (
        0.25 * result["cyber_risk"]
        + 0.20 * result["environmental_risk"]
        + 0.25 * result["dependency_risk"]
        + 0.30 * result["labor_risk"]
    ).clip(0, 1)

    return result


def calculate_regret_and_shock(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tinh regret va shock loss.

    - GDP_regret: chenh lech so voi kich ban co GDP_2030 cao nhat.
    - gain_regret: chenh lech so voi kich ban co expected_gain cao nhat.
    - composite_regret_score: regret tong hop da chuan hoa.
    - shock_loss: mat mat GDP khi co cu soc, phu thuoc vao rui ro tong.
    """
    result = df.copy()

    best_gdp = result["GDP_2030"].max()
    best_gain = result["total_expected_gain"].max()
    best_net_jobs = result["net_jobs"].max()

    result["GDP_regret"] = best_gdp - result["GDP_2030"]
    result["expected_gain_regret"] = best_gain - result["total_expected_gain"]
    result["net_jobs_regret"] = best_net_jobs - result["net_jobs"]

    result["GDP_regret_norm"] = minmax(result["GDP_regret"])
    result["gain_regret_norm"] = minmax(result["expected_gain_regret"])
    result["net_jobs_regret_norm"] = minmax(result["net_jobs_regret"])

    result["composite_regret_score"] = (
        0.35 * result["GDP_regret_norm"]
        + 0.35 * result["gain_regret_norm"]
        + 0.20 * result["net_jobs_regret_norm"]
        + 0.10 * result["total_risk_score"]
    )

    # Gia dinh cu soc: mat mat GDP phu thuoc vao tong rui ro va phu thuoc cong nghe.
    result["shock_loss_rate"] = (
        0.03
        + 0.04 * result["total_risk_score"]
        + 0.02 * result["dependency_risk"]
    ).clip(0, 0.15)

    result["shock_loss"] = result["GDP_2030"] * result["shock_loss_rate"]
    result["GDP_2030_after_shock"] = result["GDP_2030"] - result["shock_loss"]

    return result


def make_policy_recommendation(row: pd.Series) -> str:
    """Tao khuyen nghi chinh sach ngan gon cho tung kich ban."""
    scenario = row["scenario"]

    if scenario == "S1":
        return (
            "Kịch bản truyền thống có rủi ro công nghệ tương đối thấp nhưng NetJob và mức chuyển đổi số thấp. "
            "Chỉ phù hợp làm kịch bản cơ sở, không nên chọn làm định hướng chính nếu mục tiêu là tăng tốc kinh tế số."
        )

    if scenario == "S2":
        return (
            "Kịch bản số hóa nhanh cho GDP 2030 cao, phù hợp nếu ưu tiên tăng trưởng và mở rộng kinh tế số. "
            "Cần bổ sung chính sách an ninh mạng, dữ liệu và đào tạo lại lao động để giảm rủi ro triển khai."
        )

    if scenario == "S3":
        return (
            "Kịch bản AI dẫn dắt tạo động lực công nghệ mạnh nhưng làm tăng rủi ro thay thế lao động và phụ thuộc công nghệ. "
            "Chỉ nên triển khai nếu đi kèm chương trình đào tạo lại quy mô lớn và kiểm soát rủi ro dữ liệu."
        )

    if scenario == "S4":
        return (
            "Kịch bản bao trùm số tạo việc làm ròng cao và giảm áp lực xã hội nhờ ưu tiên nhân lực số. "
            "Phù hợp nếu mục tiêu chính là bao trùm, giảm bất bình đẳng và tăng năng lực hấp thụ công nghệ."
        )

    if scenario == "S5":
        return (
            "Kịch bản tối ưu cân bằng là phương án do mô hình sinh ra, kết hợp AI và nhân lực số. "
            "Phù hợp làm phương án khuyến nghị trung tâm nếu muốn cân bằng giữa tăng trưởng, phân bổ ngân sách và tác động lao động."
        )

    return "Cần phân tích thêm trước khi khuyến nghị."


def assign_policy_label(row: pd.Series) -> str:
    """Gan nhan chinh sach ngan gon."""
    scenario = row["scenario"]

    if scenario == "S1":
        return "Cơ sở / thận trọng"
    if scenario == "S2":
        return "Ưu tiên tăng trưởng số"
    if scenario == "S3":
        return "AI mạnh nhưng rủi ro cao"
    if scenario == "S4":
        return "Bao trùm lao động"
    if scenario == "S5":
        return "Khuyến nghị cân bằng"

    return "Khác"


def run_m5(base_dir: Path):
    output_dir = base_dir / "outputs"
    figure_dir = output_dir / "figures"

    m1 = pd.read_csv(output_dir / "m1_summary_by_scenario.csv")
    m3 = pd.read_csv(output_dir / "m3_summary_by_scenario.csv")
    m4 = pd.read_csv(output_dir / "m4_labor_summary_by_scenario.csv")

    df = (
        m1.merge(
            m3[
                [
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
            ],
            on="scenario",
            how="left"
        )
        .merge(
            m4[
                [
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
            ],
            on="scenario",
            how="left"
        )
    )

    df = calculate_risk_scores(df)
    df = calculate_regret_and_shock(df)

    df["policy_label"] = df.apply(assign_policy_label, axis=1)
    df["policy_recommendation"] = df.apply(make_policy_recommendation, axis=1)

    risk_cols = [
        "scenario",
        "scenario_name",
        "policy_label",
        "GDP_2030",
        "total_expected_gain",
        "net_jobs",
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

    risk_by_scenario = df[risk_cols].sort_values("scenario")

    policy_summary = df.sort_values(
        ["composite_regret_score", "total_risk_score"],
        ascending=[True, True]
    ).copy()

    policy_summary["overall_rank"] = range(1, len(policy_summary) + 1)

    policy_summary = policy_summary[
        [
            "overall_rank",
            "scenario",
            "scenario_name",
            "policy_label",
            "GDP_2030",
            "total_expected_gain",
            "net_jobs",
            "total_risk_score",
            "composite_regret_score",
            "shock_loss",
            "GDP_2030_after_shock",
            "policy_recommendation",
        ]
    ]

    risk_by_scenario.to_csv(output_dir / "risk_by_scenario.csv", index=False, encoding="utf-8-sig")
    policy_summary.to_csv(output_dir / "m5_policy_summary.csv", index=False, encoding="utf-8-sig")

    # Biểu đồ risk score
    plt.figure(figsize=(9, 5))
    plt.bar(risk_by_scenario["scenario"], risk_by_scenario["total_risk_score"])
    plt.title("M5 - Tổng điểm rủi ro theo kịch bản")
    plt.xlabel("Kịch bản")
    plt.ylabel("Total risk score")
    plt.tight_layout()
    plt.savefig(figure_dir / "m5_total_risk_by_scenario.png", dpi=150)
    plt.close()

    # Biểu đồ GDP sau shock
    plt.figure(figsize=(9, 5))
    x = np.arange(len(risk_by_scenario))
    width = 0.35
    plt.bar(x - width / 2, risk_by_scenario["GDP_2030"], width, label="GDP 2030")
    plt.bar(x + width / 2, risk_by_scenario["GDP_2030_after_shock"], width, label="GDP sau shock")
    plt.xticks(x, risk_by_scenario["scenario"])
    plt.title("M5 - GDP trước và sau cú sốc")
    plt.xlabel("Kịch bản")
    plt.ylabel("Nghìn tỷ VND")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "m5_gdp_before_after_shock.png", dpi=150)
    plt.close()

    print("Đã lưu output M5:")
    print(output_dir / "risk_by_scenario.csv")
    print(output_dir / "m5_policy_summary.csv")
    print(figure_dir / "m5_total_risk_by_scenario.png")
    print(figure_dir / "m5_gdp_before_after_shock.png")

    return risk_by_scenario, policy_summary


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    risk_by_scenario, policy_summary = run_m5(BASE_DIR)

    print("\nRisk by scenario:")
    print(risk_by_scenario)

    print("\nPolicy summary:")
    print(policy_summary)
