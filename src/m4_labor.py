"""
M4 - Mo phong lao dong va NetJob cho AIDEOM-VN.

Module nay:
1. Doc allocation_by_scenario.csv tu M3.
2. Lay ngan sach D, AI, H theo kich ban - nam - nganh.
3. Tinh NewJob, UpgradeJob, DisplacedJob, RetrainingCapacity va NetJob.
4. Xuat labor_by_scenario.csv va m4_labor_summary_by_scenario.csv.

Cong thuc:
NewJob = a1 * x_AI + a2 * x_D
UpgradeJob = b1 * x_H
DisplacedJob = c1 * risk * x_AI
RetrainingCapacity = d1 * x_H
NetJob = NewJob + UpgradeJob - DisplacedJob
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


LABOR_PARAMS = pd.DataFrame({
    "sector_name_vi": [
        "Nông-Lâm-Thủy sản",
        "CN chế biến chế tạo",
        "Xây dựng",
        "Bán buôn-bán lẻ",
        "Tài chính-Ngân hàng",
        "Logistics-Vận tải",
        "CNTT-Truyền thông",
        "Giáo dục-Đào tạo",
    ],
    "labor_million": [13.20, 11.50, 4.80, 7.80, 0.55, 1.95, 0.62, 2.15],
    "risk": [0.18, 0.42, 0.25, 0.38, 0.52, 0.35, 0.28, 0.22],
    "a1_ai_job": [8.5, 32.5, 12.8, 22.4, 45.8, 28.5, 62.5, 18.5],
    "a2_digital_job": [12.0, 18.5, 8.5, 15.2, 12.5, 16.8, 15.0, 22.0],
    "b1_h_job": [45.0, 28.0, 35.0, 32.0, 22.0, 30.0, 20.0, 55.0],
    "c1_displacement": [5.2, 62.4, 18.5, 48.2, 72.5, 42.8, 32.5, 12.5],
    "d1_retraining": [50.0, 32.0, 42.0, 38.0, 26.0, 36.0, 24.0, 62.0],
})


def prepare_labor_input(allocation: pd.DataFrame) -> pd.DataFrame:
    """
    Gom allocation tu cap vung-nganh-hang muc ve cap kich ban-nam-nganh.

    Chi lay 8 nganh cua Bai 9.
    Khai khoang va Y te khong nam trong mo hinh Bai 9 nen duoc bo qua.
    """
    df = allocation.copy()

    df = df[df["sector_name_vi"].isin(LABOR_PARAMS["sector_name_vi"])].copy()

    grouped = (
        df.groupby(["scenario", "scenario_name", "year", "sector_name_vi", "item"], as_index=False)
        .agg(allocation=("allocation", "sum"))
    )

    pivot = (
        grouped.pivot_table(
            index=["scenario", "scenario_name", "year", "sector_name_vi"],
            columns="item",
            values="allocation",
            aggfunc="sum",
            fill_value=0
        )
        .reset_index()
    )

    for col in ["D", "AI", "H"]:
        if col not in pivot.columns:
            pivot[col] = 0.0

    pivot = pivot.rename(columns={
        "D": "x_D",
        "AI": "x_AI",
        "H": "x_H"
    })

    return pivot


def calculate_labor_effects(labor_input: pd.DataFrame) -> pd.DataFrame:
    """Tinh NewJob, UpgradeJob, DisplacedJob, RetrainingCapacity va NetJob."""
    df = labor_input.merge(LABOR_PARAMS, on="sector_name_vi", how="left")

    missing = df[df["risk"].isna()]
    if len(missing) > 0:
        raise ValueError("Co nganh chua co tham so lao dong trong LABOR_PARAMS.")

    df["new_jobs_ai"] = df["a1_ai_job"] * df["x_AI"]
    df["new_jobs_digital"] = df["a2_digital_job"] * df["x_D"]
    df["new_jobs"] = df["new_jobs_ai"] + df["new_jobs_digital"]

    df["upgrade_jobs"] = df["b1_h_job"] * df["x_H"]

    df["displaced_jobs"] = df["c1_displacement"] * df["risk"] * df["x_AI"]

    df["retraining_capacity"] = df["d1_retraining"] * df["x_H"]

    df["net_jobs"] = df["new_jobs"] + df["upgrade_jobs"] - df["displaced_jobs"]

    df["uncovered_displaced_jobs"] = np.maximum(
        df["displaced_jobs"] - df["retraining_capacity"],
        0
    )

    df["labor_5pct_limit"] = df["labor_million"] * 1_000_000 * 0.05

    df["exceed_5pct_labor_loss"] = df["displaced_jobs"] > df["labor_5pct_limit"]

    df["retraining_gap_flag"] = df["displaced_jobs"] > df["retraining_capacity"]

    df["labor_risk_flag"] = (
        df["exceed_5pct_labor_loss"] | df["retraining_gap_flag"]
    )

    df["net_jobs_per_1000_billion"] = df["net_jobs"] / (
        (df["x_D"] + df["x_AI"] + df["x_H"]).replace(0, np.nan)
    ) * 1000

    df["net_jobs_per_1000_billion"] = df["net_jobs_per_1000_billion"].fillna(0)

    return df


def make_labor_summary(labor: pd.DataFrame) -> pd.DataFrame:
    """Tong hop ket qua M4 theo kich ban."""
    summary = (
        labor.groupby(["scenario", "scenario_name"], as_index=False)
        .agg(
            jobs_created=("new_jobs", "sum"),
            upgrade_jobs=("upgrade_jobs", "sum"),
            jobs_displaced=("displaced_jobs", "sum"),
            retraining_capacity=("retraining_capacity", "sum"),
            uncovered_displaced_jobs=("uncovered_displaced_jobs", "sum"),
            net_jobs=("net_jobs", "sum"),
            risky_sector_count=("labor_risk_flag", "sum"),
        )
    )

    summary["labor_risk_score"] = (
        summary["uncovered_displaced_jobs"] / 
        summary["jobs_displaced"].replace(0, np.nan)
    ).fillna(0)

    return summary.sort_values("scenario")


def run_m4(base_dir: Path):
    output_dir = base_dir / "outputs"
    figure_dir = output_dir / "figures"

    allocation = pd.read_csv(output_dir / "allocation_by_scenario.csv")

    labor_input = prepare_labor_input(allocation)
    labor = calculate_labor_effects(labor_input)
    summary = make_labor_summary(labor)

    labor.to_csv(output_dir / "labor_by_scenario.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "m4_labor_summary_by_scenario.csv", index=False, encoding="utf-8-sig")

    # Bieu do NetJob theo kich ban
    plt.figure(figsize=(9, 5))
    plt.bar(summary["scenario"], summary["net_jobs"])
    plt.title("M4 - NetJob theo kịch bản")
    plt.xlabel("Kịch bản")
    plt.ylabel("NetJob, số việc làm")
    plt.tight_layout()
    plt.savefig(figure_dir / "m4_net_jobs_by_scenario.png", dpi=150)
    plt.close()

    # Bieu do displaced vs retraining capacity
    plt.figure(figsize=(9, 5))
    x = np.arange(len(summary))
    width = 0.35
    plt.bar(x - width/2, summary["jobs_displaced"], width, label="DisplacedJob")
    plt.bar(x + width/2, summary["retraining_capacity"], width, label="RetrainingCapacity")
    plt.xticks(x, summary["scenario"])
    plt.title("M4 - Việc làm bị thay thế và năng lực đào tạo lại")
    plt.xlabel("Kịch bản")
    plt.ylabel("Số việc làm")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "m4_displaced_vs_retraining.png", dpi=150)
    plt.close()

    print("Đã lưu output M4:")
    print(output_dir / "labor_by_scenario.csv")
    print(output_dir / "m4_labor_summary_by_scenario.csv")
    print(figure_dir / "m4_net_jobs_by_scenario.png")
    print(figure_dir / "m4_displaced_vs_retraining.png")

    return labor, summary


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    labor, summary = run_m4(BASE_DIR)

    print("\nM4 summary:")
    print(summary)

    print("\nTop 15 dòng labor_by_scenario:")
    print(labor.head(15))
