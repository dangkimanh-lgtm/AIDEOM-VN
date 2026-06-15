"""
M2 - Danh gia san sang so theo nganh va vung cho AIDEOM-VN.

Module nay thuc hien:
1. Tinh Priority cho 10 nganh theo Bai 3.
2. Tinh TOPSIS cho 6 vung theo Bai 6.
3. Tao bang readiness nganh-vung de dung cho M3.
4. Luu ket qua ra outputs.

Luu y:
- Khong tao moi du lieu goc.
- Chi doc vietnam_sectors_2024.csv va vietnam_regions_2024.csv trong data/raw.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SECTOR_NAME_VI = {
    "Agriculture-Forestry-Fishery": "Nông-Lâm-Thủy sản",
    "Manufacturing": "CN chế biến chế tạo",
    "Construction": "Xây dựng",
    "Mining": "Khai khoáng",
    "Wholesale-Retail": "Bán buôn-bán lẻ",
    "Finance-Banking-Insurance": "Tài chính-Ngân hàng",
    "Logistics-Transport-Warehousing": "Logistics-Vận tải",
    "Information-Communication-IT": "CNTT-Truyền thông",
    "Education-Training": "Giáo dục-Đào tạo",
    "Healthcare": "Y tế",
}


REGION_NAME_VI = {
    "Northern Midlands and Mountains": "Trung du miền núi phía Bắc",
    "Red River Delta": "Đồng bằng sông Hồng",
    "North Central and Central Coast": "Bắc Trung Bộ + Duyên hải Trung Bộ",
    "Central Highlands": "Tây Nguyên",
    "Southeast": "Đông Nam Bộ",
    "Mekong River Delta": "Đồng bằng sông Cửu Long",
}


def norm_good(x: pd.Series) -> pd.Series:
    """Chuan hoa min-max cho tieu chi cang cao cang tot."""
    if x.max() == x.min():
        return pd.Series([0.0] * len(x), index=x.index)
    return (x - x.min()) / (x.max() - x.min())


def norm_bad_to_good(x: pd.Series) -> pd.Series:
    """Chuan hoa dao chieu cho tieu chi xau, gia tri cang thap cang tot."""
    if x.max() == x.min():
        return pd.Series([0.0] * len(x), index=x.index)
    return (x.max() - x) / (x.max() - x.min())


def calculate_sector_priority(sectors: pd.DataFrame) -> pd.DataFrame:
    """
    Tinh Priority nganh theo Bai 3.

    Cac tieu chi tot:
    growth, GDP share, spillover, export, labor, AI readiness.

    Tieu chi xau:
    automation risk, duoc dao chieu thanh risk_safety_score.

    Priority = 0.15 growth + 0.15 GDP + 0.20 spillover + 0.15 export
               + 0.10 labor + 0.20 AI + 0.15 risk_safety
    """
    df = sectors.copy()

    required_cols = [
        "sector_id",
        "sector_name_en",
        "growth_rate_2024_pct",
        "gdp_share_2024_pct",
        "spillover_coef_0_1",
        "export_billion_USD",
        "labor_million",
        "ai_readiness_0_100",
        "digital_index_0_100",
        "automation_risk_pct",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"File sectors thieu cot: {missing}")

    df["sector_name_vi"] = df["sector_name_en"].map(SECTOR_NAME_VI).fillna(df["sector_name_en"])

    df["growth_norm"] = norm_good(df["growth_rate_2024_pct"])
    df["gdp_norm"] = norm_good(df["gdp_share_2024_pct"])
    df["spillover_norm"] = norm_good(df["spillover_coef_0_1"])
    df["export_norm"] = norm_good(df["export_billion_USD"])
    df["labor_norm"] = norm_good(df["labor_million"])
    df["ai_norm"] = norm_good(df["ai_readiness_0_100"])
    df["risk_safety_norm"] = norm_bad_to_good(df["automation_risk_pct"])

    df["sector_priority"] = (
        0.15 * df["growth_norm"]
        + 0.15 * df["gdp_norm"]
        + 0.20 * df["spillover_norm"]
        + 0.15 * df["export_norm"]
        + 0.10 * df["labor_norm"]
        + 0.20 * df["ai_norm"]
        + 0.15 * df["risk_safety_norm"]
    )

    df["sector_priority_rank"] = df["sector_priority"].rank(ascending=False, method="min").astype(int)

    cols = [
        "sector_id",
        "sector_name_en",
        "sector_name_vi",
        "growth_rate_2024_pct",
        "gdp_share_2024_pct",
        "labor_million",
        "export_billion_USD",
        "digital_index_0_100",
        "ai_readiness_0_100",
        "spillover_coef_0_1",
        "automation_risk_pct",
        "growth_norm",
        "gdp_norm",
        "spillover_norm",
        "export_norm",
        "labor_norm",
        "ai_norm",
        "risk_safety_norm",
        "sector_priority",
        "sector_priority_rank",
    ]

    return df[cols].sort_values("sector_priority_rank")


def topsis_score(X: np.ndarray, weights: np.ndarray, is_benefit: list[bool]) -> np.ndarray:
    """Tinh diem TOPSIS."""
    X = X.astype(float)

    denom = np.sqrt((X ** 2).sum(axis=0))
    denom[denom == 0] = 1

    R = X / denom
    V = R * weights

    is_benefit_arr = np.array(is_benefit)

    ideal_best = np.where(is_benefit_arr, V.max(axis=0), V.min(axis=0))
    ideal_worst = np.where(is_benefit_arr, V.min(axis=0), V.max(axis=0))

    dist_best = np.sqrt(((V - ideal_best) ** 2).sum(axis=1))
    dist_worst = np.sqrt(((V - ideal_worst) ** 2).sum(axis=1))

    return dist_worst / (dist_best + dist_worst)


def entropy_weights(X: np.ndarray) -> np.ndarray:
    """Tinh trong so Entropy."""
    X = X.astype(float)

    col_sum = X.sum(axis=0)
    col_sum[col_sum == 0] = 1

    P = X / col_sum
    k = 1.0 / np.log(len(X))

    E = -k * np.nansum(P * np.log(P + 1e-12), axis=0)
    d = 1 - E

    if d.sum() == 0:
        return np.ones(X.shape[1]) / X.shape[1]

    return d / d.sum()


def calculate_region_topsis(regions: pd.DataFrame) -> pd.DataFrame:
    """
    Tinh TOPSIS cho 6 vung theo Bai 6.

    Tieu chi loi ich:
    GRDP/người, FDI, Digital Index, AI Readiness, lao động đào tạo,
    R&D/GRDP, Internet.

    Tieu chi chi phi:
    Gini.
    """
    df = regions.copy()

    required_cols = [
        "region_id",
        "region_name_en",
        "grdp_per_capita_million_VND",
        "fdi_registered_billion_USD",
        "digital_index_0_100",
        "ai_readiness_0_100",
        "trained_labor_pct",
        "rd_intensity_pct",
        "internet_penetration_pct",
        "gini_coef",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"File regions thieu cot: {missing}")

    df["region_name_vi"] = df["region_name_en"].map(REGION_NAME_VI).fillna(df["region_name_en"])

    criteria = [
        "grdp_per_capita_million_VND",
        "fdi_registered_billion_USD",
        "digital_index_0_100",
        "ai_readiness_0_100",
        "trained_labor_pct",
        "rd_intensity_pct",
        "internet_penetration_pct",
        "gini_coef",
    ]

    is_benefit = [True, True, True, True, True, True, True, False]

    expert_weights = np.array([0.10, 0.10, 0.15, 0.20, 0.15, 0.15, 0.05, 0.10])
    X = df[criteria].values

    df["topsis_score_expert"] = topsis_score(X, expert_weights, is_benefit)
    df["topsis_rank_expert"] = df["topsis_score_expert"].rank(ascending=False, method="min").astype(int)

    # Entropy: dao chieu Gini truoc khi tinh trong so khach quan
    X_entropy = df[criteria].copy()
    X_entropy["gini_coef"] = norm_bad_to_good(X_entropy["gini_coef"])

    ent_w = entropy_weights(X_entropy.values)
    df["topsis_score_entropy"] = topsis_score(X, ent_w, is_benefit)
    df["topsis_rank_entropy"] = df["topsis_score_entropy"].rank(ascending=False, method="min").astype(int)

    cols = [
        "region_id",
        "region_name_en",
        "region_name_vi",
        "grdp_per_capita_million_VND",
        "fdi_registered_billion_USD",
        "digital_index_0_100",
        "ai_readiness_0_100",
        "trained_labor_pct",
        "rd_intensity_pct",
        "internet_penetration_pct",
        "gini_coef",
        "topsis_score_expert",
        "topsis_rank_expert",
        "topsis_score_entropy",
        "topsis_rank_entropy",
    ]

    return df[cols].sort_values("topsis_rank_expert")


def build_readiness_map(sector_priority: pd.DataFrame, region_topsis: pd.DataFrame) -> pd.DataFrame:
    """
    Tao bang readiness nganh-vung.

    readiness_score la diem tong hop de M3 tham khao:
    40% diem Priority nganh
    40% diem TOPSIS vung
    20% diem Digital-AI trung binh cua nganh va vung
    """
    sectors = sector_priority.copy()
    regions = region_topsis.copy()

    sectors["sector_priority_norm"] = norm_good(sectors["sector_priority"])

    sectors["_key"] = 1
    regions["_key"] = 1

    readiness = sectors.merge(regions, on="_key", suffixes=("_sector", "_region")).drop(columns=["_key"])

    readiness["digital_ai_score"] = (
        readiness["digital_index_0_100_sector"] / 100
        + readiness["ai_readiness_0_100_sector"] / 100
        + readiness["digital_index_0_100_region"] / 100
        + readiness["ai_readiness_0_100_region"] / 100
    ) / 4

    readiness["readiness_score"] = (
        0.40 * readiness["sector_priority_norm"]
        + 0.40 * readiness["topsis_score_expert"]
        + 0.20 * readiness["digital_ai_score"]
    )

    readiness["readiness_rank"] = readiness["readiness_score"].rank(ascending=False, method="min").astype(int)

    cols = [
        "region_id",
        "region_name_vi",
        "sector_id",
        "sector_name_vi",
        "sector_priority",
        "sector_priority_rank",
        "topsis_score_expert",
        "topsis_rank_expert",
        "digital_index_0_100_sector",
        "ai_readiness_0_100_sector",
        "digital_index_0_100_region",
        "ai_readiness_0_100_region",
        "digital_ai_score",
        "readiness_score",
        "readiness_rank",
    ]

    return readiness[cols].sort_values("readiness_rank")


def run_m2(base_dir: Path):
    raw_dir = base_dir / "data/raw"
    output_dir = base_dir / "outputs"
    figure_dir = output_dir / "figures"

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    sectors = pd.read_csv(raw_dir / "vietnam_sectors_2024.csv")
    regions = pd.read_csv(raw_dir / "vietnam_regions_2024.csv")

    sector_priority = calculate_sector_priority(sectors)
    region_topsis = calculate_region_topsis(regions)
    readiness = build_readiness_map(sector_priority, region_topsis)

    sector_priority.to_csv(output_dir / "m2_sector_priority.csv", index=False, encoding="utf-8-sig")
    region_topsis.to_csv(output_dir / "m2_region_topsis.csv", index=False, encoding="utf-8-sig")
    readiness.to_csv(output_dir / "m2_readiness.csv", index=False, encoding="utf-8-sig")

    # Figure 1: Top sector Priority
    plt.figure(figsize=(9, 5))
    top_sector = sector_priority.sort_values("sector_priority", ascending=True)
    plt.barh(top_sector["sector_name_vi"], top_sector["sector_priority"])
    plt.title("M2 - Priority theo ngành")
    plt.xlabel("Sector Priority")
    plt.tight_layout()
    plt.savefig(figure_dir / "m2_sector_priority.png", dpi=150)
    plt.close()

    # Figure 2: Region TOPSIS
    plt.figure(figsize=(9, 5))
    top_region = region_topsis.sort_values("topsis_score_expert", ascending=True)
    plt.barh(top_region["region_name_vi"], top_region["topsis_score_expert"])
    plt.title("M2 - TOPSIS theo vùng")
    plt.xlabel("TOPSIS score")
    plt.tight_layout()
    plt.savefig(figure_dir / "m2_region_topsis.png", dpi=150)
    plt.close()

    print("Da luu output M2:")
    print(output_dir / "m2_sector_priority.csv")
    print(output_dir / "m2_region_topsis.csv")
    print(output_dir / "m2_readiness.csv")
    print(figure_dir / "m2_sector_priority.png")
    print(figure_dir / "m2_region_topsis.png")

    return sector_priority, region_topsis, readiness


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    sector_priority, region_topsis, readiness = run_m2(BASE_DIR)

    print("\nTop 5 ngành:")
    print(sector_priority[["sector_priority_rank", "sector_name_vi", "sector_priority"]].head())

    print("\nTop 6 vùng:")
    print(region_topsis[["topsis_rank_expert", "region_name_vi", "topsis_score_expert"]])

    print("\nTop 10 cặp ngành-vùng:")
    print(readiness[["readiness_rank", "region_name_vi", "sector_name_vi", "readiness_score"]].head(10))
