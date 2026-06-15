"""
M3 - Tối ưu phân bổ ngân sách cho AIDEOM-VN.

Mục tiêu:
1. Đọc scenario_config.csv và output M2.
2. Tạo phân bổ cho S1-S4 theo tỷ trọng kịch bản.
3. Giải LP để sinh S5_Toi_uu_can_bang.
4. Tạo allocation_by_scenario.csv.
5. Cập nhật tỷ trọng S5 vào scenario_config.csv để chạy lại M1.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pulp


TOTAL_BUDGET = 50000.0
YEARS = [2026, 2027, 2028, 2029, 2030]

YEAR_WEIGHTS = {
    2026: 0.18,
    2027: 0.19,
    2028: 0.20,
    2029: 0.21,
    2030: 0.22,
}

ITEMS = ["K", "D", "AI", "H"]

# K được hiểu là hạ tầng/vốn vật chất, tương ứng I trong Bài 4.
BETA_MATRIX = {
    1: {"K": 1.15, "D": 0.85, "AI": 0.55, "H": 1.30},
    2: {"K": 0.95, "D": 1.25, "AI": 1.40, "H": 1.05},
    3: {"K": 1.05, "D": 0.95, "AI": 0.85, "H": 1.15},
    4: {"K": 1.20, "D": 0.75, "AI": 0.45, "H": 1.35},
    5: {"K": 0.90, "D": 1.30, "AI": 1.55, "H": 1.00},
    6: {"K": 1.10, "D": 0.85, "AI": 0.65, "H": 1.25},
}


def clean_region_id(value):
    text = str(value).strip()
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits:
        return int(digits)
    return int(value)


def norm_good(x):
    if x.max() == x.min():
        return pd.Series([0.0] * len(x), index=x.index)
    return (x - x.min()) / (x.max() - x.min())


def get_beta(region_id, item):
    rid = clean_region_id(region_id)
    return BETA_MATRIX[rid][item]


def prepare_pairs(readiness, sector_priority):
    pairs = readiness.copy()
    pairs["region_id"] = pairs["region_id"].apply(clean_region_id)

    extra_cols = [
        "sector_id",
        "gdp_norm",
        "labor_norm",
        "ai_norm",
        "risk_safety_norm",
        "sector_priority",
    ]

    extra = sector_priority[extra_cols].copy()
    pairs = pairs.merge(extra, on="sector_id", how="left", suffixes=("", "_extra"))

    if "sector_priority_extra" in pairs.columns:
        pairs["sector_priority"] = pairs["sector_priority"].fillna(pairs["sector_priority_extra"])

    pairs["sector_priority_norm"] = norm_good(pairs["sector_priority"])

    return pairs


def item_affinity(row, item):
    if item == "K":
        return 0.60 * row["sector_priority_norm"] + 0.40 * row["gdp_norm"]

    if item == "D":
        return 0.50 * (row["digital_index_0_100_sector"] / 100) + 0.50 * row["readiness_score"]

    if item == "AI":
        return 0.50 * row["ai_norm"] + 0.50 * row["readiness_score"]

    if item == "H":
        return 0.50 * row["labor_norm"] + 0.50 * row["risk_safety_norm"]

    raise ValueError(f"Sai item: {item}")


def pair_weights(pairs, item, scenario):
    p = pairs.copy()
    affinity = p.apply(lambda row: item_affinity(row, item), axis=1)

    if scenario == "S4":
        region_need = 1 - p["topsis_score_expert"]
        base = affinity * (0.55 * region_need + 0.45 * p["readiness_score"])
    else:
        base = affinity * p["readiness_score"]

    base = base.clip(lower=0)

    if base.sum() == 0:
        return pd.Series(np.ones(len(base)) / len(base), index=p.index)

    return base / base.sum()


def allocate_fixed_scenarios(scenario_config, pairs):
    records = []
    fixed = scenario_config[scenario_config["is_optimized"] == 0].copy()

    for _, scenario_row in fixed.iterrows():
        scenario = scenario_row["scenario"]
        scenario_name = scenario_row["scenario_name"]

        for year in YEARS:
            year_budget = TOTAL_BUDGET * YEAR_WEIGHTS[year]

            for item in ITEMS:
                share = float(scenario_row[f"{item}_share"])
                item_budget = year_budget * share
                weights = pair_weights(pairs, item, scenario)

                for idx, pair in pairs.iterrows():
                    allocation = item_budget * weights.loc[idx]
                    beta = get_beta(pair["region_id"], item)
                    sector_adjustment = 0.85 + 0.30 * pair["sector_priority_norm"]
                    expected_gain = allocation * beta * sector_adjustment

                    records.append({
                        "scenario": scenario,
                        "scenario_name": scenario_name,
                        "year": year,
                        "region_id": pair["region_id"],
                        "region_name_vi": pair["region_name_vi"],
                        "sector_id": pair["sector_id"],
                        "sector_name_vi": pair["sector_name_vi"],
                        "item": item,
                        "allocation": allocation,
                        "beta": beta,
                        "sector_adjustment": sector_adjustment,
                        "expected_gain": expected_gain,
                        "allocation_method": "fixed_scenario_share",
                    })

    return pd.DataFrame(records)


def solve_s5_lp(region_topsis):
    regions = region_topsis.copy()
    regions["region_id"] = regions["region_id"].apply(clean_region_id)
    region_ids = sorted(regions["region_id"].unique().tolist())

    model = pulp.LpProblem("M3_S5_Toi_uu_Can_Bang", pulp.LpMaximize)

    x = pulp.LpVariable.dicts(
        "x",
        [(year, rid, item) for year in YEARS for rid in region_ids for item in ITEMS],
        lowBound=0,
        cat="Continuous"
    )

    objective_terms = []
    for year in YEARS:
        dynamic_factor = 1.0 + 0.01 * (year - 2026)
        for rid in region_ids:
            for item in ITEMS:
                objective_terms.append(dynamic_factor * get_beta(rid, item) * x[(year, rid, item)])

    model += pulp.lpSum(objective_terms)

    for year in YEARS:
        model += (
            pulp.lpSum(x[(year, rid, item)] for rid in region_ids for item in ITEMS)
            == TOTAL_BUDGET * YEAR_WEIGHTS[year]
        )

    for rid in region_ids:
        region_total = pulp.lpSum(x[(year, rid, item)] for year in YEARS for item in ITEMS)
        model += region_total >= 5000
        model += region_total <= 12000

    item_total = {
        item: pulp.lpSum(x[(year, rid, item)] for year in YEARS for rid in region_ids)
        for item in ITEMS
    }

    model += item_total["H"] >= 12000

    model += item_total["K"] >= 0.15 * TOTAL_BUDGET
    model += item_total["K"] <= 0.45 * TOTAL_BUDGET

    model += item_total["D"] >= 0.15 * TOTAL_BUDGET
    model += item_total["D"] <= 0.40 * TOTAL_BUDGET

    model += item_total["AI"] >= 0.15 * TOTAL_BUDGET
    model += item_total["AI"] <= 0.35 * TOTAL_BUDGET

    model += item_total["H"] >= 0.24 * TOTAL_BUDGET
    model += item_total["H"] <= 0.40 * TOTAL_BUDGET

    model += item_total["D"] + item_total["AI"] >= 0.30 * TOTAL_BUDGET

    status = model.solve(pulp.PULP_CBC_CMD(msg=False))
    status_name = pulp.LpStatus[status]

    if status_name != "Optimal":
        raise RuntimeError(f"S5 LP không tối ưu. Trạng thái: {status_name}")

    records = []

    for year in YEARS:
        for rid in region_ids:
            for item in ITEMS:
                val = x[(year, rid, item)].value()
                if val is None:
                    val = 0.0

                records.append({
                    "year": year,
                    "region_id": rid,
                    "item": item,
                    "region_item_allocation": float(val),
                    "beta": get_beta(rid, item),
                })

    return pd.DataFrame(records)


def split_s5_to_sector(s5_region_item, pairs):
    records = []

    for _, row in s5_region_item.iterrows():
        year = int(row["year"])
        rid = int(row["region_id"])
        item = row["item"]
        budget = float(row["region_item_allocation"])

        sub = pairs[pairs["region_id"] == rid].copy()

        affinity = sub.apply(lambda r: item_affinity(r, item), axis=1)
        affinity = affinity.clip(lower=0)

        if affinity.sum() == 0:
            weights = pd.Series(np.ones(len(sub)) / len(sub), index=sub.index)
        else:
            weights = affinity / affinity.sum()

        for idx, pair in sub.iterrows():
            allocation = budget * weights.loc[idx]
            beta = get_beta(rid, item)
            sector_adjustment = 0.85 + 0.30 * pair["sector_priority_norm"]
            expected_gain = allocation * beta * sector_adjustment

            records.append({
                "scenario": "S5",
                "scenario_name": "Toi_uu_can_bang",
                "year": year,
                "region_id": rid,
                "region_name_vi": pair["region_name_vi"],
                "sector_id": pair["sector_id"],
                "sector_name_vi": pair["sector_name_vi"],
                "item": item,
                "allocation": allocation,
                "beta": beta,
                "sector_adjustment": sector_adjustment,
                "expected_gain": expected_gain,
                "allocation_method": "optimized_lp_s5",
            })

    return pd.DataFrame(records)


def make_m3_summary(allocation):
    base = (
        allocation.groupby(["scenario", "scenario_name"], as_index=False)
        .agg(
            total_allocation=("allocation", "sum"),
            total_expected_gain=("expected_gain", "sum"),
        )
    )

    item_budget = (
        allocation
        .pivot_table(
            index=["scenario", "scenario_name"],
            columns="item",
            values="allocation",
            aggfunc="sum",
            fill_value=0
        )
        .reset_index()
    )

    for item in ITEMS:
        if item not in item_budget.columns:
            item_budget[item] = 0.0

    summary = base.merge(item_budget, on=["scenario", "scenario_name"], how="left")

    for item in ITEMS:
        summary[f"{item}_share"] = summary[item] / summary["total_allocation"]

    summary = summary.rename(columns={
        "K": "K_budget",
        "D": "D_budget",
        "AI": "AI_budget",
        "H": "H_budget",
    })

    return summary.sort_values("scenario")


def update_s5_in_scenario_config(scenario_config, summary, output_path):
    updated = scenario_config.copy()
    s5 = summary[summary["scenario"] == "S5"].iloc[0]

    mask = updated["scenario"] == "S5"

    updated.loc[mask, "K_share"] = float(s5["K_share"])
    updated.loc[mask, "D_share"] = float(s5["D_share"])
    updated.loc[mask, "AI_share"] = float(s5["AI_share"])
    updated.loc[mask, "H_share"] = float(s5["H_share"])
    updated.loc[mask, "is_optimized"] = 1

    updated.to_csv(output_path, index=False, encoding="utf-8-sig")

    return updated


def run_m3(base_dir):
    processed_dir = base_dir / "data/processed"
    output_dir = base_dir / "outputs"
    figure_dir = output_dir / "figures"

    scenario_path = processed_dir / "scenario_config.csv"

    scenario_config = pd.read_csv(scenario_path)
    sector_priority = pd.read_csv(output_dir / "m2_sector_priority.csv")
    region_topsis = pd.read_csv(output_dir / "m2_region_topsis.csv")
    readiness = pd.read_csv(output_dir / "m2_readiness.csv")

    region_topsis["region_id"] = region_topsis["region_id"].apply(clean_region_id)
    readiness["region_id"] = readiness["region_id"].apply(clean_region_id)

    pairs = prepare_pairs(readiness, sector_priority)

    fixed_alloc = allocate_fixed_scenarios(scenario_config, pairs)

    s5_region_item = solve_s5_lp(region_topsis)
    s5_alloc = split_s5_to_sector(s5_region_item, pairs)

    allocation = pd.concat([fixed_alloc, s5_alloc], ignore_index=True)

    summary = make_m3_summary(allocation)

    allocation.to_csv(output_dir / "allocation_by_scenario.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "m3_summary_by_scenario.csv", index=False, encoding="utf-8-sig")

    s5_shares = summary[summary["scenario"] == "S5"][
        ["scenario", "K_share", "D_share", "AI_share", "H_share"]
    ]
    s5_shares.to_csv(output_dir / "m3_s5_shares.csv", index=False, encoding="utf-8-sig")

    s5_region_item.to_csv(output_dir / "m3_s5_region_item_allocation.csv", index=False, encoding="utf-8-sig")

    updated_scenario = update_s5_in_scenario_config(
        scenario_config,
        summary,
        scenario_path
    )

    plot_df = summary.set_index("scenario")[["K_share", "D_share", "AI_share", "H_share"]]
    ax = plot_df.plot(kind="bar", stacked=True, figsize=(9, 5))
    ax.set_title("M3 - Tỷ trọng phân bổ ngân sách theo kịch bản")
    ax.set_xlabel("Kịch bản")
    ax.set_ylabel("Tỷ trọng")
    ax.legend(title="Hạng mục")
    plt.tight_layout()
    plt.savefig(figure_dir / "m3_budget_share_by_scenario.png", dpi=150)
    plt.close()

    heat = (
        allocation[allocation["scenario"] == "S5"]
        .pivot_table(
            index="region_name_vi",
            columns="item",
            values="allocation",
            aggfunc="sum",
            fill_value=0
        )
        .loc[:, ITEMS]
    )

    plt.figure(figsize=(8, 5))
    plt.imshow(heat.values, aspect="auto")
    plt.xticks(range(len(heat.columns)), heat.columns)
    plt.yticks(range(len(heat.index)), heat.index)
    plt.title("M3 - Heatmap phân bổ S5 theo vùng và hạng mục")
    plt.colorbar(label="Tỷ VND")
    plt.tight_layout()
    plt.savefig(figure_dir / "m3_s5_heatmap_region_item.png", dpi=150)
    plt.close()

    print("Đã lưu output M3:")
    print(output_dir / "allocation_by_scenario.csv")
    print(output_dir / "m3_summary_by_scenario.csv")
    print(output_dir / "m3_s5_shares.csv")
    print(output_dir / "m3_s5_region_item_allocation.csv")
    print(figure_dir / "m3_budget_share_by_scenario.png")
    print(figure_dir / "m3_s5_heatmap_region_item.png")
    print("Đã cập nhật S5 vào:", scenario_path)

    return allocation, summary, updated_scenario


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    allocation, summary, updated_scenario = run_m3(BASE_DIR)

    print("\nM3 summary:")
    print(summary)

    print("\nScenario config sau khi cập nhật S5:")
    print(updated_scenario)
