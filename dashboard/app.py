import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


st.set_page_config(
    page_title="AIDEOM-VN Dashboard",
    page_icon="📊",
    layout="wide"
)


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"


@st.cache_data
def load_data():
    scenario_summary = pd.read_csv(OUTPUT_DIR / "scenario_summary.csv")
    m1_forecast = pd.read_csv(OUTPUT_DIR / "m1_forecast_by_scenario.csv")
    allocation = pd.read_csv(OUTPUT_DIR / "allocation_by_scenario.csv")
    labor = pd.read_csv(OUTPUT_DIR / "labor_by_scenario.csv")
    risk = pd.read_csv(OUTPUT_DIR / "risk_by_scenario.csv")
    return scenario_summary, m1_forecast, allocation, labor, risk


scenario_summary, m1_forecast, allocation, labor, risk = load_data()


st.title("📊 AIDEOM-VN Dashboard")
st.caption("Dashboard ra quyết định cho 5 kịch bản chính sách phát triển kinh tế Việt Nam trong kỷ nguyên AI")


# =========================
# SIDEBAR
# =========================
st.sidebar.header("Bộ lọc")

scenario_options = scenario_summary["scenario"].tolist()
selected_scenario = st.sidebar.selectbox(
    "Chọn kịch bản",
    scenario_options,
    index=scenario_options.index("S5") if "S5" in scenario_options else 0
)

year_options = sorted(allocation["year"].unique().tolist())
selected_year = st.sidebar.selectbox("Chọn năm", year_options, index=len(year_options)-1)

selected_row = scenario_summary[scenario_summary["scenario"] == selected_scenario].iloc[0]


# =========================
# TAB LAYOUT
# =========================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Tổng quan",
    "2. GDP & tăng trưởng",
    "3. Phân bổ ngân sách",
    "4. Lao động & NetJob",
    "5. Rủi ro & khuyến nghị"
])


# =========================
# TAB 1: OVERVIEW
# =========================
with tab1:
    st.subheader("Tổng quan 5 kịch bản")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "GDP 2030",
        f"{selected_row['GDP_2030']:,.0f}",
        help="Đơn vị: nghìn tỷ VND"
    )

    col2.metric(
        "NetJob",
        f"{selected_row['net_jobs']:,.0f}",
        help="Số việc làm ròng"
    )

    col3.metric(
        "Risk Score",
        f"{selected_row['total_risk_score']:.3f}",
        help="Điểm rủi ro tổng hợp, càng thấp càng tốt"
    )

    col4.metric(
        "Xếp hạng tổng hợp",
        int(selected_row["overall_rank"]),
        help="Xếp hạng theo composite regret score và risk"
    )

    st.markdown("### Bảng tổng hợp kịch bản")

    overview_cols = [
        "overall_rank",
        "scenario",
        "scenario_name",
        "policy_label",
        "GDP_2030",
        "net_jobs",
        "total_risk_score",
        "composite_regret_score",
        "dashboard_note"
    ]

    st.dataframe(
        scenario_summary[overview_cols].sort_values("overall_rank"),
        use_container_width=True
    )

    st.markdown("### Ghi chú cho kịch bản đang chọn")
    st.info(selected_row["dashboard_note"])


# =========================
# TAB 2: GDP
# =========================
with tab2:
    st.subheader("GDP và tăng trưởng theo kịch bản")

    fig_gdp_line = px.line(
        m1_forecast,
        x="year",
        y="GDP_forecast",
        color="scenario",
        markers=True,
        title="Dự báo GDP 2026–2030 theo kịch bản"
    )
    st.plotly_chart(fig_gdp_line, use_container_width=True)

    fig_gdp_2030 = px.bar(
        scenario_summary,
        x="scenario",
        y="GDP_2030",
        text="GDP_2030",
        title="So sánh GDP năm 2030"
    )
    st.plotly_chart(fig_gdp_2030, use_container_width=True)

    fig_shock = px.bar(
        scenario_summary,
        x="scenario",
        y=["GDP_2030", "GDP_after_shock"],
        barmode="group",
        title="GDP trước và sau cú sốc"
    )
    st.plotly_chart(fig_shock, use_container_width=True)

    st.markdown("### Dữ liệu GDP")
    st.dataframe(
        scenario_summary[
            [
                "scenario",
                "GDP_2030",
                "avg_growth_2026_2030",
                "GDP_after_shock",
                "shock_loss",
                "shock_loss_rate"
            ]
        ],
        use_container_width=True
    )


# =========================
# TAB 3: ALLOCATION
# =========================
with tab3:
    st.subheader("Phân bổ ngân sách")

    budget_cols = [
        "scenario",
        "K_budget",
        "D_budget",
        "AI_budget",
        "H_budget",
        "K_share",
        "D_share",
        "AI_share",
        "H_share",
        "total_expected_gain"
    ]

    st.dataframe(
        scenario_summary[budget_cols],
        use_container_width=True
    )

    fig_budget_share = px.bar(
        scenario_summary,
        x="scenario",
        y=["K_share", "D_share", "AI_share", "H_share"],
        barmode="stack",
        title="Tỷ trọng ngân sách theo hạng mục"
    )
    st.plotly_chart(fig_budget_share, use_container_width=True)

    st.markdown(f"### Chi tiết phân bổ của {selected_scenario} năm {selected_year}")

    alloc_filtered = allocation[
        (allocation["scenario"] == selected_scenario)
        & (allocation["year"] == selected_year)
    ].copy()

    fig_region_item = px.bar(
        alloc_filtered.groupby(["region_name_vi", "item"], as_index=False)["allocation"].sum(),
        x="region_name_vi",
        y="allocation",
        color="item",
        title=f"Phân bổ theo vùng và hạng mục - {selected_scenario}, {selected_year}"
    )
    st.plotly_chart(fig_region_item, use_container_width=True)

    st.dataframe(
        alloc_filtered[
            [
                "scenario",
                "year",
                "region_name_vi",
                "sector_name_vi",
                "item",
                "allocation",
                "beta",
                "expected_gain"
            ]
        ].sort_values("allocation", ascending=False),
        use_container_width=True
    )


# =========================
# TAB 4: LABOR
# =========================
with tab4:
    st.subheader("Lao động, việc làm và NetJob")

    labor_summary_cols = [
        "scenario",
        "jobs_created",
        "upgrade_jobs",
        "jobs_displaced",
        "retraining_capacity",
        "uncovered_displaced_jobs",
        "net_jobs",
        "labor_risk_score"
    ]

    st.dataframe(
        scenario_summary[labor_summary_cols],
        use_container_width=True
    )

    fig_netjob = px.bar(
        scenario_summary,
        x="scenario",
        y="net_jobs",
        text="net_jobs",
        title="NetJob theo kịch bản"
    )
    st.plotly_chart(fig_netjob, use_container_width=True)

    fig_displaced = px.bar(
        scenario_summary,
        x="scenario",
        y=["jobs_displaced", "retraining_capacity"],
        barmode="group",
        title="Việc làm bị thay thế và năng lực đào tạo lại"
    )
    st.plotly_chart(fig_displaced, use_container_width=True)

    st.markdown(f"### Chi tiết lao động của {selected_scenario}")

    labor_filtered = labor[labor["scenario"] == selected_scenario].copy()

    fig_labor_sector = px.bar(
        labor_filtered.groupby("sector_name_vi", as_index=False)["net_jobs"].sum(),
        x="sector_name_vi",
        y="net_jobs",
        title=f"NetJob theo ngành - {selected_scenario}"
    )
    st.plotly_chart(fig_labor_sector, use_container_width=True)

    st.dataframe(
        labor_filtered[
            [
                "scenario",
                "year",
                "sector_name_vi",
                "x_D",
                "x_AI",
                "x_H",
                "new_jobs",
                "upgrade_jobs",
                "displaced_jobs",
                "retraining_capacity",
                "net_jobs",
                "labor_risk_flag"
            ]
        ],
        use_container_width=True
    )


# =========================
# TAB 5: RISK & POLICY
# =========================
with tab5:
    st.subheader("Rủi ro và khuyến nghị chính sách")

    risk_cols = [
        "scenario",
        "policy_label",
        "cyber_risk",
        "environmental_risk",
        "dependency_risk",
        "labor_risk",
        "total_risk_score",
        "composite_regret_score"
    ]

    st.dataframe(
        scenario_summary[risk_cols],
        use_container_width=True
    )

    fig_risk = px.bar(
        scenario_summary,
        x="scenario",
        y=["cyber_risk", "environmental_risk", "dependency_risk", "labor_risk"],
        barmode="group",
        title="Các nhóm rủi ro theo kịch bản"
    )
    st.plotly_chart(fig_risk, use_container_width=True)

    fig_total_risk = px.bar(
        scenario_summary,
        x="scenario",
        y="total_risk_score",
        text="total_risk_score",
        title="Tổng điểm rủi ro"
    )
    st.plotly_chart(fig_total_risk, use_container_width=True)

    st.markdown("### Khuyến nghị chính sách")

    for _, row in scenario_summary.sort_values("overall_rank").iterrows():
        with st.expander(f"{row['scenario']} - {row['policy_label']}"):
            st.write(row["policy_recommendation"])

    st.markdown("### Kịch bản khuyến nghị trung tâm")

    best = scenario_summary.sort_values("overall_rank").iloc[0]

    st.success(
        f"Kịch bản được xếp hạng tốt nhất là {best['scenario']} - {best['scenario_name']}. "
        f"Lý do: có xếp hạng tổng hợp cao nhất, NetJob tốt và cân bằng giữa tăng trưởng, rủi ro và phân bổ ngân sách."
    )
