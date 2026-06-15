from pathlib import Path
import pandas as pd

BASE_DIR = Path("/content/drive/MyDrive/AIDEOM_VN")


def test_m2_outputs_exist():
    assert (BASE_DIR / "outputs/m2_sector_priority.csv").exists()
    assert (BASE_DIR / "outputs/m2_region_topsis.csv").exists()
    assert (BASE_DIR / "outputs/m2_readiness.csv").exists()


def test_sector_priority_has_10_sectors():
    df = pd.read_csv(BASE_DIR / "outputs/m2_sector_priority.csv")
    assert len(df) == 10
    assert "sector_priority" in df.columns
    assert (df["sector_priority"] >= 0).all()


def test_region_topsis_has_6_regions():
    df = pd.read_csv(BASE_DIR / "outputs/m2_region_topsis.csv")
    assert len(df) == 6
    assert "topsis_score_expert" in df.columns
    assert ((df["topsis_score_expert"] >= 0) & (df["topsis_score_expert"] <= 1)).all()


def test_readiness_has_60_pairs():
    df = pd.read_csv(BASE_DIR / "outputs/m2_readiness.csv")
    assert len(df) == 60
    assert "readiness_score" in df.columns
    assert ((df["readiness_score"] >= 0) & (df["readiness_score"] <= 1)).all()


def test_top_sector_reasonable():
    df = pd.read_csv(BASE_DIR / "outputs/m2_sector_priority.csv")
    top_sector = df.sort_values("sector_priority_rank").iloc[0]["sector_name_vi"]
    assert top_sector == "CN chế biến chế tạo"


def test_top_region_reasonable():
    df = pd.read_csv(BASE_DIR / "outputs/m2_region_topsis.csv")
    top_region = df.sort_values("topsis_rank_expert").iloc[0]["region_name_vi"]
    assert top_region in ["Đông Nam Bộ", "Đồng bằng sông Hồng"]
