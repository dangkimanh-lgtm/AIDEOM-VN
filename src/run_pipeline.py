"""
Run pipeline cho AIDEOM-VN.

Thứ tự chạy:
M1 -> M2 -> M3 -> chạy lại M1 để cập nhật S5 -> M4 -> M5 -> scenario_summary.
"""

from pathlib import Path
import subprocess
import sys


BASE_DIR = Path(__file__).resolve().parents[1]


def run_script(script_path: Path):
    print(f"\nĐang chạy: {script_path.name}")
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True
    )

    print(result.stdout)

    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"Lỗi khi chạy {script_path.name}")

    print(f"Hoàn thành: {script_path.name}")


def main():
    scripts = [
        BASE_DIR / "src/m1_forecast.py",
        BASE_DIR / "src/m2_readiness.py",
        BASE_DIR / "src/m3_allocation.py",
        BASE_DIR / "src/m1_forecast.py",
        BASE_DIR / "src/m4_labor.py",
        BASE_DIR / "src/m5_risk_policy.py",
        BASE_DIR / "src/build_scenario_summary.py",
    ]

    for script in scripts:
        run_script(script)

    print("\nPipeline AIDEOM-VN đã chạy xong.")


if __name__ == "__main__":
    main()
