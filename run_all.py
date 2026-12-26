"""Điểm vào chạy lại toàn bộ kết quả đồ án HMNC_BCCD_N19_De1 bằng một lệnh duy nhất.

Cách chạy chuẩn:
    python run_all.py --seed 2045
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src import DEFAULT_SEED, ensure_result_dirs
from src import data_prep, evaluate, features, hand_calc, mlp, optim_linear, perceptron


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh (--seed và --data-path)."""
    parser = argparse.ArgumentParser(
        description="Chạy toàn bộ pipeline Học máy nâng cao (004295) — HMNC_BCCD_N19_De1."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Hạt giống ngẫu nhiên bắt buộc SEED = 2026 + G (mặc định G=19 -> {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/creditcard.csv"),
        help="Đường dẫn tới tệp creditcard.csv (mặc định: data/creditcard.csv).",
    )
    return parser.parse_args()


def main() -> None:
    """Điều phối chạy lần lượt 7 bước trong src/ theo đúng quy định tái lập."""
    args = parse_args()
    t_start = time.perf_counter()
    ensure_result_dirs()

    print(f"=== HMNC_BCCD_N19_De1 | SEED = {args.seed} | DATA = {args.data_path} ===")
    if not args.data_path.exists():
        print(
            f"[run_all] Chưa tìm thấy tệp dữ liệu `{args.data_path}`.\n"
            "  Hãy chạy `python data/download_data.py` trước để tải dữ liệu Đề 1 (OpenML 1597)."
        )

    steps = [
        ("1/7 data_prep (Task 1 - B1)", data_prep.run),
        ("2/7 optim_linear (Task 1 - B3)", optim_linear.run),
        ("3/7 features (Task 2 - B6)", features.run),
        ("4/7 perceptron (Task 2 - B4)", perceptron.run),
        ("5/7 mlp (Task 3 - B5 & R3)", mlp.run),
        ("6/7 evaluate (Task 4 - R1, R2, R4 & B9)", evaluate.run),
        ("7/7 hand_calc (Task 4 - B7 Phụ lục A)", hand_calc.run),
    ]

    for label, step_fn in steps:
        print(f"\n--- Đang chạy bước {label} ---")
        try:
            step_fn(seed=args.seed, data_path=args.data_path)
        except NotImplementedError as exc:
            print(f"[CHƯA TRIỂN KHAI] {exc}")
        except FileNotFoundError as exc:
            print(f"[THIẾU DỮ LIỆU] {exc}")

    elapsed = time.perf_counter() - t_start
    print(f"\n=== Hoàn tất phiên chạy run_all.py trong {elapsed:.2f} giây ===")


if __name__ == "__main__":
    main()
