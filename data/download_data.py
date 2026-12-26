"""Tải bộ dữ liệu Đề 1 (ULB Credit Card Fraud Detection, OpenML 1597) vào data/creditcard.csv.

Yêu cầu Phụ lục 2:
    - Khi nộp bài trên Git/ZIP, thư mục data/ không chứa tệp dữ liệu gốc lớn.
    - Script tải dữ liệu phải in kích thước tệp (bytes) và mã băm SHA-256 để ghi vào README.md.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "creditcard.csv"


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Tính mã băm SHA-256 của tệp dữ liệu."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def download_creditcard_dataset(out_path: Path = DEFAULT_DATA_PATH) -> Path:
    """Tải bộ dữ liệu ULB từ OpenML (data_id=1597) nếu chưa tồn tại và in thống kê tệp."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists():
        print("[download_data] Đang tải ULB Credit Card Fraud từ OpenML (data_id=1597)...")
        bunch = fetch_openml(data_id=1597, as_frame=True, parser="auto")
        df: pd.DataFrame = bunch.frame.copy()
        if "Class" in df.columns:
            df["Class"] = pd.to_numeric(df["Class"], errors="raise").astype("int64")
        df.to_csv(out_path, index=False)
        print(f"[download_data] Đã lưu xong tại: {out_path}")
    else:
        print(f"[download_data] Đã có tệp dữ liệu tại: {out_path}")
        df = pd.read_csv(out_path)

    size_bytes = out_path.stat().st_size
    sha256 = compute_sha256(out_path)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    print("\n=== THÔNG TIN TỆP DỮ LIỆU (GHI VÀO README.md & MỤC B1.2) ===")
    print(f"- Đường dẫn nguồn : https://www.openml.org/d/1597 (OpenML data_id=1597)")
    print(f"- Thời điểm kiểm  : {now_utc}")
    print(f"- Số dòng x cột   : {df.shape[0]:,} x {df.shape[1]}")
    print(f"- Kích thước tệp  : {size_bytes:,} bytes ({size_bytes / (1024 ** 2):.2f} MB)")
    print(f"- SHA-256         : {sha256}")
    return out_path


if __name__ == "__main__":
    download_creditcard_dataset()
