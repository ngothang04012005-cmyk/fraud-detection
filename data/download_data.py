"""Tải bộ dữ liệu Đề 1 (ULB Credit Card Fraud Detection, OpenML 1597) đủ 31 cột gồm `Time`.

Yêu cầu Phụ lục 2:
    - Khi nộp bài trên Git/ZIP, thư mục data/ không chứa tệp dữ liệu gốc lớn.
    - Script tải dữ liệu phải in kích thước tệp (bytes) và mã băm SHA-256 để ghi vào README.md.
    - Lưu ý kỹ thuật: OpenML data_id=1597 gắn `row_id_attribute=Time`, khiến `sklearn.datasets.fetch_openml`
      loại bỏ cột `Time`; đọc trực tiếp luồng ARFF gốc của OpenML 1597 giữ nguyên đủ 31 cột
      (`Time`, `V1`–`V28`, `Amount`, `Class`).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "creditcard.csv"
EXPECTED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
OPENML_1597_ARFF_URL = "https://openml.org/data/v1/download/1673544/creditcard.arff"


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Tính mã băm SHA-256 của tệp dữ liệu."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _convert_arff_lines_to_csv(lines: Iterable[str], out_path: Path) -> None:
    """Chuyển đổi các dòng ARFF (bỏ phần tiêu đề tới `@data`) sang tệp CSV 31 cột chuẩn ULB."""
    tmp_path = out_path.with_suffix(".csv.tmp")
    in_data = False
    n_rows = 0
    with tmp_path.open("w", encoding="utf-8", newline="\n") as out_f:
        out_f.write(",".join(EXPECTED_COLUMNS) + "\n")
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if not in_data:
                if stripped.lower() == "@data":
                    in_data = True
                continue
            cleaned = stripped.replace("'", "")
            out_f.write(cleaned + "\n")
            n_rows += 1
    if not in_data or n_rows == 0:
        tmp_path.unlink(missing_ok=True)
        raise ValueError("Tệp ARFF tải về không chứa khối dữ liệu `@data` hợp lệ.")
    tmp_path.replace(out_path)


def _download_openml_1597_arff_to_csv(out_path: Path) -> None:
    """Đọc từ cache cục bộ `scikit_learn_data` nếu sẵn có, hoặc tải trực tiếp ARFF OpenML 1597."""
    cached_gz = (
        Path.home()
        / "scikit_learn_data"
        / "openml"
        / "openml.org"
        / "data"
        / "v1"
        / "download"
        / "1673544"
        / "creditcard.arff.gz"
    )
    if cached_gz.exists() and cached_gz.stat().st_size > 50_000_000:
        print(f"[download_data] Đọc bản ARFF OpenML 1597 đầy đủ từ cache: {cached_gz}")
        with gzip.open(cached_gz, "rt", encoding="utf-8") as f:
            _convert_arff_lines_to_csv(f, out_path)
        return

    print(f"[download_data] Đang tải ULB Credit Card Fraud đủ 31 cột từ {OPENML_1597_ARFF_URL} ...")
    req = urllib.request.Request(
        OPENML_1597_ARFF_URL,
        headers={"Accept-Encoding": "gzip", "User-Agent": "HMNC-BCCD-N19/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw_stream: io.BufferedIOBase = resp
        if str(resp.headers.get("Content-Encoding", "")).lower() == "gzip":
            gz_stream = gzip.GzipFile(fileobj=raw_stream)
            with io.TextIOWrapper(gz_stream, encoding="utf-8") as text_f:
                _convert_arff_lines_to_csv(text_f, out_path)
        else:
            with io.TextIOWrapper(raw_stream, encoding="utf-8") as text_f:
                _convert_arff_lines_to_csv(text_f, out_path)


def download_creditcard_dataset(out_path: Path = DEFAULT_DATA_PATH) -> Path:
    """Tải bộ dữ liệu ULB từ OpenML 1597 (đủ 31 cột gồm `Time`) và in thông tin kiểm chứng."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    needs_download = not out_path.exists()
    if not needs_download:
        existing_cols = list(pd.read_csv(out_path, nrows=1).columns)
        if existing_cols != EXPECTED_COLUMNS:
            print(
                f"[download_data] Phát hiện tệp hiện tại không đủ 31 cột chuẩn ULB "
                f"(có {len(existing_cols)} cột; 'Time' in cols = {'Time' in existing_cols}). "
                "Đang khôi phục bản đầy đủ..."
            )
            needs_download = True

    if needs_download:
        _download_openml_1597_arff_to_csv(out_path)
        print(f"[download_data] Đã lưu xong bản chuẩn 31 cột tại: {out_path}")
    else:
        print(f"[download_data] Đã có tệp dữ liệu hợp lệ (đủ 31 cột) tại: {out_path}")

    df = pd.read_csv(out_path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Cột không khớp chuẩn ULB: {list(df.columns)}")
    if df.shape != (284807, 31):
        raise ValueError(f"Kích thước dữ liệu sai lệch: {df.shape} (kỳ vọng (284807, 31))")
    n_fraud = int((df["Class"] == 1).sum())
    if n_fraud != 492:
        raise ValueError(f"Số giao dịch gian lận sai lệch: {n_fraud} (kỳ vọng 492)")
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Phát hiện giá trị NaN sau khi tải dữ liệu.")

    size_bytes = out_path.stat().st_size
    sha256 = compute_sha256(out_path)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    print("\n=== THÔNG TIN TỆP DỮ LIỆU (GHI VÀO README.md & MỤC B1.2) ===")
    print("- Đường dẫn nguồn : https://www.openml.org/d/1597 (OpenML data_id=1597, ARFF đủ 31 cột gồm Time)")
    print(f"- Thời điểm kiểm  : {now_utc}")
    print(f"- Số dòng x cột   : {df.shape[0]:,} x {df.shape[1]}")
    print(f"- Số gian lận     : {n_fraud:,} ({100.0 * n_fraud / len(df):.4f}%)")
    print(f"- Kích thước tệp  : {size_bytes:,} bytes ({size_bytes / (1024 ** 2):.2f} MB)")
    print(f"- SHA-256         : {sha256}")
    return out_path


if __name__ == "__main__":
    download_creditcard_dataset()
