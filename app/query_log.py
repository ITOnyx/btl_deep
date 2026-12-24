"""Ghi log độ trễ từng truy vấn (JSONL, một dòng mỗi truy vấn) và tổng hợp p50/p95/p99.

Vị trí mặc định: %LOCALAPPDATA%/FashionSearch/logs/queries.jsonl (cùng thư mục log của app desktop);
đổi bằng biến môi trường FASHIONSEARCH_QUERY_LOG. Ảnh người dùng tải lên không bao giờ được ghi;
nội dung câu truy vấn chỉ ghi khi log_text=True (công tắc ở thanh bên).

elapsed_ms là thời gian engine đo (mã hóa + tìm + xếp hạng, có cuda.synchronize), không gồm thời gian vẽ giao diện.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

logger = logging.getLogger(__name__)
_LOCK = threading.Lock()
STREAMS = ("text_to_image", "image_to_image", "image_to_image_mnv4", "cir_catalog", "cir_upload", "similar")
MAX_TEXT_CHARS = 200


def default_log_path() -> Path:
    env = os.environ.get("FASHIONSEARCH_QUERY_LOG")
    if env:
        return Path(env)
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
    return base / "FashionSearch" / "logs" / "queries.jsonl"


def log_query(
    stream: str,
    elapsed_ms: Optional[float],
    *,
    config_id: Optional[str] = None,
    gallery: Optional[str] = None,
    top_k: Optional[int] = None,
    n_results: Optional[int] = None,
    ok: bool = True,
    error: Optional[str] = None,
    query_text: Optional[str] = None,
    log_text: bool = True,
    path: Optional[Path] = None,
    entry: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Ghi một dòng; lỗi ghi log không bao giờ làm hỏng truy vấn (chỉ cảnh báo vào logger). Trả về bản ghi."""
    rec: Dict[str, Any] = {
        "ts": dt.datetime.now().isoformat(timespec="milliseconds"),
        "stream": stream,
        "elapsed_ms": None if elapsed_ms is None else round(float(elapsed_ms), 3),
        "config_id": config_id,
        "gallery": gallery,
        "top_k": top_k,
        "n_results": n_results,
        "ok": bool(ok),
    }
    if entry:
        rec["entry"] = str(entry)  # "router" = trang người dùng; không có = tab cũ (trang kỹ thuật)
    if error:
        rec["error"] = str(error)[:300]
    if log_text and query_text:
        rec["query"] = str(query_text)[:MAX_TEXT_CHARS]
    target = Path(path) if path else default_log_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False)
        with _LOCK, open(target, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        logger.warning("Không ghi được log truy vấn %s: %s", target, e)
        return None
    return rec


def read_log(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Đọc log; bỏ qua dòng hỏng (vd. app tắt giữa chừng khi đang ghi)."""
    target = Path(path) if path else default_log_path()
    rows: List[Dict[str, Any]] = []
    if not target.is_file():
        return rows
    with open(target, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def summarize(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """p50/p95/p99/max theo luồng, chỉ tính truy vấn thành công có elapsed_ms."""
    by: Dict[str, List[float]] = {}
    n_err: Dict[str, int] = {}
    for r in rows:
        s = str(r.get("stream", "?"))
        if not r.get("ok", True):
            n_err[s] = n_err.get(s, 0) + 1
            continue
        v = r.get("elapsed_ms")
        if isinstance(v, (int, float)):
            by.setdefault(s, []).append(float(v))
    out: Dict[str, Dict[str, Any]] = {}
    for s in sorted(set(by) | set(n_err)):
        arr = np.asarray(by.get(s, []), dtype=np.float64)
        out[s] = {
            "n": int(arr.size),
            "n_error": n_err.get(s, 0),
            "p50_ms": float(np.percentile(arr, 50)) if arr.size else None,
            "p95_ms": float(np.percentile(arr, 95)) if arr.size else None,
            "p99_ms": float(np.percentile(arr, 99)) if arr.size else None,
            "max_ms": float(arr.max()) if arr.size else None,
        }
    return out
