"""
Ghép lại caption B của các shard val/test bằng merge_v1.1 (không cần GPU: dùng caption_A và caption_C đã lưu).

Lý do: merge_v1 cắt caption quá 128 token theo token SigLIP rồi decode, làm ~26% caption kết thúc bằng ký tự
UTF-8 hỏng ('�') và mất dấu câu; metadata màu trống bị in thành "màu nan" (reports/crawl_v3/caption_ab/report.md §6).

- Shard xử lý: data/catalog/captions/shard_val_[0-9]*.parquet, shard_test_*.parquet (shard_val_core_* chỉ có caption A, giữ nguyên).
- Bản cũ được sao vào data/_quarantine/caption_merge_v1_truncation/ kèm remerge_log.json (Luật D.7: không xóa caption cũ).
- Cột đổi: caption_B, caption_vi, token_len, merge_conflicts, combination_method. Cột khác giữ nguyên.
- Kiểm tra: caption cũ không bị cắt và không chứa 'nan' phải giữ nguyên từng ký tự; nếu không, dừng và không ghi gì.
- index/*_text_v5 (Pha 5c, checkpoint vit-1) KHÔNG dựng lại (Luật 3).

Chạy: python scripts/remerge_captions_v1_1.py [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.caption.merger import MERGE_VERSION, merge_caption_v1  # noqa: E402

CAP_DIR = ROOT / "data/catalog/captions"
QDIR = ROOT / "data/_quarantine/caption_merge_v1_truncation"
NAN_RE = re.compile(r"(?<!\w)(nan|none)(?!\w)", re.I)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    shards = sorted(CAP_DIR.glob("shard_val_[0-9]*.parquet")) + sorted(CAP_DIR.glob("shard_test_*.parquet"))
    assert len(shards) == 7, [s.name for s in shards]
    if (QDIR / "remerge_log.json").exists():
        print("Đã chạy trước đó (có remerge_log.json) — dừng để không ghi đè bản sao lưu.")
        return 1

    log = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "merge_version": MERGE_VERSION, "shards": {}}
    new_frames = {}
    for sp in shards:
        df = pd.read_parquet(sp)
        assert (df["caption_vi"].fillna("") == df["caption_B"].fillna("")).all(), f"{sp.name}: caption_vi != caption_B"
        old_methods = sorted(df["combination_method"].astype(str).unique().tolist())
        new_b, new_len, new_conf = [], [], []
        st = {"n": len(df), "unchanged": 0, "changed_truncated": 0, "changed_nan": 0, "changed_other": 0,
              "fffd_before": 0, "fffd_after": 0, "nan_before": 0, "nan_after": 0, "gt128_after": 0}
        for _, r in df.iterrows():
            old = str(r["caption_B"] or "")
            m = merge_caption_v1(core_caption=str(r["caption_A"] or ""), metadata=r.to_dict(),
                                 aux_caption=str(r["caption_C"] or ""), max_tokens=128)
            cap = m["caption"]
            bad_old = "�" in old
            nan_old = bool(NAN_RE.search(old))
            truncated_old = int(r["token_len"]) >= 127 or bad_old
            st["fffd_before"] += bad_old
            st["nan_before"] += nan_old
            st["fffd_after"] += "�" in cap
            st["nan_after"] += bool(NAN_RE.search(cap))
            st["gt128_after"] += m["token_len"] > 128
            if cap == old:
                st["unchanged"] += 1
            elif nan_old:
                st["changed_nan"] += 1
            elif truncated_old:
                st["changed_truncated"] += 1
            else:
                st["changed_other"] += 1
                print(f"  ! {sp.name} {r['product_id']}: đổi ngoài dự kiến\n    cũ: {old[:120]}\n    mới: {cap[:120]}")
            new_b.append(cap)
            new_len.append(m["token_len"])
            new_conf.append(json.dumps(m["conflicts"], ensure_ascii=False))
        out = df.copy()
        out["caption_B"] = new_b
        out["caption_vi"] = new_b
        out["token_len"] = new_len
        out["merge_conflicts"] = new_conf
        out["combination_method"] = MERGE_VERSION
        st["combination_method_before"] = old_methods
        st["sha256_before"] = sha256(sp)
        log["shards"][sp.name] = st
        new_frames[sp] = out
        print(sp.name, {k: v for k, v in st.items() if not k.startswith("sha")})

    tot = {k: sum(s[k] for s in log["shards"].values()) for k in
           ("n", "unchanged", "changed_truncated", "changed_nan", "changed_other", "fffd_before", "fffd_after",
            "nan_before", "nan_after", "gt128_after")}
    log["total"] = tot
    print("TỔNG", tot)
    if tot["changed_other"] or tot["fffd_after"] or tot["nan_after"] or tot["gt128_after"]:
        print("Có thay đổi ngoài dự kiến hoặc còn lỗi — KHÔNG ghi.")
        return 2
    if args.dry_run:
        print("dry-run: không ghi.")
        return 0

    QDIR.mkdir(parents=True, exist_ok=True)
    for sp, out in new_frames.items():
        shutil.copy2(sp, QDIR / sp.name)
        assert sha256(QDIR / sp.name) == log["shards"][sp.name]["sha256_before"]
        out.to_parquet(sp, index=False)
        log["shards"][sp.name]["sha256_after"] = sha256(sp)
    log["note"] = ("Bản merge_v1 gốc ở thư mục này. index/test_gallery_text_v5 và index/val_gallery_text_v5 "
                   "(Pha 5c) dựng từ bản gốc và được giữ nguyên.")
    (QDIR / "remerge_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Đã ghi", len(new_frames), "shard; bản cũ ở", QDIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
