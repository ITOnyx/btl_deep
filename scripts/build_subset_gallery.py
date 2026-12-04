"""Dựng một gallery con ở THƯ MỤC MỚI từ vector đã có của một gallery lớn hơn (cùng checkpoint), không mã hóa lại ảnh.

Dùng cho đợt 03c (D3): index/crawl_v2_dev_gallery vẫn là vector của checkpoint vit-2 (Hash Guard chặn với SigLIP2),
trong khi index/crawl_v2_gallery (= dev + test, 10.057 ảnh) đã dựng lại bằng SigLIP2. Script lấy đúng các dòng của
id_map dev từ crawl_v2_gallery theo item_id: vector, hồ sơ màu (tính từ ảnh, không phụ thuộc nhãn). id_map giữ NGUYÊN
của gallery con (nhãn đã soát lại khi chia dev/test, reports/crawl_v2_split: 379 ảnh được sửa nhãn — id_map của
crawl_v2_gallery còn nhãn cũ). Dựng HNSW mới với tham số của manifest nguồn. Index cũ không bị sửa hay di chuyển (B.3).

Kiểm tra: mọi item_id có trong nguồn; cùng tệp ảnh (trường path) để chắc là cùng vector; không trùng item_id.

Chạy: .venv_siglip2\\Scripts\\python scripts/build_subset_gallery.py --source crawl_v2_gallery \\
          --ids-from crawl_v2_dev_gallery --out crawl_v2_dev_gallery_siglip2
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

SAME_FIELDS = ("path",)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--ids-from", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, ids_dir, out = ROOT / "index" / a.source, ROOT / "index" / a.ids_from, ROOT / "index" / a.out
    if out.exists():
        raise SystemExit(f"{out} đã có — không ghi đè index.")
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    src_map = json.loads((src / "id_map.json").read_text(encoding="utf-8"))
    sub_map = json.loads((ids_dir / "id_map.json").read_text(encoding="utf-8"))
    pos = {str(r["item_id"]): i for i, r in enumerate(src_map)}
    ids = [str(r["item_id"]) for r in sub_map]
    assert len(set(ids)) == len(ids), "item_id trùng trong gallery con"
    missing = [i for i in ids if i not in pos]
    assert not missing, f"{len(missing)} item_id không có trong nguồn, vd. {missing[:5]}"
    for r in sub_map:
        s = src_map[pos[str(r["item_id"])]]
        diff = [f for f in SAME_FIELDS if r.get(f) != s.get(f)]
        assert not diff, (r["item_id"], diff)
    idx = np.array([pos[i] for i in ids], dtype=np.int64)
    emb = np.load(src / "image_embeddings.npy")[idx]
    out.mkdir(parents=True)
    np.save(out / "image_embeddings.npy", emb)
    (out / "id_map.json").write_text(json.dumps(sub_map, ensure_ascii=False), encoding="utf-8")
    if (src / "colour_profile.npy").is_file():
        np.save(out / "colour_profile.npy", np.load(src / "colour_profile.npy")[idx])
    hp = man.get("hnsw_params", {})
    h = FaissHNSWIndex(dim=emb.shape[1], M=hp.get("M", 32), ef_construction=hp.get("ef_construction", 200),
                       ef_search=hp.get("ef_search", 128))
    h.add(np.array(emb, dtype=np.float32))
    h.save(out / "faiss_hnsw.bin")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    new_man = {k: v for k, v in man.items() if k not in ("rebuilt_from", "previous_checkpoint_hash", "created_at",
                                                          "commit_hash", "n_vectors", "skipped_bad_images")}
    new_man.update({
        "n_vectors": int(len(ids)), "created_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "commit_hash": commit,
        "seed": 42, "derived_from": f"index/{a.source}", "derived_from_manifest_sha256": _sha(src / "manifest.json"),
        "derived_ids_from": f"index/{a.ids_from}/id_map.json",
        "derived_ids_sha256": _sha(ids_dir / "id_map.json"),
        "note": ("vector + colour_profile lấy nguyên từ gallery nguồn theo item_id (cùng checkpoint, cùng tiền xử lý, "
                 "cùng tệp ảnh), không mã hóa lại; id_map là của gallery con (nhãn đã soát); HNSW dựng mới"),
        "skipped_bad_images": [],
    })
    (out / "manifest.json").write_text(json.dumps(new_man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"đã dựng {out}: {len(ids)} vector, checkpoint {new_man['checkpoint_hash'][:8]}")


if __name__ == "__main__":
    main()
