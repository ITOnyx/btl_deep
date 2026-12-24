"""Dựng chỉ mục MobileNetV4 (index/mnv4/<gallery>/) cho luồng Ảnh→Ảnh của app.

Mỗi ảnh chỉ mã hóa một lần dù nằm ở nhiều gallery. Gallery đã có chỉ mục hợp lệ thì bỏ qua (thêm --force để dựng lại).
Chạy: .venv_siglip2/Scripts/python.exe scripts/build_mnv4_index.py [gallery ...]   (mặc định: 5 gallery của trang kỹ thuật)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.index.faiss_index import FaissHNSWIndex  # noqa: E402
from src.model.mnv4_classifier import BACKBONE, preprocess_image  # noqa: E402
from src.serve import mnv4_retrieval as R  # noqa: E402

DEFAULT = ["test_gallery", "reference_gallery", "reference_plus_crawl_gallery", "reference_plus_crawl_v4_gallery",
           "reference_plus_crawl_v4_s100k_gallery"]


class _DS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(ROOT / self.paths[i]) as im:
            return preprocess_image(im)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("galleries", nargs="*", default=DEFAULT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    enc = R.get_encoder("cuda" if torch.cuda.is_available() else "cpu")
    todo = {}
    for g in a.galleries:
        if not a.force:
            try:
                R.load_index(ROOT / "index" / g, enc.checkpoint_hash)
                print("đã có", g, flush=True)
                continue
            except R.MNV4IndexError:
                pass
        todo[g] = [m["path"] for m in json.loads((ROOT / "index" / g / "id_map.json").read_text(encoding="utf-8"))]
    if not todo:
        return
    paths = list(dict.fromkeys(p for ps in todo.values() for p in ps))
    pos = {p: i for i, p in enumerate(paths)}
    E = np.empty((len(paths), R.DIM), dtype=np.float32)
    dl = torch.utils.data.DataLoader(_DS(paths), batch_size=128, num_workers=a.workers)
    t0, n = time.time(), 0
    for b, x in enumerate(dl):
        E[n:n + len(x)] = enc.encode_tensor(x)
        n += len(x)
        if b % 80 == 0:
            print(f"{n}/{len(paths)} ảnh, {time.time() - t0:.0f}s", flush=True)
    if n != len(paths) or not np.isfinite(E).all():
        raise SystemExit("Vector thiếu hoặc có NaN/inf, không ghi chỉ mục.")
    for g, ps in todo.items():
        h = FaissHNSWIndex(dim=R.DIM, M=32, ef_construction=200, ef_search=128)
        h.add(E[[pos[p] for p in ps]])
        d = R.index_dir(g)
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").unlink(missing_ok=True)  # manifest ghi sau cùng: dựng dở thì coi như chưa có
        h.save(d / "faiss_hnsw.bin")
        man = {"gallery": g, "backbone": BACKBONE, "checkpoint_hash": enc.checkpoint_hash,
               "id_map_sha256": R.sha256_file(ROOT / "index" / g / "id_map.json"), "n_vectors": len(ps),
               "embedding_dim": R.DIM, "hnsw_params": {"type": "IndexHNSWFlat", "M": 32, "ef_construction": 200,
                                                      "ef_search": 128, "metric": "inner_product"},
               "created_at": dt.datetime.now().isoformat(timespec="seconds")}
        (d / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"xong {g}: {len(ps)} vector, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
