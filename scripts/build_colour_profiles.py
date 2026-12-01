"""
Tính hồ sơ màu trên ảnh (src/serve/colour_profile.py) cho mọi gallery trong index/ có id_map.json,
ghi index/<gallery>/colour_profile.npy (float16, N x len(FAMILIES), cùng thứ tự id_map) + colour_profile.json.
Ảnh dùng chung giữa các gallery chỉ tính một lần. Không đổi tệp nào khác của index.

Chạy: python scripts/build_colour_profiles.py [--galleries test_gallery reference_gallery ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.serve.colour_profile import FAMILIES, FG_DIST, REGION_BY_GROUP, THUMB, compute_profile, region_for  # noqa: E402

DEFAULT = ["test_gallery", "val_gallery", "reference_gallery", "reference_plus_crawl_gallery", "crawl_v2_gallery",
           "crawl_v2_dev_gallery", "crawl_v2_test_gallery", "crawl_v3_gallery"]


def _one(job):
    path, region = job
    try:
        return path, compute_profile(ROOT / path, region)
    except Exception as e:  # ảnh hỏng -> hồ sơ rỗng (không có bằng chứng thị giác)
        return path, np.zeros(len(FAMILIES), dtype=np.float32), str(e)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--galleries", nargs="*", default=DEFAULT)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    maps = {}
    for g in args.galleries:
        f = ROOT / "index" / g / "id_map.json"
        if f.exists():
            maps[g] = json.load(open(f, encoding="utf-8"))
    region_of = {}
    for v in maps.values():
        for m in v:
            region_of.setdefault(m["path"], region_for(m))
    paths = sorted(region_of)
    print(len(maps), "gallery,", len(paths), "ảnh khác nhau", flush=True)
    t0 = time.time()
    prof, bad = {}, {}
    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(_one, [(p, region_of[p]) for p in paths])):
            prof[r[0]] = r[1]
            if len(r) > 2:
                bad[r[0]] = r[2]
            if (i + 1) % 5000 == 0:
                print(f"{i + 1}/{len(paths)}  {(i + 1) / (time.time() - t0):.0f} ảnh/s", flush=True)
    for g, m in maps.items():
        arr = np.stack([prof[x["path"]] for x in m]).astype(np.float16)
        out = ROOT / "index" / g
        np.save(out / "colour_profile.npy", arr)
        id_sha = hashlib.sha256((out / "id_map.json").read_bytes()).hexdigest()
        json.dump({"families": list(FAMILIES), "n": len(m), "thumb": THUMB, "fg_dist": FG_DIST,
                   "id_map_sha256": id_sha, "n_empty": int((arr.sum(1) == 0).sum()),
                   "n_error": sum(1 for x in m if x["path"] in bad),
                   "module": "src/serve/colour_profile.py",
                   "region_by_group": {k: list(v) for k, v in REGION_BY_GROUP.items()}},
                  open(out / "colour_profile.json", "w", encoding="utf-8"), indent=2)
        print(g, arr.shape, "rỗng:", int((arr.sum(1) == 0).sum()), flush=True)
    print(f"xong {time.time() - t0:.0f}s, lỗi {len(bad)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
