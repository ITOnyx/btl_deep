"""Đo độ trễ: MobileNetV4 so với phần app đang làm cho ảnh tải lên (chỉ cho app, không đưa vào báo cáo).

Mỗi ảnh (200 ảnh crawl_v2_test, ảnh gốc, batch 1), warmup 20, torch.cuda.synchronize() quanh forward:
  - siglip2_encode : tiền xử lý + encode ảnh SigLIP2 (luồng tìm bằng ảnh luôn phải làm bước này)
  - knn_vote       : HNSW top-5 trên kho app + bầu loại/giới/màu (phần MobileNetV4 định thay)
  - mnv4_gpu / mnv4_cpu : tiền xử lý + forward MobileNetV4, trả loại/giới/màu + p_fashion
Đầu ra: reports/mnv4_eval/latency.json
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.mnv4_classifier import MNV4Classifier  # noqa: E402
from src.serve.taxonomy import get_taxonomy  # noqa: E402

GALLERY = "reference_plus_crawl_v4_s100k_gallery"
N, WARM = 200, 20


def stats(ms):
    a = np.array(ms)
    return {"p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2), "n": len(a)}


def timed(fn, items, cuda=True):
    for x in items[:WARM]:
        fn(x)
    out = []
    for x in items:
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn(x)
        if cuda:
            torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1000)
    return stats(out)


def main():
    m = json.load(open(ROOT / "index/crawl_v2_test_gallery/id_map.json", encoding="utf-8"))
    imgs = [Image.open(ROOT / x["path"]).convert("RGB") for x in m[:N]]
    for im in imgs:
        im.load()
    res = {}

    from app.engine_service import _shared_model
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    pre, model = _shared_model(str(ROOT / cfg["paths"]["checkpoint_file"]), cfg["checkpoint"]["checkpoint_hash"], "cuda")

    def enc(im):
        with torch.inference_mode():
            e = model.encode_image(pre.preprocess_images([im]).to("cuda", dtype=torch.float16)).float()
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
    res["siglip2_encode"] = timed(enc, imgs)
    embs = [enc(im) for im in imgs]

    index = faiss.deserialize_index(np.fromfile(ROOT / f"index/{GALLERY}/faiss_hnsw.bin", dtype=np.uint8))
    id_map = json.load(open(ROOT / f"index/{GALLERY}/id_map.json", encoding="utf-8"))

    def vote(e):
        _, ix = index.search(e.astype(np.float32), 5)
        metas = [id_map[int(i)] for i in ix[0] if i >= 0]
        tax = [get_taxonomy(x) for x in metas]
        Counter(t[0] for t in tax).most_common(1), Counter(x.get("gender") for x in metas).most_common(1)
    res["knn_vote"] = timed(vote, embs, cuda=False)

    del model
    torch.cuda.empty_cache()
    clf = MNV4Classifier(device="cuda")
    res["mnv4_gpu"] = timed(clf.predict, imgs)
    clf_cpu = MNV4Classifier(device="cpu")
    res["mnv4_cpu"] = timed(clf_cpu.predict, imgs[:100], cuda=False)

    out = ROOT / "reports/mnv4_eval/latency.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
