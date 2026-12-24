"""So sánh tốc độ luồng Ảnh→Ảnh: SigLIP2 tinh chỉnh (checkpoint dùng trong app) và MobileNetV4.

Cùng một khung đo cho cả hai mô hình, trên gallery bộ crawl đầu tiên (10.057 ảnh), 200 ảnh truy vấn
(seed 42, giống phần đánh giá Ảnh→Ảnh), ảnh đã giải mã sẵn trong bộ nhớ:
  1. GPU, từng truy vấn: tách thời gian tiền xử lý / mã hóa / tìm HNSW (efSearch=128, top 11);
     20 truy vấn khởi động + 3 lượt × 200 ảnh; p50, p95.
  2. CPU, từng truy vấn (tổng thời gian): 5 khởi động + 50 ảnh.
  3. Thông lượng mã hóa gallery trên GPU: 1.024 ảnh đã tiền xử lý, batch 64 -> ảnh/giây,
     bộ nhớ GPU đỉnh, ước tính thời gian mã hóa toàn bộ 10.057 ảnh.
  4. Thông số tĩnh: số tham số nhánh ảnh, số chiều vector, kích thước tệp chỉ mục.
Kết quả: reports/hoan_thien/mnv4_i2i/speed.json
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import time

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from mnv4_i2i_compare import CACHE, build_encoder, crawl_sample, hnsw_of  # noqa: E402
from src.eval.benchmarks.encoders import load_checkpoint_lowmem  # noqa: E402
from src.model.mnv4_classifier import preprocess_image  # noqa: E402
from src.preprocess.pipeline import SigLIPPreprocessor  # noqa: E402

SYS_TMP = ROOT / "data" / "bench_b4_tmp" / "system"
OUT = ROOT / "reports" / "hoan_thien" / "mnv4_i2i" / "speed.json"


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def load_siglip2(dev: str):
    cfg = yaml.safe_load((SYS_TMP / "config_b4.yaml").read_text(encoding="utf-8"))
    model = load_checkpoint_lowmem(
        checkpoint_path=str((ROOT / cfg["paths"]["checkpoint_file"]).resolve()),
        expected_hash=cfg["checkpoint"]["checkpoint_hash"].strip().lower(),
        model_name=cfg["checkpoint"]["model_name"], device=dev, fp16=(dev == "cuda"))
    pre = SigLIPPreprocessor(device=dev)
    half = dev == "cuda"
    return {
        "pre": lambda im: pre.preprocess_single_image(im, device=dev, half_precision=half),
        "pre_batch": lambda ims: pre.preprocess_images(ims, device=dev, half_precision=half),
        "enc": lambda x: model.encode_image(x),
        "n_params": sum(p.numel() for p in model.siglip.vision_model.parameters()),
        "free": lambda: None,
    }


def load_mnv4(dev: str):
    import src.model.mnv4_classifier  # noqa
    import mnv4_i2i_compare as C
    C.DEV = dev
    m = build_encoder("mnv4_ft")

    def enc(x):
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            f = m(x)
        return torch.nn.functional.normalize(f.float(), dim=-1)

    return {
        "pre": lambda im: preprocess_image(im).unsqueeze(0).to(dev),
        "pre_batch": lambda ims: torch.stack([preprocess_image(i) for i in ims]).to(dev),
        "enc": enc,
        "n_params": sum(p.numel() for p in m.parameters()),
    }


@torch.no_grad()
def per_query(M, hn, imgs, dev, warm, passes):
    for im in imgs[:warm]:
        hn.search(M["enc"](M["pre"](im)).float().cpu().numpy(), top_k=11)
    t_pre, t_enc, t_srch, t_tot = [], [], [], []
    for _ in range(passes):
        for im in imgs:
            sync(dev); a = time.perf_counter()
            x = M["pre"](im); sync(dev); b = time.perf_counter()
            v = M["enc"](x).float().cpu().numpy(); c = time.perf_counter()
            hn.search(v, top_k=11); e = time.perf_counter()
            t_pre.append((b - a) * 1e3); t_enc.append((c - b) * 1e3); t_srch.append((e - c) * 1e3); t_tot.append((e - a) * 1e3)
    pct = lambda a: {"p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
                     "mean": round(float(np.mean(a)), 2)}
    return {"tien_xu_ly": pct(t_pre), "ma_hoa": pct(t_enc), "tim_kiem": pct(t_srch), "tong": pct(t_tot), "n": len(t_tot)}


@torch.no_grad()
def throughput(M, imgs, dev):
    x_all = [M["pre_batch"](imgs[i:i + 64]) for i in range(0, len(imgs), 64)]
    for x in x_all[:2]:
        M["enc"](x)
    sync(dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for x in x_all:
        M["enc"](x)
    sync(dev)
    dt = time.perf_counter() - t0
    ips = len(imgs) / dt
    return {"anh_moi_giay": round(ips, 1), "uoc_tinh_10057_anh_giay": round(10057 / ips, 1),
            "gpu_mem_dinh_MB": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else None}


def index_size(E):
    import faiss
    h = hnsw_of(E)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "i.bin")
        faiss.write_index(h.index, p)
        return h, os.path.getsize(p)


def main():
    id_map = json.load(open(SYS_TMP / "crawl_v2_gallery" / "id_map.json", encoding="utf-8"))
    sample, _ = crawl_sample(id_map)
    imgs = [Image.open(ROOT / id_map[j]["path"]).convert("RGB") for j in sample]
    rng = np.random.default_rng(0)
    tp_idx = rng.choice(len(id_map), size=1024, replace=False)
    tp_imgs = [Image.open(ROOT / id_map[j]["path"]).convert("RGB") for j in tp_idx]

    embs = {"SigLIP2 tinh chỉnh": np.load(SYS_TMP / "crawl_v2_gallery" / "image_embeddings.npy").astype(np.float32),
            "MobileNetV4": np.load(CACHE / "crawl_v2_mnv4_ft.npy")}
    loaders = {"SigLIP2 tinh chỉnh": load_siglip2, "MobileNetV4": load_mnv4}
    res = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "models": {}}
    for name, loader in loaders.items():
        E = embs[name]
        hn, size = index_size(E)
        r = {"so_chieu": int(E.shape[1]), "kich_thuoc_chi_muc_MB": round(size / 1e6, 1)}
        M = loader("cuda")
        r["tham_so_nhanh_anh_trieu"] = round(M["n_params"] / 1e6, 2)
        print(name, "GPU per-query...", flush=True)
        r["gpu_moi_truy_van"] = per_query(M, hn, imgs, "cuda", 20, 3)
        print(" ", r["gpu_moi_truy_van"], flush=True)
        r["gpu_thong_luong"] = throughput(M, tp_imgs, "cuda")
        print(" ", r["gpu_thong_luong"], flush=True)
        del M; torch.cuda.empty_cache()
        M = loader("cpu")
        print(name, "CPU per-query...", flush=True)
        r["cpu_moi_truy_van"] = per_query(M, hn, imgs[:50], "cpu", 5, 1)
        print(" ", r["cpu_moi_truy_van"], flush=True)
        del M
        res["models"][name] = r
    res["torch_threads_cpu"] = torch.get_num_threads()
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
