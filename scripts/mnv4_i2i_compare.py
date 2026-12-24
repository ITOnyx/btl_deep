"""So sánh luồng Ảnh→Ảnh khi thay bộ mã hóa ảnh SigLIP2 bằng MobileNetV4.

Cùng truy vấn, cùng nhãn đúng, cùng chỉ mục FAISS HNSW (M=32, efConstruction=200, efSearch=128) như phần
đánh giá SigLIP2 trong báo cáo:
  - Fashion200K Ảnh→Ảnh (giao thức cùng mã sản phẩm, 26.741 truy vấn, gallery 29.786 ảnh).
  - Bộ crawl đầu tiên (crawl_v2, 10.057 ảnh) và bộ crawl thứ hai (crawl_v3): 200 ảnh ngẫu nhiên seed 42,
    nhãn đúng = cùng loại, giới tính, màu (giống scripts/b4_system_eval.py::_run_i2i_200).
  - Độ trễ Ảnh→Ảnh trên bộ crawl đầu tiên (20 khởi động + 3 lượt × 200 ảnh), ảnh trong bộ nhớ và đọc từ đĩa.

Hai biến thể MobileNetV4 (mobilenetv4_conv_medium, vector 1280 chiều sau global pooling, chuẩn hóa L2):
  - mnv4_in1k: trọng số ImageNet-1k gốc của timm.
  - mnv4_ft:   backbone đã tinh chỉnh trong data/catalog/mnv4/best.pt (phân loại loại/giới tính/màu).
SigLIP2 gốc (B0) và SigLIP2 tinh chỉnh (B4) đọc lại từ chỉ mục đã có để lấy kết quả theo từng truy vấn.

Chạy: .venv_siglip2/Scripts/python.exe scripts/mnv4_i2i_compare.py
Kết quả: reports/hoan_thien/mnv4_i2i/results.json
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p4_eval_bench import load_index, metrics_for, search  # noqa: E402
from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff, compute_average_precision  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402
from src.model.mnv4_classifier import BACKBONE, DEFAULT_CKPT, preprocess_image  # noqa: E402

OUT = ROOT / "reports" / "hoan_thien" / "mnv4_i2i"
CACHE = ROOT / "data" / "mnv4_i2i_cache"
SYS_TMP = ROOT / "data" / "bench_b4_tmp" / "system"
B4_SYS = ROOT / "reports" / "hoan_thien" / "b4_10ep" / "system"
K, SEED = 10, 42
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build_encoder(variant: str) -> torch.nn.Module:
    import timm

    if variant == "mnv4_in1k":
        m = timm.create_model(BACKBONE, pretrained=True, num_classes=0)
    else:
        m = timm.create_model(BACKBONE, pretrained=False, num_classes=0)
        ck = torch.load(str(DEFAULT_CKPT), map_location="cpu", weights_only=False)
        sd = {k[len("backbone."):]: v for k, v in ck["state_dict"].items() if k.startswith("backbone.")}
        m.load_state_dict(sd, strict=True)
    return m.eval().to(DEV)


class _DS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return preprocess_image(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def encode_paths(model, paths: list[pathlib.Path], tag: str) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / f"{tag}.npy"
    if cp.exists():
        return np.load(cp)
    dl = torch.utils.data.DataLoader(_DS(paths), batch_size=128, num_workers=4)
    out, t0 = [], time.time()
    for x in dl:
        with torch.autocast(DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
            f = model(x.to(DEV, non_blocking=True))
        out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
    E = np.concatenate(out).astype(np.float32)
    print(f"  encoded {tag}: {E.shape} in {time.time() - t0:.1f}s", flush=True)
    np.save(cp, E)
    return E


def hnsw_of(E: np.ndarray) -> FaissHNSWIndex:
    h = FaissHNSWIndex(dim=E.shape[1], M=32, ef_construction=200, ef_search=128)
    h.add(E.copy())
    return h


def summ(v: np.ndarray) -> float:
    return round(float(np.mean(v)), 4)


# ---------------- Fashion200K ----------------
def f200k(models: dict) -> dict:
    print("=== Fashion200K Ảnh→Ảnh ===", flush=True)
    res = {}
    # SigLIP2 gốc (B0) và tinh chỉnh (B4) — đọc lại chỉ mục đã có
    perq = {}
    for code, d in (("SigLIP2 gốc", ROOT / "index" / "bench_fashion200k_B0"),
                    ("SigLIP2 tinh chỉnh", ROOT / "data" / "bench_b4_tmp" / "bench_fashion200k_B4")):
        _, idmap, emb, hn = load_index(d, "fashion200k")
        qi = P.fashion200k_i2i(idmap)
        ranked = search(hn, emb[[q["query_idx"] for q in qi]], 50, [set(q["exclude"]) for q in qi], set())
        m = metrics_for(ranked, [q["relevant"] for q in qi], ks=(1, 5, 10))
        perq[code] = m
        res[code] = {k: summ(v) for k, v in m.items()} | {"n_queries": len(qi)}
        print(" ", code, res[code], flush=True)
    paths = [ROOT / it["path"] for it in idmap]
    for name, model in models.items():
        E = encode_paths(model, paths, f"f200k_{name}")
        hn = hnsw_of(E)
        ranked = search(hn, E[[q["query_idx"] for q in qi]], 50, [set(q["exclude"]) for q in qi], set())
        m = metrics_for(ranked, [q["relevant"] for q in qi], ks=(1, 5, 10))
        perq[name] = m
        res[name] = {k: summ(v) for k, v in m.items()} | {"n_queries": len(qi)}
        print(" ", name, res[name], flush=True)
    res["bootstrap"] = boot(perq, "r@10", "ap@10")
    return res


def boot(perq: dict, *keys) -> dict:
    out = {}
    for ref in ("SigLIP2 tinh chỉnh", "SigLIP2 gốc"):
        for name in ("mnv4_in1k", "mnv4_ft"):
            if name in perq and ref in perq:
                out[f"{name}_minus_{ref}"] = {
                    k: {kk: round(vv, 4) for kk, vv in bootstrap_ci_diff(perq[ref][k], perq[name][k]).items()}
                    for k in keys}
    return out


# ---------------- Bộ crawl ----------------
def crawl_sample(id_map: list[dict]):
    rng = np.random.default_rng(SEED)
    labelled = [i for i, m in enumerate(id_map) if m.get("baseColour") and m.get("gender") and m.get("articleType")]
    sample = sorted(rng.choice(labelled, size=200, replace=False).tolist())
    qs = []
    for j in sample:
        m = id_map[j]
        gt = {x["item_id"] for x in id_map if x["item_id"] != m["item_id"] and x["articleType"] == m["articleType"]
              and x["gender"] == m["gender"] and x["baseColour"] == m["baseColour"]}
        if gt:
            qs.append((j, gt))
    return sample, qs


def crawl_eval(name_ds: str, models: dict, b4_file: pathlib.Path, b4_key: str) -> dict:
    print(f"=== {name_ds} Ảnh→Ảnh ===", flush=True)
    id_map = json.load(open(SYS_TMP / f"{name_ds}_gallery" / "id_map.json", encoding="utf-8"))
    _, qs = crawl_sample(id_map)
    b4 = json.load(open(b4_file, encoding="utf-8"))
    b4_rows = {r["id"]: r for r in b4[b4_key]}
    perq = {"SigLIP2 tinh chỉnh": {"r@1": [], "r@5": [], "r@10": [], "ap@10": []}}
    res = {"n_gallery": len(id_map)}
    for name, model in models.items():
        E = encode_paths(model, [ROOT / m["path"] for m in id_map], f"{name_ds}_{name}")
        hn = hnsw_of(E)
        rows = {"r@1": [], "r@5": [], "r@10": [], "ap@10": []}
        for j, gt in qs:
            _, I = hn.search(E[j:j + 1], top_k=K + 1)
            ids = [id_map[i]["item_id"] for i in I[0] if i >= 0 and id_map[i]["item_id"] != id_map[j]["item_id"]][:K]
            rel = [int(i in gt) for i in ids]
            rows["r@1"].append(float(any(rel[:1])))
            rows["r@5"].append(float(any(rel[:5])))
            rows["r@10"].append(float(any(rel[:10])))
            rows["ap@10"].append(float(compute_average_precision(rel, total_relevant=min(len(gt), K))))
        perq[name] = {k: np.array(v) for k, v in rows.items()}
        res[name] = {k: summ(v) for k, v in perq[name].items()} | {"n": len(qs)}
        print(" ", name, res[name], flush=True)
    for j, _ in qs:
        r = b4_rows[str(id_map[j]["item_id"])]
        for k, kk in (("r@1", "r1"), ("r@5", "r5"), ("r@10", "r10"), ("ap@10", "ap10")):
            perq["SigLIP2 tinh chỉnh"][k].append(r[kk])
    perq["SigLIP2 tinh chỉnh"] = {k: np.array(v) for k, v in perq["SigLIP2 tinh chỉnh"].items()}
    res["SigLIP2 tinh chỉnh"] = {k: summ(v) for k, v in perq["SigLIP2 tinh chỉnh"].items()} | {"n": len(qs)}
    print("  SigLIP2 tinh chỉnh (đọc lại)", res["SigLIP2 tinh chỉnh"], flush=True)
    res["bootstrap"] = boot(perq, "r@10", "ap@10")
    return res


# ---------------- Độ trễ ----------------
@torch.no_grad()
def latency(models: dict) -> dict:
    print("=== Độ trễ Ảnh→Ảnh, bộ crawl đầu tiên ===", flush=True)
    id_map = json.load(open(SYS_TMP / "crawl_v2_gallery" / "id_map.json", encoding="utf-8"))
    sample, _ = crawl_sample(id_map)
    out = {}
    for name, model in models.items():
        hn = hnsw_of(np.load(CACHE / f"crawl_v2_{name}.npy"))

        def one(src):
            t0 = time.perf_counter()
            img = Image.open(src).convert("RGB") if not isinstance(src, Image.Image) else src
            x = preprocess_image(img).unsqueeze(0).to(DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
                f = model(x)
            v = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()
            hn.search(v, top_k=K + 1)
            return (time.perf_counter() - t0) * 1000.0

        paths = [ROOT / id_map[j]["path"] for j in sample]
        imgs = [Image.open(p).convert("RGB") for p in paths]
        for p in paths[:20]:
            one(p)
        ram, disk = [], []
        for _ in range(3):
            for im, p in zip(imgs, paths):
                ram.append(one(im))
                disk.append(one(p))
        pct = lambda a: {q: round(float(np.percentile(a, v)), 2) for q, v in (("p50", 50), ("p95", 95), ("p99", 99))}
        out[name] = {"ram": pct(ram), "disk": pct(disk)}
        print(" ", name, out[name], flush=True)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    models = {"mnv4_in1k": build_encoder("mnv4_in1k"), "mnv4_ft": build_encoder("mnv4_ft")}
    n_params = sum(p.numel() for p in models["mnv4_ft"].parameters())
    res = {"backbone": BACKBONE, "n_params": int(n_params), "dim": 1280, "device": DEV,
           "hnsw": {"M": 32, "efConstruction": 200, "efSearch": 128}}
    res["fashion200k"] = f200k(models)
    res["crawl_v2"] = crawl_eval("crawl_v2", models, B4_SYS / "crawl_v2_lat_i2i.json", "i2i_per_query")
    res["crawl_v3"] = crawl_eval("crawl_v3", models, B4_SYS / "crawl_v3" / "i2i.json", "per_query")
    res["latency_crawl_v2"] = latency(models)
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("saved", OUT / "results.json", flush=True)


if __name__ == "__main__":
    main()
