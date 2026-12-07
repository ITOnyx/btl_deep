"""
Pha 4.E — Độ trễ Model thuần (B1, cosine + HNSW) trên gallery lớn nhất của mỗi bộ benchmark
(`fashion200k`: 29.786 ảnh; `fashioniq`: loại lớn nhất `shirt`).

Theo AGENTS C.8: warmup 20, torch.cuda.synchronize() quanh mỗi truy vấn, 5 lượt × 200 truy vấn mỗi luồng,
báo p50/p95/p99. Thứ tự luồng xáo trộn mỗi lượt (seed 42). Ghi kèm nhiệt độ GPU, xung nhịp SM, công suất
(nvidia-smi lấy mẫu 1 giây suốt lúc đo), nguồn điện và chế độ nguồn Windows.
Trạng thái NGUỘI: nhiệt độ nghỉ = min 60 mẫu khi nhiệt độ đã ổn định (dao động <= 1 °C/60 s) trước khi nạp mô hình;
chờ GPU <= nghỉ + 5 °C trước mỗi lượt.

4 luồng áp dụng được:
  t2i          câu tiếng Việt -> encode_text -> HNSW top-10
  i2i_upload   ảnh từ tệp -> SigLIPPreprocessor -> encode_image -> HNSW top-10
  cir_catalog  vector ảnh đã lưu trong gallery + câu sửa VI -> encode_text -> chuẩn hóa(tổng) -> HNSW top-10
  cir_upload   ảnh từ tệp + câu sửa VI -> encode cả hai -> chuẩn hóa(tổng) -> HNSW top-10

Dùng:
  .venv_siglip2/Scripts/python.exe scripts/p4_latency.py --dataset fashion200k
  .venv_siglip2/Scripts/python.exe scripts/p4_latency.py --dataset fashioniq
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import random
import subprocess
import sys
import threading
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
Q = "temperature.gpu,clocks.sm,power.draw"


class Telemetry:
    def __init__(self):
        self.samples: list[tuple[float, float, float, float]] = []
        self.proc = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader,nounits", "-lms", "1000"],
            stdout=subprocess.PIPE,
            text=True,
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            try:
                t, c, p = (float(x) for x in line.strip().split(","))
                self.samples.append((time.time(), t, c, p))
            except ValueError:
                pass

    def window(self, t0: float, t1: float) -> dict:
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return {}
        a = np.array([x[1:] for x in s])
        return {
            "n_samples": len(s),
            "temp_mean": round(float(a[:, 0].mean()), 1),
            "temp_max": float(a[:, 0].max()),
            "sm_clock_mean": round(float(a[:, 1].mean()), 0),
            "sm_clock_min": float(a[:, 1].min()),
            "power_mean_w": round(float(a[:, 2].mean()), 1),
        }

    def temp(self) -> float:
        return self.samples[-1][1] if self.samples else 99.0

    def stop(self):
        self.proc.terminate()


def power_info() -> dict:
    out = {}
    try:
        out["scheme"] = subprocess.check_output(["powercfg", "/getactivescheme"], text=True).strip()
        r = subprocess.check_output(
            [
                "reg", "query",
                r"HKLM\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes",
                "/v", "ActiveOverlayAcPowerScheme",
            ],
            text=True,
        )
        out["ac_overlay"] = r.strip().splitlines()[-1].split()[-1]
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    try:
        b = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"],
            text=True,
        ).strip()
        out["battery_status"] = b
        out["on_ac"] = b in ("2", "6", "7", "8", "9")
    except Exception as e:  # noqa: BLE001
        out["battery_error"] = str(e)
    return out


def sync():
    torch.cuda.synchronize()


def resolve_gallery(code: str, dataset: str, index_root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    if dataset == "fashion200k":
        return index_root / f"bench_fashion200k_{code}", DATA / f"bench_latency_{code}_fashion200k.json"
    # FashionIQ: chọn gallery lớn nhất trong 3 loại (dress / shirt / toptee)
    best_cat, best_n, best_dir = "", -1, None
    for c in P.FIQ_CATS:
        d = index_root / f"bench_fashioniq_{code}" / c
        man = json.load(open(d / "manifest.json", encoding="utf-8"))
        if man["n_vectors"] > best_n:
            best_n = man["n_vectors"]
            best_cat = c
            best_dir = d
    assert best_dir is not None
    return best_dir, DATA / f"bench_latency_{code}_fashioniq_{best_cat}.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fashion200k", choices=["fashion200k", "fashioniq"])
    ap.add_argument("--code", default="B1")
    ap.add_argument("--index-root", default="index")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    code = a.code
    idx_root = pathlib.Path(a.index_root)
    if not idx_root.is_absolute():
        idx_root = ROOT / idx_root
    d, out_p = resolve_gallery(code, a.dataset, idx_root)
    if a.out:
        out_p = pathlib.Path(a.out)
        if not out_p.is_absolute():
            out_p = ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
    prev = json.load(open(out_p, encoding="utf-8")) if (out_p.exists() and not a.force) else {}
    if prev.get("complete") and not a.force:
        print(out_p.name, "đã xong — bỏ qua")
        return

    tel = Telemetry()
    # nhiệt độ nghỉ: chờ GPU nguội tới khi ổn định (dao động <= 1 °C trong 60 mẫu liên tiếp, tối đa 5 phút)
    t_idle = time.time()
    time.sleep(61)
    while time.time() - t_idle < 300:
        last = [x[1] for x in tel.samples[-60:]]
        if len(last) >= 60 and max(last) - min(last) <= 1:
            break
        time.sleep(10)
    idle = min(x[1] for x in tel.samples[-60:]) if tel.samples else 99.0
    idle_wait_s = round(time.time() - t_idle, 0)
    print(f"[{a.dataset}] idle_temp_c={idle} (waited {idle_wait_s}s), power={power_info()}", flush=True)

    enc = BenchEncoder(code, low_mem=True)
    idmap = json.load(open(d / "id_map.json", encoding="utf-8"))
    emb = np.load(d / "image_embeddings.npy")
    hn = FaissHNSWIndex.load(d / "faiss_hnsw.bin", ef_search=128)
    tr_f = json.load(open(DATA / "bench_translations_fashion200k.json", encoding="utf-8"))["translations"]
    tr_q = json.load(open(DATA / "bench_translations_fashioniq.json", encoding="utf-8"))["translations"]

    rng = random.Random(42)
    n = 200
    texts = rng.sample(sorted(tr_f.values()), n + 20)
    mods = rng.sample(sorted(tr_q.values()), n + 20)
    sampled_items = rng.sample(idmap, n + 20)
    imgs = [ROOT / it["path"] for it in sampled_items]
    cat_idxs = [int(it["idx"]) for it in sampled_items]

    def t2i(i):
        v = enc.encode_texts([texts[i]], batch_size=1)
        hn.search(v, top_k=10)

    def i2i(i):
        v = enc.encode_images([imgs[i]], batch_size=1)
        hn.search(v, top_k=10)

    def cir_cat(i):
        a_vec = emb[cat_idxs[i] : cat_idxs[i] + 1]
        b_vec = enc.encode_texts([mods[i]], batch_size=1)
        v = a_vec + b_vec
        hn.search((v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)).astype(np.float32), top_k=10)

    def cir_up(i):
        a_vec = enc.encode_images([imgs[i]], batch_size=1)
        b_vec = enc.encode_texts([mods[i]], batch_size=1)
        v = a_vec + b_vec
        hn.search((v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)).astype(np.float32), top_k=10)

    flows = {"t2i": t2i, "i2i_upload": i2i, "cir_catalog": cir_cat, "cir_upload": cir_up}
    for fn in flows.values():  # warmup 20
        for i in range(n, n + 20):
            fn(i)

    res = {
        "code": code,
        "dataset": a.dataset,
        "gallery": str(d.relative_to(ROOT)).replace("\\", "/"),
        "n_gallery": len(idmap),
        "n_queries_per_run": n,
        "warmup_queries": 20,
        "idle_temp_c": idle,
        "idle_wait_s": idle_wait_s,
        "idle_rule": "nhiệt độ ổn định (dao động <= 1 °C trong 60 mẫu 1 giây), GPU không tải",
        "cold_rule": "trước mỗi lượt chờ GPU <= nhiệt độ nghỉ + 5 °C (tối đa 120 s)",
        "power": power_info(),
        "gpu": torch.cuda.get_device_name(0),
        "runs": {k: [] for k in flows},
    }

    start = min((len(v) for v in prev.get("runs", {}).values()), default=0) if (prev and set(prev.get("runs", {})) == set(flows)) else 0
    if start:
        res["runs"] = {k: v[:start] for k, v in prev["runs"].items()}
        res["sessions"] = prev.get("sessions", [])
    res.setdefault("sessions", []).append({
        "from_run": start,
        "idle_temp_c": idle,
        "power": res["power"],
        "started": dt.datetime.now().isoformat(timespec="seconds"),
    })

    order = list(flows)
    for run in range(start, 5):
        t_wait = time.time()
        while tel.temp() > idle + 5 and time.time() - t_wait < 120:
            time.sleep(3)
        waited = round(time.time() - t_wait, 0)
        random.Random(42 + run).shuffle(order)
        for name in order:
            lat = []
            t0 = time.time()
            for i in range(n):
                sync()
                s = time.perf_counter()
                flows[name](i)
                sync()
                lat.append((time.perf_counter() - s) * 1000)
            arr = np.array(lat)
            res["runs"][name].append({
                "run": run,
                "order": list(order),
                "waited_cold_s": waited,
                "temp_start": tel.window(t0 - 1.5, t0 + 1.5).get("temp_mean"),
                "p50": round(float(np.percentile(arr, 50)), 1),
                "p95": round(float(np.percentile(arr, 95)), 1),
                "p99": round(float(np.percentile(arr, 99)), 1),
                **tel.window(t0, time.time()),
            })
            print(f"  run {run} {name:11s}: {res['runs'][name][-1]}", flush=True)
        res["complete"] = False
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    res["summary"] = {}
    for name, runs in res["runs"].items():
        res["summary"][name] = {
            q: {
                "mean": round(float(np.mean([r[q] for r in runs])), 1),
                "min": min(r[q] for r in runs),
                "max": max(r[q] for r in runs),
            }
            for q in ("p50", "p95", "p99")
        } | {
            "temp_mean": round(float(np.mean([r.get("temp_mean", np.nan) for r in runs])), 1),
            "temp_max": max(r.get("temp_max", 0.0) for r in runs),
            "sm_clock_mean": round(float(np.mean([r.get("sm_clock_mean", np.nan) for r in runs])), 0),
            "power_mean_w": round(float(np.mean([r.get("power_mean_w", np.nan) for r in runs])), 1),
            "pass_p95_lt_200": all(r["p95"] < 200 for r in runs),
        }

    res["commit"] = get_git_head(ROOT)
    res["seed"] = 42
    res["run_at"] = dt.datetime.now().isoformat(timespec="seconds")
    tel.stop()
    enc.close()
    res["complete"] = True
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
