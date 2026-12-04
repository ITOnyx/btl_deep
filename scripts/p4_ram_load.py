"""
Pha 4 — Đo đỉnh RAM của bước NẠP mô hình benchmark (đường cũ load_siglip_model vs đường ít RAM) và ghi dấu vân tay
trọng số sau khi nạp (SHA-256 từng tensor của state_dict, đúng dtype trên GPU) để so hai đường nạp.

RAM đọc bằng Windows API (GetProcessMemoryInfo qua ctypes; cùng bộ đếm psutil dùng trên Windows: WorkingSet = rss,
PrivateUsage = private), lấy mẫu 0,5 s trong suốt bước nạp, kèm PeakWorkingSetSize do Windows tự ghi.
Mỗi lần chạy là một tiến trình mới.  Dùng: python scripts/p4_ram_load.py --code B1 --loader new|old
Ghi thêm vào reports/hoan_thien/data/bench_ram_load.json (khóa "<code>__<loader>").
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import datetime as dt
import hashlib
import json
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "hoan_thien" / "data" / "bench_ram_load.json"


class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.GetCurrentProcess.restype = wt.HANDLE
_k32.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
_k32.K32GetProcessMemoryInfo.restype = wt.BOOL


def mem() -> PMC:
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    if not _k32.K32GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError(ctypes.get_last_error(), "K32GetProcessMemoryInfo thất bại")
    return c


class MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def avail_gb() -> float:
    m = MemStatus()
    m.dwLength = ctypes.sizeof(MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.ullAvailPhys / 2**30, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--loader", required=True, choices=["new", "old"])
    a = ap.parse_args()
    G = 2**30
    samples: list[tuple[float, int, int]] = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            m = mem()
            samples.append((time.time(), m.WorkingSetSize, m.PrivateUsage))
            time.sleep(0.5)

    free0 = avail_gb()
    import torch
    from src.eval.benchmarks.encoders import BenchEncoder
    base = mem()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.time()
    enc = BenchEncoder(a.code, low_mem=(a.loader == "new"))
    torch.cuda.synchronize()
    secs = time.time() - t0
    stop.set()
    th.join()
    after = mem()
    sd = enc.model.state_dict()
    digest = {k: hashlib.sha256(v.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16] + f":{str(v.dtype)}:{tuple(v.shape)}"
              for k, v in sd.items()}
    res = {"code": a.code, "loader": a.loader, "python": sys.executable,
           "transformers": __import__("transformers").__version__, "torch": torch.__version__,
           "ram_avail_before_gb": free0, "load_seconds": round(secs, 1),
           "baseline_after_imports_gb": {"working_set": round(base.WorkingSetSize / G, 2), "private": round(base.PrivateUsage / G, 2)},
           "peak_sampled_0_5s_gb": {"working_set": round(max(s[1] for s in samples) / G, 2),
                                    "private": round(max(s[2] for s in samples) / G, 2), "n_samples": len(samples)},
           "peak_os_gb": {"PeakWorkingSetSize": round(after.PeakWorkingSetSize / G, 2),
                          "PeakPagefileUsage(private)": round(after.PeakPagefileUsage / G, 2)},
           "after_load_gb": {"working_set": round(after.WorkingSetSize / G, 2), "private": round(after.PrivateUsage / G, 2)},
           "vram_allocated_gb": round(torch.cuda.memory_allocated() / G, 2),
           "n_state_dict_tensors": len(sd), "n_checkpoint_tensors": getattr(enc.model, "_n_checkpoint_tensors", None),
           "state_dict_digest_sha256": hashlib.sha256(json.dumps(digest, sort_keys=True).encode()).hexdigest(),
           "measured_at": dt.datetime.now().isoformat(timespec="seconds")}
    digest_p = OUT.parent / "bench_ram_load_digests"
    digest_p.mkdir(parents=True, exist_ok=True)
    (digest_p / f"{a.code}__{a.loader}.json").write_text(json.dumps(digest, indent=0), encoding="utf-8")
    allr = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {}
    allr[f"{a.code}__{a.loader}"] = res
    OUT.write_text(json.dumps(allr, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("code", "loader", "load_seconds", "peak_sampled_0_5s_gb", "peak_os_gb",
                                          "n_state_dict_tensors", "state_dict_digest_sha256")}, ensure_ascii=False))
    enc.close()


if __name__ == "__main__":
    main()
