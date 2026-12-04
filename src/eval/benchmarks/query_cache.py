"""
Pha 4.A — Tách mã hóa truy vấn khỏi bước đánh giá + kiểm tra manifest (Hash Guard) + đo RAM đỉnh.

Cấu trúc cache cho mỗi cấu hình B0–B3 tại `index/bench_query_cache/<code>/`:
  - manifest.json: checkpoint_hash, model_name, max_text_length, text_lowercase, seed=42,
    danh sách entries (n_items, qids_sha256, texts_sha256, lang, dataset, shape, dtype, npy_file,
    gallery_manifest_sha256 nếu là combiner).
  - f200k_t2i_{en,vi}.npy
  - fiq_{dress,shirt,toptee}_{en,vi}.npy
  - fiq_{dress,shirt,toptee}_combiner_{en,vi}.npy  (chỉ B1/B2 có checkpoint)
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import datetime as dt
import hashlib
import json
import pathlib
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
CACHE_ROOT = ROOT / "index" / "bench_query_cache"


def get_git_head(root: pathlib.Path = ROOT) -> str:
    """Lấy commit hash HEAD; rơi về đọc .git/HEAD trực tiếp nếu môi trường không gọi được git."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:  # noqa: BLE001
        pass
    head_file = root / ".git" / "HEAD"
    if not head_file.exists():
        return "unknown"
    head_txt = head_file.read_text(encoding="utf-8").strip()
    if not head_txt.startswith("ref:"):
        return head_txt
    ref = head_txt.split(":", 1)[1].strip()
    ref_file = root / ".git" / ref
    if ref_file.exists():
        return ref_file.read_text(encoding="utf-8").strip()
    packed = root / ".git" / "packed-refs"
    if packed.exists():
        for line in packed.read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    return "unknown"


def sha256_str_list(items: Sequence[str]) -> str:
    payload = json.dumps(list(items), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ RAM Monitor (0,5 s)

class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t),
    ]


class _MemStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _win_mem() -> _PMC:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wt.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
    k32.K32GetProcessMemoryInfo.restype = wt.BOOL
    c = _PMC()
    c.cb = ctypes.sizeof(_PMC)
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError(ctypes.get_last_error(), "K32GetProcessMemoryInfo thất bại")
    return c


def ram_avail_gb() -> float:
    try:
        import psutil  # type: ignore
        return round(psutil.virtual_memory().available / (2**30), 2)
    except Exception:  # noqa: BLE001
        m = _MemStatus()
        m.dwLength = ctypes.sizeof(_MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.ullAvailPhys / (2**30), 2)


class RamMonitor:
    """Lấy mẫu RAM tiến trình mỗi `interval_s` (mặc định 0,5 s). Dùng psutil nếu có, nếu không dùng
    Windows API K32GetProcessMemoryInfo (cùng bộ đếm rss/private như psutil trên Windows)."""

    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: list[tuple[float, int, int]] = []
        self.ram_avail_before_gb: float = 0.0
        self._psutil_proc = None
        try:
            import psutil  # type: ignore
            self._psutil_proc = psutil.Process()
            self.backend = "psutil"
        except Exception:  # noqa: BLE001
            self.backend = "win32_K32GetProcessMemoryInfo"

    def _read_bytes(self) -> tuple[int, int]:
        if self._psutil_proc is not None:
            mi = self._psutil_proc.memory_info()
            ws = int(getattr(mi, "rss", 0))
            priv = int(getattr(mi, "private", getattr(mi, "vms", 0)))
            return ws, priv
        c = _win_mem()
        return int(c.WorkingSetSize), int(c.PrivateUsage)

    def _loop(self) -> None:
        while not self._stop.is_set():
            ws, priv = self._read_bytes()
            self.samples.append((time.time(), ws, priv))
            self._stop.wait(self.interval_s)

    def start(self) -> "RamMonitor":
        self.ram_avail_before_gb = ram_avail_gb()
        ws, priv = self._read_bytes()
        self.samples = [(time.time(), ws, priv)]
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        ws, priv = self._read_bytes()
        self.samples.append((time.time(), ws, priv))
        G = float(2**30)
        out: dict[str, Any] = {
            "backend": self.backend,
            "interval_s": self.interval_s,
            "ram_avail_before_gb": self.ram_avail_before_gb,
            "ram_avail_after_gb": ram_avail_gb(),
            "n_samples": len(self.samples),
            "peak_sampled_gb": {
                "working_set": round(max(s[1] for s in self.samples) / G, 3),
                "private": round(max(s[2] for s in self.samples) / G, 3),
            },
            "end_gb": {
                "working_set": round(ws / G, 3),
                "private": round(priv / G, 3),
            },
        }
        try:
            c = _win_mem()
            out["peak_os_gb"] = {
                "PeakWorkingSetSize": round(c.PeakWorkingSetSize / G, 3),
                "PeakPagefileUsage_private": round(c.PeakPagefileUsage / G, 3),
            }
        except Exception:  # noqa: BLE001
            pass
        return out


# ------------------------------------------------------------------ Manifest & Cache Validation

def load_manifest(cache_dir: pathlib.Path) -> Optional[dict[str, Any]]:
    mp = cache_dir / "manifest.json"
    if not mp.exists():
        return None
    try:
        return json.loads(mp.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def save_manifest(cache_dir: pathlib.Path, manifest: dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(cache_dir / "manifest.json")


def validate_entry(
    cache_dir: pathlib.Path,
    key: str,
    *,
    expected_code: str,
    expected_checkpoint_hash: str,
    expected_qids: Sequence[str],
    expected_texts: Sequence[str],
    expected_lang: str,
    expected_seed: int = 42,
    expected_dim: int = 1152,
    expected_gallery_manifest_sha256: Optional[str] = None,
) -> tuple[bool, str]:
    """Kiểm tra một mục cache (.npy + manifest). Trả về (hợp_lệ, lý_do)."""
    man = load_manifest(cache_dir)
    if man is None:
        return False, "thiếu manifest.json"
    if man.get("code") != expected_code:
        return False, f"code lệch: {man.get('code')} != {expected_code}"
    if man.get("checkpoint_hash") != expected_checkpoint_hash:
        return False, f"checkpoint_hash lệch: {man.get('checkpoint_hash')} != {expected_checkpoint_hash}"
    if man.get("seed") != expected_seed:
        return False, f"seed lệch: {man.get('seed')} != {expected_seed}"
    entries = man.get("entries") or {}
    if key not in entries:
        return False, f"thiếu entry '{key}'"
    ent = entries[key]
    if ent.get("lang") != expected_lang:
        return False, f"lang lệch cho '{key}': {ent.get('lang')} != {expected_lang}"
    if ent.get("n_items") != len(expected_qids):
        return False, f"n_items lệch cho '{key}': {ent.get('n_items')} != {len(expected_qids)}"
    q_hash = sha256_str_list(expected_qids)
    if ent.get("qids_sha256") != q_hash:
        return False, f"qids_sha256 lệch cho '{key}'"
    t_hash = sha256_str_list(expected_texts)
    if ent.get("texts_sha256") != t_hash:
        return False, f"texts_sha256 lệch cho '{key}'"
    if expected_gallery_manifest_sha256 is not None:
        if ent.get("gallery_manifest_sha256") != expected_gallery_manifest_sha256:
            return False, f"gallery_manifest_sha256 lệch cho '{key}'"
    npy_name = ent.get("npy_file")
    if not npy_name:
        return False, f"thiếu npy_file cho '{key}'"
    npy_path = cache_dir / npy_name
    if not npy_path.exists():
        return False, f"thiếu tệp {npy_path.name}"
    try:
        arr = np.load(npy_path, mmap_mode="r")
    except Exception as exc:  # noqa: BLE001
        return False, f"lỗi đọc {npy_path.name}: {exc}"
    expected_shape = (len(expected_qids), expected_dim)
    if tuple(arr.shape) != expected_shape:
        return False, f"shape lệch cho '{key}': {tuple(arr.shape)} != {expected_shape}"
    if arr.dtype != np.float32:
        return False, f"dtype lệch cho '{key}': {arr.dtype} != float32"
    if tuple(ent.get("shape") or ()) != expected_shape:
        return False, f"manifest shape lệch cho '{key}'"
    return True, "ok"


def load_validated_entry(
    cache_dir: pathlib.Path,
    key: str,
    *,
    expected_code: str,
    expected_checkpoint_hash: str,
    expected_qids: Sequence[str],
    expected_texts: Sequence[str],
    expected_lang: str,
    expected_seed: int = 42,
    expected_dim: int = 1152,
    expected_gallery_manifest_sha256: Optional[str] = None,
) -> np.ndarray:
    ok, reason = validate_entry(
        cache_dir,
        key,
        expected_code=expected_code,
        expected_checkpoint_hash=expected_checkpoint_hash,
        expected_qids=expected_qids,
        expected_texts=expected_texts,
        expected_lang=expected_lang,
        expected_seed=expected_seed,
        expected_dim=expected_dim,
        expected_gallery_manifest_sha256=expected_gallery_manifest_sha256,
    )
    if not ok:
        raise ValueError(f"Cache query không hợp lệ ({cache_dir.name}/{key}): {reason}")
    man = load_manifest(cache_dir)
    assert man is not None
    npy_path = cache_dir / man["entries"][key]["npy_file"]
    return np.ascontiguousarray(np.load(npy_path), dtype=np.float32)


def ensure_encoded_entries(
    cache_dir: pathlib.Path,
    *,
    code: str,
    checkpoint_hash: str,
    encoder_factory: Callable[[], Any],
    tasks: list[dict[str, Any]],
    encode_fn: Callable[[Any, dict[str, Any]], np.ndarray],
    meta_builder: Callable[[Any], dict[str, Any]],
    seed: int = 42,
    dim: int = 1152,
    force: bool = False,
) -> dict[str, Any]:
    """
    Mã hóa từng mục trong `tasks` nếu chưa có hoặc manifest không hợp lệ; mục hợp lệ thì bỏ qua.
    `encoder_factory` chỉ được gọi TỐI ĐA MỘT LẦN nếu có ít nhất một mục cần mã hóa; nếu mọi mục
    đều hợp lệ, mô hình hoàn toàn không được nạp.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    pending: list[dict[str, Any]] = []
    skipped: list[str] = []

    for task in tasks:
        if not force:
            ok, _ = validate_entry(
                cache_dir,
                task["key"],
                expected_code=code,
                expected_checkpoint_hash=checkpoint_hash,
                expected_qids=task["qids"],
                expected_texts=task["texts"],
                expected_lang=task["lang"],
                expected_seed=seed,
                expected_dim=dim,
                expected_gallery_manifest_sha256=task.get("gallery_manifest_sha256"),
            )
            if ok:
                skipped.append(task["key"])
                continue
        pending.append(task)

    encoded: list[str] = []
    if not pending:
        return {"loaded_model": False, "skipped": skipped, "encoded": encoded}

    man = load_manifest(cache_dir)
    if man is None or man.get("code") != code or man.get("checkpoint_hash") != checkpoint_hash or man.get("seed") != seed:
        man = {
            "version": 1,
            "code": code,
            "checkpoint_hash": checkpoint_hash,
            "seed": seed,
            "entries": {},
        }

    enc = encoder_factory()
    try:
        man.update(meta_builder(enc))
        man["code"] = code
        man["checkpoint_hash"] = checkpoint_hash
        man["seed"] = seed
        man["updated_at"] = dt.datetime.now().isoformat(timespec="seconds")
        for task in pending:
            key = task["key"]
            vecs = np.ascontiguousarray(encode_fn(enc, task), dtype=np.float32)
            if tuple(vecs.shape) != (len(task["qids"]), dim):
                raise RuntimeError(f"Output shape không khớp cho {key}: {tuple(vecs.shape)} != {(len(task['qids']), dim)}")
            npy_name = f"{key}.npy"
            npy_path = cache_dir / npy_name
            np.save(npy_path, vecs)
            ent = {
                "dataset": task["dataset"],
                "kind": task.get("kind", "text"),
                "lang": task["lang"],
                "n_items": len(task["qids"]),
                "qids_sha256": sha256_str_list(task["qids"]),
                "texts_sha256": sha256_str_list(task["texts"]),
                "npy_file": npy_name,
                "shape": [int(vecs.shape[0]), int(vecs.shape[1])],
                "dtype": "float32",
                "encoded_at": dt.datetime.now().isoformat(timespec="seconds"),
            }
            if task.get("gallery_manifest_sha256") is not None:
                ent["gallery_manifest_sha256"] = task["gallery_manifest_sha256"]
            man["entries"][key] = ent
            save_manifest(cache_dir, man)
            encoded.append(key)
    finally:
        if hasattr(enc, "close"):
            enc.close()

    return {"loaded_model": True, "skipped": skipped, "encoded": encoded}
