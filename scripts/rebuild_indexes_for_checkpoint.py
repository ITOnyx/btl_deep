"""
Dựng lại các chỉ mục ảnh bằng checkpoint khai báo trong config.yaml (paths.checkpoint_file + checkpoint.checkpoint_hash).

- Giữ nguyên id_map.json (cùng sản phẩm, cùng thứ tự), chỉ mã hóa lại ảnh và dựng lại HNSW.
- Bản cũ được sao lưu sang index/_backup_<tag>/<gallery>/ trước khi ghi (không ghi đè nếu bản sao lưu đã tồn tại).
- Dùng đúng đường tiền xử lý của app (SigLIPPreprocessor) và kiểm tra SHA-256 checkpoint khi nạp.
- Ảnh đã có vector của checkpoint này ở gallery khác (đã dựng lại) được dùng lại, không mã hóa lần nữa
  -> nên đặt gallery lớn nhất lên đầu. Gallery đã mang đúng checkpoint_hash thì bỏ qua (chạy lại được).

Chạy: python scripts/rebuild_indexes_for_checkpoint.py --backup-tag vit1 test_gallery crawl_v2_gallery reference_gallery
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.index.faiss_index import FaissHNSWIndex  # noqa: E402
from src.model.siglip_model import load_siglip_model  # noqa: E402
from src.preprocess.pipeline import SigLIPPreprocessor  # noqa: E402


def _key(path: str) -> str:
    return path.replace("\\", "/")


def _git_head() -> str:
    try:
        env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1")
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, env=env).strip()
    except Exception:
        head_file = ROOT / ".git" / "HEAD"
        if head_file.exists():
            txt = head_file.read_text(encoding="utf-8").strip()
            if txt.startswith("ref: "):
                ref = ROOT / ".git" / txt[5:].strip()
                if ref.exists():
                    return ref.read_text(encoding="utf-8").strip()
            return txt
        return "unknown"


def known_vectors(ckpt_hash: str, extra_dirs: list[Path] | None = None) -> dict:
    """path -> (memmap, row_idx) từ mọi gallery đã mang checkpoint_hash này (không copy vector vào RAM)."""
    known: dict = {}
    cand_dirs = [man.parent for man in sorted((ROOT / "index").glob("*/manifest.json"))]
    if extra_dirs:
        for d in extra_dirs:
            p = d if d.is_absolute() else (ROOT / d)
            if (p / "manifest.json").exists():
                cand_dirs.append(p)
    for gdir in cand_dirs:
        try:
            m = json.load(open(gdir / "manifest.json", encoding="utf-8"))
            if m.get("checkpoint_hash") != ckpt_hash or not (gdir / "image_embeddings.npy").exists():
                continue
            ids = json.load(open(gdir / "id_map.json", encoding="utf-8"))
            E = np.load(gdir / "image_embeddings.npy", mmap_mode="r")
            for i, it in enumerate(ids):
                k = _key(it["path"])
                if k not in known:
                    known[k] = (E, i)
        except Exception as e:  # gallery hỏng/thiếu tệp thì bỏ qua, không chặn việc dựng
            print(f"(bỏ qua {gdir.name}: {e})", flush=True)
    return known


def rebuild(name: str, get_model, pre, device: str, ckpt_hash: str, backup_tag: str, batch: int,
            pool: ThreadPoolExecutor, extra_known_dirs: list[Path] | None = None) -> None:
    src = ROOT / "index" / name
    if json.load(open(src / "manifest.json", encoding="utf-8")).get("checkpoint_hash") == ckpt_hash:
        print(f"[{name}] đã mang checkpoint này — bỏ qua", flush=True)
        return
    backup = ROOT / "index" / f"_backup_{backup_tag}" / name
    if not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, backup)
        print(f"[{name}] đã sao lưu -> {backup}", flush=True)
    id_map = json.load(open(src / "id_map.json", encoding="utf-8"))
    old_manifest = json.load(open(src / "manifest.json", encoding="utf-8"))

    # Lưu từng phần (mỗi PART ảnh) vào _partial/ để chạy tiếp được nếu tiến trình bị dừng giữa chừng.
    part_dir = src / f"_partial_{ckpt_hash[:12]}"
    part_dir.mkdir(exist_ok=True)
    PART = 1600
    t0 = time.time()
    known = known_vectors(ckpt_hash, extra_dirs=extra_known_dirs)
    n_reused = n_encoded = 0
    for start in range(0, len(id_map), PART):
        part_file = part_dir / f"part_{start:06d}.npy"
        if part_file.exists():
            continue
        rows = id_map[start:start + PART]
        refs = [known.get(_key(m["path"])) for m in rows]
        vecs = [np.asarray(r[0][r[1]], dtype=np.float32) if r is not None else None for r in refs]
        todo = [j for j, v in enumerate(vecs) if v is None]
        if todo:
            model = get_model()
            for i in range(0, len(todo), batch):
                js = todo[i:i + batch]
                imgs = list(pool.map(lambda j: pre.load_image(ROOT / _key(rows[j]["path"])), js))
                with torch.no_grad():
                    pv = pre.preprocess_images(imgs, device=device, half_precision=(device == "cuda"))
                    e = model.encode_image(pv).float().cpu().numpy()
                for j, v in zip(js, e):
                    vecs[j] = v
                del imgs, pv
        n_reused += len(rows) - len(todo)
        n_encoded += len(todo)
        out = np.vstack(vecs).astype(np.float32)
        np.save(part_file, out)
        done = min(start + PART, len(id_map))
        print(f"[{name}] {done}/{len(id_map)} đã lưu phần {part_file.name}  ({time.time() - t0:.0f}s, "
              f"mã hóa {n_encoded}, dùng lại {n_reused})", flush=True)

    del known
    gc.collect()
    parts = sorted(part_dir.glob("part_*.npy"))
    E = np.vstack([np.load(p) for p in parts]).astype(np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    assert E.shape[0] == len(id_map)
    np.save(src / "image_embeddings.npy", E)
    idx = FaissHNSWIndex(dim=E.shape[1], M=32, ef_construction=200, ef_search=128)
    idx.add(E.copy())
    idx.save(src / "faiss_hnsw.bin")
    commit = _git_head()
    manifest = dict(old_manifest)
    manifest.update({
        "checkpoint_hash": ckpt_hash,
        "n_vectors": int(E.shape[0]),
        "commit_hash": commit,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "rebuilt_from": str(backup.relative_to(ROOT)).replace("\\", "/"),
        "previous_checkpoint_hash": old_manifest.get("checkpoint_hash"),
    })
    json.dump(manifest, open(src / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    shutil.rmtree(part_dir, ignore_errors=True)
    n_vec = E.shape[0]
    del E, idx
    gc.collect()
    print(f"[{name}] xong {n_vec} vector trong {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("galleries", nargs="+")
    ap.add_argument("--backup-tag", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--io-threads", type=int, default=8, help="số luồng đọc/giải mã ảnh")
    ap.add_argument("--low-mem", action="store_true", help="nạp checkpoint theo đường low-mem (~1.8 GB RAM)")
    ap.add_argument("--extra-known-dir", action="append", default=[],
                    help="thư mục gallery bổ sung mang cùng checkpoint_hash để tái sử dụng vector")
    args = ap.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    ckpt_hash = cfg["checkpoint"]["checkpoint_hash"]
    ckpt_path = str(ROOT / cfg["paths"]["checkpoint_file"])
    model_name = cfg["checkpoint"]["model_name"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pre = SigLIPPreprocessor(device=device)
    model_holder: list = []

    def get_model():
        if not model_holder:
            if args.low_mem:
                from src.eval.benchmarks.encoders import load_checkpoint_lowmem
                m = load_checkpoint_lowmem(ckpt_path, expected_hash=ckpt_hash, model_name=model_name,
                                           device=device, fp16=(device == "cuda"))
            else:
                m = load_siglip_model(ckpt_path, expected_hash=ckpt_hash,
                                      device=device, fp16=(device == "cuda"))
            model_holder.append(m)
        return model_holder[0]

    extra_dirs = [Path(d) for d in args.extra_known_dir]
    with ThreadPoolExecutor(args.io_threads) as pool:
        for name in args.galleries:
            rebuild(name, get_model, pre, device, ckpt_hash, args.backup_tag, args.batch, pool,
                    extra_known_dirs=extra_dirs)


if __name__ == "__main__":
    main()
