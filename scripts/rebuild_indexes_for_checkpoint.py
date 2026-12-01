"""
Dựng lại các chỉ mục ảnh bằng checkpoint khai báo trong config.yaml (paths.checkpoint_file + checkpoint.checkpoint_hash).

- Giữ nguyên id_map.json (cùng sản phẩm, cùng thứ tự), chỉ mã hóa lại ảnh và dựng lại HNSW.
- Bản cũ được sao lưu sang index/_backup_<tag>/<gallery>/ trước khi ghi (không ghi đè nếu bản sao lưu đã tồn tại).
- Dùng đúng đường tiền xử lý của app (SigLIPPreprocessor) và kiểm tra SHA-256 checkpoint khi nạp.

Chạy: python scripts/rebuild_indexes_for_checkpoint.py --backup-tag vit1 test_gallery crawl_v2_gallery reference_gallery
"""
from __future__ import annotations

import argparse
import json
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


def rebuild(name: str, model, pre, device: str, ckpt_hash: str, backup_tag: str, batch: int) -> None:
    src = ROOT / "index" / name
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
    for start in range(0, len(id_map), PART):
        part_file = part_dir / f"part_{start:06d}.npy"
        if part_file.exists():
            continue
        embs = []
        for i in range(start, min(start + PART, len(id_map)), batch):
            chunk = id_map[i:min(i + batch, start + PART)]
            imgs = [pre.load_image(ROOT / m["path"].replace("\\", "/")) for m in chunk]
            with torch.no_grad():
                pv = pre.preprocess_images(imgs, device=device, half_precision=(device == "cuda"))
                embs.append(model.encode_image(pv).float().cpu().numpy())
            del imgs, pv
        np.save(part_file, np.vstack(embs).astype(np.float32))
        done = min(start + PART, len(id_map))
        print(f"[{name}] {done}/{len(id_map)} đã lưu phần {part_file.name}  ({time.time() - t0:.0f}s)", flush=True)

    parts = sorted(part_dir.glob("part_*.npy"))
    E = np.vstack([np.load(p) for p in parts]).astype(np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    assert E.shape[0] == len(id_map)
    np.save(src / "image_embeddings.npy", E)
    idx = FaissHNSWIndex(dim=E.shape[1], M=32, ef_construction=200, ef_search=128)
    idx.add(E.copy())
    idx.save(src / "faiss_hnsw.bin")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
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
    print(f"[{name}] xong {E.shape[0]} vector trong {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("galleries", nargs="+")
    ap.add_argument("--backup-tag", required=True)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    ckpt_hash = cfg["checkpoint"]["checkpoint_hash"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pre = SigLIPPreprocessor(device=device)
    model = load_siglip_model(str(ROOT / cfg["paths"]["checkpoint_file"]), expected_hash=ckpt_hash,
                              device=device, fp16=(device == "cuda"))
    for name in args.galleries:
        rebuild(name, model, pre, device, ckpt_hash, args.backup_tag, args.batch)


if __name__ == "__main__":
    main()
