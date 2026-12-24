"""MobileNetV4 làm bộ mã hóa ảnh cho luồng Ảnh→Ảnh (lựa chọn để so sánh với SigLIP2 trong Chế độ kỹ thuật).

Dùng đúng cách đã chấm trong báo cáo (scripts/mnv4_i2i_compare.py): backbone đã tinh chỉnh trong
data/catalog/mnv4/best.pt, vector 1280 chiều chuẩn hóa L2, FAISS HNSW M=32, efConstruction=200, efSearch=128.
MobileNetV4 không có nhánh văn bản nên không dùng được cho Text→Ảnh và CIR.

Chỉ mục nằm riêng ở index/mnv4/<gallery>/ (dựng bằng scripts/build_mnv4_index.py), không đụng tới chỉ mục SigLIP2.
Vị trí trong chỉ mục trùng vị trí trong id_map.json của gallery; manifest khóa SHA-256 của checkpoint và id_map.
"""
from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Sequence, Union

import numpy as np
import torch
from PIL import Image

from src.index.faiss_index import FaissHNSWIndex
from src.model.mnv4_classifier import BACKBONE, DEFAULT_CKPT, preprocess_image

ROOT = Path(__file__).resolve().parents[2]
INDEX_ROOT = ROOT / "index" / "mnv4"
DIM = 1280


class MNV4IndexError(RuntimeError):
    """Thiếu chỉ mục MobileNetV4, hoặc chỉ mục lệch checkpoint / gallery."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class MNV4ImageEncoder:
    def __init__(self, device: str, ckpt_path: Path = DEFAULT_CKPT):
        import timm

        if not Path(ckpt_path).is_file():
            raise MNV4IndexError(f"Không tìm thấy checkpoint MobileNetV4 tại {ckpt_path}")
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        prefix = "backbone."
        self.model = timm.create_model(BACKBONE, pretrained=False, num_classes=0)
        self.model.load_state_dict({k[len(prefix):]: v for k, v in ck["state_dict"].items() if k.startswith(prefix)})
        self.device = device
        self.checkpoint_hash = sha256_file(ckpt_path)
        self.model.eval().to(device)

    @torch.inference_mode()
    def encode_tensor(self, x: torch.Tensor) -> np.ndarray:
        cuda = "cuda" in self.device
        with torch.autocast("cuda" if cuda else "cpu", dtype=torch.float16, enabled=cuda):
            f = self.model(x.to(self.device))
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        return self.encode_tensor(torch.stack([preprocess_image(im) for im in images]))


@functools.lru_cache(maxsize=2)
def get_encoder(device: str) -> MNV4ImageEncoder:
    """Một bản mô hình cho mỗi thiết bị; chạy thử một ảnh trống để truy vấn đầu tiên không bị tính thời gian khởi động."""
    enc = MNV4ImageEncoder(device)
    enc.encode_images([Image.new("RGB", (224, 224))])
    return enc


def index_dir(gallery: str) -> Path:
    return INDEX_ROOT / gallery


def has_index(gallery: str) -> bool:
    return all((index_dir(gallery) / f).is_file() for f in ("manifest.json", "faiss_hnsw.bin"))


def load_index(gallery_dir: Union[str, Path], checkpoint_hash: str, ef_search: int = 128) -> FaissHNSWIndex:
    """Nạp chỉ mục MobileNetV4 của gallery; từ chối nếu lệch checkpoint hoặc id_map đã đổi từ lúc dựng."""
    gallery_dir = Path(gallery_dir)
    if not has_index(gallery_dir.name):
        raise MNV4IndexError(f"Bộ sưu tập {gallery_dir.name} chưa có chỉ mục MobileNetV4. "
                             f"Chạy: scripts/build_mnv4_index.py {gallery_dir.name}")
    d = index_dir(gallery_dir.name)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if man.get("checkpoint_hash") != checkpoint_hash:
        raise MNV4IndexError(f"Chỉ mục MobileNetV4 của {gallery_dir.name} được dựng bằng checkpoint khác; cần dựng lại.")
    if man.get("id_map_sha256") != sha256_file(gallery_dir / "id_map.json"):
        raise MNV4IndexError(f"Bộ sưu tập {gallery_dir.name} đã thay đổi sau khi dựng chỉ mục MobileNetV4; cần dựng lại.")
    idx = FaissHNSWIndex.load(d / "faiss_hnsw.bin", ef_search=ef_search)
    if idx.ntotal != man["n_vectors"] or idx.index.d != DIM:
        raise MNV4IndexError(f"Chỉ mục MobileNetV4 của {gallery_dir.name} không khớp manifest; cần dựng lại.")
    return idx
