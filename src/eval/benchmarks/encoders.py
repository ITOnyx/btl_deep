"""
Bộ mã hóa cho 4 cấu hình benchmark (Pha 4.3), cùng một đường code tiền xử lý (Luật 4):

  B0  SigLIP2 gốc zero-shot  google/siglip2-so400m-patch16-256, text chữ thường, pad tới 64 (vị trí gốc)
  B1  SigLIP2 fine-tune       data/checkpoints_siglip2/best_model.pt (config.yaml)
  B2  SigLIP (vit-2) fine-tune data/checkpoints_siglip-vit-2/best_model.pt (config.yaml.bak_vit2)
  B3  SigLIP gốc zero-shot    google/siglip-so400m-patch14-224, pad tới số vị trí gốc (16)

Thông số tiền xử lý của B1/B2 đọc bằng checkpoint_settings(<config>); của B0/B3 đọc từ config gốc của
mô hình trên HF (max_position_embeddings) và theo checkpoint fine-tune từ cùng base (chữ thường cho SigLIP2).
Ảnh: SigLIPPreprocessor (image processor của base: SigLIP2 256 BILINEAR, SigLIP 224), fp16 trên GPU.
"""
from __future__ import annotations

import gc
import os
import pathlib
from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from src.model.siglip_model import (  # noqa: E402
    HighlyEffectiveSigLIP,
    UpgradedAttentionCIRCombiner,
    checkpoint_settings,
    expand_siglip_position_embeddings,
    load_siglip_model,
    verify_checkpoint_hash,
)
from src.preprocess.pipeline import SigLIPPreprocessor  # noqa: E402
from transformers import AutoModel  # noqa: E402


class _BenchSigLIP(HighlyEffectiveSigLIP):
    """Như HighlyEffectiveSigLIP (kế thừa nguyên encode_image/encode_text/compose_query), chỉ khác lúc khởi tạo:
    nạp mô hình gốc thẳng ở dtype yêu cầu (fp16) để giảm đỉnh RAM. Ép fp32 -> fp16 lúc nạp làm tròn giống hệt .half()."""

    def __init__(self, model_name: str, max_length: int, dtype: torch.dtype, projection_dim: int = 1024):
        torch.nn.Module.__init__(self)
        self.model_name = model_name
        self.max_text_len = max_length
        try:
            self.siglip = AutoModel.from_pretrained(model_name, dtype=dtype)          # transformers >= 4.56
        except TypeError:
            self.siglip = AutoModel.from_pretrained(model_name, torch_dtype=dtype)    # transformers 4.46
        if self.siglip.dtype != dtype:
            self.siglip = self.siglip.to(dtype)
        self.embed_dim = self.siglip.config.text_config.hidden_size if hasattr(self.siglip.config, "text_config") else 1152
        self.cir_combiner = UpgradedAttentionCIRCombiner(feature_dim=self.embed_dim, projection_dim=projection_dim).to(dtype)


def _torch_load_lowmem(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:  # noqa: BLE001  (tệp không hỗ trợ weights_only/mmap -> như cũ)
        return torch.load(path, map_location="cpu", weights_only=False)


def load_checkpoint_lowmem(checkpoint_path: str, expected_hash: Optional[str], model_name: str,
                           device: str = "cuda", fp16: bool = True) -> HighlyEffectiveSigLIP:
    """Tương đương load_siglip_model (src/model/siglip_model.py) — cùng Hash Guard, cùng số vị trí token lấy từ
    checkpoint, cùng expand_siglip_position_embeddings, cùng bỏ qua khóa position_ids, cùng ngữ nghĩa
    load_state_dict(strict=False) (param.copy_) — nhưng ít RAM:
      1) mô hình gốc tạo thẳng ở fp16 rồi đưa lên GPU trước;
      2) torch.load(mmap=True) và chép TỪNG tensor fp32 vào tham số fp16 trên GPU (param.copy_ ép kiểu, làm tròn
         round-to-nearest-even như .half()), nên mỗi lúc chỉ một tensor fp32 nằm trong RAM;
      3) xóa state_dict ngay (del + gc.collect()).
    (assign=True đã thử: buộc ép kiểu cả mô hình trên CPU sau đó, đỉnh RAM không giảm — xem 04_danh_gia.md.)"""
    if expected_hash:
        verify_checkpoint_hash(checkpoint_path, expected_hash)
    dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
    sd = _torch_load_lowmem(checkpoint_path)
    pos_key = "siglip.text_model.embeddings.position_embedding.weight"
    n_pos = int(sd[pos_key].shape[0]) if pos_key in sd else 128
    n_tensors = len(sd)
    model = _BenchSigLIP(model_name, max_length=n_pos, dtype=dtype)
    expand_siglip_position_embeddings(model, target_max_length=n_pos)
    model = model.to(device)
    gc.collect()
    own = model.state_dict(keep_vars=True)
    missing = [k for k in own if k not in sd and not k.endswith("position_ids")]
    unexpected = [k for k in sd if k not in own and not k.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(f"Lỗi nạp weights: missing={missing[:5]} ({len(missing)}), unexpected={unexpected[:5]} ({len(unexpected)})")
    with torch.no_grad():
        for k in list(sd.keys()):
            if k not in own:
                continue
            src = sd[k]
            dst = own[k]
            if tuple(src.shape) != tuple(dst.shape):
                raise RuntimeError(f"Lệch shape {k}: checkpoint {tuple(src.shape)} vs mô hình {tuple(dst.shape)}")
            dst.copy_(src)
            del src
    del sd, own
    gc.collect()
    model.eval()
    model._n_checkpoint_tensors = n_tensors
    if device == "cuda":
        torch.cuda.empty_cache()
    return model


ROOT = pathlib.Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class EncoderSpec:
    code: str
    label: str
    model_name: str
    config: Optional[str]          # config.yaml dùng cho checkpoint_settings (None = base zero-shot)
    checkpoint: Optional[str]
    checkpoint_hash: Optional[str]
    lowercase: bool


SPECS = {
    "B0": EncoderSpec("B0", "SigLIP2 gốc (zero-shot)", "google/siglip2-so400m-patch16-256", None, None, None, True),
    "B1": EncoderSpec("B1", "SigLIP2 fine-tune", "google/siglip2-so400m-patch16-256", "config.yaml",
                      "data/checkpoints_siglip2/best_model.pt",
                      "2a67b15f4f0d8288de652247dbc5da731ef27a33e4d7c859fa584a772183bb5a", True),
    "B2": EncoderSpec("B2", "SigLIP (vit-2) fine-tune", "google/siglip-so400m-patch14-224", "config.yaml.bak_vit2",
                      "data/checkpoints_siglip-vit-2/best_model.pt",
                      "5ceac0189763ea383f4abbb7d47aacdb4232dc61941b9e91f16439039cd22111", False),
    "B3": EncoderSpec("B3", "SigLIP gốc (zero-shot)", "google/siglip-so400m-patch14-224", None, None, None, False),
    "B4": EncoderSpec("B4", "SigLIP2 fine-tune (10 epoch)", "google/siglip2-so400m-patch16-256", "config.yaml",
                      "data/checkpoints_siglip2_10ep/best_model.pt",
                      "4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e", True),
}


class BenchEncoder:
    def __init__(self, code: str, device: str = "cuda", verify_hash: bool = True, low_mem: bool = True):
        """low_mem=True (mặc định từ 04/12/2026): đường nạp ít RAM load_checkpoint_lowmem / _BenchSigLIP.
        low_mem=False: đường nạp cũ (load_siglip_model, HighlyEffectiveSigLIP fp32 rồi .half()), giữ để so."""
        self.spec = SPECS[code]
        self.low_mem = low_mem
        self.device = device
        sp = self.spec
        if sp.config:
            st = checkpoint_settings(ROOT / sp.config)
            assert st["model_name"] == sp.model_name, (st, sp)
            self.max_length = st["max_text_length"]
            self.lowercase = st["text_lowercase"]
            loader = load_checkpoint_lowmem if low_mem else load_siglip_model
            self.model = loader(
                checkpoint_path=str(ROOT / sp.checkpoint),
                expected_hash=sp.checkpoint_hash if verify_hash else None,
                device=device, fp16=(device == "cuda"), model_name=sp.model_name)
        else:
            torch.manual_seed(42)  # cir_combiner khởi tạo ngẫu nhiên, không dùng; seed để tái lập
            if low_mem:
                m = _BenchSigLIP(sp.model_name, max_length=64,
                                 dtype=torch.float16 if device == "cuda" else torch.float32)
            else:
                m = HighlyEffectiveSigLIP(model_name=sp.model_name, max_length=64)
            self.max_length = int(m.siglip.config.text_config.max_position_embeddings)
            m.max_text_len = self.max_length
            self.lowercase = sp.lowercase
            if device == "cuda":
                m = m.half()
            self.model = m.to(device).eval()
        self.pre = SigLIPPreprocessor(model_name=sp.model_name, max_length=self.max_length,
                                      device=device, lowercase=self.lowercase)
        self.image_size = self.pre.image_processor.size

    @torch.no_grad()
    def encode_images(self, paths: List, batch_size: int = 16, progress: bool = False) -> np.ndarray:
        out = []
        for i in range(0, len(paths), batch_size):
            pv = self.pre.preprocess_images(paths[i:i + batch_size], device=self.device,
                                            half_precision=(self.device == "cuda"))
            out.append(self.model.encode_image(pv).float().cpu().numpy())
            if progress and (i // batch_size) % 200 == 0:
                print(f"    ảnh {i + len(pv)}/{len(paths)}", flush=True)
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 1152), np.float32)

    @torch.no_grad()
    def encode_texts(self, texts: List[str], batch_size: int = 64, input_ids_fn=None) -> np.ndarray:
        """input_ids_fn (tùy chọn): hàm(texts) -> input_ids, để thí nghiệm cắt nội dung ở Pha 5."""
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            ids = input_ids_fn(chunk) if input_ids_fn else self.pre.preprocess_texts(chunk, device=self.device)["input_ids"]
            out.append(self.model.encode_text(ids.to(self.device)).float().cpu().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 1152), np.float32)

    def info(self) -> dict:
        return {"code": self.spec.code, "label": self.spec.label, "model_name": self.spec.model_name,
                "checkpoint": self.spec.checkpoint, "checkpoint_hash": self.spec.checkpoint_hash,
                "config": self.spec.config, "max_text_length": self.max_length,
                "text_lowercase": self.lowercase, "image_size": dict(self.image_size),
                "loader": "low_mem (mmap, fp16 trên GPU, chép từng tensor)" if self.low_mem else "load_siglip_model (cũ)",
                "precision": "fp16" if self.device == "cuda" else "fp32"}

    def close(self) -> None:
        del self.model
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
