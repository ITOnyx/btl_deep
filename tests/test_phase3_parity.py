"""
Unit tests cho Pha 3:
- Hash Guard (Luật 6)
- Position Embedding Expansion
- Preprocessor Pipeline (Luật 4)
- Parity Check (Cosine >= 0.999)
"""
import os
import json
import pytest
import torch
import numpy as np
from PIL import Image

# Dọn dẹp biến môi trường TLS Windows nếu có
os.environ.pop("CURL_CA_BUNDLE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)

from src.model.siglip_model import (
    verify_checkpoint_hash,
    compute_file_sha256,
    expand_siglip_position_embeddings,
    HighlyEffectiveSigLIP,
    load_siglip_model
)
from src.preprocess.pipeline import SigLIPPreprocessor

import pathlib
import yaml
import transformers

from src.model.siglip_model import checkpoint_settings

# Checkpoint, hash và thông số tiền xử lý lấy từ config.yaml (Luật 4, 6) — không hard-code checkpoint cũ.
_ROOT = pathlib.Path(__file__).resolve().parents[1]
with open(_ROOT / "config.yaml", "r", encoding="utf-8") as _f:
    _CFG = yaml.safe_load(_f)
CHECKPOINT_PATH = str(_ROOT / _CFG["paths"]["checkpoint_file"])
EXPECTED_HASH = _CFG["checkpoint"]["checkpoint_hash"]
_SETTINGS = checkpoint_settings()
TEXT_LEN = _SETTINGS["max_text_length"]
IMAGE_SIZE = tuple(_CFG.get("preprocess", {}).get("image_resize", [224, 224]))
# Gallery dựng bằng đúng checkpoint hiện tại (manifest khớp hash) làm đối chứng parity
PARITY_GALLERY = _ROOT / "index" / "test_gallery"

_NEEDS_SIGLIP2 = "siglip2" in _SETTINGS["model_name"].lower()
requires_model_support = pytest.mark.skipif(
    _NEEDS_SIGLIP2 and not hasattr(transformers, "Siglip2Model"),
    reason=f"checkpoint SigLIP2 cần transformers >= 4.49 (đang có {transformers.__version__}); chạy bằng .venv_siglip2",
)
requires_checkpoint = pytest.mark.skipif(not os.path.exists(CHECKPOINT_PATH), reason="không có checkpoint trên máy")


@requires_checkpoint
def test_hash_guard_success():
    """Kiểm tra Hash Guard vượt qua khi cung cấp đúng SHA-256."""
    assert os.path.exists(CHECKPOINT_PATH), "Checkpoint không tồn tại"
    assert verify_checkpoint_hash(CHECKPOINT_PATH, EXPECTED_HASH) is True


@requires_checkpoint
def test_hash_guard_tamper_detection():
    """Kiểm tra Hash Guard phát hiện sai lệch hash và ném lỗi ValueError."""
    fake_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    with pytest.raises(ValueError, match="HASH GUARD VIOLATION"):
        verify_checkpoint_hash(CHECKPOINT_PATH, fake_hash)


def test_expand_siglip_position_embeddings():
    """Kiểm tra logic mở rộng ma trận vị trí từ độ dài ban đầu lên 128 tokens."""
    dummy_model = torch.nn.Module()
    dummy_model.siglip = torch.nn.Module()
    dummy_model.siglip.text_model = torch.nn.Module()
    dummy_model.siglip.text_model.embeddings = torch.nn.Module()
    
    # Giả lập ma trận ban đầu 16x1152
    dummy_model.siglip.text_model.embeddings.position_embedding = torch.nn.Embedding(16, 1152)
    dummy_model.siglip.config = type("Config", (), {"text_config": type("TextConfig", (), {})()})()
    
    expand_siglip_position_embeddings(dummy_model, target_max_length=128)
    
    pos_emb = dummy_model.siglip.text_model.embeddings.position_embedding
    assert pos_emb.weight.shape == (128, 1152)
    assert dummy_model.siglip.text_model.embeddings.position_ids.shape == (1, 128)
    assert dummy_model.siglip.config.text_config.max_position_embeddings == 128


@requires_model_support
def test_preprocessor_image_and_text_shapes():
    """Kiểm tra SigLIPPreprocessor tạo đúng tensor shape cho ảnh và văn bản."""
    preprocessor = SigLIPPreprocessor(device="cpu")
    
    # Test Text
    text_inp = preprocessor.preprocess_texts(["áo thun nam màu trắng cotton"], device="cpu")
    assert "input_ids" in text_inp
    assert text_inp["input_ids"].shape == (1, TEXT_LEN)
    if "attention_mask" in text_inp:
        assert text_inp["attention_mask"].shape == (1, TEXT_LEN)
    
    # Test Image
    dummy_pil = Image.new("RGB", (300, 400), color=(120, 150, 180))
    img_tensor = preprocessor.preprocess_images([dummy_pil], device="cpu", half_precision=False)
    assert img_tensor.shape == (1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1])


@requires_checkpoint
@requires_model_support
def test_parity_cosine_on_sample_images():
    """
    Kiểm tra Parity Check trên 5 ảnh mẫu:
    Cosine similarity so với embedding đối chứng phải >= 0.999 (Luật 4).
    """
    id_map_path = PARITY_GALLERY / "id_map.json"
    gt_embs_path = PARITY_GALLERY / "image_embeddings.npy"
    manifest_path = PARITY_GALLERY / "manifest.json"

    if not (id_map_path.exists() and gt_embs_path.exists() and manifest_path.exists()):
        pytest.skip("Thiếu gallery đối chứng để chạy parity test.")
    with open(manifest_path, "r", encoding="utf-8") as f:
        if json.load(f).get("checkpoint_hash", "").lower() != EXPECTED_HASH.lower():
            pytest.skip("Gallery đối chứng dựng bằng checkpoint khác (Hash Guard) — dựng lại index trước.")
        
    with open(id_map_path, "r", encoding="utf-8") as f:
        id_map = json.load(f)
        
    gt_embs = np.load(gt_embs_path, mmap_mode="r")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preprocessor = SigLIPPreprocessor(device=device)
    model = load_siglip_model(
        checkpoint_path=CHECKPOINT_PATH,
        expected_hash=EXPECTED_HASH,
        device=device,
        fp16=(device == "cuda")
    )
    
    n_test = 5
    sample_paths = [str(_ROOT / id_map[i]["path"]) for i in range(n_test)]
    pixel_values = preprocessor.preprocess_images(sample_paths, device=device, half_precision=(device == "cuda"))
    
    with torch.no_grad():
        new_embs = model.encode_image(pixel_values).float().cpu().numpy()
        
    new_norm = new_embs / np.linalg.norm(new_embs, axis=1, keepdims=True)
    gt_sample = np.array(gt_embs[:n_test], dtype=np.float32)
    gt_norm = gt_sample / np.linalg.norm(gt_sample, axis=1, keepdims=True)
    
    cosines = (new_norm * gt_norm).sum(axis=1)
    
    assert len(cosines) == n_test
    assert cosines.min() >= 0.999, f"Cosine similarity thấp hơn 0.999: min={cosines.min():.6f}"
