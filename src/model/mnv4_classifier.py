"""MobileNetV4 phụ trợ: phân loại ảnh tải lên (loại, giới tính, màu) và cổng chặn ảnh không phải thời trang.

Backbone đã tinh chỉnh ở đây cũng là bộ mã hóa ảnh cho lựa chọn Ảnh→Ảnh (src/serve/mnv4_retrieval.py).
Một đường code duy nhất cho train / đánh giá / suy luận: build_model, preprocess_image, MNV4Classifier.
Checkpoint: data/catalog/mnv4/best.pt (state_dict + danh sách nhãn).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

BACKBONE = "mobilenetv4_conv_medium.e500_r224_in1k"
IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEFAULT_CKPT = Path(__file__).resolve().parents[2] / "data" / "catalog" / "mnv4" / "best.pt"


class MNV4MultiHead(nn.Module):
    """Backbone MobileNetV4 + 4 đầu: is_fashion (1 logit), articleType, gender, baseColour."""

    def __init__(self, n_type: int, n_gender: int, n_colour: int, pretrained: bool = False):
        super().__init__()
        import timm

        self.backbone = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        d = getattr(self.backbone, "head_hidden_size", None) or self.backbone.num_features  # MNv4: 1280
        self.drop = nn.Dropout(0.2)
        self.h_fashion = nn.Linear(d, 1)
        self.h_type = nn.Linear(d, n_type)
        self.h_gender = nn.Linear(d, n_gender)
        self.h_colour = nn.Linear(d, n_colour)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f = self.drop(self.backbone(x))
        return {"fashion": self.h_fashion(f).squeeze(-1), "type": self.h_type(f),
                "gender": self.h_gender(f), "colour": self.h_colour(f)}


def preprocess_image(img: Image.Image) -> torch.Tensor:
    """RGB -> Resize((224,224), BILINEAR) -> chuẩn hoá ImageNet. Trả tensor (3,224,224)."""
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


class MNV4Classifier:
    """Bộ suy luận dùng trong app. predict(img) -> dict xác suất và nhãn top-1 của từng đầu."""

    def __init__(self, ckpt_path: Path = DEFAULT_CKPT, device: Optional[str] = None):
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.labels: Dict[str, List[str]] = ck["labels"]
        self.thresholds: Dict[str, float] = ck.get("thresholds", {})
        self.model = MNV4MultiHead(len(self.labels["type"]), len(self.labels["gender"]),
                                   len(self.labels["colour"]), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, img: Image.Image) -> Dict[str, Any]:
        x = preprocess_image(img).unsqueeze(0).to(self.device)
        out = self.model(x)
        res: Dict[str, Any] = {"p_fashion": float(torch.sigmoid(out["fashion"])[0])}
        for head in ("type", "gender", "colour"):
            p = torch.softmax(out[head].float(), dim=-1)[0]
            i = int(p.argmax())
            res[head] = self.labels[head][i]
            res[f"p_{head}"] = float(p[i])
        return res
