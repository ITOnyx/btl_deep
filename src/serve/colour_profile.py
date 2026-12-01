"""Hồ sơ màu trên ảnh (visual colour profile) cho điểm màu của cfg_v5_12 / cir_v1_08.

Nhãn màu catalog có nhiễu theo cả hai chiều (giày "Black Yellow" gắn nhãn Yellow, giày vàng chanh gắn nhãn Black;
trên 300 ảnh crawl duyệt tay, nhãn màu chỉ đúng 69,1%). Mô-đun này đo tỷ lệ điểm ảnh của phần sản phẩm thuộc
từng họ màu để bổ sung bằng chứng thị giác cho điểm màu, KHÔNG thay nhãn.

- Phần sản phẩm: điểm ảnh khác màu nền (trung vị viền ảnh) hơn FG_DIST theo khoảng cách RGB.
- Mỗi điểm ảnh được xếp vào một trong FAMILIES theo luật HSV đơn giản.
- profile[i, f] = tỷ lệ điểm ảnh phần sản phẩm thuộc họ f (tổng = 1).
- LABEL_FAMILY: nhãn baseColour của catalog -> họ màu (None = không có bằng chứng thị giác, vd. Multi).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
from PIL import Image

FAMILIES = ("black", "white", "grey", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "beige")
FAM_IDX = {f: i for i, f in enumerate(FAMILIES)}
THUMB = 160
FG_DIST = 25.0  # 40 bỏ sót đồ trắng trên phông sáng (ảnh trắng đúng 61% -> 82% với 25; DEV 245 ảnh duyệt tay)
# Bằng chứng thị giác: min(1, tỷ lệ điểm ảnh của họ màu / VISUAL_TAU). Trên 245 ảnh crawl có màu duyệt tay (DEV),
# kết hợp nhãn + ảnh cho AUC ~0,96 khi phân biệt đúng/sai màu, so với 0,858 nếu chỉ dùng nhãn.
VISUAL_TAU = 0.3
# Điểm màu = thưởng màu × (khớp nhãn + VISUAL_BONUS × bằng chứng ảnh): CỘNG THÊM, không chia lại phần của nhãn.
# Lý do (DEV crawl_v2): chia theo tỷ lệ 0,5/0,5 hay 0,7/0,3 làm hẹp khoảng cách khớp nhãn / không khớp, khiến
# sản phẩm màu cũ (cosine cao với ảnh tham chiếu) chen lên ở CIR: mAP@10 cir 0,913 -> 0,641 / 0,763.
VISUAL_BONUS = 0.4

LABEL_FAMILY: Dict[str, Optional[str]] = {
    "Black": "black", "Charcoal": "black",
    "White": "white", "Off White": "white",
    "Grey": "grey", "Grey Melange": "grey", "Silver": "grey", "Steel": "grey", "Metallic": "grey",
    "Red": "red", "Maroon": "red", "Burgundy": "red", "Rust": "orange",
    "Orange": "orange", "Peach": "orange", "Coral": "orange",
    "Yellow": "yellow", "Gold": "yellow", "Mustard": "yellow",
    "Green": "green", "Olive": "green", "Lime Green": "green", "Sea Green": "green", "Fluorescent Green": "green",
    "Teal": "blue", "Blue": "blue", "Navy Blue": "blue", "Turquoise Blue": "blue",
    "Purple": "purple", "Lavender": "purple", "Mauve": "purple", "Magenta": "pink",
    "Pink": "pink", "Rose": "pink",
    "Brown": "brown", "Coffee Brown": "brown", "Mushroom Brown": "brown", "Tan": "brown", "Copper": "brown",
    "Bronze": "brown", "Taupe": "brown",
    "Beige": "beige", "Cream": "beige", "Khaki": "beige", "Nude": "beige", "Skin": "beige",
    "Multi": None,
}


def label_family(label: Optional[str]) -> Optional[str]:
    if not label:
        return None
    return LABEL_FAMILY.get(str(label).strip())


def _classify(hsv: np.ndarray) -> np.ndarray:
    """hsv: (..., 3) với h theo độ [0,360), s, v trong [0,1] -> chỉ số họ màu."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    fam = np.full(h.shape, FAM_IDX["grey"], dtype=np.int8)
    chrom = s >= 0.18
    # vô sắc
    fam[(~chrom) & (v >= 0.80)] = FAM_IDX["white"]
    fam[(~chrom) & (v < 0.80)] = FAM_IDX["grey"]
    # có sắc theo dải màu
    red = (h < 15) | (h >= 345)
    orange = (h >= 15) & (h < 40)
    yellow = (h >= 40) & (h < 70)
    green = (h >= 70) & (h < 170)
    blue = (h >= 170) & (h < 255)
    purple = (h >= 255) & (h < 290)
    pink = (h >= 290) & (h < 345)
    for m, f in ((red, "red"), (orange, "orange"), (yellow, "yellow"), (green, "green"), (blue, "blue"),
                 (purple, "purple"), (pink, "pink")):
        fam[chrom & m] = FAM_IDX[f]
    # đỏ nhạt -> hồng; cam/đỏ/vàng tối -> nâu; cam/vàng nhạt ít bão hòa -> be
    fam[chrom & red & (s < 0.55) & (v > 0.70)] = FAM_IDX["pink"]
    fam[chrom & (red | orange | yellow) & (v < 0.55) & (s > 0.30)] = FAM_IDX["brown"]
    fam[chrom & (orange | yellow) & (s < 0.40) & (v >= 0.65)] = FAM_IDX["beige"]
    # rất tối -> đen (đặt sau cùng)
    fam[v < 0.22] = FAM_IDX["black"]
    return fam


# Vùng đo theo nhóm sản phẩm (y0, y1, x0, x1 theo tỷ lệ ảnh): ảnh quần áo thường có người mẫu, đo cả ảnh thì
# tóc, quần, giày của người mẫu lẫn vào (áo sơ mi trắng mặc với quần đen có 33-42% điểm ảnh "đen").
REGION_BY_GROUP = {
    "Áo": (0.18, 0.62, 0.15, 0.85),
    "Quần & Chân váy": (0.40, 0.90, 0.20, 0.80),
    "Đầm & Trang phục truyền thống": (0.15, 0.85, 0.15, 0.85),
    "Đồ lót & Đồ mặc nhà": (0.15, 0.85, 0.15, 0.85),
    "Bộ trang phục": (0.15, 0.85, 0.15, 0.85),
}


def region_for(meta: dict) -> Optional[tuple]:
    """Vùng đo cho một sản phẩm theo nhóm taxonomy; None = cả ảnh (giày, túi, phụ kiện thường chụp riêng sản phẩm)."""
    from src.serve.taxonomy import get_taxonomy
    return REGION_BY_GROUP.get(get_taxonomy(meta)[1])


def compute_profile(image: Union[str, Path, Image.Image], region: Optional[tuple] = None) -> np.ndarray:
    """Tỷ lệ điểm ảnh phần sản phẩm theo từng họ màu, shape (len(FAMILIES),), tổng = 1 (toàn 0 nếu không tách được).
    region: (y0, y1, x0, x1) theo tỷ lệ — chỉ đếm điểm ảnh trong vùng này (nền vẫn ước lượng từ viền cả ảnh)."""
    im = image if isinstance(image, Image.Image) else Image.open(image)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    im.thumbnail((THUMB, THUMB))
    rgb = np.asarray(im, dtype=np.float32)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    fg = np.linalg.norm(rgb - bg, axis=-1) > FG_DIST
    if region is not None:
        h, w = fg.shape
        y0, y1, x0, x1 = region
        box = np.zeros_like(fg)
        box[int(y0 * h):int(np.ceil(y1 * h)), int(x0 * w):int(np.ceil(x1 * w))] = True
        fg = fg & box
    out = np.zeros(len(FAMILIES), dtype=np.float32)
    if fg.sum() < 50:
        return out
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32)
    hsv = np.stack([hsv[..., 0] * 360.0 / 255.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0], axis=-1)
    fam = _classify(hsv[fg])
    cnt = np.bincount(fam.astype(np.int64), minlength=len(FAMILIES)).astype(np.float32)
    return cnt / cnt.sum()


def visual_colour_evidence(profile_row: np.ndarray, colour_label: Optional[str], tau: float) -> Optional[float]:
    """Bằng chứng thị giác trong [0,1] cho màu `colour_label`: min(1, tỷ lệ họ màu / tau).
    None nếu nhãn không ánh xạ được họ màu hoặc ảnh không tách được phần sản phẩm."""
    fam = label_family(colour_label)
    if fam is None or profile_row is None or float(profile_row.sum()) <= 0:
        return None
    return float(min(1.0, profile_row[FAM_IDX[fam]] / tau))
