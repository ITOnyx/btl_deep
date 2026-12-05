"""
================================================================================
Pha 5.4 — Kịch bản ĐỀ XUẤT huấn luyện SigLIP2 trên Colab để giảm quên tổng quát
TRẠNG THÁI: ĐỀ XUẤT, CHƯA KIỂM CHỨNG — KHÔNG CHẠY TRÊN MÁY NÀY (LUẬT 1)
================================================================================

Dựa trên `D:\\Download\\Hoc_sau_ver4\\train.py` (giữ `batch_size=256`, ảnh 256×256 BILINEAR,
text chữ thường 64 token tokenizer Gemma, seed=42, caption tiếng Việt chính từ InternVL2-2B theo Luật 5).

Các thay đổi đề xuất và lý do trực tiếp từ số liệu Pha 4 & Pha 5 (TẤT CẢ LÀ ĐỀ XUẤT, CHƯA KIỂM CHỨNG):
  1. Giảm số khối mở khóa từ 8 -> 4 (121,92 M tham số = 10,74% thay vì 243,83 M = 21,47%) hoặc dùng LoRA r=16
     trên q,k,v,o (7,96 M = 0,70%):
     - Lý do (Pha 4 & 5.3): mở 8 khối trong 43 epoch làm Fashion200K EN R@10 giảm từ 0,5067 (B0) -> 0,2144 (B1)
       và FashionIQ EN R@10 giảm từ 0,1932 -> 0,1597. Hạ xuống 4 khối giảm 50% tham số học và giảm VRAM ước tính
       ở B=256 (bf16 + grad_ckpt) từ 10,73 GB xuống 8,21 GB.
  2. Rút ngắn lịch cosine từ 70 epoch (thực chạy 43, giữ epoch 33) xuống 15 epoch, warmup 400 bước, patience=4,
     hạ LR đỉnh từ 1e-4 -> 5e-5 và backbone_lr_mult 0,2 -> 0,1 (top backbone LR 5e-6):
     - Lý do (Pha 5.2): lịch sử huấn luyện thật cho thấy >=95% đỉnh Val R@10 (53,08% / 55,58%) đạt ngay ở epoch 8
       (19,4 M token nội dung) và >=95% đỉnh Val mAP (0,2551 / 0,2676) đạt ở epoch 9 (21,9 M token).
       Chạy tiếp đến epoch 33 (80,1 M token, gấp 3,7 lần) chỉ tăng thêm +0,0125 Val mAP trên tập val cùng nguồn
       trong khi train_loss giảm mạnh 2,16 -> 1,24.
  3. Trộn 25% mô tả ngắn tiếng Anh (tiêu đề/thuộc tính gốc) cùng 75% caption dày tiếng Việt của InternVL2-2B:
     - Lý do (Pha 4 & 5.1): caption train dài trung bình 22,1 token (detail 25,9 token), hoàn toàn tiếng Việt,
       trong khi truy vấn Fashion200K EN chỉ dài 7,1 token (VI v2 dài 9,6 token). Trộn caption ngắn EN giúp neo
       không gian đa ngôn ngữ và giảm lệch độ dài/miền.
  4. Đóng băng `cir_combiner` (9,84 M tham số) trong giai đoạn huấn luyện T2I:
     - Lý do (Pha 1 & Pha 4): `cir_combiner` không nhận gradient giám sát trong vòng lặp T2I (FashionIQ R@10 = 0,0020).
  5. Hỗ trợ nội suy không gian trọng số WiSE-FT sau huấn luyện (`theta = alpha * theta_ft + (1 - alpha) * theta_0`):
     - Lý do (Pha 4): B0 mạnh vượt trội ngoài miền (Fashion200K EN 0,5067, VI v2 0,3350), B1 mạnh trên thương hiệu Việt
       (dev bộ crawl đầu tiên model_only 0,9216). Chọn `alpha` CHỈ trên tập dev bộ crawl đầu tiên + tập con Fashion200K.
  6. Khử trùng tuyệt đối dữ liệu ngoài miền (nếu bật `--extra-crawl-jsonl` với `crawl_v4`):
     - TUYỆT ĐỐI loại trừ ảnh/sản phẩm của bộ crawl đầu tiên (cả dev lẫn test) và bộ crawl mới bằng chuẩn dự án
       SHA-1 chính xác + pHash 64-bit (`src.data.image_quality.compute_sha1_and_phash`, ngưỡng Hamming <= 4, thống nhất với crawl_v3/crawl_v4).

Lưu ý: Kịch bản này CHỈ viết để đề xuất cho lần huấn luyện Colab tiếp theo do người dùng tự chạy; KHÔNG chạy trên máy này.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup


# ==============================================================================
# 1. KHỬ TRÙNG SHA-1 + pHash <= 4 (CHUẨN DỰ ÁN) CHỐNG RÒ RỈ TẬP ĐÁNH GIÁ
# ==============================================================================

def compute_sha1_phash_pair(path: Path) -> tuple[str, Optional[int]]:
    """Dùng đúng `compute_sha1_and_phash` của dự án (imagehash.phash 64-bit); fallback SHA-1 + pHash DCT nếu chạy tách rời."""
    try:
        from src.data.image_quality import compute_sha1_and_phash
        s, ph_hex = compute_sha1_and_phash(str(path))
        return s, (int(ph_hex, 16) if ph_hex else None)
    except Exception:  # noqa: BLE001
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 16), b""):
                h.update(chunk)
        import imagehash
        with Image.open(path) as im:
            ph = int(str(imagehash.phash(im.convert("L"))), 16)
        return h.hexdigest(), ph


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def filter_extra_crawl_against_eval(
    candidate_records: list[dict],
    eval_image_paths: Iterable[Path],
    *,
    max_hamming: int = 4,
) -> tuple[list[dict], dict]:
    """
    Lọc bỏ mọi bản ghi (vd. từ crawl_v4) trùng SHA-1 hoặc có pHash 64-bit cách <= `max_hamming` (chuẩn dự án: 4)
    với bất kỳ ảnh nào trong bộ crawl đầu tiên (cả dev + test) và bộ crawl mới.
    """
    eval_sha1: set[str] = set()
    eval_hashes: list[int] = []
    for p in eval_image_paths:
        if not p.is_file():
            continue
        try:
            s, ph = compute_sha1_phash_pair(p)
        except Exception:  # noqa: BLE001
            continue
        eval_sha1.add(s)
        if ph is not None:
            eval_hashes.append(ph)

    kept: list[dict] = []
    dropped_sha1 = 0
    dropped_phash = 0
    dropped_missing = 0
    for rec in candidate_records:
        img_path = Path(rec["image_path"])
        if not img_path.is_file():
            dropped_missing += 1
            continue
        try:
            s, ph = compute_sha1_phash_pair(img_path)
        except Exception:  # noqa: BLE001
            dropped_missing += 1
            continue
        if s in eval_sha1:
            dropped_sha1 += 1
            continue
        if ph is not None and any(hamming64(ph, eh) <= max_hamming for eh in eval_hashes):
            dropped_phash += 1
            continue
        kept.append(rec)

    report = {
        "n_candidates": len(candidate_records),
        "n_eval_reference_images": len(eval_sha1),
        "phash_max_hamming": max_hamming,
        "dropped_sha1": dropped_sha1,
        "dropped_phash": dropped_phash,
        "dropped_missing_or_corrupt": dropped_missing,
        "n_kept": len(kept),
    }
    return kept, report


# ==============================================================================
# 2. TRỘN CAPTION ĐA NGÔN NGỮ (GIỮ INTERNVL2-2B LÀM NGUỒN CHÍNH — LUẬT 5)
# ==============================================================================

def sample_bilingual_caption(item: dict, rng: random.Random, *, en_mix_prob: float = 0.25) -> str:
    """
    75% (mặc định): caption tiếng Việt dày/ngắn từ InternVL2-2B (giữ vai trò chính theo Luật 5).
    25% (mặc định): tiêu đề / cụm thuộc tính ngắn tiếng Anh gốc để neo biểu diễn EN–VI.
    """
    title_en = (item.get("title_en") or item.get("original_title") or "").strip()
    captions = item.get("captions") or {}
    vi_cands = [
        captions.get(k, "").strip()
        for k in ("query", "detail", "attrs", "distinguishing")
        if isinstance(captions.get(k), str) and len(captions.get(k).strip()) >= 6
    ]
    title_vi = (item.get("title") or "").strip()
    if title_vi:
        vi_cands.append(title_vi)

    if title_en and rng.random() < en_mix_prob:
        return title_en[:256]
    if vi_cands:
        return rng.choice(vi_cands)[:256]
    return (title_en or title_vi)[:256]


# ==============================================================================
# 3. KIỂM SOÁT DUNG LƯỢNG: 4 KHỐI CUỐI HOẶC LoRA (ĐÓNG BĂNG CIR_COMBINER)
# ==============================================================================

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features)))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r)))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


def configure_trainable_params(
    siglip_model: nn.Module,
    *,
    unfreeze_last_blocks: int = 4,
    use_lora: bool = False,
    lora_rank: int = 16,
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj"),
    freeze_out_heads: bool = True,
) -> int:
    for p in siglip_model.parameters():
        p.requires_grad = False

    if use_lora:
        for tower in (siglip_model.vision_model, siglip_model.text_model):
            for layer in tower.encoder.layers:
                for attr in lora_targets:
                    if hasattr(layer.self_attn, attr):
                        lin = getattr(layer.self_attn, attr)
                        if isinstance(lin, nn.Linear):
                            setattr(layer.self_attn, attr, LoRALinear(lin, r=lora_rank, alpha=2.0 * lora_rank))
    else:
        for tower in (siglip_model.vision_model, siglip_model.text_model):
            for layer in tower.encoder.layers[-unfreeze_last_blocks:]:
                for p in layer.parameters():
                    p.requires_grad = True

    if not freeze_out_heads:
        for tower in (siglip_model.vision_model, siglip_model.text_model):
            for attr in ("head", "post_layernorm", "final_layer_norm"):
                mod = getattr(tower, attr, None)
                if isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad = True

    return sum(p.numel() for p in siglip_model.parameters() if p.requires_grad)


# ==============================================================================
# 4. NỘI SUY TRỌNG SỐ WiSE-FT SAU HUẤN LUYỆN (ĐỀ XUẤT, CHƯA KIỂM CHỨNG)
# ==============================================================================

@torch.no_grad()
def wise_ft_interpolate(
    base_state_dict: dict[str, torch.Tensor],
    finetuned_state_dict: dict[str, torch.Tensor],
    alpha: float = 0.5,
) -> dict[str, torch.Tensor]:
    """
    Trộn tuyến tính trọng số: theta_wise = alpha * theta_ft + (1 - alpha) * theta_0.
    Chỉ trộn các tensor có cùng tên và cùng shape (giữ nguyên các khóa phụ của checkpoint).
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha phải nằm trong [0, 1], nhận {alpha}")
    out: dict[str, torch.Tensor] = {}
    for k, v_ft in finetuned_state_dict.items():
        if k in base_state_dict and base_state_dict[k].shape == v_ft.shape and v_ft.is_floating_point():
            v0 = base_state_dict[k].to(dtype=v_ft.dtype, device=v_ft.device)
            out[k] = alpha * v_ft + (1.0 - alpha) * v0
        else:
            out[k] = v_ft.clone()
    return out


# ==============================================================================
# 5. CLI GIAO DIỆN ĐỀ XUẤT CHO COLAB (KHÔNG CHẠY TRÊN MÁY CỤC BỘ — LUẬT 1)
# ==============================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="ĐỀ XUẤT (chưa kiểm chứng) kịch bản Colab giảm quên tổng quát cho SigLIP2 (batch=256)."
    )
    ap.add_argument("--model", default="google/siglip2-so400m-patch16-256")
    ap.add_argument("--data", required=True, help="Thư mục merged_dataset trên SSD Colab")
    ap.add_argument("--ckpt-dir", required=True, help="Thư mục lưu checkpoint trên Google Drive")
    ap.add_argument("--run-name", default="siglip2_b256_antiforget_prop")
    ap.add_argument("--batch", type=int, default=256, help="Giữ cố định 256 theo chuẩn dự án")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1)
    ap.add_argument("--llrd", type=float, default=0.85)
    ap.add_argument("--unfreeze", type=int, default=4)
    ap.add_argument("--use-lora", action="store_true")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--en-mix-prob", type=float, default=0.25)
    ap.add_argument("--extra-crawl-jsonl", default="", help="Tùy chọn: chỉ crawl_v4 (cấm crawl_v2 & crawl_v3)")
    ap.add_argument("--eval-crawl-dirs", nargs="*", default=[], help="Thư mục ảnh crawl_v2 (dev+test) & crawl_v3 để khử trùng SHA-1 + pHash")
    ap.add_argument("--wise-ft-alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--confirm-colab-env", action="store_true",
                    help="Bắt buộc truyền cờ này trên Colab để tránh chạy nhầm trên máy cục bộ (Luật 1)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.confirm_colab_env:
        raise SystemExit(
            "Kịch bản này là ĐỀ XUẤT, CHƯA KIỂM CHỨNG cho Google Colab (Luật 1 cấm huấn luyện trên máy cục bộ). "
            "Chỉ chạy trên Colab với cờ --confirm-colab-env và cấu hình dữ liệu đã khử trùng."
        )
    if args.batch != 256:
        raise SystemExit("Cấu hình đề xuất giữ cố định --batch 256 theo quy ước báo cáo.")
    if args.extra_crawl_jsonl:
        low = args.extra_crawl_jsonl.lower()
        for forbidden in ("crawl_v2", "crawl_v3"):
            if forbidden in low:
                raise SystemExit(f"CẤM: dữ liệu huấn luyện không được chứa {forbidden}!")
        if not args.eval_crawl_dirs:
            raise SystemExit("Khi dùng --extra-crawl-jsonl, bắt buộc truyền --eval-crawl-dirs để chạy khử trùng SHA-1 + pHash.")

    print("[PROPOSAL] Cấu hình hợp lệ cho phiên Colab:", vars(args))
    print("[PROPOSAL] Bước kế tiếp trên Colab: ghép bộ lọc filter_extra_crawl_against_eval, "
          "sample_bilingual_caption, configure_trainable_params và vòng lặp Trainer từ train.py, "
          "sau đó chạy wise_ft_interpolate và chấm chọn alpha trên tập dev bộ crawl đầu tiên + tập con Fashion200K.")


if __name__ == "__main__":
    main()
