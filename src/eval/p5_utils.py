"""
Pha 5 — Tiện ích dùng chung cho thống kê độ dài token, cắt nội dung giữ nguyên đệm (pad),
và đếm tham số / ước tính VRAM cho SigLIP2 và SigLIP.
"""
from __future__ import annotations

import math
import random
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch


def _ok_attr(v: Any) -> bool:
    if v is None or isinstance(v, (dict, list)):
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    return str(v).strip().lower() not in ("", "nan", "none", "na")


def build_train_text_exact(item: dict, rng: random.Random, is_train: bool = True) -> str:
    """Tái lập chính xác hàm `_build_rich_text` trong `D:\\Download\\Hoc_sau_ver4\\train.py` (không augment đồng nghĩa
    để đo phân bố độ dài gốc ổn định, có seed cố định)."""
    title = (item.get("title") or "").strip()
    captions = item.get("captions") or {}
    category = (item.get("category") or "").strip()
    attrs = item.get("attributes") or {}
    attr_str = ", ".join(
        str(v)
        for k, v in attrs.items()
        if _ok_attr(v) and k in ("color", "pattern", "material", "style", "article_type")
    )
    if not is_train:
        eval_base = (captions.get("query") if isinstance(captions, dict) else None) or title
        parts = [f"[{category}]"] if category else []
        parts.append(eval_base)
        if attr_str and attr_str.lower() not in eval_base.lower():
            parts.append(f"({attr_str})")
        return " ".join(parts)[:256]

    candidates: list[str] = []
    if title:
        candidates.append(title)
        if category:
            candidates.append(f"[{category}] {title}")
        if attr_str and attr_str.lower() not in title.lower():
            candidates.append(f"{title} ({attr_str})")
    if isinstance(captions, dict):
        for key in ("query", "detail", "attrs", "distinguishing", "name"):
            val = captions.get(key)
            if isinstance(val, str) and len(val.strip()) >= 6:
                candidates.append(val.strip())
                if category and key in ("query", "detail"):
                    candidates.append(f"[{category}] {val.strip()}")
    chosen = rng.choice(candidates) if candidates else title
    return chosen[:256]


def summarize_token_lengths(
    lengths: Sequence[int],
    cutoffs: Sequence[int] = (16, 32, 48, 64),
) -> dict[str, Any]:
    """Thống kê p50/p90/p95/p99, trung bình, max và tỉ lệ bị cắt (> cutoff) ở từng ngưỡng."""
    arr = np.asarray(lengths, dtype=np.int64)
    if arr.size == 0:
        return {"n": 0}
    out: dict[str, Any] = {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std()), 2),
        "min": int(arr.min()),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": int(arr.max()),
        "truncated_rate_gt": {
            str(c): round(float((arr > c).mean()), 4) for c in cutoffs
        },
        "truncated_count_gt": {
            str(c): int((arr > c).sum()) for c in cutoffs
        },
    }
    return out


def measure_untruncated_lengths(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    lowercase: bool = False,
    batch_size: int = 2048,
) -> list[int]:
    """Đo độ dài token thật (có special tokens, KHÔNG cắt, KHÔNG đệm) bằng đúng tokenizer."""
    out: list[int] = []
    for i in range(0, len(texts), batch_size):
        chunk = [t.strip().lower() if lowercase else t.strip() for t in texts[i : i + batch_size]]
        enc = tokenizer(chunk, padding=False, truncation=False, add_special_tokens=True)
        out.extend(len(ids) for ids in enc["input_ids"])
    return out


def truncate_content_keep_pad(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    content_n: int,
    pad_length: int,
    lowercase: bool = False,
) -> torch.Tensor:
    """
    Cắt nội dung văn bản còn tối đa `content_n` token (kèm special/EOS đúng chuẩn tokenizer),
    sau đó đệm phải (right-pad) bằng `tokenizer.pad_token_id` tới ĐÚNG `pad_length` lúc huấn luyện
    (64 cho SigLIP2, 128 cho SigLIP).

    Bất biến bắt buộc: khi `content_n == pad_length`, kết quả trùng khít từng phần tử với
    `tokenizer(cleaned, padding="max_length", truncation=True, max_length=pad_length)`.
    """
    if content_n <= 0 or content_n > pad_length:
        raise ValueError(f"content_n phải nằm trong [1, {pad_length}], nhận {content_n}")
    cleaned = [t.strip().lower() if lowercase else t.strip() for t in texts]
    ids_n = tokenizer(
        cleaned,
        padding="max_length",
        truncation=True,
        max_length=content_n,
        return_tensors="pt",
    )["input_ids"]
    if content_n == pad_length:
        return ids_n
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    pad_cols = torch.full(
        (ids_n.shape[0], pad_length - content_n),
        fill_value=int(pad_id),
        dtype=ids_n.dtype,
    )
    return torch.cat([ids_n, pad_cols], dim=1)


# ------------------------------------------------------------------ 5.3 Đếm tham số & VRAM

def count_siglip_parameter_variants(
    siglip_model: torch.nn.Module,
    *,
    cir_combiner_params: int = 9_844_097,
    block_counts: Sequence[int] = (2, 4, 8, 12, 16),
    lora_ranks: Sequence[int] = (4, 8, 16, 32),
) -> dict[str, Any]:
    """
    Đếm chính xác tham số trainable và % cho SigLIP2 / SigLIP theo mọi phương án Pha 5.3.
    `siglip_model` là đối tượng `AutoModel` (chứa `vision_model`, `text_model`).
    """
    named = list(siglip_model.named_parameters())
    total_backbone = sum(p.numel() for _, p in named)
    vision_total = sum(p.numel() for n, p in named if n.startswith("vision_model."))
    text_total = sum(p.numel() for n, p in named if n.startswith("text_model."))

    n_vis_layers = len(siglip_model.vision_model.encoder.layers)
    n_txt_layers = len(siglip_model.text_model.encoder.layers)

    def _entry(trainable_backbone: int, label: str, extra_note: str = "") -> dict[str, Any]:
        tot_with_cir = total_backbone + cir_combiner_params
        tr_with_cir = trainable_backbone + cir_combiner_params
        return {
            "label": label,
            "trainable_no_cir": int(trainable_backbone),
            "pct_no_cir": round(100.0 * trainable_backbone / total_backbone, 2),
            "trainable_with_cir": int(tr_with_cir),
            "pct_with_cir": round(100.0 * tr_with_cir / tot_with_cir, 2),
            "note": extra_note,
        }

    # Lớp đầu ra (head + post_layernorm / final_layer_norm)
    out_head_params = 0
    for tower_prefix, tower in (("vision_model", siglip_model.vision_model), ("text_model", siglip_model.text_model)):
        for attr in ("head", "post_layernorm", "final_layer_norm"):
            mod = getattr(tower, attr, None)
            if isinstance(mod, torch.nn.Module):
                out_head_params += sum(p.numel() for p in mod.parameters())

    variants: dict[str, Any] = {
        "full_backbone": _entry(total_backbone, "Toàn bộ backbone (vision + text + logit_scale/bias)"),
        "vision_only": _entry(vision_total, "Chỉ nhánh ảnh (toàn bộ vision_model)"),
        "text_only": _entry(text_total, "Chỉ nhánh chữ (toàn bộ text_model)"),
        "out_heads_only": _entry(out_head_params, "Chỉ lớp đầu ra (vision head/post_layernorm + text head/final_layer_norm)"),
    }

    for nb in block_counts:
        v_p = sum(p.numel() for layer in siglip_model.vision_model.encoder.layers[-nb:] for p in layer.parameters())
        t_p = sum(p.numel() for layer in siglip_model.text_model.encoder.layers[-nb:] for p in layer.parameters())
        variants[f"last_{nb}_blocks"] = _entry(
            v_p + t_p,
            f"{nb} khối Transformer cuối mỗi nhánh (không mở lớp đầu ra)",
            extra_note=f"vision {v_p:,} + text {t_p:,}",
        )
        variants[f"last_{nb}_blocks_plus_heads"] = _entry(
            v_p + t_p + out_head_params,
            f"{nb} khối cuối mỗi nhánh + lớp đầu ra",
        )

    # LoRA trên tất cả lớp Linear của toàn bộ encoder (27 khối vision + 27 khối text)
    # Mỗi tầng Linear(in_f, out_f) có LoRA params = r * (in_f + out_f)
    linear_groups = {
        "qv": ("q_proj", "v_proj"),
        "qkvo": ("q_proj", "k_proj", "v_proj", "out_proj"),
        "qkvo_mlp": ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"),
    }
    for gname, suffixes in linear_groups.items():
        # Tính tổng (in_features + out_features) cho tất cả Linear khớp trong encoder
        sum_io = 0
        n_mod = 0
        for name, mod in siglip_model.named_modules():
            if isinstance(mod, torch.nn.Linear) and ".encoder.layers." in name:
                leaf = name.rsplit(".", 1)[-1]
                if leaf in suffixes:
                    sum_io += mod.in_features + mod.out_features
                    n_mod += 1
        for r in lora_ranks:
            lora_p = r * sum_io
            variants[f"lora_{gname}_r{r}"] = _entry(
                lora_p,
                f"LoRA r={r} trên {gname} ({n_mod} lớp Linear, toàn bộ encoder)",
                extra_note=f"sum(in+out)={sum_io:,}",
            )

    return {
        "total_backbone_params": int(total_backbone),
        "vision_params": int(vision_total),
        "text_params": int(text_total),
        "cir_combiner_params": int(cir_combiner_params),
        "total_with_cir_params": int(total_backbone + cir_combiner_params),
        "n_vision_layers": int(n_vis_layers),
        "n_text_layers": int(n_txt_layers),
        "variants": variants,
    }


def estimate_training_vram_gb(
    total_params: int,
    trainable_params: int,
    *,
    batch_size: int = 256,
    precision: str = "bf16",
    grad_ckpt: bool = True,
    n_trainable_vis_blocks: int = 8,
    n_trainable_txt_blocks: int = 8,
    vis_seq_len: int = 256,
    txt_seq_len: int = 64,
    hidden_dim: int = 1152,
    mlp_dim: int = 4304,
) -> dict[str, float]:
    """
    Ước tính VRAM huấn luyện (GB) theo công thức giải tích:
      - Trọng số (weights):
          * fp32: 4 * P_total
          * fp16/bf16 mixed precision (PyTorch AMP): 2 * P_frozen + 6 * P_trainable (4B master fp32 + 2B bản fp16/bf16)
            (hoặc với model.half() chỉ giữ 2B frozen + 4B master trainable = 2*P_total + 4*P_trainable)
      - Gradient: 4 * P_trainable (fp32) hoặc 2 * P_trainable (bf16/fp16) — dùng mức chuẩn AMP fp32 grad = 4 * P_trainable
      - Trạng thái AdamW (m, v ở fp32): 8 * P_trainable
      - Activation (xấp xỉ khối Transformer, hệ số ~6*B*L*H + 2*B*L*M cho một khối không checkpointing;
        bật gradient checkpointing chỉ giữ đầu vào mỗi khối ~B*L*H + 1 khối đang tính lại).
    """
    G = float(2**30)
    b_act = 4 if precision == "fp32" else 2
    if precision == "fp32":
        weights_bytes = 4 * total_params
        grad_bytes = 4 * trainable_params
        opt_bytes = 8 * trainable_params
    else:
        # AMP mixed precision (train.py giữ backbone fp32 khi không ép .half(), hoặc cast lúc forward):
        # công thức chuẩn AMP: master weights fp32 cho trainable (4B) + trọng số fp16/bf16 (2B toàn mô hình)
        weights_bytes = 2 * total_params + 4 * trainable_params
        grad_bytes = 4 * trainable_params
        opt_bytes = 8 * trainable_params

    # Activation mỗi khối Transformer: Q/K/V/O + residual + LayerNorm + MLP(4304) ~ (10*H + 2*M) * B * L * b_act
    per_vis_block = (10 * hidden_dim + 2 * mlp_dim) * batch_size * vis_seq_len * b_act
    per_txt_block = (10 * hidden_dim + 2 * mlp_dim) * batch_size * txt_seq_len * b_act
    if grad_ckpt:
        # Lưu ranh giới mỗi khối mở khóa (1 * B * L * H) + 1 khối đang recompute
        act_vis = (n_trainable_vis_blocks * batch_size * vis_seq_len * hidden_dim * b_act) + (per_vis_block if n_trainable_vis_blocks > 0 else 0)
        act_txt = (n_trainable_txt_blocks * batch_size * txt_seq_len * hidden_dim * b_act) + (per_txt_block if n_trainable_txt_blocks > 0 else 0)
    else:
        act_vis = n_trainable_vis_blocks * per_vis_block
        act_txt = n_trainable_txt_blocks * per_txt_block

    # Thêm overhead nhỏ cho logit matrix (B x B fp32) và buffer CUDA (~0,5 GB)
    logits_bytes = batch_size * batch_size * 4 * 4
    act_bytes = act_vis + act_txt + logits_bytes
    overhead_gb = 0.5
    total_gb = (weights_bytes + grad_bytes + opt_bytes + act_bytes) / G + overhead_gb

    return {
        "weights_gb": round(weights_bytes / G, 2),
        "grad_gb": round(grad_bytes / G, 2),
        "optimizer_adamw_gb": round(opt_bytes / G, 2),
        "activations_gb": round(act_bytes / G, 2),
        "cuda_overhead_gb": overhead_gb,
        "total_estimated_gb": round(total_gb, 2),
    }
