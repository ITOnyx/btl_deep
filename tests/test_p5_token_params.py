"""
Kiểm thử đơn vị cho Pha 5 (src/eval/p5_utils.py và tính nhất quán số liệu Pha 5).
Chạy thuần CPU trong sandbox, không phụ thuộc cache HuggingFace hay GPU.
"""
from __future__ import annotations

import json
import math
import pathlib
import random

import pytest
import torch
import torch.nn as nn

from src.eval.p5_utils import (
    build_train_text_exact,
    count_siglip_parameter_variants,
    estimate_training_vram_gb,
    summarize_token_lengths,
    truncate_content_keep_pad,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "reports" / "hoan_thien" / "data"


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(
        self,
        texts,
        *,
        padding="max_length",
        truncation=True,
        max_length=16,
        return_tensors="pt",
        add_special_tokens=True,
    ):
        rows = []
        for t in texts:
            toks = [10 + (sum(ord(c) for c in w) % 50) for w in t.split()]
            if add_special_tokens:
                toks.append(self.eos_token_id)
            if truncation and len(toks) > max_length:
                toks = toks[: max_length - 1] + [self.eos_token_id]
            if padding == "max_length" and len(toks) < max_length:
                toks = toks + [self.pad_token_id] * (max_length - len(toks))
            rows.append(toks)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor(rows, dtype=torch.long)}
        return {"input_ids": rows}


class _FakeAttn(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)


class _FakeMLP(nn.Module):
    def __init__(self, d: int, m: int):
        super().__init__()
        self.fc1 = nn.Linear(d, m)
        self.fc2 = nn.Linear(m, d)


class _FakeLayer(nn.Module):
    def __init__(self, d: int, m: int):
        super().__init__()
        self.self_attn = _FakeAttn(d)
        self.mlp = _FakeMLP(d, m)
        self.layer_norm1 = nn.LayerNorm(d)
        self.layer_norm2 = nn.LayerNorm(d)


class _FakeTower(nn.Module):
    def __init__(self, n_layers: int, d: int, m: int, has_head: bool = True):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([_FakeLayer(d, m) for _ in range(n_layers)])
        self.post_layernorm = nn.LayerNorm(d)
        if has_head:
            self.head = nn.Linear(d, d)


class _FakeSigLIP(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 16, m: int = 32):
        super().__init__()
        self.vision_model = _FakeTower(n_layers, d, m, has_head=True)
        self.text_model = _FakeTower(n_layers, d, m, has_head=True)
        self.logit_scale = nn.Parameter(torch.zeros(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))


def test_summarize_token_lengths_exact():
    lens = [10, 20, 30, 40, 70]
    s = summarize_token_lengths(lens, cutoffs=(16, 32, 64))
    assert s["n"] == 5
    assert s["min"] == 10
    assert s["max"] == 70
    assert s["p50"] == 30.0
    assert s["truncated_count_gt"] == {"16": 4, "32": 2, "64": 1}
    assert s["truncated_rate_gt"]["64"] == pytest.approx(0.2)
    assert summarize_token_lengths([]) == {"n": 0}


def test_truncate_content_keep_pad_full_equivalence():
    tok = _FakeTokenizer()
    texts = ["Ao Thun Nam Den", "Quan Jean Nu Xanh Duong Form Rong Dep"]
    pad_len = 16
    ids_trunc_full = truncate_content_keep_pad(tok, texts, content_n=pad_len, pad_length=pad_len, lowercase=True)
    ids_std = tok([t.lower() for t in texts], padding="max_length", truncation=True, max_length=pad_len, return_tensors="pt")["input_ids"]
    assert torch.equal(ids_trunc_full, ids_std)


def test_truncate_content_keep_pad_preserves_trailing_pads():
    tok = _FakeTokenizer()
    texts = ["mot hai ba bon nam sau bay tam chin muoi"]
    ids = truncate_content_keep_pad(tok, texts, content_n=4, pad_length=12, lowercase=True)
    assert ids.shape == (1, 12)
    assert ids[0, 3].item() == tok.eos_token_id
    assert torch.all(ids[0, 4:] == tok.pad_token_id)

    with pytest.raises(ValueError):
        truncate_content_keep_pad(tok, texts, content_n=0, pad_length=12)
    with pytest.raises(ValueError):
        truncate_content_keep_pad(tok, texts, content_n=13, pad_length=12)


def test_build_train_text_exact_no_nan_and_deterministic():
    item = {
        "title": "Áo thun nam cổ tròn",
        "category": "Tshirts",
        "captions": {"query": "áo thun nam đen", "detail": "áo thun nam màu đen trơn cổ tròn cotton"},
        "attributes": {"color": "Black", "pattern": float("nan"), "material": "nan", "style": None},
    }
    t1 = build_train_text_exact(item, random.Random(42), is_train=True)
    t2 = build_train_text_exact(item, random.Random(42), is_train=True)
    assert t1 == t2
    assert "nan" not in t1.lower()
    ev = build_train_text_exact(item, random.Random(42), is_train=False)
    assert ev.startswith("[Tshirts]")
    assert "Black" in ev
    assert "nan" not in ev.lower()


def test_count_siglip_parameter_variants_consistency():
    m = _FakeSigLIP(n_layers=4, d=16, m=32)
    res = count_siglip_parameter_variants(m, cir_combiner_params=100, block_counts=(2, 4), lora_ranks=(4, 8))
    v = res["variants"]
    assert res["total_backbone_params"] == res["vision_params"] + res["text_params"] + 2
    assert v["last_4_blocks"]["trainable_no_cir"] == 2 * v["last_2_blocks"]["trainable_no_cir"]
    # 4 layers * 2 towers * 2 linear (q,v) = 16 modules, each (16 + 16) = 32 -> r=8 gives 8 * 16 * 32 = 4096
    assert v["lora_qv_r8"]["trainable_no_cir"] == 8 * 16 * 32
    assert v["lora_qv_r4"]["trainable_no_cir"] * 2 == v["lora_qv_r8"]["trainable_no_cir"]
    assert res["total_with_cir_params"] == res["total_backbone_params"] + 100


def test_estimate_training_vram_gb_monotonic():
    b64 = estimate_training_vram_gb(1_000_000_000, 200_000_000, batch_size=64, precision="bf16", grad_ckpt=True)
    b256 = estimate_training_vram_gb(1_000_000_000, 200_000_000, batch_size=256, precision="bf16", grad_ckpt=True)
    b256_nockpt = estimate_training_vram_gb(1_000_000_000, 200_000_000, batch_size=256, precision="bf16", grad_ckpt=False)
    b256_fp32 = estimate_training_vram_gb(1_000_000_000, 200_000_000, batch_size=256, precision="fp32", grad_ckpt=True)
    assert b256["total_estimated_gb"] > b64["total_estimated_gb"]
    assert b256_nockpt["activations_gb"] > b256["activations_gb"]
    assert b256_fp32["total_estimated_gb"] > b256["total_estimated_gb"]
    parts = b256["weights_gb"] + b256["grad_gb"] + b256["optimizer_adamw_gb"] + b256["activations_gb"] + b256["cuda_overhead_gb"]
    assert math.isclose(parts, b256["total_estimated_gb"], abs_tol=0.05)


def test_p5_artifacts_phase1_and_trunc_invariants():
    pv_path = DATA / "p5_params_vram.json"
    if pv_path.exists():
        pv = json.loads(pv_path.read_text(encoding="utf-8"))
        for k in ("siglip2", "siglip"):
            if k in pv:
                assert pv[k]["phase1_verification"]["matched"] is True

    te_path = DATA / "p5_trunc_eval.json"
    if te_path.exists():
        te = json.loads(te_path.read_text(encoding="utf-8"))
        for code in ("B1", "B2"):
            if code in te:
                for split_v in te[code]["verifications_at_full_n"].values():
                    assert split_v["input_ids_exact_match"] is True
                    assert split_v["max_abs_diff_vs_standard"] <= 1e-5
