"""
Pha 5.3 — Đo VRAM thật trên RTX 2050 4 GB (ngoại lệ Luật 1 đã được người dùng duyệt):
  - CHỈ chạy 1 bước forward + backward với dữ liệu tổng hợp (synthetic).
  - TUYỆT ĐỐI KHÔNG tạo optimizer, KHÔNG gọi step(), KHÔNG lưu trọng số, KHÔNG ghi gì vào data/checkpoints_*.
  - Mỗi tổ hợp chạy trong một tiến trình độc lập, tuần tự; kiểm tra nhiệt độ GPU trước khi chạy (dừng nếu > 85 °C).
  - Nếu OOM: ghi nhận "OOM" kèm peak memory tới lúc OOM, KHÔNG tự hạ cấu hình.

Ghi kết quả vào reports/hoan_thien/data/p5_vram_probe.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import pathlib
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
OUT = DATA / "p5_vram_probe.json"
MODEL_NAME = "google/siglip2-so400m-patch16-256"


def _gpu_stats() -> dict:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "temp_c": int(parts[1]),
            "mem_used_mb": int(parts[2]),
            "mem_total_mb": int(parts[3]),
        }
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


class _LoRALinear(nn.Module):
    """Bọc một nn.Linear đóng băng (fp16) với nhánh LoRA (A, B ở fp32)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_f = x.float()
        delta = F.linear(F.linear(x_f, self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)


def _apply_variant(model: nn.Module, variant: str) -> int:
    """
    Cấu hình đóng băng / mở khóa theo phương án đo:
      - Toàn bộ trọng số đóng băng giữ ở fp16 (2 B/tham số)
      - Tham số requires_grad=True giữ ở fp32 (4 B/tham số, đúng chuẩn AMP master weight)
    """
    for p in model.parameters():
        p.requires_grad = False

    if variant.startswith("last_"):
        nb = int(variant.split("_")[1])
        for layer in model.vision_model.encoder.layers[-nb:]:
            layer.float()
            for p in layer.parameters():
                p.requires_grad = True
        for layer in model.text_model.encoder.layers[-nb:]:
            layer.float()
            for p in layer.parameters():
                p.requires_grad = True
    elif variant == "lora_qv_r8":
        for tower in (model.vision_model, model.text_model):
            for layer in tower.encoder.layers:
                attn = layer.self_attn
                attn.q_proj = _LoRALinear(attn.q_proj, r=8)
                attn.v_proj = _LoRALinear(attn.v_proj, r=8)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["last_2", "last_4", "last_8", "lora_qv_r8"])
    ap.add_argument("--batch", required=True, type=int)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    a = ap.parse_args()

    assert torch.cuda.is_available(), "Cần CUDA để đo VRAM thật"
    pre_gpu = _gpu_stats()
    if pre_gpu.get("temp_c", 0) > 85:
        raise SystemExit(f"DỪNG AN TOÀN: GPU đang {pre_gpu['temp_c']} °C (> 85 °C).")

    grad_ckpt = not a.no_grad_ckpt
    key = f"{a.variant}__b{a.batch}__ckpt{'1' if grad_ckpt else '0'}"
    print(f"[PROBE] {key} | idle GPU: {pre_gpu}", flush=True)

    torch.manual_seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    status = "OK"
    err_msg = ""
    n_trainable = 0
    n_total = 0
    grad_ok = False
    peak_alloc_mb = 0.0
    peak_res_mb = 0.0
    model = None

    try:
        try:
            model = AutoModel.from_pretrained(MODEL_NAME, dtype=torch.float16, local_files_only=True)
        except TypeError:
            model = AutoModel.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, local_files_only=True)

        n_trainable = _apply_variant(model, a.variant)
        n_total = sum(p.numel() for p in model.parameters())

        if grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            # Đảm bảo đầu vào có requires_grad khi các lớp đầu đóng băng (cần cho checkpointing)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            else:
                def _make_inputs_require_grad(_mod, _inp, out):
                    if isinstance(out, torch.Tensor) and out.is_floating_point():
                        out.requires_grad_(True)
                model.vision_model.embeddings.register_forward_hook(_make_inputs_require_grad)
                model.text_model.embeddings.register_forward_hook(_make_inputs_require_grad)

        model = model.to("cuda")
        model.train()
        torch.cuda.synchronize()

        # Dữ liệu tổng hợp (không đụng tập đánh giá, không dùng optimizer, không step)
        pv = torch.randn((a.batch, 3, 256, 256), device="cuda", dtype=torch.float16)
        ids = torch.randint(1, 1000, (a.batch, 64), device="cuda", dtype=torch.long)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            vis_out = model.get_image_features(pixel_values=pv)
            txt_out = model.get_text_features(input_ids=ids)
            if not isinstance(vis_out, torch.Tensor):
                vis_out = vis_out.pooler_output
            if not isinstance(txt_out, torch.Tensor):
                txt_out = txt_out.pooler_output
            vis_n = F.normalize(vis_out.float(), dim=-1)
            txt_n = F.normalize(txt_out.float(), dim=-1)
            logits = (txt_n @ vis_n.t()) * 10.0 - 10.0
            targets = 2.0 * torch.eye(a.batch, device="cuda") - 1.0
            loss = F.softplus(-targets * logits).mean()

        loss.backward()
        torch.cuda.synchronize()

        grads = [p.grad for p in model.parameters() if p.requires_grad]
        n_grad = sum(1 for g in grads if g is not None and float(g.detach().abs().sum()) > 0)
        grad_ok = n_grad > 0
        peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)
    except torch.cuda.OutOfMemoryError as e:
        status = "OOM"
        err_msg = str(e).splitlines()[0]
        peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()

    elapsed_s = round(time.perf_counter() - t0, 2)
    post_gpu = _gpu_stats()

    record = {
        "key": key,
        "model_name": MODEL_NAME,
        "variant": a.variant,
        "batch_size": a.batch,
        "grad_ckpt": grad_ckpt,
        "precision": "amp_fp16_frozen_fp16_trainable_fp32",
        "optimizer_created": False,
        "optimizer_step_called": False,
        "weights_saved": False,
        "n_total_params": int(n_total),
        "n_trainable_params": int(n_trainable),
        "status": status,
        "grad_flow_verified": grad_ok,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "peak_allocated_gb": round(peak_alloc_mb / 1024.0, 3),
        "peak_reserved_gb": round(peak_res_mb / 1024.0, 3),
        "elapsed_s": elapsed_s,
        "gpu_before": pre_gpu,
        "gpu_after": post_gpu,
        "error": err_msg,
        "commit": get_git_head(ROOT),
        "measured_at": dt.datetime.now().isoformat(timespec="seconds"),
    }

    all_rec = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {"probes": {}}
    all_rec["probes"][key] = record
    OUT.write_text(json.dumps(all_rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[RESULT] {key}: status={status} grad_ok={grad_ok} "
        f"alloc={peak_alloc_mb} MB ({record['peak_allocated_gb']} GB) "
        f"reserved={peak_res_mb} MB ({record['peak_reserved_gb']} GB) "
        f"temp={pre_gpu.get('temp_c')}->{post_gpu.get('temp_c')}C ({elapsed_s}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
