"""
Pha 5.3 (phần đếm tham số & công thức VRAM giải tích) — Chạy cho cả SigLIP2 (.venv_siglip2)
và SigLIP (Python hệ thống), ghi gộp vào reports/hoan_thien/data/p5_params_vram.json.

Đối chiếu bắt buộc với Pha 1:
  - SigLIP2: 8 khối cuối mỗi nhánh = 243.832.064 tham số (21,47% của 1.135.670.962)
  - SigLIP:  8 khối cuối mỗi nhánh = 243.832.064; cộng 16 hàng pos_emb gốc (18.432) = 243.850.496 (27,79% của 877.360.306).

Dùng:
  .venv_siglip2/Scripts/python.exe scripts/p5_params_memory.py --model siglip2
  python scripts/p5_params_memory.py --model siglip
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from transformers import AutoConfig, AutoModel

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.eval.p5_utils import count_siglip_parameter_variants, estimate_training_vram_gb  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
FIG = ROOT / "reports" / "hoan_thien" / "figures"
OUT = DATA / "p5_params_vram.json"
PROBE_JSON = DATA / "p5_vram_probe.json"
OUT_PNG = FIG / "p5_params_vram.png"


def plot_params_vram() -> None:
    if not OUT.exists() or not PROBE_JSON.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    pv = json.load(open(OUT, encoding="utf-8"))
    pr = json.load(open(PROBE_JSON, encoding="utf-8"))["probes"]
    if "siglip2" not in pv or "siglip" not in pv:
        return

    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

    # Panel 1: % tham số mở khóa (không tính cir_combiner)
    ax = axes[0]
    keys = [
        ("full_backbone", "Toàn bộ"),
        ("last_16_blocks", "16 khối cuối"),
        ("last_8_blocks", "8 khối cuối\n(đang dùng)"),
        ("last_4_blocks", "4 khối cuối\n(đề xuất)"),
        ("last_2_blocks", "2 khối cuối"),
        ("lora_qkvo_r16", "LoRA qkvo\nr=16"),
        ("lora_qv_r8", "LoRA qv\nr=8"),
    ]
    x = np.arange(len(keys))
    w = 0.38
    y2 = [pv["siglip2"]["counts"]["variants"][k]["pct_no_cir"] for k, _ in keys]
    y1 = [pv["siglip"]["counts"]["variants"][k]["pct_no_cir"] for k, _ in keys]
    ax.bar(x - w / 2, y2, w, label="SigLIP2 (1.135,7 M)", color="#1f77b4")
    ax.bar(x + w / 2, y1, w, label="SigLIP (877,4 M)", color="#ff7f0e")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=8.5)
    ax.set_ylabel("Tỉ lệ tham số mở khóa (%, trục log)")
    ax.set_title("Tỉ lệ tham số trainable theo phương án fine-tune")
    ax.grid(axis="y", which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: VRAM đo thật RTX 2050 4 GB (forward+backward, B=4 & B=8) + phần AdamW ước tính
    ax = axes[1]
    order = [
        ("lora_qv_r8__b4__ckpt1", "LoRA qv r=8\nB=4"),
        ("lora_qv_r8__b8__ckpt1", "LoRA qv r=8\nB=8"),
        ("last_2__b4__ckpt1", "2 khối\nB=4"),
        ("last_2__b8__ckpt1", "2 khối\nB=8"),
        ("last_4__b4__ckpt1", "4 khối\nB=4"),
        ("last_4__b8__ckpt1", "4 khối\nB=8"),
        ("last_8__b4__ckpt1", "8 khối\nB=4"),
        ("last_8__b8__ckpt1", "8 khối\nB=8"),
    ]
    xp = np.arange(len(order))
    res_gb = [pr[k]["peak_reserved_gb"] for k, _ in order]
    adam_gb = [8.0 * pr[k]["n_trainable_params"] / (1024 ** 3) for k, _ in order]
    ax.bar(xp, res_gb, width=0.58, label="Đo thật: forward + backward (reserved)", color="#2ca02c")
    ax.bar(xp, adam_gb, width=0.58, bottom=res_gb, label="Ước tính thêm: trạng thái AdamW (8B/param)", color="#d62728", alpha=0.65, hatch="//")
    ax.axhline(4.0, color="black", linestyle="--", linewidth=1.4, label="Giới hạn phần cứng RTX 2050 (4,0 GB)")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8)
    ax.set_ylabel("VRAM (GB)")
    ax.set_title("SigLIP2 trên RTX 2050 4 GB (AMP fp16 + grad_ckpt)")
    ax.set_ylim(0, 6.4)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Pha 5.3 — Tỉ lệ tham số mở khóa và VRAM thực đo trên RTX 2050 4 GB", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {OUT_PNG}")


def _max_batch_for_gpu(
    total_params: int,
    trainable_params: int,
    vram_budget_gb: float,
    *,
    precision: str,
    grad_ckpt: bool,
    n_vis_blocks: int,
    n_txt_blocks: int,
    vis_seq_len: int,
    txt_seq_len: int,
) -> int:
    """Tìm batch_size lớn nhất thuộc lưới [1,2,4,8,16,32,64,128,256,512] có ước tính VRAM <= vram_budget_gb."""
    best = 0
    for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        est = estimate_training_vram_gb(
            total_params,
            trainable_params,
            batch_size=b,
            precision=precision,
            grad_ckpt=grad_ckpt,
            n_trainable_vis_blocks=n_vis_blocks,
            n_trainable_txt_blocks=n_txt_blocks,
            vis_seq_len=vis_seq_len,
            txt_seq_len=txt_seq_len,
        )
        if est["total_estimated_gb"] <= vram_budget_gb:
            best = b
        else:
            break
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["siglip2", "siglip"])
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()

    if a.plot_only:
        plot_params_vram()
        return
    if not a.model:
        raise SystemExit("Cần truyền --model {siglip2,siglip} hoặc --plot-only")

    if a.model == "siglip2":
        model_name = "google/siglip2-so400m-patch16-256"
        p1_file = DATA / "checkpoint_check_siglip2.json"
        vis_seq_len = 256  # (256/16)^2 = 256 patch
        txt_seq_len = 64
        cir_params = 9_844_097
    else:
        model_name = "google/siglip-so400m-patch14-224"
        p1_file = DATA / "checkpoint_check_vit2.json"
        vis_seq_len = 256  # (224/14)^2 = 256 patch
        txt_seq_len = 128
        cir_params = 9_844_097

    # Import lớp mô hình TRƯỚC khi vào context meta device (tránh torch._dynamo chạy .item() trên meta tensor)
    from transformers import SiglipModel
    cfg = AutoConfig.from_pretrained(model_name, local_files_only=True)
    with torch.device("meta"):
        model = SiglipModel(cfg)

    counts = count_siglip_parameter_variants(model, cir_combiner_params=cir_params)

    # Đối chiếu Pha 1
    p1 = json.load(open(p1_file, encoding="utf-8"))
    p1_total = int(p1["summary"]["n_params_compared"])
    p1_changed = int(p1["summary"]["n_params_in_changed_tensors"])
    c_total = counts["total_backbone_params"]
    c_last8 = counts["variants"]["last_8_blocks"]["trainable_no_cir"]
    if c_total != p1_total:
        raise RuntimeError(f"Lệch tổng tham số backbone so với Pha 1: {c_total} vs {p1_total}")
    pos_emb_orig = int(model.text_model.embeddings.position_embedding.weight.numel())
    if a.model == "siglip2":
        assert c_last8 == p1_changed, f"Lệch 8 khối SigLIP2: {c_last8} vs {p1_changed}"
        p1_match_note = f"Khớp chính xác tuyệt đối: 8 khối cuối = {c_last8:,} / {c_total:,} ({counts['variants']['last_8_blocks']['pct_no_cir']}%)."
    else:
        # SigLIP cũ: Pha 1 ghi nhận 8 khối cuối + 16 hàng position_embedding gốc thay đổi
        assert c_last8 + pos_emb_orig == p1_changed, (
            f"Lệch 8 khối + pos_emb SigLIP: {c_last8} + {pos_emb_orig} vs {p1_changed}"
        )
        p1_match_note = (
            f"Khớp chính xác tuyệt đối: 8 khối cuối ({c_last8:,}) + 16 hàng position_embedding gốc ({pos_emb_orig:,}) "
            f"= {c_last8 + pos_emb_orig:,} / {c_total:,} ({round(100.0*(c_last8+pos_emb_orig)/c_total, 2)}%); "
            f"ngoài ra checkpoint có thêm 112 hàng pos_emb mở rộng (129.024) + cir_combiner (9.844.097) = 9.973.121 tham số."
        )

    # Bảng ước tính VRAM giải tích cho các phương án tiêu biểu (batch=256 và max batch cho 3 GPU)
    vram_table = {}
    selected = [
        ("full_backbone", 27, 27),
        ("last_16_blocks", 16, 16),
        ("last_8_blocks", 8, 8),
        ("last_4_blocks", 4, 4),
        ("last_2_blocks", 2, 2),
        ("out_heads_only", 0, 0),
        ("lora_qv_r8", 27, 27),
        ("lora_qkvo_r16", 27, 27),
        ("lora_qkvo_mlp_r16", 27, 27),
    ]
    for vkey, nv, nt in selected:
        tr = counts["variants"][vkey]["trainable_no_cir"]
        vram_table[vkey] = {
            "trainable_params": tr,
            "pct_backbone": counts["variants"][vkey]["pct_no_cir"],
            "batch256_bf16_ckpt_on": estimate_training_vram_gb(
                c_total, tr, batch_size=256, precision="bf16", grad_ckpt=True,
                n_trainable_vis_blocks=nv, n_trainable_txt_blocks=nt,
                vis_seq_len=vis_seq_len, txt_seq_len=txt_seq_len,
            ),
            "batch256_bf16_ckpt_off": estimate_training_vram_gb(
                c_total, tr, batch_size=256, precision="bf16", grad_ckpt=False,
                n_trainable_vis_blocks=nv, n_trainable_txt_blocks=nt,
                vis_seq_len=vis_seq_len, txt_seq_len=txt_seq_len,
            ),
            "batch256_fp32_ckpt_on": estimate_training_vram_gb(
                c_total, tr, batch_size=256, precision="fp32", grad_ckpt=True,
                n_trainable_vis_blocks=nv, n_trainable_txt_blocks=nt,
                vis_seq_len=vis_seq_len, txt_seq_len=txt_seq_len,
            ),
            "max_batch_bf16_ckpt_on": {
                "rtx2050_4gb": _max_batch_for_gpu(
                    c_total, tr, 3.8, precision="bf16", grad_ckpt=True,
                    n_vis_blocks=nv, n_txt_blocks=nt, vis_seq_len=vis_seq_len, txt_seq_len=txt_seq_len,
                ),
                "colab_t4_16gb": _max_batch_for_gpu(
                    c_total, tr, 15.0, precision="bf16", grad_ckpt=True,
                    n_vis_blocks=nv, n_txt_blocks=nt, vis_seq_len=vis_seq_len, txt_seq_len=txt_seq_len,
                ),
                "colab_a100_40gb": _max_batch_for_gpu(
                    c_total, tr, 38.0, precision="bf16", grad_ckpt=True,
                    n_vis_blocks=nv, n_txt_blocks=nt, vis_seq_len=vis_seq_len, txt_seq_len=txt_seq_len,
                ),
            },
        }

    all_out = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {}
    all_out[a.model] = {
        "model_name": model_name,
        "vis_seq_len": vis_seq_len,
        "txt_seq_len": txt_seq_len,
        "phase1_verification": {
            "phase1_file": str(p1_file.relative_to(ROOT)),
            "phase1_total_compared": p1_total,
            "phase1_changed_params": p1_changed,
            "matched": True,
            "note": p1_match_note,
        },
        "counts": counts,
        "vram_analytical": vram_table,
        "commit": get_git_head(ROOT),
        "python": sys.executable,
        "transformers": __import__("transformers").__version__,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    OUT.write_text(json.dumps(all_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{a.model}] {p1_match_note}", flush=True)
    for vk in ("full_backbone", "last_8_blocks", "last_4_blocks", "last_2_blocks", "lora_qv_r8", "lora_qkvo_r16"):
        vt = vram_table[vk]
        b256 = vt["batch256_bf16_ckpt_on"]["total_estimated_gb"]
        mb = vt["max_batch_bf16_ckpt_on"]
        print(
            f"  {vk:18s}: trainable={vt['trainable_params']:13,} ({vt['pct_backbone']:5.2f}%) | "
            f"B=256 bf16+ckpt={b256:5.2f} GB | maxB(4G/16G/40G)={mb['rtx2050_4gb']}/{mb['colab_t4_16gb']}/{mb['colab_a100_40gb']}",
            flush=True,
        )
    print(f"Saved -> {OUT}", flush=True)
    plot_params_vram()


if __name__ == "__main__":
    main()
