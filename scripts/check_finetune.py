"""Kiểm tra một checkpoint đã fine-tune so với base model gốc trên HuggingFace: phần nào thay đổi, bao nhiêu.

Chỉ đọc (Luật 1): không ghi checkpoint, không train. Base model lấy từ cache HF (local_files_only), base name lấy
qua checkpoint_settings(<config>) — config.yaml cho SigLIP2, config.yaml.bak_vit2 / .bak_vit1 cho checkpoint cũ.

So sánh từng tensor (nạp lười bằng mmap/safe_open nên vừa RAM):
  - % phần tử khác base (so khớp tuyệt đối, cả hai đều float32),
  - thay đổi tương đối ||W_ft - W_base|| / ||W_base||,
  - gộp theo nhóm: vision/text embeddings, từng khối encoder, lớp đầu ra (head, post_layernorm, final_layer_norm),
    logit_scale/bias, tensor chỉ có trong checkpoint (cir_combiner...), tensor có trong base mà checkpoint thiếu.
  - position_embedding của text bị kéo dài (vd 64 -> 128): so phần chung, phần kéo dài ghi riêng.

Ví dụ:
  .venv_siglip2/Scripts/python scripts/check_finetune.py --tag siglip2 --config config.yaml \
      --checkpoint data/checkpoints_siglip2/best_model.pt --out reports/hoan_thien/data/checkpoint_check_siglip2.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import pathlib
import re
import subprocess
import sys
from collections import OrderedDict

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PREFIX_CANDIDATES = ("siglip.", "model.siglip.", "module.siglip.", "model.", "module.")


def base_safetensors(model_name: str) -> list[str]:
    from huggingface_hub import snapshot_download
    snap = snapshot_download(model_name, local_files_only=True, allow_patterns=["*.safetensors", "*.json"])
    files = sorted(glob.glob(os.path.join(snap, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"không có *.safetensors cho {model_name} trong cache HF")
    return files


def strip_prefix(ckpt_keys, base_keys) -> tuple[str, dict]:
    """Chọn tiền tố làm khớp nhiều khóa base nhất; trả về (tiền tố, map khóa ckpt -> khóa base)."""
    best, best_n = "", sum(k in base_keys for k in ckpt_keys)
    for p in PREFIX_CANDIDATES:
        n = sum(k.startswith(p) and k[len(p):] in base_keys for k in ckpt_keys)
        if n > best_n:
            best, best_n = p, n
    mapping = {}
    for k in ckpt_keys:
        b = k[len(best):] if best and k.startswith(best) else k
        if b in base_keys:
            mapping[k] = b
    return best, mapping


def group_of(base_key: str) -> str:
    m = re.match(r"(vision_model|text_model)\.encoder\.layers\.(\d+)\.", base_key)
    if m:
        return f"{m.group(1).split('_')[0]}.block_{int(m.group(2)):02d}"
    for tower in ("vision_model", "text_model"):
        if base_key.startswith(tower + "."):
            rest = base_key[len(tower) + 1:]
            t = tower.split("_")[0]
            if rest.startswith("embeddings."):
                return f"{t}.embeddings"
            if rest.startswith(("head.", "post_layernorm.", "final_layer_norm.")):
                return f"{t}.output_head"
            return f"{t}.other"
    if base_key in ("logit_scale", "logit_bias"):
        return "logit_scale_bias"
    return "other"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="config.yaml", help="config để checkpoint_settings() lấy base model")
    ap.add_argument("--base", default=None, help="ghi đè base model (mặc định: checkpoint_settings(config))")
    ap.add_argument("--expected-hash", default=None, help="SHA-256 kỳ vọng; có thì kiểm Hash Guard")
    ap.add_argument("--rel-tol", type=float, default=1e-6,
                    help="ngưỡng thay đổi tương đối để coi một tensor là 'đã thay đổi' (ngoài so khớp tuyệt đối)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from src.model.siglip_model import checkpoint_settings, verify_checkpoint_hash
    cfg_path = ROOT / args.config
    settings = checkpoint_settings(cfg_path)
    base_name = args.base or settings["model_name"]
    out = {
        "tag": args.tag, "checkpoint": args.checkpoint, "config": args.config, "base_model": base_name,
        "settings": settings, "commit": git_commit(), "seed": 42,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "torch": torch.__version__,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.expected_hash:
        verify_checkpoint_hash(args.checkpoint, args.expected_hash)
        out["checkpoint_sha256"] = args.expected_hash.lower()
        out["hash_verified"] = True

    try:
        files = base_safetensors(base_name)
    except Exception as e:  # không có mạng / chưa cache
        out["status"] = "CHƯA ĐO"
        out["reason"] = f"không nạp được base {base_name} từ cache HF: {e}"
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(out["reason"])
        return 2

    from safetensors import safe_open
    handles = [safe_open(f, "pt") for f in files]
    base_loc = {k: h for h in handles for k in h.keys()}

    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    prefix, mapping = strip_prefix(list(sd.keys()), set(base_loc))
    out["key_prefix"] = prefix
    out["n_tensors_checkpoint"] = len(sd)
    out["n_tensors_base"] = len(base_loc)

    groups: "OrderedDict[str, dict]" = OrderedDict()
    tensors = []
    extra = []  # chỉ có trong checkpoint
    for k, v in sd.items():
        if k not in mapping:
            if k.endswith("position_ids"):
                continue
            extra.append({"key": k, "shape": list(v.shape), "numel": v.numel()})
            continue
        bk = mapping[k]
        b = base_loc[bk].get_tensor(bk)
        a = v
        note = None
        if a.shape != b.shape:
            if a.dim() == 2 and b.dim() == 2 and a.shape[1] == b.shape[1] and a.shape[0] > b.shape[0]:
                note = f"kéo dài {b.shape[0]} -> {a.shape[0]} hàng; so {b.shape[0]} hàng chung, phần thêm tính là mới"
                ext = a[b.shape[0]:]
                extra.append({"key": k + f"[{b.shape[0]}:]", "shape": list(ext.shape), "numel": ext.numel(),
                              "note": "hàng position_embedding thêm khi kéo dài max_length"})
                a = a[: b.shape[0]]
            else:
                tensors.append({"key": bk, "group": group_of(bk), "shape_ckpt": list(a.shape),
                                "shape_base": list(b.shape), "note": "khác shape, không so được"})
                continue
        a32, b32 = a.float(), b.float()
        diff = a32 - b32
        n = b32.numel()
        n_changed = int((diff != 0).sum())
        bnorm = float(torch.linalg.vector_norm(b32))
        dnorm = float(torch.linalg.vector_norm(diff))
        rel = dnorm / bnorm if bnorm > 0 else (float("inf") if dnorm > 0 else 0.0)
        changed = rel > args.rel_tol
        rec = {"key": bk, "group": group_of(bk), "numel": n, "n_elem_changed": n_changed,
               "pct_elem_changed": 100.0 * n_changed / n, "rel_l2_change": rel, "changed": changed,
               "max_abs_diff": float(diff.abs().max()) if n else 0.0}
        if bk in ("logit_scale", "logit_bias"):
            rec["value_ckpt"] = float(a32.flatten()[0])
            rec["value_base"] = float(b32.flatten()[0])
        if note:
            rec["note"] = note
        tensors.append(rec)
        g = groups.setdefault(rec["group"], {"numel": 0, "numel_in_changed_tensors": 0, "n_elem_changed": 0,
                                             "n_tensors": 0, "n_tensors_changed": 0,
                                             "_d2": 0.0, "_b2": 0.0})
        g["numel"] += n
        g["n_elem_changed"] += n_changed
        g["n_tensors"] += 1
        g["n_tensors_changed"] += int(changed)
        g["numel_in_changed_tensors"] += n if changed else 0
        g["_d2"] += dnorm ** 2
        g["_b2"] += bnorm ** 2
        del b, a32, b32, diff

    for g in groups.values():
        g["pct_elem_changed"] = 100.0 * g["n_elem_changed"] / g["numel"] if g["numel"] else 0.0
        g["pct_params_in_changed_tensors"] = 100.0 * g["numel_in_changed_tensors"] / g["numel"] if g["numel"] else 0.0
        g["rel_l2_change"] = (g["_d2"] ** 0.5) / (g["_b2"] ** 0.5) if g["_b2"] > 0 else 0.0
        del g["_d2"], g["_b2"]

    missing = [k for k in base_loc if k not in set(mapping.values()) and not k.endswith("position_ids")]
    total_base = sum(g["numel"] for g in groups.values())
    total_changed_tensors = sum(g["numel_in_changed_tensors"] for g in groups.values())
    total_elem_changed = sum(g["n_elem_changed"] for g in groups.values())

    def blocks(tower):
        return sorted(int(k.split("_")[-1]) for k in groups if k.startswith(f"{tower}.block_")
                      and groups[k]["n_tensors_changed"] > 0)

    n_blocks = {t: len([k for k in groups if k.startswith(f"{t}.block_")]) for t in ("vision", "text")}
    changed_blocks = {t: blocks(t) for t in ("vision", "text")}
    out.update({
        "status": "ĐÃ ĐO",
        "summary": {
            "n_params_compared": total_base,
            "n_params_in_changed_tensors": total_changed_tensors,
            "pct_params_in_changed_tensors": 100.0 * total_changed_tensors / total_base,
            "n_elem_changed": total_elem_changed,
            "pct_elem_changed": 100.0 * total_elem_changed / total_base,
            "n_blocks": n_blocks,
            "changed_blocks": changed_blocks,
            "n_extra_tensors": len(extra),
            "n_extra_params": sum(e["numel"] for e in extra),
            "n_missing_tensors": len(missing),
            "finetuned": total_changed_tensors > 0,
        },
        "groups": groups,
        "extra_tensors": extra,
        "missing_tensors": missing,
        "tensors": tensors,
    })
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    s = out["summary"]
    print(f"[{args.tag}] base={base_name} prefix='{prefix}' | so {total_base:,} tham số | "
          f"tensor đổi chứa {s['pct_params_in_changed_tensors']:.2f}% | phần tử đổi {s['pct_elem_changed']:.2f}% | "
          f"khối đổi vision={changed_blocks['vision']} text={changed_blocks['text']} | "
          f"thừa {len(extra)} ({s['n_extra_params']:,}), thiếu {len(missing)}")
    for name, g in groups.items():
        if not name.split(".")[-1].startswith("block_"):
            print(f"   {name:22s} {g['numel']:>12,}  đổi {g['pct_elem_changed']:6.2f}%  rel {g['rel_l2_change']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
