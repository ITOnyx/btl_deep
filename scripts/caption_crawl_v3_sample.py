"""
Sinh caption cho 300 ảnh mẫu đã duyệt tay của crawl_v3 (reports/crawl_v3/label_audit/sample_300_filled.csv).

- Bước 1: InternVL2-2B (8-bit) -> caption A (Config A, chỉ InternVL2-2B).
- Bước 2: Vintern-1B-v3_5 (8-bit) -> caption C (đầu vào bổ trợ cho Config B).
- Config B (merge_v1) được ghép ở scripts/eval_crawl_v3_caption_ab.py, không cần GPU.

Dùng đúng VLMCaptionPipeline, prompt và tham số sinh của Pha 2 (max_new_tokens=48, greedy, seed 42).
Có cache để chạy tiếp khi bị ngắt. Ghi peak VRAM và thời gian của từng model vào run_info.json.

Chạy: HF_HOME=D:/hf_cache python scripts/caption_crawl_v3_sample.py [--stage core|aux|all]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.caption.batch_runner import AUX_MODEL_ID, AUX_REVISION, CORE_MODEL_ID, CORE_REVISION, SEED  # noqa: E402
from src.caption.generator import VLMCaptionPipeline  # noqa: E402

# Biến thể tham chiếu A' (không phải Config A đóng băng). Prompt tiếng Việt (v1.0 và bản rút gọn) đều bị
# InternVL2-2B lặp lại nguyên văn; thử chỉ dẫn tiếng Anh, yêu cầu trả lời tiếng Việt.
SHORT_PROMPT = (
    "<image>\n"
    "Describe the fashion product in this image in one Vietnamese sentence: product type, "
    "gender, main colour and style. Answer in Vietnamese only."
)

SAMPLE = ROOT / "reports/crawl_v3/label_audit/sample_300_filled.csv"
OUT = ROOT / "reports/crawl_v3/caption_ab"


def load_records() -> list[dict]:
    df = pd.read_csv(SAMPLE, encoding="utf-8-sig")
    recs = []
    for _, r in df.iterrows():
        recs.append({
            "product_id": str(r["Mã ảnh"]),
            "image_path": str(ROOT / r["Đường dẫn ảnh"]),
        })
    return recs


def local_snapshot(model_id: str, revision: str) -> str:
    """Thư mục snapshot đúng revision đã ghim trong HF cache (pipeline nạp model không kèm revision)."""
    hub = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface")) / "hub"
    snap = hub / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision
    return str(snap) if (snap / "config.json").exists() else model_id


def run(stage: str, fn, model_id: str, revision: str, cache: pathlib.Path, recs, info: dict) -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    caps = fn(samples=recs, model_id=local_snapshot(model_id, revision), revision=revision, cache_path=str(cache))
    for v in caps.values():  # cache ghi đường dẫn snapshot cục bộ -> ghi lại ID HuggingFace (Luật 5: provenance)
        v["model_id"] = model_id
    cache.write_text(json.dumps(caps, ensure_ascii=False, indent=2), encoding="utf-8")
    peak = torch.cuda.max_memory_allocated(0) / 1024 ** 3 if torch.cuda.is_available() else 0.0
    lat = [v["latency_sec"] for v in caps.values() if not v.get("error")]
    prev = info.get(stage, {})
    info[stage] = {
        "model_id": model_id, "revision": revision, "n": len(caps),
        "n_error": sum(1 for v in caps.values() if v.get("error")),
        # peak VRAM chỉ đo được ở lần chạy có sinh caption mới; giữ số cũ nếu lần này toàn cache
        "peak_vram_gb": round(peak, 3) if peak > 0.5 else prev.get("peak_vram_gb"),
        "mean_latency_sec": round(sum(lat) / max(len(lat), 1), 3),
        "wall_sec_this_run": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N ảnh đầu (thử nhanh)")
    ap.add_argument("--stage", choices=["core", "aux", "core_short", "all"], default="all")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    recs = load_records()
    if args.limit:
        recs = recs[:args.limit]
    info_p = OUT / "run_info.json"
    info = json.loads(info_p.read_text(encoding="utf-8")) if info_p.exists() else {}
    info.update({"seed": SEED, "n_samples_last_run": len(recs), "quantization": "8bit",
                 "gen_params": {"max_new_tokens": 48, "do_sample": False, "num_beams": 1}})
    pipe = VLMCaptionPipeline(seed=SEED, quantization="8bit")
    if args.stage in ("core", "all"):
        run("internvl2", pipe.run_core_generation, CORE_MODEL_ID, CORE_REVISION, OUT / "captions_internvl2.json", recs, info)
        info_p.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.stage in ("aux", "all"):
        run("vintern", pipe.run_aux_generation, AUX_MODEL_ID, AUX_REVISION, OUT / "captions_vintern.json", recs, info)
        info_p.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.stage == "core_short":
        import src.caption.generator as gen
        gen.INTERNVL2_PROMPT_TEMPLATE = SHORT_PROMPT
        info["internvl2_short_prompt"] = SHORT_PROMPT
        run("internvl2_short", pipe.run_core_generation, CORE_MODEL_ID, CORE_REVISION,
            OUT / "captions_internvl2_short.json", recs, info)
        info_p.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
