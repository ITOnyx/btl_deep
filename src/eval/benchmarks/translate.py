"""
Dịch truy vấn benchmark EN -> VI (Pha 4.4) bằng vinai/vinai-translate-en2vi-v2 (đã có trong cache HF, offline).

Tham số sinh theo model card: src_lang="en_XX", decoder_start_token_id = mã "vi_VN", num_beams=5,
early_stopping=True. Câu dịch lưu nguyên dạng; chuyển chữ thường cho SigLIP2 do SigLIPPreprocessor làm lúc
mã hóa (text_lowercase của từng checkpoint), không làm ở đây.

Dùng: python -m src.eval.benchmarks.translate --in <json danh sách câu EN> --out <json> [--batch 32]
Đầu ra: {"provenance": {...}, "translations": {en: vi}}; chạy lại thì bỏ qua câu đã dịch (resume).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

MODEL = "vinai/vinai-translate-en2vi-v2"
GEN = {"num_beams": 5, "early_stopping": True, "max_new_tokens": 96, "num_return_sequences": 1}


def snapshot_revision() -> str:
    from huggingface_hub import snapshot_download
    return pathlib.Path(snapshot_download(MODEL, local_files_only=True)).name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--time-budget-s", type=float, default=0, help=">0: dừng khi vượt (để quyết định lùi về tập con)")
    a = ap.parse_args()
    texts = json.load(open(a.inp, encoding="utf-8"))
    texts = list(dict.fromkeys(texts))[: a.limit or None]
    out_p = pathlib.Path(a.out)
    done = json.load(open(out_p, encoding="utf-8"))["translations"] if out_p.exists() else {}
    todo = [t for t in texts if t not in done]
    # sắp theo độ dài để batch gọn; thứ tự không ảnh hưởng kết quả (beam search tất định, padding trái/phải chuẩn)
    todo.sort(key=len)
    tok = AutoTokenizer.from_pretrained(MODEL, src_lang="en_XX")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).half().cuda().eval()
    vi_id = tok.convert_tokens_to_ids("vi_VN")
    t0 = time.time()
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        enc = tok(chunk, padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, decoder_start_token_id=vi_id, **GEN)
        for en, vi in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True)):
            done[en] = " ".join(vi.split())
        el = time.time() - t0
        if (i // a.batch) % 20 == 0:
            print(f"  {i + len(chunk)}/{len(todo)}  {el:.0f}s  ~{(i + len(chunk)) / max(el, 1e-6):.1f} câu/s", flush=True)
            _save(out_p, done, el)
        if a.time_budget_s and el > a.time_budget_s:
            print("VƯỢT NGÂN SÁCH THỜI GIAN", flush=True)
            break
    _save(out_p, done, time.time() - t0)
    print(f"xong {len(done)} câu, {time.time() - t0:.0f}s")


def _save(p: pathlib.Path, done: dict, seconds: float) -> None:
    prov = {"model": MODEL, "revision": snapshot_revision(), "src_lang": "en_XX", "tgt_lang": "vi_VN",
            "generation": GEN, "precision": "fp16", "device": torch.cuda.get_device_name(0),
            "last_run_seconds": round(seconds, 1), "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "n": len(done)}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"provenance": prov, "translations": done}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
