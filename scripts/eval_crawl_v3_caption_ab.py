"""
So sánh caption trên 300 ảnh mẫu crawl_v3 đã duyệt tay:
  A  = chỉ InternVL2-2B (Config A, Luật 5/7)
  B  = InternVL2-2B + Vintern-1B-v3_5 + metadata + merge_v1 (Config B, cấu hình đang dùng)
Tham chiếu (không thay baseline):
  C       = chỉ Vintern-1B-v3_5
  B_vis   = merge_v1 với metadata để trống (chỉ ghép A + C, không có tiền tố/sửa giới tính từ nhãn crawl)

Ba nhóm số liệu:
  1. Chất lượng văn bản: token SigLIP, >128 token, chữ Hán, lẫn tiếng Anh, lặp đề bài, caption trùng nhau.
  2. Đúng thuộc tính so với nhãn duyệt tay (loại / giới tính / màu), trích bằng parser_v3 của app.
  3. Truy xuất caption -> ảnh (ghép cặp) trên gallery crawl_v3 bằng checkpoint vit-2: R@1/5/10, MRR.
Hiệu B - A có CI 95% bootstrap ghép cặp (1000 lần, seed 42).

Chạy (sau scripts/caption_crawl_v3_sample.py và EVAL_NAME=crawl_v3 scripts/build_crawl_v2_gallery.py):
  python scripts/eval_crawl_v3_caption_ab.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.caption.generator import check_chinese_characters, check_english_contamination  # noqa: E402
from src.caption.merger import get_siglip_tokenizer, merge_caption_v1  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff  # noqa: E402
from src.serve.parser_v3 import VietnameseQueryParserV3  # noqa: E402
from src.serve.taxonomy import ARTICLE_TO_TAXONOMY  # noqa: E402

SAMPLE = ROOT / "reports/crawl_v3/label_audit/sample_300_filled.csv"
D = ROOT / "reports/crawl_v3/caption_ab"
GALLERY = ROOT / "index/crawl_v3_gallery"
CONFIGS = ["A", "B", "C", "B_vis"]
CONFIG_NAMES = {
    "A": "A: chỉ InternVL2-2B",
    "B": "B: InternVL2-2B + Vintern + merge_v1",
    "C": "C: chỉ Vintern-1B (tham chiếu)",
    "B_vis": "B_vis: A + C, không metadata (tham chiếu)",
    "A_short": "A': chỉ InternVL2-2B, prompt ngắn (tham chiếu)",
}
GENDER_VI2EN = {"nam": "Men", "nữ": "Women", "unisex": "Unisex", "bé trai": "Boys", "bé gái": "Girls"}
ECHO_RE = re.compile(r"(yêu cầu|mô tả ngắn gọn|thông tin phân biệt|súc tích|\[loại sản phẩm\]|bắt buộc)", re.I)

parser = VietnameseQueryParserV3()


def parse(text: str) -> dict:
    try:
        return parser.parse(text or "")
    except Exception:
        return {"articleType": [], "gender": None, "baseColour": []}


def first_type(p: dict):
    t = p.get("articleType") or []
    return t[0] if t else None


def tier2(t):
    return ARTICLE_TO_TAXONOMY.get(t, (None, None, None))[1] if t else None


def build_gt(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        # Đáp án loại đặt trong không gian nhãn của parser: parse nhãn tiếng Việt (đã sửa nếu sai).
        # Nhãn parser không đọc được ('Áo' chung chung, 'Bộ quần áo', 'Đồ bơi') -> None, loại khỏi phần chấm loại.
        vn_type = r["Loại"]
        if r["Loại đúng? (Y/N)"] == "N" and isinstance(r["Loại đúng là"], str):
            vn_type = r["Loại đúng là"]
        t = first_type(parse(vn_type))
        g_vi = r["Giới tính"]
        if r["Giới tính đúng? (Y/N)"] == "N" and isinstance(r["Giới tính đúng là"], str):
            g_vi = r["Giới tính đúng là"]
        c = None  # None = loại khỏi phần đánh giá màu
        if r["Màu đúng? (Y/N)"] == "Y":
            c = r["Mã màu (EN)"]
        elif r["Màu đúng? (Y/N)"] == "N" and isinstance(r["Màu đúng là"], str):
            pc = parse("màu " + r["Màu đúng là"]).get("baseColour") or []
            c = pc[0] if pc else None
        rows.append({
            "product_id": r["Mã ảnh"], "gt_type": t, "gt_gender": GENDER_VI2EN.get(g_vi, g_vi), "gt_colour": c,
            "meta_type_ok": r["Loại đúng? (Y/N)"] == "Y", "meta_gender_ok": r["Giới tính đúng? (Y/N)"] == "Y",
            "meta_colour_ok": r["Màu đúng? (Y/N)"] == "Y",
        })
    return pd.DataFrame(rows)


def earliest(text: str) -> tuple:
    """Loại / giới tính / màu được nhắc SỚM NHẤT trong câu (parser không trả theo vị trí):
    parse dần các tiền tố từ của câu, lấy giá trị đầu tiên xuất hiện."""
    words = (text or "").split()
    ft = fg = fc = None
    for n in range(1, len(words) + 1):
        if ft and fg and fc:
            break
        p = parse(" ".join(words[:n]))
        ft = ft or first_type(p)
        fg = fg or p.get("gender")
        fc = fc or ((p.get("baseColour") or [None])[0])
    return ft, fg, fc


def attr_eval(text: str, gt: dict) -> dict:
    p = parse(text)
    types, cols = p.get("articleType") or [], p.get("baseColour") or []
    ft, g, fc = earliest(text)
    out = {}
    gt_t = gt["gt_type"] if isinstance(gt["gt_type"], str) else None
    if gt_t:
        out["type_ok"] = int(ft == gt_t)
        out["type_coarse_ok"] = int(ft is not None and tier2(ft) == tier2(gt_t))
        out["type_any"] = int(gt_t in types)
        # caption nhắc thêm một loại thuộc nhóm khác (vd. 'quần lót ... quần short' là cùng nhóm, 'áo ... quần' là khác)
        out["type_conflict"] = int(any(tier2(t) != tier2(gt_t) for t in types))
        out["type_missing"] = int(ft is None)
    else:
        for k in ("type_ok", "type_coarse_ok", "type_any", "type_conflict", "type_missing"):
            out[k] = np.nan
    gg = gt["gt_gender"]
    if gg == "Unisex":
        out["gender_ok"] = int(g in (None, "Unisex"))
    else:
        out["gender_ok"] = int(g == gg)
    out["gender_missing"] = int(g is None)
    out["gender_wrong"] = int(g is not None and not out["gender_ok"])
    if isinstance(gt["gt_colour"], str):
        out["colour_ok"] = int(gt["gt_colour"] in cols)
        out["colour_first_ok"] = int(fc == gt["gt_colour"])
        out["colour_missing"] = int(not cols)
    else:
        out["colour_ok"] = out["colour_first_ok"] = out["colour_missing"] = np.nan
    if gt_t and isinstance(gt["gt_colour"], str):  # chỉ tính trên ca có đủ đáp án cả 3 thuộc tính
        out["all3_ok"] = int(out["type_ok"] == 1 and out["gender_ok"] == 1 and out["colour_first_ok"] == 1)
    else:
        out["all3_ok"] = np.nan
    out["parsed"] = json.dumps({"type_first": ft, "types": types, "gender": g, "colour_first": fc, "colours": cols},
                               ensure_ascii=False)
    return out


def load_siglip():
    from src.model.siglip_model import load_siglip_model
    from src.preprocess.pipeline import SigLIPPreprocessor
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pre = SigLIPPreprocessor(device=dev)
    model = load_siglip_model(str(ROOT / cfg["paths"]["checkpoint_file"]),
                              expected_hash=cfg["checkpoint"]["checkpoint_hash"], device=dev, fp16=(dev == "cuda"))
    return pre, model, dev


def main() -> int:
    df = pd.read_csv(SAMPLE, encoding="utf-8-sig")
    gt = build_gt(df).set_index("product_id")
    cap_a = json.loads((D / "captions_internvl2.json").read_text(encoding="utf-8"))
    cap_c = json.loads((D / "captions_vintern.json").read_text(encoding="utf-8"))
    short_p = D / "captions_internvl2_short.json"
    cap_as = json.loads(short_p.read_text(encoding="utf-8")) if short_p.exists() else {}
    if len(cap_as) >= len(df):
        CONFIGS.append("A_short")
    run_info = json.loads((D / "run_info.json").read_text(encoding="utf-8"))
    tok = get_siglip_tokenizer()

    items = []
    for _, r in df.iterrows():
        pid = r["Mã ảnh"]
        meta = {"articleType_vi": str(r["Loại"]).lower(), "gender_vi": str(r["Giới tính"]).lower(),
                "baseColour_vi": "" if pd.isna(r["Màu"]) else str(r["Màu"]).lower()}
        a = cap_a.get(pid, {}).get("cleaned_caption", "")
        c = cap_c.get(pid, {}).get("cleaned_caption", "")
        m = merge_caption_v1(core_caption=a, metadata=meta, aux_caption=c, max_tokens=128)
        mv = merge_caption_v1(core_caption=a, metadata={"articleType_vi": "", "gender_vi": "", "baseColour_vi": ""},
                              aux_caption=c, max_tokens=128)
        bvis = re.sub(r"^[\s.]+", "", mv["caption"])
        caps = {"A": a, "B": m["caption"], "C": c, "B_vis": bvis}
        raws = {"A": cap_a.get(pid, {}).get("raw_caption", ""), "C": cap_c.get(pid, {}).get("raw_caption", "")}
        if "A_short" in CONFIGS:
            caps["A_short"] = cap_as.get(pid, {}).get("cleaned_caption", "")
            raws["A_short"] = cap_as.get(pid, {}).get("raw_caption", "")
        it = {"product_id": pid, "brand": r["Thương hiệu"], "type_en": gt.loc[pid, "gt_type"], "label_type_en": r["Mã loại (EN)"],
              "meta_type_ok": gt.loc[pid, "meta_type_ok"], "meta_gender_ok": gt.loc[pid, "meta_gender_ok"],
              "meta_colour_ok": gt.loc[pid, "meta_colour_ok"], "gt_colour": gt.loc[pid, "gt_colour"],
              "merge_conflicts": "|".join(m["conflicts"])}
        for k, t in caps.items():
            it[f"cap_{k}"] = t
            it[f"tok_{k}"] = len(tok.encode(t, add_special_tokens=True)) if t else 0
            it[f"words_{k}"] = len(t.split())
            it[f"zh_{k}"] = int(check_chinese_characters(t))
            it[f"en_{k}"] = int(check_english_contamination(t))
            it[f"empty_{k}"] = int(not t.strip())
            src = raws.get(k, t)
            it[f"echo_{k}"] = int(bool(ECHO_RE.search(src))) if k in raws else int(bool(ECHO_RE.search(t)))
            for kk, v in attr_eval(t, gt.loc[pid].to_dict()).items():
                it[f"{kk}_{k}"] = v
        it["lat_A"] = cap_a.get(pid, {}).get("latency_sec", np.nan)
        it["lat_C"] = cap_c.get(pid, {}).get("latency_sec", np.nan)
        items.append(it)
    P = pd.DataFrame(items)

    # ---------------- truy xuất caption -> ảnh ----------------
    E = np.load(GALLERY / "image_embeddings.npy")
    idmap = json.load(open(GALLERY / "id_map.json", encoding="utf-8"))
    gid = [m["product_id"] for m in idmap]
    pre, model, dev = load_siglip()
    missing = [pid for pid in P.product_id if pid not in set(gid)]
    if missing:  # ảnh mẫu nằm ngoài gallery (needs_review) -> thêm vào để mỗi truy vấn có đúng 1 ảnh khớp
        embs = []
        path_of = dict(zip(df["Mã ảnh"], df["Đường dẫn ảnh"]))
        for pid in missing:
            with torch.no_grad():
                pv = pre.preprocess_images([pre.load_image(ROOT / path_of[pid])], device=dev, half_precision=(dev == "cuda"))
                embs.append(model.encode_image(pv).float().cpu().numpy())
        E = np.vstack([E] + embs)
        gid = gid + missing
    pos = {p: i for i, p in enumerate(gid)}
    Et = torch.from_numpy(E).to(dev)
    for k in CONFIGS:
        texts = [t if t.strip() else "sản phẩm" for t in P[f"cap_{k}"]]
        ranks = []
        for i in range(0, len(texts), 32):
            with torch.no_grad():
                ti = pre.preprocess_texts(texts[i:i + 32], device=dev)
                q = model.encode_text(ti["input_ids"], ti.get("attention_mask")).float()
            S = q @ Et.T
            tgt = torch.tensor([pos[p] for p in P.product_id.iloc[i:i + 32]], device=dev)
            ts = S.gather(1, tgt[:, None])
            ranks.extend(((S > ts).sum(1) + 1).cpu().tolist())
        P[f"rank_{k}"] = ranks
        for kk in (1, 5, 10):
            P[f"r{kk}_{k}"] = (P[f"rank_{k}"] <= kk).astype(int)
        P[f"rr_{k}"] = 1.0 / P[f"rank_{k}"]

    # ---------------- tổng hợp ----------------
    def mean(col):
        return float(np.nanmean(P[col].astype(float)))

    summ = {"n": len(P), "gallery_size": int(E.shape[0]), "n_sample_added_to_gallery": len(missing),
            "n_colour_eval": int(P["gt_colour"].notna().sum()), "n_type_eval": int(P["type_ok_A"].notna().sum()), "n_all3_eval": int(P["all3_ok_A"].notna().sum()), "run_info": run_info, "configs": {}}
    metric_cols = ["tok", "words", "zh", "en", "echo", "empty", "type_ok", "type_coarse_ok", "type_any", "type_conflict", "type_missing",
                   "gender_ok", "gender_wrong", "gender_missing", "colour_ok", "colour_first_ok", "colour_missing",
                   "all3_ok", "r1", "r5", "r10", "rr"]
    for k in CONFIGS:
        s = {m: round(mean(f"{m}_{k}"), 4) for m in metric_cols}
        s["tok_median"] = float(P[f"tok_{k}"].median())
        s["tok_max"] = int(P[f"tok_{k}"].max())
        s["gt128_rate"] = round(float((P[f"tok_{k}"] > 128).mean()), 4)
        s["median_rank"] = float(P[f"rank_{k}"].median())
        s["duplicate_caption_rate"] = round(1 - P[f"cap_{k}"].nunique() / len(P), 4)
        vocab = Counter(w for t in P[f"cap_{k}"] for w in t.lower().split())
        s["vocab_size"] = len(vocab)
        summ["configs"][k] = s
    summ["metadata_label_accuracy"] = {"type": round(float(P.meta_type_ok.mean()), 4),
                                       "gender": round(float(P.meta_gender_ok.mean()), 4),
                                       "colour_Y_of_rated": round(float(df["Màu đúng? (Y/N)"].eq("Y").sum()
                                                                        / df["Màu đúng? (Y/N)"].notna().sum()), 4)}
    summ["merge_conflict_rate"] = round(float((P.merge_conflicts != "").mean()), 4)

    # CI bootstrap ghép cặp
    ci = {}
    pairs = [("A", "B"), ("A", "B_vis"), ("C", "B_vis"), ("A", "C")]
    if "A_short" in CONFIGS:
        pairs += [("A_short", "B"), ("A", "A_short")]
    for pair in pairs:
        for m in ["type_ok", "type_coarse_ok", "type_conflict", "gender_ok", "colour_ok", "all3_ok", "r1", "r10", "rr"]:
            a, b = P[f"{m}_{pair[0]}"], P[f"{m}_{pair[1]}"]
            ok = a.notna() & b.notna()
            r = bootstrap_ci_diff(a[ok].astype(float).values, b[ok].astype(float).values, n_resamples=1000, seed=42)
            ci[f"{pair[1]}_minus_{pair[0]}:{m}"] = {k2: round(v, 4) for k2, v in r.items()}
    summ["bootstrap_ci_95"] = ci

    # Nhãn crawl sai: caption có tự sửa được không?
    sub = {}
    for attr, flag in [("type", "meta_type_ok"), ("gender", "meta_gender_ok")]:
        bad = P[~P[flag]]
        sub[attr] = {"n_label_wrong": len(bad), **{k: int(bad[f"{attr}_ok_{k}"].sum()) for k in CONFIGS}}
    badc = P[(~P.meta_colour_ok) & P.gt_colour.notna()]
    sub["colour"] = {"n_label_wrong": len(badc), **{k: int(badc[f"colour_ok_{k}"].sum()) for k in CONFIGS}}
    summ["when_crawl_label_wrong_caption_correct"] = sub

    # Theo nhóm loại (tier2)
    P["tier2"] = P.label_type_en.map(tier2).fillna("Khác")
    by = P.groupby("tier2").agg(n=("product_id", "size"),
                                **{f"type_ok_{k}": (f"type_ok_{k}", "mean") for k in CONFIGS},
                                **{f"r10_{k}": (f"r10_{k}", "mean") for k in CONFIGS}).round(3)
    summ["by_tier2"] = by.reset_index().to_dict(orient="records")

    D.mkdir(parents=True, exist_ok=True)
    P.to_csv(D / "per_item.csv", index=False, encoding="utf-8-sig")
    (D / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("configs", "metadata_label_accuracy", "when_crawl_label_wrong_caption_correct")},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
