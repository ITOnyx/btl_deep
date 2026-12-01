"""
Chấm đúng/sai TỪNG kết quả CIR Upload trên toàn bộ ảnh crawl mới (không có trong gallery), kho gộp.

Hai loại yêu cầu:
  - đổi màu  : "nhưng màu X"  -> dùng lại reports/crawl_v3/cir_colour_test/per_query.csv (đã chạy, seed 42)
  - đổi giới : "nhưng cho nữ" (ảnh đồ nam) / "nhưng cho nam" (ảnh đồ nữ) -> chạy ở đây
Một kết quả ĐÚNG khi cả ba thỏa:
  loại     : cùng nhóm taxonomy với nhãn ảnh gốc (vd. áo sơ mi -> áo thun vẫn là nhóm Áo); 'type_exact' = đúng loại
  giới     : = giới đích hoặc Unisex (đổi màu: giới đích = giới ảnh gốc)
  màu      : đổi màu -> màu X; đổi giới -> giữ màu ảnh gốc. Khớp nếu nhãn catalog = màu đó HOẶC >= 30% điểm ảnh
             vùng món đồ thuộc họ màu đó (src/serve/colour_profile.py). Ảnh gốc không có nhãn màu -> không chấm màu.
Kết quả: reports/crawl_v3/cir_correctness/{per_query.csv, summary.json, sheets/}

Chạy: python scripts/test_cir_crawl_correctness.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine_service import AppSearchService  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff  # noqa: E402
from src.serve.colour_profile import FAM_IDX, VISUAL_TAU, label_family  # noqa: E402
from src.serve.taxonomy import get_taxonomy  # noqa: E402

CONFIGS = ("cir_v1_07", "cir_v1_08")
OUT = ROOT / "reports/crawl_v3/cir_correctness"
COLOUR_CSV = ROOT / "reports/crawl_v3/cir_colour_test/per_query.csv"


def judge(svc, ref: dict, top_ids, tgt_gender, tgt_colour):
    """Trả về list dict đúng/sai từng thuộc tính cho các kết quả."""
    pos = svc.item_id_to_idx
    ref_grp = get_taxonomy(ref)[1]
    fam = label_family(tgt_colour)
    out = []
    for iid in top_ids:
        i = pos[str(iid)]
        m = svc.id_map[i]
        grp_ok = get_taxonomy(m)[1] == ref_grp
        type_ok = m.get("articleType") == ref["articleType"]
        gen_ok = (m.get("gender") in (tgt_gender, "Unisex")) if tgt_gender else True
        if fam is None:
            col_ok = None
        else:
            col_ok = m.get("baseColour") == tgt_colour or float(svc.colour_profile[i][FAM_IDX[fam]]) >= VISUAL_TAU
        ok = grp_ok and gen_ok and (col_ok is not False)
        out.append({"grp": grp_ok, "type": type_ok, "gen": gen_ok, "col": col_ok, "ok": ok})
    return out


def agg(j):
    n = len(j)
    cols = [x["col"] for x in j if x["col"] is not None]
    return {"n_res": n, "p_ok": sum(x["ok"] for x in j) / max(n, 1), "top1_ok": float(j[0]["ok"]) if j else 0.0,
            "p_grp": sum(x["grp"] for x in j) / max(n, 1), "p_type": sum(x["type"] for x in j) / max(n, 1),
            "p_gen": sum(x["gen"] for x in j) / max(n, 1),
            "p_col": (sum(cols) / len(cols)) if cols else np.nan, "all10_ok": float(n == 10 and all(x["ok"] for x in j))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(ROOT / "reports/crawl_v3/metadata.jsonl", encoding="utf-8")]
    rows = {r["crawl_id"]: r for r in rows if r.get("filter_flag") == "pass" and r.get("label_status") == "ok"}
    svc = AppSearchService(index_dir="index/reference_plus_crawl_gallery")
    assert svc.colour_profile is not None
    recs = []

    # 1) đổi màu: chấm lại kết quả đã có
    cdf = pd.read_csv(COLOUR_CSV)
    for _, q in cdf.iterrows():
        ref = rows[q.crawl_id]
        ids = str(q.top10).split(";") if isinstance(q.top10, str) and q.top10 else []
        j = judge(svc, ref, ids, ref["gender"] if ref["gender"] in ("Men", "Women", "Boys", "Girls") else None, q.target)
        recs.append({"crawl_id": q.crawl_id, "task": "đổi màu", "config": q.config, "modifier": f"màu {q.target}",
                     "articleType": ref["articleType"], "top10": q.top10, **agg(j)})

    # 2) đổi giới tính: chạy mới
    gq = sorted([r for r in rows.values() if r["gender"] in ("Men", "Women")], key=lambda r: r["crawl_id"])
    if args.limit:
        gq = gq[:args.limit]
    t0 = time.time()
    for k, ref in enumerate(gq):
        tgt = "Women" if ref["gender"] == "Men" else "Men"
        mod = "nhưng cho nữ" if tgt == "Women" else "nhưng cho nam"
        img = Image.open(ROOT / ref["local_path"]).convert("RGB")
        for cfg in CONFIGS:
            res, _, _ = svc.search_cir_upload(img, mod, config_id=cfg, top_k=10)
            ids = [r["item_id"] for r in res]
            j = judge(svc, ref, ids, tgt, ref.get("baseColour") or None)
            recs.append({"crawl_id": ref["crawl_id"], "task": "đổi giới", "config": cfg, "modifier": mod,
                         "articleType": ref["articleType"], "top10": ";".join(map(str, ids)), **agg(j)})
        if (k + 1) % 200 == 0:
            print(f"đổi giới {k + 1}/{len(gq)}  {(k + 1) / (time.time() - t0):.1f} ảnh/s", flush=True)

    df = pd.DataFrame(recs)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "per_query.csv", index=False, encoding="utf-8-sig")
    summ = {}
    for task in ("đổi màu", "đổi giới"):
        d = df[df.task == task]
        s = {"n_queries": int(d[d.config == CONFIGS[0]].shape[0])}
        for cfg in CONFIGS:
            x = d[d.config == cfg]
            s[cfg] = {k: round(float(x[k].mean()), 4) for k in ("p_ok", "top1_ok", "all10_ok", "p_grp", "p_type", "p_gen", "p_col")}
            s[cfg]["queries_ok>=8/10"] = round(float((x.p_ok >= 0.8).mean()), 4)
            s[cfg]["queries_ok<=5/10"] = round(float((x.p_ok <= 0.5).mean()), 4)
        a = d[d.config == CONFIGS[0]].set_index("crawl_id")
        b = d[d.config == CONFIGS[1]].set_index("crawl_id").loc[a.index]
        s["diff_p_ok"] = {k: round(v, 4) for k, v in bootstrap_ci_diff(a.p_ok.values, b.p_ok.values, seed=42).items()}
        worst = a.groupby("articleType").p_ok.agg(["mean", "size"])
        s["worst_types_cir_v1_07"] = worst[worst["size"] >= 20].sort_values("mean").head(6).round(3).reset_index().to_dict("records")
        summ[task] = s
    (OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")

    # ảnh ghép để duyệt bằng mắt: 10 truy vấn đổi giới ngẫu nhiên, hàng trên 07 / hàng dưới 08 (nhãn: giới/màu)
    sheets = OUT / "sheets"
    sheets.mkdir(exist_ok=True)
    d = df[df.task == "đổi giới"]
    a = d[d.config == CONFIGS[0]].set_index("crawl_id")
    b = d[d.config == CONFIGS[1]].set_index("crawl_id")
    W = 130
    for k, cid in enumerate(random.Random(11).sample(list(a.index), min(10, len(a)))):
        sheet = Image.new("RGB", (W * 11, (W + 18) * 2 + 20), "white")
        dr = ImageDraw.Draw(sheet)
        dr.text((4, 2), f"{cid} {rows[cid]['gender']}/{rows[cid].get('baseColour')} + {a.loc[cid, 'modifier']} | trên 07, dưới 08", fill="black")
        for ri, x in enumerate((a, b)):
            y = 20 + ri * (W + 18)
            q = Image.open(ROOT / rows[cid]["local_path"]).convert("RGB")
            q.thumbnail((W - 6, W - 6))
            sheet.paste(q, (3, y))
            for jx, iid in enumerate(str(x.loc[cid, "top10"]).split(";")[:10]):
                m = svc.id_map[svc.item_id_to_idx[iid]]
                im = Image.open(ROOT / m["path"]).convert("RGB")
                im.thumbnail((W - 6, W - 6))
                sheet.paste(im, (W * (jx + 1) + 3, y))
                dr.text((W * (jx + 1) + 3, y + W - 4), f"{m.get('gender')}/{str(m.get('baseColour'))[:9]}", fill="black")
        sheet.save(sheets / f"{k:02d}_{cid}.jpg", quality=85)
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
