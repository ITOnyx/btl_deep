"""
Kiểm tra CIR Upload đổi màu trên TOÀN BỘ ảnh crawl mới (reports/crawl_v3/metadata.jsonl, pass + ok; các ảnh này
không có trong gallery của app), so sánh cir_v1_07 (điểm màu theo nhãn) với cir_v1_08 (nhãn + màu trên ảnh).

Mỗi ảnh nhận MỘT yêu cầu "nhưng màu <X>", X chọn tất định (seed 42) trong 10 màu phổ biến, khác họ màu của ảnh gốc.
Chỉ số trên 10 kết quả đầu:
  label_hit : số kết quả có nhãn màu catalog = X
  vis_hit   : số kết quả có >= 30% điểm ảnh phần sản phẩm thuộc họ màu X (đo bằng src/serve/colour_profile.py)
  wrong     : số kết quả KHÔNG khớp X theo cả nhãn lẫn ảnh (sai màu rõ ràng)
  type_keep : số kết quả cùng articleType với nhãn ảnh gốc
  supply    : số sản phẩm trong gallery cùng loại, cùng giới (hoặc unisex) có nhãn màu X (giải thích chỗ trống phải lấp)
Lưu ý: vis_hit dùng cùng bộ đo màu với cir_v1_08 nên thiên vị cho nó; label_hit thiên vị cir_v1_07.
Kiểm chứng độc lập: xem mục "mẫu để duyệt bằng mắt" (ảnh ghép trong thư mục kết quả).

Chạy: python scripts/test_cir_colour_crawl.py [--gallery reference_plus_crawl_gallery] [--limit N]
Kết quả: reports/crawl_v3/cir_colour_test/{per_query.csv, summary.json, sheets/*.jpg}
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine_service import AppSearchService  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff  # noqa: E402
from src.serve.colour_profile import FAM_IDX, VISUAL_TAU, compute_profile, label_family  # noqa: E402

TARGETS = [("đen", "Black"), ("trắng", "White"), ("đỏ", "Red"), ("vàng", "Yellow"), ("xanh dương", "Blue"),
           ("hồng", "Pink"), ("xanh lá", "Green"), ("nâu", "Brown"), ("xám", "Grey"), ("tím", "Purple")]
CONFIGS = ("cir_v1_07", "cir_v1_08")
OUT = ROOT / "reports/crawl_v3/cir_colour_test"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", default="reference_plus_crawl_gallery")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(ROOT / "reports/crawl_v3/metadata.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r.get("filter_flag") == "pass" and r.get("label_status") == "ok"]
    rows.sort(key=lambda r: r["crawl_id"])
    if args.limit:
        rows = rows[:args.limit]
    rng = random.Random(42)
    svc = AppSearchService(index_dir=f"index/{args.gallery}", device=args.device)
    assert svc.colour_profile is not None, "thiếu colour_profile.npy của gallery"
    cprof = svc.colour_profile
    idm = svc.id_map
    # nguồn cung theo (loại, giới, màu)
    supply = Counter((m.get("articleType"), m.get("gender"), m.get("baseColour")) for m in idm)

    recs = []
    t0 = time.time()
    for qi, r in enumerate(rows):
        own = label_family(r.get("baseColour"))
        if own is None:  # ảnh không có nhãn màu: dùng màu đo trên ảnh làm "màu gốc"
            pr = compute_profile(ROOT / r["local_path"])
            own = list(FAM_IDX)[int(np.argmax(pr))] if pr.sum() > 0 else None
        choices = [t for t in TARGETS if label_family(t[1]) != own]
        vi, en = rng.choice(choices)
        img = Image.open(ROOT / r["local_path"]).convert("RGB")
        fam = label_family(en)
        sup = supply[(r["articleType"], r["gender"], en)] + (supply[(r["articleType"], "Unisex", en)] if r["gender"] != "Unisex" else 0)
        for cfg in CONFIGS:
            res, _, ms = svc.search_cir_upload(img, f"nhưng màu {vi}", config_id=cfg, top_k=10)
            lab = [x.get("baseColour") == en for x in res]
            vis = [float(cprof[int(x["index_pos"])][FAM_IDX[fam]]) >= VISUAL_TAU for x in res]
            recs.append({
                "crawl_id": r["crawl_id"], "brand": r["brand"], "articleType": r["articleType"], "gender": r["gender"],
                "own_colour": r.get("baseColour"), "target": en, "config": cfg, "n": len(res),
                "label_hit": sum(lab), "vis_hit": sum(vis), "wrong": sum(1 for a, b in zip(lab, vis) if not a and not b),
                "type_keep": sum(1 for x in res if x.get("articleType") == r["articleType"]), "supply": sup,
                "ms": round(ms, 1), "top10": ";".join(str(x["item_id"]) for x in res),
            })
        if (qi + 1) % 200 == 0:
            print(f"{qi + 1}/{len(rows)}  {(qi + 1) / (time.time() - t0):.1f} ảnh/s", flush=True)

    df = pd.DataFrame(recs)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "per_query.csv", index=False, encoding="utf-8-sig")
    piv = {c: df[df.config == c].set_index("crawl_id") for c in CONFIGS}
    a, b = piv["cir_v1_07"], piv["cir_v1_08"].loc[piv["cir_v1_07"].index]
    summ = {"gallery": args.gallery, "n_queries": int(len(a)), "configs": {}, "diff_08_minus_07": {}}
    for c, d in piv.items():
        summ["configs"][c] = {
            "label_hit@10": round(d.label_hit.mean() / 10, 4), "vis_hit@10": round(d.vis_hit.mean() / 10, 4),
            "wrong@10": round(d.wrong.mean() / 10, 4), "type_keep@10": round(d.type_keep.mean() / 10, 4),
            "queries_with_any_wrong": round(float((d.wrong > 0).mean()), 4),
            "p50_ms": float(d.ms.median()),
        }
    for m in ("label_hit", "vis_hit", "wrong", "type_keep"):
        ci = bootstrap_ci_diff((a[m] / 10).values, (b[m] / 10).values, n_resamples=1000, seed=42)
        summ["diff_08_minus_07"][m + "@10"] = {k: round(v, 4) for k, v in ci.items()}
    # theo lượng cung: khi gallery có < 10 sản phẩm đúng màu, các chỗ còn lại phải lấp bằng màu khác
    for name, mask in (("supply<10", a.supply < 10), ("supply>=10", a.supply >= 10)):
        summ[name] = {"n": int(mask.sum())}
        for c, d in (("cir_v1_07", a), ("cir_v1_08", b)):
            summ[name][c] = {"label_hit@10": round(d[mask].label_hit.mean() / 10, 4),
                             "vis_hit@10": round(d[mask].vis_hit.mean() / 10, 4),
                             "wrong@10": round(d[mask].wrong.mean() / 10, 4)}
    by_t = defaultdict(dict)
    for t in sorted(a.target.unique()):
        m = a.target == t
        for c, d in (("cir_v1_07", a), ("cir_v1_08", b)):
            by_t[t][c] = {"n": int(m.sum()), "label_hit@10": round(d[m].label_hit.mean() / 10, 3),
                          "vis_hit@10": round(d[m].vis_hit.mean() / 10, 3), "wrong@10": round(d[m].wrong.mean() / 10, 3)}
    summ["by_target"] = by_t
    (OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")

    # mẫu để duyệt bằng mắt: 16 truy vấn ngẫu nhiên (seed 42), mỗi truy vấn một ảnh ghép 2 dòng (07 / 08)
    sheets = OUT / "sheets"
    sheets.mkdir(exist_ok=True)
    pick = random.Random(7).sample(list(a.index), min(16, len(a)))
    path_of = {r["crawl_id"]: r["local_path"] for r in rows}
    pos = {str(m["item_id"]): i for i, m in enumerate(idm)}
    W = 130
    for k, cid in enumerate(pick):
        sheet = Image.new("RGB", (W * 11, (W + 18) * 2 + 20), "white")
        dr = ImageDraw.Draw(sheet)
        dr.text((4, 2), f"{cid} -> {a.loc[cid, 'target']} | hàng trên cir_v1_07, hàng dưới cir_v1_08", fill="black")
        for ri, d in enumerate((a, b)):
            y = 20 + ri * (W + 18)
            q = Image.open(ROOT / path_of[cid]).convert("RGB")
            q.thumbnail((W - 6, W - 6))
            sheet.paste(q, (3, y))
            for j, iid in enumerate(str(d.loc[cid, "top10"]).split(";")[:10]):
                m = idm[pos[iid]]
                im = Image.open(ROOT / m["path"]).convert("RGB")
                im.thumbnail((W - 6, W - 6))
                sheet.paste(im, (W * (j + 1) + 3, y))
                dr.text((W * (j + 1) + 3, y + W - 4), str(m.get("baseColour"))[:14], fill="black")
        sheet.save(sheets / f"{k:02d}_{cid}.jpg", quality=85)
    print(json.dumps({k: v for k, v in summ.items() if k != "by_target"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
