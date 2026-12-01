"""
Kiểm tra CIR Upload trên ảnh crawl mới (không có trong gallery) với 6 dạng yêu cầu, chấm đúng/sai TỪNG kết quả,
so sánh cir_v1_07 và cir_v1_08 trên kho gộp (reference_plus_crawl_gallery). Seed 42.

Dạng yêu cầu (ảnh gốc có nhãn loại/giới/màu của crawl):
  doi_mau   "nhưng màu X"          (mọi ảnh)            đúng = cùng nhóm + giới gốc/unisex + màu X
  doi_gioi  "nhưng cho nữ/nam"     (mọi ảnh nam/nữ)     đúng = cùng nhóm + giới đích/unisex + giữ màu gốc
  giu       "giống vậy"            (600 ảnh)            đúng = cùng nhóm + giới gốc/unisex + giữ màu gốc
  phu_dinh  "không phải màu <gốc>" (600 ảnh)            đúng = cùng nhóm + giới gốc/unisex + KHÁC màu gốc
  doi_loai  "nhưng là <loại khác>" (600 ảnh quần áo)    đúng = đúng loại đích + giới gốc/unisex + giữ màu gốc
  mau_gioi  "nhưng cho nữ màu X"   (600 ảnh nam/nữ)     đúng = cùng nhóm + giới đích/unisex + màu X
"Khớp màu" = nhãn catalog bằng màu đó HOẶC >= 30% điểm ảnh vùng món đồ thuộc họ màu đó; "khác màu" = không khớp.
Ảnh gốc không có nhãn màu thì không chấm màu ở các dạng giữ/phủ định màu.

Kết quả: reports/crawl_v3/cir_cases/{per_query.csv, summary.json, report_table.md, sheets/}
Chạy: python scripts/test_cir_crawl_cases.py [--sample 600] [--limit N]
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
from app.i18n_vi import COLOR_VI  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff  # noqa: E402
from src.serve.colour_profile import FAM_IDX, VISUAL_TAU, label_family  # noqa: E402
from src.serve.taxonomy import get_taxonomy  # noqa: E402

CONFIGS = ("cir_v1_07", "cir_v1_08")
OUT = ROOT / "reports/crawl_v3/cir_cases"
TARGETS = [("đen", "Black"), ("trắng", "White"), ("đỏ", "Red"), ("vàng", "Yellow"), ("xanh dương", "Blue"),
           ("hồng", "Pink"), ("xanh lá", "Green"), ("nâu", "Brown"), ("xám", "Grey"), ("tím", "Purple")]
# đổi loại trong quần áo: (từ trong câu, articleType đích)
TYPE_SWAP = [("áo sơ mi", "Shirts"), ("áo thun", "Tshirts"), ("quần jean", "Jeans"), ("quần short", "Shorts"),
             ("chân váy", "Skirts"), ("áo khoác", "Jackets")]
TASK_VI = {"doi_mau": "Đổi màu", "doi_gioi": "Đổi giới tính", "giu": "Giữ nguyên (\"giống vậy\")",
           "phu_dinh": "Phủ định màu", "doi_loai": "Đổi loại", "mau_gioi": "Đổi giới + màu"}


def colour_match(svc, i, m, colour):
    fam = label_family(colour)
    lab = m.get("baseColour") == colour
    if fam is None:
        return lab
    return lab or float(svc.colour_profile[i][FAM_IDX[fam]]) >= VISUAL_TAU


def judge(svc, ids, spec):
    out = []
    for iid in ids:
        i = svc.item_id_to_idx[str(iid)]
        m = svc.id_map[i]
        tx = get_taxonomy(m)
        t_ok = (m.get("articleType") == spec["type"]) if spec.get("type") else (tx[1] == spec["group"])
        g_ok = m.get("gender") in (spec["gender"], "Unisex") if spec.get("gender") else True
        if spec.get("colour") is None:
            c_ok = None
        elif spec.get("not_colour"):
            c_ok = not colour_match(svc, i, m, spec["colour"])
        else:
            c_ok = colour_match(svc, i, m, spec["colour"])
        out.append((t_ok, g_ok, c_ok, t_ok and g_ok and c_ok is not False))
    n = len(out)
    cols = [c for _, _, c, _ in out if c is not None]
    return {"n_res": n, "p_ok": sum(o[3] for o in out) / max(n, 1), "top1_ok": float(out[0][3]) if out else 0.0,
            "p_type": sum(o[0] for o in out) / max(n, 1), "p_gen": sum(o[1] for o in out) / max(n, 1),
            "p_col": (sum(cols) / len(cols)) if cols else np.nan}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-type", type=int, default=0, help="mẫu phân tầng: tối đa N ảnh mỗi articleType (đủ mọi loại)")
    ap.add_argument("--gallery", default="reference_plus_crawl_gallery")
    ap.add_argument("--pair", nargs=2, default=None, help="cặp cấu hình so sánh (mặc định cir_v1_07 cir_v1_08)")
    ap.add_argument("--out", default=None, help="thư mục kết quả (mặc định reports/crawl_v3/cir_cases)")
    ap.add_argument("--only", default=None, help="chỉ chạy cấu hình này; cấu hình còn lại lấy từ --reuse")
    ap.add_argument("--reuse", default=None, help="per_query.csv của lần chạy trước (lấy các cấu hình không chạy lại)")
    args = ap.parse_args()
    global CONFIGS, OUT
    if args.pair:
        CONFIGS = tuple(args.pair)
    if args.out:
        OUT = ROOT / args.out
    rows = [json.loads(line) for line in open(ROOT / "reports/crawl_v3/metadata.jsonl", encoding="utf-8")]
    rows = sorted([r for r in rows if r.get("filter_flag") == "pass" and r.get("label_status") == "ok"],
                  key=lambda r: r["crawl_id"])
    if args.limit:
        rows = rows[:args.limit]
    if args.per_type:
        by_t = {}
        for r in rows:
            by_t.setdefault(r["articleType"], []).append(r)
        rows = sorted([r for t in sorted(by_t) for r in random.Random(t).sample(by_t[t], min(args.per_type, len(by_t[t])))],
                      key=lambda r: r["crawl_id"])
        print(f"mẫu phân tầng: {len(rows)} ảnh, {len(by_t)} loại (tối đa {args.per_type}/loại)", flush=True)
    rng = random.Random(42)
    jobs = []
    for r in rows:
        own_fam = label_family(r.get("baseColour"))
        grp = get_taxonomy(r)[1]
        x_vi, x_en = rng.choice([t for t in TARGETS if label_family(t[1]) != own_fam])
        jobs.append((r, "doi_mau", f"nhưng màu {x_vi}", {"group": grp, "gender": r["gender"], "colour": x_en}))
        if r["gender"] in ("Men", "Women"):
            tg = "Women" if r["gender"] == "Men" else "Men"
            jobs.append((r, "doi_gioi", "nhưng cho nữ" if tg == "Women" else "nhưng cho nam",
                         {"group": grp, "gender": tg, "colour": r.get("baseColour") or None}))
    pool = [r for r in rows]
    for r in random.Random(1).sample(pool, min(args.sample, len(pool))):
        jobs.append((r, "giu", "giống vậy", {"group": get_taxonomy(r)[1], "gender": r["gender"],
                                             "colour": r.get("baseColour") or None}))
    neg_pool = [r for r in rows if r.get("baseColour") in {e for _, e in TARGETS}]
    for r in random.Random(2).sample(neg_pool, min(args.sample, len(neg_pool))):
        vi = COLOR_VI.get(r["baseColour"], r["baseColour"]).lower()
        jobs.append((r, "phu_dinh", f"giống vậy nhưng không phải màu {vi}",
                     {"group": get_taxonomy(r)[1], "gender": r["gender"], "colour": r["baseColour"], "not_colour": True}))
    clo = [r for r in rows if get_taxonomy(r)[0] == "Quần áo" and r["gender"] in ("Men", "Women", "Unisex")]
    for r in random.Random(3).sample(clo, min(args.sample, len(clo))):
        w, t = random.Random(r["crawl_id"]).choice([x for x in TYPE_SWAP if x[1] != r["articleType"]])
        jobs.append((r, "doi_loai", f"nhưng là {w}", {"type": t, "gender": r["gender"], "colour": r.get("baseColour") or None}))
    mg = [r for r in rows if r["gender"] in ("Men", "Women")]
    for r in random.Random(4).sample(mg, min(args.sample, len(mg))):
        tg = "Women" if r["gender"] == "Men" else "Men"
        x_vi, x_en = random.Random(r["crawl_id"]).choice([t for t in TARGETS if label_family(t[1]) != label_family(r.get("baseColour"))])
        jobs.append((r, "mau_gioi", f"nhưng cho {'nữ' if tg == 'Women' else 'nam'} màu {x_vi}",
                     {"group": get_taxonomy(r)[1], "gender": tg, "colour": x_en}))
    print(len(jobs), "truy vấn x", len(CONFIGS), "cấu hình", flush=True)

    svc = AppSearchService(index_dir=f"index/{args.gallery}")
    print("gallery:", args.gallery, len(svc.id_map), flush=True)
    assert svc.colour_profile is not None
    recs, cache_img, t0 = [], {}, time.time()
    # lưu tạm sau mỗi 500 truy vấn; chạy lại cùng tham số sẽ tiếp tục từ chỗ dừng (danh sách jobs cố định theo seed)
    OUT.mkdir(parents=True, exist_ok=True)
    part = OUT / "_partial.csv"
    n_cfg = 1 if args.only else len(CONFIGS)
    start = 0
    if part.exists():
        recs = pd.read_csv(part).to_dict("records")
        start = len(recs) // n_cfg
        recs = recs[:start * n_cfg]
        print(f"tiếp tục từ truy vấn {start}/{len(jobs)}", flush=True)
    for k, (r, task, mod, spec) in enumerate(jobs):
        if k < start:
            continue
        if r["crawl_id"] not in cache_img:
            cache_img = {r["crawl_id"]: Image.open(ROOT / r["local_path"]).convert("RGB")}
        img = cache_img[r["crawl_id"]]
        for cfg in ((args.only,) if args.only else CONFIGS):
            res, parsed, _ = svc.search_cir_upload(img, mod, config_id=cfg, top_k=10)
            ids = [x["item_id"] for x in res]
            inf = parsed.get("upload_inference") or {}
            recs.append({"crawl_id": r["crawl_id"], "task": task, "modifier": mod, "config": cfg,
                         "articleType": r["articleType"], "constraint": inf.get("constraint"),
                         "group_votes": inf.get("group_votes"), "top10": ";".join(map(str, ids)), **judge(svc, ids, spec)})
        if (k + 1) % 500 == 0:
            pd.DataFrame(recs).to_csv(part, index=False, encoding="utf-8-sig")
            print(f"{k + 1}/{len(jobs)}  {(k + 1 - start) / (time.time() - t0):.1f} truy vấn/s", flush=True)

    df = pd.DataFrame(recs)
    if args.reuse:
        old = pd.read_csv(args.reuse)
        old = old[(old.config != args.only) & old.config.isin(CONFIGS)]
        df = pd.concat([old, df], ignore_index=True)
        df = df.sort_values(["task", "crawl_id", "modifier", "config"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "per_query.csv", index=False, encoding="utf-8-sig")
    part.unlink(missing_ok=True)
    ab = f"{CONFIGS[0][-2:]} → {CONFIGS[1][-2:]}"
    summ, lines = {}, [f"| Dạng yêu cầu | Số truy vấn | Kết quả đúng ({ab}) | Chênh [KTC 95%] | Top-1 đúng ({ab}) | "
                       f"Truy vấn ≥ 8/10 đúng ({ab}) |", "|---|---:|---:|---|---:|---:|"]
    for task in TASK_VI:
        d = df[df.task == task]
        if d.empty:
            continue
        a = d[d.config == CONFIGS[0]].reset_index(drop=True)
        b = d[d.config == CONFIGS[1]].reset_index(drop=True)
        ci = bootstrap_ci_diff(a.p_ok.values, b.p_ok.values, n_resamples=1000, seed=42)
        s = {"n": len(a), "diff_p_ok": {k: round(v, 4) for k, v in ci.items()}}
        for cfg, x in ((CONFIGS[0], a), (CONFIGS[1], b)):
            s[cfg] = {k: round(float(x[k].mean()), 4) for k in ("p_ok", "top1_ok", "p_type", "p_gen", "p_col")}
            s[cfg]["q_ok>=8"] = round(float((x.p_ok >= 0.8).mean()), 4)
            s[cfg]["q_ok<=2"] = round(float((x.p_ok <= 0.2).mean()), 4)
        summ[task] = s
        lines.append(f"| {TASK_VI[task]} | {len(a)} | {s[CONFIGS[0]]['p_ok']:.1%} → {s[CONFIGS[1]]['p_ok']:.1%} | "
                     f"{ci['diff_b_minus_a']:+.3f} [{ci['ci_low']:+.3f}; {ci['ci_high']:+.3f}] | "
                     f"{s[CONFIGS[0]]['top1_ok']:.1%} → {s[CONFIGS[1]]['top1_ok']:.1%} | "
                     f"{s[CONFIGS[0]]['q_ok>=8']:.1%} → {s[CONFIGS[1]]['q_ok>=8']:.1%} |")
    (OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "report_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ảnh ghép để duyệt bằng mắt: 4 truy vấn ngẫu nhiên mỗi dạng (hàng trên 07, hàng dưới 08)
    sheets = OUT / "sheets"
    sheets.mkdir(exist_ok=True)
    path_of = {r["crawl_id"]: r["local_path"] for r in rows}
    W = 120
    for task in TASK_VI:
        d = df[df.task == task]
        if d.empty:
            continue
        keys = sorted(set(zip(d.crawl_id, d.modifier)))
        for k, (cid, mod) in enumerate(random.Random(9).sample(keys, min(4, len(keys)))):
            sheet = Image.new("RGB", (W * 11, (W + 16) * 2 + 18), "white")
            dr = ImageDraw.Draw(sheet)
            dr.text((4, 2), f"{task}: {cid} + '{mod}' | trên 07, dưới 08", fill="black")
            for ri, cfg in enumerate(CONFIGS):
                x = d[(d.crawl_id == cid) & (d.modifier == mod) & (d.config == cfg)].iloc[0]
                y = 18 + ri * (W + 16)
                q = Image.open(ROOT / path_of[cid]).convert("RGB")
                q.thumbnail((W - 6, W - 6))
                sheet.paste(q, (3, y))
                for jx, iid in enumerate(str(x.top10).split(";")[:10] if isinstance(x.top10, str) else []):
                    m = svc.id_map[svc.item_id_to_idx[iid]]
                    im = Image.open(ROOT / m["path"]).convert("RGB")
                    im.thumbnail((W - 6, W - 6))
                    sheet.paste(im, (W * (jx + 1) + 3, y))
                    dr.text((W * (jx + 1) + 2, y + W - 4),
                            f"{str(m.get('articleType'))[:7]}/{str(m.get('gender'))[:1]}/{str(m.get('baseColour'))[:6]}", fill="black")
            sheet.save(sheets / f"{task}_{k}_{cid}.jpg", quality=85)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
