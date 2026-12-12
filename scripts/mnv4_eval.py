"""Đánh giá MobileNetV4 phụ trợ so với cách app đang làm (chỉ cho app, không đưa vào báo cáo).

So sánh trên crawl_v2_dev (chọn ngưỡng) rồi crawl_v2_test (số cuối), ảnh âm là COCO dev/test:
  1. Cổng chặn ảnh không phải thời trang: luật cosine top-1 SigLIP2 >= 0.65 tới kho app (bỏ chính nó) và MobileNetV4.
  2. Suy luận loại/giới/màu của ảnh tải lên: bầu 5 láng giềng (giống _predict_image_taxonomy) và MobileNetV4.
Kho: reference_plus_crawl_v4_s100k_gallery (kho mặc định của app), tìm chính xác bằng numpy.
Đầu ra: reports/mnv4_eval/results.json
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.mnv4_classifier import MNV4Classifier  # noqa: E402
from src.serve.taxonomy import get_taxonomy  # noqa: E402

GALLERY = "reference_plus_crawl_v4_s100k_gallery"
COS_THR = 0.65
OUT = ROOT / "reports" / "mnv4_eval"


def siglip_embed(paths):
    import yaml
    from app.engine_service import _shared_model
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    pre, model = _shared_model(str(ROOT / cfg["paths"]["checkpoint_file"]), cfg["checkpoint"]["checkpoint_hash"], "cuda")
    embs = []
    with torch.inference_mode():
        for i in range(0, len(paths), 32):
            px = pre.preprocess_images([Image.open(ROOT / p).convert("RGB") for p in paths[i:i + 32]])
            e = model.encode_image(px.to("cuda", dtype=torch.float16)).float()
            embs.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(embs)


def knn_vote(sims_row, idx_row, id_map):
    """Giống _predict_image_taxonomy: top-5, ngưỡng top-1, bầu theo tầng."""
    if sims_row[0] < COS_THR:
        return None
    metas = [id_map[i] for i in idx_row]
    tax = [get_taxonomy(m) for m in metas]
    d = Counter(t[0] for t in tax).most_common(1)[0][0]
    g = Counter(t[1] for t in tax if t[0] == d).most_common(1)[0][0]
    t = Counter(x[2] for x in tax if x[0] == d and x[1] == g).most_common(1)[0][0]
    gens = [m.get("gender") for m in metas if m.get("gender")]
    cols = [m.get("baseColour") for m, x in zip(metas, tax) if x == (d, g, t) and m.get("baseColour")]
    return {"tax": (d, g, t), "gender": Counter(gens).most_common(1)[0][0] if gens else None,
            "colour": Counter(cols).most_common(1)[0][0] if cols else None}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(ROOT / "data/catalog/mnv4/manifest.csv", encoding="utf-8"))
            if r["split"] in ("dev", "test")]
    id_map = json.load(open(ROOT / f"index/{GALLERY}/id_map.json", encoding="utf-8"))
    G = np.load(ROOT / f"index/{GALLERY}/image_embeddings.npy").astype(np.float32)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    gal_ids = np.array([str(m.get("item_id")) for m in id_map])

    # Embedding SigLIP2 của ảnh truy vấn: crawl_v2 lấy từ index sẵn có, COCO encode mới
    q = np.zeros((len(rows), G.shape[1]), np.float32)
    for name, src in (("crawl_v2_dev_gallery_siglip2", "crawl_v2_dev"), ("crawl_v2_test_gallery", "crawl_v2_test")):
        m = json.load(open(ROOT / f"index/{name}/id_map.json", encoding="utf-8"))
        E = np.load(ROOT / f"index/{name}/image_embeddings.npy").astype(np.float32)
        pos = {x["item_id"]: k for k, x in enumerate(m)}
        for i, r in enumerate(rows):
            if r["item_id"] in pos and r["source"] == src:
                q[i] = E[pos[r["item_id"]]]
    coco_i = [i for i, r in enumerate(rows) if r["source"] == "coco"]
    q[coco_i] = siglip_embed([rows[i]["path"] for i in coco_i])
    q /= np.linalg.norm(q, axis=1, keepdims=True)

    assert (np.abs(q).sum(1) > 0).all(), "thiếu embedding truy vấn"
    # Hai kho: "app" = kho app, bỏ đúng ảnh truy vấn; "khong_crawl_v2" = bỏ mọi ảnh bộ crawl đầu tiên (ảnh thương hiệu mới)
    src_of = np.array([str(m.get("source_gallery", "")) for m in id_map])
    no_v2 = ~np.isin(src_of, ["crawl_v2_dev_gallery", "crawl_v2_test_gallery"])
    cache = OUT / "mnv4_preds.json"
    if cache.exists():
        preds = json.load(open(cache, encoding="utf-8"))
    else:
        clf = MNV4Classifier()
        preds = [clf.predict(Image.open(ROOT / "data/catalog/mnv4/cache" / f"{r['key']}.jpg")) for r in rows]
        json.dump(preds, open(cache, "w", encoding="utf-8"))
    labels_type = set(json.load(open(OUT / "mnv4_types.json", encoding="utf-8"))) if (OUT / "mnv4_types.json").exists() \
        else set(MNV4Classifier().labels["type"])
    json.dump(sorted(labels_type), open(OUT / "mnv4_types.json", "w", encoding="utf-8"))
    res = {}
    for gname, mask in (("app", None), ("khong_crawl_v2", no_v2)):
        res[gname] = evaluate(rows, q, G if mask is None else G[mask], gal_ids if mask is None else gal_ids[mask],
                              id_map if mask is None else [m for m, k in zip(id_map, mask) if k], preds, labels_type)
    json.dump(res, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for g in res:
        for sp in res[g]:
            print("==", g, sp, res[g][sp]["n_pos"], res[g][sp]["n_neg"])
            for k, v in {**res[g][sp]["cong_chan"], **res[g][sp]["thuoc_tinh"]}.items():
                print("  ", k, v)


def evaluate(rows, q, G, gal_ids, id_map, preds, labels_type):
    knn = []
    for s in range(0, len(q), 512):
        S = torch.from_numpy(q[s:s + 512]).cuda() @ torch.from_numpy(G).cuda().T
        v, ix = S.topk(6, dim=1)
        for k, (vv, ii) in enumerate(zip(v.cpu().numpy(), ix.cpu().numpy())):
            keep = gal_ids[ii] != rows[s + k]["item_id"]
            knn.append((vv[keep][:5], ii[keep][:5]))
        del S
    torch.cuda.empty_cache()
    res = {}
    for split in ("dev", "test"):
        I = [i for i, r in enumerate(rows) if r["split"] == split]
        pos = [i for i in I if rows[i]["is_fashion"] == "1"]
        neg = [i for i in I if rows[i]["is_fashion"] == "0"]

        def gate(fn):
            kept = np.mean([fn(i) for i in pos]); blocked = np.mean([not fn(i) for i in neg])
            return {"giu_anh_thoi_trang": round(float(kept), 4), "chan_anh_khac": round(float(blocked), 4),
                    "can_bang": round(float((kept + blocked) / 2), 4)}
        cos_ok = lambda i: knn[i][0][0] >= COS_THR  # noqa: E731
        g = {"cosine_0.65": gate(cos_ok)}
        for t in (0.3, 0.5, 0.7, 0.9):
            g[f"mnv4_{t}"] = gate(lambda i, t=t: preds[i]["p_fashion"] >= t)
            g[f"ca_hai_{t}"] = gate(lambda i, t=t: cos_ok(i) and preds[i]["p_fashion"] >= t)

        # Suy luận thuộc tính: chỉ ảnh thời trang có nhãn loại thuộc bộ nhãn của MobileNetV4
        lab = [i for i in pos if rows[i]["article"] in labels_type]

        def attr(fn):
            out = {}
            for lvl, name in ((0, "linh_vuc"), (1, "nhom"), (2, "loai")):
                out[name] = round(float(np.mean([(p := fn(i)) is not None and p["tax"][lvl] ==
                                                  get_taxonomy({"articleType": rows[i]["article"]})[lvl] for i in lab])), 4)
            gi = [i for i in lab if rows[i]["gender"]]
            out["gioi"] = round(float(np.mean([(p := fn(i)) is not None and p["gender"] == rows[i]["gender"] for i in gi])), 4)
            ci = [i for i in lab if rows[i]["colour"]]
            out["mau"] = round(float(np.mean([(p := fn(i)) is not None and p["colour"] == rows[i]["colour"] for i in ci])), 4)
            out["n"] = len(lab)
            return out

        knn_fn = lambda i: knn_vote(*knn[i], id_map)  # noqa: E731
        mn_fn = lambda i: {"tax": get_taxonomy({"articleType": preds[i]["type"]}),  # noqa: E731
                           "gender": preds[i]["gender"], "colour": preds[i]["colour"]}
        a = {"knn_5": attr(knn_fn), "mnv4": attr(mn_fn)}
        for t in (0.5, 0.7, 0.9):
            a[f"mnv4_neu_p>={t}_con_lai_knn"] = attr(lambda i, t=t: mn_fn(i) if preds[i]["p_type"] >= t else knn_fn(i))
        res[split] = {"cong_chan": g, "thuoc_tinh": a, "n_pos": len(pos), "n_neg": len(neg)}
    return res


if __name__ == "__main__":
    main()
