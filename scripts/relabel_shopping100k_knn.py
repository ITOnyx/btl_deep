"""
Gán lại LOẠI cho ảnh Shopping100k ở các thư mục gộp nhiều loại, theo láng giềng gần nhất (vector SigLIP vit-2)
trong phần kho có nhãn chuẩn (Myntra + crawl_v2 + crawl_v4). Chỉ dùng cho KHO DEMO, không phải số liệu báo cáo.

  Shirts (4_Shirts, 4_Shirts_blouses) -> Shirts / Tshirts / Tops   (thư mục có cả áo bóng đá, áo thể thao dài tay)
  Tshirts (5_T_shirts, 5_T_shirts_tops) -> Tshirts / Tops
  Sweaters (6_Jumpers)                 -> Sweaters / Sweatshirts  (thư mục gộp áo len với áo nỉ/hoodie)

Riêng 6_Jumpers: kho chuẩn chỉ có ~300 áo nỉ so với ~400 áo len + nhiều áo khác nên bầu theo láng giềng thiên về
áo len -> so cosine với VECTOR TRUNG BÌNH (tâm) của Sweatshirts và của Sweaters trong kho chuẩn, gần tâm nào lấy loại đó (lệch 0,02 về áo nỉ: duyệt mắt 28 ảnh có hiệu cos trong (-0,02; 0] thì gần như
toàn áo nỉ/hoodie; dải thấp hơn lẫn nhiều áo len). Thử phân loại bằng câu mô tả (zero-shot) bỏ sót nhiều hoodie -> không dùng.
Luật các thư mục còn lại: xét 20 láng giềng có nhãn chuẩn gần nhất; chỉ tính phiếu của các loại được phép; đổi nhãn khi loại thắng có
>= 6 phiếu và >= 60% số phiếu hợp lệ, ngược lại giữ nhãn theo thư mục. Không đổi màu, giới, vector.
Ghi: reports/shopping100k_demo/metadata.jsonl (cột articleType_folder giữ nhãn cũ) và vá id_map.json của
index/shopping100k_demo_gallery + index/reference_plus_crawl_v4_s100k_gallery (thứ tự vector giữ nguyên).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIG = ROOT / "index/reference_plus_crawl_v4_s100k_gallery"
S100K = ROOT / "index/shopping100k_demo_gallery"
META = ROOT / "reports/shopping100k_demo/metadata.jsonl"
ALLOWED = {"4_Shirts": {"Shirts", "Tshirts", "Tops"}, "4_Shirts_blouses": {"Shirts", "Tshirts", "Tops"},
           "5_T_shirts": {"Tshirts", "Tops"}, "5_T_shirts_tops": {"Tshirts", "Tops"},
           "6_Jumpers": {"Sweaters", "Sweatshirts"}}
K, MIN_VOTES, MIN_SHARE = 20, 6, 0.6
SWEAT_BIAS = 0.02


def main() -> None:
    big_map = json.load(open(BIG / "id_map.json", encoding="utf-8"))
    E_big = np.load(BIG / "image_embeddings.npy", mmap_mode="r")
    trusted = np.array([i for i, x in enumerate(big_map) if not x["item_id"].startswith("s100k_")])
    T = np.ascontiguousarray(E_big[trusted]).astype(np.float32)
    t_types = np.array([big_map[i]["articleType"] for i in trusted])

    s_map = json.load(open(S100K / "id_map.json", encoding="utf-8"))
    E_s = np.load(S100K / "image_embeddings.npy", mmap_mode="r")
    folder = [x["path"].split("/")[4] for x in s_map]
    todo = np.array([i for i, f in enumerate(folder) if f in ALLOWED])
    new_type, changes = {}, Counter()
    cent = {}
    for t in ("Sweatshirts", "Sweaters"):
        c = T[t_types == t].mean(axis=0)
        cent[t] = c / np.linalg.norm(c)
    jump = [i for i in todo if folder[i] == "6_Jumpers"]
    sims = np.asarray(E_s[jump], dtype=np.float32) @ np.stack([cent["Sweatshirts"], cent["Sweaters"]]).T
    for i, (a_, b_) in zip(jump, sims):
        if a_ > b_ - SWEAT_BIAS:
            new_type[s_map[i]["item_id"]] = "Sweatshirts"
            changes["Sweaters -> Sweatshirts"] += 1
    todo = np.array([i for i in todo if folder[i] != "6_Jumpers"])
    for a in range(0, len(todo), 2048):
        idx = todo[a:a + 2048]
        S = np.asarray(E_s[idx], dtype=np.float32) @ T.T
        top = np.argpartition(-S, K, axis=1)[:, :K]
        for row, i in enumerate(idx):
            allowed = ALLOWED[folder[i]]
            votes = Counter(t for t in t_types[top[row]] if t in allowed)
            old = s_map[i]["articleType"]
            if votes:
                t, n = votes.most_common(1)[0]
                if t != old and n >= MIN_VOTES and n / sum(votes.values()) >= MIN_SHARE:
                    new_type[s_map[i]["item_id"]] = t
                    changes[f"{old} -> {t}"] += 1
    print("đổi nhãn:", dict(changes), "/", len(todo), "ảnh xét")

    rows = [json.loads(line) for line in open(META, encoding="utf-8")]
    for r in rows:
        r.setdefault("articleType_folder", r["articleType"])
        r["articleType"] = new_type.get(r["crawl_id"], r["articleType_folder"])
        r["product_name"] = f"{r['articleType']} {r['gender']}"
    with open(META, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_id = {r["crawl_id"]: r for r in rows}
    for d in (S100K, BIG):
        m = json.load(open(d / "id_map.json", encoding="utf-8"))
        for x in m:
            r = by_id.get(x["item_id"])
            if r is not None:
                x["articleType"], x["productDisplayName"] = r["articleType"], r["product_name"]
        json.dump(m, open(d / "id_map.json", "w", encoding="utf-8"), ensure_ascii=False)
        man = json.load(open(d / "manifest.json", encoding="utf-8"))
        man["shopping100k_relabel"] = {"script": "scripts/relabel_shopping100k_knn.py", "k": K, "changes": dict(changes)}
        json.dump(man, open(d / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("đã vá id_map:", S100K.name, BIG.name)


if __name__ == "__main__":
    main()
