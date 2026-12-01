"""
Chia crawl_v2 (10.057 ảnh, index/crawl_v2_gallery) thành DEV 30% / TEST 70% theo SẢN PHẨM, KHÔNG cần GPU.

Vì sao: crawl_v2 đã bị xem kết quả và sửa code nhiều lần (vit2_sau_sua*, after_fix_vay) nên toàn bộ là DEV.
Phần 70% vẫn gọi là "test crawl_v2" nhưng chỉ là tham khảo phụ; test chính thức ngoài miền là crawl_v3.

- Nhãn: chấm lại bằng TaxonomyMapperV3 (sửa lỗi "trai"⊂"Straight"/"lưỡi trai"/"ngọc trai", "nhẫn"⊂"nhanh",
  "Đồng hồ" -> màu Bronze). Ảnh không còn loại/giới hợp lệ -> label_status = needs_review (giữ trong gallery
  làm nhiễu, không dùng làm truy vấn). Ghi lý do sửa vào trường label_fix.
- Gom nhóm "mẫu sản phẩm" = thương hiệu + tên đã bỏ màu/mã số -> mọi biến thể màu của một mẫu cùng về một phía.
- Phân tầng theo (thương hiệu, articleType); seed 42.
- Vector lấy lại từ index/crawl_v2_gallery/image_embeddings.npy (cùng checkpoint), dựng HNSW riêng cho từng phần.

Ghi: index/crawl_v2_dev_gallery/, index/crawl_v2_test_gallery/, eval/crawl_v2_dev_split.json,
     eval/crawl_v2_test_split.json, eval/crawl_v2_split.sha256, reports/crawl_v2_split/report.md
Không sửa index/crawl_v2_gallery hay reports/crawl_v2/metadata.jsonl (bộ cũ giữ nguyên byte).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.crawl.scrapers import SOURCE_DEFAULTS  # noqa: E402
from src.crawl.taxonomy_mapper import _strip_accents  # noqa: E402
from src.crawl.taxonomy_mapper_v3 import TaxonomyMapperV3  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

SRC = ROOT / "index" / "crawl_v2_gallery"
META = ROOT / "reports" / "crawl_v2" / "metadata.jsonl"
RAW = ROOT / "data" / "crawl_v2" / "raw_crawled.jsonl"
REP = ROOT / "reports" / "crawl_v2_split"
SITE_DEFAULT = {v["brand"]: v.get("default_gender", "") for v in SOURCE_DEFAULTS.values()}
SITE_DEFAULT.update({"IVY moda": "", "Juno": "Women", "Coolmate": "Men", "MIA.vn": "Unisex"})

_COLOUR_WORDS = r"(den|trang|xam|xanh|navy|be|kem|nau|do|vang|hong|tim|cam|kaki|bac|reu|bo|ghi|black|white|grey|gray|blue|green|red|pink|brown|beige|cream|yellow|purple|orange|silver|gold|dam|nhat|dat|sua|ngoc|duong|la)"


def family_key(brand: str, name: str) -> str:
    t = _strip_accents((name or "").lower())
    # Mã mẫu: giữ chữ cái + dãy số đầu (HSM014900REU -> hsm014900, ALS2110Z -> als2110), bỏ hậu tố màu/size.
    t = re.sub(r"\b([a-z-]*\d+(?:[a-z]+\d+)?)[\w.-]*\b", lambda mm: f" {mm.group(1).replace('-', '')} ", t)
    t = re.sub(rf"\b(mau\s+)?{_COLOUR_WORDS}\b", " ", t)  # từ chỉ màu
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return f"{brand}|{' '.join(t.split())}"


def relabel(m: TaxonomyMapperV3, it: dict, raw: dict) -> dict:
    cat, name = raw.get("category_raw", ""), it["productDisplayName"]
    fixes = []
    art, _ = m.map_category(cat, name)
    if not art:
        art = it["articleType"] if it["articleType"] not in ("", "needs_review") else ""
    if art != it["articleType"]:
        fixes.append(f"articleType {it['articleType']}->{art or 'needs_review'}")

    old_g = it["gender"]
    detected = m.map_gender(cat, name, site_default_gender="")
    if detected:
        g = detected
    elif old_g in ("Boys", "Girls"):  # lỗi chuỗi con "trai"/"gái" của mapper cũ
        g = SITE_DEFAULT.get(it["brand"], "")
    else:
        g = old_g
    if g != old_g:
        fixes.append(f"gender {old_g}->{g or 'needs_review'}")

    col = it["baseColour"]
    if col == "Bronze" and re.search(r"đồng\s*hồ", name, re.I):
        new_col = m.map_color("", name)
        if new_col != "Bronze":
            fixes.append(f"baseColour Bronze->{new_col or '(trống)'}")
            col = new_col
    out = {**it, "articleType": art or "needs_review", "gender": g or "needs_review", "baseColour": col,
           "label_fix": "; ".join(fixes)}
    out["label_status"] = "ok" if (art and g) else "needs_review"
    return out


def build_gallery(name: str, items: list, E_all: np.ndarray, ckpt_hash: str, commit: str) -> Path:
    out = ROOT / "index" / name
    out.mkdir(parents=True, exist_ok=True)
    E = E_all[[it["idx"] for it in items]].astype(np.float32)
    id_map = [{**it, "idx": i, "split": name.replace("_gallery", "")} for i, it in enumerate(items)]
    np.save(out / "image_embeddings.npy", E)
    json.dump(id_map, open(out / "id_map.json", "w", encoding="utf-8"), ensure_ascii=False)
    idx = FaissHNSWIndex(dim=E.shape[1], M=32, ef_construction=200, ef_search=128)
    idx.add(E.copy())
    idx.save(out / "faiss_hnsw.bin")
    manifest = {
        "gallery_type": f"external_out_of_domain_{name.replace('_gallery', '')}",
        "checkpoint_hash": ckpt_hash,
        "derived_from": "index/crawl_v2_gallery (cùng vector, tách theo eval/crawl_v2_*_split.json)",
        "source_embeddings_sha256": hashlib.sha256((SRC / "image_embeddings.npy").read_bytes()).hexdigest(),
        "labels": "TaxonomyMapperV3 (xem trường label_fix)",
        "n_vectors": int(E.shape[0]), "embedding_dim": int(E.shape[1]),
        "hnsw_params": {"type": "IndexHNSWFlat", "M": 32, "ef_construction": 200, "ef_search": 128, "metric": "inner_product"},
        "commit_hash": commit, "seed": 42, "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "files": {"embeddings": "image_embeddings.npy", "id_map": "id_map.json", "index_bin": "faiss_hnsw.bin"},
    }
    json.dump(manifest, open(out / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return out


def main() -> None:
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    sp = cfg["crawl_v3"]["crawl_v2_split"]
    src_manifest = json.load(open(SRC / "manifest.json", encoding="utf-8"))
    ckpt_hash = cfg["checkpoint"]["checkpoint_hash"]
    if src_manifest["checkpoint_hash"] != ckpt_hash:
        raise SystemExit("index/crawl_v2_gallery không cùng checkpoint với config.yaml — dừng.")
    items = json.load(open(SRC / "id_map.json", encoding="utf-8"))
    E_all = np.load(SRC / "image_embeddings.npy")
    assert len(items) == E_all.shape[0]
    raw = {r["crawl_id"]: r for r in map(json.loads, open(RAW, encoding="utf-8")) if r.get("crawl_id")}

    m = TaxonomyMapperV3()
    items = [relabel(m, it, raw.get(it["item_id"], {})) for it in items]

    fam = defaultdict(list)
    for it in items:
        fam[family_key(it["brand"], it["productDisplayName"])].append(it)
    strata = defaultdict(list)
    for key, members in fam.items():
        top_type = Counter(x["articleType"] for x in members).most_common(1)[0][0]
        strata[(members[0]["brand"], top_type)].append(key)

    rng = random.Random(int(cfg.get("seed", 42)))
    dev_keys = set()
    for s in sorted(strata):
        keys = sorted(strata[s])
        rng.shuffle(keys)
        total = sum(len(fam[k]) for k in keys)
        got = 0
        for k in keys:
            if got >= sp["dev_fraction"] * total:
                break
            dev_keys.add(k)
            got += len(fam[k])

    dev = sorted([it for k in dev_keys for it in fam[k]], key=lambda x: x["item_id"])
    test = sorted([it for k in fam if k not in dev_keys for it in fam[k]], key=lambda x: x["item_id"])
    assert not ({x["item_id"] for x in dev} & {x["item_id"] for x in test})

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    build_gallery("crawl_v2_dev_gallery", dev, E_all, ckpt_hash, commit)
    build_gallery("crawl_v2_test_gallery", test, E_all, ckpt_hash, commit)

    lists = {sp["dev_list_path"]: [x["item_id"] for x in dev], sp["test_list_path"]: [x["item_id"] for x in test]}
    sha_lines = []
    for rel, ids in lists.items():
        p = ROOT / rel
        p.write_text(json.dumps(ids, indent=0), encoding="utf-8")
        sha_lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {Path(rel).name}")
    (ROOT / "eval" / "crawl_v2_split.sha256").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    # ---- báo cáo
    REP.mkdir(parents=True, exist_ok=True)
    fixes = Counter()
    for it in items:
        for f in filter(None, it["label_fix"].split("; ")):
            fixes[f.split(" ")[0]] += 1
    fix_detail = Counter(f for it in items for f in filter(None, it["label_fix"].split("; ")))
    lines = [
        "# Chia crawl_v2 thành dev / test (theo mẫu sản phẩm)", "",
        f"- Nguồn: `index/crawl_v2_gallery` ({len(items):,} ảnh). Phân tầng theo (thương hiệu, loại); seed 42.",
        f"- Nhóm mẫu sản phẩm: {len(fam):,} nhóm (biến thể màu của cùng một mẫu luôn cùng phía).",
        f"- **Dev:** {len(dev):,} ảnh ({len(dev) / len(items):.1%}) — `index/crawl_v2_dev_gallery`, `{sp['dev_list_path']}`",
        f"- **Test (tham khảo):** {len(test):,} ảnh ({len(test) / len(items):.1%}) — `index/crawl_v2_test_gallery`, `{sp['test_list_path']}`",
        "- Lưu ý: crawl_v2 đã được xem kết quả khi sửa code, nên phần test 70% vẫn có thể lạc quan. "
        "Test chính thức ngoài miền là crawl_v3.", "",
        "## Sửa nhãn bằng TaxonomyMapperV3", "",
        f"- Số ảnh có ít nhất một nhãn được sửa: **{sum(1 for it in items if it['label_fix']):,}** "
        f"(articleType {fixes['articleType']}, gender {fixes['gender']}, baseColour {fixes['baseColour']}).",
        f"- Ảnh chuyển sang `needs_review` (không dùng làm truy vấn): {sum(it['label_status'] != 'ok' for it in items):,}.", "",
        "| Sửa | Số ảnh |", "|---|---:|",
    ] + [f"| {k} | {v} |" for k, v in fix_detail.most_common(30)] + ["",
        "## Phân bố", "", "| Thương hiệu | Dev | Test |", "|---|---:|---:|"]
    bd, bt = Counter(x["brand"] for x in dev), Counter(x["brand"] for x in test)
    lines += [f"| {b} | {bd[b]} | {bt[b]} |" for b in sorted(set(bd) | set(bt))]
    (REP / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
