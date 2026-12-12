"""So sánh vit-1 và vit-2 trên cùng test_gallery (N=1.290), cùng truy vấn, top_k=10.
- vit-1: bản sao tạm của config.yaml.bak_vit1 trong scratchpad + index/_backup_vit1/test_gallery (chỉ đọc)
- vit-2: config.yaml + index/test_gallery hiện tại (chỉ đọc)
Không ghi vào checkpoint/index/config. Kết quả: reports/compare_vit1_vit2/{t2i,cir,i2i}.csv + raw.json"""
import csv, gc, json, os, shutil, statistics, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(sys.argv[1]).resolve()
SCR = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "compare_vit1_vit2"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from app.engine_service import AppSearchService  # noqa

cfg_v1 = SCR / "config_vit1_tmp.yaml"
shutil.copyfile(ROOT / "config.yaml.bak_vit1", cfg_v1)
SETUPS = {"vit-1": (str(cfg_v1), str(ROOT / "index/_backup_vit1/test_gallery")),
          "vit-2": (str(ROOT / "config.yaml"), str(ROOT / "index/test_gallery"))}

# (câu, dạng, loại đích (tập), giới đích, màu đích)
T2I = [
    ("áo sơ mi nam màu xanh dương", "có dấu", {"Shirts"}, "Men", "Blue"),
    ("ao so mi nam mau xanh", "không dấu", {"Shirts"}, "Men", "Blue"),
    ("giày thể thao chạy bộ nam màu đen", "có dấu", {"Sports Shoes"}, "Men", "Black"),
    ("dam da hoi nu mau do sang trong", "không dấu", {"Dresses"}, "Women", "Red"),
    ("túi đeo chéo nam đựng ipad", "có dấu, ngoài lexicon", {"Messenger Bag", "Laptop Bag", "Handbags"}, "Men", None),
    ("quan tay nu mau den", "không dấu", {"Trousers"}, "Women", "Black"),
    ("đồng hồ nam dây da", "có dấu", {"Watches"}, "Men", None),
    ("dep quai hau nam", "không dấu, ngoài lexicon", {"Sandals", "Sports Sandals"}, "Men", None),
    ("áo thun nữ màu trắng", "có dấu", {"Tshirts"}, "Women", "White"),
    ("quan jean nam xanh", "không dấu", {"Jeans"}, "Men", "Blue"),
    ("balo du lịch màu đen", "có dấu, ngoài lexicon", {"Backpacks"}, None, "Black"),
    ("ví da nữ màu nâu", "có dấu", {"Wallets"}, "Women", "Brown"),
]
pairs_all = json.load(open(ROOT / "eval/cir_eval_test.json", encoding="utf-8"))["pairs"]
CIR, seen = [], set()
for kind, k in (("baseColour", 3), ("gender", 3)):
    for p in pairs_all:
        t = p["ref_attrs"]["articleType"]
        if p["changed_attr"] == kind and t not in seen and sum(x["changed_attr"] == kind for x in CIR) < k:
            CIR.append(p); seen.add(t)


def gender_ok(g, want):
    return want is None or g == want or g == "Unisex"


def attrs_count(res, types, gender, colour):
    return (sum(r["articleType"] in types for r in res), sum(gender_ok(r["gender"], gender) for r in res),
            sum(colour is None or r["baseColour"] == colour for r in res))


raw = {}
for name, (cfg, idx) in SETUPS.items():
    svc = AppSearchService(index_dir=idx, config_path=cfg)
    man = json.load(open(Path(idx) / "manifest.json", encoding="utf-8"))["checkpoint_hash"]
    want = svc.cfg["checkpoint"]["checkpoint_hash"]
    raw[name] = {"hash_guard": {"config": want[:12], "manifest": man[:12], "ok": man == want}, "t2i": {}, "cir": {}, "i2i": {}}
    print(name, "hash guard", man == want, man[:12], flush=True)
    for _ in range(10):
        svc.search_text_to_image("áo thun nam", "cfg_v5_09", 10)
    for cfgid in ("cfg_v5_09", "cfg_v5_11"):
        for q, *_ in T2I:
            try:
                res, parsed, ms = svc.search_text_to_image(q, cfgid, 10)
                raw[name]["t2i"][f"{cfgid}|{q}"] = {"ids": [r["item_id"] for r in res], "res": [{k: r[k] for k in ("articleType", "gender", "baseColour", "cosine_score")} for r in res], "ms": ms,
                                                   "parsed": {k: v for k, v in (parsed or {}).items() if k in ("articleType", "gender", "baseColour")}}
            except Exception as e:  # ghi lỗi, không đoán
                raw[name]["t2i"][f"{cfgid}|{q}"] = {"error": f"{type(e).__name__}: {e}"}
    for cfgid in ("cir_v1_05", "cir_v1_07"):
        for p in CIR:
            key = f"{cfgid}|{p['ref_product_id']}|{p['modifier_vi']}"
            try:
                res, _, ms = svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfgid, 10, exclude_reference=True)
                raw[name]["cir"][key] = {"ids": [r["item_id"] for r in res], "res": [{k: r[k] for k in ("articleType", "gender", "baseColour", "cosine_score")} for r in res], "ms": ms}
            except Exception as e:
                raw[name]["cir"][key] = {"error": f"{type(e).__name__}: {e}"}
    rng = np.random.default_rng(42)
    for j in sorted(rng.choice(len(svc.id_map), 5, replace=False).tolist()):
        m = svc.id_map[j]
        try:
            res, ms = svc.search_image_to_image(Image.open(ROOT / m["path"].replace("\\", "/")).convert("RGB"), 11)
            res = [r for r in res if r["item_id"] != m["item_id"]][:10]
            raw[name]["i2i"][m["item_id"]] = {"ids": [r["item_id"] for r in res], "res": [{k: r[k] for k in ("articleType", "gender", "baseColour", "cosine_score")} for r in res], "ms": ms,
                                              "q": {k: m[k] for k in ("articleType", "gender", "baseColour")}}
        except Exception as e:
            raw[name]["i2i"][m["item_id"]] = {"error": f"{type(e).__name__}: {e}"}
    del svc; gc.collect(); torch.cuda.empty_cache()
cfg_v1.unlink()  # dọn bản sao tạm
json.dump(raw, open(OUT / "raw.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def row(kind, cfgid, label, dang, a, b, types, gender, colour):
    out = {"luong": kind, "cau_hinh": cfgid, "truy_van": label, "dang": dang}
    for tag, r in (("v1", a), ("v2", b)):
        if "error" in r:
            out.update({f"loi_{tag}": r["error"]}); continue
        t, g, c = attrs_count(r["res"], types, gender, colour)
        out.update({f"top10_{tag}": " ".join(r["ids"]), f"dung_loai_{tag}": t, f"dung_gioi_{tag}": g, f"dung_mau_{tag}": c,
                    f"cos_top1_{tag}": round(r["res"][0]["cosine_score"], 4) if r["res"] else None, f"ms_{tag}": round(r["ms"], 1)})
    if "error" not in a and "error" not in b:
        out["overlap10"] = len(set(a["ids"]) & set(b["ids"]))
    return out


rows = []
for cfgid in ("cfg_v5_09", "cfg_v5_11"):
    for q, dang, types, g, c in T2I:
        rows.append(row("Text→Ảnh", cfgid, q, dang, raw["vit-1"]["t2i"][f"{cfgid}|{q}"], raw["vit-2"]["t2i"][f"{cfgid}|{q}"], types, g, c))
for cfgid in ("cir_v1_05", "cir_v1_07"):
    for p in CIR:
        key = f"{cfgid}|{p['ref_product_id']}|{p['modifier_vi']}"
        ta = p["target_attrs"]
        rows.append(row("CIR Catalog", cfgid, f"#{p['ref_product_id']} ({p['ref_attrs']['articleType']}/{p['ref_attrs']['gender']}/{p['ref_attrs']['baseColour']}) + \"{p['modifier_vi']}\"",
                        "đổi màu" if p["changed_attr"] == "baseColour" else "đổi giới tính", raw["vit-1"]["cir"][key], raw["vit-2"]["cir"][key], {ta["articleType"]}, ta["gender"], ta["baseColour"]))
for iid, a in raw["vit-1"]["i2i"].items():
    b = raw["vit-2"]["i2i"][iid]
    q = (a.get("q") or b.get("q"))
    rows.append(row("Ảnh→Ảnh", "model_only", f"#{iid} ({q['articleType']}/{q['gender']}/{q['baseColour']})", "ảnh test_gallery", a, b, {q["articleType"]}, q["gender"], q["baseColour"]))

keys = []
for r in rows:
    for k in r:
        if k not in keys:
            keys.append(k)
with open(OUT / "per_query.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
json.dump({"hash_guard": {k: v["hash_guard"] for k, v in raw.items()}, "rows": rows}, open(OUT / "rows.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("XONG", len(rows))
