"""Cache embedding cho thử nghiệm DEV (Luật 1: không train; chỉ đọc checkpoint). Chạy trên máy có model.
Ghi vào reports/dev_v6/cache/: texts.json, text_emb.npy, cir_val_comb.npz. Seed 42."""
import sys, json, os, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUT = ROOT / "reports" / "dev_v6" / "cache"; OUT.mkdir(parents=True, exist_ok=True)
log = open(OUT / "build_cache.log", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

import torch
from app.engine_service import AppSearchService
from app.i18n_vi import COLOR_VI, GENDER_VI, ARTICLE_VI
from src.serve.query_rewriter import restore_diacritics_for_query

def jl(p):
    d = json.load(open(ROOT / p, encoding="utf-8")); return d if isinstance(d, list) else d.get("queries") or d.get("pairs")

hand = jl("eval/handwritten_queries.json")
va, vb, vh = jl("eval/val_queries_a_synthetic.json"), jl("eval/val_queries_b_synth.json"), jl("eval/val_queries_b_human_v4.validated.json")
cir = jl("eval/cir_eval_val.json")

texts = set()
for q in hand + va + vb + vh:
    texts.add(q["query"]); texts.add(restore_diacritics_for_query(q["query"]))
for p in cir:
    texts.add(p["modifier_vi"]); texts.add(restore_diacritics_for_query(p["modifier_vi"]))
for c in set(COLOR_VI.values()): texts.add(c); texts.add("màu " + c)
for g in set(GENDER_VI.values()): texts.add(g); texts.add("dành cho " + g)
for a in set(ARTICLE_VI.values()): texts.add(a.lower())
texts = sorted(t for t in texts if t)
P("so van ban can embed:", len(texts))

svc = AppSearchService(index_dir="index/val_gallery", config_path="config.yaml")
dev = svc.device; P("device", dev)
def enc(t):
    inp = svc.preprocessor.preprocess_single_text(t, device=dev)
    with torch.no_grad():
        e = svc.model.encode_text(input_ids=inp["input_ids"], attention_mask=inp.get("attention_mask"))
    return e
t0 = time.time(); embs = []
for i, t in enumerate(texts):
    embs.append(enc(t).float().cpu().numpy()[0])
    if i % 200 == 0: P(i, round(time.time() - t0, 1), "s")
E = np.vstack(embs).astype(np.float32)
P("norm min/max", float(np.linalg.norm(E, axis=1).min()), float(np.linalg.norm(E, axis=1).max()))
np.save(OUT / "text_emb.npy", E); json.dump(texts, open(OUT / "texts.json", "w", encoding="utf-8"), ensure_ascii=False)

# Đầu ra combiner hiện có cho 120 cặp CIR val (ref lấy từ val_gallery), dùng modifier thô và đã khôi phục dấu
comb_raw, comb_rest, ref_idx = [], [], []
for p in cir:
    idx = svc.item_id_to_idx[str(p["ref_product_id"])]; ref_idx.append(idx)
    ref = torch.from_numpy(svc.embeddings[idx:idx + 1]).to(dev)
    if dev == "cuda": ref = ref.half()
    for lst, txt in ((comb_raw, p["modifier_vi"]), (comb_rest, restore_diacritics_for_query(p["modifier_vi"]))):
        with torch.no_grad():
            lst.append(svc.model.cir_combiner(ref, enc(txt)).float().cpu().numpy()[0])
np.savez(OUT / "cir_val_comb.npz", comb_raw=np.vstack(comb_raw), comb_rest=np.vstack(comb_rest), ref_idx=np.array(ref_idx))
P("XONG"); open(OUT / "DONE.txt", "w").write("done")
