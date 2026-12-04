"""
Pha 4.3–4.6 — Đánh giá Model thuần (cosine, không parser) trên benchmark công khai, một cấu hình mỗi lần chạy.

fashion200k:
  t2i  Text→Ảnh, giao thức của dự án (mô tả trùng khít), EN gốc và VI dịch. R@1/5/10/50, mAP@10.
  i2i  Ảnh→Ảnh dự phòng cho DeepFashion (cùng mã sản phẩm, bỏ ảnh truy vấn). R@1/5/10/20/50, mAP@10.
fashioniq (val):
  cir  img (chỉ ảnh), text (chỉ chữ), sum (chuẩn hóa(ảnh + chữ)), combiner (cir_combiner trong checkpoint, chỉ B1/B2).
       Hai biến thể gallery: bo_tham_chieu (chính) và clip4cir (không bỏ ảnh tham chiếu). R@10/50 từng loại.
Biến thể dữ liệu: full, và dedup (loại ảnh trùng với nguồn train theo leakage.csv) nếu có ảnh trùng.

Định nghĩa: R@K = hit@K (src.eval.metrics.compute_recall_at_k); mAP@10 = AP trên top-10 chia cho
min(số ảnh đúng, 10) (như scripts/run_crawl_v2_eval.py). Tìm kiếm: FAISS IndexHNSWFlat efSearch 128; khi cần loại
nhiều ảnh (dedup) thì lấy thêm ứng viên rồi lọc.

Dùng: python scripts/p4_eval_bench.py --code B1 --dataset fashion200k [--langs en vi]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.eval.metrics import compute_average_precision  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
PERQ = DATA / "bench_perquery"


def load_index(d: pathlib.Path, dataset: str):
    man = json.load(open(d / "manifest.json", encoding="utf-8"))
    idmap = json.load(open(d / "id_map.json", encoding="utf-8"))
    # cờ rò rỉ đọc lại từ leakage.csv lúc chạy (không dựa vào bản chép trong id_map lúc dựng index)
    lk = P._leaked(dataset)
    if not (P.BENCH / dataset / "leakage.csv").exists():
        raise SystemExit(f"Chưa có data/public_benchmarks/{dataset}/leakage.csv — chạy leakage check trước")
    for it in idmap:
        rel = it["item_id"] if dataset == "fashion200k" else f"images/{it['item_id']}.jpg"
        it["leak"] = rel in lk
    emb = np.load(d / "image_embeddings.npy")
    hn = FaissHNSWIndex.load(d / "faiss_hnsw.bin", ef_search=man["hnsw_params"]["ef_search"])
    assert hn.ntotal == len(idmap) == len(emb)
    return man, idmap, emb, hn


def search(hn: FaissHNSWIndex, q: np.ndarray, k: int, excludes: list[set[int]] | None, global_ex: set[int]) -> list[list[int]]:
    extra = max((len(e) for e in excludes), default=0) if excludes else 0
    kk = k + extra + len(global_ex)
    _, I = hn.search(np.ascontiguousarray(q, dtype=np.float32), top_k=kk)
    out = []
    for j, row in enumerate(I):
        ex = (excludes[j] if excludes else set()) | global_ex
        out.append([int(i) for i in row if i >= 0 and int(i) not in ex][:k])
    return out


def metrics_for(ranked: list[list[int]], relevant: list[list[int]], ks=(1, 5, 10, 20, 50)) -> dict[str, np.ndarray]:
    m = {f"r@{k}": np.zeros(len(ranked)) for k in ks}
    m["ap@10"] = np.zeros(len(ranked))
    for j, (r, rel) in enumerate(zip(ranked, relevant)):
        rs = set(rel)
        hits = [1 if i in rs else 0 for i in r]
        for k in ks:
            m[f"r@{k}"][j] = 1.0 if any(hits[:k]) else 0.0
        m["ap@10"][j] = compute_average_precision(hits[:10], total_relevant=min(len(rs), 10)) if rs else 0.0
    return m


def save_perq(name: str, qids: list[str], m: dict, ranked: list[list[int]]) -> None:
    PERQ.mkdir(parents=True, exist_ok=True)
    top10 = np.full((len(ranked), 10), -1, dtype=np.int32)
    for j, r in enumerate(ranked):
        top10[j, :len(r[:10])] = r[:10]
    np.savez_compressed(PERQ / f"{name}.npz", qids=np.array(qids), top10=top10, **{k.replace("@", "_at_"): v for k, v in m.items()})


def summarize(m: dict) -> dict:
    return {k: round(float(v.mean()), 4) for k, v in m.items()} | {"n_queries": int(len(next(iter(m.values()))))}


def load_translations(dataset: str) -> dict:
    p = DATA / f"bench_translations_{dataset}.json"
    return json.load(open(p, encoding="utf-8"))["translations"] if p.exists() else {}


def eval_f200k(enc: BenchEncoder, code: str, langs: list[str], res: dict, save) -> dict:
    man, idmap, emb, hn = load_index(ROOT / "index" / f"bench_fashion200k_{code}", "fashion200k")
    tr = load_translations("fashion200k")
    leaked = {it["idx"] for it in idmap if it.get("leak")}
    res.update({"index": f"index/bench_fashion200k_{code}", "n_gallery": len(idmap), "n_leak": len(leaked)})
    variants = ["full"] + (["dedup"] if leaked else [])
    for var in variants:
        gex = leaked if var == "dedup" else set()
        qs = P.fashion200k_t2i(idmap, drop_leak=(var == "dedup"))
        for lang in langs:
            if f"t2i__{lang}__{var}" in res:
                print(code, "t2i", lang, var, "đã có — bỏ qua", flush=True)
                continue
            texts = [q["text_en"] if lang == "en" else tr.get(q["text_en"]) for q in qs]
            keep = [j for j, t in enumerate(texts) if t]
            if len(keep) < len(qs):
                print(f"  [t2i {lang}] thiếu bản dịch {len(qs) - len(keep)} câu -> chỉ đo {len(keep)}", flush=True)
            qv = enc.encode_texts([texts[j] for j in keep])
            ranked = search(hn, qv, 50, None, gex)
            m = metrics_for(ranked, [qs[j]["relevant"] for j in keep], ks=(1, 5, 10, 50))
            save_perq(f"fashion200k__t2i__{code}__{lang}__{var}", [qs[j]["qid"] for j in keep], m, ranked)
            res[f"t2i__{lang}__{var}"] = summarize(m)
            print(code, "t2i", lang, var, res[f"t2i__{lang}__{var}"], flush=True)
            save()
        if f"i2i__{var}" in res:
            continue
        qi = P.fashion200k_i2i(idmap, drop_leak=(var == "dedup"))
        ranked = search(hn, emb[[q["query_idx"] for q in qi]], 50, [set(q["exclude"]) for q in qi], gex)
        m = metrics_for(ranked, [q["relevant"] for q in qi])
        save_perq(f"fashion200k__i2i__{code}__img__{var}", [q["qid"] for q in qi], m, ranked)
        res[f"i2i__{var}"] = summarize(m) | {"n_products": len({q["product_id"] for q in qi})}
        print(code, "i2i", var, res[f"i2i__{var}"], flush=True)
        save()
    return res


@torch.no_grad()
def combine(enc: BenchEncoder, img: np.ndarray, txt: np.ndarray) -> np.ndarray:
    dt_ = next(enc.model.cir_combiner.parameters()).dtype
    out = []
    for i in range(0, len(img), 256):
        a = torch.from_numpy(img[i:i + 256]).to(enc.device, dt_)
        b = torch.from_numpy(txt[i:i + 256]).to(enc.device, dt_)
        out.append(enc.model.cir_combiner(a, b).float().cpu().numpy())
    return np.concatenate(out)


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def eval_fiq(enc: BenchEncoder, code: str, langs: list[str], res: dict, save) -> dict:
    tr = load_translations("fashioniq")
    idx = {c: load_index(ROOT / "index" / f"bench_fashioniq_{code}" / c, "fashioniq") for c in P.FIQ_CATS}
    gal = {c: idx[c][1] for c in P.FIQ_CATS}
    res["index"] = f"index/bench_fashioniq_{code}/<loại>"
    any_leak = any(it.get("leak") for c in P.FIQ_CATS for it in gal[c])
    methods = ["img", "text", "sum"] + (["combiner"] if enc.spec.checkpoint else [])
    for var in ["full"] + (["dedup"] if any_leak else []):
        cir = P.fashioniq_cir(gal, drop_leak=(var == "dedup"))
        res[f"pairs__{var}"] = {c: {k: cir[c][k] for k in ("n_pairs_total", "n_pairs_kept", "dropped")} for c in P.FIQ_CATS}
        for lang in langs:
            for meth in methods:
                if meth == "img" and lang != langs[0]:
                    continue
                for gv in ("bo_tham_chieu", "clip4cir"):
                    key = f"cir__{meth}__{lang if meth != 'img' else 'na'}__{gv}__{var}"
                    if key in res:
                        continue
                    per_cat = {}
                    for c in P.FIQ_CATS:
                        man, idmap, emb, hn = idx[c]
                        gex = {it["idx"] for it in idmap if it.get("leak")} if var == "dedup" else set()
                        qs = cir[c]["queries"]
                        texts = [q["text_en"] if lang == "en" else tr.get(q["text_en"]) for q in qs]
                        keep = [j for j, t in enumerate(texts) if t] if meth != "img" else list(range(len(qs)))
                        qs = [qs[j] for j in keep]
                        iv = emb[[q["ref_idx"] for q in qs]]
                        if meth == "img":
                            qv = iv
                        else:
                            tv = enc.encode_texts([texts[j] for j in keep])
                            qv = tv if meth == "text" else l2n(iv + tv) if meth == "sum" else combine(enc, iv, tv)
                        ex = [{q["ref_idx"]} for q in qs] if gv == "bo_tham_chieu" else None
                        ranked = search(hn, qv, 50, ex, gex)
                        m = metrics_for(ranked, [[q["target_idx"]] for q in qs], ks=(1, 10, 50))
                        lg = lang if meth != "img" else "na"
                        save_perq(f"fashioniq__{c}__{code}__{lg}__{meth}__{gv}__{var}", [q["qid"] for q in qs], m, ranked)
                        per_cat[c] = summarize(m)
                    avg = {k: round(float(np.mean([per_cat[c][k] for c in P.FIQ_CATS])), 4) for k in ("r@10", "r@50")}
                    res[key] = {"per_category": per_cat, "avg": avg}
                    print(code, key, avg, flush=True)
                    save()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--dataset", required=True, choices=["fashion200k", "fashioniq"])
    ap.add_argument("--langs", nargs="+", default=["en", "vi"])
    a = ap.parse_args()
    t0 = time.time()
    out = DATA / f"bench_{a.dataset}_{a.code}.json"
    # chạy tiếp được: kết quả ghi sau mỗi hạng mục; hạng mục đã có thì bỏ qua
    res = json.load(open(out, encoding="utf-8")) if out.exists() else {}
    if res.get("complete"):
        print(out.name, "đã xong — bỏ qua")
        return
    res["complete"] = False

    def save():
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    enc = BenchEncoder(a.code)
    fn = eval_f200k if a.dataset == "fashion200k" else eval_fiq
    fn(enc, a.code, a.langs, res, save)
    res["encoder"] = enc.info()
    res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    res["seed"] = 42
    res["python"] = sys.executable
    res["transformers"] = __import__("transformers").__version__
    res["run_at"] = dt.datetime.now().isoformat(timespec="seconds")
    res["seconds_last_run"] = round(time.time() - t0, 1)
    res["complete"] = True
    save()
    enc.close()


if __name__ == "__main__":
    main()
