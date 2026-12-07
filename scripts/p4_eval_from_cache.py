"""
Pha 4.A / 4.C — Bước đánh giá thuần CPU từ vector .npy đã lưu + FAISS index (KHÔNG nạp mô hình).

Đọc vector truy vấn tại `index/bench_query_cache/<code>/`, kiểm tra manifest + Hash Guard khớp
index `index/bench_{fashion200k,fashioniq}_<code>/`, rồi tính chỉ số giống hệt p4_eval_bench.py:
  - Fashion200K T2I (EN/VI, full & dedup): R@1/5/10/50, mAP@10 (cả chuẩn dự án min(rel,10) và không cắt)
  - Fashion200K I2I (full & dedup): R@1/5/10/20/50, mAP@10
  - FashionIQ CIR val (dress/shirt/toptee + TB, full & dedup): img, text, sum, combiner (B1/B2),
    hai biến thể gallery bo_tham_chieu (chính) và clip4cir.

Ghi cùng định dạng với p4_eval_bench.py:
  - reports/hoan_thien/data/bench_<dataset>_<code>.json
  - reports/hoan_thien/data/bench_perquery/*.npz
  - Đo RAM đỉnh (0,5 s) vào reports/hoan_thien/data/bench_ram_4a.json.

Dùng:
  .venv_siglip2/Scripts/python.exe scripts/p4_eval_from_cache.py --codes B1 B0 B2 B3
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.query_cache import (  # noqa: E402
    CACHE_ROOT,
    RamMonitor,
    get_git_head,
    load_manifest,
    load_validated_entry,
    sha256_file,
)
from src.eval.metrics import compute_average_precision, compute_recall_at_k  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
PERQ = DATA / "bench_perquery"
RAM_OUT = DATA / "bench_ram_4a.json"

EXPECTED_CHECKPOINT_HASH = {
    "B0": None,
    "B1": "2a67b15f4f0d8288de652247dbc5da731ef27a33e4d7c859fa584a772183bb5a",
    "B2": "5ceac0189763ea383f4abbb7d47aacdb4232dc61941b9e91f16439039cd22111",
    "B3": None,
    "B4": "4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e",
}


def load_index(d: pathlib.Path, dataset: str, code: str):
    man = json.load(open(d / "manifest.json", encoding="utf-8"))
    exp_ckpt = EXPECTED_CHECKPOINT_HASH[code]
    if exp_ckpt is not None and man["checkpoint_hash"] != exp_ckpt:
        raise ValueError(f"Hash Guard ({d}): {man['checkpoint_hash']} != {exp_ckpt}")
    idmap = json.load(open(d / "id_map.json", encoding="utf-8"))
    if not (P.BENCH / dataset / "leakage.csv").exists():
        raise SystemExit(f"Chưa có data/public_benchmarks/{dataset}/leakage.csv")
    lk = P._leaked(dataset)
    for it in idmap:
        rel = it["item_id"] if dataset == "fashion200k" else f"images/{it['item_id']}.jpg"
        it["leak"] = rel in lk
    emb = np.load(d / "image_embeddings.npy")
    hn = FaissHNSWIndex.load(d / "faiss_hnsw.bin", ef_search=man["hnsw_params"]["ef_search"])
    assert hn.ntotal == len(idmap) == len(emb)
    return man, idmap, emb, hn


def search(
    hn: FaissHNSWIndex,
    q: np.ndarray,
    k: int,
    excludes: list[set[int]] | None,
    global_ex: set[int],
) -> list[list[int]]:
    extra = max((len(e) for e in excludes), default=0) if excludes else 0
    kk = k + extra + len(global_ex)
    _, I = hn.search(np.ascontiguousarray(q, dtype=np.float32), top_k=kk)
    out = []
    for j, row in enumerate(I):
        ex = (excludes[j] if excludes else set()) | global_ex
        out.append([int(i) for i in row if i >= 0 and int(i) not in ex][:k])
    return out


def metrics_for(
    ranked: list[list[int]],
    relevant: list[list[int]],
    ks=(1, 5, 10, 20, 50),
) -> dict[str, np.ndarray]:
    m = {f"r@{k}": np.zeros(len(ranked)) for k in ks}
    m["ap@10"] = np.zeros(len(ranked))
    m["ap@10_full_rel"] = np.zeros(len(ranked))
    for j, (r, rel) in enumerate(zip(ranked, relevant)):
        rs = set(rel)
        hits = [1 if i in rs else 0 for i in r]
        for k in ks:
            m[f"r@{k}"][j] = compute_recall_at_k(hits, k)
        if rs:
            m["ap@10"][j] = compute_average_precision(hits[:10], total_relevant=min(len(rs), 10))
            m["ap@10_full_rel"][j] = compute_average_precision(hits[:10], total_relevant=len(rs))
    return m


def save_perq(name: str, qids: list[str], m: dict, ranked: list[list[int]], perq_dir: pathlib.Path = PERQ) -> None:
    perq_dir.mkdir(parents=True, exist_ok=True)
    top10 = np.full((len(ranked), 10), -1, dtype=np.int32)
    for j, r in enumerate(ranked):
        top10[j, :len(r[:10])] = r[:10]
    np.savez_compressed(
        perq_dir / f"{name}.npz",
        qids=np.array(qids),
        top10=top10,
        **{k.replace("@", "_at_"): v for k, v in m.items()},
    )


def summarize(m: dict) -> dict:
    return {k: round(float(v.mean()), 4) for k, v in m.items()} | {"n_queries": int(len(next(iter(m.values()))))}


def load_translations(dataset: str) -> dict[str, str]:
    p = DATA / f"bench_translations_{dataset}.json"
    return json.load(open(p, encoding="utf-8"))["translations"] if p.exists() else {}


def _rel(p: pathlib.Path) -> str:
    """Đường dẫn tương đối theo ROOT nếu nằm trong dự án, ngược lại giữ đường dẫn tuyệt đối."""
    try:
        return str(p.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def eval_f200k(
    code: str,
    langs: list[str],
    cache_dir: pathlib.Path,
    res: dict,
    save,
    force: bool,
    index_root: pathlib.Path = ROOT / "index",
    perq_dir: pathlib.Path = PERQ,
) -> dict:
    idx_path = index_root / f"bench_fashion200k_{code}"
    man, idmap, emb, hn = load_index(idx_path, "fashion200k", code)
    tr = load_translations("fashion200k")
    leaked = {it["idx"] for it in idmap if it.get("leak")}
    res.update({"index": _rel(idx_path), "n_gallery": len(idmap), "n_leak": len(leaked)})

    qs_full = P.fashion200k_t2i(idmap, drop_leak=False)
    full_vecs: dict[str, tuple[np.ndarray, dict[str, int]]] = {}
    for lang in langs:
        texts_f = [q["text_en"] if lang == "en" else tr.get(q["text_en"]) for q in qs_full]
        keep_f = [j for j, t in enumerate(texts_f) if t]
        qids_f = [qs_full[j]["qid"] for j in keep_f]
        txts_f = [texts_f[j] for j in keep_f]
        vecs = load_validated_entry(
            cache_dir,
            f"f200k_t2i_{lang}",
            expected_code=code,
            expected_checkpoint_hash=man["checkpoint_hash"],
            expected_qids=qids_f,
            expected_texts=txts_f,
            expected_lang=lang,
        )
        en_to_row = {qs_full[j]["text_en"]: idx_pos for idx_pos, j in enumerate(keep_f)}
        full_vecs[lang] = (vecs, en_to_row)

    variants = ["full"] + (["dedup"] if leaked else [])
    for var in variants:
        gex = leaked if var == "dedup" else set()
        qs = qs_full if var == "full" else P.fashion200k_t2i(idmap, drop_leak=True)
        for lang in langs:
            key = f"t2i__{lang}__{var}"
            if key in res and not force:
                print(code, "t2i", lang, var, "đã có — bỏ qua", flush=True)
                continue
            vecs_all, en_to_row = full_vecs[lang]
            keep = [j for j, q in enumerate(qs) if q["text_en"] in en_to_row]
            rows = [en_to_row[qs[j]["text_en"]] for j in keep]
            qv = vecs_all[rows]
            ranked = search(hn, qv, 50, None, gex)
            m = metrics_for(ranked, [qs[j]["relevant"] for j in keep], ks=(1, 5, 10, 50))
            save_perq(f"fashion200k__t2i__{code}__{lang}__{var}", [qs[j]["qid"] for j in keep], m, ranked, perq_dir=perq_dir)
            res[key] = summarize(m)
            print(code, "t2i", lang, var, res[key], flush=True)
            save()

        i2i_key = f"i2i__{var}"
        if i2i_key in res and not force:
            print(code, "i2i", var, "đã có — bỏ qua", flush=True)
            continue
        qi = P.fashion200k_i2i(idmap, drop_leak=(var == "dedup"))
        ranked = search(hn, emb[[q["query_idx"] for q in qi]], 50, [set(q["exclude"]) for q in qi], gex)
        m = metrics_for(ranked, [q["relevant"] for q in qi], ks=(1, 5, 10, 20, 50))
        save_perq(f"fashion200k__i2i__{code}__img__{var}", [q["qid"] for q in qi], m, ranked, perq_dir=perq_dir)
        res[i2i_key] = summarize(m) | {"n_products": len({q["product_id"] for q in qi})}
        print(code, "i2i", var, res[i2i_key], flush=True)
        save()
    return res


def eval_fiq(
    code: str,
    langs: list[str],
    cache_dir: pathlib.Path,
    res: dict,
    save,
    force: bool,
    index_root: pathlib.Path = ROOT / "index",
    perq_dir: pathlib.Path = PERQ,
) -> dict:
    tr = load_translations("fashioniq")
    fiq_root = index_root / f"bench_fashioniq_{code}"
    idx = {c: load_index(fiq_root / c, "fashioniq", code) for c in P.FIQ_CATS}
    gal = {c: idx[c][1] for c in P.FIQ_CATS}
    res["index"] = f"{_rel(fiq_root)}/<loại>"
    any_leak = any(it.get("leak") for c in P.FIQ_CATS for it in gal[c])
    has_combiner = EXPECTED_CHECKPOINT_HASH[code] is not None
    methods = ["img", "text", "sum"] + (["combiner"] if has_combiner else [])

    # Nạp và xác thực trước toàn bộ vector truy vấn (full) cho cả 3 loại & ngôn ngữ
    cir_full = P.fashioniq_cir(gal, drop_leak=False)
    cached_txt: dict[tuple[str, str], tuple[np.ndarray, dict[str, int]]] = {}
    cached_cmb: dict[tuple[str, str], tuple[np.ndarray, dict[str, int]]] = {}
    for c in P.FIQ_CATS:
        man_c = idx[c][0]
        gal_man_sha = sha256_file(fiq_root / c / "manifest.json")
        qs_c = cir_full[c]["queries"]
        for lang in langs:
            texts_f = [q["text_en"] if lang == "en" else tr.get(q["text_en"]) for q in qs_c]
            keep_f = [j for j, t in enumerate(texts_f) if t]
            qids_f = [qs_c[j]["qid"] for j in keep_f]
            txts_f = [texts_f[j] for j in keep_f]
            tv = load_validated_entry(
                cache_dir,
                f"fiq_{c}_{lang}",
                expected_code=code,
                expected_checkpoint_hash=man_c["checkpoint_hash"],
                expected_qids=qids_f,
                expected_texts=txts_f,
                expected_lang=lang,
            )
            qid_to_row = {qid: pos for pos, qid in enumerate(qids_f)}
            cached_txt[(c, lang)] = (tv, qid_to_row)
            if has_combiner:
                cv = load_validated_entry(
                    cache_dir,
                    f"fiq_{c}_combiner_{lang}",
                    expected_code=code,
                    expected_checkpoint_hash=man_c["checkpoint_hash"],
                    expected_qids=qids_f,
                    expected_texts=txts_f,
                    expected_lang=lang,
                    expected_gallery_manifest_sha256=gal_man_sha,
                )
                cached_cmb[(c, lang)] = (cv, qid_to_row)

    for var in ["full"] + (["dedup"] if any_leak else []):
        cir = cir_full if var == "full" else P.fashioniq_cir(gal, drop_leak=True)
        res[f"pairs__{var}"] = {
            c: {k: cir[c][k] for k in ("n_pairs_total", "n_pairs_kept", "dropped")} for c in P.FIQ_CATS
        }
        for lang in langs:
            for meth in methods:
                if meth == "img" and lang != langs[0]:
                    continue
                for gv in ("bo_tham_chieu", "clip4cir"):
                    lg = lang if meth != "img" else "na"
                    key = f"cir__{meth}__{lg}__{gv}__{var}"
                    if key in res and not force:
                        continue
                    per_cat = {}
                    for c in P.FIQ_CATS:
                        _, idmap, emb, hn = idx[c]
                        gex = {it["idx"] for it in idmap if it.get("leak")} if var == "dedup" else set()
                        qs = cir[c]["queries"]
                        if meth == "img":
                            qs_k = qs
                            qv = emb[[q["ref_idx"] for q in qs_k]]
                        else:
                            tv_all, qmap = cached_txt[(c, lang)]
                            qs_k = [q for q in qs if q["qid"] in qmap]
                            rows = [qmap[q["qid"]] for q in qs_k]
                            if meth == "text":
                                qv = tv_all[rows]
                            elif meth == "sum":
                                iv = emb[[q["ref_idx"] for q in qs_k]]
                                qv = l2n(iv + tv_all[rows])
                            elif meth == "combiner":
                                cv_all, cmap = cached_cmb[(c, lang)]
                                qv = cv_all[[cmap[q["qid"]] for q in qs_k]]
                            else:
                                raise ValueError(meth)
                        ex = [{q["ref_idx"]} for q in qs_k] if gv == "bo_tham_chieu" else None
                        ranked = search(hn, qv, 50, ex, gex)
                        m = metrics_for(ranked, [[q["target_idx"]] for q in qs_k], ks=(1, 10, 50))
                        save_perq(f"fashioniq__{c}__{code}__{lg}__{meth}__{gv}__{var}", [q["qid"] for q in qs_k], m, ranked, perq_dir=perq_dir)
                        per_cat[c] = summarize(m)
                    avg = {k: round(float(np.mean([per_cat[c][k] for c in P.FIQ_CATS])), 4) for k in ("r@10", "r@50")}
                    res[key] = {"per_category": per_cat, "avg": avg}
                    print(code, key, avg, flush=True)
                    save()
    return res


def _resolve(p: pathlib.Path | None, default: pathlib.Path) -> pathlib.Path:
    if p is None:
        return default
    return p if p.is_absolute() else ROOT / p


def run_one(
    code: str,
    dataset: str,
    langs: list[str],
    force: bool,
    index_root: pathlib.Path = ROOT / "index",
    cache_root: pathlib.Path = CACHE_ROOT,
    out_dir: pathlib.Path = DATA,
    perq_dir: pathlib.Path = PERQ,
) -> dict:
    cache_dir = cache_root / code
    qman = load_manifest(cache_dir)
    if qman is None:
        raise SystemExit(f"Thiếu query cache cho {code}: chạy scripts/p4_encode_queries.py --code {code} trước")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"bench_{dataset}_{code}.json"
    res = json.load(open(out, encoding="utf-8")) if (out.exists() and not force) else {}
    if res.get("complete") and not force:
        print(out.name, "đã xong — bỏ qua", flush=True)
        return res
    res["complete"] = False

    def save():
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    t0 = time.time()
    if dataset == "fashion200k":
        eval_f200k(code, langs, cache_dir, res, save, force, index_root=index_root, perq_dir=perq_dir)
    else:
        eval_fiq(code, langs, cache_dir, res, save, force, index_root=index_root, perq_dir=perq_dir)
    res["encoder"] = qman.get("encoder", {"code": code})
    res["eval_mode"] = "decoupled_from_cache (không nạp mô hình)"
    res["query_cache_dir"] = _rel(cache_dir)
    res["commit"] = get_git_head(ROOT)
    res["seed"] = 42
    res["python"] = sys.executable
    res["run_at"] = dt.datetime.now().isoformat(timespec="seconds")
    res["seconds_last_run"] = round(time.time() - t0, 1)
    res["complete"] = True
    save()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="+", required=True, choices=["B0", "B1", "B2", "B3", "B4"])
    ap.add_argument("--datasets", nargs="+", default=["fashion200k", "fashioniq"], choices=["fashion200k", "fashioniq"])
    ap.add_argument("--langs", nargs="+", default=["en", "vi"])
    ap.add_argument("--index-root", type=pathlib.Path, default=None)
    ap.add_argument("--cache-root", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--perq-dir", type=pathlib.Path, default=None)
    ap.add_argument("--ram-out", type=pathlib.Path, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    index_root = _resolve(a.index_root, ROOT / "index")
    cache_root = _resolve(a.cache_root, CACHE_ROOT)
    out_dir = _resolve(a.out_dir, DATA)
    perq_dir = _resolve(a.perq_dir, PERQ)
    ram_out = _resolve(a.ram_out, RAM_OUT)

    ram = RamMonitor(interval_s=0.5).start()
    t0 = time.time()
    for code in a.codes:
        for ds in a.datasets:
            run_one(code, ds, a.langs, a.force, index_root=index_root, cache_root=cache_root, out_dir=out_dir, perq_dir=perq_dir)
    elapsed = round(time.time() - t0, 2)
    ram_stats = ram.stop()

    ram_out.parent.mkdir(parents=True, exist_ok=True)
    all_ram = json.load(open(ram_out, encoding="utf-8")) if ram_out.exists() else {}
    rec_key = "eval__" + "_".join(a.codes)
    all_ram[rec_key] = {
        "step": "eval_from_cache",
        "codes": a.codes,
        "datasets": a.datasets,
        "loaded_model": False,
        "seconds": elapsed,
        "python": sys.executable,
        "ram": ram_stats,
        "measured_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    ram_out.write_text(json.dumps(all_ram, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"DONE eval {a.codes} ({elapsed}s): peak_ws={ram_stats['peak_sampled_gb']['working_set']} GB "
        f"(OS={ram_stats.get('peak_os_gb', {}).get('PeakWorkingSetSize')} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
