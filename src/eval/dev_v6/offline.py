"""Bộ đo offline (numpy thuần) tái hiện xếp hạng hiện tại + thử nghiệm phương án mới trên embedding đã cache.
Brute-force cosine thay HNSW (khác biệt nhỏ, kiểm tra ở validate). Không train, không sửa checkpoint (Luật 1)."""
import sys, json, os
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vmstub
ROOT = vmstub.ROOT
from src.serve.parser import VietnameseQueryParser, compute_soft_attribute_match
from src.serve.taxonomy import get_taxonomy, match_query_taxonomy
from src.serve.query_rewriter import restore_diacritics_for_query
from src.eval.metrics import is_item_relevant, load_gender_gt_policy

CACHE = Path(os.environ.get("DEV_V6_CACHE", ROOT / "reports" / "dev_v6" / "cache"))
CFG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
STRICT = set(load_gender_gt_policy(str(ROOT / "eval/gender_gt_policy.json"))["policies"]["hybrid"].get("strict_categories", []))

class Gal:
    def __init__(self, name):
        d = ROOT / "index" / name
        self.name = name
        self.meta = json.load(open(d / "id_map.json", encoding="utf-8"))
        E = np.load(d / "image_embeddings.npy").astype(np.float32)
        self.emb = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        self.tax = [get_taxonomy(m) for m in self.meta]
        self.idx = {str(m["item_id"]): i for i, m in enumerate(self.meta)}
        self.n = len(self.meta)

class Texts:
    def __init__(self, cache=CACHE):
        T = json.load(open(cache / "texts.json", encoding="utf-8")); E = np.load(cache / "text_emb.npy").astype(np.float32)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        self.d = {t: E[i] for i, t in enumerate(T)}
    def get(self, t): return self.d[t]

PARSER = VietnameseQueryParser()

def order_by(scores): return np.argsort(-scores, kind="stable")

def rank_model_only(q, G): return order_by(G.emb @ q)

def rank_v09(q, G, parsed, gamma=1.0, pool=100):
    cos = G.emb @ q; cand = order_by(cos)[:pool]
    sc = []
    for i in cand:
        mf = compute_soft_attribute_match(parsed, G.meta[i], gender_policy="hybrid") if parsed else 0.0
        b = gamma * (mf + (0.5 if mf >= 0.999 else 0.0)) if mf > 0 else 0.0
        sc.append(cos[i] + b)
    sc = np.array(sc); o = order_by(sc); return cand[o], sc[o]

def rank_3tier(q, G, t_dom, t_grp, t_typ, t_gen, t_col, hard=True, pool_k=None, w=None, top_k=10, exclude=None):
    w = w or CFG["domain_ranking"]["weights"]; pool_k = pool_k or CFG["domain_ranking"]["candidate_pool_k"]
    cos = G.emb @ q; full = order_by(cos); N = G.n
    steps = sorted(dict.fromkeys([pool_k, min(400, N), min(800, N), N]))
    for k in steps:
        k = min(N, max(top_k, k)); out = []
        for i in full[:k]:
            if exclude is not None and i == exclude: continue
            d, g, t = G.tax[i]
            if hard and t_dom and d != t_dom: continue
            tb = tp = cb = gb = 0.0
            if t_dom:
                if d == t_dom:
                    if t_grp:
                        if g == t_grp:
                            if t_typ:
                                if t == t_typ: tb += w.get("type_match_bonus", .5)
                                else: tp += w.get("type_mismatch_penalty", .1)
                        else: tp += w.get("group_mismatch_penalty", .8)
                else: tp += w.get("domain_mismatch_penalty", 2.0)
            m = G.meta[i]
            if t_col and m.get("baseColour") == t_col: cb += w.get("color_match_bonus", .4)
            if t_gen:
                cg = m.get("gender")
                if cg == t_gen: gb += w.get("gender_match_bonus", .2)
                elif cg == "Unisex": gb += w.get("gender_match_bonus", .2) * .5
                else: gb -= w.get("gender_mismatch_penalty", .2)
            out.append((i, cos[i] + tb - tp + cb + gb))
        if len(out) >= top_k or not hard or not t_dom or k >= N: break
    out.sort(key=lambda x: -x[1]); return np.array([o[0] for o in out]), np.array([o[1] for o in out])

def rank_v10(q, G, query_text, parsed):
    tm = match_query_taxonomy(query_text, parsed)
    col = parsed.get("baseColour", [None])[0] if parsed.get("baseColour") else None
    return rank_3tier(q, G, tm["domain"], tm["group"], tm["articleType"], parsed.get("gender"), col, hard=tm["domain"] is not None)

def relevant_mask(spec, G):
    return np.array([is_item_relevant(spec, m, "hybrid", STRICT) for m in G.meta])

def metrics_from_order(order, relmask, K=100):
    tot = int(relmask.sum())
    if tot == 0: return None
    rels = relmask[order[:K]].astype(int)
    hits = np.cumsum(rels); prec = hits / (np.arange(len(rels)) + 1)
    ap = float((prec * rels).sum() / tot)
    return {"r1": float(rels[:1].any()), "r5": float(rels[:5].any()), "r10": float(rels[:10].any()), "ap": ap, "tot": tot}

def summarize(rows):
    rows = [r for r in rows if r]; 
    if not rows: return {}
    return {"n": len(rows), **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("r1", "r5", "r10", "ap")}}

def load_queries(kind):
    def L(p):
        d = json.load(open(ROOT / p, encoding="utf-8")); return d if isinstance(d, list) else d.get("queries") or d.get("pairs")
    if kind == "hand": return L("eval/handwritten_queries.json"), "test_gallery"
    if kind == "val_a": return L("eval/val_queries_a_synthetic.json"), "val_gallery"
    if kind == "val_b": return L("eval/val_queries_b_synth.json"), "val_gallery"
    if kind == "val_h": return L("eval/val_queries_b_human_v4.validated.json"), "val_gallery"
    raise KeyError(kind)
