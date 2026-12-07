"""Ghép index/crawl_v2_gallery + crawl_v3_gallery + crawl_v4_gallery (cùng checkpoint SigLIP2) thành index/crawl_all_gallery
(15.444 ảnh thương hiệu Việt, ngoài dataset huấn luyện) cho phép thử "kho lớn hơn" (Mục 6.8). Dùng lại nguyên vector,
hồ sơ màu và nhãn của từng gallery; chỉ dựng lại HNSW (M = 32, efConstruction = 200, efSearch = 128)."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.index.faiss_index import FaissHNSWIndex
PARTS = ("crawl_v2_gallery", "crawl_v3_gallery", "crawl_v4_gallery")
OUT = ROOT / "index" / "crawl_all_gallery"
mans = [json.load(open(ROOT / "index" / g / "manifest.json", encoding="utf-8")) for g in PARTS]
hashes = {m["checkpoint_hash"] for m in mans}
assert len(hashes) == 1, hashes
E, CP, idm = [], [], []
for g in PARTS:
    d = ROOT / "index" / g
    E.append(np.load(d / "image_embeddings.npy").astype(np.float32))
    CP.append(np.load(d / "colour_profile.npy"))
    idm += json.load(open(d / "id_map.json", encoding="utf-8"))
E = np.vstack(E); CP = np.vstack(CP)
for i, m in enumerate(idm):
    m["idx"] = i
assert len({m["item_id"] for m in idm}) == len(idm) == E.shape[0] == CP.shape[0]
OUT.mkdir(parents=True, exist_ok=True)
np.save(OUT / "image_embeddings.npy", E)
np.save(OUT / "colour_profile.npy", CP)
json.dump(idm, open(OUT / "id_map.json", "w", encoding="utf-8"), ensure_ascii=False)
cpj = json.load(open(ROOT / "index" / PARTS[0] / "colour_profile.json", encoding="utf-8"))
cpj.update({"n": len(idm), "id_map_sha256": hashlib.sha256((OUT / "id_map.json").read_bytes()).hexdigest(), "merged_from": list(PARTS)})
json.dump(cpj, open(OUT / "colour_profile.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
idx = FaissHNSWIndex(dim=E.shape[1], M=32, ef_construction=200, ef_search=128)
idx.add(E / np.linalg.norm(E, axis=1, keepdims=True))
idx.save(OUT / "faiss_hnsw.bin")
man = {"gallery_type": "external_out_of_domain_crawl_all", "checkpoint_hash": hashes.pop(), "merged_from": list(PARTS),
       "n_vectors": len(idm), "embedding_dim": int(E.shape[1]),
       "hnsw_params": mans[0]["hnsw_params"], "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
       "files": {"embeddings": "image_embeddings.npy", "id_map": "id_map.json", "index_bin": "faiss_hnsw.bin"}}
json.dump(man, open(OUT / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("Xong", OUT, len(idm))
