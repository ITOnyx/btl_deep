"""Kho sản phẩm của người bán (kho phủ): sản phẩm mới người bán đăng, tách khỏi các chỉ mục dùng để đánh giá.

- Lưu ở data/seller_store/ (đổi bằng biến môi trường FASHIONSEARCH_SELLER_STORE): items.json, embeddings.npy
  (float32, đã chuẩn hóa L2, cùng thứ tự với items.json, gồm cả sản phẩm đã gỡ), images/.
- Không bao giờ ghi vào index/ hay các gallery đánh giá: kết quả của bốn luồng tìm kiếm giữ nguyên.
- Vector ảnh được mã hóa bằng đúng bộ tiền xử lý + bộ mã hóa ảnh của AppSearchService (luồng Ảnh→Ảnh).
- Trang người mua hiện sản phẩm của kho phủ ở một hàng riêng "Sản phẩm mới từ cửa hàng" khi cosine của nó với
  câu/ảnh tìm không thấp hơn cosine thấp nhất trong danh sách ứng viên của kho chính (tức là đủ gần để vào danh
  sách đó nếu chỉ xét mô hình). Riêng câu chữ có nêu loại sản phẩm: điều kiện là đúng loại (và đúng màu, giới tính
  nếu câu nêu) theo thuộc tính người bán khai, xếp theo cosine — để sản phẩm mới không bị chìm trong kho lớn.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_LOCK = threading.Lock()
OVERLAY_MAX_SHOWN = 6
DUPLICATE_COSINE = 0.95  # ngưỡng báo "có thể trùng" khi người bán đăng (thấp hơn ngưỡng gần-trùng 0,995 của engine)


def store_root() -> Path:
    env = os.environ.get("FASHIONSEARCH_SELLER_STORE")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data" / "seller_store"


def _l2(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    return v / max(float(np.linalg.norm(v)), 1e-12)


class SellerStore:
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root else store_root()
        self.items_path = self.root / "items.json"
        self.emb_path = self.root / "embeddings.npy"
        self.images_dir = self.root / "images"

    # ---------------------------------------------------------------- đọc
    def _read(self):
        items: List[Dict[str, Any]] = []
        emb = np.zeros((0, 0), dtype=np.float32)
        if self.items_path.is_file():
            with open(self.items_path, "r", encoding="utf-8") as f:
                items = json.load(f)
        if self.emb_path.is_file():
            emb = np.load(self.emb_path).astype(np.float32)
        if items and (emb.ndim != 2 or emb.shape[0] != len(items)):
            raise RuntimeError(f"Kho người bán lệch: {len(items)} sản phẩm nhưng embeddings có shape {emb.shape}.")
        return items, emb

    def items(self, owner: Optional[str] = None, include_removed: bool = False) -> List[Dict[str, Any]]:
        items, _ = self._read()
        return [dict(it) for it in items
                if (include_removed or it.get("status") == "active") and (owner is None or it.get("owner") == owner)]

    def get(self, item_id: str) -> Optional[Dict[str, Any]]:
        for it in self._read()[0]:
            if it["item_id"] == item_id:
                return dict(it)
        return None

    def image_path(self, item: Dict[str, Any]) -> Path:
        return self.images_dir / item["image_file"]

    def is_empty(self) -> bool:
        return not any(it.get("status") == "active" for it in self._read()[0])

    # ---------------------------------------------------------------- ghi
    def _write(self, items: List[Dict[str, Any]], emb: np.ndarray) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp_e = tempfile.mkstemp(dir=self.root, prefix=".emb_", suffix=".npy")
        os.close(fd)
        fd, tmp_i = tempfile.mkstemp(dir=self.root, prefix=".items_", suffix=".json")
        try:
            np.save(tmp_e, emb.astype(np.float32))
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(items, f, ensure_ascii=False, indent=2)
            os.replace(tmp_e, self.emb_path)
            os.replace(tmp_i, self.items_path)
        finally:
            for t in (tmp_e, tmp_i):
                if os.path.exists(t):
                    os.remove(t)

    def add_item(self, owner: str, image_bytes: bytes, title: str, article_type: str, gender: str,
                 colour: str, embedding: np.ndarray, ext: str = ".jpg", price: int = 0, stock: int = 0,
                 description: str = "", shop_name: str = "") -> Dict[str, Any]:
        title = (title or "").strip()
        if not title:
            raise ValueError("Tên sản phẩm không được để trống.")
        price, stock = check_price(price), check_stock(stock)
        vec = _l2(embedding)
        with _LOCK:
            items, emb = self._read()
            n_own = sum(1 for it in items if it.get("owner") == owner)
            item_id = f"S-{owner}-{n_own + 1:04d}"
            ext = ext if ext.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
            self.images_dir.mkdir(parents=True, exist_ok=True)
            image_file = f"{item_id}{ext.lower()}"
            (self.images_dir / image_file).write_bytes(image_bytes)
            item = {"item_id": item_id, "owner": owner, "title": title[:120], "articleType": article_type or "",
                    "gender": gender or "", "baseColour": colour or "", "image_file": image_file,
                    "price": price, "stock": stock, "description": (description or "").strip()[:1000],
                    "shop_name": (shop_name or owner).strip()[:60],
                    "created_at": dt.datetime.now().isoformat(timespec="seconds"), "status": "active"}
            new_emb = vec[None, :] if emb.size == 0 else np.vstack([emb, vec[None, :]])
            self._write(items + [item], new_emb)
        return dict(item)

    def update_item(self, item_id: str, **fields: Any) -> Dict[str, Any]:
        allowed = {"title", "articleType", "gender", "baseColour", "status", "description", "price", "stock"}
        if fields.get("price") is not None:
            fields["price"] = check_price(fields["price"])
        if fields.get("stock") is not None:
            fields["stock"] = check_stock(fields["stock"])
        with _LOCK:
            items, emb = self._read()
            for it in items:
                if it["item_id"] == item_id:
                    for k, v in fields.items():
                        if k in allowed and v is not None:
                            it[k] = v if k in ("price", "stock") else str(v).strip()
                    if not it.get("title"):
                        raise ValueError("Tên sản phẩm không được để trống.")
                    self._write(items, emb)
                    return dict(it)
        raise KeyError(item_id)

    def remove_item(self, item_id: str) -> Dict[str, Any]:
        """Gỡ khỏi trang người mua (status removed); không xóa tệp ảnh."""
        return self.update_item(item_id, status="removed")

    # ---------------------------------------------------------------- tìm
    def search(self, query_vec: np.ndarray, top_k: int = 10, exclude: Sequence[str] = ()) -> List[Dict[str, Any]]:
        items, emb = self._read()
        if not items:
            return []
        # cùng thang điểm với chỉ mục chính: vector kho đã chuẩn hóa, vector truy vấn giữ nguyên như engine dùng
        sims = emb @ np.asarray(query_vec, dtype=np.float32).reshape(-1)
        out = []
        for i in np.argsort(-sims):
            it = items[int(i)]
            if it.get("status") != "active" or it["item_id"] in exclude:
                continue
            out.append({**it, "cosine_score": float(sims[int(i)]), "image_path": str(self.image_path(it)),
                        "seller_item": True, "shop_name": it.get("shop_name") or it.get("owner")})
            if len(out) >= top_k:
                break
        return out

    def embedding_of(self, item_id: str) -> Optional[np.ndarray]:
        items, emb = self._read()
        for i, it in enumerate(items):
            if it["item_id"] == item_id:
                return emb[i]
        return None


def check_price(v: Any) -> int:
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise ValueError("Giá phải là số nguyên (đồng).") from None
    if v < 0 or v > 1_000_000_000:
        raise ValueError("Giá phải từ 0 đến 1 tỷ đồng.")
    return v


def check_stock(v: Any) -> int:
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise ValueError("Tồn kho phải là số nguyên.") from None
    if v < 0 or v > 1_000_000:
        raise ValueError("Tồn kho phải từ 0 đến 1.000.000.")
    return v


def format_price(v: Any) -> str:
    try:
        v = int(v)
    except (TypeError, ValueError):
        return ""
    return f"{v:,}".replace(",", ".") + " đ" if v > 0 else "Liên hệ"


def attributes_from_text(parser: Any, text: str) -> Dict[str, Optional[str]]:
    """Đọc loại / giới tính / màu từ tên + mô tả người bán viết (cùng bộ phân tích câu tiếng Việt của luồng tìm
    bằng chữ). Trường nào câu không nêu thì None."""
    from src.serve.taxonomy import match_query_taxonomy
    text = (text or "").strip()
    if not text:
        return {"type": None, "gender": None, "colour": None}
    parsed = parser.parse(text)
    colours = parsed.get("baseColour") or [None]
    return {"type": match_query_taxonomy(text, parsed).get("articleType"), "gender": parsed.get("gender"),
            "colour": colours[0]}


# -------------------------------------------------------------------- dùng mô hình của AppSearchService
def encode_image(service: Any, image: Any) -> np.ndarray:
    """Vector ảnh y như engine đưa vào chỉ mục (chưa chuẩn hóa; add_item / find_duplicates tự chuẩn hóa)."""
    import torch
    pv = service.preprocessor.preprocess_single_image(image, device=service.device,
                                                      half_precision=(service.device == "cuda"))
    with torch.no_grad():
        return service.model.encode_image(pv).float().cpu().numpy().reshape(-1)


def encode_text(service: Any, text: str, config_id: Optional[str] = None) -> np.ndarray:
    """Mã hóa câu như luồng Văn bản→Ảnh (họ cấu hình v11 khôi phục dấu trước khi mã hóa)."""
    import torch
    from app.engine_service import V11_FAMILY
    if config_id in V11_FAMILY:
        from src.serve.query_rewriter import restore_diacritics_for_query_v3
        text = restore_diacritics_for_query_v3(text)
    inp = service.preprocessor.preprocess_single_text(text, device=service.device)
    with torch.no_grad():
        return service.model.encode_text(input_ids=inp["input_ids"],
                                         attention_mask=inp.get("attention_mask")).float().cpu().numpy().reshape(-1)


def suggest_attributes(service: Any, vec: np.ndarray) -> Dict[str, Any]:
    """Gợi ý loại / giới tính / màu từ 5 sản phẩm gần nhất trong kho chính (cùng hàm engine dùng cho ảnh tải lên)."""
    import torch
    return service._infer_upload(torch.from_numpy(np.asarray(vec, dtype=np.float32).reshape(1, -1)))


def find_duplicates(service: Any, store: SellerStore, vec: np.ndarray, threshold: float = DUPLICATE_COSINE,
                    limit: int = 5) -> List[Dict[str, Any]]:
    """Sản phẩm có ảnh rất giống ảnh định đăng, trong kho chính và kho người bán."""
    v = _l2(vec)
    sims = service._normed_embeddings() @ v
    out: List[Dict[str, Any]] = []
    for idx in np.argsort(-sims)[:limit]:
        if sims[idx] < threshold:
            break
        meta = service.item_details(str(service.id_map[int(idx)]["item_id"])) or {}
        out.append({**meta, "cosine_score": float(sims[idx]), "where": "Kho chính"})
    for it in store.search(v, top_k=limit):
        if it["cosine_score"] >= threshold:
            out.append({**it, "where": f"Cửa hàng {it['owner']}"})
    return sorted(out, key=lambda r: -r["cosine_score"])[:limit]


def overlay_matches(store: SellerStore, query_vec: np.ndarray, engine_results: List[Dict[str, Any]],
                    target_type: Optional[str] = None, k_ref: Optional[int] = None,
                    limit: int = OVERLAY_MAX_SHOWN, target_colour: Optional[str] = None,
                    target_gender: Optional[str] = None, use_bar: Optional[bool] = None,
                    exclude: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """Sản phẩm kho phủ đủ gần truy vấn: cosine >= cosine của kết quả thứ k_ref trong kho chính (mặc định: cả danh
    sách ứng viên), và đúng loại / màu / giới tính nếu câu có nêu. Không đụng tới danh sách kết quả của kho chính."""
    if store.is_empty():
        return []
    cos = sorted((float(r["cosine_score"]) for r in engine_results if "cosine_score" in r), reverse=True)
    if not cos:
        return []
    bar = cos[min(k_ref or len(cos), len(cos)) - 1]
    hits = store.search(query_vec, top_k=200, exclude=exclude)
    if target_type:
        hits = [h for h in hits if h.get("articleType") == target_type]
    if use_bar or (use_bar is None and not target_type):
        hits = [h for h in hits if h["cosine_score"] >= bar]
    if target_colour:
        hits = [h for h in hits if h.get("baseColour") == target_colour]
    if target_gender:
        hits = [h for h in hits if h.get("gender") in (target_gender, "Unisex")]
    return hits[:limit]


def image_bytes_to_pil(data: bytes):
    from app.engine_service import validate_and_load_image
    return validate_and_load_image(io.BytesIO(data))
