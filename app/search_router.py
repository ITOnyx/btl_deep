"""Bộ điều phối của trang người dùng: một thanh tìm kiếm -> chọn đúng luồng engine đang có.

Chỉ là tầng điều phối: gọi lại nguyên các hàm của AppSearchService với config_id mặc định
(DEFAULT_T2I_CONFIG / DEFAULT_CIR_CONFIG / model_only), không thêm logic xếp hạng.
Hậu xử lý ở đây chỉ thuộc về hiển thị (cắt số lượng, cờ cảnh báo) và được ghi rõ trong outcome.

| Đầu vào                         | Luồng          | Hàm engine               | config_id            |
|---------------------------------|----------------|--------------------------|----------------------|
| chỉ chữ                         | text_to_image  | search_text_to_image     | DEFAULT_T2I_CONFIG   |
| chỉ ảnh                         | image_to_image | search_image_to_image    | model_only           |
| ảnh + chữ                       | cir_upload     | search_cir_upload        | DEFAULT_CIR_CONFIG   |
| "Tìm mẫu tương tự" trên thẻ     | similar        | search_similar_by_item   | model_only           |
| "Mẫu này nhưng…" trên thẻ       | cir_catalog    | search_cir_catalog       | DEFAULT_CIR_CONFIG   |
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional

from app.engine_service import (DEFAULT_CIR_CONFIG, DEFAULT_T2I_CONFIG, FASHION_MIN_TOP1_COSINE,
                                FASHION_MIN_TOP1_COSINE_BY_GALLERY, MAX_TOP_K, NEAR_DUPLICATE_COSINE, V11_FAMILY,
                                SearchInputError)
from app.query_log import log_query
from src.serve.parser_v1 import remove_diacritics
from src.serve.query_rewriter import restore_diacritics_for_query_v3

ROOT = Path(__file__).resolve().parents[1]
BRANDS_PATH = ROOT / "src" / "brands_v2.json"
# Mẹo hiện trên lưới khi câu chữ không có từ chỉ loại sản phẩm mà parser nhận ra (B2, đợt 03c). Chỉ là gợi ý,
# lưới kết quả vẫn hiện (tỷ lệ gắn cờ nhầm trên câu thời trang > 2%: reports/hoan_thien/data/out_of_domain_rates.json).
TYPE_TIP = "Mẹo: thêm loại sản phẩm (áo, quần, váy, giày, túi…) để kết quả sát hơn."
# Câu chữ không nêu loại sản phẩm thời trang VÀ không nêu thương hiệu (show_type_tip) -> ẩn lưới, hiện câu này
# kèm nút "Vẫn xem kết quả" (giống luồng ảnh không phải thời trang). Ví dụ: "tai nghe laptop", "tủ lạnh".
TEXT_NOT_FOUND_MSG = ("Không tìm thấy sản phẩm phù hợp. Cửa hàng chỉ có sản phẩm thời trang "
                      "(áo, quần, váy, giày, túi, đồng hồ…); hãy thử gõ thêm loại sản phẩm.")

# Số ứng viên lấy mỗi lần tìm; lọc và "Xem thêm" chỉ thao tác trên danh sách này.
# Chốt 100 (04/12/2026): K lớn nhất có p95 < 200 ms ở các luồng mà K=10 đã < 200 ms, kho mặc định, câu crawl_v2_dev
# (reports/hoan_thien/data/router_latency_reference_plus_crawl_v4_s100k_gallery_dev.json).
K_UI = 100
PAGE_STEP = 20  # số thẻ hiện thêm mỗi lần bấm "Xem thêm"
# Ảnh→Ảnh: lấy dư vài kết quả để sau khi bỏ ảnh truy vấn / ảnh gần trùng (V7) vẫn đủ K_UI,
# nhưng không vượt giới hạn top_k của engine (MAX_TOP_K = 100): với K_UI = 100 có thể hiện ít hơn 100 vài sản phẩm.
I2I_EXTRA = 5
# Mỗi thương hiệu hiện tối đa BRAND_CAP sản phẩm (giữ nguyên thứ hạng) để một thương hiệu không chiếm hết lưới.
# Sản phẩm không rõ thương hiệu không bị giới hạn.
BRAND_CAP = 10
# Trường "brand" của các sản phẩm này là tên bộ dữ liệu, tức không rõ thương hiệu -> cũng không bị giới hạn.
UNCAPPED_BRANDS: FrozenSet[str] = frozenset({"shopping100k", "unknown"})

T2I, I2I, CIR_UPLOAD, SIMILAR, CIR_CATALOG = "text_to_image", "image_to_image", "cir_upload", "similar", "cir_catalog"
_METHOD = {
    T2I: "search_text_to_image",
    I2I: "search_image_to_image",
    CIR_UPLOAD: "search_cir_upload",
    SIMILAR: "search_similar_by_item",
    CIR_CATALOG: "search_cir_catalog",
}
MODIFY_STREAMS = (CIR_UPLOAD, CIR_CATALOG)  # luồng đổi thuộc tính: hiện dòng "có thể chưa chính xác"


@dataclass(frozen=True)
class SearchPlan:
    stream: str
    method: str
    config_id: str
    top_k: int            # top_k truyền cho engine
    display_k: int        # số kết quả giữ lại sau hậu xử lý hiển thị
    text: Optional[str] = None
    item_id: Optional[str] = None
    needs_image: bool = False


@dataclass
class SearchOutcome:
    plan: SearchPlan
    results: List[Dict[str, Any]]
    parsed: Dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    out_of_domain: bool = False          # câu chữ không nhận ra món đồ thời trang (chỉ hiện gợi ý, vẫn hiện lưới)
    show_type_tip: bool = False          # B2: out_of_domain VÀ câu không nêu thương hiệu -> hiện TYPE_TIP
    understood_text: Optional[str] = None  # C7: câu engine đã encode, nếu khác câu gõ (khôi phục dấu)
    image_not_fashion: bool = False      # ảnh có cosine top-1 < ngưỡng của engine (ẩn lưới, có nút "Vẫn xem kết quả")
    query_match: Optional[Dict[str, Any]] = None  # sản phẩm trong kho trùng ảnh tải lên (cosine >= 0,995), đã bỏ khỏi lưới


def split_query_match(results: List[Dict[str, Any]], cutoff: float = NEAR_DUPLICATE_COSINE):
    """V7: tách các kết quả gần trùng ảnh truy vấn (cosine thuần >= cutoff) khỏi danh sách.
    Trả về (danh sách còn lại, sản phẩm trùng đầu tiên hoặc None). Thứ tự phần còn lại giữ nguyên."""
    dups = [r for r in results if float(r.get("cosine_score", 0.0)) >= cutoff]
    rest = [r for r in results if float(r.get("cosine_score", 0.0)) < cutoff]
    return rest, (dups[0] if dups else None)


def cap_per_brand(results: List[Dict[str, Any]], cap: int = BRAND_CAP) -> List[Dict[str, Any]]:
    """Giữ tối đa `cap` sản phẩm đầu tiên của mỗi thương hiệu, không đổi thứ tự."""
    seen: Dict[str, int] = {}
    kept = []
    for r in results:
        b = str(r.get("brand") or "").strip().casefold()
        if b and b not in UNCAPPED_BRANDS:
            seen[b] = seen.get(b, 0) + 1
            if seen[b] > cap:
                continue
        kept.append(r)
    return kept


def norm_for_match(text: Any) -> str:
    """Chữ thường, bỏ dấu, bỏ dấu nháy (Biti's -> bitis), ký tự khác chữ/số thành khoảng trắng."""
    s = remove_diacritics(str(text or "")).lower().replace("'", "").replace("’", "")
    return " ".join(re.sub(r"[^0-9a-z]+", " ", s).split())


MIN_BRAND_LEN = 3  # bỏ tên quá ngắn ("W", "Mr", "ID", "F", "QQ", "HM") để không khớp nhầm một âm tiết tiếng Việt
# Đợt 03c/3d: loại tên tập dữ liệu ("Shopping100k") và tên thương hiệu trùng từ tiếng Việt thông dụng (sau bỏ dấu):
# - shopping100k: tên tập dữ liệu, không phải thương hiệu
# - cat ("CAT"): trùng "cắt", "cát", "cất"
# - gas ("Gas", "GAS"): trùng từ thông dụng "gas" (bếp gas, giá gas)
# - do u ("Do u", cắt cụt từ "Do u speak green"): trùng "đồ ủ", "đồ u", "đô ú"
# - test ("test", 1 mục lỗi dữ liệu trong kho): trùng từ thông dụng "test" và không phải thương hiệu thật
EXCLUDED_BRANDS: FrozenSet[str] = frozenset({"shopping100k", "cat", "gas", "do u", "test"})


def build_brand_set(names: Iterable[str]) -> FrozenSet[str]:
    return frozenset(
        n for n in (norm_for_match(x) for x in names)
        if len(n) >= MIN_BRAND_LEN and n not in EXCLUDED_BRANDS
    )


@lru_cache(maxsize=1)
def file_brands() -> FrozenSet[str]:
    """Thương hiệu trong src/brands_v2.json (tên chuẩn + bí danh)."""
    d = json.loads(BRANDS_PATH.read_text(encoding="utf-8"))
    return build_brand_set([*d.get("canonical_brands", {}), *d.get("aliases", {})])


def mentions_brand(text: Optional[str], brands: FrozenSet[str]) -> bool:
    q = f" {norm_for_match(text)} "
    return any(f" {b} " in q for b in brands)


def show_type_tip(text: Optional[str], parsed: Dict[str, Any], config_id: str,
                  extra_brands: FrozenSet[str] = frozenset()) -> bool:
    """B2: hiện TYPE_TIP khi câu không có từ chỉ loại (đúng hàm _out_of_domain của trang kỹ thuật) VÀ câu không nêu
    thương hiệu nào (brands_v2.json + thương hiệu thật của kho đang dùng). Chỉ quyết định hiển thị, không đổi kết quả."""
    from app.tabs.text_to_image import _out_of_domain  # cùng hàm với trang kỹ thuật
    if not _out_of_domain(text or "", parsed, config_id):
        return False
    return not mentions_brand(text, file_brands() | extra_brands)


def understood_query(text: Optional[str], config_id: str) -> Optional[str]:
    """C7: câu engine đã encode. Engine (search_text_to_image) dùng restore_diacritics_for_query_v3(query_text) với
    config thuộc V11_FAMILY và câu gốc với config khác, nhưng không trả câu đó ra; router gọi lại ĐÚNG hàm đó với
    ĐÚNG điều kiện (hàm thuần, tất định), không có bảng khôi phục dấu riêng của giao diện.
    Trả None khi câu không đổi (bỏ qua khác biệt chữ hoa/thường)."""
    q = _clean(text)
    if not q or config_id not in V11_FAMILY:
        return None
    used = restore_diacritics_for_query_v3(q)
    return used if used.lower() != q.lower() else None


def image_not_fashion_threshold(gallery: Optional[str]) -> float:
    return FASHION_MIN_TOP1_COSINE_BY_GALLERY.get(gallery or "", FASHION_MIN_TOP1_COSINE)


def _clean(text: Optional[str]) -> str:
    return " ".join(str(text or "").split())


def route(text: Optional[str] = None, has_image: bool = False, action: Optional[str] = None,
          item_id: Optional[str] = None, k: int = K_UI) -> Optional[SearchPlan]:
    """Chọn luồng theo đầu vào. Trả None khi không có gì để tìm (chữ rỗng, không ảnh, không hành động).

    action: None (thanh tìm kiếm) | "similar" | "modify" (hai nút trên thẻ, cần item_id).
    """
    q = _clean(text)
    if action == "similar":
        if not item_id:
            raise SearchInputError("Thiếu sản phẩm để tìm mẫu tương tự.")
        return SearchPlan(SIMILAR, _METHOD[SIMILAR], "model_only", k, k, item_id=str(item_id))
    if action == "modify":
        if not item_id:
            raise SearchInputError("Thiếu sản phẩm để đổi thuộc tính.")
        if not q:
            raise SearchInputError("Hãy chọn hoặc gõ điều bạn muốn đổi, ví dụ: nhưng màu đỏ.")
        return SearchPlan(CIR_CATALOG, _METHOD[CIR_CATALOG], DEFAULT_CIR_CONFIG, k, k, text=q, item_id=str(item_id))
    if action is not None:
        raise ValueError(f"action không hợp lệ: {action!r}")
    if has_image and q:
        return SearchPlan(CIR_UPLOAD, _METHOD[CIR_UPLOAD], DEFAULT_CIR_CONFIG, k, k, text=q, needs_image=True)
    if has_image:
        return SearchPlan(I2I, _METHOD[I2I], "model_only", min(MAX_TOP_K, k + I2I_EXTRA), k, needs_image=True)
    if q:
        return SearchPlan(T2I, _METHOD[T2I], DEFAULT_T2I_CONFIG, k, k, text=q)
    return None


def _call_engine(service: Any, plan: SearchPlan, image: Any):
    if plan.needs_image and image is None:
        raise SearchInputError("Chưa có ảnh để tìm.")
    if plan.stream == T2I:
        res, parsed, ms = service.search_text_to_image(query_text=plan.text, config_id=plan.config_id, top_k=plan.top_k)
    elif plan.stream == I2I:
        res, ms = service.search_image_to_image(image_input=image, top_k=plan.top_k)
        parsed = {}
    elif plan.stream == CIR_UPLOAD:
        res, parsed, ms = service.search_cir_upload(uploaded_image=image, modifier_text=plan.text,
                                                    config_id=plan.config_id, top_k=plan.top_k)
    elif plan.stream == SIMILAR:
        res, ms = service.search_similar_by_item(plan.item_id, top_k=plan.top_k)
        parsed = {}
    elif plan.stream == CIR_CATALOG:
        res, parsed, ms = service.search_cir_catalog(product_id=plan.item_id, modifier_text=plan.text,
                                                     config_id=plan.config_id, top_k=plan.top_k)
    else:  # pragma: no cover
        raise ValueError(plan.stream)
    return list(res), dict(parsed or {}), float(ms)


def run_search(service: Any, plan: SearchPlan, image: Any = None, *, gallery: Optional[str] = None,
               log_text: bool = False, log_path=None, gallery_brands: FrozenSet[str] = frozenset()) -> SearchOutcome:
    """Gọi engine theo plan, ghi log độ trễ (mặc định KHÔNG lưu câu tìm), cắt về display_k.

    gallery_brands: thương hiệu thật của kho (đã qua build_brand_set) để không hiện mẹo "thêm loại" cho câu thương hiệu."""
    log_kw = dict(config_id=plan.config_id, gallery=gallery, top_k=plan.top_k, entry="router",
                  query_text=plan.text, log_text=log_text, path=log_path)
    try:
        results, parsed, ms = _call_engine(service, plan, image)
    except Exception as e:
        log_query(plan.stream, None, ok=False, error=type(e).__name__, **log_kw)
        raise
    log_query(plan.stream, ms, n_results=len(results), **log_kw)
    out = SearchOutcome(plan, results, parsed, ms)
    if plan.stream == T2I:
        from app.tabs.text_to_image import _out_of_domain  # cùng hàm với trang kỹ thuật
        out.out_of_domain = _out_of_domain(plan.text or "", parsed, plan.config_id)
        out.show_type_tip = out.out_of_domain and show_type_tip(plan.text, parsed, plan.config_id, gallery_brands)
        out.understood_text = understood_query(plan.text, plan.config_id)
    elif plan.stream == I2I:
        # Ảnh→Ảnh là cosine thuần (model_only) nên cosine_score của kết quả đầu = cosine top-1 tới kho
        top1 = float(results[0].get("cosine_score", 0.0)) if results else 0.0
        out.image_not_fashion = top1 < image_not_fashion_threshold(gallery)
        out.results, out.query_match = split_query_match(results)
    elif plan.stream == CIR_UPLOAD:
        # engine tự suy luận ảnh bằng đúng ngưỡng đó; domain None = top-1 dưới ngưỡng
        inf = parsed.get("upload_inference")
        out.image_not_fashion = bool(inf is not None and inf.get("domain") is None)
    out.results = cap_per_brand(out.results)[: plan.display_k]
    for i, r in enumerate(out.results, start=1):
        r["rank"] = i
    return out
