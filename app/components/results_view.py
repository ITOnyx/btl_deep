"""Lớp giao diện dùng chung cho kết quả của 4 luồng: bộ lọc thuộc tính, phân trang, trang chi tiết + "Tìm tương tự".

Bộ lọc và phân trang chỉ thao tác trên danh sách kết quả engine đã trả về (cùng config_id, cùng thứ tự):
không đổi thứ hạng, không tạo cấu hình xếp hạng mới. Muốn lọc trên nhiều ứng viên hơn thì tăng "Số lượng kết quả".
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import streamlit as st

from app.i18n_vi import translate_article_type, translate_color, translate_gender

PAGE_SIZE = 10
_MISSING = ("", "N/A", "None", "nan")

# (khóa trong kết quả, nhãn bộ lọc, hàm dịch nhãn hiển thị)
FILTER_FIELDS: Tuple[Tuple[str, str, Any], ...] = (
    ("gender", "Giới tính", lambda v: translate_gender(v).capitalize()),
    ("articleType", "Loại sản phẩm", lambda v: translate_article_type(v)),
    ("baseColour", "Màu", lambda v: translate_color(v).capitalize()),
    ("brand", "Thương hiệu", lambda v: str(v)),
)


def _val(item: Dict[str, Any], field: str) -> Optional[str]:
    v = item.get(field)
    if v is None:
        return None
    s = str(v).strip()
    return None if s in _MISSING else s


# ----------------------------------------------------------------------------- hàm thuần (có test)
def filter_options(results: Sequence[Dict[str, Any]]) -> Dict[str, List[Tuple[str, int]]]:
    """Giá trị có trong kết quả cho từng trường lọc, kèm số lượng; sắp theo số lượng giảm dần rồi theo tên."""
    out: Dict[str, List[Tuple[str, int]]] = {}
    for field, _, _ in FILTER_FIELDS:
        counts: Dict[str, int] = {}
        for r in results:
            v = _val(r, field)
            if v is not None:
                counts[v] = counts.get(v, 0) + 1
        out[field] = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return out


def apply_filters(results: Sequence[Dict[str, Any]], selected: Dict[str, Sequence[str]]) -> List[Dict[str, Any]]:
    """Giữ kết quả khớp MỌI trường có chọn (trong một trường: khớp BẤT KỲ giá trị đã chọn). Giữ nguyên thứ tự."""
    active = {f: set(vs) for f, vs in (selected or {}).items() if vs}
    if not active:
        return list(results)
    return [r for r in results if all(_val(r, f) in vs for f, vs in active.items())]


def paginate(items: Sequence[Any], page: int, page_size: int = PAGE_SIZE) -> Tuple[List[Any], int, int]:
    """Trả về (phần tử của trang, số trang, trang đã kẹp vào [1, số trang]). Danh sách rỗng -> 1 trang rỗng."""
    if page_size < 1:
        raise ValueError("page_size phải >= 1")
    n_pages = max(1, math.ceil(len(items) / page_size))
    page = min(max(1, int(page)), n_pages)
    start = (page - 1) * page_size
    return list(items[start:start + page_size]), n_pages, page


# ----------------------------------------------------------------------------- giao diện
def _render_filters(results: List[Dict[str, Any]], key: str) -> Dict[str, List[str]]:
    opts = filter_options(results)
    selected: Dict[str, List[str]] = {}
    n_active = sum(1 for f, _, _ in FILTER_FIELDS if st.session_state.get(f"{key}_flt_{f}"))
    label = "Bộ lọc" + (f" ({n_active} đang bật)" if n_active else "")
    with st.expander(label, expanded=bool(n_active)):
        cols = st.columns(len(FILTER_FIELDS))
        for col, (field, title, fmt) in zip(cols, FILTER_FIELDS):
            values = [v for v, _ in opts[field]]
            counts = dict(opts[field])
            wkey = f"{key}_flt_{field}"
            # giá trị đã chọn nhưng không còn trong kết quả mới -> bỏ, tránh lỗi widget
            if wkey in st.session_state:
                st.session_state[wkey] = [v for v in st.session_state[wkey] if v in counts]
            with col:
                selected[field] = st.multiselect(
                    title, options=values, key=wkey, placeholder="Tất cả",
                    format_func=lambda v, fmt=fmt, counts=counts: f"{fmt(v)} ({counts.get(v, 0)})",
                    disabled=not values,
                )
        st.caption(f"Lọc trên {len(results)} kết quả đầu của cấu hình đang chọn; "
                   "tăng \"Số lượng kết quả\" ở thanh bên để lọc trên nhiều sản phẩm hơn.")
    return selected


def _render_pager(n_pages: int, key: str) -> None:
    if n_pages <= 1:
        return
    pkey = f"{key}_page"
    cur = st.session_state.get(pkey, 1)
    c_prev, c_info, c_next = st.columns([1, 2, 1])
    with c_prev:
        if st.button("‹ Trang trước", key=f"{key}_prev", disabled=cur <= 1, use_container_width=True):
            st.session_state[pkey] = cur - 1
            st.rerun()
    with c_info:
        st.markdown(f'<div style="text-align:center; line-height:40px; color:#8B949E;">Trang {cur} / {n_pages}</div>',
                    unsafe_allow_html=True)
    with c_next:
        if st.button("Trang sau ›", key=f"{key}_next", disabled=cur >= n_pages, use_container_width=True):
            st.session_state[pkey] = cur + 1
            st.rerun()


def render_results(service: Any, config: Dict[str, Any], results: List[Dict[str, Any]], key: str,
                   num_cols: int = 5) -> None:
    """Bộ lọc + lưới kết quả theo trang + mở trang chi tiết. `key` duy nhất cho mỗi tab."""
    from app.components.product_card import render_result_grid  # tránh import vòng

    if not results:
        render_result_grid(results, num_cols=num_cols)
        return
    selected = _render_filters(results, key)
    shown = apply_filters(results, selected)
    sig = (id(results), tuple((f, tuple(v)) for f, v in sorted(selected.items())))
    if st.session_state.get(f"{key}_sig") != sig:  # kết quả hoặc bộ lọc đổi -> về trang 1
        st.session_state[f"{key}_sig"] = sig
        st.session_state[f"{key}_page"] = 1
    if not shown:
        st.info("Không có sản phẩm nào khớp bộ lọc đã chọn. Bỏ bớt điều kiện lọc hoặc tăng \"Số lượng kết quả\".")
        return
    page_items, n_pages, page = paginate(shown, st.session_state.get(f"{key}_page", 1))
    st.session_state[f"{key}_page"] = page
    if len(shown) != len(results):
        st.caption(f"Hiển thị {len(shown)}/{len(results)} kết quả sau khi lọc.")
    render_result_grid(page_items, num_cols=num_cols, key_prefix=key)
    _render_pager(n_pages, key)

    target = st.session_state.get("detail_request")
    if target and target[0] == key:
        st.session_state["detail_request"] = None
        _detail_dialog(service, config, target[1])


def open_detail(key: str, item_id: str) -> None:
    """on_click của nút trên thẻ: ghi yêu cầu mở trang chi tiết; tab tương ứng sẽ mở hộp thoại ở lần vẽ tới."""
    st.session_state["detail_request"] = (key, str(item_id))


@st.dialog("Chi tiết sản phẩm", width="large")
def _detail_dialog(service: Any, config: Dict[str, Any], item_id: str) -> None:
    from app.components.errors import show_search_error
    from app.components.product_card import render_result_grid
    from app.i18n_vi import product_name_vi
    from app.query_log import log_query

    meta = service.item_details(item_id)
    if meta is None:
        st.warning(f"Không tìm thấy sản phẩm {item_id} trong bộ sưu tập đang chọn.")
        return
    c_img, c_info = st.columns([2, 3])
    with c_img:
        p = meta.get("image_path")
        try:
            st.image(p, use_container_width=True)
        except Exception:
            st.caption("Không có ảnh")
    with c_info:
        st.markdown(f"**{product_name_vi(meta)}**")
        rows = [
            ("Mã sản phẩm", meta.get("item_id")),
            ("Tên gốc", meta.get("productDisplayName")),
            ("Thương hiệu", meta.get("brand")),
            ("Loại", translate_article_type(meta.get("articleType")) if _val(meta, "articleType") else None),
            ("Màu", translate_color(meta.get("baseColour")).capitalize() if _val(meta, "baseColour") else None),
            ("Giới tính", translate_gender(meta.get("gender")).capitalize() if _val(meta, "gender") else None),
            ("Nguồn", meta.get("source_gallery")),
        ]
        for k, v in rows:
            st.markdown(f"{k}: **{v if v not in (None, '') else 'Không xác định'}**")
    st.markdown("#### Sản phẩm tương tự")
    try:
        sims, ms = service.search_similar_by_item(item_id, top_k=10)
        log_query("similar", ms, config_id="model_only", gallery=config.get("gallery_name"), top_k=10,
                  n_results=len(sims), query_text=str(item_id), log_text=config.get("log_query_text", True))
        st.caption(f"Theo độ tương đồng hình ảnh (cosine thuần), {ms:.0f} ms")
        render_result_grid(sims, num_cols=5)
    except Exception as e:
        log_query("similar", None, gallery=config.get("gallery_name"), ok=False, error=type(e).__name__)
        show_search_error(e)
