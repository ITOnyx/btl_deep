"""Lưới kết quả của trang người dùng: chip lọc + 20 thẻ + "Xem thêm".

Không hiện điểm, mã sản phẩm, tên gallery hay nguồn (V4, V6). Thứ hạng là thứ tự engine trả về (phương án A:
không có nhãn độ phù hợp). Lọc và "Xem thêm" chỉ thao tác trên K_UI ứng viên đã lấy, không gọi lại engine.
"""
from __future__ import annotations

import base64
import html
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import streamlit as st

from app.components.results_view import apply_filters, filter_options
from app.i18n_vi import product_name_vi, translate_article_type, translate_color, translate_gender
from app.search_router import PAGE_STEP

TOP_N_SHOWN = 10  # số sản phẩm hiện cho người mua

logger = logging.getLogger(__name__)

# Giá trị trường "brand" là tên bộ dữ liệu chứ không phải thương hiệu thật -> không hiện, không lọc
DATASET_BRANDS = frozenset({"Shopping100k", "Unknown", "unknown"})
MIN_FILTER_COUNT = TOP_N_SHOWN  # cột lọc chỉ hiện giá trị có đủ sản phẩm để lấp một lưới
MAX_PILLS = 12  # số lựa chọn tối đa mỗi trường lọc (nhiều nhất trước)

# (trường, nhãn, hàm hiển thị giá trị)
USER_FILTERS: Tuple[Tuple[str, str, Callable[[str], str]], ...] = (
    ("gender", "Giới tính", lambda v: translate_gender(v).capitalize()),
    ("articleType", "Loại", lambda v: translate_article_type(v)),
    ("baseColour", "Màu", lambda v: translate_color(v).capitalize()),
    ("brand", "Thương hiệu", lambda v: str(v)),
)


# ----------------------------------------------------------------------------- hàm thuần (có test)
def real_brand(item: Dict[str, Any]) -> Optional[str]:
    b = str(item.get("brand") or "").strip()
    return b if b and b not in DATASET_BRANDS and b not in ("N/A", "None", "nan") else None


def display_name(item: Dict[str, Any]) -> str:
    """Tên hiển thị của thẻ (Đợt 2 thay bằng tên phân biệt từ display_meta nếu có)."""
    name = str(item.get("display_name_vi") or "").strip()
    return name or product_name_vi(item)


def user_filter_options(results: Sequence[Dict[str, Any]]) -> Dict[str, List[Tuple[str, int]]]:
    """Như filter_options của Pha 3 nhưng bỏ tên bộ dữ liệu khỏi Thương hiệu và giữ tối đa MAX_PILLS giá trị."""
    opts = filter_options(results)
    opts["brand"] = [(v, n) for v, n in opts.get("brand", []) if v not in DATASET_BRANDS]
    return {f: vals[:MAX_PILLS] for f, vals in opts.items()}


def side_filter_options(results: Sequence[Dict[str, Any]],
                        min_count: int = MIN_FILTER_COUNT) -> Dict[str, List[Tuple[str, int]]]:
    """Lựa chọn của cột lọc bên trái: chỉ giữ giá trị có >= min_count sản phẩm trong kết quả. Bỏ cả nhóm khi không
    còn giá trị nào, hoặc chỉ còn một giá trị mà mọi kết quả đều có (chọn vào không thay đổi gì)."""
    out = {}
    for field, values in user_filter_options(results).items():
        kept = [(v, n) for v, n in values if n >= min_count]
        if len(kept) >= 2 or (kept and kept[0][1] < len(results)):
            out[field] = kept
    return out


def visible_filter_fields(opts: Dict[str, List[Tuple[str, int]]], selected: Dict[str, Sequence[str]]) -> List[str]:
    """C8: nhóm lọc nào được hiện. Ẩn nhóm có < 2 giá trị trong danh sách kết quả (lọc không làm thay đổi gì),
    TRỪ KHI nhóm đó đang có giá trị được chọn (để người dùng còn bỏ chọn được). Thứ tự theo USER_FILTERS."""
    return [f for f, _, _ in USER_FILTERS if len(opts.get(f) or []) >= 2 or list(selected.get(f) or [])]


def filter_button_label(label: str, n_selected: int) -> str:
    return f"{label} ({n_selected})" if n_selected else label


def visible_slice(items: Sequence[Any], n_shown: int) -> Tuple[List[Any], int]:
    """(phần đang hiện, số còn lại) cho nút "Xem thêm"."""
    n = max(0, int(n_shown))
    return list(items[:n]), max(0, len(items) - n)


# ----------------------------------------------------------------------------- giao diện
def _img_b64(path: str) -> str:
    p = Path(path or "")
    if not p.is_file():
        return ""
    try:
        ext = p.suffix.lower().lstrip(".") or "jpeg"
        ext = "jpeg" if ext == "jpg" else ext
        return f"data:image/{ext};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"
    except OSError:
        return ""


def image_html(path: str, alt: str, rank: Optional[int] = None) -> str:
    b64 = _img_b64(path)
    badge = (f'<span style="position:absolute;top:6px;left:6px;background:rgba(255,255,255,.92);color:#1F2328;'
             f'font-size:13px;font-weight:600;border-radius:10px;padding:1px 8px;border:1px solid #D0D7DE;">{rank}</span>'
             if rank is not None else "")
    if b64:
        inner = f'<img src="{b64}" alt="{html.escape(alt, quote=True)}" class="product-img" loading="lazy" />'
    else:
        inner = '<span>Không có ảnh</span>'
    cls = "product-img-container" + ("" if b64 else " product-img-placeholder")
    return f'<div class="{cls}" style="position:relative">{badge}{inner}</div>'


def open_detail(item_id: str) -> None:
    st.session_state["u_detail_cur"] = str(item_id)
    st.session_state["u_detail_open"] = True


def open_modify(item_id: str) -> None:
    """on_click của nút "Mẫu này nhưng…": trang chính mở hộp thoại đổi thuộc tính ở lần vẽ tới."""
    st.session_state["u_modify_item"] = str(item_id)
    st.session_state["u_modify_open"] = True


def request_similar(item_id: str) -> None:
    st.session_state["u_request"] = {"action": "similar", "item_id": str(item_id)}


def render_card(item: Dict[str, Any], key: str, *, on_open: Callable[..., None] = open_detail) -> None:
    """C3: thẻ gọn = ảnh (số thứ hạng nhỏ ở góc) + tên + thương hiệu. Bấm vào bất kỳ đâu trên thẻ = mở chi tiết
    (nút trong suốt phủ cả thẻ, CSS st-key-uopen_). "Tìm mẫu tương tự" / "Mẫu này nhưng…" chỉ ở trang chi tiết."""
    item_id = str(item.get("item_id", ""))
    name = display_name(item)
    brand = real_brand(item)
    with st.container(key=f"ucard_{key}"):
        st.markdown(image_html(item.get("image_path", ""), name, item.get("rank"))
                    + f'<div class="u-card-name">{html.escape(name)}</div>'
                    + (f'<div class="u-brand">{html.escape(brand)}</div>' if brand else ""),
                    unsafe_allow_html=True)
        st.button(f"Xem chi tiết: {name}", key=f"uopen_{key}", on_click=on_open, args=(item_id,))


def render_grid(items: Sequence[Dict[str, Any]], key: str, num_cols: int = 5, **card_kw: Any) -> None:
    for start in range(0, len(items), num_cols):
        cols = st.columns(num_cols)
        for j, item in enumerate(items[start:start + num_cols]):
            with cols[j]:
                try:
                    render_card(item, key=f"{key}_{start + j}", **card_kw)
                except Exception:  # noqa: BLE001 — một thẻ lỗi dữ liệu không làm mất cả lưới
                    logger.exception("Không hiển thị được sản phẩm %s", item.get("item_id"))
                    st.caption("Không hiển thị được sản phẩm này")


def _render_filter_pills(results: Sequence[Dict[str, Any]], nonce: int) -> Dict[str, List[str]]:
    """Bộ lọc gọn trên MỘT hàng: mỗi nhóm là một nút mở danh sách chip (giá trị kèm số lượng). Nút ghi số giá trị
    đang chọn, vd. "Thương hiệu (1)". Nhóm ẩn theo visible_filter_fields (C8)."""
    opts = user_filter_options(results)
    state = {f: st.session_state.get(f"u_flt_{f}_{nonce}") or [] for f, _, _ in USER_FILTERS}
    fields = visible_filter_fields(opts, state)
    selected: Dict[str, List[str]] = {}
    if not fields:
        return selected
    with st.container(key=f"u_filters_{nonce}", horizontal=True, gap="small"):
        for field, label, fmt in USER_FILTERS:
            if field not in fields:
                continue
            values = opts.get(field) or []
            counts = dict(values)
            with st.popover(filter_button_label(label, len(state[field])), type="primary" if state[field] else "secondary"):
                selected[field] = st.pills(
                    label, options=[v for v, _ in values], selection_mode="multi", key=f"u_flt_{field}_{nonce}",
                    format_func=lambda v, fmt=fmt, counts=counts: f"{fmt(v)} ({counts.get(v, 0)})",
                ) or []
        if any(state.values()):
            st.button("Bỏ lọc", key=f"u_flt_clear_{nonce}", type="tertiary", on_click=_reset_filters, args=(nonce,))
    return selected


def _reset_filters(nonce: int) -> None:
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and k.startswith("u_cb_") and k.endswith(f"_{nonce}"):
            st.session_state[k] = False


SORTS = ("Phù hợp nhất", "Tên A → Z", "Tên Z → A")


def _render_filter_sidebar(results: Sequence[Dict[str, Any]], nonce: int) -> Dict[str, List[str]]:
    """Cột lọc bên trái kiểu sàn thương mại: mỗi nhóm là tiêu đề + danh sách ô chọn (giá trị kèm số lượng).
    Giá trị không đủ MIN_FILTER_COUNT sản phẩm không được đưa vào (side_filter_options)."""
    opts = side_filter_options(results)
    selected: Dict[str, List[str]] = {}
    any_on = False
    with st.container(key=f"u_side_{nonce}"):
        for field, label, fmt in USER_FILTERS:
            values = opts.get(field) or []
            if not values:
                continue
            st.markdown(f'<div class="u-side-head">{html.escape(label)}</div>', unsafe_allow_html=True)
            chosen = []
            for i, (v, n) in enumerate(values):
                if st.checkbox(f"{fmt(v)} ({n})", key=f"u_cb_{field}_{i}_{nonce}"):
                    chosen.append(v)
            selected[field] = chosen
            any_on = any_on or bool(chosen)
        if any_on:
            st.button("Bỏ tất cả bộ lọc", key=f"u_flt_clear_{nonce}", type="tertiary",
                      on_click=_reset_filters, args=(nonce,))
    return selected


def sort_items(items: Sequence[Dict[str, Any]], how: str) -> List[Dict[str, Any]]:
    if how == SORTS[1]:
        return sorted(items, key=lambda it: display_name(it).lower())
    if how == SORTS[2]:
        return sorted(items, key=lambda it: display_name(it).lower(), reverse=True)
    return list(items)


def render_results_area(results: List[Dict[str, Any]], nonce: int, query_label: str = "",
                        top_extra: Optional[Callable[[], None]] = None) -> None:
    """Bố cục kiểu sàn: cột lọc bên trái; bên phải là dòng "N sản phẩm" + Sắp xếp, hàng sản phẩm người bán
    (top_extra) và lưới top 10. Lọc chạy trên K_UI ứng viên đã lấy, không gọi lại engine."""
    if not results:
        st.info("Chưa có sản phẩm phù hợp. Thử mô tả khác hoặc bớt chi tiết.")
        return
    c_side, c_main = st.columns([1, 4], gap="large")
    with c_side:
        selected = _render_filter_sidebar(results, nonce)
    shown = apply_filters(results, selected)
    with c_main:
        c_cnt, c_sort = st.columns([3, 2], vertical_alignment="center")
        with c_cnt:
            st.markdown(f'<div class="u-count">{min(len(shown), TOP_N_SHOWN)} sản phẩm phù hợp nhất'
                        f'{" (đã lọc)" if len(shown) != len(results) else ""}</div>',
                        unsafe_allow_html=True)
        with c_sort:
            how = st.selectbox("Sắp xếp theo", SORTS, key=f"u_sort_{nonce}", label_visibility="visible")
        if top_extra is not None:
            top_extra()
        if not shown:
            st.info("Chưa có sản phẩm phù hợp — thử bỏ bớt bộ lọc.")
            st.button("Bỏ tất cả bộ lọc", key=f"u_flt_reset_{nonce}", on_click=_reset_filters, args=(nonce,))
            return
        # Chỉ hiện top 10 (sau lọc); sắp xếp chỉ đổi thứ tự trong 10 sản phẩm này.
        render_grid(sort_items(shown[:TOP_N_SHOWN], how), key=f"g{nonce}", num_cols=5)
