"""Màn hình đầu (chưa tìm): 8 ô danh mục + "Tìm gần đây".

- Ô danh mục đọc app/assets/category_tiles.json (scripts/build_category_tiles.py); hash id_map lệch kho đang dùng
  thì không hiện ô. Bấm ô = tìm chữ qua router (T2I, cấu hình mặc định), giống gõ câu đó.
- Lịch sử: tối đa HISTORY_MAX mục trong st.session_state, mất khi đóng tab; không ghi đĩa. Chỉ giữ lần tìm chữ
  và lần tìm từ một sản phẩm (tương tự / đổi thuộc tính); lần tìm bằng ảnh tải lên không lưu vì không giữ ảnh.
"""
from __future__ import annotations

import html
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from app.components.result_grid import image_html
from app.components.search_bar import clear_image
from app.display_names import id_map_sha256

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
TILES_PATH = ROOT / "app" / "assets" / "category_tiles.json"
HISTORY_KEY = "u_history"
HISTORY_MAX = 5


# ----------------------------------------------------------------------------- hàm thuần (có test)
def history_add(history: List[Dict[str, Any]], label: str, request: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Thêm lên đầu, bỏ mục trùng nhãn, giữ tối đa HISTORY_MAX. Không có ảnh trong request."""
    req = {k: v for k, v in request.items() if k in ("text", "action", "item_id") and v}
    out = [{"label": label, "request": req}] + [h for h in history if h["label"] != label]
    return out[:HISTORY_MAX]


def history_label(request: Dict[str, Any], head: str, used_image: bool = False) -> Optional[str]:
    """Nhãn lịch sử, hoặc None nếu không lưu (lần tìm thật sự dùng ảnh tải lên).

    Không dựa vào request["use_image"]: form tìm kiếm luôn gửi use_image=True và router chỉ dùng ảnh khi có ảnh gắn.
    """
    if used_image:
        return None
    if request.get("action") in ("similar", "modify"):
        return head
    text = (request.get("text") or "").strip()
    return text or None


@st.cache_resource(show_spinner=False)
def load_tiles(gallery: str, index_root: str) -> List[Dict[str, Any]]:
    try:
        d = json.loads(TILES_PATH.read_text(encoding="utf-8"))
        if d.get("gallery") != gallery or d.get("id_map_sha256") != id_map_sha256(Path(index_root) / gallery):
            logger.warning("category_tiles.json không khớp kho %s: ẩn ô danh mục", gallery)
            return []
        return d["tiles"]
    except Exception:  # noqa: BLE001 — thiếu ô danh mục không làm hỏng trang
        logger.exception("Không đọc được ô danh mục")
        return []


# ----------------------------------------------------------------------------- giao diện
def _search_text(text: str) -> None:
    """on_click của ô danh mục: tìm chữ, bỏ ảnh còn gắn (B1)."""
    st.session_state["u_q"] = text
    clear_image()
    st.session_state["u_request"] = {"text": text, "use_image": False}


def _rerun_history(i: int) -> None:
    h = st.session_state.get(HISTORY_KEY, [])
    if 0 <= i < len(h):
        req = dict(h[i]["request"])
        if req.get("text") and not req.get("action"):
            st.session_state["u_q"] = req["text"]
        clear_image()  # B1: mục lịch sử không bao giờ có ảnh
        req["use_image"] = False
        st.session_state["u_request"] = req


def _drop_history(i: int) -> None:
    h = list(st.session_state.get(HISTORY_KEY, []))
    if 0 <= i < len(h):
        h.pop(i)
    st.session_state[HISTORY_KEY] = h


def render_category_tiles(service: Any, gallery: str) -> None:
    tiles = load_tiles(gallery, str(ROOT / "index"))
    if not tiles:
        return
    st.markdown('<div class="u-section">Danh mục</div>', unsafe_allow_html=True)
    per_row = 8
    for start in range(0, len(tiles), per_row):
        cols = st.columns(per_row)
        for j, t in enumerate(tiles[start:start + per_row]):
            meta = service.item_details(t["item_id"]) or {}
            with cols[j], st.container(key=f"utile_{start + j}"):
                # C5: ảnh + chữ là MỘT vùng bấm: nút trong suốt phủ cả ô (CSS st-key-utile_btn_), chữ hiện bên dưới ảnh
                st.markdown(image_html(meta.get("image_path", ""), t["label"])
                            + f'<div class="u-tile-label">{html.escape(t["label"])}</div>', unsafe_allow_html=True)
                st.button(t["label"], key=f"utile_btn_{start + j}", on_click=_search_text, args=(t["query"],),
                          use_container_width=True)


def render_history() -> None:
    h = st.session_state.get(HISTORY_KEY, [])
    if not h:
        return
    st.markdown('<div class="u-section">Tìm gần đây</div>', unsafe_allow_html=True)
    cols = st.columns(HISTORY_MAX + 1)
    for i, item in enumerate(h):
        with cols[i], st.container(key=f"uhist_{i}"):
            st.button(item["label"], key=f"uhist_go_{i}", on_click=_rerun_history, args=(i,),
                      use_container_width=True, help=item["label"])
            st.button("✕", key=f"uhist_x_{i}", on_click=_drop_history, args=(i,), help="Xóa khỏi lịch sử")
    with cols[len(h)]:
        st.button("Xóa tất cả", key="uhist_clear", type="tertiary",
                  on_click=lambda: st.session_state.__setitem__(HISTORY_KEY, []))
    st.markdown('<div class="u-note">Chỉ giữ trong lần mở trang này, đóng trang là mất; không ghi ra máy.</div>',
                unsafe_allow_html=True)


def render_home(service: Any, gallery: str) -> None:
    render_category_tiles(service, gallery)
    render_history()


def remember(request: Dict[str, Any], head: str, used_image: bool = False) -> None:
    label = history_label(request, head, used_image)
    if label:
        st.session_state[HISTORY_KEY] = history_add(st.session_state.get(HISTORY_KEY, []), label, request)

