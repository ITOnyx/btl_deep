"""Nạp dịch vụ tìm kiếm dùng chung cho mọi trang (một bản mô hình trong bộ nhớ, cache theo gallery).

Tách khỏi app/main.py để các trang (người dùng, kỹ thuật) dùng chung một hàm cache: nếu trang import app.main
trong khi main.py đang chạy dưới tên __main__, Streamlit sẽ coi đó là một hàm cache khác và nạp lại mô hình.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import streamlit as st

from app.display_names import load_display_meta
from app.engine_service import AppSearchService, HashGuardError, IndexLoadError

logger = logging.getLogger(__name__)
FALLBACK_GALLERY = "test_gallery"
_ACTIVE_GALLERY_SERVICES: Dict[str, Any] = {}


def release_other_gallery_gpu(keep_gallery: Optional[str] = None) -> List[str]:
    """Giải phóng ma trận embedding trên GPU của mọi gallery khác trước khi chuyển/nạp gallery mới (Pha 3d)."""
    released: List[str] = []
    for gname, svc in list(_ACTIVE_GALLERY_SERVICES.items()):
        if gname != keep_gallery:
            rel = getattr(svc, "release_gpu_index", None)
            if callable(rel):
                rel()
            released.append(gname)
            _ACTIVE_GALLERY_SERVICES.pop(gname, None)
    return released


def load_gallery_service(
    gallery_name: str,
    factory: Optional[Callable[[str], AppSearchService]] = None,
) -> AppSearchService:
    """Giải phóng ma trận GPU của gallery cũ rồi nạp gallery mới (mô hình SigLIP2 vẫn dùng chung qua _MODEL_CACHE)."""
    release_other_gallery_gpu(keep_gallery=gallery_name)
    build = factory or (lambda g: AppSearchService(index_dir=f"index/{g}", config_path="config.yaml"))
    svc = build(gallery_name)
    _ACTIVE_GALLERY_SERVICES[gallery_name] = svc
    return svc


@st.cache_resource(max_entries=1, show_spinner="Đang khởi động hệ thống tìm kiếm…")
def get_cached_search_service(gallery_name: str) -> AppSearchService:
    """Loads and caches the active search service (max_entries=1 so switching gallery frees old GPU matrix)."""
    return load_gallery_service(gallery_name)


@st.cache_resource(show_spinner=False)
def get_display_meta(gallery_name: str) -> Dict[str, Dict[str, Any]]:
    """Tên phân biệt/thương hiệu/URL tính trước (index/display_meta/<gallery>.json); {} nếu thiếu hoặc lệch hash."""
    try:
        return load_display_meta(Path(__file__).resolve().parents[1], gallery_name)
    except Exception:  # noqa: BLE001 — thiếu tên đẹp không được làm hỏng trang
        logger.exception("Không nạp được display_meta cho %s", gallery_name)
        return {}


@st.cache_resource(show_spinner=False)
def get_gallery_brands(gallery_name: str):
    """Thương hiệu thật có trong kho (từ display_meta), đã chuẩn hóa để so khớp câu tìm (B2)."""
    from app.search_router import build_brand_set
    return build_brand_set({e["brand"] for e in get_display_meta(gallery_name).values() if e.get("brand")})


def default_gallery() -> str:
    """DEFAULT_GALLERY do app/main.py đặt vào session_state trước khi chạy trang."""
    return st.session_state.get("default_gallery") or FALLBACK_GALLERY


def offer_gallery_fallback(failed_gallery: str) -> None:
    """Khi nạp gallery lỗi: nút quay về gallery mặc định (hoặc test_gallery nếu chính gallery mặc định hỏng)."""
    dflt = default_gallery()
    target = FALLBACK_GALLERY if failed_gallery == dflt else dflt
    if failed_gallery != target:
        if st.button(f"Chuyển sang bộ sưu tập {target}", type="primary"):
            st.session_state["active_gallery"] = target
            st.session_state["sidebar_gallery"] = target
            st.rerun()
    if st.button("Thử nạp lại"):
        get_cached_search_service.clear()
        st.rerun()


def load_service_or_stop(gallery: str, technical: bool) -> AppSearchService:
    """Nạp dịch vụ; lỗi thì báo và dừng trang. Trang người dùng chỉ hiện câu ngắn, không có tên gallery/hash."""
    try:
        return get_cached_search_service(gallery)
    except HashGuardError as hge:
        msg = f"Lỗi bảo mật Hash Guard: {hge}"
    except IndexLoadError as ile:
        msg = f"Dữ liệu index của bộ sưu tập '{gallery}' không hợp lệ: {ile}"
    except Exception as e:  # noqa: BLE001
        logger.exception("Không khởi động được dịch vụ tìm kiếm cho gallery %s", gallery)
        msg = f"Không thể khởi động hệ thống: {e}"
    if technical:
        st.error(msg)
        offer_gallery_fallback(gallery)
    else:
        logger.error(msg)
        st.error("Hệ thống tìm kiếm chưa sẵn sàng. Hãy thử tải lại trang sau ít phút.")
        if st.button("Thử lại"):
            get_cached_search_service.clear()
            st.rerun()
    st.stop()
    raise RuntimeError("unreachable")  # st.stop() luôn dừng; dòng này cho bộ kiểm kiểu
