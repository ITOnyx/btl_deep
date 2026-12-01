"""Báo cho người dùng khi kho thiếu sản phẩm đúng loại + đúng màu được yêu cầu (CIR)."""
from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st

from app.i18n_vi import ARTICLE_VI, COLOR_VI, GENDER_VI

FILL_BY_SAME_GROUP = ("cir_v1_08",)


def supply_message(sup: Optional[Dict[str, Any]], top_k: int, config_id: str) -> Optional[str]:
    """Câu thông báo, hoặc None nếu kho đủ hàng / không có yêu cầu màu."""
    if not sup or sup.get("n_supply") is None or sup["n_supply"] >= top_k:
        return None
    loai = ARTICLE_VI.get(sup["type"], sup["type"]).lower()
    gioi = GENDER_VI.get(sup.get("gender") or "", "")
    mau = COLOR_VI.get(sup["colour"], sup["colour"]).lower()
    n = sup["n_supply"]
    head = f"Kho chỉ có {n} {loai} {gioi} màu {mau}".replace("  ", " ") if n else f"Kho không có {loai} {gioi} màu {mau} nào".replace("  ", " ")
    if config_id in FILL_BY_SAME_GROUP:
        return head + "; các kết quả còn lại là sản phẩm cùng nhóm có màu này."
    return head + "; các kết quả còn lại là sản phẩm cùng loại nhưng màu khác."


def show_supply_notice(sup: Optional[Dict[str, Any]], top_k: int, config_id: str) -> None:
    msg = supply_message(sup, top_k, config_id)
    if msg:
        st.info(msg)
