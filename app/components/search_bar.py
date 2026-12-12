"""Thanh tìm kiếm duy nhất của trang người dùng: ô chữ (Enter = Tìm) + nút "Tìm bằng ảnh" + nút Tìm + chip gợi ý.

Không tự gọi engine: trả về yêu cầu tìm (chữ, ảnh) để app/user_app.py chuyển cho search_router.
"""
from __future__ import annotations

import html
import logging
from typing import Any, Dict, Optional

import streamlit as st

from app.engine_service import ImageValidationError, validate_and_load_image

logger = logging.getLogger(__name__)

SUGGESTIONS = (
    "áo sơ mi nam",
    "váy hoa nữ",
    "giày thể thao nam",
    "túi xách màu đỏ",
    "dong ho nu mau den",
    "quần jean nữ",
)
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]
MAX_UPLOAD_MB = 10  # khớp server.maxUploadSize và giới hạn của engine

# Ô tải ảnh: ẩn chữ tiếng Anh mặc định của Streamlit, thay bằng nhãn tiếng Việt
_UPLOADER_CSS = f"""
<style>
.st-key-u_img_box [data-testid="stFileUploaderDropzoneInstructions"] > div > span {{ display: none; }}
.st-key-u_img_box [data-testid="stFileUploaderDropzoneInstructions"] > div > small {{ display: none; }}
.st-key-u_img_box [data-testid="stFileUploaderDropzoneInstructions"] > div::before {{
    content: "Kéo thả ảnh vào đây"; font-size: 16px; display: block;
}}
.st-key-u_img_box [data-testid="stFileUploaderDropzoneInstructions"] > div::after {{
    content: "JPG, PNG, WEBP · tối đa {MAX_UPLOAD_MB} MB"; font-size: 14px; display: block; color: #57606A;
}}
.st-key-u_img_box [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] {{ display: none; }}
.st-key-u_img_box [data-testid="stFileUploaderDropzone"] button::after {{ content: "Chọn ảnh"; font-size: 15px; margin-left: 4px; }}
</style>
"""


def _uploader_key() -> str:
    return f"u_img_{st.session_state.get('u_img_nonce', 0)}"


def _camera_key() -> str:
    return f"u_cam_{st.session_state.get('u_img_nonce', 0)}"


def _active_upload() -> Any:
    """Ảnh đang dùng: ảnh tải lên, nếu không có thì ảnh vừa chụp bằng camera (None nếu chưa có)."""
    up = st.session_state.get(_uploader_key())
    return up if up is not None else st.session_state.get(_camera_key())


def clear_image() -> None:
    """Bỏ ảnh đã chọn: đổi key của ô tải ảnh để Streamlit tạo ô mới rỗng."""
    st.session_state["u_img_nonce"] = st.session_state.get("u_img_nonce", 0) + 1


def apply_chip(text: str) -> None:
    """on_click của chip: đặt câu vào ô chữ trước khi ô được vẽ lại, bỏ ảnh, yêu cầu chạy tìm."""
    st.session_state["u_q"] = text
    clear_image()
    st.session_state["u_request"] = {"text": text, "use_image": False}


def current_image() -> Optional[Dict[str, Any]]:
    """Ảnh đang chọn ({"image": PIL, "bytes": ..., "name": ...}) hoặc None; ảnh hỏng/ quá lớn -> cảnh báo."""
    up = _active_upload()
    if up is None:
        return None
    data = up.getvalue()
    try:
        img = validate_and_load_image(file_data=data, filename=up.name)
    except ImageValidationError as e:
        st.warning(str(e))
        return None
    except Exception:  # noqa: BLE001 — đọc tệp tải lên lỗi không được làm vỡ trang
        logger.exception("Không đọc được ảnh tải lên")
        st.warning("Không đọc được ảnh này. Hãy thử ảnh khác (JPG, PNG, WEBP, tối đa 10 MB).")
        return None
    return {"image": img, "bytes": data, "name": up.name, "fid": getattr(up, "file_id", None)}


IMAGE_TAG = "📷 Đang tìm kèm ảnh"
PLACEHOLDER_TEXT = "Ví dụ: áo sơ mi nam kẻ caro xanh"
PLACEHOLDER_WITH_IMAGE = "Gõ điều muốn đổi, ví dụ: nhưng màu đen"


def placeholder_for(has_image: bool) -> str:
    return PLACEHOLDER_WITH_IMAGE if has_image else PLACEHOLDER_TEXT


def show_suggestion_chips(on_home: bool, has_image: bool) -> bool:
    """C2: chip "Thử:" chỉ ở màn hình đầu, và ẩn khi đang gắn ảnh."""
    return bool(on_home and not has_image)


def _thumb_html(data: bytes, name: str) -> str:
    """Ảnh nhỏ + dòng hướng dẫn trong MỘT khối HTML (không dùng cột: trên điện thoại cột xuống dòng tạo khoảng trống)."""
    import base64
    ext = (name.rsplit(".", 1)[-1].lower() if "." in name else "jpeg").replace("jpg", "jpeg")
    src = f"data:image/{ext};base64,{base64.b64encode(data).decode('ascii')}"
    return ('<div class="u-img-row"><img src="' + src + '" alt="Ảnh bạn tải lên" />'
            '<div class="u-hint">Đang tìm theo ảnh này. Gõ thêm nếu muốn đổi màu/kiểu, ví dụ: <i>nhưng màu đen</i>, '
            'rồi bấm <b>Tìm</b>.</div></div>')


def render_search_bar(active_text: Optional[str], on_home: bool = True) -> Optional[Dict[str, Any]]:
    """Vẽ thanh tìm kiếm. Trả về yêu cầu {"text", "use_image"} khi người dùng bấm Tìm / Enter, ngược lại None.

    active_text: câu của kết quả đang hiển thị (để tô đúng chip, sửa V11).
    on_home: đang ở màn hình đầu (chưa có kết quả) -> mới hiện chip "Thử:" (C2)."""
    st.markdown(_UPLOADER_CSS, unsafe_allow_html=True)
    st.session_state.setdefault("u_q", "")
    # Vừa chọn ảnh mới (khác ảnh lần trước): xóa câu của lần tìm trước TRƯỚC khi vẽ ô chữ,
    # để "chỉ ảnh" không vô tình thành "ảnh + câu cũ" (CIR).
    up = _active_upload()
    fid = getattr(up, "file_id", None)
    if fid and fid != st.session_state.get("u_last_img_id"):
        st.session_state["u_q"] = ""
        # tìm ngay mẫu giống ảnh (Enter trong ô chữ rỗng không gửi được form của Streamlit)
        st.session_state["u_request"] = {"text": "", "use_image": True}
    st.session_state["u_last_img_id"] = fid
    has_img = up is not None

    request: Optional[Dict[str, Any]] = None
    c_form, c_img = st.columns([7, 2], vertical_alignment="bottom")
    with c_form:
        with st.container(key="u_search_form"):
            with st.form("u_form", border=False):
                c_in, c_btn = st.columns([5, 1], vertical_alignment="bottom")
                with c_in:
                    st.text_input("Bạn muốn tìm gì?", key="u_q", placeholder=placeholder_for(has_img),
                                  label_visibility="collapsed", max_chars=500)
                with c_btn:
                    if st.form_submit_button("Tìm", type="primary", use_container_width=True):
                        request = {"text": st.session_state.get("u_q", ""), "use_image": True}
    with c_img:
        # Ô tải ảnh luôn được vẽ (nằm trong popover), kể cả khi đã có ảnh: widget không được vẽ thì Streamlit xóa ảnh.
        # B1: khi có ảnh, nút popover đổi thành nhãn "📷 Đang tìm kèm ảnh" + nút ✕ bỏ ảnh ngay cạnh.
        with st.container(key="u_img_pop", horizontal=True, gap="small", vertical_alignment="bottom"):
            label = IMAGE_TAG if has_img else "Tìm bằng ảnh"
            with st.popover(label, icon=None if has_img else ":material/photo_camera:", use_container_width=not has_img,
                            help="Đổi ảnh" if has_img else None):
                with st.container(key="u_img_box"):
                    st.file_uploader("Tải ảnh sản phẩm", type=IMAGE_TYPES, key=_uploader_key(),
                                     label_visibility="collapsed")
                    # Chụp ảnh: chỉ bật camera khi người dùng chọn, để trình duyệt không hỏi quyền mỗi lần mở popover
                    if st.toggle("Chụp ảnh bằng camera", key=f"u_cam_on_{st.session_state.get('u_img_nonce', 0)}"):
                        st.camera_input("Chụp ảnh sản phẩm", key=_camera_key(), label_visibility="collapsed")
            if has_img:
                st.button("✕", key="u_img_clear", on_click=clear_image, help="Bỏ ảnh")

    img = current_image() if has_img else None
    if img is not None:
        st.markdown(_thumb_html(img["bytes"], img.get("name") or ""), unsafe_allow_html=True)

    if show_suggestion_chips(on_home, has_img):
        # chip gợi ý: chip trùng câu đang hiển thị được tô (primary); các chip khác là secondary
        st.markdown('<div class="u-note">Thử:</div>', unsafe_allow_html=True)
        cols = st.columns(len(SUGGESTIONS))
        for i, (col, s) in enumerate(zip(cols, SUGGESTIONS)):
            with col:
                st.button(s, key=f"u_chip_{i}", on_click=apply_chip, args=(s,), use_container_width=True,
                          type="primary" if (active_text is not None and active_text == s) else "secondary")
    return request


def escape(s: Any) -> str:
    return html.escape(str(s), quote=True)
