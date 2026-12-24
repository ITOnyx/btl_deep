"""
Tab 2: Image-to-Image Search (Hình ảnh).
Minimalist layout for image-based product discovery.
"""
from __future__ import annotations

from typing import Any, Dict
from PIL import Image
import streamlit as st

from app.components.errors import load_sample_image, show_search_error
from app.components.results_view import render_results
from app.query_log import log_query
from app.engine_service import validate_and_load_image, ImageValidationError

# khóa -> (nhãn, tên luồng trong log độ trễ: tách riêng để không trộn p50/p95 của hai mô hình)
ENCODERS = {
    "siglip2": ("SigLIP2 (mặc định)", "image_to_image"),
    "mnv4": ("MobileNetV4 (so sánh)", "image_to_image_mnv4"),
}


def render_tab_image_to_image(service: Any, config: Dict[str, Any]) -> None:
    st.caption("Tìm kiếm sản phẩm tương đồng từ hình ảnh.")

    if "i2i_results" not in st.session_state:
        st.session_state["i2i_results"] = None
    if "i2i_elapsed_s" not in st.session_state:
        st.session_state["i2i_elapsed_s"] = 0.0

    encoder = st.radio(
        "Mô hình mã hóa ảnh", list(ENCODERS), format_func=lambda k: ENCODERS[k][0], horizontal=True, key="i2i_encoder",
        help="MobileNetV4 chỉ có nhánh ảnh nên chỉ thay được SigLIP2 ở luồng này. Điểm cosine của hai mô hình "
             "không cùng thang đo; hãy so thứ tự kết quả và thời gian. Nút Tìm tương tự luôn dùng SigLIP2.",
    )
    stream = ENCODERS[encoder][1]

    col_up, col_preview = st.columns([3, 2])
    img_to_search: Image.Image | None = None
    img_source = None

    with col_up:
        uploaded_file = st.file_uploader(
            "Tải ảnh sản phẩm (JPG, PNG, WebP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="i2i_file_uploader",
        )
        if st.toggle("Chụp ảnh bằng camera", key="i2i_cam_on"):
            shot = st.camera_input("Chụp ảnh sản phẩm", key="i2i_camera")
            if uploaded_file is None and shot is not None:
                uploaded_file = shot  # ảnh chụp đi cùng đường kiểm tra với ảnh tải lên
        use_sample = st.checkbox("Dùng ảnh mẫu từ gallery", value=False, key="i2i_use_sample")
        if use_sample:
            sample_ids = ["15970", "1855", "7990", "25947"]
            chosen_pid = st.selectbox("Chọn ảnh mẫu", sample_ids, index=0, key="i2i_sample_select")
            img_source = f"sample:{chosen_pid}"
            sample_path = service.sample_image_path(chosen_pid)
            img_to_search = load_sample_image(sample_path)
        elif uploaded_file is not None:
            img_source = f"upload:{uploaded_file.file_id}"
            try:
                img_to_search = validate_and_load_image(
                    file_data=uploaded_file.getvalue(),
                    filename=uploaded_file.name,
                )
            except ImageValidationError as ve:
                st.error(str(ve))
                img_to_search = None
            except Exception as e:  # đọc file upload lỗi (mất kết nối giữa chừng...) không được làm vỡ trang
                show_search_error(e)
                img_to_search = None

        btn_search = st.button("Tìm kiếm", type="primary", key="btn_i2i_submit", use_container_width=True)

    # Ảnh truy vấn đổi (tải ảnh khác / chọn mẫu khác / bỏ ảnh) hoặc đổi mô hình -> bỏ kết quả cũ
    img_source = (encoder, img_source)
    if st.session_state.get("i2i_img_source") != img_source:
        st.session_state["i2i_results"] = None
        st.session_state["i2i_img_source"] = img_source

    with col_preview:
        if img_to_search is not None:
            st.image(img_to_search, caption=f"Ảnh truy vấn ({img_to_search.size[0]}x{img_to_search.size[1]} px)", width=200)

    if btn_search and img_to_search is None:
        st.warning("Vui lòng tải ảnh lên hoặc chọn ảnh mẫu trước khi tìm kiếm.")
    elif btn_search:
        with st.spinner("Đang tìm kiếm..."):
            try:
                search = service.search_image_to_image_mnv4 if encoder == "mnv4" else service.search_image_to_image
                results, elapsed_ms = search(image_input=img_to_search, top_k=config["top_k"])
                st.session_state["i2i_results"] = results
                st.session_state["i2i_elapsed_s"] = elapsed_ms / 1000.0
                log_query(stream, elapsed_ms, config_id="model_only", gallery=config.get("gallery_name"),
                          top_k=config["top_k"], n_results=len(results))
            except Exception as e:
                log_query(stream, None, config_id="model_only", gallery=config.get("gallery_name"),
                          top_k=config["top_k"], ok=False, error=type(e).__name__)
                show_search_error(e)
                st.session_state["i2i_results"] = None

    saved_results = st.session_state.get("i2i_results")
    if saved_results is not None:
        elapsed_s = st.session_state.get("i2i_elapsed_s", 0.0)
        st.caption(f"Tìm thấy {len(saved_results)} kết quả trong {elapsed_s * 1000:.0f} ms bằng {ENCODERS[encoder][0].split(' (')[0]}")
        render_results(service, config, saved_results, key="i2i")
