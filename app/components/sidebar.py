"""
Sidebar component for Streamlit application.
Minimalist layout with clean selectboxes and consolidated system details.
"""
from __future__ import annotations

from typing import Any, Dict
import streamlit as st

from app.engine_service import DEFAULT_CIR_CONFIG, DEFAULT_T2I_CONFIG

# Cấu hình gốc = baseline trong báo cáo: cosine thuần của mô hình, không parser, không luật thuộc tính.
BASELINE_T2I_CONFIG = "model_only"
BASELINE_CIR_CONFIG = "cir_v1_01"
# khóa -> (nhãn hiển thị, cấu hình Text→Ảnh, cấu hình CIR); phần tử đầu là mặc định
CONFIG_MODES = {
    "best": ("Tốt nhất (mặc định)", DEFAULT_T2I_CONFIG, DEFAULT_CIR_CONFIG),
    "baseline": ("Gốc, không chỉnh sửa (baseline)", BASELINE_T2I_CONFIG, BASELINE_CIR_CONFIG),
}


def render_sidebar(service_metadata: Dict[str, Any]) -> Dict[str, Any]:
    with st.sidebar:
        st.markdown('<div class="sidebar-title">Cài đặt</div>', unsafe_allow_html=True)

        # 1. Gallery Selection
        gallery_options = {  # phần tử đầu là mặc định, khớp DEFAULT_GALLERY trong app/main.py
            "reference_plus_crawl_v4_s100k_gallery": "kho lớn: mọi nguồn trừ crawl_v3, chỉ ảnh đủ nhãn",
            "reference_gallery": "reference_gallery",
            "test_gallery": "test_gallery",
            "reference_plus_crawl_gallery": "kho gộp (Myntra + thương hiệu Việt Nam)",
            "reference_plus_crawl_v4_gallery": "kho gộp + màu bổ sung (crawl_v4)",
        }
        selected_gallery = st.selectbox(
            "Bộ sưu tập",
            options=list(gallery_options.keys()),
            format_func=lambda k: gallery_options[k],
            index=0,
            key="sidebar_gallery",
            help=(
                "test_gallery: 1,290 sản phẩm test split dùng để đánh giá chuẩn.\n"
                "reference_gallery: 38,646 sản phẩm catalog lớn (ước lượng lạc quan do chứa ảnh train).\n"
                "kho gộp: reference_gallery + ảnh crawl từ các thương hiệu Việt Nam (~48.700 sản phẩm), dùng để demo.\n"
                "kho lớn (mặc định): kho gộp + crawl_v4 + Shopping100k, chỉ ảnh đủ loại/màu/giới (~110.700 sản phẩm), dùng để demo."
            ),
        )

        # 2-3. Cấu hình: chọn giữa cấu hình tốt nhất và cấu hình gốc (baseline, chỉ dùng mô hình).
        # Các cấu hình trung gian (T2I_CONFIGS, CIR_CONFIGS) vẫn còn trong engine_service để script đánh giá tái lập số liệu.
        mode = st.radio(
            "Cấu hình tìm kiếm",
            options=list(CONFIG_MODES.keys()),
            format_func=lambda k: CONFIG_MODES[k][0],
            index=0,
            key="sidebar_config_mode",
            help=(
                f"Tốt nhất: {DEFAULT_T2I_CONFIG} / {DEFAULT_CIR_CONFIG} — mô hình + bộ phân tích câu tiếng Việt "
                "và luật loại/màu/giới tính.\n"
                f"Gốc: {BASELINE_T2I_CONFIG} / {BASELINE_CIR_CONFIG} — chỉ dùng mô hình (cosine thuần), "
                "không phân tích câu, không chỉnh sửa kết quả. Dùng để so sánh với baseline."
            ),
        )
        selected_t2i_cfg, selected_cir_cfg = CONFIG_MODES[mode][1], CONFIG_MODES[mode][2]
        st.markdown(
            f"""
            <div class="system-info-box">
                <div>Cấu hình Text - Ảnh: {selected_t2i_cfg}</div>
                <div>Cấu hình CIR: {selected_cir_cfg}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 4. Top-K Slider
        top_k = st.slider("Số lượng kết quả", min_value=1, max_value=100, value=10, step=1,
                          help="Hiển thị 10 sản phẩm mỗi trang. Bộ lọc thuộc tính lọc trên chừng này kết quả đầu.")

        # 5. Consolidated System Information Expander (collapsed by default)
        with st.expander("Thông tin hệ thống", expanded=False):
            device_str = service_metadata.get("device", "cpu")
            dev_name = service_metadata.get("device_name", "")
            vram_mb = service_metadata.get("vram_allocated_mb", 0.0)
            vram_gb = service_metadata.get("vram_total_gb", 0.0)
            vram_display = f"{vram_mb:.0f} MB / {vram_gb:.1f} GB" if vram_gb > 0 else "N/A"
            ckpt_hash = service_metadata.get("checkpoint_hash", "")
            short_hash = f"{ckpt_hash[:16]}..." if ckpt_hash else "N/A"
            total_items = service_metadata.get("total_items")
            total_items_str = f"{total_items:,} vector" if isinstance(total_items, int) else "N/A"
            guard_ok = service_metadata.get("hash_guard_ok")
            guard_str = "Hợp lệ" if guard_ok is True else ("Không hợp lệ" if guard_ok is False else "N/A")
            seed = service_metadata.get("seed", "N/A")

            st.markdown(
                f"""
                <div class="system-info-box">
                    <div>Thiết bị: {device_str} ({dev_name})</div>
                    <div>VRAM: {vram_display}</div>
                    <div>Checkpoint: {short_hash}</div>
                    <div>Hash Guard: {guard_str}</div>
                    <div>Quy mô gallery: {total_items_str}</div>
                    <div>Seed: {seed}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        log_query_text = st.toggle(
            "Lưu câu truy vấn vào log độ trễ", value=False, key="sidebar_log_text",
            help="Mỗi lần tìm kiếm ghi một dòng (luồng, cấu hình, số ms) vào %LOCALAPPDATA%\\FashionSearch\\logs\\queries.jsonl. "
                 "Mặc định tắt (không lưu nội dung câu). Bật thì đầu trang hiện cảnh báo đang lưu. Ảnh tải lên không bao giờ được lưu.",
        )

        return {
            "gallery_name": selected_gallery,
            "t2i_config_id": selected_t2i_cfg,
            "cir_config_id": selected_cir_cfg,
            "top_k": top_k,
            "log_query_text": log_query_text,
        }
