"""
Service layer for Streamlit Application (Phase 6).
Handles:
- Hash Guard verification (Luật 6)
- Model & Faiss HNSW index loading (st.cache_resource)
- 4 Search Streams: Text->Image, Image->Image, CIR Catalog, CIR Upload
- Configuration mapping (cfg_v5_12, cfg_v5_11, cfg_v5_10, cfg_v5_09, cfg_v5_01, model_only, cir_v1_08, cir_v1_07, cir_v1_06, cir_v1_05, cir_v1_01)
- 3-tier taxonomy constraints & cross-domain guard (cfg_v5_10/11, cir_v1_06/07)
- In-memory image processing and validation (Luật 4, no disk writes for user uploads)
- Precise timing with torch.cuda.synchronize()
"""
from __future__ import annotations

from collections import Counter
import functools
import gc
import io
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageOps
import torch
import yaml

from src.model.siglip_model import checkpoint_settings, load_siglip_model
from src.preprocess.pipeline import SigLIPPreprocessor
from src.index.faiss_index import FaissHNSWIndex
from src.serve.parser import VietnameseQueryParser, compute_soft_attribute_match
from src.serve.parser_v3 import VietnameseQueryParserV3
from src.serve.query_rewriter import restore_diacritics_for_query_v3
from src.serve.taxonomy import get_taxonomy, match_query_taxonomy
from src.serve.colour_profile import FAM_IDX, VISUAL_BONUS, VISUAL_TAU, label_family, visual_colour_evidence


class HashGuardError(Exception):
    """Raised when checkpoint hash does not match index manifest (Rule 6)."""
    pass


class ImageValidationError(Exception):
    """Raised when an uploaded image fails validation."""
    pass


class IndexLoadError(Exception):
    """Raised when index/config files are missing, corrupted or inconsistent with each other."""
    pass


class SearchInputError(ValueError):
    """Raised when a search request is invalid (empty text, unknown config, bad top_k...)."""
    pass


class SearchRuntimeError(RuntimeError):
    """Raised when a search fails at runtime for a reason the user can act on (e.g. GPU out of memory)."""
    pass


T2I_CONFIGS = ("cfg_v5_12", "cfg_v5_11", "cfg_v5_10", "cfg_v5_09", "cfg_v5_01", "model_only")
CIR_CONFIGS = ("cir_v1_08", "cir_v1_07", "cir_v1_06", "cir_v1_05", "cir_v1_01")
# cfg_v5_12 / cir_v1_08 = cfg_v5_11 / cir_v1_07 + điểm màu kết hợp nhãn catalog và màu đo trên ảnh
# (src/serve/colour_profile.py, cần index/<gallery>/colour_profile.npy; thiếu tệp thì chỉ dùng nhãn như cũ).
V11_FAMILY = ("cfg_v5_11", "cfg_v5_12")
V07_FAMILY = ("cir_v1_07", "cir_v1_08")
# (cir_v1_09 — chỉ dùng nhãn màu, ưu tiên màu x3 — đã bỏ 27/11/2026 theo yêu cầu; kết quả cũ: reports/crawl_v3/cir_cases_v09)
COLOUR_PRIORITY_CONFIGS = {"cir_v1_08": 2.0}
VISUAL_COLOUR_CONFIGS = ("cfg_v5_12", "cir_v1_08")
# Mặc định = cấu hình tốt nhất trên bộ ngoài miền crawl_v2 (reports/crawl_v2_eval/report.md):
# cfg_v5_11 R@10 0.844 vs cfg_v5_09 0.676; cir_v1_07 R@10 0.717 vs cir_v1_05 0.358 (lần chạy đóng băng, checkpoint vit-1).
# Checkpoint vit-2 đang dùng: cfg_v5_11 0.872 vs 0.644; cir_v1_07 0.950 vs 0.317 (reports/crawl_v2_eval/vit2_sau_sua2).
# Số chính thức trên held-out v2 vẫn là cfg_v5_09 / cir_v1_05 — truyền config_id tường minh để tái lập.
DEFAULT_T2I_CONFIG = "cfg_v5_11"
# CIR mặc định cir_v1_08 (27/11/2026, người dùng chọn): = cir_v1_07 + màu đo trên ảnh + ưu tiên màu x2 khi câu nêu màu.
# Trên ảnh crawl mới (reports/crawl_v3/cir_cases): đổi màu 59,5% -> 68,0%, phủ định màu 45,8% -> 58,1%,
# đổi giới + màu 54,2% -> 74,5%; các dạng khác thay đổi < 1 điểm. Cần index/<gallery>/colour_profile.npy.
DEFAULT_CIR_CONFIG = "cir_v1_08"
MAX_TOP_K = 100
# Trường id_map chỉ để hiển thị/lọc trên giao diện (không tham gia xếp hạng): (khóa id_map, khóa trong kết quả)
DISPLAY_META_KEYS = (("brand", "brand"), ("productDisplayName", "display_name"), ("source_gallery", "source_gallery"))
MAX_QUERY_CHARS = 500  # tokenizer cắt ở 128 token; câu dài hơn thế này gần như chắc chắn là dán nhầm


def _check_request(text: Optional[str], top_k: Any, config_id: str, allowed: Tuple[str, ...],
                   field: str = "Câu truy vấn") -> str:
    """Kiểm tra tham số chung của một yêu cầu tìm kiếm; trả về text đã strip ('' nếu text là None)."""
    if config_id not in allowed:
        raise SearchInputError(f"Cấu hình '{config_id}' không hợp lệ. Chọn một trong: {', '.join(allowed)}.")
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or not (1 <= int(top_k) <= MAX_TOP_K):
        raise SearchInputError(f"Số lượng kết quả phải là số nguyên từ 1 đến {MAX_TOP_K} (nhận: {top_k!r}).")
    if text is None:
        return ""
    if not isinstance(text, str):
        raise SearchInputError(f"{field} phải là chuỗi văn bản.")
    text = text.strip()
    if len(text) > MAX_QUERY_CHARS:
        raise SearchInputError(f"{field} quá dài ({len(text)} ký tự, tối đa {MAX_QUERY_CHARS}).")
    return text


def _require_text(text: str, field: str) -> None:
    if not text:
        raise SearchInputError(f"{field} không được để trống.")


def _check_query_vector(vec: np.ndarray) -> np.ndarray:
    """Vector truy vấn phải hữu hạn và khác 0 (fp16 tràn số có thể sinh NaN/inf)."""
    vec = np.asarray(vec, dtype=np.float32)
    if not np.all(np.isfinite(vec)) or float(np.linalg.norm(vec)) < 1e-6:
        raise SearchRuntimeError(
            "Mô hình trả về vector truy vấn không hợp lệ (NaN/inf hoặc bằng 0). Hãy thử lại với đầu vào khác."
        )
    return vec


def _gpu_guard(fn):
    """Chuyển lỗi hết VRAM thành thông báo dễ hiểu và giải phóng cache để lần sau còn chạy được."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except torch.cuda.OutOfMemoryError as e:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise SearchRuntimeError(
                "GPU hết bộ nhớ khi xử lý yêu cầu. Hãy đóng ứng dụng khác đang dùng GPU rồi thử lại."
            ) from e
    return wrapper


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _to_rgb_upright(img: Image.Image) -> Image.Image:
    """Ảnh người dùng tải lên -> RGB đúng chiều:
    - xoay theo cờ EXIF (ảnh chụp điện thoại lưu điểm ảnh nằm ngang kèm cờ xoay);
    - ghép lên nền trắng nếu có kênh trong suốt (ảnh sản phẩm đã tách nền), giống nền trắng của ảnh catalog,
      thay vì để convert('RGB') biến nền trong suốt thành màu lưu sẵn trong điểm ảnh (thường là đen).
    Đo trên 30 ảnh test_gallery: tự truy xuất hạng 1 từ 29/30 lên 30/30 (PNG nền trong suốt)
    và từ 27/30 lên 30/30 (JPEG có cờ xoay). Ảnh gallery dựng index không đi qua hàm này."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")


def validate_and_load_image(file_data: Union[bytes, io.BytesIO], filename: str = "upload.jpg") -> Image.Image:
    """
    Validates uploaded image strictly in-memory:
    - Checks file extension
    - Checks byte size (<= 10MB)
    - Verifies valid image stream via Pillow
    - Converts to RGB
    - NEVER writes user image to disk
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Định dạng tệp '{ext}' không được hỗ trợ. Chỉ chấp nhận các định dạng: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    if isinstance(file_data, io.BytesIO):
        raw_bytes = file_data.getvalue()
    elif isinstance(file_data, bytes):
        raw_bytes = file_data
    else:
        raise ImageValidationError("Dữ liệu ảnh không hợp lệ (phải là bytes hoặc BytesIO).")

    if len(raw_bytes) == 0:
        raise ImageValidationError("Tệp tải lên rỗng (0 bytes).")

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        mb_size = len(raw_bytes) / (1024 * 1024)
        raise ImageValidationError(
            f"Dung lượng tệp ({mb_size:.2f} MB) vượt quá giới hạn cho phép (tối đa 10 MB)."
        )

    try:
        bio = io.BytesIO(raw_bytes)
        with Image.open(bio) as img_check:
            img_check.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img_raw:
            # Kiểm tra kích thước từ header TRƯỚC khi giải mã toàn bộ ảnh
            # (ảnh nén nhỏ nhưng kích thước cực lớn có thể làm cạn RAM khi convert).
            w, h = img_raw.size
            if w < 10 or h < 10:
                raise ImageValidationError(f"Kích thước ảnh quá nhỏ ({w}x{h} px). Yêu cầu tối thiểu 10x10 px.")
            if w > 8000 or h > 8000:
                raise ImageValidationError(f"Kích thước ảnh quá lớn ({w}x{h} px). Yêu cầu tối đa 8000x8000 px.")
            return _to_rgb_upright(img_raw)  # ảnh động (GIF/WebP động): chỉ lấy khung đầu
    except ImageValidationError:
        raise
    except Exception as e:
        raise ImageValidationError(f"Không thể giải mã hình ảnh. Tệp có thể bị lỗi hoặc hỏng định dạng ({e}).")


# Ảnh upload trùng (gần như) một sản phẩm gallery: cosine ảnh-ảnh >= ngưỡng này thì loại khỏi kết quả CIR Upload.
# Hiệu chỉnh: ảnh upload đúng file catalog cho cosine ~1.0; hai sản phẩm KHÁC nhau đạt >= 0.995 ở 0.47% sản phẩm
# của reference_gallery (đa số là ảnh trùng thật, cos >= 0.999), còn ở mức 0.99 là 1.73% -> chọn 0.995.
# SigLIP2 tách ảnh tốt hơn: láng giềng gần nhất >= 0.995 ở 0.43% sản phẩm (vit2 đo cùng cách: 0.97%) -> giữ 0.995.
NEAR_DUPLICATE_COSINE = 0.995

# Ảnh upload có cosine top-1 tới gallery thấp hơn ngưỡng này -> coi là không nhận diện được lĩnh vực (ràng buộc mềm + cảnh báo).
# Ngưỡng phụ thuộc mật độ gallery (gallery càng dày, ảnh lạ càng dễ có láng giềng gần) VÀ thang cosine của checkpoint.
# vit2 (SigLIP so400m-224):
# - test_gallery (1,290): 0.50 -> 7/31 ảnh không phải thời trang lọt qua, 9/300 ảnh thời trang thật bị chuyển sang ràng buộc mềm.
# - reference_gallery (38,646): 0.70 -> 6/32 ảnh lạ lọt qua, 0/300 ảnh thật bị chặn (0.50 để lọt 18/32).
# - reference_plus_crawl_gallery (~48,700): dùng lại 0.70 của reference_gallery (cùng cỡ mật độ lớn); chưa hiệu chỉnh riêng.
# SigLIP2 (so400m-patch16-256): cosine ảnh-ảnh thấp hơn vit2 khoảng 0.03-0.13 (trung vị top-1 của 300 ảnh thật
# crawl_v2_test: test_gallery 0.84 -> 0.71, reference_gallery 0.92 -> 0.83). Giữ nguyên 0.50/0.70 thì số ảnh thật bị
# chặn tăng 2 -> 21 và 19 -> 75 trên 300. Ngưỡng dưới đây chọn để số ảnh thật bị chặn ngang vit2 ở ngưỡng cũ
# (test 6/300, reference 19/300, gallery có crawl 0-1/300; ảnh có sẵn trong gallery thì bỏ chính nó).
# Ảnh lạ dùng 82 banner trong _quarantine/banner của crawl_v2-v4: proxy yếu vì phần lớn banner có quần áo
# (vit2 cũng để lọt 81/82 ở test_gallery), nên chỉ dùng để đối chiếu, không dùng để chọn ngưỡng.
_FASHION_MIN_TOP1 = {
    "vit2": ({"reference_gallery": 0.70, "reference_plus_crawl_gallery": 0.70,
              "reference_plus_crawl_v4_gallery": 0.70, "reference_plus_crawl_v4_s100k_gallery": 0.70}, 0.50),
    "siglip2": ({"reference_gallery": 0.60, "reference_plus_crawl_gallery": 0.65,
                 "reference_plus_crawl_v4_gallery": 0.65, "reference_plus_crawl_v4_s100k_gallery": 0.65}, 0.45),
}
_THRESH_KEY = "siglip2" if "siglip2" in str(checkpoint_settings()["model_name"]).lower() else "vit2"
FASHION_MIN_TOP1_COSINE_BY_GALLERY, FASHION_MIN_TOP1_COSINE = _FASHION_MIN_TOP1[_THRESH_KEY]


logger = logging.getLogger(__name__)


def _load_cfg() -> Dict[str, Any]:
    """config.yaml ở gốc dự án (chỉ để đọc lựa chọn bộ chạy mô hình)."""
    with open(Path(__file__).resolve().parents[1] / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_MODEL_CACHE: Dict[Tuple[str, str, str], Tuple[SigLIPPreprocessor, Any]] = {}


def _shared_model(ckpt_path: str, expected_hash: str, device: str) -> Tuple[SigLIPPreprocessor, Any]:
    """Nạp (preprocessor, model) một lần cho mỗi (checkpoint, hash, thiết bị); các gallery dùng chung.
    Hash Guard vẫn chạy ở lần nạp đầu (load_siglip_model kiểm SHA-256 của checkpoint)."""
    key = (ckpt_path, expected_hash, device)
    if key not in _MODEL_CACHE:
        pre = SigLIPPreprocessor(device=device)
        model = None
        backend = os.environ.get("APP_ENCODER_BACKEND") or _load_cfg().get("app", {}).get("encoder_backend", "pytorch")
        if device == "cuda" and str(backend) == "tensorrt":
            from src.model.trt_backend import attach_tensorrt, engines_available
            why = engines_available(expected_hash)
            if why is None:
                try:
                    # nạp trên CPU (Hash Guard vẫn chạy), hai tháp mã hóa được thay bằng engine TensorRT
                    model = attach_tensorrt(load_siglip_model(checkpoint_path=ckpt_path, expected_hash=expected_hash,
                                                              device="cpu", fp16=True))
                except Exception:  # noqa: BLE001 — lỗi TensorRT không được làm hỏng app: quay về PyTorch
                    logger.exception("Không chạy được TensorRT, quay về PyTorch")
                    model = None
                    gc.collect(); torch.cuda.empty_cache()
            else:
                logger.warning("Không dùng TensorRT: %s; chạy PyTorch", why)
        if model is None:
            model = load_siglip_model(checkpoint_path=ckpt_path, expected_hash=expected_hash,
                                      device=device, fp16=(device == "cuda"))
        _MODEL_CACHE[key] = (pre, model)
    return _MODEL_CACHE[key]


class AppSearchService:
    """
    Unified search service for Streamlit application.
    Enforces Rule 4 (Single Preprocessing Pipeline) and Rule 6 (Hash Guard).
    """

    def __init__(
        self,
        index_dir: str = "index/test_gallery",
        config_path: str = "config.yaml",
        device: Optional[str] = None,
        ef_search: int = 128,
        use_fast_ranking: bool = True,
    ) -> None:
        self.project_root = Path(__file__).resolve().parents[1]
        p_idx = Path(index_dir)
        self.index_dir = p_idx if p_idx.is_absolute() else (self.project_root / index_dir)
        p_cfg = Path(config_path)
        self.config_path = p_cfg if p_cfg.is_absolute() else (self.project_root / config_path)
        self.ef_search = ef_search
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fast_ranking = bool(use_fast_ranking)
        self._fast_index_ready = False
        self._tax_perm = None
        self._emb_by_tax_cpu = None
        self._emb_by_tax_gpu = None
        self._cprof_by_tax = None
        self._type_cache = None
        self._group_cache = None

        # 1. Load config
        if not self.config_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp cấu hình tại {self.config_path}")
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.cfg = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise IndexLoadError(f"Tệp cấu hình {self.config_path.name} sai cú pháp YAML: {e}") from e
        if not isinstance(self.cfg, dict):
            raise IndexLoadError(f"Tệp cấu hình {self.config_path.name} rỗng hoặc không phải dạng ánh xạ.")
        for section, key in (("checkpoint", "checkpoint_hash"), ("paths", "checkpoint_file")):
            if not isinstance(self.cfg.get(section), dict) or not self.cfg[section].get(key):
                raise IndexLoadError(f"Tệp cấu hình thiếu khóa bắt buộc '{section}.{key}'.")

        # 2. Hash Guard (Rule 6)
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Không tìm thấy manifest.json tại {manifest_path}")
        self.manifest = self._load_json(manifest_path)
        if not isinstance(self.manifest, dict):
            raise IndexLoadError(f"manifest.json trong {self.index_dir.name} không đúng định dạng (phải là object).")

        expected_hash = self.cfg["checkpoint"]["checkpoint_hash"].strip().lower()
        actual_manifest_hash = str(self.manifest.get("checkpoint_hash", "")).strip().lower()

        if actual_manifest_hash != expected_hash:
            raise HashGuardError(
                f"HASH GUARD TỪ CHỐI NẠP (Luật 6): Lệch mã băm SHA-256!\n"
                f"- Checkpoint trong config.yaml: {expected_hash}\n"
                f"- Manifest trong {self.index_dir.name}: {actual_manifest_hash}"
            )
        self.hash_guard_ok = True

        # 3. Load id_map and gallery embeddings (kiểm tra nhất quán trước khi nạp mô hình nặng)
        self.id_map: List[Dict[str, Any]] = self._load_json(self.index_dir / "id_map.json")
        if not isinstance(self.id_map, list) or not self.id_map:
            raise IndexLoadError(f"id_map.json trong {self.index_dir.name} rỗng hoặc không phải danh sách.")
        bad = [i for i, it in enumerate(self.id_map) if not isinstance(it, dict) or "item_id" not in it]
        if bad:
            raise IndexLoadError(f"id_map.json có {len(bad)} mục thiếu 'item_id' (vd. vị trí {bad[0]}).")

        self.item_id_to_idx = {str(item["item_id"]): i for i, item in enumerate(self.id_map)}
        if len(self.item_id_to_idx) != len(self.id_map):
            raise IndexLoadError(
                f"id_map.json có {len(self.id_map) - len(self.item_id_to_idx)} item_id bị trùng; "
                "không thể ánh xạ mã sản phẩm duy nhất."
            )
        emb_path = self._require_file(self.index_dir / "image_embeddings.npy")
        try:
            self.embeddings = np.load(emb_path).astype(np.float32)
        except Exception as e:
            raise IndexLoadError(f"Không đọc được {emb_path.name}: {e}") from e
        emb_dim = int(self.cfg["checkpoint"].get("embedding_dim", 1152))
        if self.embeddings.ndim != 2 or self.embeddings.shape != (len(self.id_map), emb_dim):
            raise IndexLoadError(
                f"Embedding gallery có shape {self.embeddings.shape}, kỳ vọng ({len(self.id_map)}, {emb_dim}) "
                "theo id_map.json và config — index có thể được dựng lệch phiên bản."
            )
        if not np.all(np.isfinite(self.embeddings)):
            raise IndexLoadError(f"{emb_path.name} chứa giá trị NaN/inf.")
        # Chuẩn hoá sẵn một lần lúc khởi tạo (exact search + lọc ảnh trùng khi upload dùng chung),
        # để không tính trong thời gian của truy vấn đầu tiên.
        self._emb_normed = None
        self._normed_embeddings()

        # Hồ sơ màu trên ảnh (tùy chọn, cho cfg_v5_12 / cir_v1_08)
        self.colour_profile = None
        cp_path = self.index_dir / "colour_profile.npy"
        if cp_path.is_file():
            try:
                cp = np.load(cp_path).astype(np.float32)
                if cp.ndim == 2 and cp.shape[0] == len(self.id_map):
                    self.colour_profile = cp
            except Exception:
                self.colour_profile = None

        # Load FAISS HNSW Index
        hnsw_path = self._require_file(self.index_dir / "faiss_hnsw.bin")
        try:
            self.hnsw = FaissHNSWIndex.load(hnsw_path, ef_search=self.ef_search)
        except Exception as e:
            raise IndexLoadError(f"Không đọc được {hnsw_path.name} (tệp hỏng hoặc sai định dạng FAISS): {e}") from e
        if self.hnsw.ntotal != len(self.id_map) or self.hnsw.index.d != emb_dim:
            raise IndexLoadError(
                f"faiss_hnsw.bin có {self.hnsw.ntotal} vector {self.hnsw.index.d}-d, nhưng id_map có "
                f"{len(self.id_map)} mục và embedding {emb_dim}-d — index lệch với id_map."
            )

        # 4. Load SigLIP Model & Preprocessor (Rule 4: identical preprocessing)
        ckpt_path = self._require_file(self.project_root / self.cfg["paths"]["checkpoint_file"], what="checkpoint")
        # Đổi gallery không nạp thêm bản model thứ hai (~1.7 GB VRAM fp16): dùng chung theo (checkpoint, hash, thiết bị).
        self.preprocessor, self.model = _shared_model(str(ckpt_path.resolve()), expected_hash, self.device)

        # 5. Vietnamese Parser
        self.parser = VietnameseQueryParser()
        self.parser_v3 = VietnameseQueryParserV3()  # dùng cho cfg_v5_11 và cir_v1_07 (DEV SET)

        # 6. Validate domain_ranking configuration weights
        dr_cfg = self.cfg.get("domain_ranking", {})
        w = dr_cfg.get("weights", {})
        if w:
            w_grp = abs(w.get("group_mismatch_penalty", 0.8))
            w_col = w.get("color_match_bonus", 0.4)
            w_typ = w.get("type_match_bonus", 0.5)
            w_typ_mis = abs(w.get("type_mismatch_penalty", 0.1))
            for ok, msg in ((w_grp > w_col, "|group_mismatch_penalty| phải > color_match_bonus"),
                            (w_typ > w_col, "type_match_bonus phải > color_match_bonus"),
                            (w_typ_mis < w_grp, "|type_mismatch_penalty| phải < |group_mismatch_penalty|")):
                if not ok:
                    raise IndexLoadError(f"Cấu hình domain_ranking.weights vi phạm: {msg}")

        # 7. Pha 3d: chuẩn bị cấu trúc tra cứu nhanh (đề xuất 1 + 2) ngay lúc nạp để truy vấn đầu không bị trễ
        if self.use_fast_ranking:
            self._ensure_fast_index()

    @staticmethod
    def _require_file(path: Path, what: str = "tệp index") -> Path:
        if not path.is_file():
            raise IndexLoadError(f"Không tìm thấy {what} tại {path}")
        return path

    @classmethod
    def _load_json(cls, path: Path) -> Any:
        cls._require_file(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise IndexLoadError(f"{path.name} trong {path.parent.name} bị hỏng (JSON không hợp lệ): {e}") from e

    def get_system_metadata(self) -> Dict[str, Any]:
        """Returns metadata for sidebar display."""
        vram_mb = 0.0
        vram_total_gb = 0.0
        device_name = "CPU"
        if torch.cuda.is_available() and "cuda" in self.device:
            device_name = torch.cuda.get_device_name(0)
            vram_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
            vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

        return {
            "device": self.device,
            "device_name": device_name,
            "vram_allocated_mb": vram_mb,
            "vram_total_gb": vram_total_gb,
            "checkpoint_hash": self.cfg["checkpoint"]["checkpoint_hash"],
            "index_name": self.index_dir.name,
            "total_items": len(self.id_map),
            "hash_guard_ok": getattr(self, "hash_guard_ok", False),
            "ef_search": self.ef_search,
            "seed": self.cfg.get("seed", 42),
            "is_reference_gallery": "reference" in self.index_dir.name,
        }

    def _execute_ranking(
        self,
        query_vec: np.ndarray,
        top_k: int = 10,
        parsed_query: Optional[Dict[str, Any]] = None,
        config_id: str = "cfg_v5_09",
        candidate_pool: int = 100,
        hnsw: Optional[FaissHNSWIndex] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes search ranking and scores computation for legacy configurations:
        - cfg_v5_09: gamma=1.0, tier_soft (mf + 0.5 if mf >= 0.999)
        - cfg_v5_01: gamma=1.5, tier_soft (mf + 0.5 if mf >= 0.999)
        - model_only: gamma=0.0 (pure cosine)
        - cir_v1_05: gamma=1.0, tier_soft
        - cir_v1_01: gamma=0.0 (pure cosine)
        """
        if config_id in ("cfg_v5_09", "cir_v1_05"):
            gamma = 1.0
            use_bonus = True
        elif config_id == "cfg_v5_01":
            gamma = 1.5
            use_bonus = True
        else:
            gamma = 0.0
            use_bonus = False

        fetch_k = top_k if not use_bonus else min(len(self.id_map), max(top_k, candidate_pool))
        scores, indices = (hnsw or self.hnsw).search(query_vec, top_k=fetch_k)
        cand_scores = scores[0]
        cand_indices = indices[0]

        results = []
        for rank_idx, (idx, base_score) in enumerate(zip(cand_indices, cand_scores)):
            if idx < 0:
                continue
            meta = dict(self.id_map[int(idx)])
            base_cos = float(base_score)
            bonus = 0.0

            if use_bonus and parsed_query and gamma > 0:
                mf = compute_soft_attribute_match(parsed_query, meta, gender_policy="hybrid")
                if mf > 0.0:
                    tier_b = 0.5 if mf >= 0.999 else 0.0
                    bonus = gamma * (mf + tier_b)

            final_score = base_cos + bonus
            raw_path = meta.get("path", "")
            img_full_path = self.project_root / raw_path

            tax = get_taxonomy(meta)

            results.append({
                "rank": rank_idx + 1,
                "item_id": str(meta.get("item_id", meta.get("product_id", "N/A"))),
                "product_id": str(meta.get("product_id", meta.get("item_id", "N/A"))),
                "title": " ".join(str(meta.get(k) or "").strip() for k in ("gender", "baseColour", "articleType") if meta.get(k)) or f"Sản phẩm #{meta.get('item_id')}",
                "articleType": meta.get("articleType", "N/A"),
                "gender": meta.get("gender", "N/A"),
                "baseColour": meta.get("baseColour", "N/A"),
                "domain": tax[0],
                "group": tax[1],
                "image_path": str(img_full_path),
                "cosine_score": base_cos,
                "attribute_bonus": bonus,
                "final_score": final_score,
                "index_pos": int(idx),
            })

        if use_bonus:
            results.sort(key=lambda x: x["final_score"], reverse=True)
            for new_rank, r in enumerate(results[:top_k], 1):
                r["rank"] = new_rank

        return self._attach_image_exists(results[:top_k])

    def _attach_image_exists(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Kiểm tra file ảnh chỉ cho các kết quả trả về, không cho cả pool ứng viên
        (stat đĩa ~0.03 ms/ảnh khi nóng; cả 38.646 ảnh của reference_gallery mất ~3 s).
        Đồng thời gắn thông tin chỉ để hiển thị/lọc (thương hiệu, tên gốc, nguồn) — không ảnh hưởng thứ hạng."""
        id_map = getattr(self, "id_map", None) or []
        for r in results:
            r["image_exists"] = Path(r["image_path"]).exists()
            pos = r.get("index_pos")
            if isinstance(pos, int) and 0 <= pos < len(id_map):
                meta = id_map[pos]
                for src_key, dst_key in DISPLAY_META_KEYS:
                    if dst_key not in r and meta.get(src_key) not in (None, ""):
                        r[dst_key] = meta.get(src_key)
        return results

    def item_image_path(self, item_id: str) -> Optional[Path]:
        """Đường dẫn ảnh của sản phẩm trong gallery đang nạp (None nếu ID không có trong gallery)."""
        idx = self.item_id_to_idx.get(str(item_id).strip())
        if idx is None:
            return None
        raw_path = self.id_map[idx].get("path", "")
        return (self.project_root / raw_path) if raw_path else None

    def sample_image_path(self, item_id: str) -> Path:
        """Ảnh mẫu cho tab upload: ưu tiên ảnh trong gallery, nếu không có thì lấy từ fashion-dataset."""
        p = self.item_image_path(item_id)
        if p is not None and p.exists():
            return p
        return self.project_root / "data" / "fashion-dataset" / "images" / f"{item_id}.jpg"

    def _normed_embeddings(self) -> np.ndarray:
        """Ma trận embedding đã chuẩn hoá L2 (tính một lần rồi cache)."""
        emb_n = getattr(self, "_emb_normed", None)
        if emb_n is None:
            emb_n = self.embeddings / np.maximum(np.linalg.norm(self.embeddings, axis=1, keepdims=True), 1e-12)
            self._emb_normed = emb_n
        return emb_n

    def _ensure_fast_index(self) -> None:
        """Pha 3d (đề xuất 1 + 2): chuẩn bị cấu trúc tra cứu nhanh một lần cho gallery.
        - Sắp ổn định embedding đã chuẩn hóa L2 theo (domain, group, type) để mỗi loại và mỗi nhóm là lát cắt liên tiếp.
        - Lưu sẵn mảng (tid, gens, cols, cprof_sub) theo loại và nhóm (tránh dựng lại mỗi truy vấn).
        - Giữ một bản fp32 liên tiếp trên GPU nếu đủ VRAM; thiếu VRAM tự lui về CPU liên tiếp.
        """
        if getattr(self, "_fast_index_ready", False):
            return
        id_map = self.id_map
        n = len(id_map)
        tax_list = [get_taxonomy(mm) for mm in id_map]
        order = sorted(
            range(n),
            key=lambda i: (str(tax_list[i][0] or ""), str(tax_list[i][1] or ""), str(tax_list[i][2] or "")),
        )
        perm = np.asarray(order, dtype=np.int64)
        self._tax_perm = perm

        emb_n = self._normed_embeddings()
        emb_by_tax = np.ascontiguousarray(emb_n[perm], dtype=np.float32)
        self._emb_by_tax_cpu = emb_by_tax

        self._emb_by_tax_gpu = None
        dev = str(getattr(self, "device", "cpu"))
        if torch.cuda.is_available() and "cuda" in dev:
            try:
                self._emb_by_tax_gpu = torch.from_numpy(emb_by_tax).to(dev)
            except (torch.cuda.OutOfMemoryError, RuntimeError):
                torch.cuda.empty_cache()
                self._emb_by_tax_gpu = None

        all_gens = np.asarray([id_map[int(i)].get("gender") for i in perm])
        all_cols = np.asarray([id_map[int(i)].get("baseColour") for i in perm])
        cprof = getattr(self, "colour_profile", None)
        all_cprof = np.ascontiguousarray(cprof[perm], dtype=np.float32) if cprof is not None else None
        self._cprof_by_tax = all_cprof

        type_spans: Dict[Any, List[Tuple[int, int]]] = {}
        group_spans: Dict[Tuple[Any, Any], Tuple[int, int]] = {}
        i = 0
        while i < n:
            d0, g0, t0 = tax_list[int(perm[i])]
            j = i + 1
            while j < n and tax_list[int(perm[j])] == (d0, g0, t0):
                j += 1
            type_spans.setdefault(t0, []).append((i, j))
            gk = (d0, g0)
            if gk not in group_spans:
                group_spans[gk] = (i, j)
            else:
                group_spans[gk] = (group_spans[gk][0], j)
            i = j

        self._type_cache: Dict[Any, Tuple[Optional[Tuple[int, int]], np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
        for t0, spans in type_spans.items():
            if len(spans) == 1:
                s, e = spans[0]
                self._type_cache[t0] = (
                    (s, e),
                    perm[s:e],
                    all_gens[s:e],
                    all_cols[s:e],
                    all_cprof[s:e] if all_cprof is not None else None,
                )
            else:
                idxs = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in spans])
                self._type_cache[t0] = (
                    None,
                    perm[idxs],
                    all_gens[idxs],
                    all_cols[idxs],
                    all_cprof[idxs] if all_cprof is not None else None,
                )

        self._group_cache: Dict[Tuple[Any, Any], Tuple[Tuple[int, int], np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
        for gk, (s, e) in group_spans.items():
            self._group_cache[gk] = (
                (s, e),
                perm[s:e],
                all_gens[s:e],
                all_cols[s:e],
                all_cprof[s:e] if all_cprof is not None else None,
            )

        self._fast_index_ready = True

    def release_gpu_index(self) -> None:
        """Giải phóng ma trận embedding trên GPU của gallery này (giữ nguyên mô hình dùng chung _MODEL_CACHE
        và bản CPU liên tiếp _emb_by_tax_cpu để dịch vụ vẫn an toàn nếu được gọi lại)."""
        if getattr(self, "_emb_by_tax_gpu", None) is not None:
            self._emb_by_tax_gpu = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _dot_tax_slice(
        self,
        span: Optional[Tuple[int, int]],
        ids: np.ndarray,
        qv_np: np.ndarray,
        precomputed_sims_tax: Optional[Any] = None,
    ) -> np.ndarray:
        """Nhân vô hướng vector truy vấn (đã chuẩn hóa L2) với một lát cắt liên tiếp của gallery (GPU fp32 hoặc CPU)."""
        if precomputed_sims_tax is not None and span is not None:
            part = precomputed_sims_tax[span[0]:span[1]]
            return part.cpu().numpy() if isinstance(part, torch.Tensor) else part
        emb_gpu = getattr(self, "_emb_by_tax_gpu", None)
        if span is not None and emb_gpu is not None:
            with torch.no_grad():
                qv_t = torch.from_numpy(qv_np).to(emb_gpu.device)
                return (emb_gpu[span[0]:span[1]] @ qv_t).cpu().numpy()
        if span is not None:
            return self._emb_by_tax_cpu[span[0]:span[1]] @ qv_np
        return self._normed_embeddings()[ids] @ qv_np

    def _find_near_duplicates(self, ref_img_emb: torch.Tensor) -> Tuple[set, Optional[Any]]:
        """Tìm các sản phẩm gallery gần trùng ảnh tải lên (cosine >= NEAR_DUPLICATE_COSINE).
        Trả về (tập index_pos gần trùng, vector cosine toàn kho theo thứ tự _tax_perm nếu dùng nhánh nhanh)."""
        if getattr(self, "use_fast_ranking", True):
            self._ensure_fast_index()
            emb_gpu = getattr(self, "_emb_by_tax_gpu", None)
            if emb_gpu is not None:
                with torch.no_grad():
                    qv_t = ref_img_emb.detach().float().reshape(-1)
                    if qv_t.device != emb_gpu.device:
                        qv_t = qv_t.to(emb_gpu.device)
                    qv_t = qv_t / torch.linalg.vector_norm(qv_t).clamp_min(1e-12)
                    sims_t = emb_gpu @ qv_t
                    hit = torch.nonzero(sims_t >= NEAR_DUPLICATE_COSINE, as_tuple=False).view(-1).cpu().numpy()
                return set(self._tax_perm[hit].tolist()), sims_t
            img_vec = ref_img_emb.detach().float().cpu().numpy().reshape(-1)
            img_vec = img_vec / max(float(np.linalg.norm(img_vec)), 1e-12)
            sims_tax = self._emb_by_tax_cpu @ img_vec
            hit = np.flatnonzero(sims_tax >= NEAR_DUPLICATE_COSINE)
            return set(self._tax_perm[hit].tolist()), sims_tax

        img_vec = ref_img_emb.float().cpu().numpy().reshape(-1)
        img_vec = img_vec / max(float(np.linalg.norm(img_vec)), 1e-12)
        sims_all = self._normed_embeddings() @ img_vec
        return set(np.flatnonzero(sims_all >= NEAR_DUPLICATE_COSINE).tolist()), None

    def _inject_type_candidates(
        self,
        cand_indices: np.ndarray,
        cand_scores: np.ndarray,
        query_vec: np.ndarray,
        target_type: str,
        inject_attr_match: bool,
        target_gender: Optional[str],
        target_color: Optional[str],
        cprof: Optional[np.ndarray],
        precomputed_sims_tax: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Khối inject_type trong _execute_ranking_3tier (tách hàm để đo bước D2 và hỗ trợ cờ use_fast_ranking)."""
        if getattr(self, "use_fast_ranking", True):
            self._ensure_fast_index()
            entry = self._type_cache.get(target_type)
            if entry is None:
                return cand_indices, cand_scores
            span, tid, gens, cols, cprof_t = entry
            if not len(tid):
                return cand_indices, cand_scores
            qv = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
            cs = self._dot_tax_slice(span, tid, qv, precomputed_sims_tax)
            top = list(np.argsort(-cs)[:30])
            if inject_attr_match and (target_gender or target_color):
                g_ok = ((gens == target_gender) | (gens == "Unisex")) if target_gender else np.ones(len(tid), bool)
                c_ok = (cols == target_color) if target_color else np.ones(len(tid), bool)
                masks = [g_ok, g_ok & c_ok]
                if target_color and cprof is not None and cprof_t is not None:
                    fam = label_family(target_color)
                    if fam is not None:
                        masks.append(g_ok & ~c_ok & (cprof_t[:, FAM_IDX[fam]] >= VISUAL_TAU))
                for mask in masks:
                    sub = np.flatnonzero(mask)
                    if len(sub):
                        top.extend(sub[np.argsort(-cs[sub])[:30]].tolist())
            have = set(int(x) for x in cand_indices if x >= 0)
            add_i, add_s = [], []
            for j in top:
                ii = int(tid[j])
                if ii not in have:
                    have.add(ii)
                    add_i.append(ii)
                    add_s.append(float(cs[j]))
            if add_i:
                cand_indices = np.concatenate([np.asarray(cand_indices), np.asarray(add_i, dtype=np.int64)])
                cand_scores = np.concatenate([np.asarray(cand_scores, dtype=np.float32), np.asarray(add_s, dtype=np.float32)])
            return cand_indices, cand_scores

        # Nhánh gốc trước Pha 3d (giữ nguyên để đối chiếu khi use_fast_ranking=False)
        tmap = getattr(self, "_type_index_map", None)
        if tmap is None:
            tmap = {}
            for ii, mm in enumerate(self.id_map):
                tmap.setdefault(get_taxonomy(mm)[2], []).append(ii)
            self._type_index_map = {k: np.asarray(v, dtype=np.int64) for k, v in tmap.items()}
            tmap = self._type_index_map
        tid = tmap.get(target_type)
        if tid is not None and len(tid):
            qv = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
            emb = np.asarray(self.embeddings, dtype=np.float32)[tid]
            en = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
            cs = en @ qv
            top = list(np.argsort(-cs)[:30])
            if inject_attr_match and (target_gender or target_color):
                gens = np.asarray([self.id_map[int(i)].get("gender") for i in tid])
                cols = np.asarray([self.id_map[int(i)].get("baseColour") for i in tid])
                g_ok = np.isin(gens, [target_gender, "Unisex"]) if target_gender else np.ones(len(tid), bool)
                c_ok = (cols == target_color) if target_color else np.ones(len(tid), bool)
                masks = [g_ok, g_ok & c_ok]
                if target_color and cprof is not None:
                    fam = label_family(target_color)
                    if fam is not None:
                        masks.append(g_ok & ~c_ok & (cprof[tid, FAM_IDX[fam]] >= VISUAL_TAU))
                for mask in masks:
                    sub = np.flatnonzero(mask)
                    top.extend(sub[np.argsort(-cs[sub])[:30]].tolist())
            have = set(int(x) for x in cand_indices if x >= 0)
            add_i, add_s = [], []
            for j in top:
                ii = int(tid[j])
                if ii not in have:
                    have.add(ii)
                    add_i.append(ii)
                    add_s.append(float(cs[j]))
            cand_indices = np.concatenate([np.asarray(cand_indices), np.asarray(add_i, dtype=np.int64)])
            cand_scores = np.concatenate([np.asarray(cand_scores, dtype=np.float32), np.asarray(add_s, dtype=np.float32)])
        return cand_indices, cand_scores

    def _inject_colour_priority_candidates(
        self,
        cand_indices: np.ndarray,
        cand_scores: np.ndarray,
        query_vec: np.ndarray,
        target_domain: str,
        target_group: str,
        target_gender: Optional[str],
        target_color: str,
        cprof: Optional[np.ndarray],
        precomputed_sims_tax: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Khối bổ sung cùng nhóm cho colour_priority (tách hàm để đo bước D2 và hỗ trợ cờ use_fast_ranking)."""
        if getattr(self, "use_fast_ranking", True):
            self._ensure_fast_index()
            entry = self._group_cache.get((target_domain, target_group))
            if entry is None:
                return cand_indices, cand_scores
            span, gid, gens, cols, cprof_g = entry
            if not len(gid):
                return cand_indices, cand_scores
            ok = ((gens == target_gender) | (gens == "Unisex")) if target_gender else np.ones(len(gid), bool)
            c_ok = cols == target_color
            fam = label_family(target_color)
            if cprof is not None and cprof_g is not None and fam is not None:
                c_ok = c_ok | (cprof_g[:, FAM_IDX[fam]] >= VISUAL_TAU)
            sub_local = np.flatnonzero(ok & c_ok)
            if len(sub_local):
                qv = np.asarray(query_vec, dtype=np.float32).reshape(-1)
                qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
                if precomputed_sims_tax is not None or getattr(self, "_emb_by_tax_gpu", None) is not None:
                    cs_all = self._dot_tax_slice(span, gid, qv, precomputed_sims_tax)
                    cs = cs_all[sub_local]
                else:
                    cs = self._emb_by_tax_cpu[span[0] + sub_local] @ qv
                sub = gid[sub_local]
                have = set(int(x) for x in cand_indices if x >= 0)
                pick = [(int(sub[j]), float(cs[j])) for j in np.argsort(-cs)[:30] if int(sub[j]) not in have]
                if pick:
                    cand_indices = np.concatenate([np.asarray(cand_indices), np.asarray([p_[0] for p_ in pick], dtype=np.int64)])
                    cand_scores = np.concatenate([np.asarray(cand_scores, dtype=np.float32), np.asarray([p_[1] for p_ in pick], dtype=np.float32)])
            return cand_indices, cand_scores

        # Nhánh gốc trước Pha 3d
        gmap = getattr(self, "_group_index_map", None)
        if gmap is None:
            gmap = {}
            for ii, mm in enumerate(self.id_map):
                gmap.setdefault(get_taxonomy(mm)[:2], []).append(ii)
            self._group_index_map = {k: np.asarray(v, dtype=np.int64) for k, v in gmap.items()}
            gmap = self._group_index_map
        gid = gmap.get((target_domain, target_group))
        if gid is not None and len(gid):
            gens = np.asarray([self.id_map[int(i)].get("gender") for i in gid])
            cols = np.asarray([self.id_map[int(i)].get("baseColour") for i in gid])
            ok = np.isin(gens, [target_gender, "Unisex"]) if target_gender else np.ones(len(gid), bool)
            c_ok = cols == target_color
            fam = label_family(target_color)
            if cprof is not None and fam is not None:
                c_ok = c_ok | (cprof[gid, FAM_IDX[fam]] >= VISUAL_TAU)
            sub = gid[ok & c_ok]
            if len(sub):
                qv = np.asarray(query_vec, dtype=np.float32).reshape(-1)
                qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
                cs = self._normed_embeddings()[sub] @ qv
                have = set(int(x) for x in cand_indices if x >= 0)
                pick = [(int(sub[j]), float(cs[j])) for j in np.argsort(-cs)[:30] if int(sub[j]) not in have]
                if pick:
                    cand_indices = np.concatenate([np.asarray(cand_indices), np.asarray([p_[0] for p_ in pick], dtype=np.int64)])
                    cand_scores = np.concatenate([np.asarray(cand_scores, dtype=np.float32), np.asarray([p_[1] for p_ in pick], dtype=np.float32)])
        return cand_indices, cand_scores

    def _exact_search(self, query_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Cosine chính xác tới toàn bộ gallery, sắp giảm dần (cùng định dạng [1, N] với hnsw.search)."""
        qv = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        if getattr(self, "use_fast_ranking", True):
            self._ensure_fast_index()
            emb_gpu = getattr(self, "_emb_by_tax_gpu", None)
            if emb_gpu is not None:
                with torch.no_grad():
                    qv_t = torch.from_numpy(qv).to(emb_gpu.device)
                    sims_t = emb_gpu @ qv_t
                    vals, ord_t = torch.sort(sims_t, descending=True)
                    orig_ord = self._tax_perm[ord_t.cpu().numpy()]
                    return vals.cpu().numpy()[None, :].astype(np.float32), orig_ord[None, :].astype(np.int64)
        emb_n = self._normed_embeddings()
        sims = emb_n @ qv
        order = np.argsort(-sims)
        return sims[order][None, :].astype(np.float32), order[None, :].astype(np.int64)

    def _execute_ranking_3tier(
        self,
        query_vec: np.ndarray,
        top_k: int = 10,
        target_domain: Optional[str] = None,
        target_group: Optional[str] = None,
        target_type: Optional[str] = None,
        target_gender: Optional[str] = None,
        target_color: Optional[str] = None,
        domain_hard_filter: bool = True,
        unrecognized_domain_warning: bool = False,
        gender_scale: float = 1.0,
        inject_attr_match: bool = False,
        inject_type: bool = False,
        avoid_colours: Optional[List[str]] = None,
        avoid_genders: Optional[List[str]] = None,
        visual_colour: bool = False,
        colour_priority: float = 0.0,
        precomputed_sims_tax: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes 3-tier taxonomy ranking & cross-domain guard:
        - Domain hard filter: completely excludes candidates from different domains.
        - Soft ranking within domain: type match bonus, group mismatch penalty, color/gender bonuses.
        """
        dr_cfg = self.cfg.get("domain_ranking", {})
        pool_k = dr_cfg.get("candidate_pool_k", 200)
        weights = dr_cfg.get("weights", {})

        w_dom_mis = weights.get("domain_mismatch_penalty", 2.0)
        w_grp_mis = weights.get("group_mismatch_penalty", 0.8)
        w_typ_mis = weights.get("type_mismatch_penalty", 0.1)
        w_typ_match = weights.get("type_match_bonus", 0.5)
        w_col_match = weights.get("color_match_bonus", 0.4)
        w_gen_match = weights.get("gender_match_bonus", 0.2) * gender_scale
        w_gen_mis = weights.get("gender_mismatch_penalty", 0.2) * gender_scale
        cprof = self.colour_profile if visual_colour else None
        # colour_priority (cir_v1_08 khi câu chỉnh sửa NÊU màu): màu người dùng gõ phải thắng việc giữ đúng loại của ảnh gốc.
        # Thứ tự mong muốn: đúng loại+đúng màu > cùng nhóm+đúng màu > đúng loại+màu cũ (trước đây áo khoác đen
        # + "màu vàng" ra 3 áo khoác vàng rồi 7 áo khoác đen vì thưởng loại 0,85 > thưởng màu 0,75 và cosine cao).
        # colour_priority = hệ số nhân thưởng màu (0 = tắt). cir_v1_08: 2 (cộng thêm bằng chứng màu trên ảnh).
        w_col_eff = w_col_match * (colour_priority if (colour_priority and target_color) else 1.0)

        def colour_evidence(idx: int, meta: Dict[str, Any], colour: str) -> float:
            """Bằng chứng sản phẩm có màu `colour`: nhãn catalog (0/1), cộng VISUAL_BONUS × bằng chứng trên ảnh (nếu bật)."""
            label_ok = 1.0 if meta.get("baseColour") == colour else 0.0
            if cprof is None:
                return label_ok
            vis = visual_colour_evidence(cprof[idx], colour, VISUAL_TAU)
            return label_ok if vis is None else label_ok + VISUAL_BONUS * vis

        total_items = len(self.id_map)
        k_steps = [pool_k, min(400, total_items), min(800, total_items), total_items]
        k_steps = sorted(list(dict.fromkeys(k_steps)))

        results = []
        for fetch_k in k_steps:
            fetch_k = min(total_items, max(top_k, fetch_k))
            if fetch_k >= total_items:
                # Bước cuối: HNSW với k = toàn bộ gallery chỉ trả được phần đồ thị duyệt tới (vd. 916/38,646, còn lại -1),
                # nên lĩnh vực mục tiêu nằm xa vector truy vấn có thể bị bỏ sót hoàn toàn -> tính cosine chính xác.
                scores, indices = self._exact_search(query_vec)
            else:
                scores, indices = self.hnsw.search(query_vec, top_k=fetch_k)
            cand_scores = scores[0]
            cand_indices = indices[0]

            if inject_type and target_type:
                # DEV SET: loại sản phẩm hiếm có cosine thấp có thể nằm ngoài pool -> bổ sung top-N cùng loại theo cosine
                cand_indices, cand_scores = self._inject_type_candidates(
                    cand_indices, cand_scores, query_vec, target_type,
                    inject_attr_match, target_gender, target_color, cprof,
                    precomputed_sims_tax=precomputed_sims_tax,
                )

            if colour_priority and target_color and target_domain and target_group:
                # bổ sung top-30 theo cosine trong CÙNG NHÓM (vd. Áo), đúng giới, đúng màu (nhãn hoặc ảnh)
                cand_indices, cand_scores = self._inject_colour_priority_candidates(
                    cand_indices, cand_scores, query_vec, target_domain, target_group,
                    target_gender, target_color, cprof,
                    precomputed_sims_tax=precomputed_sims_tax,
                )

            results = []
            for idx, base_score in zip(cand_indices, cand_scores):
                if idx < 0:
                    continue
                meta = dict(self.id_map[int(idx)])
                base_cos = float(base_score)

                d_c, g_c, t_c = get_taxonomy(meta)

                # Rule 1: Hard filter on domain (if enabled and target_domain is known)
                if domain_hard_filter and target_domain and d_c != target_domain:
                    continue

                tax_bonus = 0.0
                tax_penalty = 0.0
                col_bonus = 0.0
                gen_bonus = 0.0

                if target_domain:
                    if d_c == target_domain:
                        if target_group:
                            if g_c == target_group:
                                if target_type:
                                    if t_c == target_type:
                                        tax_bonus += w_typ_match
                                    else:
                                        tax_penalty += w_typ_mis
                            else:
                                tax_penalty += w_grp_mis
                    else:
                        tax_penalty += w_dom_mis

                if target_color:
                    col_bonus += w_col_eff * colour_evidence(int(idx), meta, target_color)
                if avoid_colours:
                    # màu người dùng phủ định ('không phải màu đen'): trừ đúng bằng mức thưởng màu
                    col_bonus -= w_col_match * max(colour_evidence(int(idx), meta, c) for c in avoid_colours)

                if target_gender:
                    cand_gen = meta.get("gender")
                    if cand_gen == target_gender:
                        gen_bonus += w_gen_match
                    elif cand_gen == "Unisex":
                        gen_bonus += w_gen_match * 0.5
                    else:
                        gen_bonus -= w_gen_mis
                if avoid_genders and meta.get("gender") in avoid_genders and meta.get("gender") != target_gender:
                    # giới tính người dùng phủ định ('không phải cho nam'): trừ như lệch giới tính
                    gen_bonus -= w_gen_mis

                bonus_net = tax_bonus - tax_penalty + col_bonus + gen_bonus
                final_score = base_cos + bonus_net

                raw_path = meta.get("path", "")
                img_full_path = self.project_root / raw_path

                results.append({
                    "rank": 0,
                    "item_id": str(meta.get("item_id", meta.get("product_id", "N/A"))),
                    "product_id": str(meta.get("product_id", meta.get("item_id", "N/A"))),
                    "title": " ".join(str(meta.get(k) or "").strip() for k in ("gender", "baseColour", "articleType") if meta.get(k)) or f"Sản phẩm #{meta.get('item_id')}",
                    "articleType": meta.get("articleType", "N/A"),
                    "gender": meta.get("gender", "N/A"),
                    "baseColour": meta.get("baseColour", "N/A"),
                    "domain": d_c,
                    "group": g_c,
                    "image_path": str(img_full_path),
                    "cosine_score": base_cos,
                    "tax_bonus": tax_bonus,
                    "tax_penalty": tax_penalty,
                    "color_bonus": col_bonus,
                    "gender_bonus": gen_bonus,
                    "attribute_bonus": bonus_net,
                    "final_score": final_score,
                    "constraint_mode": "Cứng (loại bỏ khác lĩnh vực)" if (domain_hard_filter and target_domain) else "Mềm",
                    "unrecognized_domain": unrecognized_domain_warning,
                    "index_pos": int(idx),
                })

            if len(results) >= top_k or not domain_hard_filter or not target_domain or fetch_k >= total_items:
                break

        results.sort(key=lambda x: x["final_score"], reverse=True)
        final_top = results[:top_k]
        for r_idx, r in enumerate(final_top, start=1):
            r["rank"] = r_idx

        return self._attach_image_exists(final_top)

    @_gpu_guard
    def search_text_to_image(
        self,
        query_text: str,
        config_id: str = DEFAULT_T2I_CONFIG,
        top_k: int = 10
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
        """
        Stream 1: Text-to-Image.
        Encodes query_text with SigLIP text encoder, applies parser, and re-ranks.
        Supports cfg_v5_10 (3-tier taxonomy guard) and legacy cfg_v5_09 / cfg_v5_01 / model_only.
        Returns: (results, parsed_attributes, elapsed_ms)
        """
        query_text = _check_request(query_text, top_k, config_id, T2I_CONFIGS)
        _require_text(query_text, "Câu truy vấn")
        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # cfg_v5_11 (DEV SET): khôi phục dấu trước khi encode (đúng mô tả docs bước 1) + parser v3
        is_v11 = config_id in V11_FAMILY
        encode_text = restore_diacritics_for_query_v3(query_text) if is_v11 else query_text

        # Rule 4: single preprocessing path
        inputs = self.preprocessor.preprocess_single_text(encode_text, device=self.device)
        with torch.no_grad():
            emb = self.model.encode_text(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask")
            )
            q_vec = _check_query_vector(emb.float().cpu().numpy())

        if config_id == "model_only":
            parsed = {}
        elif is_v11:
            parsed = self.parser_v3.parse(query_text)
        else:
            parsed = self.parser.parse(query_text)

        if config_id in ("cfg_v5_10",) + V11_FAMILY:
            tax_match = match_query_taxonomy(query_text, parsed)
            t_dom = tax_match["domain"]
            t_grp = tax_match["group"]
            t_typ = tax_match["articleType"]
            t_col = parsed.get("baseColour", [None])[0] if parsed.get("baseColour") else None
            t_gen = parsed.get("gender")

            results = self._execute_ranking_3tier(
                query_vec=q_vec,
                top_k=top_k,
                target_domain=t_dom,
                target_group=t_grp,
                target_type=t_typ,
                target_gender=t_gen,
                target_color=t_col,
                domain_hard_filter=(t_dom is not None),
                unrecognized_domain_warning=False,
                inject_type=is_v11,
                gender_scale=(3.0 if is_v11 else 1.0),  # DEV SET: giới tính nêu tường minh phải thắng thưởng màu
                avoid_colours=parsed.get("neg_baseColour"),
                avoid_genders=parsed.get("neg_gender"),
                visual_colour=(config_id in VISUAL_COLOUR_CONFIGS),
            )
        else:
            results = self._execute_ranking(
                query_vec=q_vec,
                top_k=top_k,
                parsed_query=parsed,
                config_id=config_id
            )

        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return results, parsed, elapsed_ms

    @_gpu_guard
    def search_image_to_image(
        self,
        image_input: Union[Image.Image, Path, str],
        top_k: int = 10
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Stream 2: Image-to-Image.
        Pure vision similarity (always model_only, no text parser).
        Returns: (results, elapsed_ms)
        """
        _check_request(None, top_k, "model_only", ("model_only",))
        if image_input is None:
            raise SearchInputError("Chưa có ảnh truy vấn.")
        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        pixel_values = self.preprocessor.preprocess_single_image(
            image_input, device=self.device, half_precision=(self.device == "cuda")
        )
        with torch.no_grad():
            img_emb = self.model.encode_image(pixel_values)
            q_vec = _check_query_vector(img_emb.float().cpu().numpy())

        results = self._execute_ranking(
            query_vec=q_vec,
            top_k=top_k,
            parsed_query=None,
            config_id="model_only"
        )

        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return results, elapsed_ms

    @_gpu_guard
    def search_image_to_image_mnv4(self, image_input: Image.Image, top_k: int = 10) -> Tuple[List[Dict[str, Any]], float]:
        """Ảnh→Ảnh với MobileNetV4 thay cho nhánh ảnh SigLIP2 (để so sánh, chỉ trang kỹ thuật dùng): cosine thuần
        trên chỉ mục riêng index/mnv4/<gallery>. Mô hình và chỉ mục nạp ở lần gọi đầu, không tính vào elapsed_ms.
        Returns: (results, elapsed_ms)"""
        from src.serve import mnv4_retrieval as mnv4

        _check_request(None, top_k, "model_only", ("model_only",))
        if image_input is None:
            raise SearchInputError("Chưa có ảnh truy vấn.")
        try:
            encoder = mnv4.get_encoder(self.device)
            if getattr(self, "_mnv4_hnsw", None) is None:
                self._mnv4_hnsw = mnv4.load_index(self.index_dir, encoder.checkpoint_hash, ef_search=self.ef_search)
        except mnv4.MNV4IndexError as e:
            raise SearchInputError(str(e)) from e
        t0 = time.perf_counter()
        q_vec = _check_query_vector(encoder.encode_images([image_input]))
        results = self._execute_ranking(query_vec=q_vec, top_k=top_k, config_id="model_only", hnsw=self._mnv4_hnsw)
        return results, (time.perf_counter() - t0) * 1000.0

    def search_similar_by_item(self, item_id: str, top_k: int = 10) -> Tuple[List[Dict[str, Any]], float]:
        """"Tìm tương tự" từ một sản phẩm đã có trong gallery: cosine thuần (model_only) giữa vector ảnh đã lưu
        của sản phẩm và gallery, bỏ chính nó. Không chạy lại encoder nên không cần GPU.
        Returns: (results, elapsed_ms)"""
        _check_request(None, top_k, "model_only", ("model_only",))
        pid_clean = str(item_id if item_id is not None else "").strip()
        if not pid_clean:
            raise SearchInputError("Mã sản phẩm không được để trống.")
        idx = self.item_id_to_idx.get(pid_clean)
        if idx is None:
            raise SearchInputError(f"Không tìm thấy mã sản phẩm '{pid_clean}' trong bộ sưu tập đang chọn.")
        t0 = time.perf_counter()
        q_vec = np.array(self.embeddings[idx : idx + 1], dtype=np.float32)
        k = min(len(self.id_map), int(top_k) + 1)
        results = self._execute_ranking(query_vec=q_vec, top_k=k, parsed_query=None, config_id="model_only")
        results = [r for r in results if r.get("index_pos") != idx][: int(top_k)]
        for r_i, r in enumerate(results, start=1):
            r["rank"] = r_i
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return results, elapsed_ms

    def item_details(self, item_id: str) -> Optional[Dict[str, Any]]:
        """Thông tin một sản phẩm trong gallery (cho trang chi tiết); None nếu không có."""
        idx = self.item_id_to_idx.get(str(item_id).strip())
        if idx is None:
            return None
        meta = dict(self.id_map[idx])
        meta["image_path"] = str(self.project_root / meta.get("path", "")) if meta.get("path") else ""
        meta["index_pos"] = idx
        return meta

    @_gpu_guard
    def search_cir_catalog(
        self,
        product_id: str,
        modifier_text: str,
        config_id: str = DEFAULT_CIR_CONFIG,
        top_k: int = 10,
        exclude_reference: bool = True,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
        """
        Stream 3: CIR Catalog.
        exclude_reference: loại chính sản phẩm tham chiếu khỏi kết quả (mặc định). Truyền False để tái lập
        số liệu eval cũ của cir_v1_05/cir_v1_06 (trước đây sản phẩm gốc có thể nằm trong top-k).
        Takes a catalog product_id, uses pre-indexed vector, fuses with modifier_text.
        Supports cir_v1_06 (3-tier taxonomy preservation) and legacy cir_v1_05 / cir_v1_01.
        Returns: (results, parsed_attributes, elapsed_ms)
        """
        modifier_text = _check_request(modifier_text, top_k, config_id, CIR_CONFIGS, field="Yêu cầu chỉnh sửa")
        _require_text(modifier_text, "Yêu cầu chỉnh sửa")
        pid_clean = str(product_id if product_id is not None else "").strip()
        if not pid_clean:
            raise SearchInputError("Mã sản phẩm không được để trống.")
        if pid_clean not in self.item_id_to_idx:
            # SearchInputError là lớp con của ValueError: mã gọi cũ bắt ValueError vẫn chạy như trước
            raise SearchInputError(
                f"Không tìm thấy mã sản phẩm '{pid_clean}' trong bộ sưu tập đang chọn. "
                "Kiểm tra lại mã, chọn một gợi ý tham chiếu, hoặc dùng tab \"Kết hợp (Tải lên)\" với ảnh của bạn."
            )

        cat_idx = self.item_id_to_idx[pid_clean]

        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        ref_vec = self.embeddings[cat_idx : cat_idx + 1]
        if config_id in V07_FAMILY:
            # combiner chưa huấn luyện hiệu quả: dùng vector ảnh tham chiếu + ràng buộc thuộc tính (DEV SET);
            # câu chỉnh sửa chỉ đi qua parser nên không cần chạy text encoder
            q_vec = np.array(ref_vec, dtype=np.float32)
        else:
            mod_inputs = self.preprocessor.preprocess_single_text(modifier_text, device=self.device)
            with torch.no_grad():
                mod_txt_emb = self.model.encode_text(
                    input_ids=mod_inputs["input_ids"],
                    attention_mask=mod_inputs.get("attention_mask")
                )
                ref_img_emb = torch.from_numpy(ref_vec).to(self.device)
                if self.device == "cuda":
                    ref_img_emb = ref_img_emb.half()
                cir_emb = self.model.cir_combiner(ref_img_emb, mod_txt_emb)
                q_vec = cir_emb.float().cpu().numpy()
        q_vec = _check_query_vector(q_vec)

        if config_id in V07_FAMILY:
            parsed = self.parser_v3.parse(modifier_text)
        else:
            parsed = self.parser.parse(modifier_text) if config_id != "cir_v1_01" else {}

        if config_id == "cir_v1_06" or config_id in V07_FAMILY:
            ref_meta = self.id_map[cat_idx]
            ref_d, ref_g, ref_t = get_taxonomy(ref_meta)
            ref_gen = ref_meta.get("gender")

            # Check if modifier requested a change of domain/type
            mod_tax = match_query_taxonomy(modifier_text, parsed)
            if mod_tax["domain"] is not None:
                target_d = mod_tax["domain"]
                target_g = mod_tax["group"]
                target_t = mod_tax["articleType"]
            else:
                # PRESERVE reference product's domain, group, and type!
                target_d = ref_d
                target_g = ref_g
                target_t = ref_t

            neg_gens = parsed.get("neg_gender") or []
            # giữ giới tính gốc khi modifier không nêu, trừ khi chính giới tính đó bị phủ định
            target_gen = parsed.get("gender") or (ref_gen if ref_gen not in neg_gens else None)
            target_col = parsed.get("baseColour", [None])[0] if parsed.get("baseColour") else None
            neg_cols = parsed.get("neg_baseColour") or []
            if config_id in V07_FAMILY and target_col is None and ref_meta.get("baseColour") not in neg_cols:
                target_col = ref_meta.get("baseColour")  # giữ màu gốc khi modifier không đổi màu

            results = self._execute_ranking_3tier(
                query_vec=q_vec,
                top_k=top_k + (1 if (exclude_reference or config_id in V07_FAMILY) else 0),
                target_domain=target_d,
                target_group=target_g,
                target_type=target_t,
                target_gender=target_gen,
                target_color=target_col,
                domain_hard_filter=True,
                unrecognized_domain_warning=False,
                # cir_v1_07: khi modifier nêu giới tính tường minh, giới tính phải thắng màu gốc được giữ lại
                gender_scale=(5.0 if (config_id in V07_FAMILY and (parsed.get("gender") or parsed.get("neg_gender"))) else 1.0),
                inject_type=(config_id in V07_FAMILY),
                inject_attr_match=(config_id in V07_FAMILY),
                avoid_colours=neg_cols,
                avoid_genders=neg_gens,
                visual_colour=(config_id in VISUAL_COLOUR_CONFIGS),
                colour_priority=(COLOUR_PRIORITY_CONFIGS.get(config_id, 0.0) if parsed.get("baseColour") else 0.0),
            )
        else:
            results = self._execute_ranking(
                query_vec=q_vec,
                top_k=top_k + (1 if exclude_reference else 0),
                parsed_query=parsed,
                config_id=config_id
            )

        if config_id in V07_FAMILY and parsed.get("baseColour"):
            parsed = dict(parsed)
            parsed["colour_supply"] = self._colour_supply(target_t, target_gen, target_col)
        if exclude_reference or config_id in V07_FAMILY:
            results = [r for r in results if str(r.get("item_id", "")) != pid_clean][:top_k]
            for r_i, r in enumerate(results, start=1):
                r["rank"] = r_i

        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return results, parsed, elapsed_ms

    def _predict_image_taxonomy(
        self, img_emb: torch.Tensor
    ) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], bool, Optional[str]]:
        """
        Infers taxonomy of an uploaded image via top-5 nearest neighbors in gallery.
        Runs in < 1 ms without external dependencies.
        Returns: (domain, group, type, gender, is_confident, colour)
        colour: màu đa số của các láng giềng thuộc đúng (lĩnh vực, nhóm, loại) đã bầu.
        """
        q_vec = img_emb.float().cpu().numpy()
        scores, indices = self.hnsw.search(q_vec, top_k=5)
        cand_scores = scores[0]
        cand_indices = indices[0]

        min_top1 = FASHION_MIN_TOP1_COSINE_BY_GALLERY.get(self.index_dir.name, FASHION_MIN_TOP1_COSINE)
        if len(cand_scores) == 0 or cand_scores[0] < min_top1:
            return (None, None, None, None, False, None)

        tax_votes = []
        gen_votes = []
        col_votes = []
        for idx in cand_indices:
            if idx >= 0:
                meta = self.id_map[int(idx)]
                tax_votes.append(get_taxonomy(meta))
                gen_votes.append(meta.get("gender"))
                col_votes.append(meta.get("baseColour"))

        if not tax_votes:
            return (None, None, None, None, False, None)

        # Bầu theo tầng: nhóm chỉ bầu trong lĩnh vực thắng, loại chỉ bầu trong nhóm thắng,
        # để (lĩnh vực, nhóm, loại) luôn nhất quán (vd. 3 phiếu Giày + 2 phiếu cùng một nhóm Túi
        # không được ra nhóm Túi trong lĩnh vực Giày).
        top_dom = Counter([t[0] for t in tax_votes]).most_common(1)[0]
        top_grp = Counter([t[1] for t in tax_votes if t[0] == top_dom[0]]).most_common(1)[0]
        top_typ = Counter([t[2] for t in tax_votes if t[0] == top_dom[0] and t[1] == top_grp[0]]).most_common(1)[0]
        top_gen = Counter([g for g in gen_votes if g]).most_common(1)[0][0] if any(gen_votes) else None

        win = (top_dom[0], top_grp[0], top_typ[0])
        cols = [c for t, c in zip(tax_votes, col_votes) if t == win and c]
        top_col = Counter(cols).most_common(1)[0][0] if cols else None

        is_confident = (top_dom[1] >= 3)
        return (top_dom[0], top_grp[0], top_typ[0], top_gen, is_confident, top_col)

    def _colour_supply(self, t_type: Optional[str], gender: Optional[str], colour: Optional[str]) -> Optional[Dict[str, Any]]:
        """Số sản phẩm trong gallery cùng loại, đúng giới (hoặc unisex), có nhãn màu `colour` — để báo khi kho thiếu."""
        if not (t_type and colour):
            return None
        cnt = getattr(self, "_supply_counter", None)
        if cnt is None:
            cnt = Counter((get_taxonomy(m)[2], m.get("gender"), m.get("baseColour")) for m in self.id_map)
            self._supply_counter = cnt
        n = cnt[(t_type, gender, colour)] + (cnt[(t_type, "Unisex", colour)] if gender and gender != "Unisex" else 0)             if gender else sum(v for (t, _, c), v in cnt.items() if t == t_type and c == colour)
        return {"type": t_type, "gender": gender, "colour": colour, "n_supply": int(n)}

    def _infer_upload(self, img_emb: torch.Tensor) -> Dict[str, Any]:
        """Như _predict_image_taxonomy, kèm số phiếu (trên 5 láng giềng) của nhóm thắng — chỉ để báo cho người dùng
        khi ảnh mơ hồ (DEV crawl_v2: 5/5 phiếu đúng nhóm 87%, <= 4/5 chỉ 27-51%). Đã thử bỏ ràng buộc nhóm khi
        <= 4/5 phiếu: trên 3.587 ảnh crawl, kết quả đúng ở nhóm truy vấn đó giảm (đổi màu 44% -> 22%) nên không dùng."""
        d, g, t, gen, conf, col = self._predict_image_taxonomy(img_emb)
        votes = 0
        if d is not None:
            q_vec = img_emb.float().detach().cpu().numpy()
            _, indices = self.hnsw.search(q_vec, top_k=5)
            votes = sum(1 for i in indices[0] if i >= 0 and get_taxonomy(self.id_map[int(i)])[:2] == (d, g))
        return {"domain": d, "group": g, "type": t, "gender": gen, "is_confident": conf, "colour": col,
                "group_votes": votes}

    @_gpu_guard
    def search_cir_upload(
        self,
        uploaded_image: Image.Image,
        modifier_text: str,
        config_id: str = DEFAULT_CIR_CONFIG,
        top_k: int = 10,
        exclude_near_duplicates: bool = True,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
        """
        Stream 4: CIR Upload.
        exclude_near_duplicates: loại các sản phẩm gallery gần như trùng ảnh upload
        (cosine ảnh >= NEAR_DUPLICATE_COSINE), vd. khi người dùng tải lên chính ảnh có trong catalog.
        Takes an in-memory PIL image, encodes via SigLIP vision, fuses with modifier_text.
        Supports cir_v1_06 (3-tier taxonomy preservation) and legacy cir_v1_05 / cir_v1_01.
        Returns: (results, parsed_attributes, elapsed_ms)
        """
        modifier_text = _check_request(modifier_text, top_k, config_id, CIR_CONFIGS, field="Yêu cầu chỉnh sửa")
        _require_text(modifier_text, "Yêu cầu chỉnh sửa")
        if uploaded_image is None:
            raise SearchInputError("Chưa có ảnh tham chiếu.")
        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        pixel_values = self.preprocessor.preprocess_single_image(
            uploaded_image, device=self.device, half_precision=(self.device == "cuda")
        )

        with torch.no_grad():
            ref_img_emb = self.model.encode_image(pixel_values)
            if config_id in V07_FAMILY:
                # câu chỉnh sửa chỉ đi qua parser: không chạy text encoder
                q_vec = ref_img_emb.float().cpu().numpy()
            else:
                mod_inputs = self.preprocessor.preprocess_single_text(modifier_text, device=self.device)
                mod_txt_emb = self.model.encode_text(
                    input_ids=mod_inputs["input_ids"],
                    attention_mask=mod_inputs.get("attention_mask")
                )
                cir_emb = self.model.cir_combiner(ref_img_emb, mod_txt_emb)
                q_vec = cir_emb.float().cpu().numpy()
        q_vec = _check_query_vector(q_vec)

        if config_id in V07_FAMILY:
            parsed = self.parser_v3.parse(modifier_text)
        else:
            parsed = self.parser.parse(modifier_text) if config_id != "cir_v1_01" else {}

        # Đếm trước các sản phẩm gallery gần như trùng ảnh upload để lấy dư đúng số đó,
        # đảm bảo vẫn đủ top_k kết quả sau khi loại.
        near_dup_pos: set = set()
        precomputed_sims_tax = None
        if exclude_near_duplicates:
            near_dup_pos, sims_tax = self._find_near_duplicates(ref_img_emb)
            if config_id in V07_FAMILY:
                precomputed_sims_tax = sims_tax
        fetch_k = top_k + len(near_dup_pos)

        if config_id == "cir_v1_06" or config_id in V07_FAMILY:
            inf = self._infer_upload(ref_img_emb)
            inf_d, inf_g, inf_t, inf_gen = inf["domain"], inf["group"], inf["type"], inf["gender"]
            is_confident, inf_col = inf["is_confident"], inf["colour"]

            # Check if modifier requested a change of domain/type
            mod_tax = match_query_taxonomy(modifier_text, parsed)
            if mod_tax["domain"] is not None:
                target_d = mod_tax["domain"]
                target_g = mod_tax["group"]
                target_t = mod_tax["articleType"]
                hard_filter = True
                unrec_warn = False
            elif is_confident:
                target_d = inf_d
                target_g = inf_g
                target_t = inf_t
                hard_filter = True
                unrec_warn = False
            else:
                # Unrecognized domain or out-of-catalog image: fallback to soft constraint
                target_d = None
                target_g = None
                target_t = None
                hard_filter = False
                unrec_warn = True

            neg_gens = parsed.get("neg_gender") or []
            target_gen = parsed.get("gender") or (inf_gen if inf_gen not in neg_gens else None)
            target_col = parsed.get("baseColour", [None])[0] if parsed.get("baseColour") else None
            neg_cols = parsed.get("neg_baseColour") or []
            if config_id in V07_FAMILY and target_col is None and is_confident and inf_col not in neg_cols:
                # Giữ màu của ảnh tải lên khi modifier không đổi màu (giống CIR Catalog giữ màu sản phẩm gốc);
                # ảnh không nhận diện được thì không đoán màu.
                target_col = inf_col
            # thông tin cho giao diện: ảnh được hiểu là gì và ràng buộc nào được áp dụng
            parsed = dict(parsed)
            parsed["upload_inference"] = {
                "domain": inf_d, "group": inf_g, "type": inf_t, "gender": inf_gen, "colour": inf_col,
                "group_votes": inf["group_votes"],
                "constraint": ("theo câu chỉnh sửa" if mod_tax["domain"] is not None else
                               "chỉ lĩnh vực" if (target_d and not target_g) else
                               "lĩnh vực, nhóm và loại" if target_d else "không"),
            }

            results = self._execute_ranking_3tier(
                query_vec=q_vec,
                top_k=fetch_k,
                target_domain=target_d,
                target_group=target_g,
                target_type=target_t,
                target_gender=target_gen,
                target_color=target_col,
                domain_hard_filter=hard_filter,
                unrecognized_domain_warning=unrec_warn,
                gender_scale=(5.0 if (config_id in V07_FAMILY and (parsed.get("gender") or parsed.get("neg_gender"))) else 1.0),
                inject_type=(config_id in V07_FAMILY),
                inject_attr_match=(config_id in V07_FAMILY),
                avoid_colours=neg_cols,
                avoid_genders=neg_gens,
                visual_colour=(config_id in VISUAL_COLOUR_CONFIGS),
                colour_priority=(COLOUR_PRIORITY_CONFIGS.get(config_id, 0.0) if parsed.get("baseColour") else 0.0),
                precomputed_sims_tax=precomputed_sims_tax,
            )
        else:
            results = self._execute_ranking(
                query_vec=q_vec,
                top_k=fetch_k,
                parsed_query=parsed,
                config_id=config_id
            )

        if config_id in V07_FAMILY and parsed.get("baseColour"):
            parsed = dict(parsed)
            parsed["colour_supply"] = self._colour_supply(target_t, target_gen, target_col)
        if near_dup_pos:
            results = [r for r in results if int(r["index_pos"]) not in near_dup_pos]
        results = results[:top_k]
        for r_i, r in enumerate(results, start=1):
            r["rank"] = r_i

        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return results, parsed, elapsed_ms
