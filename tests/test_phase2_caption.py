"""Unit Tests for Phase 2: Dense Captioning Modules.
Tests prompts, deterministic merger, pilot sample integrity, and zero test leakage.
"""

import json
from pathlib import Path
import pytest

from src.caption.prompts import PROMPT_VERSION, INTERNVL2_PROMPT_TEMPLATE, VINTERN_PROMPT_TEMPLATE
from src.caption.merger import merge_caption_v1, clean_introductory_phrases, detect_and_resolve_conflicts


def test_prompts_structure():
    """Verify prompt templates comply with Law 4 and Phase 2 requirements."""
    assert PROMPT_VERSION == "v1.0"
    assert "<image>" in INTERNVL2_PROMPT_TEMPLATE
    assert "loại sản phẩm" in INTERNVL2_PROMPT_TEMPLATE
    assert "giới tính" in INTERNVL2_PROMPT_TEMPLATE
    assert "màu sắc" in INTERNVL2_PROMPT_TEMPLATE
    assert "<image>" in VINTERN_PROMPT_TEMPLATE


def test_clean_introductory_phrases():
    """Verify boilerplate prefixes are cleanly stripped."""
    text1 = "Trong hình là một chiếc áo thun nam màu đen cổ tròn."
    cleaned1 = clean_introductory_phrases(text1)
    assert not cleaned1.startswith("Trong hình là")
    assert not cleaned1.startswith("một chiếc")
    assert cleaned1.startswith("áo thun")


def test_detect_and_resolve_conflicts():
    """Verify gender conflicts are properly flagged and sanitized."""
    text = "Áo thun phong cách thể thao dành cho nam năng động."
    cleaned, conflicts = detect_and_resolve_conflicts(text, expected_gender_vi="nữ", expected_colour_vi="đen")
    assert len(conflicts) > 0
    assert "gender_conflict_male_in_female" in conflicts
    assert "dành cho nam" not in cleaned


def test_deterministic_merger():
    """Verify merge_v1 adheres to anchor prefix, conflict resolution, and max 128 tokens."""
    metadata = {
        "articleType_vi": "áo sơ mi",
        "gender_vi": "nam",
        "baseColour_vi": "trắng"
    }
    core_caption = "Bức ảnh chụp một chiếc áo sơ mi nam màu trắng dài tay cổ bẻ thanh lịch."
    res = merge_caption_v1(core_caption=core_caption, metadata=metadata, aux_caption="")
    
    assert res["version"] == "merge_v1.1"
    assert res["prefix"].lower().startswith("áo sơ mi nam màu trắng")
    assert res["token_len"] <= 128
    assert res["caption"].lower().startswith("áo sơ mi nam màu trắng")


LONG_AUX = (
    "Ảnh hiển thị một chiếc áo khoác ngoài màu trắng tinh khiết. Đây là một chiếc áo khoác ngoài nữ, "
    "có kiểu dáng đơn giản, lịch sự. Màu sắc chủ đạo là trắng, tạo cảm giác thanh lịch, nhẹ nhàng; "
    "chất liệu vải dày dặn, đường may tỉ mỉ, cổ áo bẻ, tay áo dài, có túi hai bên hông tiện dụng. "
) * 3


def test_merger_truncation_keeps_text_intact():
    """Caption quá 128 token: cắt theo ranh giới từ, không vỡ ký tự UTF-8, giữ dấu câu, chữ hoa và tiền tố."""
    from src.caption.merger import get_siglip_tokenizer
    meta = {"articleType_vi": "áo blazer", "gender_vi": "nữ", "baseColour_vi": "be"}
    res = merge_caption_v1(core_caption="", metadata=meta, aux_caption=LONG_AUX, max_tokens=128)
    cap = res["caption"]
    tok = get_siglip_tokenizer()
    assert res["token_len"] == len(tok.encode(cap, add_special_tokens=True)) <= 128
    assert "�" not in cap
    assert cap.startswith("Áo blazer nữ màu be. ")  # chữ hoa + dấu chấm của tiền tố còn nguyên
    assert cap.endswith((".", "!", "?"))
    # mọi từ trong caption là từ có thật trong chuỗi gốc (không có từ bị cắt dở)
    src_words = set(("Áo blazer nữ màu be. " + LONG_AUX).replace(".", " ").replace(",", " ").split())
    assert all(w.strip(".,;") in src_words for w in cap.split())
    assert res["token_len"] >= 100  # không cắt hụt quá nhiều


def test_merger_missing_metadata_not_printed_as_nan():
    """Màu / loại / giới thiếu (NaN, None, 'nan') không được in ra 'nan' trong caption."""
    aux = "Ảnh chụp một người đàn ông mặc quần jeans màu xanh."
    for missing in (float("nan"), None, "nan", "None"):
        res = merge_caption_v1("", {"articleType_vi": "quần jean", "gender_vi": "nam", "baseColour_vi": missing}, aux)
        assert "nan" not in res["caption"].lower().split() and "none" not in res["caption"].lower()
        assert res["caption"].startswith("Quần jean nam.")
    res = merge_caption_v1("", {"articleType_vi": float("nan"), "gender_vi": None, "baseColour_vi": "đen"}, aux)
    assert res["caption"].startswith("Trang phục unisex màu đen.")
    # chuỗi rỗng vẫn giữ là rỗng (dùng khi cố ý bỏ tiền tố metadata)
    res = merge_caption_v1("", {"articleType_vi": "", "gender_vi": "", "baseColour_vi": ""}, aux)
    assert not res["caption"].lower().startswith("trang phục")


def test_truncate_to_token_budget_short_text_unchanged():
    from src.caption.merger import get_siglip_tokenizer, truncate_to_token_budget
    tok = get_siglip_tokenizer()
    s = "Áo thun nam màu đen, cổ tròn."
    assert truncate_to_token_budget(s, tok, 128) == s
    out = truncate_to_token_budget("một hai ba bốn năm sáu bảy tám chín mười, mười một", tok, 8)
    assert len(tok.encode(out, add_special_tokens=True)) <= 8 and out.endswith(".") and "," not in out[-2:]
    # một "từ" dài hơn cả ngân sách: không được trả về chuỗi rỗng
    long_word = "a" * 2000
    out = truncate_to_token_budget(long_word, tok, 128)
    assert out and long_word.startswith(out) and len(tok.encode(out, add_special_tokens=True)) <= 128


def test_pilot_sample_integrity_and_zero_test_leak():
    """Verify pilot sample has 200 items, exactly 20 manual review items, and 0 test leakage."""
    pilot_path = Path("eval/pilot_200_sample.json")
    assert pilot_path.exists(), "pilot_200_sample.json missing"
    
    with open(pilot_path, "r", encoding="utf-8") as f:
        pilot_data = json.load(f)
        
    assert len(pilot_data) == 200
    
    # Check manual review count
    manual_reviews = [x for x in pilot_data if x.get("for_manual_review")]
    assert len(manual_reviews) == 20
    
    # Check split constraint: pilot must strictly come from train
    for item in pilot_data:
        assert item["split"] == "train"
        assert item["in_scope"] is True
        
    # Verify ZERO overlap with locked test_split.json
    test_split_path = Path("eval/test_split.json")
    assert test_split_path.exists(), "test_split.json missing"
    with open(test_split_path, "r", encoding="utf-8") as f:
        test_ids = set(str(x) for x in json.load(f))
        
    pilot_ids = set(str(x["product_id"]) for x in pilot_data)
    overlap = pilot_ids.intersection(test_ids)
    assert len(overlap) == 0, f"Critical violation: Pilot samples leaked into test split: {overlap}"


def test_conflict_resolution_and_gender_swapping():
    """Verify that female words in male garments are automatically fixed."""
    text_female_in_male = "áo thun nữ màu vàng tươi đẹp dành cho phụ nữ"
    cleaned, conflicts = detect_and_resolve_conflicts(text_female_in_male, expected_gender_vi="nam", expected_colour_vi="vàng")
    assert "gender_conflict_female_in_male" in conflicts
    assert "áo thun nam" in cleaned
    assert "dành cho phụ nữ" not in cleaned
    assert "nữ" not in cleaned


def test_batch_runner_schema_integrity():
    """Verify batch runner required columns and provenance tags."""
    from src.caption.batch_runner import CORE_MODEL_ID, AUX_MODEL_ID, CORE_REVISION, AUX_REVISION, SEED
    assert "InternVL2-2B" in CORE_MODEL_ID
    assert "Vintern-1B" in AUX_MODEL_ID
    assert SEED == 42
    assert len(CORE_REVISION) == 40
    assert len(AUX_REVISION) == 40
