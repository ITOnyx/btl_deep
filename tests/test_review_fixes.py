"""Kiểm thử hồi quy cho các lỗi đã sửa sau lần rà soát mã nguồn (24/11/2026).

- Phủ định màu trong parser v3 ('không phải màu đen' không phải màu đích).
- Khôi phục dấu bổ sung từ vựng v3 nhưng không đổi câu nào của held-out v2.
- image_exists chỉ gắn cho kết quả trả về.
- Các gallery dùng chung một bản mô hình.
- CIR Upload cir_v1_07 giữ màu của ảnh tải lên khi câu chỉnh sửa không đổi màu.
"""
import json
from pathlib import Path

import pytest
from PIL import Image

from src.serve.parser_v3 import VietnameseQueryParserV3
from src.serve.query_rewriter import restore_diacritics_for_query, restore_diacritics_for_query_v3

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def parser():
    return VietnameseQueryParserV3()


@pytest.mark.parametrize("query, neg", [
    ("không phải màu đen", ["Black"]),
    ("khong phai mau den", ["Black"]),
    ("áo thun nam không phải màu trắng", ["White"]),
    ("trừ màu đỏ", ["Red"]),
    ("ngoại trừ đỏ", ["Red"]),
])
def test_negated_colour_is_not_target(parser, query, neg):
    res = parser.parse(query)
    assert res.get("neg_baseColour") == neg
    assert not set(neg) & set(res["baseColour"])


@pytest.mark.parametrize("query, colours", [
    ("nhưng màu đỏ", ["Red"]),
    ("áo đen không phải đỏ", ["Black"]),
    ("đồng hồ nam kim loại thép không gỉ màu bạc", ["Steel", "Silver"]),
    ("áo ngực đen không gọng", ["Black"]),
])
def test_non_negated_colours_unchanged(parser, query, colours):
    res = parser.parse(query)
    assert res["baseColour"] == colours


def test_restore_v3_adds_vocab():
    assert restore_diacritics_for_query_v3("dep lao nam") == "dép lào nam"
    assert restore_diacritics_for_query_v3("quan lot nu") == "quần lót nữ"
    assert restore_diacritics_for_query_v3("áo thun nam") == "áo thun nam"  # câu đã có dấu giữ nguyên


def test_restore_v3_does_not_change_heldout():
    """Held-out v2 đã dùng để báo số: thay đổi bảng khôi phục dấu không được làm đổi câu nào."""
    path = ROOT / "eval" / "test_queries_heldout_v2.json"
    if not path.exists():
        pytest.skip("thiếu eval/test_queries_heldout_v2.json")
    queries = [q["query"] for q in json.load(open(path, encoding="utf-8"))["queries"]]
    changed = [q for q in queries if restore_diacritics_for_query(q) != restore_diacritics_for_query_v3(q)]
    assert changed == []


@pytest.fixture(scope="module")
def service():
    from app.engine_service import AppSearchService
    if not (ROOT / "index" / "test_gallery" / "manifest.json").exists():
        pytest.skip("thiếu index/test_gallery")
    return AppSearchService(index_dir="index/test_gallery", config_path="config.yaml")


def test_image_exists_only_on_returned_results(service):
    results, _, _ = service.search_text_to_image("áo thun nam màu xám", "cfg_v5_11", 5)
    assert len(results) == 5
    assert all("image_exists" in r for r in results)


def test_galleries_share_one_model(service):
    from app.engine_service import AppSearchService
    if not (ROOT / "index" / "reference_gallery" / "manifest.json").exists():
        pytest.skip("thiếu index/reference_gallery")
    other = AppSearchService(index_dir="index/reference_gallery", config_path="config.yaml")
    assert other.model is service.model
    assert other.preprocessor is service.preprocessor


def test_cir_upload_v107_keeps_uploaded_colour(service):
    """Ảnh tải lên là một sản phẩm catalog; câu chỉnh sửa chỉ đổi giới tính -> phần lớn Top-10 giữ màu gốc."""
    pairs = json.load(open(ROOT / "eval" / "cir_eval_test.json", encoding="utf-8"))["pairs"]
    p = next(p for p in pairs if p["changed_attr"] == "gender")
    img = Image.open(ROOT / p["ref_image_path"].replace("\\", "/")).convert("RGB")
    results, parsed, _ = service.search_cir_upload(img, p["modifier_vi"], "cir_v1_07", 10)
    assert not parsed.get("baseColour")
    ref_colour = p["ref_attrs"]["baseColour"]
    assert sum(r["baseColour"] == ref_colour for r in results) >= 5


def test_cir_negated_reference_colour_not_kept(service):
    """'không phải màu <màu gốc>': CIR Catalog không được giữ màu gốc làm màu đích."""
    ref = next(m for m in service.id_map if m.get("baseColour") == "Black" and m.get("articleType") == "Tshirts")
    results, parsed, _ = service.search_cir_catalog(ref["item_id"], "không phải màu đen", "cir_v1_07", 10)
    assert parsed.get("neg_baseColour") == ["Black"]
    assert sum(r["baseColour"] == "Black" for r in results) <= 2


@pytest.mark.parametrize("query, colours, neg", [
    ("nhưng màu xanh", ["Blue"], None),
    ("nhung mau xanh", ["Blue"], None),
    ("cho nữ màu xanh", ["Blue"], None),
    ("không phải màu xanh", [], ["Blue"]),
    ("nhưng màu xanh lá", ["Green"], None),
])
def test_mau_xanh_without_product_noun(parser, query, colours, neg):
    res = parser.parse(query)
    assert res["baseColour"] == colours
    assert res.get("neg_baseColour") == neg


@pytest.mark.parametrize("query", ["áo không", "áo không màu đen", "ao khong tay", "áo nữ không tay"])
def test_function_word_khong_is_not_typo_of_phong(parser, query):
    """Khớp mờ không được đọc 'không' thành 'phông' (áo phông = Tshirts)."""
    assert "Tshirts" not in parser.parse(query)["articleType"]


@pytest.mark.parametrize("query", ["áo phông nam", "ao phong nam", "ao phongg nam"])
def test_ao_phong_still_tshirts(parser, query):
    assert parser.parse(query)["articleType"] == ["Tshirts"]


@pytest.mark.parametrize("query, colours", [
    ("áo sọc xanh trắng", ["Blue", "White"]),
    ("giày trắng xanh", ["White", "Blue"]),
    ("áo xanh và trắng", ["Blue", "White"]),
    ("áo xanh lá trắng", ["Green", "White"]),
    ("giày nam trắng", ["White"]),
])
def test_paired_xanh_colour(parser, query, colours):
    assert parser.parse(query)["baseColour"] == colours


@pytest.mark.parametrize("query, bad_type, bad_colour", [
    ("Larita Embroidery Patches Set S Đa Màu", "Watches", None),        # 'patches' không phải 'watches'
    ("Combo Travel & Gym Larita Miyo Mint Năng Động", None, "Gold"),   # 'năng động' không phải 'vàng đồng'
    ("áo không dành cho nữ", "Tops", None),                            # 'dành' không phải 'cánh'
])
def test_fuzzy_requires_same_first_letter(parser, query, bad_type, bad_colour):
    res = parser.parse(query)
    if bad_type:
        assert bad_type not in res["articleType"]
    if bad_colour:
        assert bad_colour not in res["baseColour"]


@pytest.mark.parametrize("query, art", [
    ("áo htun vàng", "Tshirts"),          # đảo 2 chữ đầu vẫn là lỗi gõ
    ("kihn ram nam", "Sunglasses"),
    ("can tim qaun sip mau den", "Briefs"),
    ("tim mua giay sneakr nam", "Casual Shoes"),
])
def test_fuzzy_still_fixes_real_typos(parser, query, art):
    assert art in parser.parse(query)["articleType"]


@pytest.mark.parametrize("query, gender, neg", [
    ("không phải cho nam", None, ["Men"]),
    ("nhưng không phải cho nam", None, ["Men"]),
    ("áo không dành cho nữ", None, ["Women"]),
    ("nhưng cho nữ không phải nam", "Women", ["Men"]),
    ("nhưng cho nam", "Men", None),
])
def test_negated_gender(parser, query, gender, neg):
    res = parser.parse(query)
    assert res["gender"] == gender
    assert res.get("neg_gender") == neg


def test_cir_negated_reference_gender_not_kept(service):
    """'không phải cho nam' trên sản phẩm nam: kết quả không được ưu tiên đồ nam."""
    ref = next(m for m in service.id_map if m.get("gender") == "Men" and m.get("articleType") == "Tshirts")
    results, parsed, _ = service.search_cir_catalog(ref["item_id"], "không phải cho nam", "cir_v1_07", 10)
    assert parsed.get("neg_gender") == ["Men"]
    assert sum(r["gender"] == "Men" for r in results) <= 3


def test_upload_transparent_png_gets_white_background():
    import io
    import numpy as np
    from app.engine_service import validate_and_load_image
    rgba = np.zeros((40, 40, 4), np.uint8)          # nền trong suốt, điểm ảnh lưu (0,0,0,0)
    rgba[10:30, 10:30] = (200, 30, 30, 255)          # vật thể đỏ ở giữa
    b = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(b, "PNG")
    out = np.asarray(validate_and_load_image(b.getvalue(), "cutout.png"))
    assert out.shape == (40, 40, 3)
    assert tuple(out[0, 0]) == (255, 255, 255)       # nền thành trắng, không phải đen
    assert tuple(out[20, 20]) == (200, 30, 30)


def test_upload_exif_rotation_applied():
    import io
    from app.engine_service import validate_and_load_image
    img = Image.new("RGB", (60, 30), (10, 120, 200))  # điểm ảnh lưu nằm ngang 60x30
    exif = Image.Exif(); exif[0x0112] = 6            # cờ: xoay 90° khi hiển thị
    b = io.BytesIO(); img.save(b, "JPEG", exif=exif)
    assert validate_and_load_image(b.getvalue(), "phone.jpg").size == (30, 60)


@pytest.mark.parametrize("query, domain", [
    ("áo in hình đồng hồ", "Quần áo"),          # danh từ đứng đầu là 'áo', không phải đồng hồ
    ("áo phối kính", "Quần áo"),
    ("túi đựng giày", "Túi & Ví"),
    ("đầm dự tiệc kèm túi xách", "Quần áo"),
    ("tìm mua áo in hình đồng hồ", "Quần áo"),   # bỏ qua từ đệm đầu câu
    ("Khăn Lụa Cài Túi Áo Vest Nam", "Quần áo"), # 'túi' giữa câu (túi áo) không phải danh từ chính
    ("so mi cong so mau do dep xin", "Quần áo"), # 'dep' (đẹp) giữa câu không thành 'dép'
    ("đồng hồ nam dây da", "Đồng hồ"),
    ("giày thể thao nam", "Giày dép"),
])
def test_taxonomy_head_noun_wins_domain_conflict(parser, query, domain):
    from src.serve.taxonomy import match_query_taxonomy
    assert match_query_taxonomy(query, parser.parse(query))["domain"] == domain
