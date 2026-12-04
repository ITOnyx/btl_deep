"""Pha 3b — giao diện người dùng: router, lưới kết quả, chi tiết. Không nạp mô hình (dịch vụ giả)."""
from __future__ import annotations

import json

from pathlib import Path

import pytest

from app.engine_service import DEFAULT_CIR_CONFIG, DEFAULT_T2I_CONFIG, MAX_TOP_K, SearchInputError
from app.search_router import (CIR_CATALOG, CIR_UPLOAD, I2I, I2I_EXTRA, K_UI, PAGE_STEP, SIMILAR, T2I, route,
                               run_search)


# ----------------------------------------------------------------------------- router: chọn luồng / config_id
def test_route_text_only():
    p = route(text="  áo sơ mi   nam ")
    assert (p.stream, p.method, p.config_id, p.top_k, p.text) == (T2I, "search_text_to_image", DEFAULT_T2I_CONFIG,
                                                                  K_UI, "áo sơ mi nam")
    assert not p.needs_image


def test_route_image_only_fetches_extra_but_displays_k():
    p = route(text="   ", has_image=True)
    assert (p.stream, p.config_id, p.needs_image) == (I2I, "model_only", True)
    assert p.top_k == min(MAX_TOP_K, K_UI + I2I_EXTRA) and p.display_k == K_UI
    assert route(has_image=True, k=20).top_k == 20 + I2I_EXTRA
    assert route(has_image=True, k=MAX_TOP_K).top_k == MAX_TOP_K  # không vượt giới hạn engine


def test_route_image_and_text_is_cir_upload():
    p = route(text="nhưng màu đỏ", has_image=True)
    assert (p.stream, p.method, p.config_id, p.text) == (CIR_UPLOAD, "search_cir_upload", DEFAULT_CIR_CONFIG,
                                                         "nhưng màu đỏ")


def test_route_similar_from_card():
    p = route(action="similar", item_id="15970")
    assert (p.stream, p.method, p.config_id, p.item_id) == (SIMILAR, "search_similar_by_item", "model_only", "15970")


def test_route_modify_from_card_uses_card_id():
    p = route(text="nhưng màu đỏ", action="modify", item_id="cr2_000001")
    assert (p.stream, p.method, p.config_id, p.item_id) == (CIR_CATALOG, "search_cir_catalog", DEFAULT_CIR_CONFIG,
                                                            "cr2_000001")


def test_route_nothing_and_bad_inputs():
    assert route() is None and route(text="   ") is None
    with pytest.raises(SearchInputError):
        route(action="similar")
    with pytest.raises(SearchInputError):
        route(action="modify", item_id="1", text=" ")
    with pytest.raises(ValueError):
        route(text="x", action="khác")


# ----------------------------------------------------------------------------- router: gọi engine + log
class _FakeService:
    def __init__(self, n=200):
        self.n = n
        self.calls = []

    def _res(self, k):
        return [{"item_id": str(i), "rank": i + 1, "final_score": 1 - i / 1000} for i in range(min(k, self.n))]

    def search_text_to_image(self, query_text, config_id, top_k):
        self.calls.append(("t2i", query_text, config_id, top_k))
        return self._res(top_k), {"articleType": "Shirts"}, 12.5

    def search_image_to_image(self, image_input, top_k):
        self.calls.append(("i2i", top_k))
        return self._res(top_k), 8.0

    def search_cir_upload(self, uploaded_image, modifier_text, config_id, top_k):
        self.calls.append(("cir_upl", modifier_text, config_id, top_k))
        return self._res(top_k), {}, 20.0

    def search_similar_by_item(self, item_id, top_k):
        self.calls.append(("sim", item_id, top_k))
        return self._res(top_k), 3.0

    def search_cir_catalog(self, product_id, modifier_text, config_id, top_k):
        self.calls.append(("cir_cat", product_id, modifier_text, config_id, top_k))
        return self._res(top_k), {}, 15.0


def _log_rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_run_search_passes_exact_params_and_never_logs_query_text(tmp_path):
    svc, log = _FakeService(), tmp_path / "q.jsonl"
    out = run_search(svc, route(text="áo khoác nữ"), gallery="g", log_path=log)
    assert svc.calls == [("t2i", "áo khoác nữ", DEFAULT_T2I_CONFIG, K_UI)]
    assert len(out.results) == K_UI and [r["rank"] for r in out.results[:3]] == [1, 2, 3]
    run_search(svc, route(text="nhưng màu đỏ", action="modify", item_id="42"), gallery="g", log_path=log)
    assert svc.calls[-1] == ("cir_cat", "42", "nhưng màu đỏ", DEFAULT_CIR_CONFIG, K_UI)
    rows = _log_rows(log)
    assert [r["stream"] for r in rows] == [T2I, CIR_CATALOG]
    assert all(r["entry"] == "router" and "query" not in r for r in rows)  # chế độ người dùng: không lưu câu tìm


def test_run_search_image_trims_to_display_k(tmp_path):
    svc = _FakeService()
    out = run_search(svc, route(has_image=True), image=object(), log_path=tmp_path / "q.jsonl")
    assert svc.calls == [("i2i", min(MAX_TOP_K, K_UI + I2I_EXTRA))] and len(out.results) == K_UI


def test_run_search_requires_image_and_logs_error(tmp_path):
    log = tmp_path / "q.jsonl"
    with pytest.raises(SearchInputError):
        run_search(_FakeService(), route(has_image=True), image=None, log_path=log)
    (row,) = _log_rows(log)
    assert row["ok"] is False and row["stream"] == I2I


def test_run_search_flags_out_of_domain_text(tmp_path):
    out = run_search(_FakeService(), route(text="thời tiết hôm nay thế nào"), log_path=tmp_path / "q.jsonl")
    assert out.out_of_domain is True


# ----------------------------------------------------------------------------- lưới kết quả / chi tiết (hàm thuần)
def test_user_filters_hide_dataset_brand_and_cap_values():
    from app.components.result_grid import MAX_PILLS, real_brand, user_filter_options

    res = ([{"brand": "Shopping100k", "baseColour": f"C{i}"} for i in range(20)]
           + [{"brand": "Aristino", "baseColour": "Red"}])
    opts = user_filter_options(res)
    assert opts["brand"] == [("Aristino", 1)]
    assert len(opts["baseColour"]) == MAX_PILLS
    assert real_brand({"brand": "Shopping100k"}) is None and real_brand({"brand": "N/A"}) is None
    assert real_brand({"brand": " YaMe "}) == "YaMe"


def test_visible_slice_for_xem_them():
    from app.components.result_grid import visible_slice

    items = list(range(K_UI))
    assert visible_slice(items, PAGE_STEP) == (items[:PAGE_STEP], K_UI - PAGE_STEP)
    assert visible_slice(items, 10_000) == (items, 0)
    assert visible_slice([], PAGE_STEP) == ([], 0)


def test_detail_rows_skip_missing_fields():
    from app.components.product_detail import detail_rows

    rows = detail_rows({"articleType": "Shirts", "baseColour": "N/A", "gender": ""})
    assert rows == [("Loại", "Áo sơ mi")]
    assert all("Không xác định" not in v for _, v in detail_rows({"articleType": "Shirts", "gender": "Men",
                                                                   "baseColour": "Red"}))


def test_footer_privacy_text_matches_user_mode_logging():
    from app.user_app import FOOTER_PRIVACY

    assert "không lưu câu tìm" in FOOTER_PRIVACY and "không lưu ảnh" in FOOTER_PRIVACY


def test_upload_limit_matches_engine_and_config():
    import tomllib
    from pathlib import Path

    from app.components.search_bar import MAX_UPLOAD_MB

    cfg = tomllib.loads((Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["maxUploadSize"] == MAX_UPLOAD_MB == 10
    assert cfg["theme"]["base"] == "light"


# ----------------------------------------------------------------------------- tên phân biệt (Đợt 2)
_BAD = ("Không xác định", "N/A", "None", "nan", "Shopping100k", "s100k_", "cr2_", "cr4_")


@pytest.mark.parametrize("raw, brand, source, expect", [
    ("Áo Sơ Mi Nam Xanh Kẻ Aristino Regular Fit ASS079AS3", "Aristino", "aristino",
     "Áo Sơ Mi Nam Xanh Kẻ Aristino Regular Fit"),
    ("BAK93837 - Áo kiểu dạo phố vải cotton - PANTIO", "Pantio", "pantio", "Áo kiểu dạo phố vải cotton"),
    ("Ví Da Tartan Duo RFID [Outlet]", "Leonardo", "leonardo", "Ví Da Tartan Duo RFID"),
    ("Dép Đế Thấp Slides #Y2010 041 Màu Trắng", "YaMe", "yame", "Dép Đế Thấp Slides Màu Trắng"),
])
def test_clean_crawl_name_only_removes(raw, brand, source, expect):
    from app.display_names import clean_crawl_name

    out = clean_crawl_name(raw, brand, source)
    assert out == expect
    assert all(w in raw for w in out.split())  # chỉ bỏ bớt, không thêm chữ


def test_crawl_name_fallback_for_non_vietnamese_and_colour_suffix():
    from app.display_names import crawl_display_name

    # đợt 03c (A2): màu từ nhãn tự động của crawl sai 6/23 -> không ghép thêm màu từ nhãn
    assert crawl_display_name('LW 5524_48/20" S Black', "MIA.vn", "mia", "Trolley Bag", "Unisex", "Black") == "Vali kéo"
    n = crawl_display_name("Áo Polo nữ An nhiên chất thun tici mềm mại phối cổ kẻ", "Cardina", "cardina",
                           "Tshirts", "Women", "White")
    assert "màu" not in n and len(n) <= 60
    # tên đã có màu thì không thêm màu
    assert crawl_display_name("Dép Nam Màu Đen", "Biti's", "bitis", "Flip Flops", "Men", "Black") == "Dép Nam Màu Đen"


def test_compose_name_rules():
    from app.display_names import MAX_NAME, compose_name, myntra_features, s100k_features

    assert compose_name("Shirts", "Men", "Navy Blue", ["kẻ caro", "tay dài", "cotton"]) == \
        "Áo sơ mi nam kẻ caro tay dài màu xanh navy"
    assert compose_name("Shirts", "N/A", "", []) == "Áo sơ mi"
    assert compose_name(None, None, None) == ""
    long = compose_name("Shirts", "Men", "Navy Blue", ["x" * 40, "y" * 40])
    assert len(long) <= MAX_NAME
    assert myntra_features({"Pattern": "Checked", "Sleeve Length": "Long Sleeves", "Fabric": "Polyester",
                            "Neck": "Unknown Neck"}) == ["kẻ caro", "tay dài"]
    assert myntra_features({"Pattern": "Solid"}) == []  # "trơn" không giúp phân biệt
    # chỉ mã đã soát; neckline/fabric không dùng; Hood (3/4 ảnh khớp) không dùng
    # đợt 03c (A2, 20 ảnh/giá trị): Striped (15) và Turndown (11) sai > 10% nên bỏ
    assert s100k_features({"pattern": 15, "sleevelen": 7, "collar": 3, "neckline": 8, "fabric": 2}) == ["tay ngắn"]
    assert s100k_features({"pattern": 14, "collar": 11, "sleevelen": 6}) == ["in họa tiết", "tay dài"]
    assert s100k_features({"pattern": 6, "collar": 8}) == ["họa tiết hoa", "cổ polo"]


def test_a1_a3_myntra_name_pattern_and_sleeve_conflict():
    from app.display_names import DROP_BY_SOURCE, colour_phrase, desc_sleeve_classes, myntra_features

    # A3: articleAttributes không có họa tiết, tên gốc ghi "Check" -> "kẻ caro"
    assert myntra_features({"Body or Garment Size": "Garment Measurements in"},
                           "Highlander Men Blue Check Shirt") == ["kẻ caro"]
    assert myntra_features({}, "Locomotive Men Blue Black Grey Checked Shirt") == ["kẻ caro"]
    assert myntra_features({"Pattern": "Striped"}, "X Men Check Shirt") == ["kẻ sọc"]  # thuộc tính gốc được ưu tiên
    assert myntra_features({}, "Scullers Men Scul Purple Blue White Shirt") == []
    # A1 (mã 8802): thuộc tính "Long Sleeves" nhưng mô tả của người bán ghi "half sleeves" -> bỏ "tay dài"
    attrs = {"Sleeve Length": "Long Sleeves", "Fabric": "Cotton"}
    desc = "gingham shirt made of 100% cotton, with half sleeves that have a contrast border"
    assert myntra_features(attrs, "", desc) == ["cotton"]
    assert myntra_features(attrs, "", "Full sleeve shirt") == ["tay dài", "cotton"]
    assert myntra_features(attrs, "", "") == ["tay dài", "cotton"]  # mô tả không nhắc tay: giữ thuộc tính
    assert desc_sleeve_classes("short-sleeve tee; sleeveless vest") == {"short", "none"}
    assert colour_phrase("Skin") == "màu da" and colour_phrase("Black") == "màu đen"  # không thành "màu màu da"
    assert DROP_BY_SOURCE["myntra"] == frozenset() and "colour" in DROP_BY_SOURCE["shopping100k"]


def test_enrich_and_built_meta_have_no_internal_or_missing_text():
    from pathlib import Path

    from app.display_names import display_meta_path, enrich, load_display_meta

    items = [{"item_id": "a", "brand": "Shopping100k"}, {"item_id": "b"}, {"item_id": "zz"}]
    enrich(items, {"a": {"name": "Áo thun nữ", "brand_is_dataset": True},
                   "b": {"name": "Ví nam", "brand": "Leonardo", "url": "https://x.vn/p", "full_name": "Ví Da [Outlet]"}})
    assert "brand" not in items[0] and items[0]["display_name_vi"] == "Áo thun nữ"
    assert items[1]["shop_url"] == "https://x.vn/p" and items[1]["full_name_vi"] == "Ví Da [Outlet]"
    assert "display_name_vi" not in items[2]

    root = Path(__file__).resolve().parents[1]
    gallery = "reference_plus_crawl_v4_s100k_gallery"
    if not display_meta_path(root, gallery).is_file():
        pytest.skip("chưa dựng index/display_meta (scripts/build_display_meta.py)")
    meta = load_display_meta(root, gallery)
    assert meta, "display_meta lệch hash id_map"
    for e in meta.values():
        name = e.get("name", "")
        assert len(name) <= 60 and not any(b in name for b in _BAD)
        assert e.get("brand") != "Shopping100k"


# ----------------------------------------------------------------------------- V7, V8, "Mẫu này nhưng…" (Đợt 3)
class _CosService(_FakeService):
    def __init__(self, cosines, upload_inference=None):
        super().__init__()
        self.cos, self.inf = cosines, upload_inference

    def search_image_to_image(self, image_input, top_k):
        return [{"item_id": str(i), "cosine_score": c} for i, c in enumerate(self.cos[:top_k])], 5.0

    def search_cir_upload(self, uploaded_image, modifier_text, config_id, top_k):
        return self._res(top_k), {"upload_inference": self.inf}, 9.0


def test_i2i_removes_query_image_and_reports_match(tmp_path):
    from app.search_router import split_query_match

    rest, match = split_query_match([{"item_id": "a", "cosine_score": 0.999}, {"item_id": "b", "cosine_score": 0.9},
                                     {"item_id": "c", "cosine_score": 0.996}])
    assert [r["item_id"] for r in rest] == ["b"] and match["item_id"] == "a"
    out = run_search(_CosService([1.0, 0.91, 0.90]), route(has_image=True), image=object(),
                     gallery="reference_plus_crawl_v4_s100k_gallery", log_path=tmp_path / "q.jsonl")
    assert out.query_match["item_id"] == "0" and [r["item_id"] for r in out.results] == ["1", "2"]
    assert [r["rank"] for r in out.results] == [1, 2] and out.image_not_fashion is False


def test_image_not_fashion_uses_engine_threshold(tmp_path):
    from app.engine_service import FASHION_MIN_TOP1_COSINE_BY_GALLERY

    g = "reference_plus_crawl_v4_s100k_gallery"
    thr = FASHION_MIN_TOP1_COSINE_BY_GALLERY[g]
    low = run_search(_CosService([thr - 0.01, 0.3]), route(has_image=True), image=object(), gallery=g,
                     log_path=tmp_path / "q.jsonl")
    high = run_search(_CosService([thr + 0.01, 0.3]), route(has_image=True), image=object(), gallery=g,
                      log_path=tmp_path / "q.jsonl")
    assert low.image_not_fashion is True and high.image_not_fashion is False
    cir_bad = run_search(_CosService([], {"domain": None}), route(text="nhưng màu đỏ", has_image=True), image=object(),
                         gallery=g, log_path=tmp_path / "q.jsonl")
    cir_ok = run_search(_CosService([], {"domain": "Quần áo"}), route(text="nhưng màu đỏ", has_image=True),
                        image=object(), gallery=g, log_path=tmp_path / "q.jsonl")
    assert cir_bad.image_not_fashion is True and cir_ok.image_not_fashion is False


def test_text_out_of_domain_never_hides_results(tmp_path):
    out = run_search(_FakeService(), route(text="outfit đi chơi"), log_path=tmp_path / "q.jsonl")
    assert out.results  # câu chữ: chỉ gợi ý, lưới vẫn có (đo báo nhầm 10,27% > 2%)
    assert out.image_not_fashion is False


def test_modify_quick_options_only_supplied_and_parser_safe_colours():
    from collections import Counter

    from app.components.modify_dialog import quick_options
    from src.serve.taxonomy import get_taxonomy

    meta = {"articleType": "Shirts", "gender": "Men", "baseColour": "Blue"}
    t = get_taxonomy(meta)[2]
    counts = Counter({(t, "Men", "Red"): 5, (t, "Unisex", "Black"): 2, (t, "Men", "Blue"): 9, (t, "Women", "Pink"): 4,
                      (t, "Men", "Olive"): 7, ("Jeans", "Men", "White"): 3})
    colours, genders = quick_options(meta, counts, frozenset({"Red", "Black", "Pink", "Blue", "White"}))
    assert colours == [("Đỏ", "nhưng màu đỏ"), ("Đen", "nhưng màu đen")]  # không màu gốc, không Olive (parser hiểu sai)
    assert genders == [("Cho nữ", "nhưng cho nữ")]
    assert all("tay" not in text for _, text in colours + genders)  # không có nút tay ngắn/dài


# ----------------------------------------------------------------------------- màn hình đầu (Đợt 4)
def test_history_keeps_five_latest_without_images():
    from app.components.home import HISTORY_MAX, history_add, history_label

    h = []
    for i in range(7):
        h = history_add(h, f"q{i}", {"text": f"q{i}", "use_image": False})
    assert [x["label"] for x in h] == ["q6", "q5", "q4", "q3", "q2"] and len(h) == HISTORY_MAX
    h = history_add(h, "q3", {"text": "q3"})
    assert [x["label"] for x in h][:2] == ["q3", "q6"] and len(h) == HISTORY_MAX
    assert history_label({"text": "", "use_image": True}, "Sản phẩm giống ảnh của bạn", used_image=True) is None
    # form tìm kiếm luôn gửi use_image=True: lần tìm chữ không có ảnh gắn vẫn phải được lưu (lỗi tìm ra khi thử khô)
    assert history_label({"text": "áo sơ mi nam", "use_image": True}, "x", used_image=False) == "áo sơ mi nam"
    assert history_label({"text": "nhưng màu đỏ", "use_image": True}, "x", used_image=True) is None
    assert history_label({"text": "  áo  "}, "x") == "áo"
    assert history_label({"action": "similar", "item_id": "1"}, "Mẫu tương tự “A”") == "Mẫu tương tự “A”"
    assert all(set(x["request"]) <= {"text", "action", "item_id"} for x in h)


def test_category_tiles_match_default_gallery_and_queries_are_in_domain():
    import json

    from app.display_names import id_map_sha256
    from app.main import DEFAULT_GALLERY
    from app.tabs.text_to_image import _out_of_domain
    from src.serve.parser_v3 import VietnameseQueryParserV3

    root = Path(__file__).resolve().parents[1]
    d = json.loads((root / "app" / "assets" / "category_tiles.json").read_text(encoding="utf-8"))
    assert d["gallery"] == DEFAULT_GALLERY and len(d["tiles"]) == 8
    idx = root / "index" / DEFAULT_GALLERY
    if (idx / "id_map.json").is_file():
        assert d["id_map_sha256"] == id_map_sha256(idx)
    p = VietnameseQueryParserV3()
    for t in d["tiles"]:
        assert not _out_of_domain(t["query"], p.parse(t["query"]), "cfg_v5_11"), t["query"]


# ----------------------------------------------------------------------------- SUS (Bước 4)
def test_sus_score_formula_and_empty_input(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("sus_score", Path(__file__).resolve().parents[1] / "scripts" / "sus_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.sus_score([3] * 10) == 50.0
    assert m.sus_score([5, 1] * 5) == 100.0 and m.sus_score([1, 5] * 5) == 0.0
    with pytest.raises(ValueError):
        m.sus_score([3] * 9)
    with pytest.raises(ValueError):
        m.sus_score([0] + [3] * 9)
    p = tmp_path / "sus.csv"
    p.write_text("participant,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10\n", encoding="utf-8")
    assert m.read_sus(p) == {}
    p.write_text("participant,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10\nP1,5,1,5,1,5,1,5,1,5,1\nP2,3,3,3,3,3,3,3,3,3,3\n",
                 encoding="utf-8")
    assert m.read_sus(p) == {"P1": 100.0, "P2": 50.0}


def test_sus_split_by_it_background(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("sus_score2", Path(__file__).resolve().parents[1] / "scripts" / "sus_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sus = tmp_path / "sus.csv"
    sus.write_text("participant,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10\nP1,5,1,5,1,5,1,5,1,5,1\nP2,3,3,3,3,3,3,3,3,3,3\n"
                   "P3,4,2,4,2,4,2,4,2,4,2\n", encoding="utf-8")
    tasks = tmp_path / "tasks.csv"
    tasks.write_text("participant,task,completed,time_s,errors,assist,it_background,device,access\n"
                     "P1,1,1,30,0,0,1,desktop,local\nP2,1,0,180,2,1,0,phone,lan\nP3,1,1,60,1,0,0,phone,lan\n",
                     encoding="utf-8")
    groups = {}
    scores = m.read_sus(sus, groups)
    rows = m.read_task_rows(tasks)
    for r in rows:
        groups.setdefault(r["participant"], r["it_background"])
    out = m.by_it_background(scores, groups, rows)
    assert out["it_background_1"]["sus"]["n"] == 1 and out["it_background_1"]["sus"]["mean"] == 100.0
    assert out["it_background_0"]["sus"]["n"] == 2 and out["it_background_0"]["sus"]["mean"] == 62.5
    assert out["it_background_0"]["tasks"]["1"]["completion_rate"] == 0.5
    assert rows[1]["device"] == "phone" and rows[1]["access"] == "lan"


# ----------------------------------------------------------------------------- đợt sửa trước buổi thử (03c)
@pytest.fixture
def fake_state(monkeypatch):
    """st.session_state giả (dict) để gọi trực tiếp các on_click của trang người dùng."""
    import streamlit

    state = {"u_img_nonce": 0}
    monkeypatch.setattr(streamlit, "session_state", state)
    return state


def test_b1_chip_tile_history_home_drop_attached_image(fake_state):
    from app.components import home
    from app.components.search_bar import apply_chip
    from app.user_app import _go_home

    apply_chip("áo sơ mi nam")
    assert fake_state["u_img_nonce"] == 1 and fake_state["u_request"] == {"text": "áo sơ mi nam", "use_image": False}
    home._search_text("váy đầm")
    assert fake_state["u_img_nonce"] == 2 and fake_state["u_request"] == {"text": "váy đầm", "use_image": False}
    fake_state[home.HISTORY_KEY] = [{"label": "Mẫu tương tự “A”", "request": {"action": "similar", "item_id": "7"}},
                                    {"label": "giày nam", "request": {"text": "giày nam"}}]
    home._rerun_history(1)
    assert fake_state["u_img_nonce"] == 3 and fake_state["u_request"] == {"text": "giày nam", "use_image": False}
    home._rerun_history(0)
    assert fake_state["u_img_nonce"] == 4 and fake_state["u_request"]["use_image"] is False
    fake_state["u_outcome"] = object()
    _go_home()
    assert fake_state["u_img_nonce"] == 5 and "u_outcome" not in fake_state
    # yêu cầu không có ảnh -> router chọn T2I dù trước đó đã gắn ảnh
    assert route(text=fake_state["u_request"].get("text") or "giày nam", has_image=False).stream == T2I


def test_b1_image_tag_placeholder_and_c2_chips_only_on_home():
    from app.components.search_bar import IMAGE_TAG, placeholder_for, show_suggestion_chips

    assert IMAGE_TAG == "📷 Đang tìm kèm ảnh"
    assert "đổi" in placeholder_for(True) and placeholder_for(True) != placeholder_for(False)
    assert show_suggestion_chips(on_home=True, has_image=False) is True
    assert show_suggestion_chips(on_home=True, has_image=True) is False
    assert show_suggestion_chips(on_home=False, has_image=False) is False


def test_b2_type_tip_skips_brand_queries_and_uses_neutral_text(tmp_path):
    from app.search_router import TYPE_TIP, build_brand_set, mentions_brand, norm_for_match, show_type_tip
    from src.serve.parser_v3 import VietnameseQueryParserV3

    assert TYPE_TIP == "Mẹo: thêm loại sản phẩm (áo, quần, váy, giày, túi…) để kết quả sát hơn."
    p = VietnameseQueryParserV3()
    kho = build_brand_set(["Aristino", "Biti's", "IVY moda", "Mr", "Shopping100k", "CAT", "GAS", "Do u", "test"])
    assert "mr" not in kho  # tên quá ngắn bị bỏ
    for bad_b in ("shopping100k", "cat", "gas", "do u", "test"):
        assert bad_b not in kho
    assert norm_for_match("Bitis Hunter") == "bitis hunter" and mentions_brand("giày BITI'S", kho)
    tip = lambda q, b=kho: show_type_tip(q, p.parse(q), DEFAULT_T2I_CONFIG, b)  # noqa: E731
    assert tip("Aristino") is False and tip("ivy moda") is False
    assert tip("Nike") is False  # có trong src/brands_v2.json
    assert tip("outfit đi chơi") is True and tip("thời tiết hôm nay thế nào") is True
    assert tip("cắt tóc nam đẹp") is True and tip("giá bếp gas hôm nay") is True  # CAT/GAS đã bị loại khỏi danh sách thương hiệu
    assert tip("Shopping100k") is True
    assert tip("áo sơ mi nam") is False  # có từ chỉ loại: không phải câu ngoài lĩnh vực
    assert tip("aristinoo") is True  # chỉ khớp nguyên từ
    out = run_search(_FakeService(), route(text="Aristino"), log_path=tmp_path / "q.jsonl", gallery_brands=kho)
    assert out.out_of_domain is True and out.show_type_tip is False and out.results


def test_c7_understood_query_is_the_engine_encode_text():
    from app.engine_service import V11_FAMILY
    from app.search_router import understood_query
    from app.user_app import head_for_text
    from src.serve.query_rewriter import restore_diacritics_for_query_v3

    q = "ao so mi nam mau xanh"
    assert DEFAULT_T2I_CONFIG in V11_FAMILY
    used = understood_query(q, DEFAULT_T2I_CONFIG)
    assert used == restore_diacritics_for_query_v3(q) == "áo sơ mi nam màu xanh"
    assert understood_query("áo sơ mi nam", DEFAULT_T2I_CONFIG) is None  # đã có dấu: không đổi
    assert understood_query(q, "model_only") is None  # engine encode câu gốc
    assert head_for_text(q, used) == "Kết quả cho “áo sơ mi nam màu xanh” (bạn gõ: ao so mi nam mau xanh)"
    assert head_for_text("áo", None) == "Kết quả cho “áo”"


def test_c8_filter_groups_hidden_when_single_value_unless_selected():
    from app.components.result_grid import filter_button_label, visible_filter_fields

    opts = {"gender": [("Men", 10)], "articleType": [("Shirts", 7), ("Tshirts", 3)], "baseColour": [],
            "brand": [("Aristino", 5), ("Owen", 5)]}
    assert visible_filter_fields(opts, {}) == ["articleType", "brand"]
    assert visible_filter_fields(opts, {"gender": ["Men"]}) == ["gender", "articleType", "brand"]
    assert filter_button_label("Thương hiệu", 0) == "Thương hiệu" and filter_button_label("Màu", 2) == "Màu (2)"


def test_c4_modify_text_combines_selected_parts_and_parser_reads_both():
    from app.components.modify_dialog import compose_modify_text
    from src.serve.parser_v3 import VietnameseQueryParserV3

    assert compose_modify_text(None, None, "  ") == ""
    t = compose_modify_text("nhưng màu đen", "nhưng cho nữ", "")
    assert t == "nhưng màu đen, nhưng cho nữ"
    r = VietnameseQueryParserV3().parse(t)
    assert r["baseColour"] == ["Black"] and r["gender"] == "Women"


def test_c3_card_has_no_action_buttons():
    import inspect

    from app.components.result_grid import render_card

    src = inspect.getsource(render_card).split('"""', 2)[-1]  # bỏ docstring
    assert "Tìm mẫu tương tự" not in src and "Mẫu này nhưng" not in src and "uopen_" in src
