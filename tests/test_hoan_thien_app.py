"""Test cho chức năng P1 đợt hoàn thiện (03/12/2026): phân trang, bộ lọc, log độ trễ, "tìm tương tự",
trang chi tiết, thông báo lỗi CIR thân thiện, gợi ý khi câu không thuộc lĩnh vực thời trang.
Không nạp mô hình: dịch vụ được dựng giả với vài vector nhỏ."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.components.results_view import apply_filters, filter_options, paginate
from app.engine_service import AppSearchService, SearchInputError
from app.query_log import log_query, read_log, summarize


# ----------------------------------------------------------------------------- phân trang
def test_paginate_basic_and_last_page():
    items = list(range(23))
    page, n_pages, cur = paginate(items, 1, 10)
    assert page == list(range(10)) and n_pages == 3 and cur == 1
    page, n_pages, cur = paginate(items, 3, 10)
    assert page == [20, 21, 22] and cur == 3


def test_paginate_clamps_out_of_range_and_empty():
    assert paginate(list(range(5)), 99, 10) == ([0, 1, 2, 3, 4], 1, 1)
    assert paginate(list(range(5)), -3, 2)[2] == 1
    assert paginate([], 1, 10) == ([], 1, 1)
    with pytest.raises(ValueError):
        paginate([1], 1, 0)


# ----------------------------------------------------------------------------- bộ lọc
RESULTS = [
    {"item_id": "1", "gender": "Men", "articleType": "Shirts", "baseColour": "Blue", "brand": "A"},
    {"item_id": "2", "gender": "Women", "articleType": "Dresses", "baseColour": "Red", "brand": "B"},
    {"item_id": "3", "gender": "Men", "articleType": "Tshirts", "baseColour": "Red", "brand": ""},
    {"item_id": "4", "gender": "Men", "articleType": "Shirts", "baseColour": "N/A"},
]


def test_filter_options_counts_and_skips_missing():
    opts = filter_options(RESULTS)
    assert opts["gender"] == [("Men", 3), ("Women", 1)]
    assert dict(opts["baseColour"]) == {"Red": 2, "Blue": 1}  # 'N/A' không thành lựa chọn
    assert dict(opts["brand"]) == {"A": 1, "B": 1}             # chuỗi rỗng / thiếu khóa bị bỏ


def test_apply_filters_and_across_fields_or_within_field_keeps_order():
    assert [r["item_id"] for r in apply_filters(RESULTS, {})] == ["1", "2", "3", "4"]
    assert [r["item_id"] for r in apply_filters(RESULTS, {"gender": ["Men"]})] == ["1", "3", "4"]
    got = apply_filters(RESULTS, {"gender": ["Men"], "baseColour": ["Red", "Blue"]})
    assert [r["item_id"] for r in got] == ["1", "3"]
    assert apply_filters(RESULTS, {"brand": ["Z"]}) == []
    assert [r["item_id"] for r in apply_filters(RESULTS, {"brand": []})] == ["1", "2", "3", "4"]


# ----------------------------------------------------------------------------- log độ trễ
def test_log_query_writes_jsonl_and_respects_text_switch(tmp_path):
    log = tmp_path / "q.jsonl"
    log_query("text_to_image", 12.3456, config_id="cfg_v5_11", gallery="g", top_k=10, n_results=10,
              query_text="áo sơ mi nam", log_text=True, path=log)
    log_query("text_to_image", 20.0, config_id="cfg_v5_11", query_text="bí mật", log_text=False, path=log)
    rows = read_log(log)
    assert len(rows) == 2
    assert rows[0]["query"] == "áo sơ mi nam" and rows[0]["elapsed_ms"] == 12.346 and rows[0]["ok"] is True
    assert "query" not in rows[1]


def test_read_log_skips_broken_lines_and_summarize(tmp_path):
    log = tmp_path / "q.jsonl"
    for ms in (10, 20, 30, 40, 1000):
        log_query("image_to_image", ms, path=log)
    log_query("image_to_image", None, ok=False, error="OutOfMemoryError", path=log)
    with open(log, "a", encoding="utf-8") as f:
        f.write('{"stream": "image_to_image", "elapsed_ms": 5\n')  # dòng hỏng (app tắt giữa chừng)
    summ = summarize(read_log(log))["image_to_image"]
    assert summ["n"] == 5 and summ["n_error"] == 1
    assert summ["p50_ms"] == pytest.approx(30.0)
    assert summ["max_ms"] == pytest.approx(1000.0)
    assert summ["p95_ms"] > summ["p50_ms"]


def test_log_query_never_raises_on_unwritable_path(tmp_path):
    blocker = tmp_path / "is_a_file"
    blocker.write_text("x")
    assert log_query("text_to_image", 1.0, path=blocker / "sub" / "q.jsonl") is None


def test_read_log_missing_file_is_empty(tmp_path):
    assert read_log(tmp_path / "none.jsonl") == []
    assert summarize([]) == {}


# ----------------------------------------------------------------------------- dịch vụ dựng giả (không nạp mô hình)
class _ExactIndex:
    def __init__(self, emb):
        self.emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        self.ntotal = len(emb)

    def search(self, q, top_k=10):
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        sims = self.emb @ (q / np.linalg.norm(q))
        order = np.argsort(-sims)[:top_k]
        return sims[order][None, :], order[None, :]


@pytest.fixture()
def fake_service(tmp_path):
    rng = np.random.default_rng(42)
    base = rng.normal(size=(1, 8)).astype(np.float32)
    emb = np.vstack([base + 0.05 * rng.normal(size=(1, 8)) for _ in range(4)] +
                    [rng.normal(size=(1, 8)) for _ in range(4)]).astype(np.float32)
    svc = object.__new__(AppSearchService)
    svc.project_root = tmp_path
    svc.index_dir = tmp_path / "index" / "fake"
    svc.id_map = [{"item_id": f"p{i}", "path": f"img/{i}.jpg", "articleType": "Shirts", "gender": "Men",
                   "baseColour": "Blue", "brand": f"B{i % 2}", "productDisplayName": f"Ten {i}"} for i in range(8)]
    svc.item_id_to_idx = {m["item_id"]: i for i, m in enumerate(svc.id_map)}
    svc.embeddings = emb
    svc.hnsw = _ExactIndex(emb)
    svc.device = "cpu"
    return svc


def test_search_similar_by_item_excludes_itself_and_ranks_neighbours(fake_service):
    res, ms = fake_service.search_similar_by_item("p0", top_k=3)
    ids = [r["item_id"] for r in res]
    assert "p0" not in ids and len(ids) == 3
    assert set(ids) <= {"p1", "p2", "p3"}  # 3 vector gần p0 nhất là các bản nhiễu nhỏ của cùng vector gốc
    assert [r["rank"] for r in res] == [1, 2, 3]
    assert all(res[i]["cosine_score"] >= res[i + 1]["cosine_score"] for i in range(2))
    assert ms >= 0
    # thông tin hiển thị được gắn kèm, không đổi điểm
    assert res[0]["brand"] in ("B0", "B1") and res[0]["display_name"].startswith("Ten ")


def test_search_similar_by_item_bad_input(fake_service):
    with pytest.raises(SearchInputError):
        fake_service.search_similar_by_item("khong_co", top_k=3)
    with pytest.raises(SearchInputError):
        fake_service.search_similar_by_item("  ", top_k=3)
    with pytest.raises(SearchInputError):
        fake_service.search_similar_by_item("p0", top_k=0)


def test_item_details(fake_service):
    d = fake_service.item_details("p2")
    assert d["brand"] == "B0" and d["index_pos"] == 2
    assert Path(d["image_path"]) == fake_service.project_root / "img/2.jpg"
    assert fake_service.item_details("khong_co") is None


def test_cir_catalog_unknown_id_is_friendly_input_error(fake_service):
    with pytest.raises(SearchInputError) as ei:
        fake_service.search_cir_catalog("khong_co", "nhưng màu đỏ", config_id="cir_v1_07", top_k=10)
    msg = str(ei.value)
    assert "Không tìm thấy mã sản phẩm 'khong_co'" in msg and "ValueError" not in msg
    assert isinstance(ei.value, ValueError)  # mã gọi cũ bắt ValueError vẫn đúng


# ----------------------------------------------------------------------------- gợi ý câu ngoài lĩnh vực
def test_out_of_domain_hint():
    from app.tabs.text_to_image import _out_of_domain
    from src.serve.parser_v3 import VietnameseQueryParserV3
    p = VietnameseQueryParserV3()
    for q in ("áo sơ mi nam màu xanh", "giay the thao nam", "đồng hồ nữ"):
        assert _out_of_domain(q, p.parse(q), "cfg_v5_11") is False, q
    q = "thời tiết hôm nay thế nào"
    assert _out_of_domain(q, p.parse(q), "cfg_v5_11") is True
    assert _out_of_domain(q, p.parse(q), "model_only") is False  # baseline không hiện gợi ý
