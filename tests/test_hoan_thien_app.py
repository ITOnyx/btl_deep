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


# ----------------------------------------------------------------------------- Pha 3d: VRAM giải phóng & OOM fallback
def test_switching_gallery_releases_old_gpu_matrix(monkeypatch):
    """Đổi gallery ở trang kỹ thuật phải giải phóng ma trận GPU của gallery cũ TRƯỚC khi nạp gallery mới."""
    import torch
    from app import service_loader

    service_loader._ACTIVE_GALLERY_SERVICES.clear()
    empty_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))

    created = {}
    events = []

    def make_fake(gname: str):
        # Khi tạo gallery mới, mọi gallery cũ đã phải được giải phóng ma trận GPU trước đó
        for prev_name, prev_svc in created.items():
            if prev_name != gname:
                assert prev_svc._emb_by_tax_gpu is None, f"{prev_name} chưa được giải phóng trước khi nạp {gname}"
        svc = object.__new__(AppSearchService)
        svc._emb_by_tax_gpu = object()  # đại diện tensor GPU đang chiếm VRAM
        created[gname] = svc
        events.append(("created", gname))
        return svc

    try:
        svc_a = service_loader.load_gallery_service("gal_a", factory=make_fake)
        assert svc_a._emb_by_tax_gpu is not None
        svc_b = service_loader.load_gallery_service("gal_b", factory=make_fake)
        assert svc_a._emb_by_tax_gpu is None and svc_b._emb_by_tax_gpu is not None
        assert len(empty_calls) == 1
        svc_a2 = service_loader.load_gallery_service("gal_a", factory=make_fake)
        assert svc_b._emb_by_tax_gpu is None and svc_a2._emb_by_tax_gpu is not None
        assert len(empty_calls) == 2
        assert events == [("created", "gal_a"), ("created", "gal_b"), ("created", "gal_a")]
    finally:
        service_loader.release_other_gallery_gpu(keep_gallery=None)


def test_gpu_oom_falls_back_to_cpu_and_preserves_results(fake_service, monkeypatch):
    """Giả lập OutOfMemoryError khi đưa ma trận lên GPU -> engine lui về CPU liên tiếp và giữ nguyên kết quả."""
    import torch

    fake_service.cfg = {}
    fake_service.colour_profile = None
    fake_service.device = "cuda"
    fake_service.use_fast_ranking = True
    fake_service._fast_index_ready = False
    fake_service._emb_normed = None
    # Thêm đa dạng giới/màu/loại để kiểm đủ nhánh inject_type + colour_priority + near_dup
    for i, m in enumerate(fake_service.id_map):
        m["articleType"] = "Shirts" if i < 5 else "Tshirts"
        m["gender"] = "Men" if i % 2 == 0 else "Women"
        m["baseColour"] = "Blue" if i % 3 != 0 else "Red"

    empty_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))
    orig_to = torch.Tensor.to

    def oom_to(self, *args, **kwargs):
        if args and "cuda" in str(args[0]):
            raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM")
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", oom_to)

    fake_service._ensure_fast_index()
    assert fake_service._emb_by_tax_gpu is None
    assert fake_service._emb_by_tax_cpu is not None
    assert len(empty_calls) == 1

    qv = fake_service.embeddings[0:1]
    kw = dict(
        query_vec=qv, top_k=6, target_domain="Quần áo", target_group="Áo", target_type="Shirts",
        target_gender="Men", target_color="Blue", inject_type=True, inject_attr_match=True, colour_priority=2.0,
    )
    fake_service.use_fast_ranking = True
    res_cpu_fast = fake_service._execute_ranking_3tier(**kw)
    near_fast, _ = fake_service._find_near_duplicates(torch.from_numpy(qv[0]))

    fake_service.use_fast_ranking = False
    res_legacy = fake_service._execute_ranking_3tier(**kw)
    near_legacy, _ = fake_service._find_near_duplicates(torch.from_numpy(qv[0]))

    assert [r["item_id"] for r in res_cpu_fast] == [r["item_id"] for r in res_legacy]
    assert np.allclose([r["final_score"] for r in res_cpu_fast], [r["final_score"] for r in res_legacy], atol=1e-6)
    assert near_fast == near_legacy and 0 in near_fast
