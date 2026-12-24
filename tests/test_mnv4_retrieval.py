"""Lựa chọn MobileNetV4 ở luồng Ảnh→Ảnh: chốt an toàn của chỉ mục, kết quả engine, vector khớp bản đã chấm."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.index.faiss_index import FaissHNSWIndex
from src.serve import mnv4_retrieval as R

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "INDEX_ROOT", tmp_path / "mnv4")
    g = tmp_path / "g"
    g.mkdir()
    (g / "id_map.json").write_text("[1, 2, 3]", encoding="utf-8")
    d = R.index_dir("g")
    d.mkdir(parents=True)
    h = FaissHNSWIndex(dim=R.DIM)
    h.add(np.eye(3, R.DIM, dtype=np.float32))
    h.save(d / "faiss_hnsw.bin")
    (d / "manifest.json").write_text(json.dumps(
        {"checkpoint_hash": "abc", "id_map_sha256": R.sha256_file(g / "id_map.json"), "n_vectors": 3}), encoding="utf-8")
    return g


def test_load_index_guards(fake):
    assert R.load_index(fake, "abc").ntotal == 3
    with pytest.raises(R.MNV4IndexError, match="checkpoint khác"):
        R.load_index(fake, "khac")
    (fake / "id_map.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(R.MNV4IndexError, match="đã thay đổi"):
        R.load_index(fake, "abc")
    with pytest.raises(R.MNV4IndexError, match="chưa có chỉ mục"):
        R.load_index(fake.parent / "khong_co", "abc")


def test_encoder_matches_reported_vectors():
    """Vector của app phải trùng vector đã dùng để chấm trong báo cáo (reports/hoan_thien/mnv4_i2i)."""
    cache, idp = ROOT / "data/mnv4_i2i_cache/crawl_v2_mnv4_ft.npy", ROOT / "index/crawl_v2_gallery/id_map.json"
    if not (cache.is_file() and idp.is_file() and R.DEFAULT_CKPT.is_file()):
        pytest.skip("thiếu dữ liệu đối chiếu")
    import torch
    E, m = np.load(cache, mmap_mode="r"), json.loads(idp.read_text(encoding="utf-8"))
    pick = list(range(0, len(m), 500))
    V = R.get_encoder("cuda" if torch.cuda.is_available() else "cpu").encode_images(
        [Image.open(ROOT / m[i]["path"]) for i in pick])
    assert (V * E[pick]).sum(1).min() > 0.999


@pytest.mark.skipif(not R.has_index("test_gallery"), reason="chưa dựng chỉ mục MobileNetV4 cho test_gallery")
def test_engine_search_finds_itself():
    from app.engine_service import AppSearchService
    svc = AppSearchService(index_dir="index/test_gallery")
    pid = str(svc.id_map[7]["item_id"])
    before = [r["item_id"] for r in svc.search_similar_by_item(pid, 5)[0]]
    res, ms = svc.search_image_to_image_mnv4(Image.open(svc.item_image_path(pid)).convert("RGB"), 10)
    assert res[0]["item_id"] == pid and res[0]["cosine_score"] > 0.999 and len(res) == 10 and ms > 0
    assert [r["rank"] for r in res] == list(range(1, 11)) and all(r["image_exists"] for r in res)
    assert [r["item_id"] for r in svc.search_similar_by_item(pid, 5)[0]] == before  # chỉ mục SigLIP2 không bị đổi


def _tab_script():
    import streamlit as st
    from PIL import Image
    import app.tabs.image_to_image as T

    class Svc:
        def _r(self, name):
            st.session_state.setdefault("calls", []).append(name)
            return [], 12.0

        def search_image_to_image(self, image_input, top_k):
            return self._r("siglip2")

        def search_image_to_image_mnv4(self, image_input, top_k):
            return self._r("mnv4")

        def sample_image_path(self, pid):
            return pid

    T.load_sample_image = lambda p: Image.new("RGB", (32, 32))
    T.log_query = lambda stream, *a, **k: st.session_state.setdefault("streams", []).append(stream)
    T.render_results = lambda *a, **k: None
    T.render_tab_image_to_image(Svc(), {"top_k": 10, "gallery_name": "g"})


def test_tab_switches_encoder_and_clears_old_results():
    at = AppTest.from_function(_tab_script, default_timeout=30).run()
    at.checkbox(key="i2i_use_sample").check().run()
    at.button(key="btn_i2i_submit").click().run()
    assert at.session_state["calls"] == ["siglip2"] and at.session_state["i2i_results"] == []
    at.radio(key="i2i_encoder").set_value("mnv4").run()
    assert at.session_state["i2i_results"] is None  # đổi mô hình thì bỏ kết quả của mô hình cũ
    at.button(key="btn_i2i_submit").click().run()
    assert at.session_state["calls"] == ["siglip2", "mnv4"]
    assert at.session_state["streams"] == ["image_to_image", "image_to_image_mnv4"] and not at.exception
