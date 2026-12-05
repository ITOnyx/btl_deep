"""Test Pha 4: giao thức benchmark, tra pHash Hamming <= 1, chỉ số và tìm kiếm có loại trừ (dữ liệu tổng hợp)."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.leakage import _flips  # noqa: E402


def _gal():
    rows = [("p1", "black knit  midi Dress"), ("p1", "black knit midi dress"), ("p2", "red skirt"),
            ("p3", "black knit midi dress"), ("p4", "blue top")]
    return [{"idx": i, "product_id": p, "description": P.norm_desc(d), "leak": i == 4} for i, (p, d) in enumerate(rows)]


def test_norm_desc_and_t2i_grouping():
    qs = P.fashion200k_t2i(_gal())
    by = {q["text_en"]: q["relevant"] for q in qs}
    assert by["black knit midi dress"] == [0, 1, 3]  # gộp mô tả trùng, kể cả khác hoa/thường, khoảng trắng
    assert len(qs) == 3
    assert "blue top" not in {q["text_en"] for q in P.fashion200k_t2i(_gal(), drop_leak=True)}


def test_i2i_excludes_self_and_needs_two_images():
    qs = P.fashion200k_i2i(_gal())
    assert {q["query_idx"] for q in qs} == {0, 1}  # chỉ p1 có >= 2 ảnh
    for q in qs:
        assert q["query_idx"] not in q["relevant"] and q["exclude"] == [q["query_idx"]]


def test_clip4cir_join():
    assert P.clip4cir_join("is shiny and silver.", "fit and flare?") == "Is shiny and silver and fit and flare"


def test_fashioniq_drops_pairs_with_missing_images(tmp_path, monkeypatch):
    cap = tmp_path / "fashioniq" / "captions"
    cap.mkdir(parents=True)
    pairs = [{"candidate": "A", "target": "B", "captions": ["x", "y"]},
             {"candidate": "A", "target": "Z", "captions": ["x", "y"]},
             {"candidate": "Z", "target": "B", "captions": ["x", "y"]}]
    for c in P.FIQ_CATS:
        (cap / f"cap.{c}.val.json").write_text(json.dumps(pairs), encoding="utf-8")
    monkeypatch.setattr(P, "BENCH", tmp_path)
    gal = {c: [{"idx": 0, "item_id": "A", "leak": False}, {"idx": 1, "item_id": "B", "leak": False}] for c in P.FIQ_CATS}
    out = P.fashioniq_cir(gal)["dress"]
    assert out["n_pairs_kept"] == 1 and out["dropped"] == {"thieu_dich": 1, "thieu_tham_chieu": 1}
    assert out["queries"][0]["ref_idx"] == 0 and out["queries"][0]["target_idx"] == 1


def test_phash_flips_cover_hamming_one():
    h = "8f373714acfcf4d0"
    f = _flips(h)
    assert len(set(f)) == 65 and f[0] == h
    v = int(h, 16)
    assert all(bin(int(x, 16) ^ v).count("1") == 1 for x in f[1:])


def test_metrics_and_exclusion_search():
    import p4_eval_bench as E
    from src.index.faiss_index import FaissHNSWIndex
    rng = np.random.default_rng(42)
    g = rng.normal(size=(50, 16)).astype(np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    hn = FaissHNSWIndex(dim=16)
    hn.add(g.copy())
    ranked = E.search(hn, g[:3], 5, [{0}, {1}, {2}], set())
    assert all(q not in r for q, r in zip(range(3), ranked)) and all(len(r) == 5 for r in ranked)
    ranked2 = E.search(hn, g[:3], 5, None, {0, 1, 2})
    assert all(not ({0, 1, 2} & set(r)) for r in ranked2)
    m = E.metrics_for([[5, 7, 9]], [[7]], ks=(1, 10))
    assert m["r@1"][0] == 0 and m["r@10"][0] == 1 and abs(m["ap@10"][0] - 0.5) < 1e-9


def test_query_cache_encode_once_and_reuse(tmp_path):
    from src.eval.benchmarks import query_cache as QC

    calls = {"factory": 0, "encode": 0, "close": 0}

    class FakeEnc:
        def close(self):
            calls["close"] += 1

    def factory():
        calls["factory"] += 1
        return FakeEnc()

    tasks = [
        {"key": "f200k_t2i_en", "dataset": "fashion200k", "lang": "en",
         "qids": ["q0", "q1", "q2"], "texts": ["red dress", "blue top", "black skirt"]},
        {"key": "f200k_t2i_vi", "dataset": "fashion200k", "lang": "vi",
         "qids": ["q0", "q1", "q2"], "texts": ["đầm đỏ", "áo xanh", "chân váy đen"]},
    ]

    def encode_fn(enc, task):
        calls["encode"] += 1
        rng = np.random.default_rng(42 + len(task["key"]))
        return rng.normal(size=(len(task["qids"]), 8)).astype(np.float32)

    cache_dir = tmp_path / "B1"
    r1 = QC.ensure_encoded_entries(
        cache_dir,
        code="B1",
        checkpoint_hash="abc123",
        encoder_factory=factory,
        tasks=tasks,
        encode_fn=encode_fn,
        meta_builder=lambda enc: {"encoder": {"code": "B1"}},
        seed=42,
        dim=8,
    )
    assert r1["loaded_model"] is True
    assert r1["encoded"] == ["f200k_t2i_en", "f200k_t2i_vi"]
    assert r1["skipped"] == []
    assert calls == {"factory": 1, "encode": 2, "close": 1}

    # Lần gọi thứ hai: toàn bộ hợp lệ -> KHÔNG nạp mô hình, KHÔNG mã hóa lại
    r2 = QC.ensure_encoded_entries(
        cache_dir,
        code="B1",
        checkpoint_hash="abc123",
        encoder_factory=factory,
        tasks=tasks,
        encode_fn=encode_fn,
        meta_builder=lambda enc: {"encoder": {"code": "B1"}},
        seed=42,
        dim=8,
    )
    assert r2["loaded_model"] is False
    assert r2["encoded"] == []
    assert r2["skipped"] == ["f200k_t2i_en", "f200k_t2i_vi"]
    assert calls == {"factory": 1, "encode": 2, "close": 1}

    arr = QC.load_validated_entry(
        cache_dir, "f200k_t2i_en",
        expected_code="B1", expected_checkpoint_hash="abc123",
        expected_qids=["q0", "q1", "q2"], expected_texts=["red dress", "blue top", "black skirt"],
        expected_lang="en", expected_seed=42, expected_dim=8,
    )
    assert arr.shape == (3, 8) and arr.dtype == np.float32


def test_query_cache_manifest_validation_rejects_mismatches(tmp_path):
    from src.eval.benchmarks import query_cache as QC

    cache_dir = tmp_path / "B1"
    tasks = [
        {"key": "fiq_dress_combiner_en", "dataset": "fashioniq", "lang": "en",
         "qids": ["d0", "d1"], "texts": ["more red", "longer sleeves"],
         "gallery_manifest_sha256": "galhash1"},
    ]
    QC.ensure_encoded_entries(
        cache_dir,
        code="B1",
        checkpoint_hash="ckpt_hash_v1",
        encoder_factory=lambda: object(),
        tasks=tasks,
        encode_fn=lambda enc, t: np.ones((2, 8), dtype=np.float32),
        meta_builder=lambda enc: {},
        seed=42,
        dim=8,
    )

    base_kw = dict(
        expected_code="B1",
        expected_checkpoint_hash="ckpt_hash_v1",
        expected_qids=["d0", "d1"],
        expected_texts=["more red", "longer sleeves"],
        expected_lang="en",
        expected_seed=42,
        expected_dim=8,
        expected_gallery_manifest_sha256="galhash1",
    )
    ok, reason = QC.validate_entry(cache_dir, "fiq_dress_combiner_en", **base_kw)
    assert ok and reason == "ok"

    # Lệch checkpoint_hash (Hash Guard)
    ok, _ = QC.validate_entry(cache_dir, "fiq_dress_combiner_en", **{**base_kw, "expected_checkpoint_hash": "other"})
    assert not ok
    # Lệch danh sách câu (texts_sha256)
    ok, _ = QC.validate_entry(cache_dir, "fiq_dress_combiner_en", **{**base_kw, "expected_texts": ["more blue", "longer sleeves"]})
    assert not ok
    # Lệch qids
    ok, _ = QC.validate_entry(cache_dir, "fiq_dress_combiner_en", **{**base_kw, "expected_qids": ["d0", "d9"]})
    assert not ok
    # Lệch gallery manifest hash (combiner)
    ok, _ = QC.validate_entry(cache_dir, "fiq_dress_combiner_en", **{**base_kw, "expected_gallery_manifest_sha256": "galhash2"})
    assert not ok
    # Thiếu tệp .npy
    (cache_dir / "fiq_dress_combiner_en.npy").unlink()
    ok, _ = QC.validate_entry(cache_dir, "fiq_dress_combiner_en", **base_kw)
    assert not ok


def test_f200k_vi_glossary_fix_conditioned_on_en():
    import p4_fix_f200k_vi as F

    fixed, fired = F.fix_one("blue crop top", "đầu cây xanh")
    assert fixed == "áo crop top xanh" and "crop_top" in fired
    fixed2, fired2 = F.fix_one("blue mid top", "đầu giữa màu xanh")
    assert fixed2 == "áo kiểu giữa màu xanh" and "top_to_ao_kieu" in fired2
    fixed3, fired3 = F.fix_one("gray lace gown", "áo choàng ren màu xám")
    assert fixed3 == "đầm dạ hội ren màu xám" and "gown_to_dam_da_hoi" in fired3
    # Không thay nhầm khi tiếng Anh không chứa từ 'top'
    unchanged, fired_none = F.fix_one("red headband", "băng đô đầu màu đỏ")
    assert unchanged == "băng đô đầu màu đỏ" and fired_none == []


def test_own_bench_sha256_manifest_handles_crlf(tmp_path):
    from src.eval import own_bench as OB

    f1 = tmp_path / "a.json"
    f1.write_text('{"ok": true}\n', encoding="utf-8")
    h1 = OB.sha256_file(f1)
    sha_file = tmp_path / "set.sha256"
    sha_file.write_bytes(f"{h1}  a.json\r\n{'0'*64}  missing.json\r\n".encode("utf-8"))

    res = OB.verify_eval_sha256_manifest(sha_file, tmp_path)
    assert len(res) == 2
    assert res[0]["matched"] is True and res[0]["file"] == "a.json"
    assert res[1]["matched"] is False and res[1]["exists"] is False


def test_own_bench_t2i_cir_integrity_and_sum_composer():
    from src.eval import own_bench as OB

    id_map = [
        {"item_id": "p1", "articleType": "Tshirts", "gender": "Men", "baseColour": "Black"},
        {"item_id": "p2", "articleType": "Tshirts", "gender": "Men", "baseColour": "White"},
        {"item_id": "p3", "articleType": "Jeans", "gender": "Women", "baseColour": "Blue"},
    ]
    strict = {"Tshirts"}
    qs = [
        {"id": "q1", "kind": "template", "query": "áo thun nam đen", "has_diacritics": True,
         "spec": {"articleType": ["Tshirts"], "gender": "Men", "baseColour": ["Black"]}},
        {"id": "q2", "kind": "title", "query": "Quần Jean Nữ SKU01", "has_diacritics": True,
         "spec": {"articleType": ["Jeans"], "gender": "Women"}},
    ]
    t2i_out = OB.check_t2i_integrity(qs, id_map, strict)
    assert t2i_out["all_have_at_least_one_relevant"] is True
    assert t2i_out["kind_counts"] == {"template": 1, "title": 1}

    pairs_ok = [
        {"id": "c1", "ref_product_id": "p1", "changed_attr": "baseColour", "modifier_vi": "đổi sang màu trắng",
         "target_attrs": {"articleType": "Tshirts", "gender": "Men", "baseColour": "White"},
         "gt_product_ids": ["p2"]},
    ]
    cir_ok = OB.check_cir_integrity(pairs_ok, id_map, strict)
    assert cir_ok["integrity"]["all_ok"] is True

    pairs_bad = [
        {"id": "c2", "ref_product_id": "p1", "changed_attr": "baseColour", "modifier_vi": "đổi sang màu trắng",
         "target_attrs": {"articleType": "Tshirts", "gender": "Men", "baseColour": "White"},
         "gt_product_ids": ["p1", "p3"]},  # p1 = ref_in_gt, p3 = attr mismatch
    ]
    cir_bad = OB.check_cir_integrity(pairs_bad, id_map, strict)
    assert cir_bad["integrity"]["all_ok"] is False
    assert cir_bad["integrity"]["ref_in_gt_count"] == 1
    assert cir_bad["integrity"]["gt_attr_mismatch_count"] == 2  # cả p1 (Black!=White) lẫn p3 (Jeans!=Tshirts)

    v = OB.compose_sum_l2(np.array([[1.0, 0.0]], dtype=np.float32), np.array([[0.0, 1.0]], dtype=np.float32))
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-6)
    assert np.allclose(v[0], [1 / np.sqrt(2), 1 / np.sqrt(2)], atol=1e-6)


def test_own_bench_artifacts_invariants():
    import json
    data_dir = ROOT / "reports" / "hoan_thien" / "data"
    inv_path = data_dir / "own_bench_inventory.json"
    if inv_path.exists():
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        assert inv["eval_sha256_verification"]["all_matched"] is True
        assert inv["eval_sha256_verification"]["n_files"] == 8
        dedup = inv["dedup_verification"]
        assert all(v == 0 for v in dedup["sha1_overlap_with_local_train"].values())
        assert all(v == 0 for v in dedup["sha1_overlap_between_galleries"].values())
        assert dedup["product_id_overlap_dev_vs_test"] == 0
        for split, exp_dup in (("crawl_v2_dev", 61), ("crawl_v2_test", 65), ("crawl_v3", 69)):
            g = inv["galleries"][split]
            assert g["t2i"]["all_have_at_least_one_relevant"] is True
            assert g["t2i"]["kind_counts"]["title"] == 100
            assert g["cir"]["integrity"]["all_ok"] is True
            assert g["cir"]["duplicate_modifiers"] == exp_dup

    res_path = data_dir / "own_bench_results.json"
    if res_path.exists():
        res = json.loads(res_path.read_text(encoding="utf-8"))
        assert set(res["by_code"].keys()) == {"B0", "B1", "B2", "B3"}
        for code in ("B0", "B1", "B2", "B3"):
            assert res["by_code"][code]["n_gallery"] == 6926
        assert abs(res["crosscheck_saved_model_only"]["B1"]["got_r10"] - res["crosscheck_saved_model_only"]["B1"]["saved_r10"]) < 1e-4
        assert abs(res["crosscheck_saved_model_only"]["B2"]["got_r10"] - res["crosscheck_saved_model_only"]["B2"]["saved_r10"]) < 1e-4

    v3_path = data_dir / "own_bench_crawl_v3_results.json"
    if v3_path.exists():
        v3 = json.loads(v3_path.read_text(encoding="utf-8"))
        assert v3["eval_sha256_verified"] is True
        assert set(v3["by_code"].keys()) == {"B0", "B1", "B2", "B3"}
        for code in ("B0", "B1", "B2", "B3"):
            assert v3["by_code"][code]["n_gallery"] == 3587
        assert v3["crosscheck_saved_model_only"]["B1"]["r10_exact_match"] is True
        assert v3["crosscheck_saved_model_only"]["B2"]["r10_exact_match"] is True
        assert abs(v3["by_code"]["B1"]["t2i"]["all"]["r@10"] - 0.9426) < 1e-4
        assert abs(v3["by_code"]["B2"]["t2i"]["all"]["r@10"] - 0.6172) < 1e-4


def test_ngt_bucket_and_random_recall():
    from src.eval import own_bench as OB

    assert OB.NGT_BUCKETS == ("1-5", "6-20", "21-100", ">100")
    assert OB.assign_ngt_bucket(1) == "1-5"
    assert OB.assign_ngt_bucket(5) == "1-5"
    assert OB.assign_ngt_bucket(6) == "6-20"
    assert OB.assign_ngt_bucket(20) == "6-20"
    assert OB.assign_ngt_bucket(21) == "21-100"
    assert OB.assign_ngt_bucket(100) == "21-100"
    assert OB.assign_ngt_bucket(101) == ">100"

    assert OB.random_recall_at_k(100, 0, k=10) == 0.0
    assert abs(OB.random_recall_at_k(100, 1, k=10) - 0.1) < 1e-12
    assert OB.random_recall_at_k(100, 91, k=10) == 1.0
    assert OB.random_recall_at_k(100, 100, k=10) == 1.0
    # Monotonic in g
    r_prev = 0.0
    for g in (1, 5, 10, 20, 50, 100):
        r_cur = OB.random_recall_at_k(6926, g, k=10)
        assert r_cur > r_prev
        r_prev = r_cur
    # Exact check: N=20, g=2, k=10 -> 1 - C(18,10)/C(20,10) = 1 - (10*9)/(20*19) = 290/380
    assert abs(OB.random_recall_at_k(20, 2, k=10) - (290.0 / 380.0)) < 1e-12


def test_own_bench_by_ngt_invariants():
    import json

    data_dir = ROOT / "reports" / "hoan_thien" / "data"
    ngt_path = data_dir / "own_bench_by_ngt.json"
    if not ngt_path.exists():
        return
    ngt = json.loads(ngt_path.read_text(encoding="utf-8"))
    buckets = tuple(ngt["buckets_fixed"])
    assert buckets == ("1-5", "6-20", "21-100", ">100")

    # Verify weighted bucket sums match overall metrics in 4.F.2 and 4.F.4
    v2_path = data_dir / "own_bench_results.json"
    v3_path = data_dir / "own_bench_crawl_v3_results.json"
    pairs = []
    if v2_path.exists():
        pairs.append(("crawl_v2_test", json.loads(v2_path.read_text(encoding="utf-8"))))
    if v3_path.exists():
        pairs.append(("crawl_v3", json.loads(v3_path.read_text(encoding="utf-8"))))

    for ds, ref in pairs:
        for task in ("t2i", "cir_sum"):
            sec = ngt["own"][ds][task]
            tot_n = sum(sec["by_bucket"][b]["n"] for b in buckets)
            assert tot_n == sec["overall"]["n"]
            for code in ("B0", "B1", "B2", "B3"):
                w_r10 = sum(
                    sec["by_bucket"][b]["n"] * sec["by_bucket"][b]["models"][code]["r@10"]
                    for b in buckets
                    if sec["by_bucket"][b]["n"] > 0
                ) / tot_n
                w_map = sum(
                    sec["by_bucket"][b]["n"] * sec["by_bucket"][b]["models"][code]["map@10"]
                    for b in buckets
                    if sec["by_bucket"][b]["n"] > 0
                ) / tot_n
                exp_r10 = ref["by_code"][code][task]["all"]["r@10"]
                exp_map = ref["by_code"][code][task]["all"]["map@10"]
                assert abs(w_r10 - exp_r10) < 1e-4, f"{ds} {task} {code} r@10 mismatch"
                assert abs(w_map - exp_map) < 1e-4, f"{ds} {task} {code} map@10 mismatch"
            # Bootstrap must exist for 1-5 and 6-20
            assert "bootstrap_B1_vs_B0" in sec["by_bucket"]["1-5"]
            assert "bootstrap_B1_vs_B0" in sec["by_bucket"]["6-20"]

    # Public benchmarks sanity
    pub = ngt["public"]
    assert pub["fashioniq"]["cir_sum_en"]["n_pairs_total"] == 5669
    assert pub["fashioniq"]["cir_sum_en"]["g_all_equal"] == 1
    assert pub["fashion200k_t2i_en"]["overall"]["n"] == 9853
    assert pub["fashion200k_i2i"]["overall"]["n"] == 26741




