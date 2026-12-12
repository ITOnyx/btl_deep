"""Chạy thử toàn bộ câu Text->Ảnh. Ghi kết quả vào _t2i_test/ (report.json, report.md)."""
import sys, json, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)
OUT = Path(__file__).resolve().parent
log = open(OUT / "run.log", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

report = {"ui": [], "service": [], "errors": []}
UI_QUERIES = ["túi xách màu đỏ", "áo sơ mi nam màu xanh", "váy hoa nữ", "giày thể thao nam",
              "đồng hồ nữ màu đen", "ao so mi nam mau xanh", "giay the thao nam"]

# ---- 1. Mức UI (Streamlit AppTest chạy app/main.py thật) ----
try:
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=600)
    t0 = time.time(); at.run()
    P("UI: app khởi động", round(time.time() - t0, 1), "s; exceptions:", [e.value for e in at.exception])
    report["ui_boot_exceptions"] = [str(e.value) for e in at.exception]
    report["ui_boot_errors"] = [e.value for e in at.error]
    for q in UI_QUERIES:
        rec = {"query": q}
        try:
            ti = [w for w in at.text_input if w.key is None or True][0]
            ti.set_value(q)
            btn = [b for b in at.button if getattr(b, "label", "") == "Tìm kiếm"]
            # form_submit_button nằm trong at.button
            btn[0].click()
            at.run()
            caps = [c.value for c in at.caption]
            rec["captions"] = [c for c in caps if "kết quả" in c or "sản phẩm" in c]
            rec["exceptions"] = [str(e.value) for e in at.exception]
            rec["errors"] = [e.value for e in at.error]
            rec["ok"] = (not rec["exceptions"]) and (not rec["errors"]) and any("Tìm thấy" in c for c in caps)
        except Exception as e:
            rec["ok"] = False; rec["errors"] = [repr(e)]
        P("UI", rec["ok"], q, rec.get("captions"), rec.get("errors"))
        report["ui"].append(rec)
except Exception:
    report["errors"].append("UI: " + traceback.format_exc()); P(traceback.format_exc())

# ---- 2. Mức service: 100 câu viết tay ----
try:
    from app.engine_service import AppSearchService
    svc = AppSearchService(index_dir="index/test_gallery", config_path="config.yaml")
    qs = json.load(open(ROOT / "eval" / "handwritten_queries.json", encoding="utf-8"))
    for q in qs:
        rec = {"id": q["id"], "query": q["query"], "diacritics": q.get("has_diacritics"), "spec": q.get("spec")}
        try:
            res, parsed, ms = svc.search_text_to_image(q["query"], config_id="cfg_v5_09", top_k=10)
            spec = q.get("spec") or {}
            def m(r):
                ok = True
                if spec.get("articleType"): ok &= r.get("articleType") in spec["articleType"]
                if spec.get("gender") and spec["gender"] not in ("Unisex",): ok &= r.get("gender") in (spec["gender"], "Unisex")
                if spec.get("baseColour"): ok &= r.get("baseColour") in spec["baseColour"]
                return bool(ok)
            hits = [m(r) for r in res]
            rec.update(n=len(res), ms=round(ms, 1), top1_match=bool(hits and hits[0]), hits_at10=sum(hits),
                       top3=[(r.get("articleType"), r.get("gender"), r.get("baseColour")) for r in res[:3]],
                       parsed={k: v for k, v in (parsed or {}).items()}, ok=len(res) > 0)
        except Exception as e:
            rec.update(ok=False, error=repr(e))
        P("SVC", rec["id"], rec.get("ok"), rec.get("n"), rec.get("hits_at10"), rec["query"])
        report["service"].append(rec)
except Exception:
    report["errors"].append("SERVICE: " + traceback.format_exc()); P(traceback.format_exc())

json.dump(report, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
P("XONG")
open(OUT / "DONE.txt", "w").write("done")
