"""Chạy run_merged_test_gallery_eval.py cho SigLIP2: số đối chiếu trên test_gallery lấy từ lần đo SigLIP2
(reports/siglip2_report/test_gallery.json) thay cho số vit-2, kết quả ghi vào reports/siglip2_report/merged_test_gallery/."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_merged_test_gallery_eval as M
M.PUBLISHED = json.load(open(ROOT / "reports/siglip2_report/test_gallery.json", encoding="utf-8"))
M.OUT = ROOT / "reports/siglip2_report/merged_test_gallery"
M.main()
