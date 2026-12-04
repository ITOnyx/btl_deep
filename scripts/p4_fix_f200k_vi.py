"""
Pha 4 (Mục B) — Rà soát và sửa lỗi dịch thuật ngữ thời trang cho bản dịch VI Fashion200K.

Không ghi đè bản gốc `bench_translations_fashion200k.json`; lưu bản đã sửa vào
`reports/hoan_thien/data/bench_translations_fashion200k_v2.json` kèm thống kê từng quy tắc
(số câu áp dụng, ví dụ trước/sau) vào `reports/hoan_thien/data/bench_f200k_vi_fix_audit.json`.

Mọi quy tắc đều có điều kiện trên cả chuỗi EN nguồn và chuỗi VI dịch để tránh thay nhầm.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "reports" / "hoan_thien" / "data"
SRC_PATH = DATA / "bench_translations_fashion200k.json"
OUT_PATH = DATA / "bench_translations_fashion200k_v2.json"
AUDIT_PATH = DATA / "bench_f200k_vi_fix_audit.json"


# (rule_id, en_regex, vi_regex, replacement, note)
RULES: list[tuple[str, str, str, str, str]] = [
    ("crop_top", r"\bcrop[\s-]+top\b", r"(?:đầu\s+cây\s+trồng|đầu\s+cây|cắt\s+đầu)", "áo crop top",
     "giữ thuật ngữ crop top + áo"),
    ("tank_top", r"\btank[\s-]+top\b", r"(?:đầu\s+xe\s+tăng|đầu\s+bể|xe\s+tăng\s+đầu|bể\s+đầu)", "áo tank top",
     "giữ thuật ngữ tank top + áo"),
    ("cold_shoulder", r"\bcold[\s-]+shoulder\b", r"vai\s+lạnh", "trễ vai",
     "kiểu vai hở / trễ vai"),
    ("off_shoulder", r"\boff(?:[\s-]+the)?[\s-]+shoulder\b", r"(?:tắt\s+vai|ngoài\s+vai)", "trễ vai",
     "kiểu trễ vai"),
    ("plus_size", r"\bplus[\s-]+size\b", r"cộng(?:\s+với)?\s+kích\s+thước", "cỡ lớn",
     "kích cỡ big size / cỡ lớn"),
    ("bomber", r"\bbomber\b", r"máy\s+bay\s+ném\s+bom", "áo khoác bomber",
     "giữ thuật ngữ bomber"),
    ("top_to_ao_kieu", r"\btop\b", r"(?<!\w)đầu(?!\w)", "áo kiểu",
     "lỗi dịch 'top' → 'đầu' (872 câu)"),
    ("tank_to_ao_ba_lo", r"\btank\b", r"(?:xe\s+tăng|(?<!\w)bể(?!\w))", "áo ba lỗ",
     "tank dress / tank gown / tank"),
    ("gown_to_dam_da_hoi", r"\bgown\b", r"áo\s+choàng", "đầm dạ hội",
     "lỗi dịch 'gown' → 'áo choàng'"),
    ("leggings", r"\bleggings?\b", r"xà\s+cạp", "quần legging",
     "giữ thuật ngữ legging"),
    ("sheath", r"\bsheath\b", r"(?<!\w)vỏ(?!\w)", "dáng ôm",
     "sheath dress → đầm dáng ôm"),
    ("shell", r"\bshell\b", r"(?<!\w)vỏ(?!\w)", "áo kiểu",
     "silk/lace shell → áo kiểu"),
    ("flare", r"\bflare\b", r"(?:pháo\s+sáng|bùng\s+phát)", "dáng xòe",
     "fit & flare / flare pants"),
    ("skater", r"\bskater\b", r"trượt\s+băng", "skater dáng xòe",
     "giữ thuật ngữ skater"),
    ("cargo", r"\bcargo\b", r"hàng\s+hóa", "túi hộp",
     "cargo pants → quần túi hộp"),
    ("distressed", r"\bdistressed\b", r"(?:đau\s+khổ|phiền\s+muộn|căng\s+thẳng)", "mài rách",
     "distressed denim"),
    ("skinny", r"\bskinny\b", r"(?<!\w)gầy(?!\w)", "skinny ôm",
     "giữ thuật ngữ skinny"),
    ("slim", r"\bslim\b", r"(?<!\w)mỏng(?!\w)", "dáng ôm",
     "slim leg / slim fit"),
    ("cropped", r"\bcropped\b", r"(?<!\w)cắt(?!\w)", "dáng lửng",
     "cropped top / cropped trousers"),
    ("crop_non_top", r"\bcrop\b(?!\s+top\b)", r"(?:cây\s+trồng|(?<!\w)cây(?!\w))", "dáng lửng",
     "crop pant / crop jacket"),
    ("slip", r"\bslip\b", r"(?<!\w)trượt(?!\w)", "hai dây",
     "slip dress / slip cami"),
    ("wrap", r"\bwrap\b", r"(?<!\w)bọc(?!\w)", "quấn eo",
     "wrap dress / wrap top"),
    ("track", r"\btrack\b", r"theo\s+dõi", "thể thao",
     "track pants"),
    ("shift", r"\bshift\b", r"thay\s+đổi", "dáng suông",
     "shift dress"),
    ("trench", r"\btrench\b", r"(?:chiến\s+hào|(?<!\w)rãnh(?!\w))", "măng tô",
     "trench coat / jacket"),
    ("dress_an_mac", r"\bdress\b", r"ăn\s+mặc", "đầm",
     "lỗi dịch 'dress' → 'ăn mặc'"),
    ("navy", r"\bnavy\b", r"(?:màu\s+xanh\s+hải\s+quân|xanh\s+hải\s+quân|hải\s+quân)", "xanh navy",
     "màu xanh navy"),
]


def fix_one(en: str, vi: str) -> tuple[str, list[str]]:
    en_l = en.lower()
    cur = vi
    fired: list[str] = []
    for rid, en_pat, vi_pat, repl, _ in RULES:
        if not re.search(en_pat, en_l):
            continue
        new_s, n = re.subn(vi_pat, repl, cur, flags=re.IGNORECASE)
        if n > 0:
            cur = new_s
            fired.append(rid)
    # Dọn lặp từ nhẹ phát sinh do ghép cụm (vd. "áo áo kiểu", "màu xanh xanh navy")
    cur = re.sub(r"\báo\s+áo\s+", "áo ", cur, flags=re.IGNORECASE)
    cur = re.sub(r"\bquần\s+quần\s+", "quần ", cur, flags=re.IGNORECASE)
    cur = re.sub(r"\bxanh\s+xanh\s+navy\b", "xanh navy", cur, flags=re.IGNORECASE)
    cur = re.sub(r"\s+", " ", cur).strip()
    return cur, fired


def main() -> None:
    raw = json.load(open(SRC_PATH, encoding="utf-8"))
    src_tr: dict[str, str] = raw["translations"]
    new_tr: dict[str, str] = {}

    rule_counts = {r[0]: 0 for r in RULES}
    rule_examples: dict[str, list[dict]] = {r[0]: [] for r in RULES}
    n_changed = 0

    for en, vi in src_tr.items():
        fixed, fired = fix_one(en, vi)
        new_tr[en] = fixed
        if fixed != vi:
            n_changed += 1
        for rid in fired:
            rule_counts[rid] += 1
            if len(rule_examples[rid]) < 3:
                rule_examples[rid].append({"en": en, "before": vi, "after": fixed})

    out_payload = {
        "provenance": {
            **raw.get("provenance", {}),
            "postprocess_version": "f200k_vi_v2_fashion_glossary",
            "base_file": "reports/hoan_thien/data/bench_translations_fashion200k.json",
            "n_total": len(src_tr),
            "n_changed": n_changed,
            "n_rules": len(RULES),
            "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        },
        "translations": new_tr,
    }
    OUT_PATH.write_text(json.dumps(out_payload, ensure_ascii=False, indent=1), encoding="utf-8")

    audit = {
        "base_file": "reports/hoan_thien/data/bench_translations_fashion200k.json",
        "output_file": "reports/hoan_thien/data/bench_translations_fashion200k_v2.json",
        "n_total": len(src_tr),
        "n_changed": n_changed,
        "pct_changed": round(100.0 * n_changed / len(src_tr), 2),
        "rules": [
            {
                "rule_id": rid,
                "en_regex": en_pat,
                "vi_regex": vi_pat,
                "replacement": repl,
                "note": note,
                "n_fired": rule_counts[rid],
                "examples": rule_examples[rid],
            }
            for rid, en_pat, vi_pat, repl, note in RULES
        ],
    }
    AUDIT_PATH.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Changed {n_changed}/{len(src_tr)} ({audit['pct_changed']}%) queries -> {OUT_PATH.name}")
    for r in audit["rules"]:
        if r["n_fired"] > 0:
            ex = r["examples"][0]
            print(f"  {r['rule_id']:20s}: {r['n_fired']:4d} | {ex['en']} : '{ex['before']}' -> '{ex['after']}'")


if __name__ == "__main__":
    main()
