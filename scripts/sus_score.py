"""Tính điểm SUS và kết quả nhiệm vụ của buổi thử với người dùng (Pha 3b, Bước 4).

Đầu vào (CSV UTF-8, mẫu trống ở reports/hoan_thien/usability/):
  --sus   sus.csv    : participant,q1,...,q10[,it_background]   (mỗi câu 1–5: 1 = Hoàn toàn không đồng ý, 5 = Hoàn toàn đồng ý)
  --tasks tasks.csv  : participant,task,completed,time_s,errors,assist,it_background,device,access
                       completed/assist/it_background: 1 hoặc 0; device: phone|desktop; access: local|lan
Kết quả tách thêm theo it_background (1 = có nền CNTT, 0 = không). Nhóm của mỗi người lấy từ cột it_background
của sus.csv nếu có, không thì từ tasks.csv. Thời gian chỉ để tham khảo (người thử vừa làm vừa nói to);
chỉ số chính là tỷ lệ hoàn thành và SUS.
SUS (Brooke 1996): câu lẻ đóng góp (điểm − 1), câu chẵn đóng góp (5 − điểm); tổng × 2,5 -> 0–100.
Khoảng tin cậy 95%: bootstrap 1000 lần (seed 42) trên người tham gia. Chưa có dữ liệu thì ghi "CHƯA ĐO".
Mốc tham khảo (Bangor và cộng sự 2009; Sauro 2011): 68 là mức trung bình của nhiều nghiên cứu.

Chạy: python scripts/sus_score.py --sus <sus.csv> [--tasks <tasks.csv>] [--out <json>]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOT = 1000
SEED = 42


def sus_score(answers: list) -> float:
    """answers: 10 số nguyên 1–5 theo thứ tự câu 1..10."""
    if len(answers) != 10 or any(a not in (1, 2, 3, 4, 5) for a in answers):
        raise ValueError(f"cần đúng 10 câu trả lời 1–5, nhận {answers}")
    return 2.5 * sum((a - 1) if i % 2 == 0 else (5 - a) for i, a in enumerate(answers))


def boot_ci(values: list, stat=statistics.mean, n: int = BOOT, seed: int = SEED):
    if len(values) < 2:
        return None
    rnd = random.Random(seed)
    s = sorted(stat([rnd.choice(values) for _ in values]) for _ in range(n))
    return [round(s[int(0.025 * n)], 2), round(s[int(0.975 * n) - 1], 2)]


def _bg(v):
    v = (v or "").strip()
    return int(v) if v in ("0", "1") else None


def read_sus(path: Path, groups: dict = None) -> dict:
    """participant -> điểm SUS. Nếu truyền groups (dict), điền participant -> it_background từ cột tùy chọn."""
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not (row.get("participant") or "").strip():
                continue
            pid = row["participant"].strip()
            out[pid] = sus_score([int(row[f"q{i}"]) for i in range(1, 11)])
            if groups is not None and _bg(row.get("it_background")) is not None:
                groups[pid] = _bg(row.get("it_background"))
    return out


def read_task_rows(path: Path) -> list:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not (row.get("participant") or "").strip():
                continue
            rows.append({
                "participant": row["participant"].strip(), "task": row["task"].strip(),
                "completed": int(row["completed"]), "time_s": float(row["time_s"]) if row.get("time_s") else None,
                "errors": int(row["errors"] or 0), "assist": int(row.get("assist") or 0),
                "it_background": _bg(row.get("it_background")),
                "device": (row.get("device") or "").strip() or None, "access": (row.get("access") or "").strip() or None})
    return rows


def summarize_tasks(rows: list) -> dict:
    per = defaultdict(list)
    for r in rows:
        per[r["task"]].append(r)
    res = {}
    for task, rs in sorted(per.items()):
        times = [r["time_s"] for r in rs if r["completed"] and r["time_s"] is not None]
        res[task] = {"n": len(rs), "completion_rate": round(sum(r["completed"] for r in rs) / len(rs), 3),
                     "completed_without_help": sum(r["completed"] and not r["assist"] for r in rs),
                     "median_time_s_completed_reference_only": round(statistics.median(times), 1) if times else None,
                     "mean_errors": round(statistics.mean(r["errors"] for r in rs), 2)}
    return res


def sus_summary(vals: list):
    if not vals:
        return None
    return {"n": len(vals), "mean": round(statistics.mean(vals), 2), "median": round(statistics.median(vals), 2),
            "sd": round(statistics.stdev(vals), 2) if len(vals) > 1 else None, "ci95_bootstrap": boot_ci(vals)}


def by_it_background(scores: dict, groups: dict, task_rows: list) -> dict:
    out = {}
    for g, name in ((1, "it_background_1"), (0, "it_background_0")):
        vals = [v for p, v in scores.items() if groups.get(p) == g]
        rows = [r for r in task_rows if (r["it_background"] if r["it_background"] is not None else groups.get(r["participant"])) == g]
        out[name] = {"sus": sus_summary(vals) or "CHƯA ĐO", "tasks": summarize_tasks(rows) or "CHƯA ĐO"}
    unknown = [p for p in scores if p not in groups]
    if unknown:
        out["unknown_group"] = unknown
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sus", type=Path, required=True)
    ap.add_argument("--tasks", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "hoan_thien" / "data" / "usability_results.json")
    a = ap.parse_args()
    groups: dict = {}
    scores = read_sus(a.sus, groups) if a.sus.is_file() else {}
    task_rows = read_task_rows(a.tasks) if a.tasks and a.tasks.is_file() else []
    for r in task_rows:  # nhóm từ tasks.csv cho người chưa có cột it_background trong sus.csv
        if r["it_background"] is not None:
            groups.setdefault(r["participant"], r["it_background"])
    vals = list(scores.values())
    res = {"script": "scripts/sus_score.py", "bootstrap": BOOT, "seed": SEED, "n_participants": len(vals),
           "note": "Chỉ số chính: tỷ lệ hoàn thành và SUS. Thời gian chỉ để tham khảo (người thử nói to khi làm)."}
    res["sus"] = {"per_participant": scores, **sus_summary(vals)} if vals else "CHƯA ĐO: chưa có phiếu SUS nào"
    if a.tasks:
        res["tasks"] = summarize_tasks(task_rows) or "CHƯA ĐO: chưa có dòng ghi nhiệm vụ nào"
    res["by_it_background"] = by_it_background(scores, groups, task_rows)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
