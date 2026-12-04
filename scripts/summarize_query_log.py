"""Tổng hợp log độ trễ truy vấn của app (app/query_log.py): p50/p95/p99 theo luồng.

Lưu ý: đây là độ trễ khi người dùng thật dùng app (không warmup, lẫn truy vấn đầu tiên lúc nạp model),
KHÔNG thay cho phép đo chuẩn (warmup 20, cuda.synchronize, đo riêng 4 luồng) dùng trong báo cáo.

  python scripts/summarize_query_log.py [--log <đường dẫn>] [--json <tệp ra>]
        [--entry router] [--since 2026-12-10T14:00] [--until 2026-12-10T16:30]
  --entry router: chỉ lần tìm từ trang người dùng (tab cũ ở trang kỹ thuật không có trường entry).
  --since/--until: khung giờ theo trường ts (giờ máy chạy app, ISO 8601), so sánh dạng chuỗi.
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.query_log import default_log_path, read_log, summarize  # noqa: E402


def filter_rows(rows, entry=None, since=None, until=None):
    """Lọc theo entry và khung giờ [since, until). ts ghi dạng ISO nên so chuỗi cùng định dạng là đúng thứ tự."""
    out = []
    for r in rows:
        ts = str(r.get("ts", ""))
        if entry is not None and r.get("entry") != entry:
            continue
        if since and ts < since:
            continue
        if until and ts >= until:
            continue
        out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--entry", default=None, help="chỉ giữ dòng có entry này (vd. router)")
    ap.add_argument("--since", default=None, help="ts >= giá trị này, vd. 2026-12-10T14:00")
    ap.add_argument("--until", default=None, help="ts < giá trị này")
    args = ap.parse_args()
    path = pathlib.Path(args.log) if args.log else default_log_path()
    rows = filter_rows(read_log(path), args.entry, args.since, args.until)
    summ = summarize(rows)
    flt = ", ".join(f"{k}={v}" for k, v in (("entry", args.entry), ("since", args.since), ("until", args.until)) if v)
    print(f"Log: {path} ({len(rows)} dòng{'; lọc ' + flt if flt else ''})")
    print(f"{'luồng':16s} {'n':>6s} {'lỗi':>5s} {'p50':>9s} {'p95':>9s} {'p99':>9s} {'max':>9s}  (ms)")
    for s, v in summ.items():
        f = lambda x: f"{x:9.1f}" if x is not None else f"{'-':>9s}"
        print(f"{s:16s} {v['n']:6d} {v['n_error']:5d} {f(v['p50_ms'])} {f(v['p95_ms'])} {f(v['p99_ms'])} {f(v['max_ms'])}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps({"log": str(path), "n_rows": len(rows), "filter": {"entry": args.entry, "since": args.since, "until": args.until}, "streams": summ},
                                                      ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
