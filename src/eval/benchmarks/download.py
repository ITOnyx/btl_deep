"""
Tải phần tối thiểu của benchmark công khai cho giao thức đánh giá (Pha 4.2).

- fashion200k: 5 tệp labels/*_test_detect_all.txt + image_urls.txt (Drive chính thức của tác giả),
  ảnh test tải theo URL trong image_urls.txt. Không tải ảnh train.
- fashioniq: captions/cap.*.val.json, image_splits/split.*.val.json (repo chính thức),
  image_url/asin2url.*.txt (repo hongwang600/fashion-iq-metadata mà README chính thức trỏ tới),
  ảnh val tải theo URL. Ảnh giữ chỗ "không có ảnh" của Amazon (broken_links) bị coi là thiếu.

Mỗi ảnh có một dòng trong download_status.csv: rel_path, url, status (ok | http_error | decode_error |
placeholder), bytes, sha256. Ảnh lỗi giải mã/ảnh giữ chỗ không ghi vào thư mục ảnh mà vào _rejected/ (Luật 2).

Dùng:  python -m src.eval.benchmarks.download --dataset fashion200k|fashioniq [--workers 16]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import pathlib
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[3]
BENCH = ROOT / "data" / "public_benchmarks"
UA = {"User-Agent": "Mozilla/5.0 (research benchmark download)"}

F200K_DRIVE = {  # tên tệp -> (id, resourcekey); thư mục Drive chính thức của github.com/xthan/fashion-200k
    "image_urls.txt": ("0B4Eo9mft9jwoWEpWTXBUWThJS28", "0-uzeRv4P5GPxS3H582JLt3Q"),
    "labels/dress_test_detect_all.txt": ("0B4Eo9mft9jwoWTZBQkdXLVBteW8", "0-0X42AjqVoA45ZU4fXo-jRA"),
    "labels/jacket_test_detect_all.txt": ("0B4Eo9mft9jwoZjdrUzBrVHJNMTQ", "0-_-q1QYTeykEUiQN-QnpdWw"),
    "labels/pants_test_detect_all.txt": ("0B4Eo9mft9jwoZXNfZ2Z1UjdoLXM", "0-cMsff9cS2V-OhHgtYjmHNQ"),
    "labels/skirt_test_detect_all.txt": ("0B4Eo9mft9jwoOW16SGs3VWpCZWc", "0-G0xoS6nk4tCCzJL0sBolMQ"),
    "labels/top_test_detect_all.txt": ("0B4Eo9mft9jwoZnM0b29LUmFqSkU", "0-q_ONs5IzirN3t-2BiZD3WA"),
}
FIQ_REPO = "https://raw.githubusercontent.com/XiaoxiaoGuo/fashion-iq/master"
FIQ_META = "https://raw.githubusercontent.com/hongwang600/fashion-iq-metadata/master/image_url"
FIQ_CATS = ("dress", "shirt", "toptee")
FIQ_PLACEHOLDERS = ("B008583YKC.jpg", "B00A885VUI.jpg", "B00AZJJE1C.jpg")  # 3 ảnh khác nhau trong broken_links/


def fetch(url: str, timeout: int = 30, retries: int = 2) -> bytes:
    last = None
    for i in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    raise last  # type: ignore[misc]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_meta(url: str, dest: pathlib.Path) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        b = fetch(url, timeout=120)
        if b[:5].lower() in (b"<!doc", b"<html", b"<?xml"):
            raise RuntimeError(f"Tải {url} trả về HTML/XML, không phải tệp dữ liệu")
        dest.write_bytes(b)
    b = dest.read_bytes()
    return {"file": dest.relative_to(BENCH).as_posix(), "url": url, "bytes": len(b), "sha256": sha256_bytes(b)}


def drive_url(fid: str, rkey: str) -> str:
    return f"https://drive.usercontent.google.com/download?id={fid}&export=download&resourcekey={rkey}&confirm=t"


def download_images(jobs: list[tuple[str, str]], root: pathlib.Path, placeholder_sha: set[str], workers: int) -> list[dict]:
    """jobs: (rel_path, url). Trả về danh sách bản ghi trạng thái (thứ tự như jobs)."""
    status_path = root / "download_status.csv"
    done: dict[str, dict] = {}
    if status_path.exists():  # resume
        with open(status_path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["status"] in ("ok", "placeholder", "decode_error"):
                    done[r["rel_path"]] = r
    lock = threading.Lock()
    results: dict[str, dict] = dict(done)
    todo = [j for j in jobs if j[0] not in done]
    print(f"[{root.name}] {len(jobs)} ảnh, đã có {len(done)}, cần tải {len(todo)}", flush=True)

    def work(job):
        rel, url = job
        rec = {"rel_path": rel, "url": url, "status": "", "bytes": 0, "sha256": ""}
        try:
            b = fetch(url)
        except Exception as e:  # noqa: BLE001
            rec["status"] = "http_error"
            rec["error"] = type(e).__name__ + ":" + str(e)[:80]
            return rec
        rec["bytes"], rec["sha256"] = len(b), sha256_bytes(b)
        sha1 = hashlib.sha1(b).hexdigest()
        if sha1 in placeholder_sha:
            rec["status"] = "placeholder"
            dest = root / "_rejected" / "placeholder" / rel
        else:
            try:
                with Image.open(io.BytesIO(b)) as im:
                    im.convert("RGB").load()
                rec["status"] = "ok"
                dest = root / rel
            except Exception:  # noqa: BLE001
                rec["status"] = "decode_error"
                dest = root / "_rejected" / "decode_error" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b)
        return rec

    t0 = time.time()
    n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, j) for j in todo]
        for fu in as_completed(futs):
            rec = fu.result()
            with lock:
                results[rec["rel_path"]] = rec
                n += 1
                if n % 1000 == 0:
                    print(f"  {n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
                    _write_status(status_path, results, jobs)
    _write_status(status_path, results, jobs)
    return [results[r] for r, _ in jobs if r in results]


def _write_status(path: pathlib.Path, results: dict, jobs) -> None:
    keys = ["rel_path", "url", "status", "bytes", "sha256", "error"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for rel, _ in jobs:
            if rel in results:
                w.writerow(results[rel])


def summarize(recs: list[dict], n_jobs: int) -> dict:
    from collections import Counter
    c = Counter(r["status"] for r in recs)
    ok_sha = Counter(r["sha256"] for r in recs if r["status"] == "ok")
    repeated = {h: k for h, k in ok_sha.items() if k >= 5}
    return {"n_requested": n_jobs, "status_counts": dict(c),
            "identical_bytes_ge5": {"n_hashes": len(repeated), "n_images": sum(repeated.values()),
                                    "top": sorted(repeated.values(), reverse=True)[:10]}}


def run_fashion200k(workers: int) -> dict:
    root = BENCH / "fashion200k"
    meta = [fetch_meta(drive_url(*v), root / k) for k, v in F200K_DRIVE.items()]
    urls = {}
    with open(root / "image_urls.txt", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) == 2:
                urls[p[0]] = p[1]
    jobs, seen = [], set()
    for lf in sorted((root / "labels").glob("*_test_detect_all.txt")):
        for line in open(lf, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[0] not in seen:
                seen.add(p[0])
                jobs.append((p[0], urls.get(p[0], "")))
    no_url = [j for j in jobs if not j[1]]
    jobs = [j for j in jobs if j[1]]
    recs = download_images(jobs, root, set(), workers)
    s = summarize(recs, len(jobs) + len(no_url))
    s["no_url"] = len(no_url)
    return {"meta_files": meta, "summary": s}


def run_fashioniq(workers: int) -> dict:
    root = BENCH / "fashioniq"
    meta = []
    for c in FIQ_CATS:
        meta.append(fetch_meta(f"{FIQ_REPO}/captions/cap.{c}.val.json", root / "captions" / f"cap.{c}.val.json"))
        meta.append(fetch_meta(f"{FIQ_REPO}/image_splits/split.{c}.val.json", root / "image_splits" / f"split.{c}.val.json"))
        meta.append(fetch_meta(f"{FIQ_META}/asin2url.{c}.txt", root / "image_url" / f"asin2url.{c}.txt"))
    ph = set()
    for name in FIQ_PLACEHOLDERS:
        b = fetch(f"{FIQ_META}/broken_links/{name}")
        (root / "image_url" / "broken_links").mkdir(parents=True, exist_ok=True)
        (root / "image_url" / "broken_links" / name).write_bytes(b)
        ph.add(hashlib.sha1(b).hexdigest())
    jobs, seen, no_url = [], set(), 0
    for c in FIQ_CATS:
        url = {}
        for line in open(root / "image_url" / f"asin2url.{c}.txt", encoding="utf-8"):
            p = line.split()
            if len(p) >= 2:
                url[p[0]] = p[-1]
        need = set(json.load(open(root / "image_splits" / f"split.{c}.val.json", encoding="utf-8")))
        for x in json.load(open(root / "captions" / f"cap.{c}.val.json", encoding="utf-8")):
            need |= {x["candidate"], x["target"]}
        for a in sorted(need):
            if a in seen:
                continue
            seen.add(a)
            if a in url:
                jobs.append((f"images/{a}.jpg", url[a]))
            else:
                no_url += 1
    recs = download_images(jobs, root, ph, workers)
    s = summarize(recs, len(jobs) + no_url)
    s["no_url"] = no_url
    s["placeholder_sha1"] = sorted(ph)
    return {"meta_files": meta, "summary": s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["fashion200k", "fashioniq"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = {"fashion200k": run_fashion200k, "fashioniq": run_fashioniq}[a.dataset](a.workers)
    out["dataset"] = a.dataset
    out["downloaded_at"] = dt.datetime.now().isoformat(timespec="seconds")
    p = BENCH / a.dataset / "download_summary.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
