"""Dọn bản sao lồng data/fashion-dataset/fashion-dataset/ (người dùng cho phép 04/12/2026, ngoại lệ Luật 2).

1. Ảnh CHỈ có ở bản lồng (đã quarantine theo reports/quarantine_log.csv nhưng tệp trong data/_quarantine/ đã mất):
   chuyển về đúng quarantine_path ghi trong log (không xóa).
2. Tệp trùng tên ở bản lồng: chỉ xóa khi SHA-256 giống hệt bản ở thư mục chính (tính lại ngay lúc xóa).
   Tệp nào khác nội dung hoặc không có bản chính -> giữ nguyên.
3. data/fashion-dataset/Attributes/: xóa từng tệp chỉ khi giống hệt data/Shopping100k/Attributes/.
Nhật ký: reports/hoan_thien/data/cleanup_fashion_dataset.json. Chạy thử: --dry-run.
"""
import argparse, csv, datetime as dt, hashlib, json, os, pathlib, shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
FD = ROOT / "data" / "fashion-dataset"
NESTED = FD / "fashion-dataset"
LOG = ROOT / "reports" / "hoan_thien" / "data" / "cleanup_fashion_dataset.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
    rec = {"started": dt.datetime.now().isoformat(timespec="seconds"), "dry_run": a.dry_run,
           "moved_to_quarantine": [], "deleted": {"count": 0, "bytes": 0}, "kept_differs": [], "kept_no_main": [],
           "attributes_deleted": [], "attributes_kept": [], "errors": []}

    # 1. chuyển ảnh chỉ có ở bản lồng về quarantine_path theo log
    qlog = {}
    with open(ROOT / "reports" / "quarantine_log.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["original_path"].startswith("data/fashion-dataset/images/"):
                qlog[os.path.basename(r["original_path"])] = r  # bản ghi cuối cùng thắng
    main_imgs = set(os.listdir(FD / "images"))
    for name in sorted(set(os.listdir(NESTED / "images")) - main_imgs):
        r = qlog.get(name)
        if not r or r["status"] == "restored" or not r["quarantine_path"]:
            rec["kept_no_main"].append(name); continue
        dst = ROOT / r["quarantine_path"]
        if dst.exists():
            if sha(dst) == sha(NESTED / "images" / name):
                if not a.dry_run: os.remove(NESTED / "images" / name)
                rec["deleted"]["count"] += 1
            else:
                rec["errors"].append(f"{dst} đã tồn tại và khác nội dung; giữ {name}")
            continue
        rec["moved_to_quarantine"].append({"file": name, "to": r["quarantine_path"], "reason": r["reason"]})
        if not a.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(NESTED / "images" / name), str(dst))

    # 2. xóa bản trùng (kiểm SHA lại từng tệp)
    for sub_nested, sub_main in [(NESTED / "images", FD / "images"), (NESTED / "styles", FD / "styles")]:
        for name in sorted(os.listdir(sub_nested)):
            p, q = sub_nested / name, sub_main / name
            if not q.is_file():
                if (sub_nested.name == "images" and any(m["file"] == name for m in rec["moved_to_quarantine"])):
                    continue
                rec["kept_no_main"].append(str(p.relative_to(ROOT))); continue
            if sha(p) != sha(q):
                rec["kept_differs"].append(str(p.relative_to(ROOT))); continue
            size = p.stat().st_size
            if not a.dry_run: os.remove(p)
            rec["deleted"]["count"] += 1; rec["deleted"]["bytes"] += size
    for name in ("images.csv", "styles.csv"):
        p, q = NESTED / name, FD / name
        if p.is_file() and q.is_file() and sha(p) == sha(q):
            size = p.stat().st_size
            if not a.dry_run: os.remove(p)
            rec["deleted"]["count"] += 1; rec["deleted"]["bytes"] += size
    if not a.dry_run:
        for d in (NESTED / "images", NESTED / "styles", NESTED):
            try:
                d.rmdir()  # chỉ xóa được khi đã rỗng
            except OSError:
                pass

    # 3. Attributes trùng Shopping100k
    for p in sorted((FD / "Attributes").glob("*")):
        q = ROOT / "data" / "Shopping100k" / "Attributes" / p.name
        if q.is_file() and sha(p) == sha(q):
            if not a.dry_run: os.remove(p)
            rec["attributes_deleted"].append(p.name)
        else:
            rec["attributes_kept"].append(p.name)
    if not a.dry_run:
        try: (FD / "Attributes").rmdir()
        except OSError: pass

    rec["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    rec["nested_exists_after"] = NESTED.exists()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    out = LOG.with_name(LOG.stem + ("_dryrun" if a.dry_run else "") + ".json")
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"chuyển quarantine {len(rec['moved_to_quarantine'])} | xóa {rec['deleted']['count']} tệp "
          f"({rec['deleted']['bytes']/2**30:.2f} GB) | giữ vì khác {len(rec['kept_differs'])} | giữ vì không có bản chính "
          f"{len(rec['kept_no_main'])} | Attributes xóa {len(rec['attributes_deleted'])}, giữ {len(rec['attributes_kept'])} "
          f"| lỗi {len(rec['errors'])} | bản lồng còn: {rec['nested_exists_after']} -> {out}")


if __name__ == "__main__":
    main()
