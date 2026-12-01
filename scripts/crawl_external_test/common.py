"""
Tiện ích dùng chung cho crawler kiểm thử ngoài phân phối (external test set):
- Tuân thủ robots.txt (RobotFileParser theo domain)
- Rate limiter 1-2s/request theo domain, retry/backoff, User-Agent học thuật rõ ràng
- Tải ảnh, kiểm tra định dạng/kích thước/banner/lỗi, chuyển RGB JPEG
- Tính blur_score (Laplacian variance), pHash (64-bit), MD5
- Ghi log JSONL có hỗ trợ resume
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

# Dọn biến môi trường TLS bị hỏng trên Windows nếu có
os.environ.pop("CURL_CA_BUNDLE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)

import cv2
import imagehash
import numpy as np
import requests
import yaml
from PIL import Image


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append_jsonl(path: str | Path, record: Dict[str, Any], lock: Optional[threading.Lock] = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    if lock:
        with lock:
            with open(p, "a", encoding="utf-8") as f:
                f.write(line)
    else:
        with open(p, "a", encoding="utf-8") as f:
            f.write(line)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    items: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


class PoliteHttpClient:
    """HTTP client lịch sự: kiểm tra robots.txt, delay 1-2s/domain, retry/backoff."""

    def __init__(self, http_cfg: Dict[str, Any], log_path: Optional[str | Path] = None):
        self.user_agent = http_cfg.get(
            "user_agent",
            "AcademicResearchBot/1.0 (FashionVisualSearch; non-commercial)",
        )
        self.delay_min = float(http_cfg.get("delay_min_sec", 1.0))
        self.delay_max = float(http_cfg.get("delay_max_sec", 2.0))
        self.timeout = float(http_cfg.get("timeout_sec", 15))
        self.max_retries = int(http_cfg.get("max_retries", 3))
        self.backoff_factor = float(http_cfg.get("backoff_factor", 1.5))
        self.log_path = Path(log_path) if log_path else None

        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
            }
        )
        self._domain_locks: Dict[str, threading.Lock] = {}
        self._domain_last_ts: Dict[str, float] = {}
        self._robots_cache: Dict[str, Optional[RobotFileParser]] = {}
        self._meta_lock = threading.Lock()
        self._log_lock = threading.Lock()

    def _log(self, event: Dict[str, Any]) -> None:
        if self.log_path is None:
            return
        event.setdefault("ts", now_iso())
        append_jsonl(self.log_path, event, lock=self._log_lock)

    def _get_domain_lock(self, domain: str) -> threading.Lock:
        with self._meta_lock:
            if domain not in self._domain_locks:
                self._domain_locks[domain] = threading.Lock()
            return self._domain_locks[domain]

    def can_fetch(self, url: str) -> bool:
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        with self._meta_lock:
            rp = self._robots_cache.get(base, "UNSET")  # type: ignore[arg-type]
        if rp == "UNSET":
            rp_obj = RobotFileParser()
            robots_url = f"{base}/robots.txt"
            try:
                resp = self._session.get(robots_url, timeout=10)
                if resp.status_code == 200:
                    rp_obj.parse(resp.text.splitlines())
                elif resp.status_code in (401, 403):
                    # Bị chặn ngay ở robots.txt => từ chối toàn bộ domain
                    rp_obj.parse(["User-agent: *", "Disallow: /"])
                else:
                    rp_obj.allow_all = True
            except Exception:
                rp_obj.allow_all = True
            with self._meta_lock:
                self._robots_cache[base] = rp_obj
            rp = rp_obj
        if rp is None:
            return True
        return rp.can_fetch(self.user_agent, url) and rp.can_fetch("*", url)

    def _respect_rate_limit(self, domain: str) -> None:
        dlock = self._get_domain_lock(domain)
        with dlock:
            last = self._domain_last_ts.get(domain, 0.0)
            target_delay = random.uniform(self.delay_min, self.delay_max)
            elapsed = time.time() - last
            if elapsed < target_delay:
                time.sleep(target_delay - elapsed)
            self._domain_last_ts[domain] = time.time()

    def get(
        self,
        url: str,
        check_robots: bool = True,
        expect_binary: bool = False,
    ) -> Optional[requests.Response]:
        parsed = urlparse(url)
        domain = parsed.netloc
        if check_robots and not self.can_fetch(url):
            self._log({"event": "robots_disallowed", "url": url})
            return None

        for attempt in range(1, self.max_retries + 1):
            self._respect_rate_limit(domain)
            try:
                resp = self._session.get(url, timeout=self.timeout, allow_redirects=True)
                status = resp.status_code
                if status == 200:
                    if not expect_binary:
                        head = resp.text[:4000].lower()
                        if any(
                            tok in head
                            for tok in (
                                "cf-challenge",
                                "just a moment...",
                                "captcha",
                                "verify you are human",
                            )
                        ):
                            self._log({"event": "blocked_captcha", "url": url, "status": status})
                            return None
                    return resp
                if status in (401, 403):
                    self._log({"event": "blocked_http", "url": url, "status": status})
                    return None
                if status == 404:
                    self._log({"event": "not_found", "url": url, "status": status})
                    return None
                if status in (429, 500, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        wait = max(float(retry_after), 3.0)
                    else:
                        base_wait = 5.0 if status == 429 else 1.5
                        wait = base_wait * (self.backoff_factor ** attempt) + random.uniform(0.5, 2.0)
                    self._log(
                        {
                            "event": "retry_http",
                            "url": url,
                            "status": status,
                            "attempt": attempt,
                            "wait_sec": round(wait, 2),
                        }
                    )
                    time.sleep(wait)
                    continue
                self._log({"event": "unexpected_http", "url": url, "status": status})
                return None
            except requests.RequestException as exc:
                wait = self.backoff_factor ** attempt + random.uniform(0.5, 1.0)
                self._log(
                    {
                        "event": "retry_exception",
                        "url": url,
                        "error": f"{type(exc).__name__}: {str(exc)[:120]}",
                        "attempt": attempt,
                    }
                )
                time.sleep(wait)
        return None


def is_rejected_image_url(url: str, reject_keywords: List[str]) -> bool:
    low = (url or "").lower()
    return any(kw in low for kw in reject_keywords)


def detect_promo_or_collage(rgb_img: Image.Image) -> Tuple[bool, str]:
    """
    Phát hiện ảnh banner quảng cáo, bảng size, hoặc ảnh có chữ khuyến mãi lớn.
    Không từ chối ảnh mờ (chỉ ghi blur_score).
    """
    w, h = rgb_img.size
    aspect = w / max(1, h)
    if aspect < 0.35 or aspect > 2.8:
        return True, f"extreme_aspect_{aspect:.2f}"

    arr = np.array(rgb_img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Kiểm tra ảnh đơn sắc/placeholder (std quá thấp)
    if float(np.std(gray)) < 6.0:
        return True, "near_blank_placeholder"

    # Kiểm tra dải banner khuyến mãi dày đặc chữ ở viền trên/dưới (edge density rất cao + màu bão hòa mạnh)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    top_h = max(1, int(h * 0.12))
    bot_h = max(1, int(h * 0.12))
    edges = cv2.Canny(gray, 100, 200)

    top_sat = float(np.mean(hsv[:top_h, :, 1]))
    bot_sat = float(np.mean(hsv[-bot_h:, :, 1]))
    top_edge = float(np.mean(edges[:top_h, :] > 0))
    bot_edge = float(np.mean(edges[-bot_h:, :] > 0))

    # Dải đỏ/vàng/cam rực + nhiều cạnh chữ ở dải đầu hoặc cuối ảnh => nghi banner khuyến mãi lớn
    if (top_sat > 140.0 and top_edge > 0.12) or (bot_sat > 140.0 and bot_edge > 0.12):
        return True, "promo_banner_overlay"

    return False, "ok"


def download_and_save_image(
    client: PoliteHttpClient,
    image_url: str,
    save_path: str | Path,
    img_cfg: Dict[str, Any],
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Tải ảnh từ image_url, kiểm tra chuẩn ảnh, chuyển RGB và lưu JPEG.
    Trả về (ok, reason, metrics_dict).
    """
    reject_kws = img_cfg.get("reject_url_keywords", [])
    if not image_url or is_rejected_image_url(image_url, reject_kws):
        return False, "rejected_url_keyword", {}

    # CDN ảnh (cdn.shopify.com, cdn.hstatic.net, img.onelife.vn, mcdn.coolmate.me, pubcdn.ivymoda.com)
    # không cần tải robots.txt mỗi CDN nhưng vẫn rate-limit lịch sự
    resp = client.get(image_url, check_robots=False, expect_binary=True)
    if resp is None or not resp.content:
        return False, "download_failed", {}

    try:
        with Image.open(io.BytesIO(resp.content)) as im:
            fmt = (im.format or "").upper()
            if fmt not in ("JPEG", "JPG", "PNG", "WEBP"):
                return False, f"unsupported_format_{fmt}", {}
            rgb = im.convert("RGB")
    except Exception as exc:
        return False, f"decode_error_{type(exc).__name__}", {}

    w, h = rgb.size
    min_short = int(img_cfg.get("min_short_side", 224))
    if min(w, h) < min_short:
        return False, f"short_side_too_small_{min(w, h)}", {}

    is_bad, bad_reason = detect_promo_or_collage(rgb)
    if is_bad:
        return False, bad_reason, {}

    out_p = Path(save_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    jpeg_q = int(img_cfg.get("jpeg_quality", 92))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=jpeg_q, optimize=True)
    jpg_bytes = buf.getvalue()
    with open(out_p, "wb") as f:
        f.write(jpg_bytes)

    # Tính blur_score (khớp công thức src/data/image_quality.py), pHash (64-bit), MD5
    gray = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_32F).var()) if gray is not None else 0.0
    phash_str = str(imagehash.phash(rgb.convert("L")))
    md5_str = hashlib.md5(jpg_bytes).hexdigest()

    return True, "ok", {
        "width": int(w),
        "height": int(h),
        "blur_score": round(blur_score, 4),
        "phash": phash_str,
        "md5": md5_str,
    }
