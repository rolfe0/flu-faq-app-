#!/usr/bin/env python3
"""
聚焦式官方網站爬蟲（只使用 Python 標準函式庫）

做什麼：
  從幾個入口頁出發，沿連結往下爬（限制官方網域、深度、頁數），
  清理內容、切段，輸出 data/crawled_index.json 給 app.py 檢索。

守規矩：
  1. 先讀 robots.txt，被禁止的路徑不抓；讀不到 robots.txt（非 404）就整個網域跳過。
  2. 每次請求間隔 --delay 秒（預設 1.5 秒），並有逾時、頁面大小上限。
  3. 只允許官方網域白名單；只抓 HTML，不抓 PDF 與圖片。
  4. 增量更新：內容雜湊值沒變就沿用舊資料；明確 404/410 的頁面才從索引移除。

用法：
  python crawler.py                         # 用預設入口頁 + data/flu_faq.json 的網址
  python crawler.py --max-pages 60 --max-depth 1
  python crawler.py --dry-run               # 只列出會抓哪些頁面，不輸出索引
"""
import argparse
import hashlib
import html as html_lib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime, timedelta, timezone
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

TAIPEI_TZ = timezone(timedelta(hours=8))
USER_AGENT = "flu-rag-crawler/1.0 (educational project; low-rate, honors robots.txt)"
ALLOWED_DOMAINS = ["cdc.gov.tw", "mohw.gov.tw", "fda.gov.tw", "hpa.gov.tw"]

# 預設入口頁（來自疾管署首頁選單與新聞稿列表）
DEFAULT_SEEDS = [
    "https://www.cdc.gov.tw/Category/List/_MJYeQXoPjzYik1sYwTj6Q",  # 公費疫苗項目與接種時程
    "https://www.cdc.gov.tw/Category/List/SI4DlKBGujaYVJVSVKmwJw",  # 疫苗資訊
    "https://www.cdc.gov.tw/Category/List/fAKownqYZkbLT9yoRi1fIA",  # 各類對象預防接種建議
    "https://www.cdc.gov.tw/Category/List/JPpvMPdtecyvEo1QNitvyA",  # 疫苗簡介
    "https://www.cdc.gov.tw/Category/List/TcKynGco9G59NR02tsMyaQ",  # 預防接種單位及諮詢資訊
    "https://www.cdc.gov.tw/Bulletin/List/MmgtpeidAR5Ooai4-fgHzQ",  # 新聞稿
    # 流感衛教問答頁（內含預防、症狀、公費對象、接種注意事項等）
    "https://www.cdc.gov.tw/Category/QAPage/DQWXG19u2cXMH1jwGKXHug",
    "https://www.cdc.gov.tw/Category/QAPage/YgeC_ca-wDJqW2fnH6CLdg",
    "https://www.cdc.gov.tw/En/Category/QAPage/T93ZfoLyyuCaZvKf7v9eww",
    "https://www.cdc.gov.tw/En/Category/QAPage/ZtgdkdK4_XGPN-OlS2s7sg",
    "https://www.cdc.gov.tw/En/Category/QAPage/DJgcTnIjWNFo1qKKVEN_Ig",
]

# 連結的文字或標題含這些關鍵字才跟進（避免沿著全站選單亂爬）
LINK_KEYWORDS = re.compile(r"流感|疫苗|接種|公費|新冠|COVID|肺炎鏈球|肺鏈|抗病毒|左流右新|類流感")
# 頁面內文至少出現這麼多次「流感／疫苗」才收進索引
PAGE_MIN_HITS = 3
SKIP_EXT = re.compile(r"\.(pdf|jpe?g|png|gif|svg|zip|rar|7z|docx?|xlsx?|pptx?|odt|ods|mp4|mp3|css|js|ico)(\?|$)", re.I)

DATE_PATTERN = re.compile(
    r"(?:最後更新日期|更新日期|發布日期|發佈日期|UpdateTime)\s*[:：]?\s*(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})"
)


def now_taipei():
    return datetime.now(TAIPEI_TZ)


def is_allowed(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


# ---------------------------------------------------------------------------
# robots.txt
# ---------------------------------------------------------------------------
_robots = {}


def robots_ok(url: str) -> bool:
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = RobotFileParser()
        try:
            req = urllib.request.Request(base + "/robots.txt", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=15) as resp:
                rp.parse(resp.read().decode("utf-8", errors="ignore").splitlines())
            _robots[base] = rp
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                rp.parse([])  # 沒有 robots.txt：視為沒有限制
                _robots[base] = rp
            else:
                print(f"[robots] {base} 讀取失敗 HTTP {e.code}，保守起見略過此網域")
                _robots[base] = None
        except Exception as e:
            print(f"[robots] {base} 讀取失敗（{type(e).__name__}），保守起見略過此網域")
            _robots[base] = None
    rp = _robots[base]
    return bool(rp and rp.can_fetch(USER_AGENT, url))


# ---------------------------------------------------------------------------
# 抓取
# ---------------------------------------------------------------------------
_last_request = 0.0


def fetch(url: str, delay: float):
    """回傳 (status, html_or_error)。status: 200 / HTTP 碼 / 0（連線錯誤）/ -1（非 HTML）。"""
    global _last_request
    wait = delay - (time.time() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as resp:
            ctype = resp.headers.get("Content-Type", "").lower()
            if "html" not in ctype:
                return -1, f"非 HTML（{ctype}）"
            charset = "utf-8"
            m = re.search(r"charset=([\w\-]+)", ctype)
            if m:
                charset = m.group(1)
            raw = resp.read(2_000_000)
            try:
                return 200, raw.decode(charset, errors="ignore")
            except LookupError:
                return 200, raw.decode("utf-8", errors="ignore")
    except urllib.error.HTTPError as e:
        return e.code, f"HTTP {e.code}"
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# 解析與清理
# ---------------------------------------------------------------------------
def clean_main_html(raw: str) -> str:
    """去掉頁首、選單、頁尾、script/style，只留內容區 HTML。"""
    body = raw.split('id="footer"')[0]  # 疾管署頁面底部整排導覽
    body = re.sub(r"(?is)<(script|style|noscript|header|footer|nav|form|iframe)\b.*?</\1>", "", body)
    body = re.sub(r"(?s)<!--.*?-->", "", body)
    return body


def extract_links(clean_html: str, base_url: str):
    """從「內容區」取連結（不含全站選單），回傳 [(url, 文字)]。"""
    out = []
    for m in re.finditer(r"(?is)<a\b([^>]*)>(.*?)</a>", clean_html):
        attrs, inner = m.group(1), m.group(2)
        href = re.search(r'href\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        if not href:
            continue
        url = urldefrag(urljoin(base_url, html_lib.unescape(href.group(1)).strip()))[0]
        if urlparse(url).scheme not in ("http", "https"):
            continue
        title = re.search(r'title\s*=\s*["\']([^"\']*)["\']', attrs, re.I)
        text = re.sub(r"(?s)<[^>]+>", "", inner)
        text = html_lib.unescape(f"{text} {title.group(1) if title else ''}")
        out.append((url, re.sub(r"\s+", " ", text).strip()))
    return out


def extract_title(raw: str) -> str:
    """優先用內文區第一個「有文字」的 h1；沒有再用 <title>（去掉網站名稱後綴）。"""
    def clean(x):
        x = html_lib.unescape(re.sub(r"(?s)<[^>]+>", "", x))
        return re.sub(r"\s+", " ", x).strip()

    for m in re.finditer(r"(?is)<h1[^>]*>(.*?)</h1>", raw):
        t = clean(m.group(1))
        if t:
            return t
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw)
    if not m:
        return ""
    t = clean(m.group(1))
    return re.split(r"\s+[-|–—]\s+(?:衛生福利部|Taiwan Centers)", t)[0].strip()


def html_to_lines(clean_html: str):
    body = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6]|section|td|th)>", "\n", clean_html)
    body = re.sub(r"(?s)<[^>]+>", "", body)
    lines = [re.sub(r"\s+", " ", html_lib.unescape(l)).strip() for l in body.split("\n")]
    return [l for l in lines if len(l) >= 8]


def chunk_lines(lines, max_len: int = 400):
    chunks, buf = [], ""
    for l in lines:
        if len(buf) + len(l) > max_len and buf:
            chunks.append(buf)
            buf = ""
        buf += (" " if buf else "") + l
    if buf:
        chunks.append(buf)
    return chunks


def extract_updated(raw: str) -> str:
    m = DATE_PATTERN.search(re.sub(r"(?s)<[^>]+>", " ", raw))
    if not m:
        return ""
    y, mo, d = (int(x) for x in m.groups())
    try:
        return f"{y:04d}-{mo:02d}-{d:02d}"
    except ValueError:
        return ""


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def load_seeds(faq_path: str):
    seeds = list(DEFAULT_SEEDS)
    if faq_path and os.path.exists(faq_path):
        try:
            with open(faq_path, "r", encoding="utf-8") as f:
                for item in json.load(f):
                    u = item.get("source_url")
                    if u and u not in seeds:
                        seeds.append(u)
        except Exception as e:
            print(f"[警告] 讀取題庫失敗：{e}")
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/crawled_index.json")
    ap.add_argument("--faq", default="", help="（選用）額外從此 JSON 的 source_url 欄位加入入口頁")
    ap.add_argument("--max-pages", type=int, default=120)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--allow-domain", action="append", default=[], help="額外允許的網域（測試用）")
    ap.add_argument("--seed", action="append", default=[], help="額外入口網址")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ALLOWED_DOMAINS.extend(args.allow_domain)
    today = now_taipei().date().isoformat()

    old_pages = {}
    if os.path.exists(args.out):
        try:
            with open(args.out, "r", encoding="utf-8") as f:
                old_pages = {p["url"]: p for p in json.load(f).get("pages", [])}
        except Exception:
            old_pages = {}

    seeds = args.seed + load_seeds(args.faq)
    queue, seen = deque(), set()
    for s in seeds:
        s = urldefrag(s)[0]
        if is_allowed(s) and s not in seen:
            seen.add(s)
            queue.append((s, 0))

    new_pages, dropped, visited = {}, [], 0
    stats = {"indexed": 0, "unchanged": 0, "skipped_irrelevant": 0, "robots_blocked": 0, "failed": 0}

    while queue and visited < args.max_pages:
        url, depth = queue.popleft()
        if not robots_ok(url):
            stats["robots_blocked"] += 1
            print(f"[robots 禁止] {url}")
            continue
        if args.dry_run:
            print(f"[dry-run] depth={depth} {url}")
            visited += 1
            continue

        status, raw = fetch(url, args.delay)
        visited += 1
        if status in (404, 410):
            if url in old_pages:
                dropped.append(url)
            print(f"[{status}] {url}（從索引移除）")
            continue
        if status != 200:
            stats["failed"] += 1
            print(f"[失敗 {status}] {url} {raw if status == 0 else ''}")
            continue

        clean = clean_main_html(raw)
        lines = html_to_lines(clean)
        text = "\n".join(lines)
        hits = len(re.findall(r"流感|疫苗", text))

        if hits >= PAGE_MIN_HITS:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            old = old_pages.get(url)
            if old and old.get("hash") == digest and old.get("title"):
                old["fetched_date"] = today  # 今天確認過內容沒變
                new_pages[url] = old
                stats["unchanged"] += 1
                print(f"[未變動] {url}")
            else:
                chunks = chunk_lines(lines)
                new_pages[url] = {
                    "url": url,
                    "title": extract_title(raw) or (lines[0][:40] if lines else ""),
                    "updated": extract_updated(raw),
                    "hash": digest,
                    "fetched_date": today,
                    "chunks": chunks,
                }
                stats["indexed"] += 1
                print(f"[收錄] {len(chunks):>2} 段  {new_pages[url]['title'][:30]}  {url}")
        else:
            stats["skipped_irrelevant"] += 1
            print(f"[略過：內容與流感疫苗無關] {url}")

        # 跟進連結
        if depth < args.max_depth:
            for link, anchor in extract_links(clean, url):
                if link in seen or SKIP_EXT.search(link) or not is_allowed(link):
                    continue
                if LINK_KEYWORDS.search(anchor) or LINK_KEYWORDS.search(urlparse(link).path):
                    seen.add(link)
                    queue.append((link, depth + 1))

    if args.dry_run:
        print(f"\n[dry-run] 預計抓取 {visited} 頁（尚有 {len(queue)} 頁在佇列中）")
        return

    # 沒走到、也沒有明確失效的舊頁面：保留
    kept = 0
    for url, p in old_pages.items():
        if url not in new_pages and url not in dropped:
            new_pages[url] = p
            kept += 1

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out = {
        "generated_at": now_taipei().strftime("%Y-%m-%d %H:%M"),
        "pages": sorted(new_pages.values(), key=lambda p: p["url"]),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")

    total_chunks = sum(len(p["chunks"]) for p in out["pages"])
    print(
        f"\n[{today}] 抓取 {visited} 頁｜新收錄/更新 {stats['indexed']}｜未變動 {stats['unchanged']}｜"
        f"無關略過 {stats['skipped_irrelevant']}｜robots 禁止 {stats['robots_blocked']}｜失敗 {stats['failed']}｜"
        f"移除 {len(dropped)}｜沿用舊資料 {kept}\n索引共 {len(out['pages'])} 頁、{total_chunks} 段 → {args.out}"
    )


if __name__ == "__main__":
    main()
