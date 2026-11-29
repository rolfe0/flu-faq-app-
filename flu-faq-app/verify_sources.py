"""
每日來源核對腳本（只使用 Python 標準函式庫，不需額外安裝套件）

規則：
1. 每個來源網址只抓一次，檢查是否能連線（HTTP 200）。
2. 每筆資料都會更新：link_status、link_checked_date（連結檢查結果與日期）。
3. 只有「設定了 verify_phrases、網頁是 HTML、且所有關鍵句都在網頁中找得到」時，
   才會把 checked_date（內容核對日期）更新為今天。
4. 其他情況不動 checked_date，並在 verify_status 標示原因，讓人工複核。

用法：python scripts/verify_sources.py [題庫路徑]
"""
import html
import json
import re
import sys
import urllib.request
from urllib.parse import urlparse
from datetime import datetime, timedelta, timezone

TAIPEI_TZ = timezone(timedelta(hours=8))
DEFAULT_PATH = "data/flu_faq.json"
# 只接受政府衛生機構網域（可自行增減）
ALLOWED_DOMAINS = ("cdc.gov.tw", "mohw.gov.tw", "fda.gov.tw", "hpa.gov.tw")


def is_authoritative(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


HEADERS = {"User-Agent": "Mozilla/5.0 (flu-faq-verifier; +https://github.com)"}


def fetch(url: str):
    """回傳 (ok, content_type, text_or_error)。"""
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=25) as resp:
            ctype = resp.headers.get("Content-Type", "").lower()
            raw = resp.read()
            if resp.status != 200:
                return False, ctype, f"HTTP {resp.status}"
            if "pdf" in ctype or url.lower().endswith(".pdf"):
                return True, "pdf", ""
            return True, "html", raw.decode("utf-8", errors="ignore")
    except Exception as e:  # 連線失敗、逾時、404 等
        return False, "", f"{type(e).__name__}: {e}"


def normalize(text: str) -> str:
    """去掉 script/style、HTML 標籤與實體、所有空白，避免關鍵句被標籤或換行切斷。"""
    text = re.sub(r"(?is)<(script|style).*?</\1>", "", text)
    text = re.sub(r"(?s)<[^>]+>", "", text)
    text = html.unescape(text)
    return re.sub(r"\s+", "", text)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    today = datetime.now(TAIPEI_TZ).date().isoformat()

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cache = {}
    passed = failed = skipped = 0

    for item in data:
        url = item["source_url"]
        if not is_authoritative(url):
            item["link_checked_date"] = today
            item["link_status"] = "未檢查"
            item["verify_status"] = "來源網域不在權威機構白名單，需改用官方來源或人工複核"
            failed += 1
            continue
        if url not in cache:
            cache[url] = fetch(url)
        ok, kind, body = cache[url]

        item["link_checked_date"] = today
        item["link_status"] = "可連線" if ok else f"無法連線（{body}）"

        phrases = item.get("verify_phrases") or []
        if not ok:
            item["verify_status"] = "來源無法連線，需人工複核"
            failed += 1
        elif not phrases:
            item["verify_status"] = "未設定自動核對關鍵句，僅確認連結可連線"
            skipped += 1
        elif kind != "html":
            item["verify_status"] = "來源為 PDF，無法自動比對內容，需人工複核"
            skipped += 1
        else:
            page = normalize(body)
            missing = [p for p in phrases if normalize(p) not in page]
            if missing:
                item["verify_status"] = "網頁中找不到關鍵句：" + "、".join(missing) + "，需人工複核"
                failed += 1
            else:
                item["checked_date"] = today
                item["verify_status"] = "自動核對通過"
                passed += 1

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"[{today}] 共 {len(data)} 筆｜自動核對通過 {passed}｜需人工複核 {failed}｜未能自動比對 {skipped}")
    for item in data:
        print(f"- {item['question'][:24]}… → {item['verify_status']}")


if __name__ == "__main__":
    main()
