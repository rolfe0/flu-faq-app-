import streamlit as st
import json
import os
import io
import re
import time
import html as html_lib
import urllib.request
from urllib.parse import urlparse, urljoin
from datetime import date, datetime, timedelta, timezone
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from dotenv import load_dotenv
from docx import Document

# 關閉 jieba 啟動時的繁瑣訊息
jieba.setLogLevel(20)

# 讀取環境變數
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

# 初始化 Gemini API
has_api_key = bool(API_KEY)
client = genai.Client(api_key=API_KEY) if has_api_key else None

# ---------------------------------------------------------------------------
# 日期工具：統一用台北時間（UTC+8），不依賴伺服器所在時區，也不需額外安裝 tzdata
# ---------------------------------------------------------------------------
TAIPEI_TZ = timezone(timedelta(hours=8))
STALE_DAYS = 90  # 資料核對日期超過幾天，就提醒使用者回官方網站確認


def now_taipei() -> datetime:
    return datetime.now(TAIPEI_TZ)


def parse_date(value):
    """把 'YYYY-MM-DD' 轉成 date；格式錯誤或空值回傳 None。"""
    if not value:
        return None
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        return None


def format_checked_date(value) -> str:
    """
    回傳給使用者看的「資料核對日期」文字。
    每次顯示時才用「今天」計算天數，所以不會因為快取而過期；
    缺漏、格式錯誤、未來日期、過舊資料都會明確標示。
    """
    d = parse_date(value)
    if d is None:
        return "未標示或格式錯誤（請以官方網站為準）"

    age = (now_taipei().date() - d).days
    if age < 0:
        return f"{d:%Y-%m-%d}（日期晚於今天，請檢查題庫資料）"
    if age == 0:
        text = f"{d:%Y-%m-%d}（今天）"
    else:
        text = f"{d:%Y-%m-%d}（{age} 天前）"
    if age > STALE_DAYS:
        text += f"⚠️ 已超過 {STALE_DAYS} 天，建議至官方連結確認是否有更新"
    return text


# 口語／同義詞擴充：讓「費用」也能對到題庫裡的「公費、自費」等說法
SYNONYMS = {
    "費用": "自費 公費 收費 價格 多少錢 免費 掛號費 接種處置費",
    "價格": "費用 自費 公費 收費 多少錢",
    "多少錢": "費用 自費 公費 收費 價格",
    "收費": "費用 自費 公費 價格",
    "免費": "公費 費用 自費",
    "症狀": "發燒 咳嗽 喉嚨痛 全身痠痛 頭痛 疲倦 類流感",
    "副作用": "不良反應 接種後 反應 紅腫 發燒",
    "打針": "接種 疫苗",
    "誰可以打": "對象 資格 接種對象 公費對象 符合 接種資格",
    "誰能打": "對象 資格 接種對象 符合",
    "施打": "接種",
    "可以打": "接種 對象 資格",
    "預約": "接種 院所 預約",
}


def expand_query(q: str) -> str:
    extra = [v for k, v in SYNONYMS.items() if k in q]
    return q + " " + " ".join(extra) if extra else q


# 1. R（Retrieval 檢索模組）：jieba 斷詞 + TF-IDF + 餘弦相似度
class FluRAGRetriever:
    def __init__(self, faq_list: list):
        self.faq_list = faq_list
        self.vectorizer = TfidfVectorizer()
        self.doc_vectors = None
        if self.faq_list:
            self._prepare()

    def _prepare(self):
        # 問題 + 關鍵字 + 原文，一起建立索引；關鍵字可補足口語說法（如「打針」）
        corpus = [
            f"{item['question']} {' '.join(item.get('keywords', []))} {item['source_text']}"
            for item in self.faq_list
        ]
        docs_cut = [" ".join(jieba.cut(doc)) for doc in corpus]
        self.doc_vectors = self.vectorizer.fit_transform(docs_cut)

    def retrieve(self, user_query: str, top_k: int = 2, threshold: float = 0.05):
        if not self.faq_list or self.doc_vectors is None:
            return []

        query_cut = " ".join(jieba.cut(expand_query(user_query)))
        query_vec = self.vectorizer.transform([query_cut])
        similarities = cosine_similarity(query_vec, self.doc_vectors)[0]

        ranked = sorted(enumerate(similarities), key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in ranked[:top_k]:
            if score >= threshold:
                item_with_score = dict(self.faq_list[idx])
                item_with_score["similarity_score"] = round(float(score), 3)
                results.append(item_with_score)
        return results



# ---------------------------------------------------------------------------
# 1-2. 即時網路檢索：先抓官方網頁，失敗才退回本機題庫
# ---------------------------------------------------------------------------
CDC_HOME = "https://www.cdc.gov.tw/"
ALLOWED_DOMAINS = ("cdc.gov.tw", "mohw.gov.tw", "fda.gov.tw", "hpa.gov.tw")
FETCH_TTL = 1800  # 同一網址 30 分鐘內不重抓
_page_cache = {}
HEADERS = {"User-Agent": "Mozilla/5.0 (flu-rag-live-fetch)"}


def is_authoritative(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def fetch_page(url: str):
    """回傳 (ok, html或錯誤訊息)。只處理官方網域的 HTML；失敗不快取。"""
    if not is_authoritative(url) or url.lower().endswith(".pdf"):
        return False, "非官方網域或 PDF，略過"
    hit = _page_cache.get(url)
    if hit and time.time() - hit[0] < FETCH_TTL:
        return True, hit[1]
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            ctype = resp.headers.get("Content-Type", "").lower()
            if "html" not in ctype:
                return False, f"非 HTML（{ctype}）"
            body = resp.read(2_000_000).decode("utf-8", errors="ignore")
        _page_cache[url] = (time.time(), body)
        return True, body
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def html_to_chunks(body: str, max_len: int = 400):
    """把網頁轉成純文字，再合併成約 250 字的段落供檢索。"""
    body = body.split('id="footer"')[0]  # 疾管署頁面底部的整排導覽選單，不是內文
    body = re.sub(r"(?is)<(script|style|noscript|header|footer|nav)\b.*?</\1>", "", body)
    body = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6]|section)>", "\n", body)
    body = re.sub(r"(?s)<[^>]+>", "", body)
    lines = [re.sub(r"\s+", " ", html_lib.unescape(l)).strip() for l in body.split("\n")]
    lines = [l for l in lines if len(l) >= 12]
    chunks, buf = [], ""
    for l in lines:
        if len(buf) + len(l) > max_len and buf:
            chunks.append(buf)
            buf = ""
        buf += (" " if buf else "") + l
    if buf:
        chunks.append(buf)
    return chunks


def extract_home_news(body: str):
    """從疾管署首頁抓最新新聞標題與連結。"""
    items = re.findall(r'<a[^>]+href="(/Bulletin/Detail/[^"]+)"[^>]*title="([^"]+)"', body)
    seen, out = set(), []
    for href, title in items:
        title = html_lib.unescape(title).strip()
        if title and title not in seen:
            seen.add(title)
            out.append((urljoin(CDC_HOME, href), title))
    return out


def _best_chunk_for_seed(seed: dict, chunks: list):
    """在官方頁面的段落中，找出最接近該題庫條目的那一段（連同下一段，避免清單被切斷）。"""
    if not chunks:
        return None, 0.0
    ref = f"{seed['question']} {seed['source_text']}"
    vec = TfidfVectorizer()
    mat = vec.fit_transform([" ".join(jieba.cut(c)) for c in chunks] + [" ".join(jieba.cut(ref))])
    sims = cosine_similarity(mat[-1], mat[:-1])[0]
    i = int(sims.argmax())
    text = chunks[i] + (" " + chunks[i + 1] if i + 1 < len(chunks) else "")
    return text, float(sims[i])


def live_retrieve(user_query: str, retriever, top_k: int = 5, threshold: float = 0.05):
    """
    回傳 (docs, status_message)。
    ① 題庫最相關的條目 → 到它所指的官方頁面找「對應的即時段落」（優先）
    ② 其餘頁面段落依使用者問題排名補足
    ③ 問題與最新動態有關時，才加入首頁新聞
    """
    today = now_taipei().date().isoformat()
    passages, errors = [], []
    aligned = []
    page_chunks = {}
    debug = {"fetched": [], "aligned": [], "top_candidates": []}
    st.session_state["live_debug"] = debug

    seeds = retriever.retrieve(user_query, top_k=5, threshold=0.0)
    for rank, seed in enumerate(seeds):
        url = seed["source_url"]
        if url not in page_chunks:
            ok, body = fetch_page(url)
            if not ok:
                errors.append(f"{url} → {body}")
                debug["fetched"].append({"url": url, "ok": False, "detail": body})
                page_chunks[url] = None
                continue
            chunks = html_to_chunks(body)
            page_chunks[url] = chunks
            debug["fetched"].append({"url": url, "ok": True, "段落數": len(chunks)})
            for chunk in chunks:
                passages.append({
                    "question": seed["question"],
                    "source_title": seed["source_title"],
                    "source_org": seed.get("source_org", "未標示"),
                    "source_type": seed.get("source_type", "官方網頁"),
                    "source_url": url,
                    "source_text": chunk,
                })
        chunks = page_chunks.get(url)
        # 題庫前兩名且分數達標：找該頁面中對應的即時段落
        if rank < 2 and chunks and seed["similarity_score"] >= threshold:
            text, sim = _best_chunk_for_seed(seed, chunks)
            debug["aligned"].append({"題庫主題": seed["question"], "頁面對應相似度": round(sim, 3)})
            if text and sim >= 0.1:
                aligned.append({
                    "question": seed["question"],
                    "source_title": seed["source_title"],
                    "source_org": seed.get("source_org", "未標示"),
                    "source_type": seed.get("source_type", "官方網頁"),
                    "source_url": url,
                    "source_text": text,
                    "similarity_score": seed["similarity_score"],
                    "checked_date": today,
                    "data_origin": "即時網路（對應題庫主題）",
                })

    # 首頁最新消息：只在問題與「最新動態」有關時才加入
    wants_news = bool(re.search(r"最新|公告|新聞|疫情|藥劑|截止|目前|今年|本週|這週", user_query))
    ok, body = fetch_page(CDC_HOME) if wants_news else (False, "")
    if wants_news and ok:
        for url, title in extract_home_news(body):
            passages.append({
                "question": "疾管署最新消息",
                "source_title": "疾管署首頁最新消息",
                "source_org": "衛生福利部疾病管制署",
                "source_type": "新聞稿／公告",
                "source_url": url,
                "source_text": title,
            })
    elif wants_news:
        errors.append(f"{CDC_HOME} → {body}")

    if not passages and not aligned:
        return [], "無法連上官方網站：" + "；".join(errors[:2])

    docs = list(aligned)
    if passages:
        corpus = [" ".join(jieba.cut(p["source_text"])) for p in passages]
        vec = TfidfVectorizer()
        mat = vec.fit_transform(corpus)
        q = vec.transform([" ".join(jieba.cut(expand_query(user_query)))])
        sims = cosine_similarity(q, mat)[0]
        sims = [x * 0.5 if passages[i]["source_title"] == "疾管署首頁最新消息" else x
                for i, x in enumerate(sims)]
        ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
        debug["top_candidates"] = [
            {"分數": round(float(sc), 3), "網址": passages[i]["source_url"],
             "內容前60字": passages[i]["source_text"][:60]}
            for i, sc in ranked[:8]
        ]
        seen = {d["source_text"][:40] for d in docs}
        for idx, score in ranked:
            if len(docs) >= top_k:
                break
            if score >= threshold and passages[idx]["source_text"][:40] not in seen:
                d = dict(passages[idx])
                d["similarity_score"] = round(float(score), 3)
                d["checked_date"] = today
                d["data_origin"] = "即時網路"
                docs.append(d)
    if not docs:
        return [], "已連上官網，但沒有找到與問題相關的段落"
    return docs, "ok"


def smart_retrieve(user_query: str, retriever, use_live: bool, crawled=None):
    """爬蟲索引 → 即時抓取官方頁面 → 本機題庫。回傳 (docs, mode, message)。"""
    if crawled is not None:
        docs = crawled.retrieve(user_query, top_k=5)
        if docs:
            st.session_state["live_debug"] = {
                "索引建立時間": crawled.generated_at,
                "索引規模": f"{crawled.page_count} 頁、{len(crawled.records)} 段",
                "命中": [{"分數": d["similarity_score"], "標題": d["source_title"][:30],
                         "網址": d["source_url"]} for d in docs],
            }
            return docs, "index", crawled.generated_at
    if use_live:
        try:
            docs, msg = live_retrieve(user_query, retriever)
        except Exception as e:
            docs, msg = [], f"即時檢索發生錯誤：{e}"
        if docs:
            has_content = any(d["source_title"] != "疾管署首頁最新消息" for d in docs)
            if not has_content:
                extra = retriever.retrieve(user_query, top_k=1, threshold=0.05)
                for d in extra:
                    d["data_origin"] = "本機題庫（補充：即時頁面無相關內文）"
                docs = docs + extra
            return docs, "live", msg
        local = retriever.retrieve(user_query, top_k=2, threshold=0.05)
        for d in local:
            d["data_origin"] = "本機題庫（離線備援）"
        return local, "local", msg
    local = retriever.retrieve(user_query, top_k=2, threshold=0.05)
    for d in local:
        d["data_origin"] = "本機題庫"
    return local, "local", "已關閉即時檢索"


# ---------------------------------------------------------------------------
# 爬蟲索引檢索：讀取 crawler.py 事先爬好的 data/crawled_index.json
# ---------------------------------------------------------------------------
def org_from_url(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if host.endswith("cdc.gov.tw"):
        return "衛生福利部疾病管制署"
    if host.endswith("mohw.gov.tw"):
        return "衛生福利部"
    if host.endswith("fda.gov.tw"):
        return "衛生福利部食品藥物管理署"
    if host.endswith("hpa.gov.tw"):
        return "衛生福利部國民健康署"
    return host or "未標示"


class CrawledRetriever:
    def __init__(self, index: dict):
        self.generated_at = index.get("generated_at", "未知")
        self.records = []
        for p in index.get("pages", []):
            for c in p.get("chunks", []):
                self.records.append({
                    "title": p.get("title", ""), "url": p["url"],
                    "updated": p.get("updated", ""), "checked": p.get("fetched_date", ""),
                    "text": c,
                })
        self.page_count = len(index.get("pages", []))
        self.vectorizer = TfidfVectorizer()
        self.mat = None
        if self.records:
            corpus = [" ".join(jieba.cut(f"{r['title']} {r['text']}")) for r in self.records]
            self.mat = self.vectorizer.fit_transform(corpus)

    def retrieve(self, user_query: str, top_k: int = 5, threshold: float = 0.08, per_page: int = 2):
        if self.mat is None:
            return []
        q = self.vectorizer.transform([" ".join(jieba.cut(expand_query(user_query)))])
        sims = cosine_similarity(q, self.mat)[0]
        ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
        results, per_url = [], {}
        for idx, score in ranked:
            if len(results) >= top_k or score < threshold:
                break
            r = self.records[idx]
            if per_url.get(r["url"], 0) >= per_page:
                continue
            per_url[r["url"]] = per_url.get(r["url"], 0) + 1
            origin = "爬蟲索引" + (f"（頁面更新日 {r['updated']}）" if r["updated"] else "")
            results.append({
                "question": r["title"] or "（無標題）",
                "source_title": r["title"] or r["url"],
                "source_org": org_from_url(r["url"]),
                "source_type": "官方網頁（爬蟲索引）",
                "source_url": r["url"],
                "source_text": r["text"],
                "similarity_score": round(float(score), 3),
                "checked_date": r["checked"],
                "data_origin": origin,
            })
        return results


@st.cache_resource
def init_crawled_index():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()
    for path in [
        os.path.join(cwd, "data", "crawled_index.json"),
        os.path.join(base_dir, "data", "crawled_index.json"),
        os.path.join(cwd, "crawled_index.json"),
        os.path.join(base_dir, "crawled_index.json"),
    ]:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    r = CrawledRetriever(json.load(f))
                r.data_path = path
                return r if r.records else None
            except Exception:
                return None
    return None


@st.cache_resource
def init_rag_system():
    # 同時支援 data/flu_faq.json 與與 app.py 同層的 flu_faq.json
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()
    # 原本的相對路徑（以執行目錄為準）放第一個，確保與舊版行為一致
    candidates = [
        os.path.join(cwd, "data", "flu_faq.json"),
        os.path.join(base_dir, "data", "flu_faq.json"),
        os.path.join(cwd, "flu_faq.json"),
        os.path.join(base_dir, "flu_faq.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            r = FluRAGRetriever(data)
            r.data_path = path
            return data, r

    st.error(
        "找不到衛教資料檔 (data/flu_faq.json)，請確認檔案結構。\n\n"
        "已嘗試的路徑：\n" + "\n".join(f"- `{p}`" for p in candidates)
    )
    return [], None


# 2. G（Generation 生成模組）：結合檢索文獻與安全規範
def generate_rag_answer(user_question: str, retrieved_docs: list):
    context_blocks = []
    for i, doc in enumerate(retrieved_docs, start=1):
        context_blocks.append(
            f"[參考資料 {i}]（標題：{doc['source_title']}；來源：{doc.get('source_org', '未標示')}）\n"
            f"{doc['source_text']}"
        )
    combined_context = "\n\n".join(context_blocks)

    prompt = f"""你是一般醫療衛教文字整理助手。請「嚴格只依據」下方檢索到的「參考資料」回答「使用者問題」。
要求：
1. 請用繁體中文，以條列式、簡短且一般民眾容易理解的白話文撰寫。
2. 嚴禁補充參考資料中沒有的醫療資訊，嚴禁進行疾病診斷、開藥或提供個人化治療建議。
3. 如果參考資料的內容不足以回答使用者的問題，請明確回答：「目前衛教資料庫的資料不足以完整回答此問題，建議您查看下方官方來源或諮詢專業醫療人員。」

使用者問題：{user_question}

檢索到的參考資料：
{combined_context}"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        return response.text or "API_ERROR: 模型未回傳文字"
    except Exception as e:
        return f"API_ERROR: {str(e)}"


# 3. Word 衛教報告匯出模組
def create_word_report(question: str, answer: str, retrieved_docs: list) -> bytes:
    doc = Document()
    doc.add_heading("流感預防 RAG 智慧衛教諮詢報告", level=0)

    # 報告產生時間（台北時間）
    doc.add_paragraph(f"報告產生時間：{now_taipei():%Y-%m-%d %H:%M}（台北時間）")

    doc.add_paragraph(
        "⚠️ 免責聲明：本報告內容由 AI 依據題庫所列之公開衛教資料整理，"
        "僅供一般衛生教育參考，不能取代專業醫師診斷或個人化醫療建議。"
        "各筆資料的來源單位與核對日期列於第三節，請以官方網站最新公告為準。"
    )

    doc.add_heading("一、 使用者諮詢問題", level=1)
    doc.add_paragraph(question)

    doc.add_heading("二、 AI 衛教整理回答", level=1)
    doc.add_paragraph(answer)

    doc.add_heading("三、 RAG 檢索參考文獻與來源追溯", level=1)
    for i, item in enumerate(retrieved_docs, start=1):
        doc.add_paragraph(
            f"文獻 {i}：{item['source_title']}（檢索相似度：{item['similarity_score']}）",
            style="List Bullet"
        )
        doc.add_paragraph(
            f"來源單位：{item.get('source_org', '未標示')}"
            f"（{item.get('source_type', '未分類')}）"
        )
        doc.add_paragraph(f"資料來源類型：{item.get('data_origin', '本機題庫')}")
        doc.add_paragraph(f"連結：{item['source_url']}")
        doc.add_paragraph(f"內容核對日期：{format_checked_date(item.get('checked_date'))}")
        if item.get("link_checked_date"):
            doc.add_paragraph(
                f"自動檢查：{item.get('link_status', '未檢查')}，"
                f"{format_checked_date(item.get('link_checked_date'))}；"
                f"{item.get('verify_status', '')}"
            )

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


# 4. 網站前端介面
st.set_page_config(
    page_title="流感預防 RAG 智慧衛教系統",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ 流感預防 RAG 智慧衛教系統")
st.caption("結合 TF-IDF 語意檢索（Retrieval）與大語言模型生成（Generation）之衛教輔助原型")

st.warning(
    "⚠️ **重要提醒**：本系統只提供一般衛教資訊，不能取代醫療人員判斷。"
    "本系統不提供疾病診斷、個人化治療或用藥建議。"
)

faq_data, retriever = init_rag_system()
crawled_index = init_crawled_index()
use_index = st.sidebar.toggle(
    "🕷️ 使用爬蟲索引", value=crawled_index is not None, disabled=crawled_index is None,
    help="開啟：先查 crawler.py 事先爬好的官方頁面索引；查不到才即時抓取／用題庫。"
         + ("" if crawled_index else "（尚未找到 data/crawled_index.json）"),
)
use_live = st.sidebar.toggle("🌐 優先使用即時網路資料", value=True,
                             help="開啟：先從官方網站抓；失敗才用本機題庫")

if faq_data and retriever:
    # 題庫概況：筆數與「最新／最舊」核對日期（以今天重新計算）
    valid_dates = [d for d in (parse_date(x.get("checked_date")) for x in faq_data) if d]
    if valid_dates:
        if crawled_index is not None:
            st.caption(f"🕷️ 爬蟲索引：{crawled_index.page_count} 頁、{len(crawled_index.records)} 段｜建立於 {crawled_index.generated_at}")
        st.caption(f"📂 題庫檔案：{getattr(retriever, 'data_path', '未知')}")
        st.caption(
            f"📖 目前今天日期：{now_taipei():%Y-%m-%d}｜題庫共 {len(faq_data)} 筆｜"
            f"資料核對日期範圍：{min(valid_dates):%Y-%m-%d} ～ {max(valid_dates):%Y-%m-%d}"
        )
    else:
        st.caption(f"📖 題庫共 {len(faq_data)} 筆（題庫未標示有效的核對日期）")

    with st.expander("💡 不知道怎麼問？點此查看範例提問"):
        st.markdown(
            "- 平常生活中要怎麼預防流感？\n"
            "- 哪些人可以打公費流感疫苗？\n"
            "- 流感跟一般感冒有什麼不一樣？\n"
            "- 出現哪些危險徵兆要趕快去大醫院？\n"
            "- 打完流感疫苗有哪些副作用？\n"
            "- 打完疫苗發燒了怎麼辦？\n"
            "- 流感疫苗每年都要打嗎？\n"
            "- 去打公費疫苗要帶什麼？\n"
            "- 流感疫苗可以預防新冠嗎？"
        )

    user_query = st.text_input(
        "請輸入您想了解的流感衛教問題：",
        placeholder="例如：平常可以如何預防流感？或接種疫苗要注意什麼？"
    )

    if st.button("🔍 檢索並產生回答", type="primary"):
        if not user_query.strip():
            st.warning("請先輸入您的問題再點擊按鈕。")
        else:
            with st.spinner("正在連線官方網站檢索最新資料..."):
                retrieved_docs, mode, live_msg = smart_retrieve(
                    user_query, retriever, use_live, crawled_index if use_index else None)
            if mode == "index":
                st.success(f"🕷️ 已使用爬蟲索引（建立於 {live_msg}）")
            elif mode == "live":
                st.success("🌐 已使用即時網路資料（來自官方網站）")
            elif use_live:
                st.warning(f"📴 無法取得即時資料，已改用本機題庫。原因：{live_msg}")
            with st.expander("🔧 檢索診斷（抓了哪些網頁、哪些段落分數最高）"):
                st.write(f"題庫檔案路徑：`{getattr(retriever, 'data_path', '未知')}`｜共 {len(faq_data)} 筆")
                st.write(f"檢索模式：{mode}｜訊息：{live_msg}")
                st.write(f"擴充後的查詢：{expand_query(user_query)}")
                st.json(st.session_state.get("live_debug", {}))

            if not retrieved_docs:
                st.error(
                    "🔍 **檢索結果**：目前衛教資料庫中找不到與您問題高度相關的流感資料。\n\n"
                    "請嘗試輸入與「流感預防、疫苗接種、症狀照護」相關的關鍵字，或撥打免付費防疫專線 **1922** 洽詢。"
                )
            else:
                with st.spinner("AI 正在根據檢索到的資料整理白話回答..."):
                    if has_api_key and client:
                        answer = generate_rag_answer(user_query, retrieved_docs)

                        if answer.startswith("API_ERROR"):
                            st.error("API 呼叫失敗，已自動切換為離線示範模式。")
                            st.code(answer)
                            final_answer = retrieved_docs[0]["source_text"]
                            st.info("以下為檢索到的最相關原始資料：")
                            st.write(final_answer)
                        else:
                            final_answer = answer
                            st.success("✅ RAG 衛教回答已生成：")
                            st.write(final_answer)
                    else:
                        st.info("系統未偵測到 API 金鑰，目前為離線示範模式（僅顯示檢索結果）。")
                        final_answer = retrieved_docs[0]["source_text"]
                        st.write(f"**最相關資料**：{final_answer}")

                st.caption(f"🕒 查詢時間：{now_taipei():%Y-%m-%d %H:%M}（台北時間）")
                st.markdown("---")

                st.markdown("### 📚 RAG 檢索依據與資料來源")
                for i, doc in enumerate(retrieved_docs, start=1):
                    with st.container(border=True):
                        st.markdown(
                            f"**參考文獻 {i}：{doc['source_title']}** "
                            f"（餘弦相似度：`{doc['similarity_score']}`）"
                        )
                        st.write(f"- **資料來源類型**：{doc.get('data_origin', '本機題庫')}")
                        st.write(f"- **對應題庫主題**：{doc['question']}")
                        st.write(
                            f"- **來源單位**：{doc.get('source_org', '未標示')}"
                            f"（{doc.get('source_type', '未分類')}）"
                        )
                        st.write(f"- **連結**：[{doc['source_url']}]({doc['source_url']})")
                        st.write(f"- **內容核對日期**：{format_checked_date(doc.get('checked_date'))}")
                        if doc.get("review_note"):
                            st.warning(doc["review_note"])
                        if doc.get("link_checked_date"):
                            st.write(
                                f"- **自動檢查**：{doc.get('link_status', '未檢查')}，"
                                f"{format_checked_date(doc.get('link_checked_date'))}；"
                                f"{doc.get('verify_status', '')}"
                            )

                docx_bytes = create_word_report(user_query, final_answer, retrieved_docs)
                st.download_button(
                    label="📥 下載本次衛教諮詢報告 (.docx)",
                    data=docx_bytes,
                    file_name=f"流感預防衛教諮詢報告_{now_taipei():%Y%m%d_%H%M}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                )
