"""
Collects live data from three independent sources:

  1. DuckDuckGo news, for fresh news and market coverage
  2. RSS feeds, which are structured and give a lot of volume
  3. Wikipedia, for stable background context

Each document is normalised into the same schema and everything is saved to data/raw/.

Run with:  python src/collect.py
"""

from config.sources import (
    COMPANY, DDG_QUERIES, DDG_MAX_PER_QUERY,
    RSS_FEEDS, RSS_KEYWORD_FILTER, WIKI_PAGES,
    MIN_DOCUMENTS, MIN_SOURCES,
)
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _doc_id(url, title):
    """Stable id from url+title -> used for dedup later."""
    key = (url or "") + (title or "")
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:16]


def make_doc(source_type, title, url, content, published=None):
    return {
        "id": _doc_id(url, title),
        "company": COMPANY,
        "source_type": source_type,        # "duckduckgo" | "rss" | "wikipedia"
        "title": (title or "").strip(),
        "url": url or "",
        "content": (content or "").strip(),
        "published": published or "",
        "collected_at": _now(),
    }


# ----------------------------------------------------------------------
# Source 1: DuckDuckGo
# ----------------------------------------------------------------------
def collect_ddg():
    from ddgs import DDGS

    docs = []
    print(f"[DDG] running {len(DDG_QUERIES)} queries...")
    for q in DDG_QUERIES:
        try:
            with DDGS() as ddgs:
                # news endpoint = fresher than text for a CEO agent
                hits = list(ddgs.news(q, max_results=DDG_MAX_PER_QUERY))
            for h in hits:
                docs.append(make_doc(
                    source_type="duckduckgo",
                    title=h.get("title"),
                    url=h.get("url"),
                    content=h.get("body") or h.get("excerpt") or "",
                    published=h.get("date", ""),
                ))
            print(f"  ok  '{q}' -> {len(hits)} hits")
        except Exception as e:
            print(f"  WARN '{q}' failed: {e}")
        time.sleep(1.5)   # avoid rate limit
    return docs


# ----------------------------------------------------------------------
# Source 2: RSS
# ----------------------------------------------------------------------
def collect_rss():
    import feedparser

    docs = []
    kw = [k.lower() for k in RSS_KEYWORD_FILTER]
    print(f"[RSS] parsing {len(RSS_FEEDS)} feeds...")
    for feed_url in RSS_FEEDS:
        try:
            parsed = feedparser.parse(feed_url)
            kept = 0
            for entry in parsed.entries:
                title = entry.get("title", "")
                summary = entry.get("summary", "") or entry.get(
                    "description", "")
                blob = (title + " " + summary).lower()
                # SAP-newsroom feed is all SAP -> keep all; others filter by keyword
                is_sap_feed = "news.sap.com" in feed_url or "s=SAP" in feed_url
                if is_sap_feed or any(k in blob for k in kw):
                    docs.append(make_doc(
                        source_type="rss",
                        title=title,
                        url=entry.get("link", ""),
                        content=_strip_html(summary),
                        published=entry.get("published", ""),
                    ))
                    kept += 1
            print(
                f"  ok  {feed_url} -> {kept} kept / {len(parsed.entries)} total")
        except Exception as e:
            print(f"  WARN feed failed {feed_url}: {e}")
    return docs


def _strip_html(raw):
    if not raw:
        return ""
    from bs4 import BeautifulSoup
    return BeautifulSoup(raw, "html.parser").get_text(" ", strip=True)


# ----------------------------------------------------------------------
# Source 3: Wikipedia (one-time context seed)
# ----------------------------------------------------------------------
def collect_wiki():
    # NOTE: old `wikipedia` pip lib (2014) breaks on current API -> use REST action API direct.
    import requests

    api = "https://en.wikipedia.org/w/api.php"
    headers = {"User-Agent": "SAP-CEO-Agent/1.0 (academic project)"}
    docs = []
    print(f"[WIKI] fetching {len(WIKI_PAGES)} pages...")
    for title in WIKI_PAGES:
        try:
            params = {
                "action": "query", "format": "json",
                "prop": "extracts", "explaintext": 1,
                "redirects": 1, "titles": title,
            }
            r = requests.get(api, params=params, headers=headers, timeout=20)
            r.raise_for_status()
            pages = r.json()["query"]["pages"]
            page = next(iter(pages.values()))
            content = page.get("extract", "")
            if not content:
                print(f"  WARN '{title}' -> no extract")
                continue
            url = "https://en.wikipedia.org/wiki/" + \
                page["title"].replace(" ", "_")
            docs.append(make_doc(
                source_type="wikipedia",
                title=page["title"],
                url=url,
                content=content,
                published="",
            ))
            print(f"  ok  '{title}' -> {len(content)} chars")
        except Exception as e:
            print(f"  WARN '{title}' failed: {e}")
        time.sleep(0.5)
    return docs


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    all_docs = []
    all_docs += collect_ddg()
    all_docs += collect_rss()
    all_docs += collect_wiki()

    # save per-source + combined
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RAW_DIR / f"raw_{stamp}.json"
    out.write_text(json.dumps(all_docs, indent=2,
                   ensure_ascii=False), encoding="utf-8")

    # also write/overwrite a stable "latest" pointer for the pipeline
    (RAW_DIR / "latest.json").write_text(
        json.dumps(all_docs, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    by_src = {}
    for d in all_docs:
        by_src[d["source_type"]] = by_src.get(d["source_type"], 0) + 1
    n_docs = len(all_docs)
    n_src = len(by_src)

    print("\n===== COLLECTION REPORT =====")
    for s, c in by_src.items():
        print(f"  {s:12s}: {c}")
    print(f"  TOTAL       : {n_docs}")
    print(f"  saved -> {out}")
    print(
        f"  docs  {n_docs}/{MIN_DOCUMENTS}  {'OK' if n_docs >= MIN_DOCUMENTS else 'LOW - widen queries/feeds'}")
    print(
        f"  srcs  {n_src}/{MIN_SOURCES}  {'OK' if n_src >= MIN_SOURCES else 'LOW'}")


if __name__ == "__main__":
    main()
