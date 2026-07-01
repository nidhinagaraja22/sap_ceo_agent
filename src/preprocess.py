"""
Information processing.

The steps are: load the raw data, clean the text, drop near-empty entries, remove duplicates,
chunk the text, and save.

Two files are written to data/processed/:
  docs_clean.json   one entry per unique article, used for metadata and dashboard counts
  chunks.json       the chunked text, ready to be embedded into ChromaDB

Run with:  python src/preprocess.py
"""

import sys
import os
import re
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
# before langchain pulls transformers -> broken TF segfault
os.environ.setdefault("USE_TF", "0")

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP
from langchain_text_splitters import RecursiveCharacterTextSplitter


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "latest.json"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

MIN_CONTENT_CHARS = 80   # drop near-empty stubs


# ----------------------------------------------------------------------
def clean_text(text):
    if not text:
        return ""
    text = re.sub(r"http\S+", " ", text)          # strip raw urls
    text = re.sub(r"\[[^\]]*\]", " ", text)        # strip [edit] / [1] refs
    text = re.sub(r"\s+", " ", text)               # collapse whitespace
    text = text.replace(" ", " ")             # nbsp
    return text.strip()


def dedup(docs):
    """Remove exact id dupes AND near-dupe titles."""
    seen_id, seen_title, out = set(), set(), []
    for d in docs:
        tkey = re.sub(r"\W+", "", (d["title"] or "").lower())[:60]
        if d["id"] in seen_id:
            continue
        if tkey and tkey in seen_title:
            continue
        seen_id.add(d["id"])
        if tkey:
            seen_title.add(tkey)
        out.append(d)
    return out


def main():
    if not RAW.exists():
        print(f"ERROR no raw file at {RAW} — run src/collect.py first")
        return

    raw_docs = json.loads(RAW.read_text(encoding="utf-8"))
    print(f"loaded {len(raw_docs)} raw docs")

    # 1. clean
    for d in raw_docs:
        d["content"] = clean_text(d["content"])
        d["title"] = clean_text(d["title"])

    # 2. drop empties
    kept = [d for d in raw_docs if len(d["content"]) >= MIN_CONTENT_CHARS]
    print(
        f"dropped {len(raw_docs) - len(kept)} near-empty -> {len(kept)} left")

    # 3. dedup
    clean_docs = dedup(kept)
    print(f"after dedup -> {len(clean_docs)} unique docs")

    # 4. chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for d in clean_docs:
        for i, piece in enumerate(splitter.split_text(d["content"])):
            chunks.append({
                "chunk_id": f"{d['id']}_{i}",
                "doc_id": d["id"],
                "source_type": d["source_type"],
                "title": d["title"],
                "url": d["url"],
                "published": d["published"],
                "text": piece,
            })

    # 5. save
    (PROC / "docs_clean.json").write_text(
        json.dumps(clean_docs, indent=2, ensure_ascii=False), encoding="utf-8")
    (PROC / "chunks.json").write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    by_src = {}
    for d in clean_docs:
        by_src[d["source_type"]] = by_src.get(d["source_type"], 0) + 1

    print("\n===== PREPROCESS REPORT =====")
    for s, c in by_src.items():
        print(f"  {s:12s}: {c} docs")
    print(f"  unique docs : {len(clean_docs)}")
    print(f"  chunks      : {len(chunks)}")
    print(f"  saved -> {PROC/'docs_clean.json'}")
    print(f"  saved -> {PROC/'chunks.json'}")


if __name__ == "__main__":
    main()
