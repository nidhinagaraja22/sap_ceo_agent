"""
Embeds the chunks into ChromaDB, which is the knowledge base.

The model is BAAI/bge-base-en-v1.5, an open-source model that does well on English business
text. ChromaDB is written to data/chroma/, so the store survives restarts and is ready for a
demo.

Run with:  python src/embed.py
"""

from config.settings import EMBED_MODEL as MODEL_NAME, COLLECTION, CHROMA_DIR_NAME
from pathlib import Path
import sys
import json
import os
# Force transformers to use PyTorch only. This machine's Anaconda TensorFlow is
# broken and segfaults on import (tensorflow/.../self_check.py) when sentence-
# transformers lazily touches it. MUST be set before any transformers import.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


sys.path.append(str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "processed" / "chunks.json"
CHROMA_DIR = ROOT / CHROMA_DIR_NAME


def get_embedder():
    """Shared loader so retriever/confidence modules use the SAME model."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def get_collection():
    """Shared ChromaDB handle. Other modules import this."""
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def main():
    if not CHUNKS.exists():
        print(f"ERROR no chunks at {CHUNKS} — run preprocess.py first")
        return

    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    print(f"loaded {len(chunks)} chunks")

    model = get_embedder()

    # wipe + rebuild for a clean deterministic state
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.get_or_create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"}
    )

    texts = [c["text"] for c in chunks]
    ids = [c["chunk_id"] for c in chunks]
    metas = [{
        "doc_id": c["doc_id"],
        "source_type": c["source_type"],
        "title": c["title"],
        "url": c["url"],
        "published": c["published"],
    } for c in chunks]

    # bge wants query prefix at SEARCH time, NOT at index time -> embed raw passages here
    print(f"embedding with {MODEL_NAME} ...")
    embs = model.encode(texts, batch_size=32, show_progress_bar=True,
                        normalize_embeddings=True).tolist()

    # add in batches (chroma caps batch size)
    B = 500
    for i in range(0, len(ids), B):
        col.add(
            ids=ids[i:i+B],
            documents=texts[i:i+B],
            metadatas=metas[i:i+B],
            embeddings=embs[i:i+B],
        )
    print(f"\nindexed {col.count()} chunks into ChromaDB -> {CHROMA_DIR}")


if __name__ == "__main__":
    main()
