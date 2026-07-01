

# ---------- LLM provider (the reasoning brain) ----------
# "huggingface" uses the Hugging Face Inference API and needs a token in the HF_TOKEN
# environment variable. "ollama" runs a model locally with no API key. Switching this
# one line changes nothing else, because the whole codebase only calls llm.ask_raw().
# local phi4-mini — reliable, offline. Set "huggingface" for HF API.
LLM_PROVIDER = "ollama"

# HF model: any open-source instruct model on the Hub. Approved alternatives:
#   "mistralai/Mistral-7B-Instruct-v0.3", "meta-llama/Llama-3.1-8B-Instruct",
#   "microsoft/Phi-3.5-mini-instruct".
#
HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# local model, used only when LLM_PROVIDER = "ollama"
OLLAMA_MODEL = "phi4-mini"

# low temperature = factual and consistent, which suits a CEO advisor
LLM_TEMPERATURE = 0.2
LLM_NUM_CTX = 4096             # context window for the local Ollama model

# ---------- Embedding model (text -> vector) ----------
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
# bge models need this prefix on the QUERY (not on indexed passages). If you switch
# to a NON-bge model (e.g. "all-MiniLM-L6-v2"), set this to "" — the prefix only
# helps bge and would hurt others.
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ---------- Vector store (ChromaDB) ----------
CHROMA_DIR_NAME = "data/chroma"   # relative to project root
COLLECTION = "sap_intel"

# ---------- Chunking (preprocess.py) ----------
CHUNK_SIZE = 500               # chars per chunk; smaller = sharper retrieval
# chars shared between neighbours (keeps context)
CHUNK_OVERLAP = 50

# ---------- Retrieval ----------
TOP_K = 8                      # how many evidence chunks to retrieve per query

# ---------- Confidence guard #3 (confidence.py) ----------
REL_THRESHOLD = 0.50           # min similarity to count a chunk as supporting
STRONG_THRESHOLD = 0.64        # need one chunk above this, else claim REJECTED

# ---------- Agentic RAG (agentic_rag.py) ----------
GRADE_FLOOR = 0.62             # below this best-score, evidence auto-graded weak
