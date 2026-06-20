"""
Central configuration for the QnA layer.
All tunable parameters are read from environment variables so that
nothing is hardcoded and the system generalises to unseen packages.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the repo root (two levels up from src/)
_repo_root = Path(__file__).parent.parent
load_dotenv(_repo_root / ".env", override=False)

# ── Gemini / Google ──────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "768"))

# ── Retrieval ────────────────────────────────────────────────────────────────
# Minimum cosine/IP similarity to consider a chunk relevant.
# Below this → "Not in file" without calling the LLM.
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.30"))

# Number of chunks to retrieve for lookup/comparison/plot_reading paths.
TOP_K: int = int(os.getenv("TOP_K", "5"))

# FAISS metric: "IP" (inner product / cosine on unit vecs) or "L2"
FAISS_METRIC: str = os.getenv("FAISS_METRIC", "IP")

# ── Aggregator ───────────────────────────────────────────────────────────────
# Minimum extraction confidence to trust an aggregated number.
AGG_MIN_CONFIDENCE: float = float(os.getenv("AGG_MIN_CONFIDENCE", "0.4"))

# ── Verifier ─────────────────────────────────────────────────────────────────
CONFIDENCE_BOOST_DETERMINISTIC: float = 0.20   # aggregation path
CONFIDENCE_PENALTY_HALLUCINATED_CITATION: float = -0.30
CONFIDENCE_PENALTY_UNKNOWN_DOC_TYPE: float = -0.10
