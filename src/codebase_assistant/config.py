"""Which provider serves each model stage, so OpenRouter's daily request quota goes to LLM calls.

    stage      provider        quota
    embedding  local (Qwen)    none: runs on this machine
    reranking  Jina AI         its own key: 100 requests/min, 100,000 tokens/min
    LLM calls  OpenRouter      ~1,000 requests/day (model set in llm.py)

Every value can be overridden with an environment variable of the same name (e.g. in .env).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.getenv("CACHE_DIR", ROOT / "data" / "cache"))

# Only "local" is implemented. An API embedder would need its own index (different vectors).
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "local")

RERANK_PROVIDER = os.getenv("RERANK_PROVIDER", "jina")
RERANK_MODEL = os.getenv("RERANK_MODEL", "jina-reranker-m0")

RERANK_PROVIDERS = {
    "jina": {"url": "https://api.jina.ai/v1/rerank", "key_env": "JINA_API_KEY"},
    "openrouter": {"url": "https://openrouter.ai/api/v1/rerank", "key_env": "OPENROUTER_API_KEY"},
}
