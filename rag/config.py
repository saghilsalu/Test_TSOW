# config.py

from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # storage
    data_dir: Path = Path(os.getenv("RAG_DATA_DIR", "./data"))
    collection: str = "transcript_chunks"

    # models
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    use_fp16: bool = os.getenv("RAG_FP16", "0") == "1"

    # local LLM used to write each TSOW field (filler.py): "lmstudio" (default) or "ollama"
    llm_provider: str = os.getenv("RAG_LLM_PROVIDER", "lmstudio")
    llm_model: str = os.getenv("RAG_LLM", "qwen2.5-coder-3b-instruct")                      # exact model id (LM Studio: see /v1/models)
    lmstudio_url: str = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_num_ctx: int = int(os.getenv("RAG_NUM_CTX", "8192"))       # Ollama only; in LM Studio set it when loading the model
    llm_num_predict: int = int(os.getenv("RAG_NUM_PREDICT", "1024"))  # caps runaway generations
    llm_thinking: bool = os.getenv("RAG_THINKING", "0") == "1"     # qwen3.5 thinks by default; off = faster

    # source priority: 1 = user prompt, 2 = questionnaire, 3 = transcript (lower number wins on conflict)
    weight_questionnaire: float = 1.0   # soft weight applied to rerank scores when trimming evidence
    weight_transcript: float = 0.8
    min_rerank_score: float = 0.02      # questionnaire rows below this are not padded in

    # chunking (tokens are estimated as words * 1.35)
    short_turn_words: int = 8        # turns shorter than this are attached to their context
    min_chunk_tokens: int = 80
    target_chunk_tokens: int = 220
    max_chunk_tokens: int = 320
    gap_seconds: int = 90            # timestamp discontinuity signal

    # retrieval (shared by the TSOW filler and the LLM-free /search endpoint)
    dense_k: int = 30
    sparse_k: int = 30               # BGE-M3 learned sparse
    bm25_k: int = 30                 # exact-token lexical (6737P, c7i.16xlarge, p95 ...)
    rrf_k: int = 60
    fused_k: int = 40

    # /search (retriever.py, debugging only)
    questionnaire_k: int = 4         # questionnaire rows kept per query
    rerank_k: int = 6                # transcript chunks kept per query
    neighbor_window: int = 1         # turns added before/after each hit

    # reranker speed
    rerank_backend: str = os.getenv("RAG_RERANK_BACKEND", "torch")      # torch | flag (old FlagEmbedding path)
    rerank_int8: bool = os.getenv("RAG_RERANK_INT8", "1") == "1"        # dynamic int8 quantization of Linear layers (CPU)
    torch_threads: int = int(os.getenv("RAG_TORCH_THREADS", "0"))       # 0 = torch default

    # TSOW field filling (filler.py): one search + one LLM call per field
    field_rerank_pool: int = int(os.getenv("RAG_FIELD_RERANK_POOL", "8"))  # fused candidates per source sent to the reranker
    field_max_words: int = int(os.getenv("RAG_FIELD_MAX_WORDS", "60"))     # answer length cap (cells in the PDF are small)
    field_transcript_k: int = int(os.getenv("RAG_FIELD_TRANSCRIPT_K", "5"))     # transcript chunks kept per field
    field_questionnaire_k: int = int(os.getenv("RAG_FIELD_QUESTIONNAIRE_K", "3"))
    field_max_turns: int = int(os.getenv("RAG_FIELD_MAX_TURNS", "14"))          # evidence turns sent to the LLM
    field_max_rows: int = int(os.getenv("RAG_FIELD_MAX_ROWS", "6"))             # evidence questionnaire rows sent to the LLM
    field_neighbor_window: int = int(os.getenv("RAG_FIELD_NEIGHBOR_WINDOW", "0"))


SOURCE_PRIORITY = {"user_prompt": 1, "questionnaire": 2, "transcript": 3}

SETTINGS = Settings()
