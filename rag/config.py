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

    # local LLM used by the LangGraph agent (graph.py): "lmstudio" (default) or "ollama"
    llm_provider: str = os.getenv("RAG_LLM_PROVIDER", "lmstudio")
    llm_model: str = os.getenv("RAG_LLM", "qwen2.5-coder-3b-instruct")                      # exact model id (LM Studio: see /v1/models)
    lmstudio_url: str = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_num_ctx: int = int(os.getenv("RAG_NUM_CTX", "8192"))       # Ollama only; in LM Studio set it when loading the model
    llm_num_predict: int = int(os.getenv("RAG_NUM_PREDICT", "1024"))  # caps runaway generations
    llm_thinking: bool = os.getenv("RAG_THINKING", "0") == "1"     # qwen3.5 thinks by default; off = faster, cleaner JSON
    llm_faithfulness_check: bool = os.getenv("RAG_FAITH_CHECK", "1") == "1"

    # source priority: 1 = user prompt, 2 = questionnaire, 3 = transcript (lower number wins on conflict)
    weight_questionnaire: float = 1.0   # soft weight applied to rerank scores when trimming evidence
    weight_transcript: float = 0.8
    questionnaire_k: int = 4            # questionnaire rows kept per query (own quota)
    min_rerank_score: float = 0.02      # questionnaire rows below this are not padded in
    max_evidence_rows: int = 8

    # chunking (tokens are estimated as words * 1.35)
    short_turn_words: int = 8        # turns shorter than this are attached to their context
    min_chunk_tokens: int = 80
    target_chunk_tokens: int = 220
    max_chunk_tokens: int = 320
    gap_seconds: int = 90            # timestamp discontinuity signal

    # retrieval
    dense_k: int = 30
    sparse_k: int = 30               # BGE-M3 learned sparse
    bm25_k: int = 30                 # exact-token lexical (6737P, c7i.16xlarge, p95 ...)
    rrf_k: int = 60
    fused_k: int = 40
    rerank_k: int = 6
    neighbor_window: int = 1         # turns added before/after each hit

    # reranker speed (it was ~92% of the TSOW run time on CPU)
    rerank_backend: str = os.getenv("RAG_RERANK_BACKEND", "torch")      # torch | flag (old FlagEmbedding path)
    rerank_int8: bool = os.getenv("RAG_RERANK_INT8", "1") == "1"        # dynamic int8 quantization of Linear layers (CPU)
    torch_threads: int = int(os.getenv("RAG_TORCH_THREADS", "0"))       # 0 = torch default
    field_rerank_pool: int = int(os.getenv("RAG_FIELD_RERANK_POOL", "8"))  # fused candidates per source sent to the reranker
    field_max_words: int = int(os.getenv("RAG_FIELD_MAX_WORDS", "60"))  # answer length cap (cells in the PDF are small)

    # TSOW field mode (speed). Defaults are lean; set the env var to restore the fuller pipeline.
    field_evaluate: bool = os.getenv("RAG_FIELD_EVALUATE", "0") == "1"          # sufficiency LLM call + follow-up searches
    field_faith_check: bool = os.getenv("RAG_FIELD_FAITH_CHECK", "0") == "1"    # LLM faithfulness judge (citation-id check always runs)
    field_transcript_k: int = int(os.getenv("RAG_FIELD_TRANSCRIPT_K", "5"))     # transcript chunks kept per field
    field_questionnaire_k: int = int(os.getenv("RAG_FIELD_QUESTIONNAIRE_K", "3"))
    field_max_turns: int = int(os.getenv("RAG_FIELD_MAX_TURNS", "14"))          # evidence turns sent to the LLM
    field_max_rows: int = int(os.getenv("RAG_FIELD_MAX_ROWS", "6"))
    field_neighbor_window: int = int(os.getenv("RAG_FIELD_NEIGHBOR_WINDOW", "0"))

    # agent loop bounds (sized for a 4B model)
    max_iterations: int = 3
    max_retrieval_calls: int = 8
    max_subqueries: int = 4
    max_evidence_turns: int = 24
    max_revisions: int = 1


SOURCE_PRIORITY = {"user_prompt": 1, "questionnaire": 2, "transcript": 3}

SETTINGS = Settings()
