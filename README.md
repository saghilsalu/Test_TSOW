# TSOW filler (Docling + BGE-M3 + Chroma + hybrid search + reranker + local LLM)

Fills a Technical Statement of Work from a meeting transcript and a questionnaire.
No LangGraph, no question planning: for every form field the app searches `"<label>: <definition>"`,
then makes ONE LLM call that writes the value from the retrieved evidence.

    pip install -r requirements.txt
    uvicorn rag.api:app --reload      # Swagger: http://localhost:8000/docs

## Pipeline (per field)

    "<label>: <definition>"
      -> BGE-M3 dense (Chroma) + BGE-M3 sparse + BM25 -> RRF       (run separately per source)
      -> bge-reranker-v2-m3                                         (own quota per source)
      -> evidence text: [Q#] questionnaire rows, [E#] transcript turns
      -> 1 LLM call -> short value, or "Not stated in the provided documents." (-> null)

Source priority on conflicts: **1) user_prompt  2) questionnaire  3) transcript.**
Applied as a soft weight when trimming evidence and as a rule in the prompt.
Use the SAME `meeting_id` for a transcript and its questionnaire.

Code map: `filler.py` (retrieve + generate), `tsow.py` (template -> fields -> JSON), `tsow_knowledge.py`
(field definitions), `tsow_pdf.py` (fill the flat PDF), `store.py` (indexes), `ingest.py`, `chunking.py`,
`parsing.py`, `questionnaire.py`, `llm.py` (LM Studio / Ollama client), `retriever.py` (debug search only).

## Endpoints

- `POST /tsow` - the main call. Inputs: `transcript`, `questionnaire`, `tsow_template` (optional),
  `user_prompt` (optional), `meeting_id` (optional), `flatten`, `fill_pdf` (default true), `include_sources`.
  Returns JSON `{field name: answer}` (also printed in the terminal) and the filled PDF.
- `POST /tsow/template`, `GET /tsow/template` - store / show the template and which fields were recognised.
  Template priority: uploaded > previously stored > all knowledge-base fields.
- `GET /tsow/download/{meeting_id}` - filled PDF. `POST /tsow/fill` - re-fill the PDF from edited JSON (no LLM).
- `GET /tsow/schema`, `GET /tsow/schema/preview` - detected cells in the PDF template (red outlines).
- `POST /ingest/transcript`, `POST /ingest/questionnaire`, `GET /meetings`.
- `POST /search` - LLM-free retrieval, for debugging what the search returns.

Removed in this version: `POST /ask`, `POST /run`, `full_pipeline`, `cli ask`, and all LangGraph code
(understand / decompose / evaluate / validate loop).

## CLI

    python -m rag.cli ingest Transcript.pdf --questionnaire Questionnaire.pdf --meeting-id my-meeting
    python -m rag.cli ingest-questionnaire Questionnaire.pdf --meeting-id my-meeting
    python -m rag.cli search "inference latency" --meeting my-meeting -k 8 --hops 1

## LLM backend: LM Studio (default) or Ollama

    # LM Studio: load a model, Developer tab -> Start Server (http://localhost:1234)
    $env:RAG_LLM="<exact model id shown by LM Studio>"      # required

Env: RAG_LLM_PROVIDER (lmstudio|ollama), RAG_LLM, LMSTUDIO_BASE_URL, OLLAMA_BASE_URL, RAG_NUM_CTX (Ollama),
RAG_NUM_PREDICT, RAG_THINKING. In LM Studio, context length and GPU offload are set when the model is loaded.
LM Studio + Qwen3.5: if `reasoning` tokens are > 0 in the log, thinking is ON (slow). Turn it off in My Models ->
model -> Inference -> Prompt Template, first line of the Jinja template: `{%- set enable_thinking = false %}`.

## Tuning (env vars)

Per field: RAG_FIELD_TRANSCRIPT_K (5), RAG_FIELD_QUESTIONNAIRE_K (3), RAG_FIELD_MAX_TURNS (14),
RAG_FIELD_MAX_ROWS (6), RAG_FIELD_NEIGHBOR_WINDOW (0), RAG_FIELD_RERANK_POOL (8), RAG_FIELD_MAX_WORDS (60).
Reranker: RAG_RERANK_BACKEND (torch|flag), RAG_RERANK_INT8 (1), RAG_TORCH_THREADS.
Each field logs `stages(s)` (retrieve.search, retrieve.rerank, generate) and `llm` token usage;
the same data is returned under `timings`.
