# Transcript retrieval (Docling + BGE-M3 + Chroma + hybrid + reranker) - no LLM

    pip install -r requirements.txt
    python -m rag.cli ingest Transcript.pdf
    python -m rag.cli search "how will Intel fix the inference latency?" -k 8 --hops 1
    uvicorn rag.api:app --reload      # POST /ingest, POST /search

search = BGE-M3 dense (Chroma) + BGE-M3 sparse + BM25 -> RRF -> optional feedback hop
-> bge-reranker-v2-m3 -> neighbour-turn expansion. Settings in rag/config.py.

## LLM agent (local, Ollama + qwen3.5:4b-q4_K_M)

    ollama pull qwen3.5:4b-q4_K_M
    python -m rag.cli ask "How does Intel's proposal address Assessli's inference bottleneck?" --trace
    # POST /ask {"question": "..."}

Env: RAG_LLM, OLLAMA_BASE_URL, RAG_NUM_CTX (16384), RAG_NUM_PREDICT (1024),
RAG_THINKING=1 (enable thinking), RAG_FAITH_CHECK=0 (skip the LLM faithfulness judge).
graph.py = LangGraph loop (understand -> decompose -> retrieve -> evaluate -> generate -> validate).
`search` stays LLM-free.

## Transcript + questionnaire (two sources, one vector store)

Source priority on conflicts: **1) your prompt  2) questionnaire  3) transcript.**
Use the SAME `meeting_id` for a transcript and its questionnaire.

    python -m rag.cli ingest Transcript.pdf --questionnaire Technical_Questionnaire.pdf --meeting-id intel-assessli
    python -m rag.cli ingest-questionnaire Technical_Questionnaire.pdf --meeting-id intel-assessli
    python -m rag.cli ask "Which Python version does Assessli use?" --meeting intel-assessli --trace

Swagger (`uvicorn rag.api:app --reload`, then http://localhost:8000/docs):
`POST /run` (prompt + optional transcript + optional questionnaire, one call),
`POST /ingest/transcript`, `POST /ingest/questionnaire`, `POST /ask`, `POST /search`, `GET /meetings`.

Questionnaire: Docling table -> one chunk per row (column 1 = question, column 2 = answer).
Chroma metadata per chunk: `source` (transcript|questionnaire), `priority` (3|2), `meeting_id`, `row_index`.
Retrieval: hybrid search + rerank run separately per source (own quota), then merged with a soft
priority weight; the answer prompt applies the conflict rule and cites [Q#] rows and [E#] turns.

## LLM backend: LM Studio (default) or Ollama

    # LM Studio: download a Qwen GGUF, Developer tab -> Start Server (http://localhost:1234)
    $env:RAG_LLM="<exact model id shown by LM Studio>"      # required
    python -m rag.cli ask "..." --meeting intel-assessli --trace

Env: RAG_LLM_PROVIDER (lmstudio|ollama), RAG_LLM, LMSTUDIO_BASE_URL, RAG_NUM_PREDICT, RAG_THINKING.
In LM Studio the context length and GPU offload are set when the model is loaded (not by this app).

## TSOW form filling (POST /tsow)

    uvicorn rag.api:app --reload      # Swagger: http://localhost:8000/docs  ->  POST /tsow

Inputs: `transcript`, `questionnaire`, `tsow_template` (optional), `user_prompt` (optional),
`meeting_id` (optional), `flatten`, `full_pipeline`, `include_sources` (optional switches).
Flow: template -> Docling -> labels -> match to `rag/tsow_knowledge.py` (name + alternate names, typo tolerant)
-> per field search `"<label>: <description>"` with the same hybrid search + rerank + agent
-> JSON `{field name: direct answer}` printed in the terminal and returned.
Template priority: uploaded (then stored) > previously stored > all knowledge-base fields.
`POST /tsow/template` stores a template and shows which fields were recognised; `GET /tsow/template` shows the stored one.
Not-found fields are `null`. Source priority on conflicts: user_prompt > questionnaire > transcript.

## Speed (TSOW field mode)

Every `/tsow` field now logs `stages(s)` (retrieve.search, retrieve.rerank, evaluate, generate, validate)
and `llm` (calls, prompt/completion/reasoning tokens); the same data is returned under `timings`.
Lean defaults: no sufficiency call, no LLM judge, smaller evidence. Restore with env vars:
RAG_FIELD_EVALUATE=1, RAG_FIELD_FAITH_CHECK=1, RAG_FIELD_MAX_TURNS=24, RAG_FIELD_MAX_ROWS=8,
RAG_FIELD_TRANSCRIPT_K=6, RAG_FIELD_QUESTIONNAIRE_K=4, RAG_FIELD_NEIGHBOR_WINDOW=1.
LM Studio + Qwen3.5: if `reasoning` tokens are > 0, thinking is ON (slow). Turn it off in My Models ->
model -> Inference -> Prompt Template, first line of the Jinja template:  {%- set enable_thinking = false %}
then reload the model.

## Filled PDF (TSOW template)

`POST /tsow` (fill_pdf=true, default) also fills the flat PDF template and saves it; download with
`GET /tsow/download/{meeting_id}`. Upload the template PDF once (`POST /tsow` or `POST /tsow/template`): the PDF and its
cell geometry are stored. `GET /tsow/schema/preview` outlines the detected value cells in red to verify them.
`POST /tsow/fill` re-fills from edited JSON without re-running the LLM.
Reranker speed: torch backend + int8 (RAG_RERANK_INT8=0 to disable, RAG_RERANK_BACKEND=flag for the old path).
