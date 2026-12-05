# api.py

import json
import shutil
import tempfile
import threading
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .config import SETTINGS
from .ingest import ingest_questionnaire, ingest_transcript, slug
from .store import Corpus
from .tsow_pdf import fill_template_pdf, render_schema_preview
from .tsow import TemplateStore, extract_template_labels, fill_form, match_fields, resolve_fields

app = FastAPI(title="Transcript + Questionnaire RAG",
              description="Source priority on conflicts: 1) your prompt, 2) questionnaire, 3) transcript. "
                          "Use the SAME meeting_id for a transcript and its questionnaire.")

_corpus = _agent = _retriever = None


def corpus() -> Corpus:
    global _corpus
    if _corpus is None:
        _corpus = Corpus(SETTINGS)
    return _corpus


def agent():
    global _agent
    if _agent is None:
        from .graph import TranscriptRAG
        _agent = TranscriptRAG(SETTINGS, corpus())
    return _agent


def retriever():
    global _retriever
    if _retriever is None:
        from .retriever import ChunkRetriever
        _retriever = ChunkRetriever(SETTINGS, corpus())
    return _retriever


def _save(upload: UploadFile, folder: str) -> Path:
    p = Path(folder) / Path(upload.filename or "upload.pdf").name
    with p.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return p


class Ask(BaseModel):
    question: str
    meeting_id: str | None = None


class Query(BaseModel):
    query: str
    meeting_id: str | None = None
    top_k: int = 8
    hops: int = 1
    expand: bool = True


@app.post("/ingest/transcript", summary="Upload a transcript PDF")
def ingest_transcript_ep(file: UploadFile = File(...), meeting_id: str | None = Form(None)):
    with tempfile.TemporaryDirectory() as d:
        return ingest_transcript(_save(file, d), SETTINGS, (meeting_id or "").strip() or None, corpus())


@app.post("/ingest/questionnaire", summary="Upload a questionnaire PDF (one chunk per question/answer row)")
def ingest_questionnaire_ep(file: UploadFile = File(...), meeting_id: str | None = Form(None)):
    with tempfile.TemporaryDirectory() as d:
        return ingest_questionnaire(_save(file, d), SETTINGS, (meeting_id or "").strip() or None, corpus())


@app.post("/ask", summary="Ask about already-ingested documents")
def ask(body: Ask):
    return agent().ask(body.question, body.meeting_id)


RUN_BODY = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object", "required": ["prompt"], "properties": {
        "prompt": {"type": "string", "description": "Your question/instructions (highest-priority source)"},
        "meeting_id": {"type": "string", "description": "Optional. Same id links transcript + questionnaire"},
        "transcript": {"type": "string", "format": "binary", "description": "Optional transcript PDF"},
        "questionnaire": {"type": "string", "format": "binary", "description": "Optional questionnaire PDF"},
    }}}}}}


@app.post("/run", openapi_extra=RUN_BODY,
          summary="One call: prompt + optional transcript PDF + optional questionnaire PDF")
async def run(request: Request):
    form = await request.form()
    prompt = str(form.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(422, "prompt is required")
    mid = str(form.get("meeting_id") or "").strip() or None
    uploads = {k: form.get(k) for k in ("transcript", "questionnaire")}
    uploads = {k: v for k, v in uploads.items() if v is not None and getattr(v, "filename", "")}

    with tempfile.TemporaryDirectory() as d:
        saved = {}
        for k, up in uploads.items():
            p = Path(d) / Path(up.filename).name
            p.write_bytes(await up.read())
            saved[k] = p
        if saved and not mid:
            mid = slug(next(iter(saved.values())).stem)       # both files share this id

        def work():
            ingested = []
            if "transcript" in saved:
                ingested.append(ingest_transcript(saved["transcript"], SETTINGS, mid, corpus()))
            if "questionnaire" in saved:
                ingested.append(ingest_questionnaire(saved["questionnaire"], SETTINGS, mid, corpus()))
            return ingested, agent().ask(prompt, mid)

        ingested, result = await run_in_threadpool(work)
    return {"meeting_id": mid, "ingested": ingested, **result}


@app.post("/search", summary="LLM-free retrieval (no answer generation)")
def search(q: Query):
    return retriever().search(q.query, q.meeting_id, q.top_k, q.hops, q.expand)


@app.get("/meetings", summary="What is stored (per meeting: transcript chunks / questionnaire rows)")
def meetings():
    return corpus().summary()


# =====================================================================================
# TSOW form filling:  template (Docling) -> fields -> knowledge descriptions -> vector search -> JSON
# =====================================================================================
_tsow_store = TemplateStore(SETTINGS)
_job_lock = threading.Lock()          # one TSOW job at a time (single local LLM)


def _flag(form, name: str, default: bool = False) -> bool:
    v = form.get(name)
    return default if v is None or str(v).strip() == "" else str(v).strip().lower() in ("true", "1", "yes", "on")


def _fields_view(info: dict) -> dict:
    return {"source": info["source"], "filename": info["filename"],
            "fields": [{"label": f["label"], "standard_field": f["kb"]["standard_field"]} for f in info["fields"]],
            "unmatched_labels": info["unmatched"]}


@app.post("/tsow/template", summary="Upload + store a TSOW template (check which fields Docling extracts)")
def tsow_template_upload(file: UploadFile = File(...)):
    with tempfile.TemporaryDirectory() as d:
        try:
            info = resolve_fields(_save(file, d), _tsow_store, file.filename or "")
        except ValueError as e:
            raise HTTPException(422, str(e))
    return _fields_view(info)


@app.get("/tsow/template", summary="Show the stored TSOW template and its matched fields")
def tsow_template_show():
    info = resolve_fields(None, _tsow_store)
    return _fields_view(info)


TSOW_BODY = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object", "required": [], "properties": {
        "transcript": {"type": "string", "format": "binary",
                       "description": "Transcript PDF (required unless meeting_id already has one stored)"},
        "questionnaire": {"type": "string", "format": "binary",
                          "description": "Questionnaire PDF (required unless meeting_id already has one stored)"},
        "tsow_template": {"type": "string", "format": "binary",
                          "description": "OPTIONAL. If omitted the previously stored template is used "
                                         "(or all knowledge-base fields if none was ever stored)"},
        "user_prompt": {"type": "string", "description": "Optional instructions/facts from you (highest priority)"},
        "meeting_id": {"type": "string", "description": "Optional. Links transcript + questionnaire; "
                                                       "reuse it to skip re-uploading stored documents"},
        "flatten": {"type": "boolean", "default": False,
                    "description": "true = no nesting: child fields (Use Case, ...) become top-level keys"},
        "full_pipeline": {"type": "boolean", "default": False,
                          "description": "true = also run understand/decompose for every field (slower)"},
        "fill_pdf": {"type": "boolean", "default": True,
                     "description": "true = also fill the flat PDF template with the JSON "
                                    "(needs a PDF template, uploaded now or stored earlier); download via GET /tsow/download/{meeting_id}"},
        "include_sources": {"type": "boolean", "default": False,
                            "description": "true = add the cited questionnaire rows / transcript turns per field"},
    }}}}}}


@app.post("/tsow", openapi_extra=TSOW_BODY,
          summary="Fill the TSOW: JSON {field name: answer} from transcript + questionnaire (+ template, prompt)")
async def tsow(request: Request):
    form = await request.form()
    user_prompt = str(form.get("user_prompt") or "").strip()
    mid = str(form.get("meeting_id") or "").strip() or None
    uploads = {k: form.get(k) for k in ("transcript", "questionnaire", "tsow_template")}
    uploads = {k: v for k, v in uploads.items() if v is not None and getattr(v, "filename", "")}

    have = corpus().summary().get(mid, {}) if mid else {}
    for key, stored in (("transcript", have.get("transcript_chunks")), ("questionnaire", have.get("questionnaire_rows"))):
        if key not in uploads and not stored:
            raise HTTPException(422, f"'{key}' is required: upload it, or pass a meeting_id that already has one stored.")
    flatten, full, sources = _flag(form, "flatten"), _flag(form, "full_pipeline"), _flag(form, "include_sources")
    want_pdf = _flag(form, "fill_pdf", True)

    with tempfile.TemporaryDirectory() as d:
        saved = {}
        for k, up in uploads.items():
            p = Path(d) / f"{k}_{Path(up.filename).name}"
            p.write_bytes(await up.read())
            saved[k] = (p, Path(up.filename).name)
        if not mid:
            mid = slug(Path(saved["transcript"][1]).stem if "transcript" in saved
                       else Path(saved["questionnaire"][1]).stem)

        def work():
            with _job_lock:
                tpl = saved.get("tsow_template")
                info = resolve_fields(tpl[0] if tpl else None, _tsow_store, tpl[1] if tpl else "")
                print(f"\n[TSOW] template source: {info['source']} ({info['filename']}), "
                      f"{len(info['fields'])} fields: {[f['label'] for f in info['fields']]}")
                llm_agent = agent()                      # fail fast if the LLM server is not reachable
                ingested = []
                if "transcript" in saved:
                    ingested.append(ingest_transcript(saved["transcript"][0], SETTINGS, mid, corpus()))
                if "questionnaire" in saved:
                    ingested.append(ingest_questionnaire(saved["questionnaire"][0], SETTINGS, mid, corpus()))
                out = fill_form(llm_agent, info["fields"], mid, user_prompt, full, sources, flatten)
                print("\n========== TSOW JSON ==========")
                print(json.dumps(out["result"], indent=2, ensure_ascii=False))
                filled = None
                if want_pdf:
                    try:
                        dest = _tsow_store.filled_dir / f"{slug(mid)}.pdf"
                        rep = fill_template_pdf(_tsow_store, out["result"], dest)
                        filled = {"download": f"/tsow/download/{slug(mid)}", "saved_to": str(dest), "report": rep}
                        print(f"[TSOW] filled PDF saved: {dest}\n[TSOW] fill report: {json.dumps(rep, ensure_ascii=False)}")
                    except Exception as e:                    # the JSON result is still returned
                        filled = {"error": str(e)}
                        print(f"[TSOW] PDF not filled: {e}")
                return {"meeting_id": mid, "template": _fields_view(info), "ingested": ingested,
                        "filled_pdf": filled, **out}

        try:
            return await run_in_threadpool(work)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except RuntimeError as e:                        # LLM server down / model not found
            raise HTTPException(503, str(e))


# ----------------------------------------------------------------- filled PDF + template geometry
class FillBody(BaseModel):
    data: dict          # the "result" object of POST /tsow (or the whole /tsow response)


@app.get("/tsow/download/{meeting_id}", summary="Download the filled TSOW PDF of a /tsow run")
def tsow_download(meeting_id: str):
    path = _tsow_store.filled_dir / f"{slug(meeting_id)}.pdf"
    if not path.exists():
        raise HTTPException(404, "No filled PDF for this meeting_id. Run POST /tsow with fill_pdf=true first.")
    return FileResponse(str(path), media_type="application/pdf", filename=f"TSOW_{slug(meeting_id)}.pdf")


@app.post("/tsow/fill", summary="Fill the stored PDF template from JSON you provide (no LLM run, seconds)")
def tsow_fill(body: FillBody):
    result = body.data.get("result", body.data) if isinstance(body.data.get("result"), dict) else body.data
    dest = _tsow_store.filled_dir / "manual.pdf"
    try:
        report = fill_template_pdf(_tsow_store, result, dest)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    print(f"[TSOW] manual fill report: {json.dumps(report, ensure_ascii=False)}")
    return FileResponse(str(dest), media_type="application/pdf", filename="TSOW_filled.pdf")


@app.get("/tsow/schema", summary="Cells detected in the stored PDF template (label, page, placement, bbox)")
def tsow_schema():
    schema = _tsow_store.load_schema()
    if not schema:
        raise HTTPException(404, "No PDF template geometry stored. Upload a flat TSOW PDF via POST /tsow/template.")
    from .tsow import standard_field_of
    return {"fields": [{"label": l, "standard_field": standard_field_of(l), **f} for l, f in schema["fields"].items()]}


@app.get("/tsow/schema/preview", summary="Template PDF with every detected value cell outlined in red (to verify)")
def tsow_schema_preview():
    schema = _tsow_store.load_schema()
    if not schema or not _tsow_store.pdf_path.exists():
        raise HTTPException(404, "No PDF template stored. Upload a flat TSOW PDF via POST /tsow/template.")
    dest = _tsow_store.filled_dir / "schema_preview.pdf"
    render_schema_preview(_tsow_store.pdf_path, schema, dest)
    return FileResponse(str(dest), media_type="application/pdf", filename="TSOW_schema_preview.pdf")
