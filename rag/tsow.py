# tsow.py

"""TSOW form filling.

template (Docling) -> field labels -> match against TSOW_FIELD_KNOWLEDGE -> description
  -> per field: search "label: description" in the SAME vector store, with the SAME agent
     (hybrid retrieval + rerank + sufficiency loop + cited, validated generation)
  -> JSON {extracted field name: direct answer}
"""
from __future__ import annotations
import html
import json
import os
import re
import tempfile
import shutil
import time
from datetime import datetime, timezone
from functools import lru_cache
from difflib import SequenceMatcher
from pathlib import Path

from .config import Settings, SETTINGS
from .parsing import get_converter
from .tsow_knowledge import TSOW_FIELD_KNOWLEDGE

NOT_STATED = "Not stated in the provided documents."
_TAGS = re.compile(r"\s*\[\s*[EQ]\d+(?:\s*[,;]?\s*[EQ]\d+)*\s*\]")


# ------------------------------------------------------------------ 1. template -> labels
def _split(text: str | None) -> list[str]:
    out = []
    for part in re.split(r"[\r\n]+", html.unescape(text or "")):
        part = re.sub(r"\s+", " ", part).strip()
        if part:
            out.append(part)
    return out


def _labels_from_markdown(md: str) -> list[str]:
    labels: list[str] = []
    for line in md.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue                                              # |---|---| separator
        for c in cells:
            labels += _split(c)
    return labels


def extract_template_labels(path: str | Path) -> list[str]:
    """Every label-like string in the template, in reading order (Docling; .md read directly)."""
    p = Path(path)
    if p.suffix.lower() in {".md", ".markdown", ".txt"}:
        return _labels_from_markdown(p.read_text(encoding="utf-8"))
    doc = get_converter().convert(str(p)).document
    labels: list[str] = []
    for item, _level in doc.iterate_items():                      # reading order
        data = getattr(item, "data", None)
        if data is not None and hasattr(data, "table_cells"):
            for c in sorted(data.table_cells, key=lambda c: (c.start_row_offset_idx, c.start_col_offset_idx)):
                labels += _split(c.text)
        elif getattr(item, "text", None):
            labels += _split(item.text)
    if not labels:                                                # fallback: markdown pipe tables
        labels = _labels_from_markdown(doc.export_to_markdown())
    return labels


# ------------------------------------------------------------------ 2. labels -> KB fields
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _kb_index(kb: list[dict]) -> dict[str, dict]:
    idx: dict[str, dict] = {}
    for e in kb:                                                  # official names win over alternates
        idx.setdefault(_norm(e["standard_field"]), e)
    for e in kb:
        for alt in e.get("alternate_names", []):
            idx.setdefault(_norm(alt), e)
    return idx


def _match(label: str, idx: dict[str, dict]) -> dict | None:
    n = _norm(label)
    if len(n) < 2 or len(label) > 60:                             # field labels are short
        return None
    if n in idx:
        return idx[n]
    if len(n) >= 5:                                               # tolerate OCR/typo noise
        best, score = None, 0.0
        for name, e in idx.items():
            if len(name) >= 5:
                r = SequenceMatcher(None, n, name).ratio()
                if r > score:
                    best, score = e, r
        if score >= 0.9:
            return best
    return None


def match_fields(labels: list[str], kb: list[dict] = TSOW_FIELD_KNOWLEDGE) -> tuple[list[dict], list[str]]:
    """-> ([{label, kb}], unmatched labels). One entry per KB field (first occurrence wins)."""
    idx = _kb_index(kb)
    fields, unmatched, seen = [], [], set()
    for label in labels:
        e = _match(label, idx)
        if e is None:
            if label not in unmatched:
                unmatched.append(label)
        elif e["standard_field"] not in seen:
            seen.add(e["standard_field"])
            fields.append({"label": label, "kb": e})
    return fields, unmatched


@lru_cache(maxsize=1)
def _default_index() -> dict[str, dict]:
    return _kb_index(TSOW_FIELD_KNOWLEDGE)


def standard_field_of(label: str) -> str | None:
    """Knowledge-base standard field name for any label (name, alternate name, typo-tolerant)."""
    e = _match(label, _default_index())
    return e["standard_field"] if e else None


def default_fields(kb: list[dict] = TSOW_FIELD_KNOWLEDGE) -> list[dict]:
    return [{"label": e["standard_field"], "kb": e} for e in kb]


# ------------------------------------------------------------------ 3. persistent template
class TemplateStore:
    """Keeps the labels of the last uploaded template so later runs can omit the file."""

    def __init__(self, cfg: Settings = SETTINGS):
        self.dir = cfg.data_dir / "tsow"
        self.path = self.dir / "template.json"
        self.pdf_path = self.dir / "template.pdf"          # the flat PDF itself, for filling later
        self.schema_path = self.dir / "schema.json"        # cell geometry extracted from it (once)
        self.filled_dir = self.dir / "filled"

    def save_pdf(self, pdf_path: str | Path, schema: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / "template.pdf.tmp"
        shutil.copyfile(pdf_path, tmp)
        os.replace(tmp, self.pdf_path)
        self.schema_path.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")

    def clear_pdf(self) -> None:
        for p in (self.pdf_path, self.schema_path):
            if p.exists():
                p.unlink()

    def load_schema(self) -> dict | None:
        try:
            return json.loads(self.schema_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save(self, labels: list[str], filename: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        payload = {"filename": filename, "saved_at": datetime.now(timezone.utc).isoformat(), "labels": labels}
        fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)                            # atomic: old template stays if this fails
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def load(self) -> dict | None:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None


def resolve_fields(template_path: str | Path | None, store: TemplateStore, filename: str = "") -> dict:
    """uploaded template > stored template > all KB fields."""
    if template_path:
        labels = extract_template_labels(template_path)
        fields, unmatched = match_fields(labels)
        if not fields:
            raise ValueError("No TSOW fields were recognised in the uploaded template "
                             f"(extracted labels: {labels[:25]}). Nothing was saved.")
        store.save(labels, filename or Path(template_path).name)  # only after a successful parse
        if Path(template_path).suffix.lower() == ".pdf":           # keep the PDF + its cell geometry for filling
            try:
                from .tsow_pdf import build_schema
                store.save_pdf(template_path, build_schema(template_path))
            except Exception as e:
                store.clear_pdf()
                print(f"[TSOW] could not extract cell geometry from the PDF ({e}); JSON output still works")
        else:
            store.clear_pdf()                                      # a stale PDF must not match a new template
        return {"source": "uploaded", "filename": filename or Path(template_path).name,
                "fields": fields, "unmatched": unmatched}
    saved = store.load()
    if saved:
        fields, unmatched = match_fields(saved["labels"])
        if fields:
            return {"source": "stored", "filename": saved["filename"], "fields": fields, "unmatched": unmatched}
    return {"source": "default", "filename": None, "fields": default_fields(), "unmatched": []}


# ------------------------------------------------------------------ 4. fill the form
def clean_answer(text: str) -> str | None:
    text = _TAGS.sub("", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text or (NOT_STATED.lower().rstrip(".") in text.lower() and len(text) < 90):
        return None
    return text


def _children_of(fields: list[dict]) -> dict[str, list[dict]]:
    """parent output_path -> child fields (derived from the KB's dotted output_path; nothing hardcoded)."""
    paths = {f["kb"]["output_path"] for f in fields}
    kids: dict[str, list[dict]] = {}
    for f in fields:
        parent = f["kb"]["output_path"].rpartition(".")[0]
        if parent and parent in paths:
            kids.setdefault(parent, []).append(f)
    return kids


def fill_form(agent, fields: list[dict], meeting_id: str | None, user_prompt: str = "",
              full_pipeline: bool = False, include_sources: bool = False, flatten: bool = False,
              log=print) -> dict:
    """Run the agent once per leaf field. Parent sections (e.g. 'Targeted AI Approach') are not
    searched; they group their child fields (or are dropped when flatten=True)."""
    kids = _children_of(fields)
    parents = set(kids)
    leaves = [f for f in fields if f["kb"]["output_path"] not in parents]
    answers: dict[str, str | None] = {}
    sources: dict[str, list] = {}
    timings: dict[str, dict] = {}
    t0 = time.time()
    for n, f in enumerate(leaves, 1):
        kb, label = f["kb"], f["label"]
        query = f"{label}: {kb['description']}"
        t1 = time.time()
        res = agent.ask(query, meeting_id, task="field", user_prompt=user_prompt,
                        guidance=kb.get("matching_guidance", ""), field_label=label,
                        search_query=None if full_pipeline else query)
        answers[label] = clean_answer(res["answer"])
        if include_sources:
            sources[label] = [{k: v for k, v in c.items() if k != "text"} for c in res["citations"]]
        dt = time.time() - t1
        timings[label] = {"seconds": round(dt, 1), "stages": res.get("timings", {}), "llm": res.get("llm_usage", {})}
        log(f"[TSOW] {n}/{len(leaves)} {label}: {dt:.0f}s | stages(s)={res.get('timings', {})} | llm={res.get('llm_usage', {})}")
    result: dict = {}
    for f in fields:
        label, path = f["label"], f["kb"]["output_path"]
        if path in parents:
            if not flatten:
                result[label] = {c["label"]: answers[c["label"]] for c in kids[path]}
        elif flatten or not any(f in c for c in kids.values()):
            result[label] = answers[label]
    out = {"result": result, "elapsed_seconds": round(time.time() - t0, 1), "timings": timings}
    if include_sources:
        out["sources"] = sources
    return out
