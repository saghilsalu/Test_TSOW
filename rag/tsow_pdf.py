# tsow_pdf.py

"""Fill a flat (non-fillable) TSOW PDF template from the TSOW JSON.

1. build_schema(): run ONCE per template. Finds the filled cells (rectangles), reads the label words
   inside each cell and decides where the value goes (cell to the RIGHT, or BELOW). No coordinates are
   hardcoded: everything is read from the PDF geometry.
2. fill_pdf(): draws each answer into its cell on an in-memory overlay (ReportLab) and merges it on
   top of the original page (pypdf), so the original design stays untouched.
Keys are matched through the TSOW knowledge base (field name / alternate names), not by exact text.
"""
from __future__ import annotations
import io
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

TOL = 1.5
BORDER_COLORS = {(0.549, 0.608, 0.647)}      # thin border strips of the template (also excluded by size)
PAD = 4                                       # inner padding of a cell (pt)
MAX_FONT, MIN_FONT = 10, 5                    # auto-shrink range
CONTACT_SUBFIELDS = ("intel", "isv", "crm")   # the form's three contact sub-sections (see KB guidance)
NOT_PROVIDED = {"", "not stated in the provided documents."}


def _close(a, b):
    return abs(a - b) <= TOL


# ------------------------------------------------------------------ 1. schema from the PDF
def build_schema(pdf_path: str | Path) -> dict:
    import pdfplumber
    schema = {"pages": [], "fields": {}}
    with pdfplumber.open(str(pdf_path)) as pdf:
        for pno, page in enumerate(pdf.pages, 1):
            schema["pages"].append({"page": pno, "width": float(page.width), "height": float(page.height)})
            cells = [r for r in page.rects
                     if (r["x1"] - r["x0"]) > 20 and (r["bottom"] - r["top"]) > 10
                     and (r["x1"] - r["x0"]) < page.width - 5
                     and tuple(round(c, 3) for c in (r.get("non_stroking_color") or ())) not in BORDER_COLORS]
            words = page.extract_words(keep_blank_chars=False)

            def label_of(c):
                ws = [w for w in words
                      if w["x0"] >= c["x0"] - 1 and w["x1"] <= c["x1"] + 1
                      and w["top"] >= c["top"] - 1 and w["bottom"] <= c["bottom"] + 1]
                ws.sort(key=lambda w: (round(w["top"]), w["x0"]))
                return " ".join(w["text"] for w in ws).strip()

            labels = {id(c): label_of(c) for c in cells}
            for c in cells:
                label = labels[id(c)]
                if not label:
                    continue
                right = next((o for o in cells if o is not c and _close(o["x0"], c["x1"])
                              and _close(o["top"], c["top"]) and _close(o["bottom"], c["bottom"])
                              and not labels[id(o)]), None)
                below = next((o for o in cells if o is not c and _close(o["top"], c["bottom"])
                              and _close(o["x0"], c["x0"]) and _close(o["x1"], c["x1"])
                              and not labels[id(o)]), None)
                tgt, kind = (right, "right") if right else (below, "below") if below else (None, None)
                if tgt is None:
                    continue                          # section header with no value cell
                schema["fields"][label] = {
                    "page": pno, "placement": kind,
                    "bbox": [round(tgt["x0"], 1), round(tgt["top"], 1), round(tgt["x1"], 1), round(tgt["bottom"], 1)],
                }
    return schema


# ------------------------------------------------------------------ 2. JSON -> cell texts
def flatten_result(result: dict) -> dict:
    """{'Targeted AI Approach': {'Use Case': ..}, 'BU': ..}  ->  {'Use Case': .., 'BU': ..}"""
    flat: dict = {}
    for k, v in result.items():
        if isinstance(v, dict):
            flat.update(flatten_result(v))
        else:
            flat[k] = v
    return flat


def _to_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return "; ".join(str(x).strip() for x in v if str(x).strip())
    return re.sub(r"\s+", " ", str(v)).strip()


def route_contacts(text: str, schema_fields: dict) -> tuple[dict, list]:
    """'Name (Org); Name (Org)' -> {schema sub-label: 'Name; Name'} using the template's own
    Intel / ISV / CRM cells. An org equal to a sub-label goes there; any other org is the ISV side."""
    subs = {lbl.strip().lower(): lbl for lbl in schema_fields if lbl.strip().lower() in CONTACT_SUBFIELDS}
    placed: dict[str, list[str]] = {}
    unplaced = []
    for part in re.split(r"\s*;\s*|\n+", text):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", part)
        name, org = (m.group(1).strip(), m.group(2).strip().lower()) if m else (part, "")
        target = subs.get(org) or (subs.get("isv") if org else None)
        if target is None:
            unplaced.append(part)
        else:
            placed.setdefault(target, []).append(name or part)
    return {k: "; ".join(v) for k, v in placed.items()}, unplaced


def cell_texts(result: dict, schema: dict) -> tuple[dict, dict]:
    """-> ({schema label: text to draw}, report-ish info)."""
    from .tsow import standard_field_of
    fields = schema["fields"]
    target_of: dict[str, str] = {}                       # standard field -> schema label (first wins)
    for lbl in fields:
        sf = standard_field_of(lbl)
        if sf:
            target_of.setdefault(sf, lbl)
    texts: dict[str, str] = {}
    info = {"unmatched_json_keys": [], "unplaced_contacts": [], "no_cell_in_pdf": []}
    for key, value in flatten_result(result).items():
        sf = standard_field_of(key)
        text = _to_text(value)
        if sf is None:
            info["unmatched_json_keys"].append(key)
            continue
        if text.lower() in NOT_PROVIDED:
            continue
        if sf in target_of:
            texts[target_of[sf]] = text
        elif sf == "Key Contacts":
            routed, unplaced = route_contacts(text, fields)
            texts.update(routed)
            info["unplaced_contacts"] += unplaced
        else:
            info["no_cell_in_pdf"].append(key)
    return texts, info


# ------------------------------------------------------------------ 3. draw
def _fit(markup: str, width: float, height: float):
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph
    size = MAX_FONT
    while size >= MIN_FONT:
        style = ParagraphStyle("c", fontName="Helvetica", fontSize=size, leading=size * 1.18, alignment=TA_LEFT)
        p = Paragraph(markup, style)
        _, h = p.wrap(width, height)
        if h <= height:
            return p, h, size, True
        size -= 0.5
    return p, h, MIN_FONT, False


def _fit_or_truncate(text: str, width: float, height: float):
    """Shrink the font first; if it still does not fit at MIN_FONT, cut words and add an ellipsis."""
    p, h, size, ok = _fit(escape(text), width, height)
    if ok:
        return p, h, size, False
    words = text.split()
    lo, hi = 1, len(words)
    best = None
    while lo <= hi:                                       # longest prefix that fits
        mid = (lo + hi) // 2
        cand = " ".join(words[:mid]) + " …"
        p2, h2, s2, ok2 = _fit(escape(cand), width, height)
        if ok2:
            best, lo = (p2, h2, s2), mid + 1
        else:
            hi = mid - 1
    if best is None:
        return p, h, MIN_FONT, True
    return best[0], best[1], best[2], True


def fill_pdf(template_pdf: str | Path, schema: dict, result: dict, out_path: str | Path) -> dict:
    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfgen import canvas
    texts, info = cell_texts(result, schema)
    report = {"filled": [], "truncated": [], "not_provided": [], **info}

    canvases = {}
    for pinfo in schema["pages"]:
        buf = io.BytesIO()
        canvases[pinfo["page"]] = (canvas.Canvas(buf, pagesize=(pinfo["width"], pinfo["height"])), buf, pinfo["height"])

    for label, text in texts.items():
        f = schema["fields"][label]
        x0, top, x1, bottom = f["bbox"]
        w, h = (x1 - x0) - 2 * PAD, (bottom - top) - 2 * PAD
        p, ph, size, truncated = _fit_or_truncate(text, w, h)
        c, _, H = canvases[f["page"]]
        c.saveState()                                     # clip: text can never spill into neighbouring cells
        path = c.beginPath()
        path.rect(x0, H - bottom, x1 - x0, bottom - top)
        c.clipPath(path, stroke=0, fill=0)
        p.drawOn(c, x0 + PAD, H - top - PAD - ph)         # PDF y-origin is bottom-left
        c.restoreState()
        report["filled"].append(f"{label} @ {size}pt")
        if truncated:
            report["truncated"].append(label)
    report["not_provided"] = [l for l in schema["fields"] if l not in texts]

    writer = PdfWriter(clone_from=str(template_pdf))
    for i, page in enumerate(writer.pages, 1):
        c, buf, _ = canvases[i]
        c.save()
        buf.seek(0)
        page.merge_page(PdfReader(buf).pages[0])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        writer.write(fh)
    return report


def fill_template_pdf(store, result: dict, out_path: str | Path) -> dict:
    """Fill the stored PDF template (uploaded earlier) with `result`."""
    schema = store.load_schema()
    if not store.pdf_path.exists() or not schema:
        raise FileNotFoundError("No PDF template with usable cell geometry is stored. "
                                "Upload the flat TSOW template PDF via POST /tsow or POST /tsow/template.")
    return fill_pdf(store.pdf_path, schema, result, out_path)


def render_schema_preview(template_pdf: str | Path, schema: dict, out_path: str | Path) -> None:
    """Template with every detected VALUE cell outlined in red and tagged with its label (for checking)."""
    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfgen import canvas
    canvases = {}
    for pinfo in schema["pages"]:
        buf = io.BytesIO()
        canvases[pinfo["page"]] = (canvas.Canvas(buf, pagesize=(pinfo["width"], pinfo["height"])), buf, pinfo["height"])
    for label, f in schema["fields"].items():
        x0, top, x1, bottom = f["bbox"]
        c, _, H = canvases[f["page"]]
        c.saveState()
        c.setStrokeColorRGB(1, 0, 0)
        c.setLineWidth(1)
        c.rect(x0, H - bottom, x1 - x0, bottom - top, stroke=1, fill=0)
        c.setFillColorRGB(1, 0, 0)
        c.setFont("Helvetica", 6)
        c.drawString(x0 + 2, H - top - 7, f"{label} ({f['placement']})")
        c.restoreState()
    writer = PdfWriter(clone_from=str(template_pdf))
    for i, page in enumerate(writer.pages, 1):
        c, buf, _ = canvases[i]
        c.save()
        buf.seek(0)
        page.merge_page(PdfReader(buf).pages[0])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        writer.write(fh)
