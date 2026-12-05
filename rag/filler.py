# filler.py

"""TSOW field filler: one search + one LLM call per field. No graph, no planning loop.

    "<label>: <definition>"  ->  hybrid search + rerank per source (own quota each)
                             ->  evidence text  [Q#] questionnaire rows, [E#] transcript turns
                             ->  one LLM call   ->  short value (or "Not stated in the provided documents.")

Source priority (highest first): 1) the user's instructions  2) questionnaire  3) transcript.
Priority is applied as a soft weight when trimming evidence and as a conflict rule in the prompt.
"""
from __future__ import annotations
import re
import time

from .config import Settings, SETTINGS
from .llm import check_llm, get_llm, get_usage, reset_usage, text_of
from .store import Corpus, get_reranker

_CITE_GROUP = re.compile(r"\[([^\]]*)\]")
_CITE_TAG = re.compile(r"\b[EQ]\d+\b")


class FieldFiller:
    def __init__(self, cfg: Settings = SETTINGS, corpus: Corpus | None = None):
        self.cfg = cfg
        check_llm(cfg)                       # fail fast if the LLM server is down / model missing
        self.corpus = corpus or Corpus(cfg)
        self.reranker = get_reranker(cfg)
        self.llm = get_llm(cfg)

    # ------------------------------------------------------------ retrieval
    def retrieve(self, query: str, meeting_id: str | None, timings: dict) -> dict:
        """Search both sources for ONE query -> evidence {key: {source, meeting_id, idx, chunk_id, score}}."""
        cfg, corpus = self.cfg, self.corpus
        plan = [("questionnaire", cfg.field_questionnaire_k, cfg.weight_questionnaire),
                ("transcript", cfg.field_transcript_k, cfg.weight_transcript)]
        evidence: dict = {}
        t_search = t_rerank = 0.0

        t0 = time.time()
        qenc = corpus.encode_query(query)                         # embed the query ONCE for both sources
        t_search += time.time() - t0

        for source, k, w in plan:                                 # own quota per source
            t0 = time.time()
            hits = corpus.hybrid_search(query, meeting_id, source, qenc=qenc)
            t_search += time.time() - t0
            if not hits:
                continue
            hits = hits[:cfg.field_rerank_pool]                   # fewer pairs through the cross-encoder
            t0 = time.time()
            ranked = self.reranker.rerank(query, [corpus.chunks[cid] for cid, _ in hits], k)
            t_rerank += time.time() - t0
            for chunk, score in ranked:
                score = float(score)
                if source == "questionnaire":
                    if score < cfg.min_rerank_score:              # do not pad weak rows to fill the quota
                        continue
                    key = f"{chunk['meeting_id']}@q{chunk['row_index']}"
                    val = score * w
                    if key not in evidence or evidence[key]["score"] < val:
                        evidence[key] = {"source": source, "meeting_id": chunk["meeting_id"],
                                         "idx": chunk["row_index"], "chunk_id": chunk["chunk_id"], "score": val}
                else:
                    for idx, core in corpus.expand(chunk, cfg.field_neighbor_window):
                        key = f"{chunk['meeting_id']}#{idx}"
                        val = (score if core else score * 0.5) * w
                        if key not in evidence or evidence[key]["score"] < val:
                            evidence[key] = {"source": source, "meeting_id": chunk["meeting_id"],
                                             "idx": idx, "chunk_id": chunk["chunk_id"], "score": val}
        timings["retrieve.search"] = round(t_search, 1)
        timings["retrieve.rerank"] = round(t_rerank, 1)
        return evidence

    def view(self, evidence: dict) -> tuple[str, dict]:
        """Evidence text (questionnaire rows [Q1].. first, then transcript turns [E1]..)
        plus a tag -> source-item map used for citations."""
        cfg = self.cfg
        rows = [e for e in evidence.values() if e["source"] == "questionnaire"]
        turns = [e for e in evidence.values() if e["source"] != "questionnaire"]
        rows = sorted(rows, key=lambda e: e["score"], reverse=True)[:cfg.field_max_rows]
        rows.sort(key=lambda e: (e["meeting_id"], e["idx"]))
        turns = sorted(turns, key=lambda e: e["score"], reverse=True)[:cfg.field_max_turns]
        turns.sort(key=lambda e: (e["meeting_id"], e["idx"]))
        multi = len({e["meeting_id"] for e in rows + turns}) > 1
        alias: dict[str, dict] = {}
        parts: list[str] = []
        if rows:
            parts.append("== QUESTIONNAIRE (written answers; priority 2) ==")
            for n, e in enumerate(rows, 1):
                c = self.corpus.chunks[e["chunk_id"]]
                tag = f"Q{n}"
                alias[tag] = {"source": "questionnaire", "meeting_id": e["meeting_id"], "row": e["idx"] + 1,
                              "question": c["question"], "answer": c["answer"]}
                where = f"{e['meeting_id']} | " if multi else ""
                parts.append(f"[{tag} | {where}row {e['idx'] + 1}] Question: {c['question']} Answer: {c['answer']}")
        if turns:
            parts.append("== TRANSCRIPT (spoken conversation; priority 3) ==")
            prev = None
            for n, e in enumerate(turns, 1):
                t = self.corpus.turns[e["meeting_id"]][e["idx"]]
                if prev and (prev["meeting_id"] != e["meeting_id"] or prev["idx"] + 1 != e["idx"]):
                    parts.append("---")
                tag = f"E{n}"
                alias[tag] = {"source": "transcript", "meeting_id": e["meeting_id"],
                              **{k: t[k] for k in ("idx", "ts", "speaker", "org", "text")}}
                where = f"{e['meeting_id']} | " if multi else ""
                parts.append(f"[{tag} | {where}{t['ts']} | {t['speaker']} ({t['org']})] {t['text']}")
                prev = e
        return "\n".join(parts), alias

    # ------------------------------------------------------------ generation
    def _prompt(self, label: str, definition: str, evidence_text: str,
                user_prompt: str, guidance: str) -> str:
        user = (f"\nUSER INSTRUCTIONS (highest priority; they override the documents on conflict):\n"
                f"{user_prompt}\n" if user_prompt else "")
        guide = f"\nFIELD GUIDANCE: {guidance}\n" if guidance else ""
        return (
            "Fill ONE field of a Technical Statement of Work (TSOW) form using ONLY the evidence below.\n"
            "SOURCE PRIORITY (highest first): 1) the user's instructions; 2) questionnaire answers [Q#]; "
            "3) transcript turns [E#]. If sources disagree, follow the higher-priority one.\n"
            "- Output ONLY the value of the field: no preamble, no field name, no explanation.\n"
            "- Be direct and precise: one short sentence, or short items separated by semicolons.\n"
            "- Copy names, versions and numbers exactly. Never invent or infer anything not stated.\n"
            "- Include only what belongs in this field (see the field definition and guidance).\n"
            "- Every item must come from the evidence, NEVER from the field definition: the definition only "
            "explains what belongs in the field, so do not copy its example terms into the answer.\n"
            f"- Keep the value under {self.cfg.field_max_words} words.\n"
            "- Cite each claim with the tag that contains it, e.g. [Q2] or [E3] (tags are removed afterwards).\n"
            "- If the evidence does not contain the value, output exactly: Not stated in the provided documents."
            f"{user}{guide}\n\nFIELD: {label}\nFIELD DEFINITION: {definition}\n\nEvidence:\n{evidence_text}")

    def fill(self, label: str, definition: str, meeting_id: str | None = None, *,
             user_prompt: str = "", guidance: str = "") -> dict:
        """Fill one field. -> {answer, citations, timings, llm_usage}"""
        reset_usage()
        timings: dict = {}
        query = f"{label}: {definition}"                          # the search query is just label + definition

        evidence = self.retrieve(query, meeting_id, timings)
        text, alias = self.view(evidence)

        t0 = time.time()
        answer = text_of(self.llm.invoke(self._prompt(label, definition, text, user_prompt, guidance)))
        timings["generate"] = round(time.time() - t0, 1)

        cited = sorted({t for g in _CITE_GROUP.findall(answer) for t in _CITE_TAG.findall(g)},
                       key=lambda x: (x[0] != "Q", int(x[1:])))
        return {"answer": answer,
                "citations": [{"tag": t, **alias[t]} for t in cited if t in alias],
                "timings": timings, "llm_usage": get_usage()}
