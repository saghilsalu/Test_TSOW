# llm.py

"""Local chat model (LM Studio or Ollama) + robust helpers for small local models."""
from __future__ import annotations
import json
import re
import urllib.request
from functools import lru_cache

from .config import Settings, SETTINGS

_THINK = re.compile(r"<think>.*?</think>", re.S)

# token accounting for the current ask() (one job runs at a time)
_USAGE = {"calls": 0, "prompt": 0, "completion": 0, "reasoning": 0}


def reset_usage() -> None:
    for k in _USAGE:
        _USAGE[k] = 0


def get_usage() -> dict:
    return dict(_USAGE)


def _record(msg) -> None:
    md = getattr(msg, "response_metadata", None) or {}
    u = md.get("token_usage") or {}
    _USAGE["calls"] += 1
    _USAGE["prompt"] += int(u.get("prompt_tokens") or md.get("prompt_eval_count") or 0)
    _USAGE["completion"] += int(u.get("completion_tokens") or md.get("eval_count") or 0)
    _USAGE["reasoning"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)


@lru_cache(maxsize=1)
def get_llm(cfg: Settings = SETTINGS):
    if cfg.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=cfg.llm_model, base_url=cfg.ollama_url, temperature=0, seed=42,
            num_ctx=cfg.llm_num_ctx, num_predict=cfg.llm_num_predict,
            reasoning=cfg.llm_thinking, keep_alive="30m")
    from langchain_openai import ChatOpenAI          # LM Studio speaks the OpenAI API
    return ChatOpenAI(
        model=cfg.llm_model, base_url=cfg.lmstudio_url, api_key="lm-studio", temperature=0,
        max_tokens=cfg.llm_num_predict * (3 if cfg.llm_thinking else 1), timeout=600, max_retries=1)


def text_of(msg) -> str:
    """Plain text of a model reply, with any leaked <think> block removed."""
    if not isinstance(msg, str):
        _record(msg)
    content = getattr(msg, "content", msg)
    return _THINK.sub("", content if isinstance(content, str) else str(content)).strip()


def _json_of(text: str) -> str:
    text = _THINK.sub("", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    return m.group(0) if m else text


def structured(llm, schema, prompt: str, default, retries: int = 1):
    """Schema-constrained output with a safe fallback, so one malformed reply from a small
    model cannot crash the graph.
      Ollama   : `format` JSON-schema (avoids Ollama's tool-calling path).
      LM Studio: OpenAI-style response_format=json_schema (grammar-constrained by llama.cpp)."""
    if llm.__class__.__name__ == "ChatOllama":
        runner = llm.with_structured_output(schema, method="json_schema")
        for _ in range(retries + 1):
            try:
                out = runner.invoke(prompt)
                if out is not None:
                    return out
            except Exception:
                continue
        return default
    bound = llm.bind(response_format={"type": "json_schema", "json_schema": {
        "name": schema.__name__, "strict": True, "schema": schema.model_json_schema()}})
    for _ in range(retries + 1):
        try:
            return schema.model_validate_json(_json_of(text_of(bound.invoke(prompt))))
        except Exception:
            continue
    return default


def check_llm(cfg: Settings) -> None:
    """Fail fast with a clear message if the LLM server is down or the model is missing."""
    (_check_ollama if cfg.llm_provider == "ollama" else _check_lmstudio)(cfg)


def _check_lmstudio(cfg: Settings) -> None:
    url = cfg.lmstudio_url.rstrip("/") + "/models"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never via a proxy
        ids = [m["id"] for m in json.load(opener.open(url, timeout=5)).get("data", [])]
    except Exception as e:
        raise RuntimeError(f"Cannot reach LM Studio at {cfg.lmstudio_url}. In LM Studio open the "
                           "Developer tab and start the server (or run `lms server start`).") from e
    if cfg.llm_model not in ids:
        raise RuntimeError(f"Model '{cfg.llm_model}' not found in LM Studio. Available ids: {ids}. "
                           "Set it with:  $env:RAG_LLM=\"<exact id>\"")


def _check_ollama(cfg: Settings) -> None:
    import ollama
    try:
        names = [getattr(m, "model", None) for m in ollama.Client(host=cfg.ollama_url).list().models]
    except Exception as e:
        raise RuntimeError(f"Cannot reach Ollama at {cfg.ollama_url}. Open the Ollama app or run "
                           "`ollama serve`.") from e
    if cfg.llm_model not in names:
        raise RuntimeError(f"Model '{cfg.llm_model}' not found. Run: ollama pull {cfg.llm_model}  (installed: {names})")


check_ollama = _check_ollama      # backward-compatible name
