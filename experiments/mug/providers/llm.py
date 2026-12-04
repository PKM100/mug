"""OpenAI-compatible LLM factory used by the MUG experiments.

Providers are defined in ``llm_providers.json`` (GitHub Copilot, OpenAI, OpenRouter).
The paper's runs used ``copilot`` (set ``GITHUB_TOKEN``, e.g. ``export GITHUB_TOKEN=$(gh auth token)``).
Override the default provider with ``MUG_LLM_PROVIDER``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from langchain_openai import ChatOpenAI

_PROVIDER_DEFS: dict[str, dict] = {
    p["name"]: p for p in json.loads((Path(__file__).parent / "llm_providers.json").read_text())
}
DEFAULT_PROVIDER = os.environ.get("MUG_LLM_PROVIDER", "copilot")


def _resolve_api_key(pdef: dict) -> str:
    val = os.environ.get(pdef["api_key_env"], "")
    if not val and pdef.get("api_key_required", True):
        raise RuntimeError(f"Set {pdef['api_key_env']} to use provider '{pdef['name']}'")
    return val or "unused"


def _resolve_base_url(pdef: dict) -> str:
    env = pdef.get("base_url_env")
    return (os.environ.get(env, "") if env else "") or pdef["default_base_url"]


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    tools: Optional[Sequence] = None,
    **kwargs: Any,
) -> ChatOpenAI:
    """Build a ChatOpenAI client for ``provider`` (default: ``MUG_LLM_PROVIDER`` or copilot)."""
    provider = provider or DEFAULT_PROVIDER
    pdef = _PROVIDER_DEFS.get(provider)
    if pdef is None:
        raise ValueError(f"Unknown provider '{provider}'. Available: {list(_PROVIDER_DEFS)}")
    llm = ChatOpenAI(
        model=model or pdef["default_model"],
        temperature=temperature,
        openai_api_key=_resolve_api_key(pdef),
        openai_api_base=_resolve_base_url(pdef),
        max_tokens=max_tokens,
        default_headers=pdef.get("default_headers", {}),
        **kwargs,
    )
    return llm.bind_tools(tools) if tools else llm  # type: ignore[return-value]
