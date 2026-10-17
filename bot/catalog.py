from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field

from .config import Provider

log = logging.getLogger(__name__)

NON_CHAT = re.compile(
    r"embed|rerank|safety|guard|moderation|reward|tts|whisper|voxtral|transcri|audio|speech|ocr|"
    r"parse|diffusion|image|seedance|kling|bge|-fim|clip",
    re.I,
)


@dataclass
class ModelInfo:
    id: str
    free: bool | None = None
    context: int | None = None
    tools: bool | None = None


@dataclass
class ModelList:
    models: list[ModelInfo] = field(default_factory=list)
    fetched_at: float | None = None
    live: bool = False
    error: str | None = None

    def find(self, model_id: str) -> ModelInfo | None:
        return next((m for m in self.models if m.id == model_id), None)

    def free_ids(self) -> set[str]:
        return {m.id for m in self.models if m.free}


@dataclass
class Change:
    provider: str
    added_free: list[str]
    removed_free: list[str]
    error: str | None = None
    total: int = 0


def _zero(value) -> bool:
    try:
        return float(value) == 0
    except (TypeError, ValueError):
        return False


def _is_chat(raw: dict) -> bool:
    if NON_CHAT.search(raw["id"]):
        return False
    if raw.get("model_type") not in (None, "chat"):
        return False
    caps = raw.get("capabilities")
    if isinstance(caps, dict) and caps.get("completion_chat") is False:
        return False
    outputs = (raw.get("architecture") or {}).get("output_modalities")
    return outputs is None or outputs == ["text"]


def _free(p: Provider, raw: dict) -> bool | None:
    if p.free == "all":
        return True
    if p.free == "keyless":
        return not p.api_key
    if raw["id"].endswith(":free"):
        return True
    if "tier" in raw:
        return raw["tier"] == "turbo"
    pricing = raw.get("pricing")
    if isinstance(pricing, dict) and "prompt" in pricing and "completion" in pricing:
        return _zero(pricing["prompt"]) and _zero(pricing["completion"])
    return None


def _context(raw: dict) -> int | None:
    window = raw.get("context_window")
    if isinstance(window, dict):
        window = window.get("tokens")
    value = raw.get("context_length") or raw.get("max_context_length") or window
    return int(value) if value else None


def _tools(raw: dict) -> bool | None:
    params = raw.get("supported_parameters")
    if isinstance(params, list):
        return "tools" in params
    caps = raw.get("capabilities")
    if isinstance(caps, dict):
        if "function_calling" in caps:
            return bool(caps["function_calling"])
        if "tools" in caps:
            return bool(caps["tools"])
    if "tools_calling" in raw:
        return bool(raw["tools_calling"])
    return None


def describe(p: Provider, raw: dict) -> ModelInfo:
    info = ModelInfo(id=raw["id"], free=_free(p, raw), context=_context(raw), tools=_tools(raw))
    for key, value in (p.model_meta.get(raw["id"]) or {}).items():
        if key in ("free", "context", "tools"):
            setattr(info, key, value)
    return info


def build_models(p: Provider, raws: list[dict], live: bool) -> list[ModelInfo]:
    if not live:
        raws = [{"id": m} for m in [*p.models, *p.model_meta, p.default_model] if m]
    seen, models = set(), []
    for raw in raws:
        if raw["id"] not in seen and _is_chat(raw):
            seen.add(raw["id"])
            models.append(describe(p, raw))
    return sorted(models, key=lambda m: (m.free is not True, m.id.lower()))


def age_text(fetched_at: float | None, now: float | None = None) -> str:
    if fetched_at is None:
        return "never"
    minutes = int(((now or time.time()) - fetched_at) // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes} min ago"
    if minutes < 48 * 60:
        return f"{minutes // 60} h ago"
    return f"{minutes // 1440} days ago"


class Catalog:
    def __init__(self, llm, storage, ttl: float = 3600):
        self.llm = llm
        self.storage = storage
        self.ttl = ttl
        self._errors: dict[str, str] = {}

    def clear_error(self, provider: str) -> None:
        self._errors.pop(provider, None)

    def cached(self, p: Provider) -> ModelList:
        if not p.list_models:
            return ModelList(build_models(p, [], live=False), error=self._errors.get(p.id))
        stored = self.storage.get_catalog(p.id)
        if not stored:
            return ModelList(build_models(p, [], live=False), error=self._errors.get(p.id))
        fetched_at, raws = stored
        return ModelList(build_models(p, raws, live=True), fetched_at, True, self._errors.get(p.id))

    async def models(self, p: Provider, force: bool = False) -> ModelList:
        current = self.cached(p)
        fresh = current.fetched_at and time.time() - current.fetched_at < self.ttl
        if not p.list_models or not p.available or (fresh and not force):
            return current
        return (await self.refresh(p))[0]

    async def refresh(self, p: Provider) -> tuple[ModelList, Change]:
        before = self.cached(p)
        try:
            res = await self.llm.client(p).models.list()
            raws = [m.model_dump() for m in res.data]
            if not raws:
                raise ValueError("empty model list")
        except Exception as e:
            self._errors[p.id] = f"{type(e).__name__}"
            log.warning("model list refresh failed for %s: %s", p.id, e)
            return self.cached(p), Change(p.id, [], [], self._errors[p.id], len(before.models))
        self._errors.pop(p.id, None)
        self.storage.set_catalog(p.id, time.time(), raws)
        after = self.cached(p)
        if before.live:
            change = Change(p.id, sorted(after.free_ids() - before.free_ids()),
                            sorted(before.free_ids() - after.free_ids()), total=len(after.models))
        else:
            change = Change(p.id, [], [], total=len(after.models))
        if change.added_free or change.removed_free:
            log.info("free models changed for %s: %d new, %d removed", p.id,
                     len(change.added_free), len(change.removed_free))
        return after, change

    async def refresh_all(self, providers: list[Provider]) -> list[Change]:
        targets = [p for p in providers if p.list_models and p.available]
        results = await asyncio.gather(*(self.refresh(p) for p in targets))
        return [change for _, change in results]


def model_status(models: ModelList, model_id: str) -> str:
    if not models.live:
        return "unknown"
    info = models.find(model_id)
    if info is None:
        return "missing"
    if info.free is False:
        return "paid"
    return "ok"


def free_alternative(p: Provider, models: ModelList) -> str | None:
    default = models.find(p.default_model)
    if default and default.free:
        return default.id
    return next((m.id for m in models.models if m.free), None)
