from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import AsyncIterator

import httpx
import openai
from openai import AsyncOpenAI

from .config import Config, Provider

log = logging.getLogger(__name__)
RETRYABLE = (openai.RateLimitError, openai.APIStatusError, openai.APIConnectionError, openai.APITimeoutError)


class AllProvidersFailed(Exception):
    pass


class ReplyTimeout(Exception):
    pass


@dataclass
class Chunk:
    text: str
    provider: Provider
    model: str
    completion_tokens: int | None = None


async def _strip_auth(request: httpx.Request) -> None:
    request.headers.pop("Authorization", None)


def make_client(p: Provider, timeout: float) -> AsyncOpenAI:
    http = None if p.api_key else httpx.AsyncClient(event_hooks={"request": [_strip_auth]}, timeout=timeout)
    return AsyncOpenAI(base_url=p.base_url, api_key=p.api_key or "none", timeout=timeout,
                       max_retries=0, http_client=http)


def _has_reasoning(delta) -> bool:
    extra = getattr(delta, "model_extra", None) or {}
    return bool(extra.get("reasoning_content") or extra.get("reasoning"))


class LLM:
    def __init__(self, config: Config, client_factory=None):
        self.config = config
        self._factory = client_factory or (lambda p: make_client(p, config.reply_timeout))
        self._clients: dict[tuple[str, str, str], AsyncOpenAI] = {}

    def client(self, p: Provider):
        cache_key = (p.id, p.base_url, p.api_key or "")
        if cache_key not in self._clients:
            self._clients[cache_key] = self._factory(p)
        return self._clients[cache_key]

    def chain(self, provider_id: str, model: str | None,
              fallback_models: dict[str, str | None] | None = None,
              overrides: dict[str, Provider] | None = None) -> list[tuple[Provider, str]]:
        fallback_models = fallback_models or {}
        overrides = overrides or {}
        out, seen = [], set()
        for pid in [provider_id, *self.config.fallback_chain]:
            p = overrides.get(pid) or self.config.providers.get(pid)
            if not p or pid in seen or not p.available:
                continue
            seen.add(pid)
            if pid == provider_id and model:
                chosen = model
            else:
                chosen = fallback_models.get(pid, p.default_model)
            if chosen:
                out.append((p, chosen))
        return out

    async def stream(self, messages: list[dict], provider_id: str, model: str | None, temperature: float,
                     fallback_models: dict[str, str | None] | None = None,
                     overrides: dict[str, Provider] | None = None) -> AsyncIterator[Chunk]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.config.reply_timeout
        errors = []
        for p, m in self.chain(provider_id, model, fallback_models, overrides):
            remaining = deadline - loop.time()
            if remaining <= 0:
                errors.append("total reply time limit reached")
                break
            first_limit = min(self.config.first_token_timeout, remaining)
            first_deadline = loop.time() + first_limit
            started = False
            resp = None
            try:
                resp = await asyncio.wait_for(self.client(p).chat.completions.create(
                    model=m, messages=messages, temperature=temperature, stream=True,
                    stream_options={"include_usage": True}), first_limit)
                chunks = resp.__aiter__()
                while True:
                    limit = (deadline if started else first_deadline) - loop.time()
                    if limit <= 0:
                        raise asyncio.TimeoutError
                    try:
                        chunk = await asyncio.wait_for(chunks.__anext__(), limit)
                    except StopAsyncIteration:
                        break
                    usage = getattr(chunk, "usage", None)
                    if usage and started:
                        yield Chunk("", p, m, usage.completion_tokens)
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if not started and _has_reasoning(delta):
                        first_deadline = deadline
                    if delta.content:
                        started = True
                        yield Chunk(delta.content, p, m)
                if started:
                    return
                errors.append(f"{p.name}: empty response")
            except asyncio.TimeoutError:
                if started:
                    raise ReplyTimeout(f"reply exceeded {self.config.reply_timeout:.0f}s")
                log.warning("provider %s: no output in %.0fs", p.id, first_limit)
                errors.append(f"{p.name}: timed out")
            except RETRYABLE as e:
                if started:
                    raise
                log.warning("provider %s failed: %s", p.id, e)
                errors.append(f"{p.name}: {type(e).__name__}")
            finally:
                if resp is not None and hasattr(resp, "close"):
                    try:
                        await resp.close()
                    except Exception:
                        pass
        raise AllProvidersFailed("; ".join(errors) or "no provider configured (add a key with /provider)")
