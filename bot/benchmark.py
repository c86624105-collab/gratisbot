from __future__ import annotations

import asyncio
import json
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Awaitable, Callable

import openai

from .catalog import Catalog, ModelInfo
from .config import Config, Provider

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return re.sub(r"^```\w*\n?|```$", "", text.strip(), flags=re.M).strip()


def _numbers(text: str) -> list[str]:
    return re.findall(r"-?\d+", _clean(text))


def check_math(text: str) -> bool:
    return _numbers(text)[-1:] == ["391"]


def check_logic(text: str) -> bool:
    return _clean(text).lower().strip(" .!*").startswith("yes")


def check_format(text: str) -> bool:
    try:
        return json.loads(_clean(text)) == {"status": "ok", "count": 3}
    except ValueError:
        return False


def check_code(text: str) -> bool:
    return _clean(text).strip("` \n") == "4"


def check_tool(message) -> bool:
    calls = getattr(message, "tool_calls", None) or []
    if not calls or calls[0].function.name != "get_weather":
        return False
    try:
        return "paris" in json.loads(calls[0].function.arguments or "{}").get("city", "").lower()
    except ValueError:
        return False


TESTS = [
    ("math", "What is 17 * 23? Reply with only the number.", check_math),
    ("logic", "All bloops are razzies and all razzies are lazzies. Are all bloops lazzies? "
              "Answer with only yes or no.", check_logic),
    ("format", 'Reply with exactly this JSON and nothing else: {"status": "ok", "count": 3}', check_format),
    ("code", "What does this Python code print? print(len([x for x in range(10) if x % 3 == 0])) "
             "Reply with only the output.", check_code),
]
TOOL_PROMPT = "What is the weather in Paris right now? Use the get_weather tool."


@dataclass
class CheckResult:
    name: str
    passed: bool = False
    error: str | None = None
    ttft: float | None = None
    latency: float | None = None
    tps: float | None = None


@dataclass
class ModelResult:
    provider: str
    model: str
    tests: list[CheckResult] = field(default_factory=list)
    score: float = 0.0
    status: str = "ok"
    accuracy: float = 0.0
    reliability: float = 0.0
    ttft: float | None = None
    tps: float | None = None
    latency: float | None = None


def clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def speed_score(ttft: float | None, tps: float | None) -> float | None:
    parts = []
    if ttft is not None:
        parts.append(clamp(1 - (ttft - 1) / 14))
    if tps is not None:
        parts.append(clamp(tps / 100))
    return sum(parts) / len(parts) if parts else None


def summarize(result: ModelResult) -> ModelResult:
    tests = result.tests
    ok = [t for t in tests if t.error is None]
    result.accuracy = sum(t.passed for t in tests) / len(tests) if tests else 0.0
    result.reliability = len(ok) / len(tests) if tests else 0.0
    ttfts = [t.ttft for t in ok if t.ttft is not None]
    tpss = [t.tps for t in ok if t.tps is not None]
    latencies = [t.latency for t in ok if t.latency is not None]
    result.ttft = statistics.median(ttfts) if ttfts else None
    result.tps = statistics.mean(tpss) if tpss else None
    result.latency = statistics.mean(latencies) if latencies else None
    if not ok:
        errors = {t.error for t in tests}
        result.status = "timeout" if errors == {"timeout"} else "failed"
        result.score = 0.0
        return result
    result.status = "ok" if len(ok) == len(tests) else "partial"
    speed = speed_score(result.ttft, result.tps) or 0.0
    result.score = round(100 * (0.6 * result.accuracy + 0.2 * speed + 0.2 * result.reliability), 1)
    return result


class Pacer:
    def __init__(self, rpm: float | None):
        self.interval = 60 / rpm if rpm else 0
        self.next_at = 0.0
        self.lock = asyncio.Lock()

    async def wait(self) -> None:
        if not self.interval:
            return
        async with self.lock:
            delay = self.next_at - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self.next_at = time.monotonic() + self.interval


def _error_name(e: Exception) -> str:
    if isinstance(e, asyncio.TimeoutError):
        return "timeout"
    if isinstance(e, openai.RateLimitError):
        return "rate-limited"
    if isinstance(e, openai.APIStatusError):
        return f"HTTP {e.status_code}"
    return type(e).__name__


def _has_reasoning(delta) -> bool:
    extra = getattr(delta, "model_extra", None) or {}
    return bool(extra.get("reasoning_content") or extra.get("reasoning"))


class Benchmark:
    def __init__(self, config: Config, catalog: Catalog, llm, storage):
        self.cfg = config
        self.catalog = catalog
        self.llm = llm
        self.storage = storage
        self.running = False

    async def candidates(self, limit: int, providers: list[Provider] | None = None) -> list[tuple[Provider, ModelInfo]]:
        previous = {(r["provider"], r["model"]): r["score"] for r in (self.storage.get_benchmark() or {}).get("results", [])}
        pools = []
        for p in (self.cfg.available_providers() if providers is None else providers):
            models = [m for m in (await self.catalog.models(p)).models if m.free]
            models.sort(key=lambda m: (m.id != p.default_model, -previous.get((p.id, m.id), -1), m.id.lower()))
            if models:
                pools.append([(p, m) for m in models])
        ordered = []
        while pools and len(ordered) < limit:
            for pool in list(pools):
                ordered.append(pool.pop(0))
                if not pool:
                    pools.remove(pool)
                if len(ordered) >= limit:
                    break
        return ordered

    async def _stream_test(self, p: Provider, model: str, name: str, prompt: str, check) -> CheckResult:
        result = CheckResult(name)
        start = time.monotonic()
        first_any = first_text = None
        text, tokens, saw_reasoning = "", None, False
        stream = await self.llm.client(p).chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=1024,
            stream=True, stream_options={"include_usage": True})
        try:
            async for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage and usage.completion_tokens:
                    tokens = usage.completion_tokens
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                now = time.monotonic()
                if _has_reasoning(delta):
                    saw_reasoning = True
                if delta.content or _has_reasoning(delta):
                    first_any = first_any or now
                if delta.content:
                    first_text = first_text or now
                    text += delta.content
        finally:
            if hasattr(stream, "close"):
                await stream.close()
        end = time.monotonic()
        result.latency = end - start
        result.ttft = first_text - start if first_text else None
        hidden_reasoning = not saw_reasoning and tokens and tokens > 3 * (len(text) / 4 + 1)
        generation_start = start if hidden_reasoning else first_any
        if tokens and generation_start and end - generation_start > 0.05:
            result.tps = tokens / (end - generation_start)
        result.passed = bool(text) and check(text)
        if not text:
            result.error = "empty"
        return result

    async def _tool_test(self, p: Provider, model: str) -> CheckResult:
        result = CheckResult("tools")
        start = time.monotonic()
        resp = await self.llm.client(p).chat.completions.create(
            model=model, messages=[{"role": "user", "content": TOOL_PROMPT}], tools=[WEATHER_TOOL],
            temperature=0, max_tokens=512)
        result.latency = time.monotonic() - start
        result.passed = bool(resp.choices) and check_tool(resp.choices[0].message)
        return result

    async def run_model(self, p: Provider, info: ModelInfo, pacer: Pacer) -> ModelResult:
        result = ModelResult(p.id, info.id)
        plan = [(n, prompt, check) for n, prompt, check in TESTS]
        if info.tools:
            plan.append(("tools", TOOL_PROMPT, None))
        for name, prompt, check in plan:
            await pacer.wait()
            try:
                coro = self._tool_test(p, info.id) if name == "tools" else self._stream_test(p, info.id, name, prompt, check)
                result.tests.append(await asyncio.wait_for(coro, self.cfg.benchmark_timeout))
            except Exception as e:
                result.tests.append(CheckResult(name, error=_error_name(e)))
                if isinstance(e, openai.NotFoundError) or (isinstance(e, openai.APIStatusError) and e.status_code in (401, 403)):
                    break
        summarize(result)
        if result.tps:
            self.storage.record_tps(p.id, info.id, result.tps)
        return result

    async def run(self, limit: int | None = None,
                  progress: Callable[[int, int, ModelResult], Awaitable[None]] | None = None,
                  providers: list[Provider] | None = None) -> dict:
        if self.running:
            raise RuntimeError("a benchmark is already running")
        self.running = True
        try:
            targets = await self.candidates(limit or self.cfg.benchmark_max_models, providers)
            semaphores = {p.id: asyncio.Semaphore(self.cfg.benchmark_concurrency) for p, _ in targets}
            pacers = {p.id: Pacer(p.benchmark_rpm) for p, _ in targets}
            deadline = time.monotonic() + self.cfg.benchmark_max_seconds
            results: list[ModelResult] = []

            async def one(p: Provider, info: ModelInfo) -> None:
                async with semaphores[p.id]:
                    if time.monotonic() > deadline:
                        result = ModelResult(p.id, info.id, status="skipped")
                    else:
                        result = await self.run_model(p, info, pacers[p.id])
                results.append(result)
                if progress:
                    await progress(len(results), len(targets), result)

            await asyncio.gather(*(one(p, info) for p, info in targets))
            results.sort(key=lambda r: (-r.score, r.model.lower()))
            run = {"created_at": time.time(), "results": [asdict(r) for r in results]}
            self.storage.set_benchmark(run)
            return run
        finally:
            self.running = False
