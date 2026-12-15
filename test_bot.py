import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest
import yaml

from bot.catalog import Catalog, ModelInfo, age_text, describe, free_alternative, model_status
from bot.config import Config, load_providers
from bot.formatting import md_to_html, split_text
from bot.handlers import Bot, format_info, model_label
from bot.llm import LLM, AllProvidersFailed, ReplyTimeout
from bot.storage import SQLiteStorage, UpstashStorage


def make_cfg(**env):
    data = yaml.safe_load(open("providers.yaml"))
    return Config(token="x", providers=load_providers(data, env), fallback_chain=data["fallback_chain"],
                  personas=data["personas"], default_provider="groq")


def chunk(text, usage=None):
    return NS(choices=[NS(delta=NS(content=text, model_extra={}))] if text is not None else [], usage=usage)


class FakeStream:
    def __init__(self, parts, tokens=None, delay=0):
        self.parts, self.tokens, self.delay = parts, tokens, delay

    def __aiter__(self):
        async def gen():
            for p in self.parts:
                yield chunk(p)
                await asyncio.sleep(self.delay)
            if self.tokens:
                yield chunk(None, NS(completion_tokens=self.tokens))
        return gen()


class SlowStream:
    def __aiter__(self):
        async def gen():
            await asyncio.sleep(3600)
            yield chunk("never")
        return gen()


class EndlessStream:
    def __aiter__(self):
        async def gen():
            while True:
                await asyncio.sleep(0.05)
                yield chunk("x")
        return gen()


def rate_limit():
    request = httpx.Request("POST", "http://x")
    return openai.RateLimitError("429", response=httpx.Response(429, request=request), body=None)


def fake_client(behaviour, models=()):
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=behaviour)
    client.models.list = AsyncMock(return_value=NS(data=[NS(model_dump=lambda m=m: m) for m in models]))
    return client


async def collect(llm, provider_id):
    return [(c.text, c.provider.id) async for c in llm.stream([{"role": "user", "content": "hi"}],
                                                               provider_id, None, 0.5) if c.text]


def test_presets_present():
    want = {"nim", "aihubmix", "zai", "openrouter", "groq", "gemini", "llm7", "mistral", "ovh",
            "tokenharbor", "freeinference", "ollama", "custom"}
    assert want <= set(yaml.safe_load(open("providers.yaml"))["providers"])


def test_custom_provider_from_env():
    p = make_cfg(CUSTOM_BASE_URL="http://localhost:1234/v1", CUSTOM_MODEL="m1").providers["custom"]
    assert p.base_url == "http://localhost:1234/v1" and p.default_model == "m1" and p.available


def test_storage_roundtrip():
    s = SQLiteStorage(":memory:")
    s.set_setting(1, provider="nim", temperature=0.2, model_filter="all")
    assert s.get_settings(1)["provider"] == "nim" and s.get_settings(1)["model_filter"] == "all"
    for i in range(5):
        s.add_message(10, 1, "user", f"m{i}")
    assert [m["content"] for m in s.history(10, 1, 3)] == ["m2", "m3", "m4"]
    s.clear_history(10, 1)
    assert s.history(10, 1, 3) == []
    s.allow(5)
    assert 5 in s.allowed_ids()
    s.deny(5)
    assert not s.allowed_ids()


def test_tps_rolling_average():
    s = SQLiteStorage(":memory:")
    assert s.get_tps("p", "m") is None
    s.record_tps("p", "m", 10)
    s.record_tps("p", "m", 20)
    assert s.get_tps("p", "m") == (15, 2)


class FakeUpstash:
    def __init__(self):
        self.data = {}

    def post(self, url, json):
        cmd, *args = json
        d = self.data
        result = None
        if cmd == "HSET":
            d.setdefault(args[0], {})[args[1]] = args[2]
        elif cmd == "HGET":
            result = d.get(args[0], {}).get(args[1])
        elif cmd == "HGETALL":
            result = [x for kv in d.get(args[0], {}).items() for x in kv]
        elif cmd == "HDEL":
            d.get(args[0], {}).pop(args[1], None)
        elif cmd == "DEL":
            d.pop(args[0], None)
        elif cmd == "RPUSH":
            d.setdefault(args[0], []).append(args[1])
        elif cmd == "LTRIM":
            d[args[0]] = d[args[0]][int(args[1]):] if int(args[1]) < 0 else d[args[0]]
        elif cmd == "LRANGE":
            result = d.get(args[0], [])[int(args[1]):]
        elif cmd == "SADD":
            d.setdefault(args[0], set()).add(args[1])
        elif cmd == "SREM":
            d.get(args[0], set()).discard(args[1])
        elif cmd == "SET":
            d[args[0]] = args[1]
        elif cmd == "GET":
            result = d.get(args[0])
        elif cmd == "SMEMBERS":
            result = list(d.get(args[0], set()))
        return NS(raise_for_status=lambda: None, json=lambda: {"result": result})


def test_upstash_storage():
    s = UpstashStorage("https://x", "t", client=FakeUpstash())
    s.set_setting(1, provider="nim", temperature=0.5)
    assert s.get_settings(1)["temperature"] == 0.5
    s.set_setting(1, provider=None)
    assert s.get_settings(1)["provider"] is None
    for i in range(3):
        s.add_message(1, 1, "user", str(i))
    assert [m["content"] for m in s.history(1, 1, 2)] == ["1", "2"]
    s.allow(7)
    assert s.allowed_ids() == {7}
    s.record_tps("p", "m", 8)
    assert s.get_tps("p", "m") == (8, 1)
    s.set_catalog("openrouter", 100.0, [{"id": "a"}])
    assert s.get_catalog("openrouter") == (100.0, [{"id": "a"}])


def test_markdown_safe():
    h = md_to_html("**bold** <script> & `a<b` \n```python\nx = 1 < 2\n```")
    assert "<b>bold</b>" in h and "&lt;script&gt;" in h and "<code>a&lt;b</code>" in h
    assert '<pre><code class="language-python">x = 1 &lt; 2</code></pre>' in h


def test_split_long_and_fences():
    text = "```py\n" + "\n".join(f"line {i}" for i in range(2000)) + "\n```"
    chunks = split_text(text, 1000)
    assert len(chunks) > 1 and all(len(c) <= 1100 for c in chunks)
    assert all(c.count("```") % 2 == 0 for c in chunks)


def test_free_tagging_openrouter():
    p = make_cfg(OPENROUTER_API_KEY="k").providers["openrouter"]
    free = describe(p, {"id": "a/b", "pricing": {"prompt": "0", "completion": "0"},
                        "context_length": 1000, "supported_parameters": ["tools"]})
    paid = describe(p, {"id": "a/c", "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                        "supported_parameters": ["temperature"]})
    suffix = describe(p, {"id": "a/d:free", "pricing": {"prompt": "x", "completion": "y"}})
    assert (free.free, free.context, free.tools) == (True, 1000, True)
    assert (paid.free, paid.tools, paid.context) == (False, False, None)
    assert suffix.free is True


def test_free_tagging_providers():
    cfg = make_cfg(NVIDIA_API_KEY="n", MISTRAL_API_KEY="m", OVH_API_KEY="o")
    assert describe(cfg.providers["nim"], {"id": "x"}).free is True
    mistral = describe(cfg.providers["mistral"], {"id": "m", "max_context_length": 32000,
                                                  "capabilities": {"function_calling": True}})
    assert (mistral.free, mistral.context, mistral.tools) == (True, 32000, True)
    assert describe(cfg.providers["ovh"], {"id": "x"}).free is False
    keyless = make_cfg().providers
    assert describe(keyless["ovh"], {"id": "x"}).free is True
    assert describe(keyless["llm7"], {"id": "a", "tier": "turbo"}).free is True
    assert describe(keyless["llm7"], {"id": "b", "tier": "pro"}).free is False
    assert describe(keyless["gemini"], {"id": "g"}).free is None
    assert describe(keyless["zai"], {"id": "glm-4.5-flash"}).free is True


def test_model_meta_override():
    cfg = make_cfg(NVIDIA_API_KEY="n")
    p = cfg.providers["nim"]
    p.model_meta = {"x": {"free": False, "context": 4096, "tools": True}}
    info = describe(p, {"id": "x"})
    assert (info.free, info.context, info.tools) == (False, 4096, True)


async def test_catalog_filters_and_sorts():
    cfg = make_cfg(OPENROUTER_API_KEY="k")
    models = [{"id": "z/paid", "pricing": {"prompt": "1", "completion": "1"}},
              {"id": "a/embed-model", "pricing": {"prompt": "0", "completion": "0"}},
              {"id": "m/free", "pricing": {"prompt": "0", "completion": "0"}},
              {"id": "img", "architecture": {"output_modalities": ["image"]}}]
    llm = LLM(cfg, client_factory=lambda p: fake_client(None, models))
    ids = [m.id for m in (await Catalog(llm, SQLiteStorage(":memory:")).models(cfg.providers["openrouter"])).models]
    assert ids[0] == "m/free" and "a/embed-model" not in ids and "img" not in ids and "z/paid" in ids


def test_info_display():
    unknown = format_info(ModelInfo("m"), None)
    assert "Context: unknown" in unknown and "Speed: n/a" in unknown and "Tools: unknown" in unknown
    known = format_info(ModelInfo("m", free=True, context=131072, tools=True), (42.25, 3), "rate-limited")
    assert "131,072 tokens" in known and "42.2 tokens/s (avg of 3)" in known
    assert "Tools: yes" in known and "Free: yes (rate-limited)" in known
    assert model_label(ModelInfo("m", free=True), True) == "✅ 🆓 m"
    assert model_label(ModelInfo("m", free=False), False) == "m"


async def test_fallback_on_rate_limit():
    cfg = make_cfg(GROQ_API_KEY="g", NVIDIA_API_KEY="n")
    clients = {"groq": fake_client(rate_limit()), "nim": fake_client(lambda **k: FakeStream(["he", "llo"]))}
    llm = LLM(cfg, client_factory=lambda p: clients.get(p.id) or fake_client(rate_limit()))
    out = await collect(llm, "groq")
    assert "".join(t for t, _ in out) == "hello" and out[0][1] == "nim"


async def test_all_fail():
    llm = LLM(make_cfg(GROQ_API_KEY="g"), client_factory=lambda p: fake_client(rate_limit()))
    with pytest.raises(AllProvidersFailed):
        await collect(llm, "groq")


async def test_first_token_timeout_falls_back():
    cfg = make_cfg(GROQ_API_KEY="g", NVIDIA_API_KEY="n")
    cfg.first_token_timeout = 0.2
    clients = {"groq": fake_client(lambda **k: SlowStream()), "nim": fake_client(lambda **k: FakeStream(["fast"]))}
    llm = LLM(cfg, client_factory=lambda p: clients.get(p.id) or fake_client(rate_limit()))
    start = time.monotonic()
    assert await collect(llm, "groq") == [("fast", "nim")]
    assert time.monotonic() - start < 2


async def test_total_reply_cap():
    cfg = make_cfg(GROQ_API_KEY="g")
    cfg.reply_timeout = 0.5
    llm = LLM(cfg, client_factory=lambda p: fake_client(lambda **k: EndlessStream()))
    with pytest.raises(ReplyTimeout):
        await collect(llm, "groq")


def test_real_client_settings():
    cfg = make_cfg(GROQ_API_KEY="g")
    client = LLM(cfg).client(cfg.providers["groq"])
    assert client.max_retries == 0 and client.timeout == cfg.reply_timeout


def make_update(text, chat_type="private", reply_to=None):
    sent = MagicMock()
    sent.edit_text = AsyncMock()
    message = MagicMock(text=text, caption=None, reply_to_message=reply_to)
    message.reply_text = AsyncMock(return_value=sent)
    message.delete = AsyncMock()
    chat = MagicMock(id=100, type=chat_type)
    chat.send_action = AsyncMock()
    chat.send_message = AsyncMock(return_value=sent)
    update = MagicMock(effective_message=message, effective_chat=chat, effective_user=NS(id=1), callback_query=None)
    return update, sent


def make_callback(data):
    query = MagicMock(data=data)
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    chat = MagicMock(id=100, type="private")
    chat.send_action = AsyncMock()
    chat.send_message = AsyncMock()
    update = MagicMock(callback_query=query, effective_chat=chat, effective_user=NS(id=1),
                       effective_message=None)
    return update, query


def make_ctx():
    return MagicMock(bot=NS(username="mybot", id=999), args=[])


def make_bot(behaviour, models=(), **env):
    cfg = make_cfg(GROQ_API_KEY="g", **env)
    return Bot(cfg, SQLiteStorage(":memory:"), LLM(cfg, client_factory=lambda p: fake_client(behaviour, models)))


async def test_chat_records_memory_and_tps():
    bot = make_bot(lambda **k: FakeStream(["**Hi** ", "there"], tokens=30, delay=0.15))
    update, sent = make_update("hello")
    await bot.on_message(update, make_ctx())
    assert "<b>Hi</b> there" in sent.edit_text.call_args_list[-1].args[0]
    assert len(bot.db.history(100, 1, 10)) == 2
    assert bot.db.get_tps("groq", "llama-3.3-70b-versatile")[1] == 1


async def test_settings_page_shows_model_info():
    models = [{"id": "llama-3.3-70b-versatile", "context_window": 131072}]
    bot = make_bot(None, models)
    text = await bot.settings_text(1)
    assert "Context: 131,072 tokens" in text and "Speed: n/a" in text and "Tools: unknown" in text
    assert "Free: yes (free plan, rate-limited)" in text
    bot.db.record_tps("groq", "llama-3.3-70b-versatile", 55.0)
    assert "55.0 tokens/s" in await bot.settings_text(1)


async def test_model_menu_free_filter():
    models = [{"id": "p1", "pricing": {"prompt": "1", "completion": "1"}},
              {"id": "f1:free", "pricing": {"prompt": "0", "completion": "0"}}]
    bot = make_bot(None, models, OPENROUTER_API_KEY="k")
    bot.db.set_setting(1, provider="openrouter")
    visible, mode = await bot.visible_models(1)
    assert mode == "free" and "p1" not in [m.id for m in visible] and all(m.free for m in visible)
    bot.db.set_setting(1, model_filter="all")
    visible, _ = await bot.visible_models(1)
    assert [m.id for m in visible] == ["f1:free", "p1"]


async def test_group_requires_mention():
    bot = make_bot(lambda **k: FakeStream(["ok"]))
    update, _ = make_update("hello all", chat_type="group")
    await bot.on_message(update, make_ctx())
    update.effective_message.reply_text.assert_not_called()
    update, _ = make_update("@mybot hello", chat_type="group")
    await bot.on_message(update, make_ctx())
    update.effective_message.reply_text.assert_called()


async def test_allowlist():
    bot = make_bot(None)
    bot.cfg.allowed_ids = {42}
    assert not bot.is_allowed(1) and bot.is_allowed(42)
    bot.db.allow(1)
    assert bot.is_allowed(1)


async def test_custom_persona_flow():
    bot = make_bot(None)
    bot.db.set_setting(1, pending="persona")
    update, _ = make_update("You are a pirate chef")
    await bot.on_message(update, make_ctx())
    s = bot.settings(1)
    assert s["persona"] == "custom" and s["system_prompt"] == "You are a pirate chef" and not s["pending"]


class Listing:
    def __init__(self, models):
        self.models = models
        self.fail = False
        self.calls = 0

    def client(self):
        listing = self

        async def list_models():
            listing.calls += 1
            if listing.fail:
                raise httpx.ConnectError("down")
            return NS(data=[NS(model_dump=lambda m=m: m) for m in listing.models])

        c = MagicMock()
        c.models.list = list_models
        c.chat.completions.create = AsyncMock(side_effect=lambda **k: FakeStream(["reply"]))
        return c


def free(model_id):
    return {"id": model_id, "pricing": {"prompt": "0", "completion": "0"}}


def paid(model_id):
    return {"id": model_id, "pricing": {"prompt": "0.000001", "completion": "0.000001"}}


def listing_bot(models, ttl=3600, **env):
    listing = Listing(models)
    cfg = make_cfg(OPENROUTER_API_KEY="k", **env)
    cfg.model_cache_ttl = ttl
    cfg.fallback_chain = []
    client = listing.client()
    bot = Bot(cfg, SQLiteStorage(":memory:"), LLM(cfg, client_factory=lambda p: client))
    bot.db.set_setting(1, provider="openrouter", model="promo")
    return bot, listing, cfg.providers["openrouter"]


async def test_cache_ttl_and_storage():
    bot, listing, p = listing_bot([free("promo:free")])
    await bot.catalog.models(p)
    await bot.catalog.models(p)
    assert listing.calls == 1
    assert bot.db.get_catalog("openrouter")[1][0]["id"] == "promo:free"
    bot.catalog.ttl = 0
    await bot.catalog.models(p)
    assert listing.calls == 2


async def test_promos_appear_and_disappear():
    bot, listing, p = listing_bot([free("promo:free"), paid("x")])
    await bot.catalog.models(p)
    listing.models = [paid("promo"), free("new:free"), paid("x")]
    _, change = await bot.catalog.refresh(p)
    assert change.added_free == ["new:free"] and change.removed_free == ["promo:free"]
    assert bot.catalog.cached(p).find("promo:free") is None


async def test_rule_based_models_vanish_when_unlisted():
    listing = Listing([{"id": "a"}, {"id": "b"}])
    cfg = make_cfg(NVIDIA_API_KEY="n")
    llm = LLM(cfg, client_factory=lambda p: listing.client())
    catalog = Catalog(llm, SQLiteStorage(":memory:"))
    p = cfg.providers["nim"]
    assert {m.id for m in (await catalog.models(p)).models} == {"a", "b"}
    listing.models = [{"id": "a"}]
    models, change = await catalog.refresh(p)
    assert [m.id for m in models.models] == ["a"] and change.removed_free == ["b"]
    assert model_status(models, "b") == "missing" and model_status(models, "a") == "ok"


async def test_failed_fetch_keeps_last_good_list():
    bot, listing, p = listing_bot([free("promo:free")])
    await bot.catalog.models(p)
    listing.fail = True
    models, change = await bot.catalog.refresh(p)
    assert change.error == "ConnectError" and models.find("promo:free") and models.error
    text = await bot.settings_text(1)
    assert "refresh failed: ConnectError, showing last good list" in text and "updated just now" in text


def test_age_text():
    assert age_text(None) == "never"
    assert age_text(1000, now=1030) == "just now"
    assert age_text(0, now=600) == "10 min ago"
    assert age_text(0, now=7200) == "2 h ago"
    assert age_text(0, now=86400 * 3) == "3 days ago"


async def test_warns_instead_of_billing_when_model_turns_paid():
    bot, listing, p = listing_bot([free("promo"), free("other:free")])
    listing.models = [paid("promo"), free("other:free")]
    update, _ = make_update("hello")
    await bot.on_message(update, make_ctx())
    reply = update.effective_message.reply_text.call_args
    assert "is not free" in reply.args[0] and "not sent" in reply.args[0]
    buttons = [b.callback_data for row in reply.kwargs["reply_markup"].inline_keyboard for b in row]
    assert buttons == ["fix:switch", "fix:keep"]
    assert bot.db.history(100, 1, 10) == []


async def test_missing_model_warning_and_switch():
    bot, listing, p = listing_bot([free("other:free")])
    text = await bot.settings_text(1)
    assert "no longer listed" in text and "other:free" in text
    assert free_alternative(p, bot.catalog.cached(p)) == "other:free"
    query = MagicMock(data="fix:switch")
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    update = MagicMock(callback_query=query, effective_user=NS(id=1))
    await bot.on_callback(update, make_ctx())
    assert bot.settings(1)["model"] == "other:free"


async def test_keep_acknowledges_paid_model():
    bot, listing, p = listing_bot([paid("promo")])
    bot.db.set_setting(1, model_ack="promo")
    update, sent = make_update("hello")
    await bot.on_message(update, make_ctx())
    assert "reply" in sent.edit_text.call_args_list[-1].args[0]


async def test_fallback_skips_models_that_turned_paid():
    bot, listing, p = listing_bot([free("alt:free")])
    bot.cfg.fallback_chain = ["openrouter"]
    await bot.catalog.models(p)
    assert bot.fallback_models("nim")["openrouter"] == "alt:free"
    listing.models = [paid("other")]
    await bot.catalog.refresh(p)
    assert bot.fallback_models("nim")["openrouter"] is None
    assert [pp.id for pp, _ in bot.llm.chain("openrouter", "m", {"openrouter": None})] == ["openrouter"]


async def test_refresh_command_admin_only_and_reports():
    bot, listing, p = listing_bot([free("promo:free")])
    update, _ = make_update("/refresh")
    await bot.cmd_refresh(update, make_ctx())
    assert update.effective_message.reply_text.call_args.args[0] == "Admins only."
    bot.cfg.admin_ids = {1}
    update, _ = make_update("/refresh")
    await bot.cmd_refresh(update, make_ctx())
    text = update.effective_message.reply_text.call_args.args[0]
    assert "OpenRouter: 1 chat models" in text
    listing.models = [free("promo:free"), free("brand:free")]
    update, _ = make_update("/refresh")
    await bot.cmd_refresh(update, make_ctx())
    assert "new free: brand:free" in update.effective_message.reply_text.call_args.args[0]


from bot.benchmark import (ModelResult, CheckResult, check_code, check_format, check_logic, check_math,
                           check_tool, speed_score, summarize)
from bot.handlers import bench_table


ANSWERS = {"17 * 23": "391", "bloops": "Yes", "JSON": '{"status": "ok", "count": 3}', "Python": "4"}


def answer_for(messages, wrong=False):
    prompt = messages[0]["content"]
    text = next(a for k, a in ANSWERS.items() if k in prompt)
    return "nope" if wrong else text


def bench_client(wrong=False, fail=False, tool_ok=True, models=()):
    async def create(**kwargs):
        if fail:
            raise rate_limit()
        if kwargs.get("tools"):
            call = NS(function=NS(name="get_weather", arguments='{"city": "Paris"}'))
            return NS(choices=[NS(message=NS(tool_calls=[call] if tool_ok else None, content=""))])
        return FakeStream([answer_for(kwargs["messages"], wrong)], tokens=20, delay=0.06)

    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=create)
    client.models.list = AsyncMock(return_value=NS(data=[NS(model_dump=lambda m=m: m) for m in models]))
    return client


def test_answer_checks():
    assert check_math("The answer is 391") and not check_math("392")
    assert check_logic("Yes.") and not check_logic("No")
    assert check_format('```json\n{"status": "ok", "count": 3}\n```') and not check_format('{"status": "ok"}')
    assert check_code("4") and check_code("<think>hmm 5</think>4") and not check_code("3")
    good = NS(tool_calls=[NS(function=NS(name="get_weather", arguments='{"city": "Paris, FR"}'))])
    assert check_tool(good) and not check_tool(NS(tool_calls=None))


def test_score_formula():
    assert speed_score(None, None) is None
    assert speed_score(1, 100) == 1.0 and speed_score(15, 0) == 0.0
    perfect = summarize(ModelResult("p", "m", [CheckResult("a", True, ttft=1, latency=1, tps=100)] * 4))
    assert perfect.score == 100.0 and perfect.status == "ok"
    half = summarize(ModelResult("p", "m", [CheckResult("a", True, ttft=8, latency=8, tps=50),
                                            CheckResult("b", False, error="timeout")]))
    assert half.status == "partial" and half.accuracy == 0.5 and half.reliability == 0.5
    assert half.score == round(100 * (0.6 * 0.5 + 0.2 * ((0.5 + 0.5) / 2) + 0.2 * 0.5), 1)
    dead = summarize(ModelResult("p", "m", [CheckResult("a", error="timeout")] * 2))
    assert dead.status == "timeout" and dead.score == 0 and dead.ttft is None


def bench_bot(clients, models, **env):
    cfg = make_cfg(**env)
    cfg.fallback_chain = []
    bot = Bot(cfg, SQLiteStorage(":memory:"), LLM(cfg, client_factory=lambda p: clients[p.id]))
    for pid, raws in models.items():
        bot.db.set_catalog(pid, time.time(), raws)
    for p in cfg.providers.values():
        p.benchmark_rpm = None
        p.key_optional = False
    return bot


async def test_benchmark_run_ranks_and_records():
    clients = {"openrouter": bench_client(), "mistral": bench_client(wrong=True), "nim": bench_client(fail=True)}
    models = {"openrouter": [{**free("good:free"), "supported_parameters": ["tools"]}, paid("paid")],
              "mistral": [{"id": "m1"}], "nim": [{"id": "n1"}]}
    bot = bench_bot(clients, models, OPENROUTER_API_KEY="k", MISTRAL_API_KEY="m", NVIDIA_API_KEY="n")
    seen = []

    async def progress(done, total, result):
        seen.append((done, total))

    run = await bot.benchmark.run(limit=10, progress=progress)
    results = {r["model"]: r for r in run["results"]}
    assert set(results) == {"good:free", "m1", "n1"} and seen[-1] == (3, 3)
    assert run["results"][0]["model"] == "good:free" and results["good:free"]["accuracy"] == 1.0
    assert len(results["good:free"]["tests"]) == 5 and results["m1"]["accuracy"] == 0
    assert results["n1"]["status"] == "failed" and results["n1"]["score"] == 0
    assert results["n1"]["tests"][0]["error"] == "rate-limited"
    assert bot.db.get_benchmark()["created_at"] == run["created_at"]
    assert bot.db.get_tps("openrouter", "good:free") is not None


async def test_benchmark_cap_round_robin_defaults_first():
    clients = {"openrouter": bench_client(), "mistral": bench_client()}
    models = {"openrouter": [free(f"m{i}:free") for i in range(5)] + [free("nvidia/nemotron-3-super-120b-a12b:free")],
              "mistral": [{"id": "ministral-14b-latest"}, {"id": "a"}]}
    bot = bench_bot(clients, models, OPENROUTER_API_KEY="k", MISTRAL_API_KEY="m")
    picked = [(p.id, m.id) for p, m in await bot.benchmark.candidates(3)]
    assert picked[:2] == [("openrouter", "nvidia/nemotron-3-super-120b-a12b:free"), ("mistral", "ministral-14b-latest")]
    assert len(picked) == 3


async def test_benchmark_table_and_use_button():
    clients = {"openrouter": bench_client()}
    bot = bench_bot(clients, {"openrouter": [free("good:free")]}, OPENROUTER_API_KEY="k")
    bot.cfg.admin_ids = {1}
    run = await bot.benchmark.run()
    table = bench_table(run, "all", 0)
    assert "good:free" in table and "Score = 60% accuracy" in table and "100%" in table
    keyboard = bot.bench_keyboard(run, "all", 0)
    data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert "bench:use:all:0" in data and "bench:run" in data and "bench:page:openrouter:0" in data
    query = MagicMock(data="bench:use:all:0")
    query.answer = AsyncMock()
    chat = MagicMock()
    chat.send_message = AsyncMock()
    update = MagicMock(callback_query=query, effective_user=NS(id=1), effective_chat=chat)
    await bot.on_callback(update, make_ctx())
    assert bot.settings(1)["provider"] == "openrouter" and bot.settings(1)["model"] == "good:free"


async def test_benchmark_access_and_cooldown():
    bot = bench_bot({"openrouter": bench_client()}, {"openrouter": [free("good:free")]}, OPENROUTER_API_KEY="k")
    update, _ = make_update("/benchmark")
    await bot.cmd_benchmark(update, make_ctx())
    assert "limited to admins" in update.effective_message.reply_text.call_args.args[0]
    bot.cfg.benchmark_access = "all"
    bot.db.set_benchmark({"created_at": time.time(), "results": []})
    chat = MagicMock()
    chat.send_message = AsyncMock()
    await bot.run_benchmark(MagicMock(effective_chat=chat), make_ctx())
    assert "Please wait" in chat.send_message.call_args.args[0]


async def test_tps_uses_total_time_when_reasoning_is_hidden():
    class HiddenReasoning:
        def __aiter__(self):
            async def gen():
                await asyncio.sleep(0.3)
                yield chunk("391")
                await asyncio.sleep(0.06)
                yield chunk(None, NS(completion_tokens=300))
            return gen()

    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=lambda **k: HiddenReasoning())
    bot = bench_bot({"openrouter": client}, {}, OPENROUTER_API_KEY="k")
    result = await bot.benchmark._stream_test(bot.cfg.providers["openrouter"], "m", "math", "x", check_math)
    assert result.passed and result.tps < 300 / 0.3


def test_user_provider_storage():
    s = SQLiteStorage(":memory:")
    assert s.get_user_provider(1, "nim") is None
    s.set_user_provider(1, "nim", api_key="k1")
    s.set_user_provider(1, "nim", default_model="m1")
    assert s.get_user_provider(1, "nim") == {"api_key": "k1", "base_url": None, "default_model": "m1"}
    assert set(s.user_providers(1)) == {"nim"}
    s.delete_user_provider(1, "nim")
    assert s.user_providers(1) == {}


def test_upstash_user_provider_storage():
    s = UpstashStorage("https://x", "t", client=FakeUpstash())
    s.set_user_provider(1, "nim", api_key="k1", base_url="https://x/v1", default_model="m1")
    assert s.get_user_provider(1, "nim") == {"api_key": "k1", "base_url": "https://x/v1", "default_model": "m1"}
    s.delete_user_provider(1, "nim")
    assert s.user_providers(1) == {}


def test_provider_resolution_prefers_user_key():
    bot = make_bot(None)
    assert bot.resolve_provider(1, "groq").api_key == "g"
    bot.db.set_user_provider(1, "groq", api_key="my-key")
    assert bot.resolve_provider(1, "groq").api_key == "my-key"
    bot.db.delete_user_provider(1, "groq")
    assert bot.resolve_provider(1, "groq").api_key == "g"


def test_llm_client_cache_keeps_keys_separate():
    cfg = make_cfg(NVIDIA_API_KEY="server")
    calls = []

    def factory(p):
        calls.append(p.api_key)
        return fake_client(lambda **k: FakeStream(["ok"]))

    llm = LLM(cfg, client_factory=factory)
    p = cfg.providers["nim"]
    first = llm.client(p)
    assert llm.client(p) is first
    other = llm.client(replace(p, api_key="user-key"))
    assert other is not first and calls == ["server", "user-key"]


async def test_llm_uses_provider_override():
    cfg = make_cfg(NVIDIA_API_KEY="server")

    def factory(p):
        return fake_client(lambda **k: FakeStream([p.api_key or "none"]))

    llm = LLM(cfg, client_factory=factory)
    p = replace(cfg.providers["nim"], api_key="user-key")
    out = [c.text async for c in llm.stream([{"role": "user", "content": "hi"}], "nim", None, 0.5,
                                            overrides={"nim": p})]
    assert out == ["user-key"]


async def test_start_onboarding_then_settings():
    bot = make_bot(None)
    update, _ = make_update("/start")
    await bot.cmd_start(update, make_ctx())
    text = update.effective_message.reply_text.call_args.args[0]
    assert "Welcome" in text
    bot.db.set_setting(1, provider="groq")
    update, _ = make_update("/start")
    await bot.cmd_start(update, make_ctx())
    assert "Settings" in update.effective_message.reply_text.call_args.args[0]


async def test_provider_menu_offers_key_setup():
    bot = make_bot(None)
    update, query = make_callback("provider:nim")
    await bot.on_callback(update, make_ctx())
    text = query.edit_message_text.call_args.args[0]
    buttons = [b for row in query.edit_message_text.call_args.kwargs["reply_markup"].inline_keyboard for b in row]
    assert "NVIDIA NIM" in text and "Paste my key" in str(buttons)
    assert any(b.url == "https://build.nvidia.com" for b in buttons)
    assert any(b.callback_data == "key:paste:nim" for b in buttons)
    assert bot.settings(1)["provider"] != "nim"


async def test_add_key_from_chat_activates_provider():
    models = [{"id": "z-ai/glm-5.3"}]
    bot = make_bot(None, models)
    bot.db.set_setting(1, pending="key:nim")
    update, sent = make_update("nvapi-secret")
    await bot.on_message(update, make_ctx())
    assert bot.db.get_user_provider(1, "nim")["api_key"] == "nvapi-secret"
    assert bot.settings(1)["provider"] == "nim"
    assert bot.settings(1)["model"] == "z-ai/glm-5.3"
    assert bot.settings(1)["pending"] is None
    update.effective_message.delete.assert_awaited()
    assert "is ready" in update.effective_chat.send_message.call_args.args[0]
    assert "nvapi-secret" not in str(bot.settings(1))


async def test_invalid_key_keeps_waiting():
    bot = make_bot(None)
    bot.db.set_setting(1, pending="key:nim")
    update, _ = make_update("not a key")
    await bot.on_message(update, make_ctx())
    assert bot.settings(1)["pending"] == "key:nim"
    assert "does not look like an API key" in update.effective_message.reply_text.call_args.args[0]
    assert bot.db.get_user_provider(1, "nim") is None


async def test_custom_provider_flow_without_key():
    bot = make_bot(None)
    bot.db.set_setting(1, pending="custom:url")
    update, _ = make_update("localhost:1234/v1")
    await bot.on_message(update, make_ctx())
    assert bot.db.get_user_provider(1, "custom_draft")["base_url"] == "http://localhost:1234/v1"
    update, _ = make_update("llama3")
    await bot.on_message(update, make_ctx())
    assert bot.settings(1)["pending"] == "custom:key"
    update, query = make_callback("key:custom:key_skip")
    await bot.on_callback(update, make_ctx())
    saved = bot.db.get_user_provider(1, "custom")
    assert saved == {"api_key": None, "base_url": "http://localhost:1234/v1", "default_model": "llama3"}
    assert bot.settings(1)["provider"] == "custom" and bot.settings(1)["model"] == "llama3"
    assert bot.db.get_user_provider(1, "custom_draft") is None
    assert "is ready" in query.edit_message_text.call_args.args[0]


async def test_keys_command_masks_and_removes():
    bot = make_bot(None)
    bot.db.set_user_provider(1, "nim", api_key="nvapi-secret")
    bot.db.set_setting(1, provider="nim", model="z-ai/glm-5.3")
    update, _ = make_update("/keys")
    await bot.cmd_keys(update, make_ctx())
    text = update.effective_message.reply_text.call_args.args[0]
    assert "••••cret" in text and "nvapi-secret" not in text
    update, query = make_callback("key:remove:nim")
    await bot.on_callback(update, make_ctx())
    assert bot.db.get_user_provider(1, "nim") is None
    assert "No keys saved yet" in query.edit_message_text.call_args.args[0]
    assert bot.settings(1)["provider"] != "nim"


async def test_keys_are_not_accepted_in_groups():
    bot = make_bot(None)
    bot.db.set_setting(1, pending="key:nim")
    update, _ = make_update("@mybot nvapi-secret", chat_type="group")
    await bot.on_message(update, make_ctx())
    assert bot.db.get_user_provider(1, "nim") is None
    assert bot.settings(1)["pending"] is None
    assert "private chat" in update.effective_chat.send_message.call_args.args[0]
