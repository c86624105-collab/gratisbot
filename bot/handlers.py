from __future__ import annotations

import asyncio
import html
import logging
import re
import time
from dataclasses import replace
from urllib.parse import urlsplit

from telegram import InlineKeyboardButton as Button, InlineKeyboardMarkup as Keyboard, Update
from telegram.constants import ChatAction, ChatType, ParseMode
from telegram.error import BadRequest
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters

from .benchmark import Benchmark
from .catalog import Catalog, ModelInfo, ModelList, age_text, describe, free_alternative, model_status
from .config import Config, Provider
from .formatting import LIMIT, md_to_html, split_text
from .llm import LLM, AllProvidersFailed, ReplyTimeout

log = logging.getLogger(__name__)
PAGE_SIZE = 8
TEMPERATURES = [0.0, 0.3, 0.7, 1.0, 1.3]
HISTORY_SIZES = [0, 6, 10, 20, 40]
DRAFT = "custom_draft"
KEY_MAX_LEN = 500
VERIFY_TIMEOUT = 15.0
BACK = [Button("Back", callback_data="menu:main")]

HELP = """<b>AI assistant</b>
Send a message to chat. In groups, mention me or reply to my message.

/start - set up and start
/settings - all settings
/provider - add a provider or API key
/keys - your saved API keys
/model - choose model
/persona - choose persona or write your own
/reset - clear this conversation
/help - this message

/benchmark - compare free models

Admins: /allow &lt;user id&gt;, /deny &lt;user id&gt;, /refresh"""

WELCOME = """<b>Welcome to GratisBot 👋</b>
Chat with free AI models. Several free providers work without a key, and you can add your own in a minute.

<b>Try it now</b>
Send any message, for example: <i>Explain photosynthesis like I'm 10.</i>

<b>Want faster replies or higher limits?</b>
Add your own free API key. It takes about a minute, and I'll show you exactly where to click."""

ABOUT_KEYS = """<b>What is an API key?</b>
An API key is like a password for an AI provider. You create a free account, copy the key, and paste it here.

<b>Good free options</b>
• <b>NVIDIA NIM</b> - free developer access, generous limits
• <b>Groq</b> - very fast free tier
• <b>Google Gemini</b> - free tier with a Google account
• <b>OVHcloud</b> and <b>LLM7.io</b> - work with no key at all

Your key is stored only for your account. Messages containing a key are deleted after I save it."""


def normalize_base_url(raw: str) -> str | None:
    url = raw.strip().rstrip("/")
    if not re.match(r"^https?://", url, re.I):
        local = re.match(r"^(localhost|127\.|0\.0\.0\.0|192\.168\.|10\.)", url, re.I)
        url = ("http://" if local else "https://") + url
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    return url


def yes_no(value: bool | None) -> str:
    return "unknown" if value is None else ("yes" if value else "no")


def format_info(info: ModelInfo, tps: tuple[float, int] | None, free_note: str = "") -> str:
    context = f"{info.context:,} tokens" if info.context else "unknown"
    speed = f"{tps[0]:.1f} tokens/s (avg of {tps[1]})" if tps else "n/a"
    free = yes_no(info.free)
    if info.free and free_note:
        free += f" ({free_note})"
    return (f"Context: {html.escape(context)}\nSpeed: {speed}\n"
            f"Tools: {yes_no(info.tools)}\nFree: {html.escape(free)}")


def list_age(models: ModelList) -> str:
    if not models.live:
        return "Model list: not fetched yet" + (f" (fetch failed: {models.error})" if models.error else "")
    text = f"Model list: updated {age_text(models.fetched_at)}"
    if models.error:
        text += f" (refresh failed: {models.error}, showing last good list)"
    return text


def status_warning(model_id: str, status: str, alternative: str | None) -> str:
    reason = "is not free" if status == "paid" else "is no longer listed by the provider"
    text = f"⚠️ <code>{html.escape(model_id)}</code> {reason}."
    if alternative:
        text += f" Free alternative: <code>{html.escape(alternative)}</code>."
    return text


BENCH_PAGE = 10
STATUS_LABELS = {"failed": "FAIL", "timeout": "T/O", "skipped": "SKIP"}


def fmt_number(value: float | None, digits: int = 1, suffix: str = "") -> str:
    return "-" if value is None else f"{value:.{digits}f}{suffix}"


def bench_rows(run: dict, provider: str) -> list[dict]:
    return [r for r in run["results"] if provider in ("all", r["provider"])]


def short_name(model: str, width: int = 24) -> str:
    if len(model) > width:
        model = model.split("/")[-1]
    return model if len(model) <= width else model[:width - 1] + "…"


def bench_table(run: dict, provider: str, page: int) -> str:
    rows = bench_rows(run, provider)
    start = page * BENCH_PAGE
    lines = [f"{'#':>2} {'model':<24} {'prov':<10} {'score':>5} {'ttft':>5} {'tok/s':>5} {'acc':>4}"]
    for i, r in enumerate(rows[start:start + BENCH_PAGE], start + 1):
        score = f"{r['score']:.0f}" if r["status"] in ("ok", "partial") else STATUS_LABELS.get(r["status"], "?")
        lines.append(f"{i:>2} {short_name(r['model']):<24} {r['provider'][:10]:<10} {score:>5} "
                     f"{fmt_number(r['ttft'], 1, 's'):>5} {fmt_number(r['tps'], 0):>5} "
                     f"{fmt_number(r['accuracy'] * 100, 0, '%'):>4}")
    pages = max(1, -(-len(rows) // BENCH_PAGE))
    header = (f"<b>Benchmark</b> ({len(rows)} models, run {age_text(run['created_at'])}, page {page + 1}/{pages})\n"
              "Score = 60% accuracy + 20% speed + 20% reliability. - = not measured.")
    return header + "\n<pre>" + html.escape("\n".join(lines)) + "</pre>"


def model_label(info: ModelInfo, selected: bool) -> str:
    return ("✅ " if selected else "") + ("🆓 " if info.free else "") + info.id[:56]


class Bot:
    def __init__(self, config: Config, storage, llm: LLM, catalog: Catalog | None = None):
        self.cfg = config
        self.db = storage
        self.llm = llm
        self.catalog = catalog or Catalog(llm, storage, config.model_cache_ttl)
        self.benchmark = Benchmark(config, self.catalog, llm, storage)

    def settings(self, user_id: int, records: dict | None = None) -> dict:
        saved = self.db.get_settings(user_id)
        cfg = self.cfg
        provider = saved["provider"] if saved["provider"] in cfg.providers else cfg.default_provider
        persona = saved["persona"] or cfg.default_persona
        resolved = self.resolve_provider(user_id, provider, records)
        return {
            "provider": provider,
            "model": saved["model"] or (resolved.default_model if resolved else ""),
            "persona": persona,
            "system_prompt": saved["system_prompt"] or cfg.personas.get(persona, "You are a helpful assistant."),
            "temperature": cfg.default_temperature if saved["temperature"] is None else saved["temperature"],
            "history_len": cfg.default_history if saved["history_len"] is None else saved["history_len"],
            "model_filter": saved["model_filter"] or "free",
            "pending": saved["pending"],
            "model_ack": saved["model_ack"],
        }

    def resolve_provider(self, user_id: int, provider_id: str | None = None,
                         records: dict | None = None) -> Provider | None:
        pid = self.settings(user_id, records)["provider"] if provider_id is None else provider_id
        p = self.cfg.providers.get(pid) if pid else None
        if records is None:
            saved = self.db.get_user_provider(user_id, pid) if pid else None
        else:
            saved = records.get(pid) if pid else None
        if p is None and not saved:
            return None
        if p is None:
            p = Provider(id=pid, name=pid, base_url="", api_key=None, default_model="", key_optional=True)
        if saved:
            p = replace(p,
                        api_key=saved.get("api_key") or p.api_key,
                        base_url=saved.get("base_url") or p.base_url,
                        default_model=saved.get("default_model") or p.default_model)
            if pid == "custom" and saved.get("base_url"):
                p = replace(p, list_models=False)
        return p

    def key_source(self, user_id: int, provider_id: str, records: dict | None = None) -> str | None:
        saved = records.get(provider_id) if records is not None else self.db.get_user_provider(user_id, provider_id)
        saved = saved or {}
        if saved.get("api_key"):
            return "user"
        p = self.cfg.providers.get(provider_id)
        if p and p.api_key:
            return "server"
        if p and p.key_optional:
            return "none"
        return None

    def is_private(self, update: Update) -> bool:
        return bool(update.effective_chat and update.effective_chat.type == ChatType.PRIVATE)

    def user_provider_ids(self, user_id: int) -> set[str]:
        return {pid for pid in self.db.user_providers(user_id) if pid != DRAFT}

    def available_providers(self, user_id: int, records: dict | None = None) -> list[Provider]:
        out = []
        for pid in self.cfg.providers:
            p = self.resolve_provider(user_id, pid, records)
            if p and p.available:
                out.append(p)
        return out

    def select_provider(self, user_id: int, provider_id: str, keep_model: bool = False) -> Provider | None:
        p = self.resolve_provider(user_id, provider_id)
        current = self.settings(user_id)
        model = current["model"] if keep_model and current["provider"] == provider_id else None
        self.db.set_setting(user_id, provider=provider_id, model=model or (p.default_model if p else None),
                            model_ack=None, pending=None)
        return p

    def provider_label(self, user_id: int, p: Provider, current: str, records: dict | None = None) -> str:
        rp = self.resolve_provider(user_id, p.id, records)
        if not rp or not rp.available:
            icon = "➕ "
        else:
            icon = {"user": "🔑 ", "server": "🌐 ", "none": "🆓 "}.get(
                self.key_source(user_id, p.id, records), "")
        return ("✅ " if p.id == current else "") + icon + p.name

    def is_allowed(self, user_id: int) -> bool:
        if user_id in self.cfg.admin_ids:
            return True
        allowed = self.cfg.allowed_ids | self.db.allowed_ids()
        return not allowed or user_id in allowed

    async def guard(self, update: Update) -> bool:
        user = update.effective_user
        if user and self.is_allowed(user.id):
            return True
        if update.callback_query:
            await update.callback_query.answer("Not allowed", show_alert=True)
        elif update.effective_message and user:
            await update.effective_message.reply_text(
                f"You are not on this bot's allowlist. Ask an admin to run /allow {user.id}")
        return False

    async def show(self, update: Update, text: str, keyboard: Keyboard | None = None,
                   fresh: bool = False) -> None:
        query = update.callback_query
        if query:
            try:
                await query.edit_message_text(text, reply_markup=keyboard, parse_mode=ParseMode.HTML)
            except BadRequest as e:
                if "not modified" not in str(e):
                    raise
        elif fresh:
            await update.effective_chat.send_message(text, reply_markup=keyboard, parse_mode=ParseMode.HTML)
        else:
            await update.effective_message.reply_text(text, reply_markup=keyboard, parse_mode=ParseMode.HTML)

    async def model_problem(self, user_id: int, records: dict | None = None) -> tuple[str, str | None] | None:
        records = self.db.user_providers(user_id) if records is None else records
        s = self.settings(user_id, records)
        p = self.resolve_provider(user_id, s["provider"], records)
        if not p or not p.available or not s["model"] or s["model_ack"] == s["model"]:
            return None
        models = await self.catalog.models(p)
        status = model_status(models, s["model"])
        if status in ("paid", "missing"):
            return status, free_alternative(p, models)
        return None

    def problem_keyboard(self, alternative: str | None, status: str) -> Keyboard:
        rows = []
        if alternative:
            rows.append([Button(f"Switch to {alternative[:40]}", callback_data="fix:switch")])
        rows.append([Button("Keep it (may be billed)" if status == "paid" else "Keep it", callback_data="fix:keep")])
        return Keyboard(rows)

    def fallback_models(self, primary: str, user_id: int = 0,
                        records: dict | None = None) -> dict[str, str | None]:
        out = {}
        for pid in self.cfg.fallback_chain:
            p = self.resolve_provider(user_id, pid, records)
            if not p or pid == primary or not p.available:
                continue
            models = self.catalog.cached(p)
            if model_status(models, p.default_model) in ("ok", "unknown"):
                out[pid] = p.default_model
            else:
                out[pid] = free_alternative(p, models)
        return out

    async def settings_text(self, user_id: int) -> str:
        records = self.db.user_providers(user_id)
        s = self.settings(user_id, records)
        p = self.resolve_provider(user_id, s["provider"], records)
        lines = [
            "<b>Settings</b>",
            f"Provider: {html.escape(p.name if p else 'none')}",
            f"Model: <code>{html.escape(s['model'] or 'none')}</code>",
        ]
        source = self.key_source(user_id, p.id, records) if p else None
        key_text = {"user": "your key", "server": "server key", "none": "not needed"}.get(source, "not set")
        if not source:
            key_text += " (tap Providers & keys to add one)"
        lines.append(f"Key: {key_text}")
        if p and s["model"]:
            models = await self.catalog.models(p)
            info = models.find(s["model"]) or describe(p, {"id": s["model"]})
            lines.append(format_info(info, self.db.get_tps(p.id, s["model"]), p.free_note))
            lines.append(html.escape(list_age(models)))
            status = model_status(models, s["model"])
            if status in ("paid", "missing"):
                lines.append(status_warning(s["model"], status, free_alternative(p, models)))
        lines += [
            f"Persona: {html.escape(s['persona'])}",
            f"Temperature: {s['temperature']}",
            f"Memory: {s['history_len']} messages",
        ]
        return "\n".join(lines)

    def settings_keyboard(self, extra: list | None = None) -> Keyboard:
        return Keyboard((extra or []) + [
            [Button("Providers & keys", callback_data="menu:provider"), Button("Model", callback_data="menu:model:0")],
            [Button("Persona", callback_data="menu:persona"), Button("Temperature", callback_data="menu:temp")],
            [Button("Memory", callback_data="menu:history"), Button("Clear chat", callback_data="reset")],
            [Button("My API keys", callback_data="menu:keys"), Button("Restore defaults", callback_data="defaults")],
        ])

    async def cmd_start(self, update: Update, ctx) -> None:
        if not await self.guard(update):
            return
        user_id = update.effective_user.id
        saved = self.db.get_settings(user_id)
        fresh = not saved["provider"] and not self.user_provider_ids(user_id)
        if fresh:
            keyboard = Keyboard([
                [Button("🚀 Start chatting", callback_data="menu:chat")],
                [Button("🔑 Add a provider or key", callback_data="menu:provider")],
                [Button("❓ What is an API key?", callback_data="menu:about_keys")],
            ])
            await update.effective_message.reply_text(WELCOME, parse_mode=ParseMode.HTML, reply_markup=keyboard)
            return
        text = await self.settings_text(user_id)
        problem = await self.model_problem(user_id)
        extra = list(self.problem_keyboard(problem[1], problem[0]).inline_keyboard) if problem else []
        await update.effective_message.reply_text(text, parse_mode=ParseMode.HTML,
                                                  reply_markup=self.settings_keyboard(extra))

    async def cmd_help(self, update: Update, ctx) -> None:
        if await self.guard(update):
            await update.effective_message.reply_text(HELP, parse_mode=ParseMode.HTML)

    async def cmd_settings(self, update: Update, ctx) -> None:
        if not await self.guard(update):
            return
        user_id = update.effective_user.id
        text = await self.settings_text(user_id)
        problem = await self.model_problem(user_id)
        extra = list(self.problem_keyboard(problem[1], problem[0]).inline_keyboard) if problem else []
        await self.show(update, text, self.settings_keyboard(extra))

    async def cmd_provider(self, update: Update, ctx) -> None:
        if not await self.guard(update):
            return
        user_id = update.effective_user.id
        records = self.db.user_providers(user_id)
        current = self.settings(user_id, records)["provider"]
        rows = [[Button(self.provider_label(user_id, p, current, records), callback_data=f"provider:{p.id}")]
                for p in self.cfg.providers.values()]
        rows.append([Button("🔑 My API keys", callback_data="menu:keys"), BACK[0]])
        text = ("<b>Providers</b>\n"
                "✅ current · 🔑 your key · 🌐 server key · 🆓 no key needed · ➕ needs a key\n"
                "Tap a provider to switch to it, or to add your own key.")
        await self.show(update, text, Keyboard(rows))

    async def cmd_keys(self, update: Update, ctx) -> None:
        if not await self.guard(update):
            return
        if not self.is_private(update):
            await update.effective_message.reply_text("For privacy, open a private chat with me to manage API keys.")
            return
        user_id = update.effective_user.id
        saved = {pid: rec for pid, rec in self.db.user_providers(user_id).items() if pid != DRAFT}
        lines = ["<b>Your API keys</b>"]
        rows = []
        for pid, rec in saved.items():
            name = (self.cfg.providers[pid].name if pid in self.cfg.providers else pid)
            key = rec.get("api_key")
            hidden = f"••••{key[-4:]}" if key else "no key (optional)"
            line = f"{html.escape(name)}: <code>{html.escape(hidden)}</code>"
            if rec.get("base_url"):
                line += f" at <code>{html.escape(rec['base_url'])}</code>"
            lines.append(line)
            actions = []
            if pid in self.cfg.providers:
                actions.append(Button(f"Replace {name}"[:34], callback_data=f"key:paste:{pid}"))
            actions.append(Button("Remove provider" if pid == "custom" else "Remove key",
                                  callback_data=f"key:remove:{pid}"))
            rows.append(actions)
        if not saved:
            lines.append("No keys saved yet. Pick a provider to add one.")
        rows.append([Button("Add provider", callback_data="menu:provider"), BACK[0]])
        await self.show(update, "\n".join(lines), Keyboard(rows))

    async def show_key_setup(self, update: Update, provider_id: str) -> None:
        p = self.cfg.providers.get(provider_id)
        if not p:
            await self.show(update, "Unknown provider.")
            return
        if not self.is_private(update):
            await self.show(update, "For privacy, add API keys in a private chat with me.")
            return
        free = f"\n{p.free_note}" if p.free_note else ""
        text = (f"<b>{html.escape(p.name)}</b>{html.escape(free)}\n\n"
                "Add your own key to use it:\n"
                "1. Open the key page and create a free account.\n"
                "2. Copy the API key.\n"
                "3. Tap “Paste my key” and send it here.\n\n"
                "🔒 Your key is saved for your account only. I delete the message containing it.")
        rows = []
        if p.key_url:
            rows.append([Button("Open key page", url=p.key_url)])
        rows.append([Button("Paste my key", callback_data=f"key:paste:{provider_id}")])
        if p.key_optional:
            rows.append([Button("Use without a key", callback_data=f"key:use:{provider_id}")])
        rows.append(BACK)
        await self.show(update, text, Keyboard(rows))

    async def show_custom_intro(self, update: Update) -> None:
        text = ("<b>Add a custom provider</b>\n"
                "Use any OpenAI-compatible server, such as LM Studio, Ollama, vLLM, or a hosted gateway.\n\n"
                "You will need its base URL, a model id, and optionally an API key.")
        await self.show(update, text, Keyboard([
            [Button("Enter base URL", callback_data="key:custom:start")],
            BACK,
        ]))

    async def offer_key_box(self, update: Update, provider_id: str) -> None:
        p = self.cfg.providers.get(provider_id)
        if not p:
            return
        self.db.set_setting(update.effective_user.id, pending=f"key:{provider_id}")
        await self.show(update, f"Send your <b>{html.escape(p.name)}</b> API key as the next message.\n"
                                "I will delete it right after saving.", Keyboard([
                                    [Button("Cancel", callback_data="key:cancel")]]))

    async def verify_provider(self, p: Provider) -> str | None:
        if not p.available or not p.list_models:
            return None
        try:
            await asyncio.wait_for(self.llm.client(p).models.list(), VERIFY_TIMEOUT)
        except asyncio.TimeoutError:
            return "timed out"
        except Exception as e:
            return type(e).__name__
        return None

    async def activate_provider(self, update: Update, provider_id: str, fresh: bool = False) -> None:
        user_id = update.effective_user.id
        self.catalog.clear_error(provider_id)
        current = self.settings(user_id)
        keep_model = provider_id != "custom" and current["provider"] == provider_id
        p = self.select_provider(user_id, provider_id, keep_model=keep_model)
        if not p:
            await self.show(update, "That provider is not configured.", fresh=fresh)
            return
        if p.available:
            await update.effective_chat.send_action(ChatAction.TYPING)
        error = await self.verify_provider(p) if p.available else "not configured"
        if not p.available:
            text = "That provider is missing a base URL or key. Try /provider again."
        elif error:
            text = (f"Key saved for <b>{html.escape(p.name)}</b>, but I could not verify it ({html.escape(error)}).\n"
                    "Send a message to test it, or paste the key again with /provider.")
        else:
            text = (f"✅ <b>{html.escape(p.name)} is ready.</b>\n"
                    f"Model: <code>{html.escape(p.default_model)}</code>\n\n"
                    "Send a message to start chatting.")
        keyboard = Keyboard([[Button("Settings", callback_data="menu:main")],
                             [Button("Providers & keys", callback_data="menu:provider")]])
        await self.show(update, text, keyboard, fresh=fresh)

    async def delete_key_message(self, update: Update) -> None:
        try:
            await update.effective_message.delete()
        except Exception:
            pass

    async def handle_key_input(self, update: Update, text: str, provider_id: str) -> None:
        if provider_id not in self.cfg.providers or not self.is_private(update):
            self.db.set_setting(update.effective_user.id, pending=None)
            await self.delete_key_message(update)
            if provider_id not in self.cfg.providers:
                await self.prompt_setup(update, fresh=True)
            else:
                await update.effective_chat.send_message(
                    "For privacy, send API keys in a private chat with me. Your key was not saved.")
            return
        key = text.strip()
        if not key or len(key) > KEY_MAX_LEN or any(ch.isspace() for ch in key):
            await update.effective_message.reply_text(
                "That does not look like an API key. Copy it again and send it as one message, "
                "or tap Cancel.", reply_markup=Keyboard([[Button("Cancel", callback_data="key:cancel")]]))
            return
        user_id = update.effective_user.id
        self.db.set_user_provider(user_id, provider_id, api_key=key)
        self.db.set_setting(user_id, pending=None)
        await self.delete_key_message(update)
        await self.activate_provider(update, provider_id, fresh=True)

    async def handle_custom_input(self, update: Update, text: str, step: str) -> None:
        user_id = update.effective_user.id
        message = update.effective_message
        cancel = Keyboard([[Button("Cancel", callback_data="key:cancel")]])
        if step == "url":
            url = normalize_base_url(text)
            if not url:
                await message.reply_text("That URL does not look right. Send a full address, "
                                         "for example https://example.com/v1", reply_markup=cancel)
                return
            self.db.set_user_provider(user_id, DRAFT, base_url=url)
            self.db.set_setting(user_id, pending="custom:model")
            await message.reply_text("Base URL saved. Now send the exact model id from your server,\n"
                                     "for example <code>llama-3.3-70b-versatile</code>.",
                                     parse_mode=ParseMode.HTML, reply_markup=cancel)
        elif step == "model":
            model = text.strip()
            if not model or "\n" in model or len(model) > 200:
                await message.reply_text("Send the model id as one line, for example <code>gpt-4o-mini</code>.",
                                         parse_mode=ParseMode.HTML, reply_markup=cancel)
                return
            self.db.set_user_provider(user_id, DRAFT, default_model=model)
            self.db.set_setting(user_id, pending="custom:key")
            await message.reply_text("Model saved. Last step: send the API key.\n"
                                     "If your server does not need one, tap Skip.",
                                     reply_markup=Keyboard([[Button("Skip", callback_data="key:custom:key_skip")],
                                                            [Button("Cancel", callback_data="key:cancel")]]))
        elif step == "key":
            if not self.is_private(update):
                self.db.set_setting(user_id, pending=None)
                self.db.delete_user_provider(user_id, DRAFT)
                await self.delete_key_message(update)
                await update.effective_chat.send_message(
                    "For privacy, send API keys in a private chat with me. Your key was not saved.")
                return
            key = text.strip()
            if not key or len(key) > KEY_MAX_LEN or any(ch.isspace() for ch in key):
                await message.reply_text("That does not look like an API key. Send it again, or tap Skip.",
                                         reply_markup=Keyboard([[Button("Skip", callback_data="key:custom:key_skip")],
                                                                [Button("Cancel", callback_data="key:cancel")]]))
                return
            self.db.set_user_provider(user_id, DRAFT, api_key=key)
            await self.delete_key_message(update)
            await self.finalize_custom(update, with_key=True, fresh=True)
        else:
            self.db.set_setting(user_id, pending=None)
            await self.show_custom_intro(update)

    async def finalize_custom(self, update: Update, with_key: bool = True, fresh: bool = False) -> None:
        user_id = update.effective_user.id
        draft = self.db.get_user_provider(user_id, DRAFT)
        if not draft or not draft.get("base_url") or not draft.get("default_model"):
            self.db.set_setting(user_id, pending=None)
            await self.show_custom_intro(update)
            return
        api_key = draft.get("api_key") if with_key else None
        self.db.delete_user_provider(user_id, "custom")
        self.db.set_user_provider(user_id, "custom", api_key=api_key, base_url=draft["base_url"],
                                  default_model=draft["default_model"])
        self.db.delete_user_provider(user_id, DRAFT)
        self.db.set_setting(user_id, pending=None)
        await self.activate_provider(update, "custom", fresh=fresh)

    async def remove_key(self, update: Update, ctx, provider_id: str) -> None:
        user_id = update.effective_user.id
        self.db.delete_user_provider(user_id, provider_id)
        records = self.db.user_providers(user_id)
        current = self.settings(user_id, records)["provider"]
        p = self.resolve_provider(user_id, current, records)
        if current == provider_id and (not p or not p.available):
            available = self.available_providers(user_id, records)
            if available:
                self.select_provider(user_id, available[0].id)
        await self.cmd_keys(update, ctx)

    async def on_key(self, update: Update, ctx, arg: str) -> None:
        action, _, rest = arg.partition(":")
        user_id = update.effective_user.id
        if action in ("paste", "remove", "cancel", "custom") and not self.is_private(update):
            await self.show(update, "For privacy, add and remove API keys in a private chat with me.")
            return
        if action == "paste" and rest in self.cfg.providers:
            await self.offer_key_box(update, rest)
        elif action == "use" and rest in self.cfg.providers:
            self.catalog.clear_error(rest)
            p = self.select_provider(user_id, rest)
            if p and p.available:
                note = p.free_note or "Free providers may be rate-limited."
                await self.show(update, f"Using <b>{html.escape(p.name)}</b>.\n{html.escape(note)}",
                                Keyboard([[Button("Start chatting", callback_data="menu:chat")]]))
            else:
                await self.show_key_setup(update, rest)
        elif action == "remove" and rest:
            await self.remove_key(update, ctx, rest)
        elif action == "cancel":
            self.db.delete_user_provider(user_id, DRAFT)
            self.db.set_setting(user_id, pending=None)
            await self.cmd_settings(update, ctx)
        elif action == "custom" and rest == "start":
            self.db.delete_user_provider(user_id, DRAFT)
            self.db.set_setting(user_id, pending="custom:url")
            await self.show(update, "Send the base URL of your OpenAI-compatible server.\n"
                                    "It usually ends in /v1, for example http://localhost:1234/v1",
                            Keyboard([[Button("Cancel", callback_data="key:cancel")]]))
        elif action == "custom" and rest == "key_skip":
            await self.finalize_custom(update, with_key=False)

    async def prompt_setup(self, update: Update, fresh: bool = False) -> None:
        text = "Connect a provider before chatting. Free options need no credit card."
        keyboard = Keyboard([[Button("Choose a provider", callback_data="menu:provider")]])
        if fresh:
            await update.effective_chat.send_message(text, reply_markup=keyboard)
        else:
            await update.effective_message.reply_text(text, reply_markup=keyboard)

    async def visible_models(self, user_id: int) -> tuple[list[ModelInfo], str]:
        records = self.db.user_providers(user_id)
        s = self.settings(user_id, records)
        p = self.resolve_provider(user_id, s["provider"], records)
        models = (await self.catalog.models(p)).models if p and p.available else []
        if s["model_filter"] == "free":
            models = [m for m in models if m.free]
        return models, s["model_filter"]

    async def cmd_model(self, update: Update, ctx, page: int = 0) -> None:
        if not await self.guard(update):
            return
        user_id = update.effective_user.id
        records = self.db.user_providers(user_id)
        s = self.settings(user_id, records)
        p = self.resolve_provider(user_id, s["provider"], records)
        if not p or not p.available:
            await self.show(update, "Choose a provider and add a key first: /provider",
                            Keyboard([[Button("Providers & keys", callback_data="menu:provider")]]))
            return
        if not update.callback_query:
            await update.effective_chat.send_action(ChatAction.TYPING)
        models, mode = await self.visible_models(user_id)
        start = page * PAGE_SIZE
        rows = [[Button(model_label(m, m.id == s["model"]), callback_data=f"model:{start + i}")]
                for i, m in enumerate(models[start:start + PAGE_SIZE])]
        nav = []
        if page > 0:
            nav.append(Button("◀", callback_data=f"menu:model:{page - 1}"))
        if start + PAGE_SIZE < len(models):
            nav.append(Button("▶", callback_data=f"menu:model:{page + 1}"))
        if nav:
            rows.append(nav)
        rows.append([Button(("● " if mode == "free" else "") + "Free only", callback_data="filter:free"),
                     Button(("● " if mode == "all" else "") + "All", callback_data="filter:all")])
        rows.append([Button("Type a model id", callback_data="model:custom")])
        rows.append(BACK)
        pages = max(1, -(-len(models) // PAGE_SIZE))
        text = f"<b>Models on {html.escape(p.name)}</b> (page {page + 1}/{pages})\n🆓 = free"
        if p.free_note:
            text += f" ({html.escape(p.free_note)})"
        text += "\n" + html.escape(list_age(self.catalog.cached(p)))
        if not models:
            text += "\nNo models found for this filter. Tap All." if mode == "free" else "\nNo models found."
        await self.show(update, text, Keyboard(rows))

    async def cmd_persona(self, update: Update, ctx) -> None:
        if not await self.guard(update):
            return
        current = self.settings(update.effective_user.id)["persona"]
        rows = [[Button(("✅ " if k == current else "") + k.title(), callback_data=f"persona:{k}")]
                for k in self.cfg.personas]
        rows.append([Button(("✅ " if current == "custom" else "") + "Custom prompt", callback_data="persona:")])
        await self.show(update, "<b>Choose a persona</b>", Keyboard(rows + [BACK]))

    async def cmd_reset(self, update: Update, ctx) -> None:
        if await self.guard(update):
            self.db.clear_history(update.effective_chat.id, update.effective_user.id)
            await self.show(update, "Conversation cleared.")

    async def cmd_allow(self, update: Update, ctx, allow: bool = True) -> None:
        message = update.effective_message
        if update.effective_user.id not in self.cfg.admin_ids:
            await message.reply_text("Admins only.")
            return
        ids = [a for a in (ctx.args or []) if a.lstrip("-").isdigit()]
        if not ids and message.reply_to_message and message.reply_to_message.from_user:
            ids = [str(message.reply_to_message.from_user.id)]
        if not ids:
            await message.reply_text("Usage: /allow <user id>, or reply to the user's message")
            return
        for user_id in ids:
            (self.db.allow if allow else self.db.deny)(int(user_id))
        await message.reply_text(f"{'Allowed' if allow else 'Removed'}: {', '.join(ids)}")

    async def cmd_deny(self, update: Update, ctx) -> None:
        await self.cmd_allow(update, ctx, allow=False)

    async def on_callback(self, update: Update, ctx) -> None:
        if not await self.guard(update):
            return
        query = update.callback_query
        user_id = update.effective_user.id
        kind, _, arg = (query.data or "").partition(":")
        await query.answer()
        if kind == "menu":
            await self.open_menu(update, ctx, arg)
            return
        if kind == "provider" and arg in self.cfg.providers:
            p = self.resolve_provider(user_id, arg)
            if p and p.available:
                self.select_provider(user_id, arg)
            elif arg == "custom":
                await self.show_custom_intro(update)
                return
            else:
                await self.show_key_setup(update, arg)
                return
        elif kind == "key":
            await self.on_key(update, ctx, arg)
            return
        elif kind == "filter" and arg in ("free", "all"):
            self.db.set_setting(user_id, model_filter=arg)
            await self.cmd_model(update, ctx)
            return
        elif kind == "model" and arg == "custom":
            self.db.set_setting(user_id, pending="model")
            await self.show(update, "Send the exact model id.")
            return
        elif kind == "model" and arg.isdigit():
            models, _ = await self.visible_models(user_id)
            if int(arg) < len(models):
                chosen = models[int(arg)]
                self.db.set_setting(user_id, model=chosen.id, model_ack=None if chosen.free else chosen.id)
        elif kind == "bench":
            await self.on_bench(update, ctx, arg)
            return
        elif kind == "fix":
            await self.fix_model(update, ctx, arg)
            return
        elif kind == "persona" and not arg:
            self.db.set_setting(user_id, pending="persona")
            await self.show(update, "Send your system prompt, for example: <i>You are a chef who answers in rhymes.</i>")
            return
        elif kind == "persona" and arg in self.cfg.personas:
            self.db.set_setting(user_id, persona=arg, system_prompt=None)
        elif kind == "temp":
            self.db.set_setting(user_id, temperature=float(arg))
        elif kind == "history":
            self.db.set_setting(user_id, history_len=int(arg))
        elif kind == "reset":
            await self.cmd_reset(update, ctx)
            return
        elif kind == "defaults":
            self.db.reset_settings(user_id)
        await self.cmd_settings(update, ctx)

    async def fix_model(self, update: Update, ctx, action: str) -> None:
        user_id = update.effective_user.id
        s = self.settings(user_id)
        p = self.resolve_provider(user_id, s["provider"])
        if action == "keep":
            self.db.set_setting(user_id, model_ack=s["model"])
            await self.show(update, f"Keeping <code>{html.escape(s['model'])}</code>. Send your message again.")
            return
        alternative = free_alternative(p, await self.catalog.models(p)) if p else None
        if alternative:
            self.db.set_setting(user_id, model=alternative, model_ack=None)
            await self.show(update, f"Switched to <code>{html.escape(alternative)}</code>. Send your message again.")
        else:
            await self.show(update, "No free model found on this provider. Choose another with /provider.")

    async def cmd_refresh(self, update: Update, ctx) -> None:
        message = update.effective_message
        if update.effective_user.id not in self.cfg.admin_ids:
            await message.reply_text("Admins only.")
            return
        changes = await self.catalog.refresh_all(self.cfg.available_providers())
        lines = ["<b>Model lists refreshed</b>"]
        for c in changes:
            name = html.escape(self.cfg.providers[c.provider].name)
            if c.error:
                lines.append(f"{name}: failed ({html.escape(c.error)}), kept last good list")
                continue
            line = f"{name}: {c.total} chat models"
            if c.added_free:
                line += f", new free: {html.escape(', '.join(c.added_free[:10]))}"
            if c.removed_free:
                line += f", no longer free or gone: {html.escape(', '.join(c.removed_free[:10]))}"
            lines.append(line)
        if not changes:
            lines.append("No provider with a model list is configured.")
        await message.reply_text("\n".join(lines), parse_mode=ParseMode.HTML)

    def bench_keyboard(self, run: dict, provider: str, page: int) -> Keyboard:
        rows = bench_rows(run, provider)
        start = page * BENCH_PAGE
        use = [Button(f"Use {i}", callback_data=f"bench:use:{provider}:{i - 1}")
               for i in range(start + 1, min(start + BENCH_PAGE, len(rows)) + 1)
               if rows[i - 1]["status"] in ("ok", "partial")]
        keyboard = [use[i:i + 5] for i in range(0, len(use), 5)]
        nav = []
        if page > 0:
            nav.append(Button("◀", callback_data=f"bench:page:{provider}:{page - 1}"))
        if start + BENCH_PAGE < len(rows):
            nav.append(Button("▶", callback_data=f"bench:page:{provider}:{page + 1}"))
        if nav:
            keyboard.append(nav)
        providers = ["all", *dict.fromkeys(r["provider"] for r in run["results"])]
        filters = [Button(("● " if p == provider else "") + p, callback_data=f"bench:page:{p}:0") for p in providers]
        keyboard += [filters[i:i + 4] for i in range(0, len(filters), 4)]
        keyboard.append([Button("Run new", callback_data="bench:run")])
        return Keyboard(keyboard)

    def bench_allowed(self, user_id: int) -> bool:
        return self.cfg.benchmark_access == "all" or user_id in self.cfg.admin_ids

    async def cmd_benchmark(self, update: Update, ctx) -> None:
        if not await self.guard(update):
            return
        if not self.bench_allowed(update.effective_user.id):
            await self.show(update, "Benchmarks are limited to admins.")
            return
        run = self.db.get_benchmark()
        if not run:
            await self.show(update, "No benchmark results yet.",
                            Keyboard([[Button("Run new", callback_data="bench:run")]]))
            return
        await self.show(update, bench_table(run, "all", 0), self.bench_keyboard(run, "all", 0))

    async def run_benchmark(self, update: Update, ctx) -> None:
        last = self.db.get_benchmark()
        if self.benchmark.running:
            await update.effective_chat.send_message("A benchmark is already running.")
            return
        wait = (last["created_at"] + self.cfg.benchmark_cooldown - time.time()) if last else 0
        if wait > 0:
            await update.effective_chat.send_message(f"Please wait {int(wait // 60) + 1} min before running again.")
            return
        status = await update.effective_chat.send_message("Benchmark starting…")
        last_edit = [0.0]

        async def progress(done: int, total: int, result) -> None:
            now = time.monotonic()
            if now - last_edit[0] < 2 and done < total:
                return
            last_edit[0] = now
            score = f"{result.score:.0f}" if result.status in ("ok", "partial") else result.status
            try:
                await status.edit_text(f"Benchmark running: {done}/{total} models done\n"
                                       f"Last: {result.model} ({result.provider}) score {score}")
            except BadRequest:
                pass

        run = await self.benchmark.run(progress=progress,
                                       providers=self.available_providers(update.effective_user.id))
        await status.edit_text(bench_table(run, "all", 0), parse_mode=ParseMode.HTML,
                               reply_markup=self.bench_keyboard(run, "all", 0))

    async def on_bench(self, update: Update, ctx, arg: str) -> None:
        user_id = update.effective_user.id
        action, _, rest = arg.partition(":")
        if action == "run":
            if not self.bench_allowed(user_id):
                await update.callback_query.answer("Admins only", show_alert=True)
                return
            await self.run_benchmark(update, ctx)
            return
        run = self.db.get_benchmark()
        if not run:
            return
        provider, _, number = rest.rpartition(":")
        if action == "page":
            page = int(number)
            await self.show(update, bench_table(run, provider, page), self.bench_keyboard(run, provider, page))
        elif action == "use":
            rows = bench_rows(run, provider)
            if int(number) < len(rows):
                chosen = rows[int(number)]
                self.db.set_setting(user_id, provider=chosen["provider"], model=chosen["model"], model_ack=None)
                await update.effective_chat.send_message(
                    f"Model set to {chosen['model']} ({self.cfg.providers[chosen['provider']].name}).")

    async def open_menu(self, update: Update, ctx, name: str) -> None:
        s = self.settings(update.effective_user.id)
        if name == "main":
            await self.cmd_settings(update, ctx)
        elif name == "chat":
            p = self.resolve_provider(update.effective_user.id)
            name_text = html.escape(p.name) if p else "a free provider"
            await self.show(update, f"You are connected to <b>{name_text}</b>.\n\n"
                                    "Send any message to start.\n"
                                    "For example: <i>Give me three dinner ideas with what is in my fridge.</i>",
                            Keyboard([[Button("Settings", callback_data="menu:main")]]))
        elif name == "provider":
            await self.cmd_provider(update, ctx)
        elif name == "keys":
            await self.cmd_keys(update, ctx)
        elif name == "about_keys":
            await self.show(update, ABOUT_KEYS, Keyboard([
                [Button("Add a provider", callback_data="menu:provider")],
                [Button("Try free providers first", callback_data="menu:main")],
                BACK,
            ]))
        elif name.startswith("model"):
            await self.cmd_model(update, ctx, int(name.partition(":")[2] or 0))
        elif name == "persona":
            await self.cmd_persona(update, ctx)
        elif name == "temp":
            row = [Button(("✅" if t == s["temperature"] else "") + str(t), callback_data=f"temp:{t}")
                   for t in TEMPERATURES]
            await self.show(update, "<b>Temperature</b>\nLower is more focused, higher is more creative.",
                            Keyboard([row, BACK]))
        elif name == "history":
            row = [Button(("✅" if h == s["history_len"] else "") + str(h), callback_data=f"history:{h}")
                   for h in HISTORY_SIZES]
            await self.show(update, "<b>Memory</b>\nHow many previous messages to include.", Keyboard([row, BACK]))

    def addressed_text(self, update: Update, bot_username: str, bot_id: int) -> str | None:
        message = update.effective_message
        text = message.text or message.caption or ""
        if update.effective_chat.type == ChatType.PRIVATE:
            return text
        mention = f"@{bot_username}".lower()
        index = text.lower().find(mention)
        if index >= 0:
            return (text[:index] + text[index + len(mention):]).strip()
        reply = message.reply_to_message
        if reply and reply.from_user and reply.from_user.id == bot_id:
            return text
        return None

    async def on_message(self, update: Update, ctx) -> None:
        if not update.effective_message or not update.effective_user:
            return
        text = self.addressed_text(update, ctx.bot.username or "", ctx.bot.id)
        if not text or not text.strip() or not await self.guard(update):
            return
        user_id = update.effective_user.id
        records = self.db.user_providers(user_id)
        pending = self.settings(user_id, records)["pending"]
        if pending and pending.startswith("key:"):
            await self.handle_key_input(update, text, pending.partition(":")[2])
            return
        if pending and pending.startswith("custom:"):
            await self.handle_custom_input(update, text, pending.partition(":")[2])
            return
        if pending:
            self.db.set_setting(user_id, pending=None)
        if pending == "persona":
            self.db.set_setting(user_id, persona="custom", system_prompt=text)
            await update.effective_message.reply_text("Custom persona saved.")
        elif pending == "model":
            self.db.set_setting(user_id, model=text.strip(), model_ack=None)
            await update.effective_message.reply_text(f"Model set to {text.strip()}")
        else:
            p = self.resolve_provider(user_id, None, records)
            if not p or not p.available:
                await self.prompt_setup(update)
                return
            problem = await self.model_problem(user_id, records)
            if problem:
                status, alternative = problem
                model = self.settings(user_id, records)["model"]
                await update.effective_message.reply_text(
                    status_warning(model, status, alternative) + "\nYour message was not sent.",
                    parse_mode=ParseMode.HTML, reply_markup=self.problem_keyboard(alternative, status))
                return
            await self.reply(update, text, records)

    async def reply(self, update: Update, text: str, records: dict | None = None) -> None:
        message = update.effective_message
        user_id, chat_id = update.effective_user.id, update.effective_chat.id
        records = self.db.user_providers(user_id) if records is None else records
        s = self.settings(user_id, records)
        p = self.resolve_provider(user_id, s["provider"], records)
        if not p or not p.available:
            await self.prompt_setup(update)
            return
        overrides = {}
        for pid in dict.fromkeys([s["provider"], *self.cfg.fallback_chain]):
            resolved = self.resolve_provider(user_id, pid, records)
            if resolved:
                overrides[pid] = resolved
        messages = [{"role": "system", "content": s["system_prompt"]},
                    *self.db.history(chat_id, user_id, s["history_len"]),
                    {"role": "user", "content": text}]
        await update.effective_chat.send_action(ChatAction.TYPING)
        out = await message.reply_text("…")
        full, last_edit, used, tokens, first_at = "", 0.0, None, None, None
        try:
            async for chunk in self.llm.stream(messages, s["provider"], s["model"], s["temperature"],
                                               self.fallback_models(s["provider"], user_id, records), overrides):
                used = chunk.provider, chunk.model
                if chunk.completion_tokens is not None:
                    tokens = chunk.completion_tokens
                if not chunk.text:
                    continue
                first_at = first_at or time.monotonic()
                full += chunk.text
                now = time.monotonic()
                if now - last_edit >= self.cfg.stream_interval and len(full) < LIMIT:
                    last_edit = now
                    await self.edit(out, full + " ▌", plain=True)
        except AllProvidersFailed as e:
            await self.edit(out, f"All providers failed: {e}\nTry /provider or check your API keys.", plain=True)
            return
        except ReplyTimeout:
            full += "\n\n(reply cut off: time limit reached)"
        except Exception as e:
            log.exception("reply failed")
            if not full:
                await self.edit(out, f"Error: {type(e).__name__}. Try again or switch /provider.", plain=True)
                return
            full += "\n\n(reply interrupted)"
        if used and tokens and first_at:
            elapsed = time.monotonic() - first_at
            if elapsed > 0.2:
                self.db.record_tps(used[0].id, used[1], tokens / elapsed)
        if used and used[0].id != s["provider"]:
            full += f"\n\n*answered by {used[0].name} ({used[1]}) as fallback*"
        chunks = split_text(full)
        await self.edit(out, chunks[0])
        for part in chunks[1:]:
            await self.send(message, part)
        self.db.add_message(chat_id, user_id, "user", text)
        self.db.add_message(chat_id, user_id, "assistant", full)

    async def edit(self, out, text: str, plain: bool = False) -> None:
        try:
            if plain:
                await out.edit_text(text[:4096])
            else:
                await out.edit_text(md_to_html(text), parse_mode=ParseMode.HTML, disable_web_page_preview=True)
        except BadRequest as e:
            if "not modified" not in str(e) and not plain:
                await out.edit_text(text[:4096])

    async def send(self, message, text: str) -> None:
        try:
            await message.reply_text(md_to_html(text), parse_mode=ParseMode.HTML, disable_web_page_preview=True)
        except BadRequest:
            await message.reply_text(text[:4096])

    def register(self, app: Application) -> None:
        commands = {"start": self.cmd_start, "help": self.cmd_help, "settings": self.cmd_settings,
                    "provider": self.cmd_provider, "keys": self.cmd_keys, "model": self.cmd_model,
                    "persona": self.cmd_persona, "reset": self.cmd_reset, "allow": self.cmd_allow,
                    "deny": self.cmd_deny, "refresh": self.cmd_refresh, "benchmark": self.cmd_benchmark}
        for name, handler in commands.items():
            app.add_handler(CommandHandler(name, handler))
        app.add_handler(CallbackQueryHandler(self.on_callback))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.on_message))
