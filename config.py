from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv


@dataclass
class Provider:
    id: str
    name: str
    base_url: str
    api_key: str | None
    default_model: str
    key_url: str = ""
    list_models: bool = True
    key_optional: bool = False
    models: list[str] = field(default_factory=list)
    free: str | None = None
    free_note: str = ""
    model_meta: dict[str, dict] = field(default_factory=dict)
    benchmark_rpm: float | None = None

    @property
    def available(self) -> bool:
        return bool(self.base_url) and (bool(self.api_key) or self.key_optional)


@dataclass
class Config:
    token: str
    providers: dict[str, Provider]
    fallback_chain: list[str]
    personas: dict[str, str]
    default_provider: str
    default_persona: str = "assistant"
    default_temperature: float = 0.7
    default_history: int = 20
    admin_ids: set[int] = field(default_factory=set)
    allowed_ids: set[int] = field(default_factory=set)
    storage_url: str = "sqlite:///data/bot.db"
    stream_interval: float = 1.0
    first_token_timeout: float = 25.0
    reply_timeout: float = 120.0
    webhook_url: str = ""
    webhook_secret: str = ""
    port: int = 8080
    model_cache_ttl: float = 3600.0
    refresh_interval: float = 86400.0
    cron_secret: str = ""
    benchmark_max_models: int = 25
    benchmark_concurrency: int = 1
    benchmark_timeout: float = 30.0
    benchmark_max_seconds: float = 600.0
    benchmark_access: str = "admin"
    benchmark_cooldown: float = 1800.0
    benchmark_daily: bool = False
    benchmark_daily_max: int = 10

    def available_providers(self) -> list[Provider]:
        return [p for p in self.providers.values() if p.available]


def parse_ids(raw: str | None) -> set[int]:
    return {int(x) for x in (raw or "").replace(" ", "").split(",") if x.lstrip("-").isdigit()}


def load_providers(data: dict, env) -> dict[str, Provider]:
    providers = {}
    for pid, p in (data.get("providers") or {}).items():
        free = p.get("free")
        providers[pid] = Provider(
            id=pid,
            name=p.get("name", pid),
            base_url=(p.get("base_url") or env.get(p.get("base_url_env", ""), "")).strip(),
            api_key=env.get(p.get("api_key_env", ""), "") or None,
            default_model=p.get("default_model") or env.get(p.get("default_model_env", ""), ""),
            key_url=p.get("key_url", ""),
            list_models=p.get("list_models", True),
            key_optional=p.get("key_optional", False),
            models=list(p.get("models") or []),
            free=None if free is None else str(free).lower(),
            free_note=p.get("free_note", ""),
            model_meta=p.get("model_meta") or {},
            benchmark_rpm=p.get("benchmark_rpm"),
        )
    return providers


def load_config(env_file: str | None = ".env") -> Config:
    if env_file and Path(env_file).exists():
        load_dotenv(env_file)
    env = os.environ
    data = yaml.safe_load(Path(env.get("PROVIDERS_FILE", "providers.yaml")).read_text(encoding="utf-8")) or {}
    providers = load_providers(data, env)
    default = env.get("DEFAULT_PROVIDER", "")
    if default not in providers or not providers[default].available:
        default = next((p.id for p in providers.values() if p.available), next(iter(providers), ""))
    storage_url = env.get("STORAGE_URL") or "sqlite:///" + env.get("DB_PATH", "data/bot.db")
    return Config(
        token=env.get("TELEGRAM_BOT_TOKEN", ""),
        providers=providers,
        fallback_chain=list(data.get("fallback_chain") or providers),
        personas=data.get("personas") or {"assistant": "You are a helpful assistant."},
        default_provider=default,
        default_persona=env.get("DEFAULT_PERSONA", "assistant"),
        default_temperature=float(env.get("DEFAULT_TEMPERATURE", 0.7)),
        default_history=int(env.get("DEFAULT_HISTORY", 20)),
        admin_ids=parse_ids(env.get("ADMIN_USER_IDS")),
        allowed_ids=parse_ids(env.get("ALLOWED_USER_IDS")),
        storage_url=storage_url,
        stream_interval=float(env.get("STREAM_EDIT_INTERVAL", 1.0)),
        first_token_timeout=float(env.get("FIRST_TOKEN_TIMEOUT", 25)),
        reply_timeout=float(env.get("REPLY_TIMEOUT", 120)),
        webhook_url=env.get("WEBHOOK_URL", ""),
        webhook_secret=env.get("WEBHOOK_SECRET", ""),
        port=int(env.get("PORT", 8080)),
        model_cache_ttl=float(env.get("MODEL_CACHE_TTL", 3600)),
        refresh_interval=float(env.get("MODEL_REFRESH_INTERVAL", 86400)),
        cron_secret=env.get("CRON_SECRET", ""),
        benchmark_max_models=int(env.get("BENCHMARK_MAX_MODELS", 25)),
        benchmark_concurrency=int(env.get("BENCHMARK_CONCURRENCY", 1)),
        benchmark_timeout=float(env.get("BENCHMARK_TIMEOUT", 30)),
        benchmark_max_seconds=float(env.get("BENCHMARK_MAX_SECONDS", 600)),
        benchmark_access=env.get("BENCHMARK_ACCESS", "admin").lower(),
        benchmark_cooldown=float(env.get("BENCHMARK_COOLDOWN", 1800)),
        benchmark_daily=env.get("BENCHMARK_DAILY", "false").lower() in ("1", "true", "yes"),
        benchmark_daily_max=int(env.get("BENCHMARK_DAILY_MAX", 10)),
    )
