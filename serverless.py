from __future__ import annotations

import hmac
import logging

from telegram import Update

from .app import build_application, build_bot
from .config import load_config
from .storage import open_storage

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
_config = load_config()
_storage = open_storage(_config.storage_url)


def _matches(given: str | None, expected: str) -> bool:
    return not expected or hmac.compare_digest(given or "", expected)


def secret_ok(header: str | None) -> bool:
    return _matches(header, _config.webhook_secret)


def cron_ok(authorization: str | None) -> bool:
    return bool(_config.cron_secret) and _matches(authorization, f"Bearer {_config.cron_secret}")


async def process_update(data: dict) -> None:
    app = build_application(_config, storage=_storage, serverless=True)
    async with app:
        await app.process_update(Update.de_json(data, app.bot))


async def refresh_models() -> dict:
    bot = build_bot(_config, _storage)
    changes = await bot.catalog.refresh_all(_config.available_providers())
    return {c.provider: {"error": c.error, "models": c.total, "new_free": c.added_free,
                         "removed_free": c.removed_free} for c in changes}
