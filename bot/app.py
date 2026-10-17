from __future__ import annotations

import logging

from telegram import BotCommand
from telegram.ext import Application, ContextTypes

from .config import Config
from .handlers import Bot
from .llm import LLM
from .storage import open_storage

log = logging.getLogger(__name__)
COMMANDS = [("start", "Set up and start"), ("settings", "All settings"),
            ("provider", "Add provider or API key"), ("keys", "Your API keys"), ("model", "Choose model"),
            ("persona", "Choose persona"), ("benchmark", "Compare free models"), ("reset", "Clear conversation"),
            ("help", "Help")]


def build_bot(config: Config, storage=None) -> Bot:
    return Bot(config, storage or open_storage(config.storage_url), LLM(config))


def build_application(config: Config, storage=None, serverless: bool = False) -> Application:
    bot = build_bot(config, storage)

    async def post_init(app: Application) -> None:
        await app.bot.set_my_commands([BotCommand(c, d) for c, d in COMMANDS])

    async def refresh_models(ctx: ContextTypes.DEFAULT_TYPE) -> None:
        changes = await bot.catalog.refresh_all(config.available_providers())
        log.info("model lists refreshed: %s", {c.provider: c.error or c.total for c in changes})
        if config.benchmark_daily and not bot.benchmark.running:
            run = await bot.benchmark.run(limit=config.benchmark_daily_max)
            log.info("daily benchmark finished: %d models", len(run["results"]))

    builder = Application.builder().token(config.token).concurrent_updates(True)
    builder = builder.updater(None) if serverless else builder.post_init(post_init)
    app = builder.build()
    bot.register(app)
    if not serverless and app.job_queue:
        app.job_queue.run_repeating(refresh_models, interval=config.refresh_interval, first=30)
    return app
