from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from telegram import Bot as TelegramBot, BotCommand

from .app import COMMANDS, build_application
from .config import load_config


async def set_webhook(token: str, url: str, secret: str) -> None:
    async with TelegramBot(token) as bot:
        await bot.set_webhook(url, secret_token=secret or None, allowed_updates=["message", "callback_query"])
        await bot.set_my_commands([BotCommand(c, d) for c, d in COMMANDS])
        print(await bot.get_webhook_info())


async def delete_webhook(token: str) -> None:
    async with TelegramBot(token) as bot:
        await bot.delete_webhook()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m bot.main")
    parser.add_argument("--webhook", action="store_true", help="serve a webhook on $PORT instead of polling")
    parser.add_argument("--set-webhook", metavar="URL", help="register URL with Telegram and exit")
    parser.add_argument("--delete-webhook", action="store_true", help="remove the webhook and exit")
    args = parser.parse_args()

    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    config = load_config()
    if not config.token:
        sys.exit("TELEGRAM_BOT_TOKEN is missing. Copy .env.example to .env and fill it in.")
    if args.set_webhook:
        asyncio.run(set_webhook(config.token, args.set_webhook, config.webhook_secret))
        return
    if args.delete_webhook:
        asyncio.run(delete_webhook(config.token))
        return
    if not config.available_providers():
        logging.info("No provider has an API key configured. Users can add one in the bot with /provider.")

    app = build_application(config)
    if args.webhook:
        if not config.webhook_url:
            sys.exit("Set WEBHOOK_URL to the public https URL of this server.")
        app.run_webhook(listen="0.0.0.0", port=config.port, url_path="telegram",
                        webhook_url=config.webhook_url.rstrip("/") + "/telegram",
                        secret_token=config.webhook_secret or None,
                        allowed_updates=["message", "callback_query"])
    else:
        app.run_polling(allowed_updates=["message", "callback_query"])


if __name__ == "__main__":
    main()
