import asyncio
import json
import logging
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot.serverless import process_update, secret_ok


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if not secret_ok(self.headers.get("X-Telegram-Bot-Api-Secret-Token")):
            self.send_response(403)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            asyncio.run(process_update(json.loads(self.rfile.read(length) or b"{}")))
        except Exception:
            logging.exception("update failed")
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"bot webhook is running")
