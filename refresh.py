import asyncio
import json
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot.serverless import cron_ok, refresh_models


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if not cron_ok(self.headers.get("Authorization")):
            self.send_response(401)
            self.end_headers()
            return
        body = json.dumps(asyncio.run(refresh_models())).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)
