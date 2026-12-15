from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path

import httpx

SETTINGS = ("provider", "model", "system_prompt", "persona", "temperature", "history_len",
            "model_filter", "pending", "model_ack")
STATS_WINDOW = 20
HISTORY_CAP = 200


def rolling_mean(avg: float | None, count: int, value: float) -> tuple[float, int]:
    count += 1
    if avg is None:
        return value, count
    return avg + (value - avg) / min(count, STATS_WINDOW), count


class SQLiteStorage:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS users(user_id INTEGER PRIMARY KEY, provider TEXT, model TEXT,
              system_prompt TEXT, persona TEXT, temperature REAL, history_len INTEGER);
            CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER,
              user_id INTEGER, role TEXT, content TEXT, ts DATETIME DEFAULT CURRENT_TIMESTAMP);
            CREATE INDEX IF NOT EXISTS ix_msg ON messages(chat_id, user_id, id);
            CREATE TABLE IF NOT EXISTS allowed(user_id INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS catalog(provider TEXT PRIMARY KEY, fetched_at REAL, data TEXT);
            CREATE TABLE IF NOT EXISTS benchmarks(id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL, data TEXT);
            CREATE TABLE IF NOT EXISTS model_stats(provider TEXT, model TEXT, tps REAL, samples INTEGER,
              PRIMARY KEY(provider, model));
            CREATE TABLE IF NOT EXISTS user_providers(user_id INTEGER, provider TEXT, api_key TEXT,
              base_url TEXT, default_model TEXT, PRIMARY KEY(user_id, provider));
            """)
            cols = {r[1] for r in self.db.execute("PRAGMA table_info(users)")}
            for col in ("model_filter", "pending", "model_ack"):
                if col not in cols:
                    self.db.execute(f"ALTER TABLE users ADD COLUMN {col} TEXT")

    def get_settings(self, user_id: int) -> dict:
        row = self.db.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()
        return {k: (row[k] if row else None) for k in SETTINGS}

    def set_setting(self, user_id: int, **values) -> None:
        unknown = set(values) - set(SETTINGS)
        if unknown:
            raise ValueError(f"unknown settings: {unknown}")
        with self.lock, self.db:
            self.db.execute("INSERT OR IGNORE INTO users(user_id) VALUES(?)", (user_id,))
            for key, value in values.items():
                self.db.execute(f"UPDATE users SET {key}=? WHERE user_id=?", (value, user_id))

    def reset_settings(self, user_id: int) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM users WHERE user_id=?", (user_id,))

    def get_user_provider(self, user_id: int, provider: str) -> dict | None:
        row = self.db.execute(
            "SELECT api_key, base_url, default_model FROM user_providers WHERE user_id=? AND provider=?",
            (user_id, provider)).fetchone()
        return dict(row) if row else None

    def set_user_provider(self, user_id: int, provider: str, api_key: str | None = None,
                          base_url: str | None = None, default_model: str | None = None) -> None:
        current = self.get_user_provider(user_id, provider) or {}
        values = (api_key if api_key is not None else current.get("api_key"),
                  base_url if base_url is not None else current.get("base_url"),
                  default_model if default_model is not None else current.get("default_model"))
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO user_providers VALUES(?,?,?,?,?)",
                            (user_id, provider, *values))

    def delete_user_provider(self, user_id: int, provider: str) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM user_providers WHERE user_id=? AND provider=?", (user_id, provider))

    def user_providers(self, user_id: int) -> dict[str, dict]:
        rows = self.db.execute(
            "SELECT provider, api_key, base_url, default_model FROM user_providers WHERE user_id=?",
            (user_id,)).fetchall()
        return {r["provider"]: {"api_key": r["api_key"], "base_url": r["base_url"],
                                "default_model": r["default_model"]} for r in rows}

    def add_message(self, chat_id: int, user_id: int, role: str, content: str) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT INTO messages(chat_id, user_id, role, content) VALUES(?,?,?,?)",
                            (chat_id, user_id, role, content))

    def history(self, chat_id: int, user_id: int, limit: int) -> list[dict]:
        if limit <= 0:
            return []
        rows = self.db.execute(
            "SELECT role, content FROM messages WHERE chat_id=? AND user_id=? ORDER BY id DESC LIMIT ?",
            (chat_id, user_id, limit)).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def clear_history(self, chat_id: int, user_id: int) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM messages WHERE chat_id=? AND user_id=?", (chat_id, user_id))

    def allow(self, user_id: int) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT OR IGNORE INTO allowed VALUES(?)", (user_id,))

    def deny(self, user_id: int) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM allowed WHERE user_id=?", (user_id,))

    def allowed_ids(self) -> set[int]:
        return {r[0] for r in self.db.execute("SELECT user_id FROM allowed")}

    def record_tps(self, provider: str, model: str, tps: float) -> None:
        with self.lock, self.db:
            row = self.db.execute("SELECT tps, samples FROM model_stats WHERE provider=? AND model=?",
                                  (provider, model)).fetchone()
            avg, count = rolling_mean(row["tps"] if row else None, row["samples"] if row else 0, tps)
            self.db.execute("INSERT OR REPLACE INTO model_stats VALUES(?,?,?,?)", (provider, model, avg, count))

    def get_tps(self, provider: str, model: str) -> tuple[float, int] | None:
        row = self.db.execute("SELECT tps, samples FROM model_stats WHERE provider=? AND model=?",
                              (provider, model)).fetchone()
        return (row["tps"], row["samples"]) if row else None

    def get_catalog(self, provider: str) -> tuple[float, list[dict]] | None:
        row = self.db.execute("SELECT fetched_at, data FROM catalog WHERE provider=?", (provider,)).fetchone()
        return (row["fetched_at"], json.loads(row["data"])) if row else None

    def set_catalog(self, provider: str, fetched_at: float, models: list[dict]) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO catalog VALUES(?,?,?)",
                            (provider, fetched_at, json.dumps(models, default=str)))

    def set_benchmark(self, run: dict) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT INTO benchmarks(created_at, data) VALUES(?,?)", (run["created_at"], json.dumps(run)))

    def get_benchmark(self) -> dict | None:
        row = self.db.execute("SELECT data FROM benchmarks ORDER BY id DESC LIMIT 1").fetchone()
        return json.loads(row["data"]) if row else None


class UpstashStorage:
    def __init__(self, url: str, token: str, prefix: str = "tgbot:", client: httpx.Client | None = None):
        self.url = url.rstrip("/")
        self.prefix = prefix
        self.http = client or httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=10)

    def _cmd(self, *args):
        resp = self.http.post(self.url, json=[str(a) for a in args])
        resp.raise_for_status()
        return resp.json()["result"]

    def _key(self, *parts) -> str:
        return self.prefix + ":".join(str(p) for p in parts)

    def get_settings(self, user_id: int) -> dict:
        raw = self._cmd("HGETALL", self._key("user", user_id)) or []
        data = dict(zip(raw[::2], raw[1::2]))
        out = {k: (json.loads(data[k]) if k in data else None) for k in SETTINGS}
        return out

    def set_setting(self, user_id: int, **values) -> None:
        unknown = set(values) - set(SETTINGS)
        if unknown:
            raise ValueError(f"unknown settings: {unknown}")
        key = self._key("user", user_id)
        for k, v in values.items():
            if v is None:
                self._cmd("HDEL", key, k)
            else:
                self._cmd("HSET", key, k, json.dumps(v))

    def reset_settings(self, user_id: int) -> None:
        self._cmd("DEL", self._key("user", user_id))

    def get_user_provider(self, user_id: int, provider: str) -> dict | None:
        raw = self._cmd("HGET", self._key("userprov", user_id), provider)
        return json.loads(raw) if raw else None

    def set_user_provider(self, user_id: int, provider: str, api_key: str | None = None,
                          base_url: str | None = None, default_model: str | None = None) -> None:
        current = self.get_user_provider(user_id, provider) or {}
        for key, value in (("api_key", api_key), ("base_url", base_url), ("default_model", default_model)):
            if value is not None:
                current[key] = value
        self._cmd("HSET", self._key("userprov", user_id), provider, json.dumps(current))

    def delete_user_provider(self, user_id: int, provider: str) -> None:
        self._cmd("HDEL", self._key("userprov", user_id), provider)

    def user_providers(self, user_id: int) -> dict[str, dict]:
        raw = self._cmd("HGETALL", self._key("userprov", user_id)) or []
        return {k: json.loads(v) for k, v in zip(raw[::2], raw[1::2])}

    def add_message(self, chat_id: int, user_id: int, role: str, content: str) -> None:
        key = self._key("hist", chat_id, user_id)
        self._cmd("RPUSH", key, json.dumps({"role": role, "content": content}))
        self._cmd("LTRIM", key, -HISTORY_CAP, -1)

    def history(self, chat_id: int, user_id: int, limit: int) -> list[dict]:
        if limit <= 0:
            return []
        return [json.loads(x) for x in self._cmd("LRANGE", self._key("hist", chat_id, user_id), -limit, -1)]

    def clear_history(self, chat_id: int, user_id: int) -> None:
        self._cmd("DEL", self._key("hist", chat_id, user_id))

    def allow(self, user_id: int) -> None:
        self._cmd("SADD", self._key("allowed"), user_id)

    def deny(self, user_id: int) -> None:
        self._cmd("SREM", self._key("allowed"), user_id)

    def allowed_ids(self) -> set[int]:
        return {int(x) for x in self._cmd("SMEMBERS", self._key("allowed")) or []}

    def record_tps(self, provider: str, model: str, tps: float) -> None:
        current = self.get_tps(provider, model)
        avg, count = rolling_mean(*(current or (None, 0)), tps)
        self._cmd("HSET", self._key("stats"), f"{provider}|{model}", json.dumps([avg, count]))

    def get_tps(self, provider: str, model: str) -> tuple[float, int] | None:
        raw = self._cmd("HGET", self._key("stats"), f"{provider}|{model}")
        return tuple(json.loads(raw)) if raw else None

    def get_catalog(self, provider: str) -> tuple[float, list[dict]] | None:
        raw = self._cmd("GET", self._key("catalog", provider))
        return tuple(json.loads(raw)) if raw else None

    def set_catalog(self, provider: str, fetched_at: float, models: list[dict]) -> None:
        self._cmd("SET", self._key("catalog", provider), json.dumps([fetched_at, models], default=str))

    def set_benchmark(self, run: dict) -> None:
        self._cmd("SET", self._key("benchmark"), json.dumps(run))

    def get_benchmark(self) -> dict | None:
        raw = self._cmd("GET", self._key("benchmark"))
        return json.loads(raw) if raw else None


def open_storage(url: str):
    if url.startswith("sqlite:///"):
        return SQLiteStorage(url.removeprefix("sqlite:///"))
    if url == "upstash":
        return UpstashStorage(os.environ["UPSTASH_REDIS_REST_URL"], os.environ["UPSTASH_REDIS_REST_TOKEN"])
    raise ValueError(f"unsupported STORAGE_URL: {url}")
