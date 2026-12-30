"""Send alerts to Telegram through the Bot API (plain HTTPS, no polling, no commands).

Setup (once):
  1. In Telegram, message @BotFather, send /newbot, follow the steps. It gives you a bot token.
  2. Send any message to your new bot, then run:  python scripts/run_alerts.py --find-chat
     It prints your chat id.
  3. Put both in .env (never commit it):
       TELEGRAM_BOT_TOKEN=...
       TELEGRAM_CHAT_ID=...
"""
from __future__ import annotations

import os
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[3]
API = "https://api.telegram.org/bot{token}/{method}"
CAPTION_LIMIT = 1024
TEXT_LIMIT = 4096


def _env() -> tuple[str, str]:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()


class Telegram:
    def __init__(self, token: str | None = None, chat_id: str | None = None, client: httpx.Client | None = None):
        env_token, env_chat = _env()
        self.token = token or env_token
        self.chat_id = chat_id or env_chat
        self.client = client or httpx.Client(timeout=30)

    @property
    def configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def _call(self, method: str, data: dict, files: dict | None = None) -> dict:
        r = self.client.post(API.format(token=self.token, method=method), data=data, files=files)
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code != 200 or not body.get("ok"):
            # never echo the URL: it contains the token
            raise RuntimeError(f"Telegram {method} failed ({r.status_code}): {body.get('description', r.text[:200])}")
        return body["result"]

    def send_text(self, text: str) -> None:
        self._call("sendMessage", {"chat_id": self.chat_id, "text": text[:TEXT_LIMIT], "parse_mode": "HTML",
                                   "disable_web_page_preview": "true"})

    def send_photo(self, path: Path, caption: str) -> None:
        """Photo with the alert as caption; if the text is too long for a caption, it follows as a message."""
        short = caption if len(caption) <= CAPTION_LIMIT else caption.split("\n")[0]
        with open(path, "rb") as f:
            self._call("sendPhoto", {"chat_id": self.chat_id, "caption": short, "parse_mode": "HTML"},
                       files={"photo": (Path(path).name, f, "image/png")})
        if short != caption:
            self.send_text(caption)

    def find_chats(self) -> list[tuple[str, str]]:
        """(chat id, name) of everyone who recently messaged the bot."""
        updates = self._call("getUpdates", {})
        seen = {}
        for u in updates:
            chat = (u.get("message") or u.get("channel_post") or {}).get("chat")
            if chat:
                seen[str(chat["id"])] = chat.get("title") or chat.get("first_name") or chat.get("username") or ""
        return list(seen.items())
