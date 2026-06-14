from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table

console = Console()

DAILY_TOKEN_LIMIT = 200_000        
USAGE_FILE_NAME   = "token_usage.json"


class TokenLimitExceeded(Exception):
    def __init__(self, used: int, limit: int):
        self.used  = used
        self.limit = limit
        super().__init__(
            f"Daily token limit reached ({used:,} / {limit:,}). "
            "Resets at midnight."
        )


class TokenTracker:
    def __init__(self, db_path: str = "./.rag_db"):
        self._path = Path(db_path) / USAGE_FILE_NAME
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict = self._load()

    def _load(self) -> dict:
        if self._path.exists():
            try:
                return json.loads(self._path.read_text())
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save(self):
        self._path.write_text(json.dumps(self._data, indent=2))

    def _today(self) -> str:
        return date.today().isoformat()

    def _get_record(self, user: str) -> dict:
        rec = self._data.get(user, {})
        if rec.get("date") != self._today():
            rec = {"date": self._today(), "tokens": 0}
            self._data[user] = rec
        return rec

    def used_today(self, user: str) -> int:
        return self._get_record(user)["tokens"]

    def remaining(self, user: str) -> int:
        return max(0, DAILY_TOKEN_LIMIT - self.used_today(user))

    def check(self, user: str, estimated_tokens: int = 0):
        used = self.used_today(user)
        if used + estimated_tokens > DAILY_TOKEN_LIMIT:
            raise TokenLimitExceeded(used, DAILY_TOKEN_LIMIT)

    def record(self, user: str, input_tokens: int, output_tokens: int):
        rec = self._get_record(user)
        rec["tokens"] += input_tokens + output_tokens
        self._data[user] = rec
        self._save()
        return rec["tokens"]

    def reset(self, user: str):
        """Manually reset a user's daily counter."""
        self._data[user] = {"date": self._today(), "tokens": 0}
        self._save()

    def summary(self, user: str) -> dict:
        used  = self.used_today(user)
        limit = DAILY_TOKEN_LIMIT
        pct   = used / limit * 100
        return {
            "user":      user,
            "date":      self._today(),
            "used":      used,
            "limit":     limit,
            "remaining": max(0, limit - used),
            "pct":       round(pct, 1),
        }

    def print_usage(self, user: str):
        s   = self.summary(user)
        bar_width = 30
        filled    = int(bar_width * s["pct"] / 100)
        color     = "green" if s["pct"] < 70 else ("yellow" if s["pct"] < 90 else "red")
        bar       = f"[{color}]{'█' * filled}[/{color}]{'░' * (bar_width - filled)}"

        console.print(
            f"\n[dim]Token usage today ({s['date']}):[/dim] "
            f"{bar} [bold]{s['used']:,}[/bold] / {s['limit']:,} "
            f"([{color}]{s['pct']}%[/{color}])"
        )

    def print_all_users(self):
        if not self._data:
            console.print("[yellow]No usage data recorded yet.[/yellow]")
            return

        today = self._today()
        table = Table(title=f"Token Usage — {today}", show_header=True,
                      header_style="bold cyan", box=None)
        table.add_column("User", style="cyan")
        table.add_column("Date")
        table.add_column("Used", justify="right")
        table.add_column("Remaining", justify="right")
        table.add_column("%", justify="right")

        for user, rec in sorted(self._data.items()):
            used      = rec["tokens"] if rec.get("date") == today else 0
            remaining = max(0, DAILY_TOKEN_LIMIT - used)
            pct       = round(used / DAILY_TOKEN_LIMIT * 100, 1)
            color     = "green" if pct < 70 else ("yellow" if pct < 90 else "red")
            table.add_row(
                user,
                rec.get("date", "-"),
                f"{used:,}",
                f"{remaining:,}",
                f"[{color}]{pct}%[/{color}]",
            )
        console.print(table)
