from __future__ import annotations

import json
import secrets
import hashlib
from datetime import datetime, date
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table

console = Console()

AUTH_FILE_NAME  = "auth.json"
TOKEN_PREFIX    = "rag_"
ANONYMOUS_USER  = "anonymous"     


class AuthError(Exception):
    pass

class AuthManager:

    def __init__(self, db_path: str = "./.rag_db"):
        self._path = Path(db_path) / AUTH_FILE_NAME
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict = self._load()

    def _load(self) -> dict:
        if self._path.exists():
            try:
                return json.loads(self._path.read_text())
            except (json.JSONDecodeError, OSError):
                pass
        return {"require_auth": False, "tokens": {}}

    def _save(self):
        self._path.write_text(json.dumps(self._data, indent=2))

    @property
    def auth_required(self) -> bool:
        return self._data.get("require_auth", False)

    def enable_auth(self):
        self._data["require_auth"] = True
        self._save()
        console.print("[green]✓ Auth enabled. All users must supply a valid token.[/green]")

    def disable_auth(self):
        self._data["require_auth"] = False
        self._save()
        console.print("[yellow]Auth disabled. Anyone can access the project.[/yellow]")

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def create_token(
        self,
        user: str,
        expires: Optional[str] = None,   
    ) -> str:
        
        raw   = TOKEN_PREFIX + secrets.token_hex(16)
        hashed = self._hash(raw)
        self._data["tokens"][hashed] = {
            "user":       user,
            "created_at": date.today().isoformat(),
            "expires":    expires,
            "active":     True,
        }
        self._save()
        return raw

    def revoke_token(self, raw_token: str) -> bool:
        hashed = self._hash(raw_token)
        if hashed in self._data["tokens"]:
            self._data["tokens"][hashed]["active"] = False
            self._save()
            return True
        return False

    def revoke_user(self, user: str) -> int:
        count = 0
        for rec in self._data["tokens"].values():
            if rec["user"] == user and rec["active"]:
                rec["active"] = False
                count += 1
        if count:
            self._save()
        return count

    def validate(self, raw_token: str) -> str:
        if not self.auth_required:
            return ANONYMOUS_USER

        if not raw_token:
            raise AuthError(
                "This project requires an access token.\n"
                "Ask the admin to run: python main.py auth create-token --user <name>"
            )

        hashed = self._hash(raw_token)
        rec = self._data["tokens"].get(hashed)

        if rec is None:
            raise AuthError("Invalid token.")
        if not rec.get("active", False):
            raise AuthError("Token has been revoked.")
        if rec.get("expires") and rec["expires"] < date.today().isoformat():
            raise AuthError(f"Token expired on {rec['expires']}.")

        return rec["user"]
    
    def print_tokens(self):
        tokens = self._data.get("tokens", {})
        if not tokens:
            console.print("[yellow]No tokens created yet.[/yellow]")
            return

        table = Table(title="Access Tokens", show_header=True,
                      header_style="bold cyan", box=None)
        table.add_column("User", style="cyan")
        table.add_column("Created")
        table.add_column("Expires")
        table.add_column("Status")

        for rec in tokens.values():
            active  = rec.get("active", False)
            expired = rec.get("expires") and rec["expires"] < date.today().isoformat()
            if not active:
                status = "[red]revoked[/red]"
            elif expired:
                status = "[red]expired[/red]"
            else:
                status = "[green]active[/green]"

            table.add_row(
                rec["user"],
                rec.get("created_at", "-"),
                rec.get("expires") or "never",
                status,
            )

        console.print(table)
        console.print(
            f"\n[dim]Auth is currently "
            f"{'[green]enabled[/green]' if self.auth_required else '[yellow]disabled[/yellow]'}.[/dim]"
        )
