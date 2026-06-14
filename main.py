import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule
from rich.prompt import Prompt

from src.rag_engine import RAGEngine
from src.llm_client import LLMClient
from src.loaders import SUPPORTED_EXTENSIONS_STR, is_url
from src.auth import AuthManager, AuthError, ANONYMOUS_USER
from src.token_tracker import TokenTracker, TokenLimitExceeded
from src.content_manager import (
    print_chunks, export_chunks, keyword_search,
    print_toc, summarise_document,
)

console = Console()
DB_PATH = "./.rag_db"

TYPE_ICONS = {
    "pdf":      "📄",
    "docx":     "📝",
    "txt":      "📃",
    "markdown": "📃",
    "text":     "📃",
    "url":      "🌐",
    "unknown":  "❓",
}

def _get_engine()  -> RAGEngine:   return RAGEngine(db_path=DB_PATH)
def _get_auth()    -> AuthManager: return AuthManager(db_path=DB_PATH)
def _get_tracker() -> TokenTracker: return TokenTracker(db_path=DB_PATH)


def _resolve_user(token: str | None) -> str:
    auth = _get_auth()
    try:
        return auth.validate(token or "")
    except AuthError as e:
        console.print(f"[red bold]Access denied:[/red bold] {e}")
        sys.exit(1)


def _show_sources(chunks: list[dict]):
    if not chunks:
        return
    table = Table(title="Sources used", show_header=True,
                  header_style="bold cyan", box=None)
    table.add_column("", width=3)
    table.add_column("File / URL", style="cyan", no_wrap=True, max_width=40)
    table.add_column("Section", justify="right")
    table.add_column("Relevance", justify="right")
    table.add_column("Preview", max_width=50)
    for c in chunks:
        icon = TYPE_ICONS.get(c.get("source_type", "unknown"), "❓")
        table.add_row(
            icon,
            c["filename"],
            str(c["page"]),
            f"{c['score']:.2%}",
            c["text"][:65].replace("\n", " ") + "…",
        )
    console.print(table)

@click.group()
def cli():
    pass


@cli.command()
@click.argument("sources", nargs=-1, required=True)
@click.option("--token", "-T", envvar="RAG_TOKEN", default=None,
              help="Access token (or set RAG_TOKEN env var).")
def ingest(sources, token):
    _resolve_user(token)   # auth check
    engine = _get_engine()
    total = 0
    for source in sources:
        if not is_url(source) and not os.path.exists(source):
            console.print(f"[red]File not found: {source}[/red]")
            continue
        try:
            total += engine.ingest(source)
        except Exception as e:
            console.print(f"[red]Error ingesting '{source}': {e}[/red]")
    console.print(f"\n[bold green]Done.[/bold green] {total} chunks added from {len(sources)} source(s).")

@cli.command()
@click.option("--token", "-T", envvar="RAG_TOKEN", default=None,
              help="Access token (or set RAG_TOKEN env var).")
@click.option("--file", "-f", default=None, help="Restrict to a specific filename.")
@click.option("--type", "-t", "src_type",
              type=click.Choice(["pdf","docx","txt","markdown","url"]),
              default=None, help="Restrict by source type.")
@click.option("--top-k", "-k", default=5, show_default=True,
              help="Context chunks per query.")
@click.option("--show-sources/--no-sources", default=True, show_default=True)
def chat(token, file, src_type, top_k, show_sources):
    """Interactive Q&A with your knowledge base."""
    user   = _resolve_user(token)
    engine = _get_engine()
    docs   = engine.list_documents()

    if not docs:
        console.print(Panel(
            "[yellow]No documents indexed yet.[/yellow]\n\n"
            "  [bold cyan]python main.py ingest report.pdf[/bold cyan]\n"
            "  [bold cyan]python main.py ingest https://example.com/page[/bold cyan]",
            title="Empty Knowledge Base",
        ))
        return

    try:
        llm = LLMClient(db_path=DB_PATH)
    except EnvironmentError as e:
        console.print(f"[red]{e}[/red]")
        return

    tracker = _get_tracker()
    tracker.print_usage(user)

    doc_lines = "\n".join(
        f"  {TYPE_ICONS.get(d['type'],'❓')} {d['name']}"
        for d in docs
    )
    console.print(Panel(
        f"[bold]RAG Chat[/bold]  [dim](user: {user})[/dim]\n\n"
        f"Indexed sources:\n{doc_lines}\n\n"
        "Commands: [bold]/sources[/bold] · [bold]/list[/bold] · "
        "[bold]/usage[/bold] · [bold]/clear[/bold] · [bold]/quit[/bold]",
        title="🔍 Ready", border_style="cyan",
    ))

    history: list[dict] = []
    show_src = show_sources

    while True:
        try:
            question = Prompt.ask(f"\n[bold cyan]{user}[/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye![/dim]")
            break

        if not question:
            continue
        if question.lower() in ("/quit", "/exit", "/q"):
            console.print("[dim]Goodbye![/dim]")
            break
        if question.lower() == "/list":
            for d in engine.list_documents():
                console.print(f"  {TYPE_ICONS.get(d['type'],'❓')} {d['name']}")
            continue
        if question.lower() == "/usage":
            tracker.print_usage(user)
            continue
        if question.lower() == "/clear":
            history.clear()
            console.print("[dim]History cleared.[/dim]")
            continue
        if question.lower() == "/sources":
            show_src = not show_src
            console.print(f"[dim]Sources {'on' if show_src else 'off'}.[/dim]")
            continue

        chunks = engine.retrieve(question, k=top_k,
                                 filename_filter=file,
                                 source_type_filter=src_type)
        if not chunks:
            console.print("[yellow]No relevant content found.[/yellow]")
            continue

        console.print(Rule("[bold]Assistant[/bold]", style="green"))
        try:
            answer = llm.answer(question, chunks, history=history, user=user)
        except TokenLimitExceeded as e:
            console.print(f"\n[red bold]⛔ {e}[/red bold]")
            break

        history.append({"role": "user",      "content": question})
        history.append({"role": "assistant",  "content": answer})
        history = history[-12:]

        if show_src:
            console.print()
            _show_sources(chunks)

@cli.command("list")
@click.option("--token", "-T", envvar="RAG_TOKEN", default=None)
def list_docs(token):
    """List all indexed sources."""
    _resolve_user(token)
    engine = _get_engine()
    docs = engine.list_documents()
    if not docs:
        console.print("[yellow]No sources indexed.[/yellow]")
    else:
        console.print(f"\n[bold]Indexed sources ({len(docs)}):[/bold]")
        for d in docs:
            console.print(f"  {TYPE_ICONS.get(d['type'],'❓')} [cyan]{d['name']}[/cyan]  [dim]{d['type']}[/dim]")


@cli.command()
@click.argument("filename")
@click.option("--token", "-T", envvar="RAG_TOKEN", default=None)
def remove(filename, token):
    """Remove a source from the index by display name."""
    _resolve_user(token)
    engine = _get_engine()
    n = engine.remove_document(filename)
    if n:
        console.print(f"[green]Removed {n} chunks for '{filename}'.[/green]")
    else:
        console.print(f"[yellow]No chunks found for '{filename}'.[/yellow]")


@cli.command()
@click.confirmation_option(prompt="Delete ALL indexed data?")
@click.option("--token", "-T", envvar="RAG_TOKEN", default=None)
def clear(token):
    """Wipe the entire vector store."""
    _resolve_user(token)
    _get_engine().clear_all()
    console.print("[green]Knowledge base cleared.[/green]")


@cli.command()
@click.argument("keyword")
@click.option("--token", "-T", envvar="RAG_TOKEN", default=None)
@click.option("--case-sensitive", is_flag=True, default=False)
@click.option("--limit", default=20, show_default=True)
def search(keyword, token, case_sensitive, limit):
    """Keyword search across all indexed content (exact match)."""
    _resolve_user(token)
    engine  = _get_engine()
    matches = keyword_search(engine.collection, keyword,
                             case_sensitive=case_sensitive, max_results=limit)
    if not matches:
        console.print(f"[yellow]No matches for '{keyword}'.[/yellow]")
    else:
        console.print(f"\n[bold]{len(matches)} match(es) for '[cyan]{keyword}[/cyan]':[/bold]\n")
        print_chunks(matches, title=f"Keyword: {keyword}")


@cli.command()
@click.argument("filename")
@click.option("--token", "-T", envvar="RAG_TOKEN", default=None)
def summary(filename, token):
    """Ask Claude to summarise an indexed document."""
    user = _resolve_user(token)
    engine = _get_engine()
    try:
        llm = LLMClient(db_path=DB_PATH)
    except EnvironmentError as e:
        console.print(f"[red]{e}[/red]")
        return
    try:
        summarise_document(llm, engine.collection, filename)
    except TokenLimitExceeded as e:
        console.print(f"[red bold]⛔ {e}[/red bold]")


@cli.command()
@click.option("--token", "-T", envvar="RAG_TOKEN", default=None)
@click.option("--file", "-f", default=None, help="Filter to a specific source.")
def toc(token, file):
    """Show a table of contents for indexed sources."""
    _resolve_user(token)
    engine = _get_engine()
    print_toc(engine.collection, filename=file)


@cli.command("export")
@click.argument("query")
@click.argument("output_file")
@click.option("--token", "-T", envvar="RAG_TOKEN", default=None)
@click.option("--fmt", type=click.Choice(["markdown", "json"]), default="markdown",
              show_default=True)
@click.option("--top-k", "-k", default=10, show_default=True)
def export_cmd(query, output_file, token, fmt, top_k):

    _resolve_user(token)
    engine = _get_engine()
    chunks = engine.retrieve(query, k=top_k)
    if not chunks:
        console.print("[yellow]No relevant chunks found.[/yellow]")
        return
    export_chunks(chunks, output_file, fmt=fmt, query=query)

@cli.group()
def auth():
    """Manage access tokens and authentication."""
    pass


@auth.command("enable")
def auth_enable():
    """Require tokens for all commands."""
    _get_auth().enable_auth()


@auth.command("disable")
def auth_disable():
    """Allow access without tokens."""
    _get_auth().disable_auth()


@auth.command("create-token")
@click.option("--user", "-u", required=True, help="Username for this token.")
@click.option("--expires", default=None,
              help="Expiry date ISO format, e.g. 2025-12-31. Default: never.")
def auth_create(user, expires):
    """Create a new access token for a user."""
    mgr = _get_auth()
    raw = mgr.create_token(user, expires=expires)
    console.print(f"\n[bold green]Token created for '[cyan]{user}[/cyan]':[/bold green]")
    console.print(f"\n  [bold yellow]{raw}[/bold yellow]\n")
    console.print("[dim]⚠  This is the only time the token is shown. Store it safely.[/dim]\n")


@auth.command("revoke")
@click.argument("token_value")
def auth_revoke(token_value):
    """Revoke a specific token."""
    mgr = _get_auth()
    if mgr.revoke_token(token_value):
        console.print("[green]Token revoked.[/green]")
    else:
        console.print("[yellow]Token not found.[/yellow]")


@auth.command("revoke-user")
@click.argument("username")
def auth_revoke_user(username):
    """Revoke all tokens for a user."""
    mgr = _get_auth()
    n = mgr.revoke_user(username)
    console.print(f"[green]Revoked {n} token(s) for '{username}'.[/green]" if n
                  else f"[yellow]No active tokens for '{username}'.[/yellow]")


@auth.command("list")
def auth_list():
    """List all tokens (admin view)."""
    _get_auth().print_tokens()

@cli.command()
@click.option("--token", "-T", envvar="RAG_TOKEN", default=None)
@click.option("--all-users", is_flag=True, default=False,
              help="Show all users (admin).")
def usage(token, all_users):
    """Show today's token usage."""
    user    = _resolve_user(token)
    tracker = _get_tracker()
    if all_users:
        tracker.print_all_users()
    else:
        tracker.print_usage(user)


if __name__ == "__main__":
    cli()
