from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.syntax import Syntax

console = Console()

def print_chunk_detail(chunk: dict, index: int = 1):
    header = (
        f"[bold cyan]Chunk {index}[/bold cyan]  "
        f"[dim]{chunk['filename']}[/dim]  "
        f"§ {chunk['page']}  "
        f"score [bold]{chunk['score']:.2%}[/bold]"
    )
    console.print(Panel(chunk["text"], title=header, border_style="dim"))


def print_chunks(chunks: list[dict], title: str = "Retrieved Chunks"):
    if not chunks:
        console.print("[yellow]No chunks to display.[/yellow]")
        return
    console.print(f"\n[bold]{title}[/bold]  ({len(chunks)} chunks)\n")
    for i, c in enumerate(chunks, 1):
        print_chunk_detail(c, i)

def export_chunks(
    chunks: list[dict],
    output_path: str,
    fmt: str = "markdown",
    query: Optional[str] = None,
):
  
    path = Path(output_path)

    if fmt == "json":
        payload = {
            "exported_at": datetime.now().isoformat(),
            "query": query,
            "chunks": chunks,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        console.print(f"[green]✓ Exported {len(chunks)} chunks → {path}[/green]")
        return

    # Markdown
    lines = [
        f"# RAG Export\n",
        f"**Exported at:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  \n",
    ]
    if query:
        lines.append(f"**Query:** {query}  \n")
    lines.append(f"**Chunks:** {len(chunks)}\n\n---\n")

    for i, c in enumerate(chunks, 1):
        lines.append(
            f"## Chunk {i} — {c['filename']}  §{c['page']}  "
            f"(score: {c['score']:.2%})\n\n"
            f"{c['text']}\n\n---\n"
        )

    path.write_text("".join(lines), encoding="utf-8")
    console.print(f"[green]✓ Exported {len(chunks)} chunks → {path}[/green]")


def keyword_search(
    collection,           
    keyword: str,
    case_sensitive: bool = False,
    max_results: int = 20,
) -> list[dict]:
    
    if collection.count() == 0:
        return []

    all_docs = collection.get(include=["documents", "metadatas"])
    pattern  = re.compile(
        re.escape(keyword),
        0 if case_sensitive else re.IGNORECASE,
    )

    matches = []
    for doc, meta in zip(all_docs["documents"], all_docs["metadatas"]):
        if pattern.search(doc):
            hits = len(pattern.findall(doc))
            matches.append({
                "text":        doc,
                "filename":    meta["filename"],
                "page":        meta["page"],
                "source_type": meta.get("source_type", "unknown"),
                "score":       1.0,      # not a semantic score
                "keyword_hits": hits,
            })

    matches.sort(key=lambda x: (-x["keyword_hits"], x["filename"], str(x["page"])))
    return matches[:max_results]

def build_toc(collection, filename: Optional[str] = None) -> list[dict]:
    
    if collection.count() == 0:
        return []

    where = {"filename": filename} if filename else None
    result = collection.get(
        where=where,
        include=["metadatas"],
        limit=10_000,
    )

    seen: set[tuple] = set()
    entries = []
    for meta in result["metadatas"]:
        key = (meta["filename"], str(meta["page"]))
        if key not in seen:
            seen.add(key)
            entries.append({
                "filename":    meta["filename"],
                "page":        meta["page"],
                "source_type": meta.get("source_type", "unknown"),
            })

    entries.sort(key=lambda x: (x["filename"], str(x["page"])))
    return entries


def print_toc(collection, filename: Optional[str] = None):
    entries = build_toc(collection, filename)
    if not entries:
        console.print("[yellow]No entries found.[/yellow]")
        return

    table = Table(
        title="Table of Contents",
        show_header=True,
        header_style="bold cyan",
        box=None,
    )
    table.add_column("Source", style="cyan", max_width=40)
    table.add_column("Section / Page")
    table.add_column("Type", style="dim")

    for e in entries:
        table.add_row(e["filename"], str(e["page"]), e["source_type"])

    console.print(table)

def summarise_document(
    llm_client,
    collection,
    filename: str,
    max_chunks: int = 20,
) -> str:
    
    result = collection.get(
        where={"filename": filename},
        include=["documents", "metadatas"],
        limit=max_chunks,
    )

    if not result["ids"]:
        return f"No content found for '{filename}'."

    chunks = [
        {
            "text":     doc,
            "filename": meta["filename"],
            "page":     meta["page"],
            "score":    1.0,
            "source_type": meta.get("source_type", "unknown"),
        }
        for doc, meta in zip(result["documents"], result["metadatas"])
    ]

    question = (
        f"Please produce a structured summary of '{filename}'. "
        "Include: (1) main topic, (2) key points as bullet list, "
        "(3) notable details or data, (4) any conclusions or recommendations."
    )

    console.print(f"\n[bold]Summary of [cyan]{filename}[/cyan][/bold]\n")
    summary = llm_client.answer(question, chunks, stream=True)
    return summary
