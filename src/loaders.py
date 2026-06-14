from __future__ import annotations

import re
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from rich.console import Console

console = Console()

Pages = list[tuple[str, str]]

def load_pdf(path: str) -> Pages:
    from pypdf import PdfReader
    reader = PdfReader(path)
    pages: Pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((f"p.{i}", text))
    return pages


def load_docx(path: str) -> Pages:
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx is required for .docx files: pip install python-docx")

    doc = Document(path)
    sections: Pages = []
    current_heading = "Document"
    buffer: list[str] = []

    def flush():
        text = " ".join(buffer).strip()
        if text:
            sections.append((current_heading, text))
        buffer.clear()

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if para.style.name.startswith("Heading"):
            flush()
            current_heading = text
        else:
            buffer.append(text)

    flush()

    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            sections.append(("Table", "\n".join(rows)))

    return sections or [("Document", "\n".join(p.text for p in doc.paragraphs if p.text.strip()))]

def load_text(path: str) -> Pages:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    paragraphs = re.split(r"\n{2,}", text)
    pages: Pages = []
    chunk_size = 2000  
    buffer, sec = "", 1
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(buffer) + len(para) > chunk_size:
            if buffer:
                pages.append((f"sec.{sec}", buffer.strip()))
                sec += 1
            buffer = para
        else:
            buffer = (buffer + "\n\n" + para).strip()
    if buffer:
        pages.append((f"sec.{sec}", buffer.strip()))
    return pages

def load_url(url: str) -> Pages:
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError(
            "requests and beautifulsoup4 are required for URLs:\n"
            "  pip install requests beautifulsoup4"
        )

    console.print(f"[dim]Fetching {url} …[/dim]")
    headers = {"User-Agent": "Mozilla/5.0 (RAG-bot/1.0)"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    pages: Pages = []

    headings = soup.find_all(re.compile(r"^h[1-3]$"))
    if headings:
        for heading in headings:
            section_title = heading.get_text(separator=" ", strip=True)
            parts = []
            for sib in heading.find_next_siblings():
                if sib.name and re.match(r"^h[1-3]$", sib.name):
                    break
                t = sib.get_text(separator=" ", strip=True)
                if t:
                    parts.append(t)
            body = " ".join(parts).strip()
            if body:
                pages.append((section_title, body))
    else:
        body = " ".join(
            p.get_text(separator=" ", strip=True)
            for p in soup.find_all("p")
            if p.get_text(strip=True)
        )
        if body:
            pages.append(("Page", body))

    return pages

_LOADERS: dict[str, Callable[[str], Pages]] = {
    ".pdf":  load_pdf,
    ".docx": load_docx,
    ".doc":  load_docx,
    ".txt":  load_text,
    ".md":   load_text,
    ".rst":  load_text,
}

SUPPORTED_EXTENSIONS = list(_LOADERS.keys())
SUPPORTED_EXTENSIONS_STR = ", ".join(SUPPORTED_EXTENSIONS) + ", http/https URLs"


def is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in ("http", "https")


def load_source(source: str) -> tuple[str, Pages]:
    if is_url(source):
        parsed = urlparse(source)
        name = parsed.netloc + parsed.path.rstrip("/").replace("/", "_")
        if not name:
            name = parsed.netloc
        name = re.sub(r"[^\w\-.]", "_", name)[:80] + ".url"
        pages = load_url(source)
        return name, pages

    path = Path(source)
    ext = path.suffix.lower()
    if ext not in _LOADERS:
        raise ValueError(
            f"Unsupported file type '{ext}'.\n"
            f"Supported: {SUPPORTED_EXTENSIONS_STR}"
        )
    pages = _LOADERS[ext](str(path))
    return path.name, pages
