import re
import hashlib
from pathlib import Path
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.progress import track

from src.loaders import load_source, SUPPORTED_EXTENSIONS_STR

console = Console()

CHUNK_SIZE = 500        
CHUNK_OVERLAP = 80      
TOP_K = 5               


def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        start += size - overlap
    return [c for c in chunks if len(c) > 40]


def _source_id(source: str) -> str:
    return hashlib.md5(source.encode()).hexdigest()[:12]


class RAGEngine:
    def __init__(self, db_path: str = "./.rag_db"):
        self.db_path = db_path
        self.embedder = None
        self.chroma_client = None
        self.collection = None
        self._init_db()

    def _init_db(self):
        self.chroma_client = chromadb.PersistentClient(path=self.db_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name="doc_chunks",
            metadata={"hnsw:space": "cosine"},
        )

    def _get_embedder(self) -> SentenceTransformer:
        if self.embedder is None:
            console.print("[dim]Loading embedding model (first run may take a moment)…[/dim]")
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        return self.embedder

    def ingest(self, source: str) -> int:
        source_id = _source_id(source)

        existing = self.collection.get(where={"source_id": source_id}, limit=1)
        if existing["ids"]:
            console.print(f"[yellow]'{source}' is already indexed — skipping.[/yellow]")
            return 0

        console.print(f"[cyan]Loading[/cyan] {source}…")
        try:
            display_name, pages = load_source(source)
        except Exception as e:
            console.print(f"[red]Failed to load '{source}': {e}[/red]")
            return 0

        if not pages:
            console.print(f"[red]No extractable text found in '{source}'.[/red]")
            return 0

        all_chunks, metadatas, ids = [], [], []
        for section_label, section_text in pages:
            for chunk in _chunk_text(section_text):
                chunk_id = hashlib.md5(f"{source_id}:{chunk[:80]}".encode()).hexdigest()
                all_chunks.append(chunk)
                metadatas.append({
                    "source_id": source_id,
                    "filename": display_name,
                    "page": str(section_label),
                    "source_type": _infer_type(source),
                })
                ids.append(chunk_id)

        seen, unique = set(), []
        for i, cid in enumerate(ids):
            if cid not in seen:
                seen.add(cid)
                unique.append(i)
        all_chunks = [all_chunks[i] for i in unique]
        metadatas  = [metadatas[i]  for i in unique]
        ids        = [ids[i]        for i in unique]

        console.print(f"[cyan]Embedding[/cyan] {len(all_chunks)} chunks from {len(pages)} sections…")
        embedder = self._get_embedder()

        batch_size = 64
        embeddings = []
        for start in track(range(0, len(all_chunks), batch_size), description="Embedding"):
            batch = all_chunks[start:start + batch_size]
            vecs = embedder.encode(batch, show_progress_bar=False)
            embeddings.extend(vecs.tolist())

        self.collection.add(
            ids=ids,
            documents=all_chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        console.print(f"[green]✓ Indexed '{display_name}' — {len(all_chunks)} chunks stored.[/green]")
        return len(all_chunks)

    def retrieve(
        self,
        query: str,
        k: int = TOP_K,
        filename_filter: Optional[str] = None,
        source_type_filter: Optional[str] = None,
    ) -> list[dict]:
        
        if self.collection.count() == 0:
            return []

        embedder = self._get_embedder()
        query_vec = embedder.encode([query])[0].tolist()

        where = None
        if filename_filter and source_type_filter:
            where = {"$and": [{"filename": filename_filter}, {"source_type": source_type_filter}]}
        elif filename_filter:
            where = {"filename": filename_filter}
        elif source_type_filter:
            where = {"source_type": source_type_filter}

        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=min(k, self.collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text": doc,
                "filename": meta["filename"],
                "page": meta["page"],
                "source_type": meta.get("source_type", "unknown"),
                "score": round(1 - dist, 4),
            })
        return chunks

    def list_documents(self) -> list[dict]:
        """Return list of indexed sources as dicts with name and type."""
        if self.collection.count() == 0:
            return []
        all_meta = self.collection.get(include=["metadatas"])["metadatas"]
        seen: dict[str, str] = {}
        for m in all_meta:
            seen[m["filename"]] = m.get("source_type", "unknown")
        return [{"name": k, "type": v} for k, v in sorted(seen.items())]

    def remove_document(self, filename: str) -> int:
        existing = self.collection.get(where={"filename": filename})
        ids = existing["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def clear_all(self):
        self.chroma_client.delete_collection("doc_chunks")
        self.collection = self.chroma_client.get_or_create_collection(
            name="doc_chunks",
            metadata={"hnsw:space": "cosine"},
        )


def _infer_type(source: str) -> str:
    if source.startswith("http://") or source.startswith("https://"):
        return "url"
    ext = Path(source).suffix.lower()
    return {
        ".pdf": "pdf",
        ".docx": "docx",
        ".doc": "docx",
        ".txt": "txt",
        ".md": "markdown",
        ".rst": "text",
    }.get(ext, "unknown")
