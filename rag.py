"""Reusable document parsing, chunking, and vector retrieval helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
from pypdf import PdfReader


class UploadedDocument(Protocol):
    """The small subset of Streamlit's uploaded-file interface used here."""

    name: str

    def getvalue(self) -> bytes:
        """Return the complete uploaded file as bytes."""
        ...


@dataclass(frozen=True)
class DocumentIndex:
    """In-memory collection of text chunks and their normalized vectors."""

    chunks: tuple[str, ...]
    sources: tuple[str, ...]
    embeddings: np.ndarray

    @property
    def is_empty(self) -> bool:
        """Return whether the index has any searchable chunks."""
        return not self.chunks


@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieved text segment, its similarity, and original file name."""

    text: str
    score: float
    source: str


def extract_document_text(filename: str, contents: bytes) -> str:
    """Extract UTF-8 text or PDF page text from an uploaded reference file."""
    if filename.lower().endswith(".pdf"):
        from io import BytesIO

        reader = PdfReader(BytesIO(contents))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    return contents.decode("utf-8", errors="replace")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping character windows for semantic retrieval."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size.")

    chunks: list[str] = []
    step = chunk_size - overlap
    covered_until = 0
    for start in range(0, len(text), step):
        end = min(start + chunk_size, len(text))
        # Do not keep a final window that is entirely covered by the preceding
        # chunk; it adds a duplicate passage without adding searchable text.
        if end <= covered_until:
            continue
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            covered_until = end
    return chunks


def build_document_index(
    documents: list[UploadedDocument],
    embed_texts: Callable[[list[str]], np.ndarray],
    chunk_size: int = 800,
    overlap: int = 150,
) -> DocumentIndex:
    """Parse, split, and embed all uploaded documents into one index.

    ``embed_texts`` is injected so document preparation can be tested without
    making network requests and can use a provider other than OpenRouter.
    """
    chunks: list[str] = []
    sources: list[str] = []

    for document in documents:
        text = extract_document_text(document.name, document.getvalue())
        document_chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        chunks.extend(document_chunks)
        sources.extend([document.name] * len(document_chunks))

    if not chunks:
        return DocumentIndex(
            chunks=(),
            sources=(),
            embeddings=np.empty((0, 0), dtype=np.float32),
        )

    embeddings = embed_texts(chunks)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError("Embedding provider returned an invalid document-vector shape.")

    return DocumentIndex(
        chunks=tuple(chunks),
        sources=tuple(sources),
        embeddings=embeddings,
    )


def retrieve_chunks(
    query: str,
    index: DocumentIndex,
    embed_texts: Callable[[list[str]], np.ndarray],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """Return up to ``top_k`` chunks ordered by cosine similarity."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if index.is_empty:
        return []

    query_vectors = embed_texts([query])
    if query_vectors.ndim != 2 or query_vectors.shape[0] != 1:
        raise ValueError("Embedding provider returned an invalid query-vector shape.")
    query_vector = query_vectors[0]
    if query_vector.shape[0] != index.embeddings.shape[1]:
        raise ValueError("Query and document embeddings have incompatible dimensions.")

    scores = index.embeddings @ query_vector
    best_indices = np.argsort(scores)[::-1][:top_k]
    return [
        RetrievedChunk(
            text=index.chunks[int(index_position)],
            score=float(scores[index_position]),
            source=index.sources[int(index_position)],
        )
        for index_position in best_indices
    ]
