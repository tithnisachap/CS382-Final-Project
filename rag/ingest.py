"""
Ingestion: load raw documents from disk, strip export noise, and split them
into overlapping, sentence-aligned chunks ready for embedding.
"""

import os
import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Chunk:
    chunk_id: str
    doc_title: str
    text: str


# --- Wikipedia export cleanup -----------------------------------------------
#
# These documents are Wikipedia articles saved via "print to text", which
# leaves two kinds of noise behind that would otherwise get embedded as if
# they were article content:
#
#   1. A page footer repeated at every page break, e.g.:
#        7/22/26, 5:40 PM Ben 10 - Wikipedia
#        https://en.wikipedia.org/wiki/Ben_10 1/12
#      Left in, these lines land mid-paragraph after chunking and pollute
#      otherwise on-topic chunks with timestamps and URLs.
#
#   2. A trailing citation list ("References"), "External links", and
#      Wikipedia's "Retrieved from ..." trailer. Never useful for answering
#      a question, and left in, it burns several chunks per document on
#      bare URLs instead of article content.
#
# Two independent signals mark where the citation list starts, and neither
# is reliable alone — both were checked against all 21 files before use:
#   - A numbered line ("N. ...") followed within a few lines by both a URL
#     and Wikipedia's "Retrieved <date>" access suffix. This is the
#     fingerprint of an actual citation. A naive "starts with a number and a
#     quote" version was tried first and rejected: it false-matched a
#     soundtrack track-listing ('1. "Song Title" 0:39') in one article, and
#     missed citations in another article that cites "Author (date). Title."
#     without a leading quote.
#   - The last standalone "References" heading. On its own this sometimes
#     lands mid-list rather than at its start (the heading's exact position
#     varies per article), but it's a useful fallback when no citation
#     matches the URL+date fingerprint (e.g. book-only citations with no URL).
# Whichever signal fires earlier is used, since a tighter cut only removes
# more citation noise — it was verified never to cut into real body text.
_PAGE_FOOTER_TIMESTAMP = re.compile(
    r"^\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*[AP]M\s.+-\s*Wikipedia$"
)
_PAGE_FOOTER_URL = re.compile(r"^https://en\.wikipedia\.org/wiki/\S+\s+\d+/\d+$")
_REFERENCES_HEADING = re.compile(r"^References$")
_CITATION_ENTRY_START = re.compile(r"^\d+\.\s")
_INLINE_CITATION_MARKER = re.compile(r"\[\d+\]")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

_CITATION_LOOKAHEAD_LINES = 12


def _find_citation_list_start(lines: List[str]) -> Optional[int]:
    for i, line in enumerate(lines):
        if _CITATION_ENTRY_START.match(line.strip()):
            window = " ".join(lines[i:i + _CITATION_LOOKAHEAD_LINES])
            if "Retrieved " in window and "http" in window:
                return i
    return None


def _find_references_heading(lines: List[str]) -> Optional[int]:
    cutoff = None
    for i, line in enumerate(lines):
        if _REFERENCES_HEADING.match(line.strip()):
            cutoff = i  # keep the LAST match — some articles reuse the word earlier
    return cutoff


def _strip_wikipedia_export_noise(lines: List[str]) -> List[str]:
    """Drop the trailing References/citation block and repeating page footers."""
    candidates = [
        idx
        for idx in (_find_citation_list_start(lines), _find_references_heading(lines))
        if idx is not None
    ]
    if candidates:
        lines = lines[:min(candidates)]

    return [
        line
        for line in lines
        if not _PAGE_FOOTER_TIMESTAMP.match(line.strip())
        and not _PAGE_FOOTER_URL.match(line.strip())
    ]


def load_documents(folder: str) -> List[dict]:
    """Load every .txt file in `folder`, strip export noise, and return
    {"title": ..., "text": ...} dicts."""
    docs = []

    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)

        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        lines = _strip_wikipedia_export_noise(lines)
        text = " ".join(lines)
        text = _INLINE_CITATION_MARKER.sub("", text)
        text = " ".join(text.split())  # collapse whitespace left by stripped lines

        title = os.path.splitext(filename)[0]

        docs.append({
            "title": title,
            "text": text,
        })

    return docs


def load_uploaded_document(filename: str, raw_bytes: bytes) -> dict:
    """Build a {"title", "text"} doc dict from an uploaded .txt file.

    Unlike load_documents(), this skips Wikipedia-specific export cleanup —
    uploads can be any plain-text document, not just Wikipedia print-to-text
    exports — and only collapses whitespace.
    """
    text = raw_bytes.decode("utf-8", errors="ignore")
    text = " ".join(text.split())
    title = os.path.splitext(filename)[0]
    return {"title": title, "text": text}


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]


def chunk_text(text: str, chunk_size: int = 250, overlap_sentences: int = 2) -> List[str]:
    """
    Split text into overlapping chunks along sentence boundaries.

    Chunking by whole sentences (rather than a fixed word count) keeps each
    chunk semantically coherent: a chunk that starts or ends mid-sentence
    embeds worse, because part of its meaning was pushed into the
    neighboring chunk. `chunk_size` is a target word budget per chunk, not a
    hard limit — a single long sentence is kept whole even if it exceeds it.
    `overlap_sentences` repeats that many trailing sentences at the start of
    the next chunk, so context isn't lost right at a chunk boundary.
    """
    sentences = _split_sentences(text)

    if not sentences:
        return []

    chunks = []
    current: List[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())

        if current and current_words + sentence_words > chunk_size:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_words = sum(len(s.split()) for s in current)

        current.append(sentence)
        current_words += sentence_words

    if current:
        chunks.append(" ".join(current))

    return chunks


def build_chunk_records(
    docs: List[dict],
    chunk_size: int = 250,
    overlap_sentences: int = 2,
) -> List[Chunk]:
    """Turn loaded documents into Chunk records."""

    records = []

    for doc in docs:
        pieces = chunk_text(
            doc["text"],
            chunk_size=chunk_size,
            overlap_sentences=overlap_sentences,
        )

        for i, piece in enumerate(pieces):
            records.append(
                Chunk(
                    chunk_id=f"{doc['title']}::{i}",
                    doc_title=doc["title"],
                    text=piece,
                )
            )

    return records
