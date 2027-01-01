"""Phase 19: Versioned, Structure-Aware, Adaptive & Entity-Safe Document RAG for JVH Human AI.

Pure-Python core (zero required external dependencies beyond stdlib) with clean
dependency-injection hooks for neural embedders/FAISS when available.

Covers:
- Versioned index manifests & atomic/corruption-safe index validation (Task 5, 21)
- Improved PDF/text cleaning preserving names, numbers, dates & negation (Task 4)
- Hierarchical document representation: DOCUMENT -> CHAPTER -> SECTION -> SUBSECTION -> PARAGRAPH -> PASSAGE (Task 6)
- Four comparable chunking strategies: Fixed, Paragraph-aware, Hierarchical, Parent-Child (Task 7)
- Typed RetrievalPlan & adaptive retrieval modes (Tasks 8, 9)
- Hybrid dense + BM25 + stemmed BM25 + RRF with separate channel scores (Task 10)
- Entity-aware disambiguation, non-displacing neighbor context, MMR diversity (Tasks 11, 12, 13)
- Chapter-level & whole-document coverage-aware retrieval (Tasks 14, 15, 16)
- Conversational query rewriting & EN/HI/Hinglish normalization (Tasks 17, 18)
- Privacy & concurrency deletion-epoch fencing (Tasks 22, 23)
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable
import unicodedata

from retrieval import (
    BM25Index,
    bm25_tokenize,
    detect_chapter_label,
    extract_query_entities,
    is_dialogue_continuation,
    rrf_fuse,
)

# ---------------------------------------------------------------------------
# 1. Version Constants & Exceptions
# ---------------------------------------------------------------------------

INDEX_FORMAT_VERSION = 2
DOC_SCHEMA_VERSION = 2
PARSER_VERSION = "2.0"
CLEANING_VERSION = "2.0"
CHUNKING_VERSION = "2.0"
METADATA_SCHEMA_VERSION = "2.0"
DEFAULT_LEXICAL_EMBED_ID = "lexical-bm25-v2"

SUPPORTED_DOC_EXTENSIONS = frozenset({".pdf", ".txt", ".md"})


class UnsupportedDocumentError(ValueError):
    """Raised explicitly when a document type is not supported."""


class ScannedPDFError(ValueError):
    """Raised explicitly when a PDF contains no extractable text (OCR not available)."""


class IncompatibleIndexError(ValueError):
    """Raised when a cached document index fails manifest or integrity validation."""


# ---------------------------------------------------------------------------
# 2. Versioned Index Manifest & Atomic Storage (Task 5, 21)
# ---------------------------------------------------------------------------


@dataclass
class IndexManifest:
    """Versioned manifest bound to exact document content & configuration."""

    doc_id: str
    content_hash: str
    filename: str
    index_format_version: int = INDEX_FORMAT_VERSION
    schema_version: int = DOC_SCHEMA_VERSION
    parser_version: str = PARSER_VERSION
    cleaning_version: str = CLEANING_VERSION
    chunking_version: str = CHUNKING_VERSION
    metadata_schema_version: str = METADATA_SCHEMA_VERSION
    embedding_model: str = DEFAULT_LEXICAL_EMBED_ID
    embedding_version: str = "1.0"
    embedding_dim: int = 0
    chunk_strategy: str = "hierarchical"
    chunk_config: dict[str, Any] = field(default_factory=dict)
    page_count: int = 0
    chunk_count: int = 0
    node_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    access_scope: dict[str, str] = field(default_factory=dict)
    build_status: str = "complete"  # complete | in_progress | failed

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "content_hash": self.content_hash,
            "filename": self.filename,
            "index_format_version": self.index_format_version,
            "schema_version": self.schema_version,
            "parser_version": self.parser_version,
            "cleaning_version": self.cleaning_version,
            "chunking_version": self.chunking_version,
            "metadata_schema_version": self.metadata_schema_version,
            "embedding_model": self.embedding_model,
            "embedding_version": self.embedding_version,
            "embedding_dim": self.embedding_dim,
            "chunk_strategy": self.chunk_strategy,
            "chunk_config": dict(self.chunk_config),
            "page_count": self.page_count,
            "chunk_count": self.chunk_count,
            "node_count": self.node_count,
            "created_at": self.created_at,
            "access_scope": dict(self.access_scope),
            "build_status": self.build_status,
        }


def compute_content_hash(raw_bytes: bytes) -> str:
    """Return full SHA-256 hex digest of raw document bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_doc_id(raw_bytes: bytes) -> str:
    """Return deterministic 16-char document ID from raw content hash."""
    return compute_content_hash(raw_bytes)[:16]


def validate_index_manifest(
    meta: dict[str, Any] | None,
    *,
    expected_embedding_model: str | None = None,
    expected_content_hash: str | None = None,
    expected_chunk_strategy: str | None = None,
    require_doc_id_on_chunks: bool = True,
) -> tuple[bool, str]:
    """Validate cached index metadata against current schema, embedding, and content hash.

    Never silently accepts legacy unversioned indexes, interrupted builds, or hash mismatches.
    """
    if not isinstance(meta, dict):
        return False, "corrupt_or_missing_metadata"

    manifest = meta.get("manifest")
    if not isinstance(manifest, dict):
        return False, "missing_version_manifest"

    if manifest.get("build_status") != "complete":
        return False, f"incomplete_build:{manifest.get('build_status')}"

    if int(manifest.get("index_format_version", 0)) != INDEX_FORMAT_VERSION:
        return False, f"index_format_mismatch:{manifest.get('index_format_version')}"

    if int(manifest.get("schema_version", 0)) != DOC_SCHEMA_VERSION:
        return False, f"schema_version_mismatch:{manifest.get('schema_version')}"

    if manifest.get("parser_version") != PARSER_VERSION:
        return False, f"parser_version_mismatch:{manifest.get('parser_version')}"

    if manifest.get("cleaning_version") != CLEANING_VERSION:
        return False, f"cleaning_version_mismatch:{manifest.get('cleaning_version')}"

    if manifest.get("chunking_version") != CHUNKING_VERSION:
        return False, f"chunking_version_mismatch:{manifest.get('chunking_version')}"

    if manifest.get("metadata_schema_version") != METADATA_SCHEMA_VERSION:
        return False, f"metadata_schema_mismatch:{manifest.get('metadata_schema_version')}"

    if expected_embedding_model and manifest.get("embedding_model") != expected_embedding_model:
        return False, f"embedding_model_mismatch:{manifest.get('embedding_model')}"

    if expected_content_hash and manifest.get("content_hash") != expected_content_hash:
        return False, "content_hash_mismatch"

    if expected_chunk_strategy and manifest.get("chunk_strategy") != expected_chunk_strategy:
        return False, f"chunk_strategy_mismatch:{manifest.get('chunk_strategy')}"

    chunks = meta.get("chunks")
    if not isinstance(chunks, list):
        return False, "corrupt_chunks_list"

    if int(manifest.get("chunk_count", -1)) != len(chunks):
        return False, "chunk_count_mismatch"

    if require_doc_id_on_chunks and chunks:
        doc_id = manifest.get("doc_id")
        for c in chunks[: min(10, len(chunks))]:
            if not isinstance(c, dict) or not c.get("chunk_id") or c.get("doc_id") != doc_id:
                return False, "chunk_provenance_corrupt"

    return True, "ok"


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via temp file + os.replace; removes temp file on error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def load_validated_index(
    index_dir: Path,
    *,
    expected_embedding_model: str | None = None,
    expected_content_hash: str | None = None,
    expected_chunk_strategy: str | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Load `chunks.json` from `index_dir` only if manifest & JSON integrity pass."""
    meta_path = index_dir / "chunks.json"
    if not meta_path.exists():
        return None, "missing_index_file"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"corrupt_json:{type(exc).__name__}"

    ok, reason = validate_index_manifest(
        meta,
        expected_embedding_model=expected_embedding_model,
        expected_content_hash=expected_content_hash,
        expected_chunk_strategy=expected_chunk_strategy,
    )
    if not ok:
        return None, reason
    return meta, "ok"


# ---------------------------------------------------------------------------
# 3. Document Ingestion & Cleaning (Task 4)
# ---------------------------------------------------------------------------

_PUA_RE = re.compile(r"[\ue000-\uf8ff]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SOFT_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})\u00ad\s*([A-Za-z]{2,})")
_LINE_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
_EDGE_PAGE_NUM_RE = re.compile(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\d{1,4})$", re.IGNORECASE)
_YEAR_RE = re.compile(r"^(?:1[89]\d{2}|20\d{2})$")
_WATERMARK_LINE_RE = re.compile(
    r"(?i)^(?:"
    r"free\s+ebooks\s+at\s+planet\s+ebook\.com.*"
    r"|download\s+free\s+ebooks\s+of\s+classic\s+literature.*"
    r"|novels\s+at\s+planet\s+ebook\..*"
    r"|and\s+email\s+newsletter\."
    r"|planet\s+ebook\.com.*"
    r")$"
)
_INLINE_WATERMARK_RE = re.compile(r"(?i)\b\d{0,4}\s*free\s+ebooks\s+at\s+planet\s+ebook\.com\b")


def detect_repeated_lines_v2(
    pages_text: list[str],
    *,
    min_pages_ratio: float = 0.12,
    min_count: int = 3,
) -> set[str]:
    """Detect repeated running headers/footers on top/bottom 2 lines of pages.

    Normalizes trailing/leading page numbers so 'Chapter Title 12' and 'Chapter Title 13'
    are recognized as the same running header template. Preserves meaningful short text.
    """
    if len(pages_text) < min_count:
        return set()
    freq: collections.Counter[str] = collections.Counter()
    for page in pages_text:
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in (page or "").splitlines() if ln.strip()]
        if not lines:
            continue
        edge = lines[:2] + lines[-2:]
        seen_on_page: set[str] = set()
        for ln in edge:
            # Normalize digits in edge lines to '#' for header/footer template detection
            tmpl = re.sub(r"\b\d{1,4}\b", "#", ln).strip()
            if 4 <= len(tmpl) <= 95 and tmpl not in seen_on_page:
                seen_on_page.add(tmpl)
                freq[tmpl] += 1

    threshold = max(min_count, int(math.ceil(len(pages_text) * min_pages_ratio)))
    repeated: set[str] = set()
    for tmpl, cnt in freq.items():
        if cnt >= threshold:
            words = [w for w in tmpl.replace("#", "").split() if w]
            # Never strip meaningful prose lines that happen to be short; require >= 2 words or >= 12 chars or pure '#'
            if len(words) >= 2 or len(tmpl) >= 12 or tmpl == "#":
                repeated.add(tmpl)
    return repeated


def _line_matches_repeated(ln: str, repeated_templates: set[str]) -> bool:
    if not repeated_templates:
        return False
    tmpl = re.sub(r"\b\d{1,4}\b", "#", ln).strip()
    return tmpl in repeated_templates


def clean_document_text(
    text: str,
    *,
    repeated_templates: set[str] | None = None,
    strip_edge_page_numbers: bool = True,
) -> str:
    """Clean extracted PDF/document text while preserving names, numbers, dates & negation."""
    s = unicodedata.normalize("NFC", text or "")
    s = _CONTROL_RE.sub("", s)
    s = _PUA_RE.sub("", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")

    raw_lines = s.split("\n")
    non_empty_indices = [i for i, ln in enumerate(raw_lines) if ln.strip()]
    first_idx = non_empty_indices[0] if non_empty_indices else -1
    last_idx = non_empty_indices[-1] if non_empty_indices else -1
    rep = repeated_templates or set()

    out_lines: list[str] = []
    for idx, raw_ln in enumerate(raw_lines):
        ln = re.sub(r"[ \t]+", " ", raw_ln).strip()
        if not ln:
            out_lines.append("")
            continue
        if _WATERMARK_LINE_RE.match(ln):
            continue
        ln = _INLINE_WATERMARK_RE.sub("", ln).strip()
        if not ln:
            continue
        # Only strip standalone page numbers if they are on the top/bottom edge of the page (preserve 4-digit years)
        if strip_edge_page_numbers and idx in (first_idx, last_idx) and _EDGE_PAGE_NUM_RE.match(ln) and not _YEAR_RE.match(ln):
            continue
        if rep and idx in (non_empty_indices[:2] + non_empty_indices[-2:]) and _line_matches_repeated(ln, rep):
            continue
        out_lines.append(ln)

    s = "\n".join(out_lines)
    # Rejoin soft hyphens and line-break hyphens safely
    s = _LINE_HYPHEN_RE.sub(r"\1\2", s)
    s = _SOFT_HYPHEN_RE.sub(r"\1\2", s)
    s = s.replace("\u00ad", "")
    # Collapse excessive blank lines while preserving paragraph boundaries (\n\n)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def check_supported_document(filename: str, raw_bytes: bytes | None = None) -> str:
    """Validate file extension explicitly; never silently claim unsupported formats work."""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_DOC_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported document type '{ext or 'unknown'}'. Supported types: {sorted(SUPPORTED_DOC_EXTENSIONS)}."
        )
    if raw_bytes is not None and len(raw_bytes) == 0:
        raise UnsupportedDocumentError("Document is empty (0 bytes).")
    return ext


# ---------------------------------------------------------------------------
# 4. Hierarchical Document Representation (Task 6)
# ---------------------------------------------------------------------------


class StructuralLevel(str, Enum):
    DOCUMENT = "DOCUMENT"
    CHAPTER = "CHAPTER"
    SECTION = "SECTION"
    SUBSECTION = "SUBSECTION"
    PARAGRAPH = "PARAGRAPH"
    PASSAGE = "PASSAGE"


@dataclass
class StructuralNode:
    node_id: str
    level: StructuralLevel
    parent_id: str | None
    doc_id: str
    heading: str
    is_generated_label: bool
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    order_index: int
    version: int = DOC_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "level": self.level.value,
            "parent_id": self.parent_id,
            "doc_id": self.doc_id,
            "heading": self.heading,
            "is_generated_label": self.is_generated_label,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "order_index": self.order_index,
            "version": self.version,
        }


_WORD_NUM_PAT = (
    r"(?:One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven|Twelve|"
    r"Thirteen|Fourteen|Fifteen|Sixteen|Seventeen|Eighteen|Nineteen|Twenty)"
)
_CHAPTER_HEADING_RE = re.compile(
    rf"^(?:BOOK|PART|CHAPTER)\s+(?:[IVXLCDM]+|\d+|{_WORD_NUM_PAT})(?:\s*[:\-–—.]\s*[^\n]{{0,80}})?$|"
    r"^(?:PROLOGUE|EPILOGUE|INTRODUCTION|PREFACE|CONCLUSION)(?:\s*[:\-–—.]\s*[^\n]{0,60})?$",
    re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(
    r"^(?:SECTION\s+(?:[IVXLCDM]+|\d+(?:\.\d+)*)\b[^\n]{0,80}|"
    r"\d+\.\d+\s+[A-Z][^\n]{2,70}|"
    r"#{1,2}\s+[^\n]{2,80})$",
    re.IGNORECASE,
)
_SUBSECTION_HEADING_RE = re.compile(
    r"^(?:\d+\.\d+\.\d+\s+[A-Z][^\n]{2,70}|#{3,4}\s+[^\n]{2,80})$"
)


def detect_headings_in_text(text: str) -> list[dict[str, Any]]:
    """Detect reliable structural headings (CHAPTER / SECTION / SUBSECTION) in text."""
    headings: list[dict[str, Any]] = []
    offset = 0
    for line in (text or "").split("\n"):
        stripped = line.strip()
        if stripped and len(stripped) <= 95:
            level: StructuralLevel | None = None
            if _CHAPTER_HEADING_RE.match(stripped):
                level = StructuralLevel.CHAPTER
            elif _SUBSECTION_HEADING_RE.match(stripped):
                level = StructuralLevel.SUBSECTION
            elif _SECTION_HEADING_RE.match(stripped):
                level = StructuralLevel.SECTION
            if level is not None:
                clean_lbl = re.sub(r"^#{1,4}\s+", "", stripped).strip()
                headings.append({
                    "level": level,
                    "heading": clean_lbl,
                    "char_offset": offset,
                })
        offset += len(line) + 1
    return headings


def build_document_hierarchy(
    pages: list[dict[str, Any]],
    *,
    doc_id: str,
    title: str = "",
) -> list[StructuralNode]:
    """Build a multi-level structural tree from cleaned pages.

    Uses only levels supported by actual headings; never fabricates chapters.
    """
    nodes: list[StructuralNode] = []
    total_pages = len(pages)
    doc_node = StructuralNode(
        node_id=f"{doc_id}:doc",
        level=StructuralLevel.DOCUMENT,
        parent_id=None,
        doc_id=doc_id,
        heading=title or f"Document {doc_id}",
        is_generated_label=not bool(title),
        page_start=int(pages[0]["page"]) if pages else 1,
        page_end=int(pages[-1]["page"]) if pages else 1,
        char_start=0,
        char_end=sum(len(p.get("text", "")) for p in pages),
        order_index=0,
    )
    nodes.append(doc_node)

    current_chapter_id: str | None = None
    current_section_id: str | None = None
    order_idx = 1
    global_offset = 0

    for p in pages:
        pg = int(p["page"])
        txt = p.get("text", "")
        headings = detect_headings_in_text(txt)
        for h in headings:
            lvl: StructuralLevel = h["level"]
            lbl: str = h["heading"]
            c_start = global_offset + int(h["char_offset"])
            if lvl == StructuralLevel.CHAPTER:
                nid = f"{doc_id}:ch:{order_idx}"
                node = StructuralNode(
                    node_id=nid,
                    level=StructuralLevel.CHAPTER,
                    parent_id=doc_node.node_id,
                    doc_id=doc_id,
                    heading=lbl,
                    is_generated_label=False,
                    page_start=pg,
                    page_end=pg,
                    char_start=c_start,
                    char_end=c_start + len(lbl),
                    order_index=order_idx,
                )
                current_chapter_id = nid
                current_section_id = None
                nodes.append(node)
                order_idx += 1
            elif lvl == StructuralLevel.SECTION:
                nid = f"{doc_id}:sec:{order_idx}"
                node = StructuralNode(
                    node_id=nid,
                    level=StructuralLevel.SECTION,
                    parent_id=current_chapter_id or doc_node.node_id,
                    doc_id=doc_id,
                    heading=lbl,
                    is_generated_label=False,
                    page_start=pg,
                    page_end=pg,
                    char_start=c_start,
                    char_end=c_start + len(lbl),
                    order_index=order_idx,
                )
                current_section_id = nid
                nodes.append(node)
                order_idx += 1
            elif lvl == StructuralLevel.SUBSECTION:
                nid = f"{doc_id}:sub:{order_idx}"
                node = StructuralNode(
                    node_id=nid,
                    level=StructuralLevel.SUBSECTION,
                    parent_id=current_section_id or current_chapter_id or doc_node.node_id,
                    doc_id=doc_id,
                    heading=lbl,
                    is_generated_label=False,
                    page_start=pg,
                    page_end=pg,
                    char_start=c_start,
                    char_end=c_start + len(lbl),
                    order_index=order_idx,
                )
                nodes.append(node)
                order_idx += 1
        global_offset += len(txt) + 1

    # Update page_end of chapters/sections based on next sibling
    chap_indices = [i for i, n in enumerate(nodes) if n.level == StructuralLevel.CHAPTER]
    for pos, idx in enumerate(chap_indices):
        if pos + 1 < len(chap_indices):
            next_start = nodes[chap_indices[pos + 1]].page_start
            nodes[idx].page_end = max(nodes[idx].page_start, next_start - 1)
        else:
            nodes[idx].page_end = doc_node.page_end

    # If no chapters detected, create a clearly marked fallback region ONLY if multi-page
    if not chap_indices and total_pages > 0:
        nodes.append(
            StructuralNode(
                node_id=f"{doc_id}:seg:1",
                level=StructuralLevel.SECTION,
                parent_id=doc_node.node_id,
                doc_id=doc_id,
                heading="Unstructured Document Body",
                is_generated_label=True,
                page_start=doc_node.page_start,
                page_end=doc_node.page_end,
                char_start=0,
                char_end=doc_node.char_end,
                order_index=order_idx,
            )
        )
    return nodes


# ---------------------------------------------------------------------------
# 5. Chunking Strategies A / B / C / D (Task 7)
# ---------------------------------------------------------------------------


class ChunkStrategy(str, Enum):
    FIXED_SIZE = "fixed_size"          # Exp A
    PARAGRAPH_AWARE = "paragraph"      # Exp B
    HIERARCHICAL = "hierarchical"      # Exp C
    PARENT_CHILD = "parent_child"      # Exp D


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


def _approx_tokens(text: str) -> int:
    s = (text or "").strip()
    if not s:
        return 0
    return max(1, math.ceil(len(s.split()) * 1.3))


def _split_paragraphs_and_sentences(text: str, max_tokens: int) -> list[str]:
    units: list[str] = []
    for para in (text or "").split("\n\n"):
        p = para.strip()
        if not p:
            continue
        if _approx_tokens(p) <= max_tokens:
            units.append(p)
        else:
            for sent in _SENT_SPLIT_RE.split(p):
                s = sent.strip()
                if not s:
                    continue
                if _approx_tokens(s) <= max_tokens:
                    units.append(s)
                else:
                    words = s.split()
                    step = max(12, int(max_tokens / 1.3))
                    for i in range(0, len(words), step):
                        units.append(" ".join(words[i : i + step]))
    return units


def chunk_document_pages(
    pages: list[dict[str, Any]],
    *,
    doc_id: str,
    strategy: ChunkStrategy = ChunkStrategy.PARENT_CHILD,
    target_tokens: int = 100,
    overlap_tokens: int = 20,
    parent_target_tokens: int = 260,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Chunk cleaned pages using strategy A, B, C, or D.

    Returns `(chunks, parent_map)` where every chunk has `chunk_id`, `doc_id`, `page`,
    `text`, `char_start`, `char_end`, optional `chapter`, `section`, and `parent_id`.
    """
    chunks: list[dict[str, Any]] = []
    parent_map: dict[str, dict[str, Any]] = {}

    if strategy == ChunkStrategy.FIXED_SIZE:
        word_limit = max(20, int(target_tokens / 1.3))
        word_ov = min(word_limit // 2, max(0, int(overlap_tokens / 1.3)))
        step = max(1, word_limit - word_ov)
        c_idx = 0
        for p in pages:
            pg = int(p["page"])
            words = (p.get("text") or "").split()
            for i in range(0, len(words), step):
                seg = " ".join(words[i : i + word_limit]).strip()
                if not seg:
                    continue
                chunks.append({
                    "chunk_id": f"{doc_id}:c{c_idx}",
                    "doc_id": doc_id,
                    "page": pg,
                    "text": seg,
                    "char_start": 0,
                    "char_end": len(seg),
                    "order_index": c_idx,
                })
                c_idx += 1
                if i + word_limit >= len(words):
                    break
        return chunks, parent_map

    # Track current structural labels across pages for C and D
    current_chapter: str | None = None
    current_section: str | None = None
    c_idx = 0

    for p in pages:
        pg = int(p["page"])
        txt = (p.get("text") or "").strip()
        if not txt:
            continue

        if strategy in (ChunkStrategy.HIERARCHICAL, ChunkStrategy.PARENT_CHILD):
            headings = detect_headings_in_text(txt)
            for h in headings:
                if h["level"] == StructuralLevel.CHAPTER:
                    current_chapter = h["heading"]
                    current_section = None
                elif h["level"] == StructuralLevel.SECTION:
                    current_section = h["heading"]

        units = _split_paragraphs_and_sentences(txt, target_tokens)
        page_chunks: list[dict[str, Any]] = []
        cur_units: list[str] = []
        cur_tok = 0
        char_cursor = 0

        for unit in units:
            ut = _approx_tokens(unit)
            if cur_units and cur_tok + ut > target_tokens:
                body = "\n\n".join(cur_units).strip()
                pos = txt.find(cur_units[0], char_cursor)
                c_start = pos if pos >= 0 else char_cursor
                c_end = c_start + len(body)
                char_cursor = max(char_cursor, c_start)
                item: dict[str, Any] = {
                    "chunk_id": f"{doc_id}:c{c_idx}",
                    "doc_id": doc_id,
                    "page": pg,
                    "text": body,
                    "char_start": c_start,
                    "char_end": c_end,
                    "order_index": c_idx,
                }
                if strategy in (ChunkStrategy.HIERARCHICAL, ChunkStrategy.PARENT_CHILD):
                    if current_chapter:
                        item["chapter"] = current_chapter
                    if current_section:
                        item["section"] = current_section
                page_chunks.append(item)
                c_idx += 1

                # Bounded overlap
                ov_units: list[str] = []
                ov_tok = 0
                for prev in reversed(cur_units):
                    pt = _approx_tokens(prev)
                    if ov_tok + pt <= overlap_tokens and ov_tok + pt + ut <= target_tokens:
                        ov_units.insert(0, prev)
                        ov_tok += pt
                    else:
                        break
                cur_units = ov_units + [unit]
                cur_tok = ov_tok + ut
            else:
                cur_units.append(unit)
                cur_tok += ut

        if cur_units:
            body = "\n\n".join(cur_units).strip()
            pos = txt.find(cur_units[0], char_cursor)
            c_start = pos if pos >= 0 else char_cursor
            item = {
                "chunk_id": f"{doc_id}:c{c_idx}",
                "doc_id": doc_id,
                "page": pg,
                "text": body,
                "char_start": c_start,
                "char_end": c_start + len(body),
                "order_index": c_idx,
            }
            if strategy in (ChunkStrategy.HIERARCHICAL, ChunkStrategy.PARENT_CHILD):
                if current_chapter:
                    item["chapter"] = current_chapter
                if current_section:
                    item["section"] = current_section
            page_chunks.append(item)
            c_idx += 1

        # Build parent contexts for PARENT_CHILD strategy (D)
        if strategy == ChunkStrategy.PARENT_CHILD and page_chunks:
            p_group: list[dict[str, Any]] = []
            p_tok = 0
            p_num = 0
            for ch in page_chunks:
                ct = _approx_tokens(ch["text"])
                if p_group and p_tok + ct > parent_target_tokens:
                    pid = f"{doc_id}:p:{pg}:{p_num}"
                    parent_map[pid] = {
                        "parent_id": pid,
                        "doc_id": doc_id,
                        "page": pg,
                        "chapter": current_chapter,
                        "section": current_section,
                        "text": "\n\n".join(x["text"] for x in p_group),
                    }
                    for x in p_group:
                        x["parent_id"] = pid
                    p_num += 1
                    p_group = [ch]
                    p_tok = ct
                else:
                    p_group.append(ch)
                    p_tok += ct
            if p_group:
                pid = f"{doc_id}:p:{pg}:{p_num}"
                parent_map[pid] = {
                    "parent_id": pid,
                    "doc_id": doc_id,
                    "page": pg,
                    "chapter": current_chapter,
                    "section": current_section,
                    "text": "\n\n".join(x["text"] for x in p_group),
                }
                for x in p_group:
                    x["parent_id"] = pid

        chunks.extend(page_chunks)

    return chunks, parent_map


# ---------------------------------------------------------------------------
# 6. Typed RetrievalPlan & Adaptive Query Rewriting (Tasks 8, 9, 17, 18)
# ---------------------------------------------------------------------------


class QueryType(str, Enum):
    EXACT_LOOKUP = "EXACT_LOOKUP"
    ENTITY_LOOKUP = "ENTITY_LOOKUP"
    CONCEPT_EXPLANATION = "CONCEPT_EXPLANATION"
    CHAPTER_SUMMARY = "CHAPTER_SUMMARY"
    DOCUMENT_SUMMARY = "DOCUMENT_SUMMARY"
    COMPARISON = "COMPARISON"
    CONTEXTUAL_FOLLOWUP = "CONTEXTUAL_FOLLOWUP"
    QUOTATION_LOOKUP = "QUOTATION_LOOKUP"
    GENERAL_QUESTION = "GENERAL_QUESTION"
    NO_RETRIEVAL = "NO_RETRIEVAL"


class RetrievalStrategy(str, Enum):
    NONE = "NONE"
    SPARSE_ENTITY = "SPARSE_ENTITY"
    HYBRID_RRF = "HYBRID_RRF"
    CHAPTER_SCOPED = "CHAPTER_SCOPED"
    HIERARCHICAL_GLOBAL = "HIERARCHICAL_GLOBAL"
    EXACT_QUOTATION = "EXACT_QUOTATION"
    CONVERSATIONAL_REWRITE = "CONVERSATIONAL_REWRITE"


@dataclass
class RetrievalPlan:
    query_type: QueryType
    strategy: RetrievalStrategy
    doc_scope: str | None
    original_query: str
    rewritten_query: str
    rewrite_applied: bool = False
    entity_identifiers: list[str] = field(default_factory=list)
    requested_chapter: str | None = None
    requested_section: str | None = None
    requested_page: int | None = None
    candidate_budget: int = 15
    top_k: int = 5
    context_budget_tokens: int = 900
    require_exact_quote: bool = False
    confidence: float = 0.8
    needs_clarification: bool = False
    clarification_prompt: str = ""
    rationale: str = ""

    def to_safe_dict(self) -> dict[str, Any]:
        """Privacy-safe telemetry dictionary (no raw query text or entity PII)."""
        return {
            "query_type": self.query_type.value,
            "strategy": self.strategy.value,
            "has_doc_scope": bool(self.doc_scope),
            "rewrite_applied": self.rewrite_applied,
            "entity_count": len(self.entity_identifiers),
            "has_chapter_scope": bool(self.requested_chapter),
            "has_section_scope": bool(self.requested_section),
            "has_page_scope": self.requested_page is not None,
            "candidate_budget": self.candidate_budget,
            "top_k": self.top_k,
            "context_budget_tokens": self.context_budget_tokens,
            "require_exact_quote": self.require_exact_quote,
            "confidence": round(self.confidence, 3),
            "needs_clarification": self.needs_clarification,
        }


_CHAPTER_REQ_RE = re.compile(
    rf"\b(chapter|book|part|prologue|epilogue)\s+([ivxlcdm]+|\d+|{_WORD_NUM_PAT})\b",
    re.IGNORECASE,
)
_SECTION_REQ_RE = re.compile(r"\bsection\s+(\d+(?:\.\d+)*|[ivxlcdm]+)\b", re.IGNORECASE)
_PAGE_REQ_RE = re.compile(r"\b(?:on\s+)?page\s+(\d+)\b", re.IGNORECASE)
_QUOTE_REQ_RE = re.compile(
    r"\b(?:exact\s+quote|exact\s+quotation|verbatim|word\s+for\s+word|exact\s+line|quote\s+the\s+passage)\b",
    re.IGNORECASE,
)
_WHOLE_DOC_RE = re.compile(
    r"\b(?:entire\s+book|whole\s+book|central\s+message|main\s+theme|themes?\s+recur|"
    r"across\s+the\s+(?:book|chapters|novel)|how\s+does\s+.*?\s+(?:develop|evolve|change)\s+over\s+the|"
    r"overall\s+(?:summary|argument|message|arc)|poore\s+book|poori\s+kitaab|central\s+idea)\b",
    re.IGNORECASE,
)
_CHAPTER_SUMMARY_RE = re.compile(
    r"\b(?:explain\s+chapter|summarize\s+chapter|summary\s+of\s+chapter|key\s+ideas?\s+(?:of|in)\s+chapter|"
    r"what\s+happens\s+in\s+chapter|chapter\s+\d+\s+(?:mein|me|summary|ke\s+baare))\b",
    re.IGNORECASE,
)
_COMPARE_RE = re.compile(r"\b(?:compare|contrast|difference\s+between|versus|vs\.?)\b", re.IGNORECASE)
_PRONOUN_FOLLOWUP_RE = re.compile(
    r"\b(?:he|him|his|she|her|hers|it|its|they|them|their|that|this|those|these|"
    r"second\s+point|first\s+point|that\s+point|previous|earlier|uska|uski|unke|unki|wo|woh)\b",
    re.IGNORECASE,
)

# Lightweight Hinglish/Hindi -> English concept expansion (never alters entities/numbers)
_HINGLISH_DOC_GLOSSARY: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:kitaab|kitab)\b", re.I), "book"),
    (re.compile(r"\b(?:adhyaay|adhyay)\b", re.I), "chapter"),
    (re.compile(r"\b(?:lekhak)\b", re.I), "author"),
    (re.compile(r"\b(?:kaha|kahan)\b", re.I), "where"),
    (re.compile(r"\b(?:kaise)\b", re.I), "how"),
    (re.compile(r"\b(?:kyun|kyon)\b", re.I), "why"),
    (re.compile(r"\b(?:asafalta|nakami)\b", re.I), "failure"),
    (re.compile(r"\b(?:safalta|kamyabi)\b", re.I), "success"),
    (re.compile(r"\b(?:vishwas|aatmavishwas)\b", re.I), "confidence"),
    (re.compile(r"\b(?:baare\s+mein|baare\s+me)\b", re.I), "about"),
    (re.compile(r"\b(?:samjhao|samjhaao|batao|bataye)\b", re.I), "explain"),
]


def normalize_multilingual_doc_query(query: str) -> str:
    """Append lightweight English retrieval hints for Hinglish/Hindi queries while preserving exact entities."""
    q = (query or "").strip()
    if not q:
        return q
    extras: list[str] = []
    for pat, en_term in _HINGLISH_DOC_GLOSSARY:
        if pat.search(q) and en_term not in q.lower():
            extras.append(en_term)
    if not extras:
        return q
    return f"{q} ({' '.join(extras[:6])})"


def rewrite_document_query(
    query: str,
    *,
    history: list[dict[str, str]] | None = None,
    dialogue_state: Any = None,
    forgotten_terms: set[str] | tuple[str, ...] = (),
    doc_scope: str | None = None,
) -> tuple[str, bool, str | None]:
    """Resolve authorized conversational antecedents (entities & chapter scope) without LLM calls.

    Never reuses forgotten/invalidated references.
    Returns `(rewritten_query, rewrite_applied, inherited_chapter)`.
    """
    q = (query or "").strip()
    if not q:
        return q, False, None

    entities_in_q = extract_query_entities(q)
    chap_in_q = _CHAPTER_REQ_RE.search(q)
    needs_ctx = bool(_PRONOUN_FOLLOWUP_RE.search(q)) or (len(q.split()) <= 6 and not entities_in_q and not chap_in_q)
    if not needs_ctx:
        return q, False, None

    forgotten_low = {t.strip().lower() for t in forgotten_terms if t}
    inherited_chapter: str | None = None
    anchor_entities: list[str] = []

    # Check eligible dialogue state topic/chapter first (if not forgotten)
    if dialogue_state is not None:
        topic = getattr(dialogue_state, "active_topic", "") or ""
        if topic and topic.lower() not in forgotten_low:
            m_ch = _CHAPTER_REQ_RE.search(topic)
            if m_ch:
                inherited_chapter = f"{m_ch.group(1).title()} {m_ch.group(2)}"

    # Scan recent history newest-first for entities and chapter references
    for msg in reversed((history or [])[-6:]):
        msg_doc = msg.get("doc_id") or msg.get("book_hash")
        if doc_scope and msg_doc and msg_doc != doc_scope:
            continue
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if any(ft in content.lower() for ft in forgotten_low if len(ft) >= 3):
            continue
        if not inherited_chapter:
            m_ch = _CHAPTER_REQ_RE.search(content)
            if m_ch:
                inherited_chapter = f"{m_ch.group(1).title()} {m_ch.group(2)}"
        for ent in extract_query_entities(content):
            if ent.lower() not in forgotten_low and ent not in anchor_entities:
                anchor_entities.append(ent)
        if anchor_entities and inherited_chapter:
            break

    parts: list[str] = []
    if anchor_entities and anchor_entities[0].lower() not in q.lower():
        parts.append(anchor_entities[0])
    if inherited_chapter and inherited_chapter.lower() not in q.lower():
        parts.append(inherited_chapter)
    if not parts:
        return q, False, inherited_chapter
    return f"{' '.join(parts)} — {q}", True, inherited_chapter


def build_retrieval_plan(
    query: str,
    *,
    should_retrieve: str,
    primary_mode: str,
    doc_scope: str | None,
    history: list[dict[str, str]] | None = None,
    dialogue_state: Any = None,
    top_k: int = 5,
    context_budget_tokens: int = 900,
    forgotten_terms: set[str] | tuple[str, ...] = (),
) -> RetrievalPlan:
    """Build a typed RetrievalPlan integrating Phase 09 intent & Phase 08 dialogue state."""
    q = (query or "").strip()
    if not doc_scope or should_retrieve == "none":
        return RetrievalPlan(
            query_type=QueryType.NO_RETRIEVAL,
            strategy=RetrievalStrategy.NONE,
            doc_scope=doc_scope,
            original_query=q,
            rewritten_query=q,
            candidate_budget=0,
            top_k=0,
            context_budget_tokens=0,
            confidence=0.95,
            rationale="ordinary_conversation_or_no_doc",
        )

    entities = extract_query_entities(q)
    m_chap = _CHAPTER_REQ_RE.search(q)
    req_chapter = f"{m_chap.group(1).title()} {m_chap.group(2)}" if m_chap else None
    m_sec = _SECTION_REQ_RE.search(q)
    req_section = f"Section {m_sec.group(1)}" if m_sec else None
    m_page = _PAGE_REQ_RE.search(q)
    req_page = int(m_page.group(1)) if m_page else None
    req_quote = bool(_QUOTE_REQ_RE.search(q))

    rewritten, rewrite_applied, inherited_chap = rewrite_document_query(
        q,
        history=history,
        dialogue_state=dialogue_state,
        forgotten_terms=forgotten_terms,
        doc_scope=doc_scope,
    )
    if not req_chapter and inherited_chap:
        req_chapter = inherited_chap

    # Determine QueryType & RetrievalStrategy
    if req_quote:
        qtype = QueryType.QUOTATION_LOOKUP
        strat = RetrievalStrategy.EXACT_QUOTATION
        cand_budget = max(top_k * 4, 20)
        rationale = "exact_quotation_requested"
    elif req_page is not None:
        qtype = QueryType.EXACT_LOOKUP
        strat = RetrievalStrategy.SPARSE_ENTITY
        cand_budget = max(top_k * 3, 15)
        rationale = "explicit_page_lookup"
    elif _WHOLE_DOC_RE.search(q):
        qtype = QueryType.DOCUMENT_SUMMARY
        strat = RetrievalStrategy.HIERARCHICAL_GLOBAL
        cand_budget = max(top_k * 5, 25)
        rationale = "whole_document_coverage_needed"
    elif req_chapter or _CHAPTER_SUMMARY_RE.search(q):
        qtype = QueryType.CHAPTER_SUMMARY
        strat = RetrievalStrategy.CHAPTER_SCOPED
        cand_budget = max(top_k * 4, 20)
        rationale = "chapter_scoped_request"
    elif should_retrieve == "book_followup" or rewrite_applied:
        qtype = QueryType.CONTEXTUAL_FOLLOWUP
        strat = RetrievalStrategy.CONVERSATIONAL_REWRITE
        cand_budget = max(top_k * 3, 15)
        rationale = "contextual_followup_resolved"
    elif _COMPARE_RE.search(q):
        qtype = QueryType.COMPARISON
        strat = RetrievalStrategy.HYBRID_RRF
        cand_budget = max(top_k * 4, 20)
        rationale = "comparison_requires_diverse_evidence"
    elif entities:
        qtype = QueryType.ENTITY_LOOKUP
        strat = RetrievalStrategy.SPARSE_ENTITY
        cand_budget = max(top_k * 4, 20)
        rationale = "named_entity_precision_priority"
    elif primary_mode in ("book_question", "book_discuss"):
        qtype = QueryType.CONCEPT_EXPLANATION
        strat = RetrievalStrategy.HYBRID_RRF
        cand_budget = max(top_k * 3, 15)
        rationale = "conceptual_hybrid_retrieval"
    else:
        qtype = QueryType.GENERAL_QUESTION
        strat = RetrievalStrategy.HYBRID_RRF
        cand_budget = max(top_k * 3, 15)
        rationale = "general_book_query"

    return RetrievalPlan(
        query_type=qtype,
        strategy=strat,
        doc_scope=doc_scope,
        original_query=q,
        rewritten_query=normalize_multilingual_doc_query(rewritten),
        rewrite_applied=rewrite_applied,
        entity_identifiers=entities,
        requested_chapter=req_chapter,
        requested_section=req_section,
        requested_page=req_page,
        candidate_budget=cand_budget,
        top_k=top_k,
        context_budget_tokens=context_budget_tokens,
        require_exact_quote=req_quote,
        confidence=0.88 if strat != RetrievalStrategy.NONE else 0.95,
        rationale=rationale,
    )


# ---------------------------------------------------------------------------
# 7. Stemmed BM25, Entity Disambiguation, Non-Displacing Neighbors & MMR (Tasks 10-13)
# ---------------------------------------------------------------------------


def _light_stem(token: str) -> str:
    """Lightweight English suffix stemmer (zero deps); leaves short/non-ASCII tokens intact."""
    t = token.lower()
    if len(t) <= 4 or not t.isascii():
        return t
    for suf in ("ational", "fulness", "ousness", "ization", "ement", "ments", "ingly", "edly", "iness", "ies", "ied", "ing", "ers", "est", "ion", "ity", "ous", "ive", "ize", "ise", "ed", "ly", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            if suf in ("ies", "ied"):
                return t[: -len(suf)] + "y"
            return t[: -len(suf)]
    return t


def stemmed_tokenize(text: str) -> list[str]:
    return [_light_stem(tok) for tok in bm25_tokenize(text)]


class StemmedBM25Index:
    """Optional stemmed BM25 index complementing exact unstemmed BM25."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(texts)
        self.doc_lens: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        total_len = 0
        for idx, txt in enumerate(texts):
            toks = stemmed_tokenize(txt)
            self.doc_lens.append(len(toks))
            total_len += len(toks)
            for term, freq in collections.Counter(toks).items():
                self.postings[term].append((idx, freq))
        self.avgdl = (total_len / self.n_docs) if self.n_docs > 0 else 1.0
        self.idf = {
            term: math.log(1.0 + (self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def score_all(self, query: str) -> dict[int, float]:
        q_toks = stemmed_tokenize(query)
        if not q_toks:
            return {}
        scores: dict[int, float] = collections.defaultdict(float)
        for term in set(q_toks):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_idx, tf in plist:
                dlen = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dlen / self.avgdl)
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return dict(scores)


def disambiguate_entity_hits(
    candidates: list[tuple[int, float]],
    chunks: list[dict[str, Any]],
    query: str,
    *,
    full_match_bonus: float = 0.020,
    partial_mismatch_penalty: float = 0.015,
) -> list[tuple[int, float]]:
    """Enforce exact multi-word entity identity (e.g. Rohan Mehta vs Rohan Verma)."""
    entities = extract_query_entities(query)
    multi_word = [e for e in entities if " " in e]
    if not multi_word:
        return candidates

    adjusted: list[tuple[int, float]] = []
    for doc_idx, score in candidates:
        txt_low = (chunks[doc_idx].get("text") or "").lower()
        bonus = 0.0
        for ent in multi_word:
            el = ent.lower()
            parts = el.split()
            if el in txt_low:
                bonus += full_match_bonus
            elif len(parts) >= 2:
                # Penalize chunks that mention first name (e.g. "Rohan") without the surname ("Mehta")
                # or mention surname without first name when a conflicting first/last name is present
                has_first = re.search(rf"\b{re.escape(parts[0])}\b", txt_low) is not None
                has_last = re.search(rf"\b{re.escape(parts[-1])}\b", txt_low) is not None
                if has_first and not has_last:
                    bonus -= partial_mismatch_penalty
                elif has_last and not has_first:
                    bonus -= partial_mismatch_penalty * 0.5
        adjusted.append((doc_idx, score + bonus))
    return sorted(adjusted, key=lambda x: x[1], reverse=True)


def attach_non_displacing_context(
    hits: list[dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    parent_map: dict[str, dict[str, Any]] | None = None,
    *,
    max_extra_words: int = 80,
) -> list[dict[str, Any]]:
    """Attach adjacent/parent context in separate fields WITHOUT displacing or duplicating primary hits."""
    if not hits or not all_chunks:
        return hits

    id_to_idx = {c.get("chunk_id"): i for i, c in enumerate(all_chunks) if c.get("chunk_id")}
    selected_ids = {h.get("chunk_id") for h in hits if h.get("chunk_id")}
    out: list[dict[str, Any]] = []

    for h in hits:
        item = dict(h)
        base_text = item.get("text") or ""
        item["primary_text"] = base_text
        cid = item.get("chunk_id")
        idx = id_to_idx.get(cid) if cid else None
        doc_id = item.get("doc_id")
        page = item.get("page")

        neighbor_before = ""
        neighbor_after = ""
        parent_ctx = ""

        # Parent-child expansion (Task 7 / D) if available
        pid = item.get("parent_id")
        if parent_map and pid and pid in parent_map:
            ptxt = parent_map[pid].get("text", "")
            if ptxt and ptxt != base_text and len(ptxt.split()) <= len(base_text.split()) + max_extra_words:
                parent_ctx = ptxt

        if idx is not None and not parent_ctx:
            extra_used = 0
            if idx > 0:
                prev_c = all_chunks[idx - 1]
                if prev_c.get("doc_id") == doc_id and prev_c.get("chunk_id") not in selected_ids:
                    if prev_c.get("page") == page and (
                        is_dialogue_continuation(prev_c.get("text", ""), base_text)
                        or len(base_text.split()) < 40
                    ):
                        snip = " ".join((prev_c.get("text") or "").split()[-35:])
                        if snip and snip not in base_text:
                            neighbor_before = snip
                            extra_used += len(snip.split())
            if idx + 1 < len(all_chunks) and extra_used < max_extra_words:
                next_c = all_chunks[idx + 1]
                if next_c.get("doc_id") == doc_id and next_c.get("chunk_id") not in selected_ids:
                    if next_c.get("page") == page and (
                        is_dialogue_continuation(base_text, next_c.get("text", ""))
                        or len(base_text.split()) < 45
                    ):
                        budget = min(40, max_extra_words - extra_used)
                        snip = " ".join((next_c.get("text") or "").split()[:budget])
                        if snip and snip not in base_text:
                            neighbor_after = snip

        item["neighbor_before"] = neighbor_before
        item["neighbor_after"] = neighbor_after
        item["parent_context"] = parent_ctx
        item["expanded"] = bool(neighbor_before or neighbor_after or parent_ctx)
        # Keep `text` clean with primary text + bounded non-duplicating context
        if parent_ctx:
            item["text"] = parent_ctx
        elif neighbor_before or neighbor_after:
            parts = [p for p in (neighbor_before, base_text, neighbor_after) if p]
            item["text"] = "\n".join(parts)
        out.append(item)
    return out


def select_diverse_evidence(
    hits: list[dict[str, Any]],
    *,
    top_k: int = 5,
    lambda_param: float = 0.72,
    dup_jaccard_threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Lightweight MMR diversity selection; drops near-duplicates while preserving conflicts."""
    if len(hits) <= 1:
        return hits[:top_k]

    token_sets = [set(bm25_tokenize(h.get("primary_text") or h.get("text") or "")) for h in hits]
    max_rank_score = max(float(h.get("rrf_score", h.get("score", 0.0))) for h in hits) or 1.0
    rel_scores = [float(h.get("rrf_score", h.get("score", 0.0))) / max_rank_score for h in hits]

    selected_idx: list[int] = []
    remaining = list(range(len(hits)))

    while remaining and len(selected_idx) < top_k:
        best_i = None
        best_mmr = -1e9
        for i in remaining:
            if not selected_idx:
                mmr = rel_scores[i]
            else:
                max_sim = 0.0
                for j in selected_idx:
                    union = token_sets[i] | token_sets[j]
                    sim = (len(token_sets[i] & token_sets[j]) / len(union)) if union else 0.0
                    if sim > max_sim:
                        max_sim = sim
                if max_sim >= dup_jaccard_threshold:
                    continue
                mmr = lambda_param * rel_scores[i] - (1.0 - lambda_param) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_i = i
        if best_i is None:
            break
        selected_idx.append(best_i)
        remaining.remove(best_i)

    return [hits[i] for i in selected_idx]


# ---------------------------------------------------------------------------
# 8. Hybrid Document Index (Tasks 10, 14, 15)
# ---------------------------------------------------------------------------


class HybridDocumentIndex:
    """In-memory hybrid retriever for a single versioned document index.

    Supports dense DI (callable returning list[tuple[int, float]]), unstemmed BM25,
    stemmed BM25, RRF fusion, chapter-scoped retrieval, and whole-document sampling.
    """

    def __init__(
        self,
        doc_id: str,
        chunks: list[dict[str, Any]],
        *,
        parent_map: dict[str, dict[str, Any]] | None = None,
        dense_search_fn: Callable[[str, int], list[tuple[int, float]]] | None = None,
        manifest: IndexManifest | dict[str, Any] | None = None,
    ) -> None:
        self.doc_id = doc_id
        self.chunks = list(chunks)
        self.parent_map = dict(parent_map or {})
        self.dense_search_fn = dense_search_fn
        self.manifest = manifest.to_dict() if isinstance(manifest, IndexManifest) else (manifest or {})
        texts = [c.get("text", "") for c in self.chunks]
        self.bm25 = BM25Index(texts)
        self.stemmed_bm25 = StemmedBM25Index(texts)

    def retrieve(
        self,
        plan: RetrievalPlan,
        *,
        expand_neighbors: bool = True,
        use_mmr: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Execute adaptive retrieval according to `RetrievalPlan`."""
        meta: dict[str, Any] = {
            "strategy": plan.strategy.value,
            "query_type": plan.query_type.value,
            "coverage_ratio": None,
            "regions_covered": [],
        }
        if plan.strategy == RetrievalStrategy.NONE or not self.chunks:
            return [], meta

        query = plan.rewritten_query or plan.original_query
        cand_k = min(plan.candidate_budget, len(self.chunks))

        # 1. Exact page lookup
        if plan.requested_page is not None:
            pg_indices = [i for i, c in enumerate(self.chunks) if int(c.get("page", -1)) == plan.requested_page]
            if pg_indices:
                hits = self._format_hits([(i, 1.0) for i in pg_indices[: plan.top_k]], {}, {}, {})
                return hits, meta

        # 2. Chapter-scoped retrieval (Task 14)
        if plan.strategy == RetrievalStrategy.CHAPTER_SCOPED and plan.requested_chapter:
            chap_hits, chap_meta = self._retrieve_chapter(plan)
            if chap_hits:
                meta.update(chap_meta)
                return chap_hits, meta

        # 3. Whole-document hierarchical coverage (Task 15)
        if plan.strategy == RetrievalStrategy.HIERARCHICAL_GLOBAL:
            global_hits, global_meta = self._retrieve_whole_document(plan)
            meta.update(global_meta)
            return global_hits, meta

        # 4. Hybrid / Sparse Entity / Quotation / Followup
        dense_ranked: list[tuple[int, float]] = []
        if self.dense_search_fn is not None and plan.strategy != RetrievalStrategy.EXACT_QUOTATION:
            dense_ranked = self.dense_search_fn(query, cand_k)
        dense_map = dict(dense_ranked)
        dense_rank_map = {idx: r for r, (idx, _) in enumerate(dense_ranked, start=1)}

        bm25_scores = self.bm25.score_all(query)
        bm25_ranked = sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)[:cand_k]
        bm25_rank_map = {idx: r for r, (idx, _) in enumerate(bm25_ranked, start=1)}

        stemmed_scores = self.stemmed_bm25.score_all(query)
        stemmed_ranked = sorted(stemmed_scores.items(), key=lambda x: x[1], reverse=True)[:cand_k]

        bm25_weight = 1.2 if plan.strategy in (RetrievalStrategy.SPARSE_ENTITY, RetrievalStrategy.EXACT_QUOTATION) else 0.8
        fused = rrf_fuse(dense_ranked, bm25_ranked, k=60, dense_weight=1.0, bm25_weight=bm25_weight)
        # Add mild stemmed BM25 contribution for conceptual/inflected matches (not exact quotes)
        if plan.strategy != RetrievalStrategy.EXACT_QUOTATION:
            fused_dict = dict(fused)
            for rank, (idx, _sc) in enumerate(stemmed_ranked, start=1):
                fused_dict[idx] = fused_dict.get(idx, 0.0) + 0.35 / (60 + rank)
            fused = sorted(fused_dict.items(), key=lambda x: x[1], reverse=True)

        # Opening-scene candidate expansion before final ranking
        if re.search(r"\b(?:opening\s+(?:scene|chapter|pages?)|first\s+chapter|beginning)\b", query, re.I):
            fused_ids = {i for i, _ in fused}
            for i, c in enumerate(self.chunks):
                if int(c.get("page", 9999)) <= 15 and i not in fused_ids:
                    fused.append((i, 0.005))

        fused = disambiguate_entity_hits(fused, self.chunks, plan.original_query)
        hits = self._format_hits(fused[:cand_k], dense_map, dense_rank_map, bm25_scores, bm25_rank_map)

        if use_mmr and plan.strategy != RetrievalStrategy.EXACT_QUOTATION:
            hits = select_diverse_evidence(hits, top_k=plan.top_k)
        else:
            hits = hits[: plan.top_k]

        if expand_neighbors:
            hits = attach_non_displacing_context(hits, self.chunks, self.parent_map)
        return hits, meta

    def _format_hits(
        self,
        ranked: list[tuple[int, float]],
        dense_map: dict[int, float],
        dense_rank_map: dict[int, int],
        bm25_scores: dict[int, float],
        bm25_rank_map: dict[int, int] | None = None,
    ) -> list[dict[str, Any]]:
        bm25_rank_map = bm25_rank_map or {}
        out: list[dict[str, Any]] = []
        for idx, rrf_sc in ranked:
            c = self.chunks[idx]
            has_dense = idx in dense_map
            b_sc = float(bm25_scores.get(idx, 0.0))
            has_bm25 = b_sc > 0.0
            channels: list[str] = []
            if has_dense:
                channels.append("dense")
            if has_bm25:
                channels.append("bm25")
            item: dict[str, Any] = {
                "chunk_id": c.get("chunk_id"),
                "parent_id": c.get("parent_id"),
                "doc_id": c.get("doc_id") or self.doc_id,
                "page": int(c.get("page", 0)),
                "text": c.get("text", ""),
                "score": round(float(rrf_sc), 4),
                "rrf_score": round(float(rrf_sc), 4),
                "dense_score": round(float(dense_map[idx]), 4) if has_dense else None,
                "bm25_score": round(b_sc, 4),
                "has_dense": has_dense,
                "has_bm25": has_bm25,
                "dense_rank": dense_rank_map.get(idx),
                "bm25_rank": bm25_rank_map.get(idx),
                "retrieval_channels": channels,
            }
            if c.get("chapter"):
                item["chapter"] = c["chapter"]
            if c.get("section"):
                item["section"] = c["section"]
            out.append(item)
        return out

    def _retrieve_chapter(self, plan: RetrievalPlan) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        req_chap = (plan.requested_chapter or "").lower().strip()
        chap_indices = [
            i for i, c in enumerate(self.chunks)
            if req_chap and req_chap in (c.get("chapter") or "").lower()
        ]
        if not chap_indices:
            return [], {}
        bm25_scores = self.bm25.score_all(plan.rewritten_query)
        # Keep chronological order if summary-like, or rank by relevance + chronology
        chosen = chap_indices[: plan.top_k] if len(chap_indices) <= plan.top_k else sorted(
            sorted(chap_indices, key=lambda i: bm25_scores.get(i, 0.0), reverse=True)[: plan.top_k]
        )
        hits = self._format_hits([(i, 0.05) for i in chosen], {}, {}, bm25_scores)
        cov = round(len(chosen) / len(chap_indices), 3)
        return hits, {
            "chapter_matched": plan.requested_chapter,
            "chunks_in_chapter": len(chap_indices),
            "chunks_returned": len(chosen),
            "coverage_ratio": cov,
        }

    def _retrieve_whole_document(self, plan: RetrievalPlan) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        n = len(self.chunks)
        if n == 0:
            return [], {"coverage_ratio": 0.0, "regions_covered": []}
        # Sample across 3 structural regions (early, middle, late) + top BM25 matches
        bm25_scores = self.bm25.score_all(plan.rewritten_query)
        third = max(1, n // 3)
        regions = [("early", 0, third), ("middle", third, 2 * third), ("late", 2 * third, n)]
        chosen: list[int] = []
        covered_regions: list[str] = []
        for rname, start, end in regions:
            region_idxs = list(range(start, end))
            if not region_idxs:
                continue
            best_in_region = max(region_idxs, key=lambda i: bm25_scores.get(i, 0.0))
            if best_in_region not in chosen:
                chosen.append(best_in_region)
                covered_regions.append(rname)
        # Fill remaining up to top_k with highest-scoring distinct chunks
        for idx, _ in sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True):
            if len(chosen) >= plan.top_k:
                break
            if idx not in chosen:
                chosen.append(idx)
        chosen.sort()  # Chronological order
        hits = self._format_hits([(i, 0.05) for i in chosen[: plan.top_k]], {}, {}, bm25_scores)
        cov = round(len(hits) / n, 4)
        return hits, {
            "coverage_ratio": cov,
            "total_chunks": n,
            "chunks_returned": len(hits),
            "regions_covered": covered_regions,
            "partial_coverage": len(hits) < n,
        }


# ---------------------------------------------------------------------------
# 9. Privacy & Concurrency Deletion-Epoch Registry (Tasks 22, 23)
# ---------------------------------------------------------------------------


_CACHE_INVALIDATORS: list[Callable[[str | None], None]] = []
_CACHE_INV_LOCK = threading.Lock()


def register_cache_invalidator(fn: Callable[[str | None], None]) -> None:
    """Register a module/cache invalidator callback invoked on document/profile/user deletion."""
    with _CACHE_INV_LOCK:
        if fn not in _CACHE_INVALIDATORS:
            _CACHE_INVALIDATORS.append(fn)


def notify_cache_invalidators(doc_id: str | None = None) -> None:
    """Notify all registered document cache invalidators."""
    with _CACHE_INV_LOCK:
        callbacks = list(_CACHE_INVALIDATORS)
    for cb in callbacks:
        try:
            cb(doc_id)
        except Exception:
            pass


class DerivedDocumentIndexRegistry:
    """Tracks derived document indexes & caches with Phase 07 deletion-epoch fencing.

    Prevents stale retrieved evidence or invalidated/deleted document chunks from
    reaching prompt construction or model dispatch.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._epochs: dict[tuple[str, str], int] = collections.defaultdict(int)
        self._indexes: dict[tuple[str, str, str], HybridDocumentIndex] = {}
        self._profiles: dict[tuple[str, str, str], dict[str, Any]] = {}

    def current_epoch(self, user_id: str, profile_id: str) -> int:
        with self._lock:
            return self._epochs[(user_id, profile_id)]

    def register_index(
        self,
        user_id: str,
        profile_id: str,
        doc_id: str,
        index: HybridDocumentIndex,
        profile: dict[str, Any] | None = None,
    ) -> int:
        with self._lock:
            key = (user_id, profile_id, doc_id)
            self._indexes[key] = index
            if profile is not None:
                self._profiles[key] = profile
            return self._epochs[(user_id, profile_id)]

    def get_index(self, user_id: str, profile_id: str, doc_id: str) -> HybridDocumentIndex | None:
        with self._lock:
            return self._indexes.get((user_id, profile_id, doc_id))

    def get_profile(self, user_id: str, profile_id: str, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._profiles.get((user_id, profile_id, doc_id))

    def invalidate_document(self, user_id: str, profile_id: str, doc_id: str) -> bool:
        """Remove derived index/profile for one document and advance deletion epoch."""
        with self._lock:
            self._epochs[(user_id, profile_id)] += 1
            k = (user_id, profile_id, doc_id)
            existed = k in self._indexes or k in self._profiles
            self._indexes.pop(k, None)
            self._profiles.pop(k, None)
        notify_cache_invalidators(doc_id)
        return existed

    def is_epoch_valid(
        self,
        user_id: str,
        profile_id: str,
        doc_id: str,
        captured_epoch: int,
    ) -> bool:
        """Verify that neither deletion nor document invalidation occurred since retrieval started."""
        with self._lock:
            return self._epochs[(user_id, profile_id)] == captured_epoch

    def handle_memory_deletion(self, req: Any, ephemeral_tokens: tuple[str, ...] = ()) -> None:
        """Phase 07 `register_derived_deletion_handler` callback."""
        _ = ephemeral_tokens
        uid = (getattr(req, "user_id", None) or "").strip()
        pid = (getattr(req, "profile_id", None) or "").strip()
        doc_id = (getattr(req, "doc_id", None) or "").strip()
        with self._lock:
            self._epochs[(uid, pid)] += 1
            keys = list(self._indexes.keys()) + list(self._profiles.keys())
            for k in set(keys):
                if k[0] == uid and k[1] == pid and (not doc_id or k[2] == doc_id):
                    self._indexes.pop(k, None)
                    self._profiles.pop(k, None)
        notify_cache_invalidators(doc_id or None)


# ---------------------------------------------------------------------------
# Day 5 Phase 11 — LiteraryQA Entity Isolation & Attribution (DAY5-LQ-001..004)
# ---------------------------------------------------------------------------


def filter_entity_consistent_hits(
    hits: list[dict[str, Any]],
    target_entities: list[str] | tuple[str, ...],
    *,
    conflicting_entities: list[str] | tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Prevent unrelated-entity passages from displacing target evidence (DAY5-LQ-002).

    Keeps hits mentioning any target entity (preserving multi-entity overlap scenes);
    drops hits that mention ONLY conflicting/unrelated entities and zero target entities.
    """
    if not hits or not target_entities:
        return list(hits)
    targets = [t.strip().lower() for t in target_entities if t and t.strip()]
    conflicts = [c.strip().lower() for c in conflicting_entities if c and c.strip()]
    if not targets:
        return list(hits)

    kept: list[dict[str, Any]] = []
    for h in hits:
        txt = (h.get("text") or "").lower()
        has_target = any(re.search(rf"\b{re.escape(t)}\b", txt) for t in targets)
        has_conflict = any(re.search(rf"\b{re.escape(c)}\b", txt) for c in conflicts) if conflicts else False
        if has_target or not has_conflict:
            kept.append(h)
    return kept


def classify_claim_speaker(
    passage: str,
    character_names: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Distinguish narrator assertions from character claims and nested quotes (DAY5-LQ-003)."""
    text = passage or ""
    has_double = '"' in text or "“" in text
    has_single = bool(re.search(r"'[^']{3,}'", text))
    is_nested = has_double and has_single
    mentioned = [c for c in character_names if c and re.search(rf"\b{re.escape(c)}\b", text, re.I)]
    attributed = False
    speaker: str | None = None
    for c in mentioned:
        if re.search(
            rf"\b{re.escape(c)}\b\s+(?:said|replied|claimed|insisted|believed|whispered|told|wrote|argued|thought)\b|"
            rf"\b(?:according\s+to|said|replied|whispered)\s+{re.escape(c)}\b",
            text,
            re.I,
        ):
            attributed = True
            speaker = c
            break
    if is_nested:
        kind = "NESTED_QUOTE"
    elif attributed or (has_double and mentioned):
        kind = "CHARACTER_CLAIM"
    else:
        kind = "DIRECT_NARRATOR"
    return {
        "claim_source": kind,
        "speaker": speaker or (mentioned[0] if (mentioned and has_double) else "narrator"),
        "mentioned_characters": mentioned,
    }


def sort_passages_chronologically(passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order document passages by explicit year (when present) then page number (FEAT-060)."""
    def _key(p: dict[str, Any]) -> tuple[int, int]:
        years = [int(y) for y in re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", p.get("text") or "")]
        return (min(years) if years else 99999, int(p.get("page", 0) or 0))
    return sorted(passages, key=_key)
