"""Shared helpers for Phase 2 (document processing): config, SQLite schema, small text utilities."""
from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def utf8_stdout() -> None:
    """Windows writes redirected output in cp1252; never crash on special characters."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def load_cfg() -> dict:
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    cfg.setdefault("dedup", {})
    cfg["dedup"].setdefault("shingle_words", 4)
    cfg["dedup"].setdefault("num_perm", 128)
    cfg["dedup"].setdefault("near_threshold", 0.75)
    cfg["dedup"].setdefault("containment_threshold", 0.5)
    return cfg


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, source TEXT, format TEXT, path TEXT, split TEXT, title TEXT,
    contract_type TEXT,            -- gold type (CUAD folder / 'NDA'); NULL for documents added later
    predicted_type TEXT, type_confidence REAL,
    text TEXT, n_chars INTEGER, n_pages INTEGER, page_starts TEXT,   -- JSON list of char offsets
    sha256 TEXT,                   -- of normalised text (exact-duplicate key)
    minhash BLOB, n_shingles INTEGER,
    canonical_id TEXT, dup_kind TEXT,                                -- set by dedup
    parties TEXT, governing_law TEXT, effective_date TEXT, is_amendment INTEGER,
    n_redactions INTEGER, file_sig TEXT, added_at TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, doc_id TEXT, seq INTEGER, text TEXT,
    char_start INTEGER, char_end INTEGER, page INTEGER, section TEXT, n_tokens INTEGER,
    indexed_at TEXT                -- set by Phase 3 when the chunk is in the retrieval indexes
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT, chunk_id TEXT, text TEXT, norm TEXT,
    label TEXT, method TEXT        -- spacy | rule
);
CREATE INDEX IF NOT EXISTS ent_norm ON entities(norm);
CREATE INDEX IF NOT EXISTS ent_doc ON entities(doc_id);
CREATE TABLE IF NOT EXISTS relations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, head TEXT, head_type TEXT, rel TEXT, tail TEXT,
    tail_type TEXT, doc_id TEXT, chunk_id TEXT, evidence TEXT, method TEXT
);
CREATE INDEX IF NOT EXISTS rel_head ON relations(head);
CREATE INDEX IF NOT EXISTS rel_tail ON relations(tail);
CREATE TABLE IF NOT EXISTS duplicates (
    a TEXT, b TEXT, jaccard REAL, containment_a_in_b REAL, containment_b_in_a REAL, kind TEXT,
    PRIMARY KEY (a, b)
);
CREATE TABLE IF NOT EXISTS ingest_log (
    ts TEXT, doc_id TEXT, action TEXT, detail TEXT
);
"""


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    cfg = load_cfg()
    p = Path(db_path) if db_path else ROOT / cfg["paths"]["db"]
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    # Streamlit answers each request in its own thread, while the retriever (and its connection) is cached
    # across requests; the app only reads through it (uploads are written by a separate process)
    con = sqlite3.connect(p, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


# ---------------------------------------------------------------- text utilities
ORG_SUFFIX = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "llc",
              "l", "c", "plc", "sa", "s", "a", "ag", "gmbh", "lp", "p", "llp", "nv", "bv", "the",
              "de", "cv", "sp", "z", "o", "oo", "spa", "pte", "pty", "kg", "kgaa", "ab", "oy", "as"}


def norm_org(name: str) -> str:
    """'NETGEAR, Inc.' -> 'netgear'; used to link the same party across contracts."""
    toks = re.findall(r"[a-z0-9]+", name.lower())
    while toks and toks[-1] in ORG_SUFFIX:
        toks.pop()
    while toks and toks[0] == "the":
        toks.pop(0)
    return " ".join(toks)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def est_tokens(text: str) -> int:
    """Cheap sub-word token estimate (English legal text: about 1.3 tokens per word)."""
    return int(len(text.split()) * 1.3) + 1
