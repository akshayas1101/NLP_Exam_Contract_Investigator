"""Phase 2 pipeline: parse -> redact -> chunk -> classify -> NER/relations -> duplicates -> SQLite.

  python docproc/build_corpus.py                  # all documents in data/processed/subset.csv
                                                  # (incremental: unchanged documents are skipped)
  python docproc/build_corpus.py --add "C:\\path\\new_contract.pdf"   # add one new document
  python docproc/build_corpus.py --rebuild        # start from an empty database
  python docproc/build_corpus.py --db data/processed/chunks_256.sqlite --chunk-size 256 --skip-nlp
                                                  # alternative chunking for the Phase 7 experiments

Writes data/processed/metadata.sqlite (tables documents, chunks, entities, relations, duplicates,
ingest_log) and results/phase2/stats.json (+ classifier.json). New chunks have indexed_at = NULL,
so Phase 3 indexes only what was added (incremental indexing).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docproc import chunk as chunker  # noqa: E402
from docproc import dedup  # noqa: E402
from docproc.common import ROOT, connect, load_cfg, norm_org, utf8_stdout  # noqa: E402
from docproc.classify import canon_type  # noqa: E402
from docproc.parse import parse_file  # noqa: E402

RES = ROOT / "results" / "phase2"


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def file_sig(path: Path, extra: str = "") -> str:
    st = path.stat()
    return f"{st.st_size}-{int(st.st_mtime)}{extra}"


def subset_rows() -> list[dict]:
    p = ROOT / "data/processed/subset.csv"
    if not p.exists():
        raise SystemExit("data/processed/subset.csv missing - run ingest/select_subset.py first")
    rows = []
    for r in pd.read_csv(p).to_dict("records"):
        path = ROOT / r["path"]
        nli_id = int(r["doc_id"].split("-")[1]) if r["source"] == "contractnli" else None
        rows.append({"doc_id": r["doc_id"], "source": r["source"], "format": r["format"], "path": path,
                     "split": r["split"], "nli_id": nli_id,
                     "contract_type": "NDA" if r["source"] == "contractnli" else canon_type(r["contract_type"])})
    return rows


def remove_doc(con, doc_id: str) -> None:
    for t, col in (("chunks", "doc_id"), ("entities", "doc_id"), ("relations", "doc_id"), ("documents", "doc_id")):
        con.execute(f"DELETE FROM {t} WHERE {col}=?", (doc_id,))
    con.execute("DELETE FROM duplicates WHERE a=? OR b=?", (doc_id, doc_id))


def ingest(con, rows: list[dict], cfg: dict, skip_nlp: bool) -> list[str]:
    """Parse + chunk (+ NER) every row whose file changed. Returns the doc_ids (re)processed."""
    ck = cfg["chunking"]
    existing = {r["doc_id"]: r["file_sig"] for r in con.execute("SELECT doc_id, file_sig FROM documents")}
    todo = [r for r in rows
            if existing.get(r["doc_id"]) != file_sig(r["path"], f"-{r['nli_id']}" if r["nli_id"] is not None else "")]
    print(f"{len(rows)} documents listed, {len(rows) - len(todo)} unchanged, {len(todo)} to process")
    done, t0 = [], time.time()
    for i, r in enumerate(todo, 1):
        sig = file_sig(r["path"], f"-{r['nli_id']}" if r["nli_id"] is not None else "")
        try:
            p = parse_file(r["path"], r["nli_id"])
        except Exception as e:  # a broken file must not stop the whole build
            print(f"  !! {r['doc_id']}: could not parse {r['path'].name}: {e}")
            con.execute("INSERT INTO ingest_log VALUES (?,?,?,?)", (now(), r["doc_id"], "parse_error", str(e)[:300]))
            continue
        text = p["text"]
        chunks = chunker.chunk_document(r["doc_id"], text, p["page_starts"], ck["size_tokens"],
                                        ck["overlap_tokens"], ck["split_on_clauses"])
        sig_arr, n_sh = dedup.minhash(text, cfg["dedup"]["shingle_words"], cfg["dedup"]["num_perm"])
        remove_doc(con, r["doc_id"])
        con.execute("""INSERT INTO documents (doc_id, source, format, path, split, title, contract_type, text, n_chars,
                       n_pages, page_starts, sha256, minhash, n_shingles, n_redactions, file_sig, added_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (r["doc_id"], r["source"], r["format"], str(r["path"].relative_to(ROOT) if r["path"].is_relative_to(ROOT)
                     else r["path"]), r["split"], p["title"], r["contract_type"], text, len(text),
                     len(p["page_starts"]), json.dumps(p["page_starts"]), dedup.sha256_norm(text),
                     sig_arr.tobytes(), n_sh, p["n_redactions"], sig, now()))
        con.executemany("""INSERT INTO chunks (chunk_id, doc_id, seq, text, char_start, char_end, page, section, n_tokens)
                           VALUES (:chunk_id,:doc_id,:seq,:text,:char_start,:char_end,:page,:section,:n_tokens)""", chunks)
        if not skip_nlp:
            from docproc import extract
            info = extract.doc_level(r["doc_id"], text, p["title"], chunks)
            ents, persons = extract.chunk_entities(chunks)
            con.executemany("INSERT INTO entities (doc_id, chunk_id, text, norm, label, method) VALUES "
                            "(:doc_id,:chunk_id,:text,:norm,:label,:method)", ents + info["entities"])
            con.executemany("INSERT INTO relations (head, head_type, rel, tail, tail_type, doc_id, chunk_id, evidence, method)"
                            " VALUES (:head,:head_type,:rel,:tail,:tail_type,:doc_id,:chunk_id,:evidence,:method)",
                            info["relations"])
            con.execute("UPDATE documents SET parties=?, governing_law=?, effective_date=?, is_amendment=? WHERE doc_id=?",
                        (json.dumps(info["parties"]), info["governing_law"], info["effective_date"],
                         int(info["is_amendment"]), r["doc_id"]))
            con.execute("INSERT INTO ingest_log VALUES (?,?,?,?)",
                        (now(), r["doc_id"], "ingest", f"{len(chunks)} chunks, {len(ents)} entities, {persons} PERSON dropped, "
                                                       f"{p['n_redactions']} redactions"))
        con.commit()
        done.append(r["doc_id"])
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} documents ({time.time() - t0:.0f}s)")
    return done


def classify_docs(con, changed: list[str], retrain: bool) -> dict | None:
    from docproc import classify
    res = None
    if retrain or not classify.MODEL.exists():
        test = [dict(r) for r in con.execute(
            "SELECT doc_id, text, contract_type FROM documents WHERE contract_type IS NOT NULL AND doc_id NOT LIKE '%-dup'")]
        sub = pd.read_csv(ROOT / "data/processed/subset.csv")
        keys = {classify.norm_key(p) for p in sub[sub["source"] == "cuad"]["path"]}
        print(f"training contract-type classifier (test = {len(test)} indexed documents) ...")
        res = classify.train_and_eval(test, keys, load_cfg()["subset"]["exclude_types"])
        res.pop("_pred")
        RES.mkdir(parents=True, exist_ok=True)
        (RES / "classifier.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        changed = [r["doc_id"] for r in con.execute("SELECT doc_id FROM documents")]
    if changed:
        rows = [dict(r) for r in con.execute(
            f"SELECT doc_id, text FROM documents WHERE doc_id IN ({','.join('?' * len(changed))})", changed)]
        for r, (t, p) in zip(rows, classify.predict([r["text"] for r in rows])):
            con.execute("UPDATE documents SET predicted_type=?, type_confidence=? WHERE doc_id=?", (t, p, r["doc_id"]))
        con.commit()
    return res


def cross_document(con, cfg: dict, changed: list[str], full: bool) -> list[dict]:
    docs = []
    for r in con.execute("SELECT doc_id, format, sha256, minhash, n_shingles FROM documents"):
        docs.append({"doc_id": r["doc_id"], "format": r["format"], "sha256": r["sha256"],
                     "sig": np.frombuffer(r["minhash"], dtype=np.uint64), "n_shingles": r["n_shingles"]})
    if full:
        con.execute("DELETE FROM duplicates")
    pairs = dedup.find_pairs(docs, cfg, None if full else set(changed))
    con.executemany("INSERT OR REPLACE INTO duplicates VALUES (:a,:b,:jaccard,:containment_a_in_b,:containment_b_in_a,:kind)",
                    pairs)
    all_pairs = [dict(r) for r in con.execute("SELECT * FROM duplicates")]
    cmap = dedup.canonical_map([d["doc_id"] for d in docs], {d["doc_id"]: d["format"] for d in docs}, all_pairs)
    con.executemany("UPDATE documents SET canonical_id=?, dup_kind=? WHERE doc_id=?",
                    [(c, k, d) for d, (c, k) in cmap.items()])

    # cross-document relations (recomputed every run, cheap)
    con.execute("DELETE FROM relations WHERE rel IN ('CONTAINS','AMENDS','SAME_CONTRACT_AS','OVERLAPS_WITH')")
    rels, linked = [], set()
    amend = {r["doc_id"]: bool(r["is_amendment"]) for r in con.execute("SELECT doc_id, is_amendment FROM documents")}
    for p in all_pairs:
        if p["kind"] in ("exact", "near_duplicate"):
            rels.append((p["a"], "DOC", "SAME_CONTRACT_AS", p["b"], "DOC", p["a"], None,
                         f"jaccard {p['jaccard']}", "minhash"))
        elif p["kind"] == "overlaps":
            # small = the document mostly contained in the other
            small, big, c = ((p["a"], p["b"], p["containment_a_in_b"]) if p["containment_a_in_b"] >= p["containment_b_in_a"]
                             else (p["b"], p["a"], p["containment_b_in_a"]))
            if amend.get(small) and not amend.get(big):
                rel = "AMENDS"            # an amendment repeating much of the agreement it amends
                rels.append((small, "DOC", rel, big, "DOC", small, None, f"text overlap: containment {c}", "minhash"))
            else:
                rel = "CONTAINS" if c >= 0.8 else "OVERLAPS_WITH"
                rels.append((big, "DOC", rel, small, "DOC", big, None, f"containment {c}", "minhash"))
            linked.add((small, big)); linked.add((big, small))
    meta = {r["doc_id"]: r for r in con.execute(
        "SELECT doc_id, parties, is_amendment, effective_date, canonical_id FROM documents WHERE parties IS NOT NULL")}
    pnorm = {d: {p["norm"] for p in json.loads(m["parties"] or "[]")} for d, m in meta.items()}
    for a, ma in meta.items():
        if not ma["is_amendment"] or ma["canonical_id"] != a:
            continue
        for b, mb in meta.items():
            shared = pnorm[a] & pnorm[b]
            if b == a or mb["is_amendment"] or mb["canonical_id"] != b or len(shared) < 2 and len(pnorm[a]) >= 2:
                continue
            if shared and (a, b) not in linked:
                rels.append((a, "DOC", "AMENDS", b, "DOC", a, None, "shared parties: " + ", ".join(sorted(shared)),
                             "rule"))
    con.executemany("INSERT INTO relations (head, head_type, rel, tail, tail_type, doc_id, chunk_id, evidence, method)"
                    " VALUES (?,?,?,?,?,?,?,?,?)", rels)
    con.commit()
    return all_pairs


def evaluate(con, pairs: list[dict], clf_res: dict | None, with_extraction: bool = True) -> dict:
    s: dict = {"generated": now()}
    q = lambda sql: [dict(r) for r in con.execute(sql)]  # noqa: E731
    s["documents"] = {f"{r['source']}/{r['format']}": r["n"] for r in
                      q("SELECT source, format, COUNT(*) n FROM documents GROUP BY 1, 2")}
    c = q("SELECT COUNT(*) n, AVG(n_tokens) avg_tok, MAX(n_tokens) max_tok FROM chunks")[0]
    s["chunks"] = {"total": c["n"], "avg_tokens": round(c["avg_tok"] or 0, 1), "max_tokens": c["max_tok"]}
    s["redactions"] = q("SELECT COALESCE(SUM(n_redactions),0) n FROM documents")[0]["n"]
    s["entities"] = {r["label"]: r["n"] for r in q("SELECT label, COUNT(*) n FROM entities GROUP BY 1")}
    s["relations"] = {r["rel"]: r["n"] for r in q("SELECT rel, COUNT(*) n FROM relations GROUP BY 1")}
    s["duplicate_pairs"] = dict(Counter(p["kind"] for p in pairs))

    # near-duplicate detection vs the 10 planted PDF/TXT pairs
    ids = {r["doc_id"] for r in q("SELECT doc_id FROM documents")}
    expected = {tuple(sorted((d[:-4], d))) for d in ids if d.endswith("-dup") and d[:-4] in ids}
    found = {tuple(sorted((p["a"], p["b"]))) for p in pairs if p["kind"] in ("exact", "near_duplicate")}
    tp = expected & found
    s["dedup_eval"] = {"planted_pairs": len(expected), "found_pairs": len(found), "true_positives": len(tp),
                       "recall": round(len(tp) / max(len(expected), 1), 3),
                       "precision": round(len(tp) / max(len(found), 1), 3),
                       "planted_pair_jaccard": sorted([p["jaccard"] for p in pairs
                                                       if tuple(sorted((p["a"], p["b"]))) in expected]),
                       "other_pairs": [p for p in pairs if tuple(sorted((p["a"], p["b"]))) not in expected][:20]}

    # rule extraction vs CUAD expert labels
    lab_p = ROOT / "data/processed/cuad_labels_subset.csv"
    if lab_p.exists() and with_extraction:
        lab = pd.read_csv(lab_p)
        meta = {r["doc_id"]: r for r in q("SELECT doc_id, parties, governing_law FROM documents")}
        pg = pm = pe = pe_ok = law_n = law_ok = 0
        law_err = []
        for _, r in lab.iterrows():
            m = meta.get(r["doc_id"])
            if not m:
                continue
            gold = [norm_org(x) for x in str(r.get("Parties-Answer", "")).split(";") if x.strip() and x != "nan"]
            plist = json.loads(m["parties"] or "[]")
            ext = [p["norm"] for p in plist]
            ext_roles = ext + [norm_org(p["role"]) for p in plist if p.get("role")]
            match = lambda a, b: a and b and (a in b or b in a)  # noqa: E731
            # CUAD 'Parties' answers list company names AND roles ('Supplier'): recall counts both
            pg += len(gold); pm += sum(any(match(g, e) for e in ext_roles) for g in gold)
            pe += len(ext); pe_ok += sum(any(match(e, g) for g in gold) for e in ext)
            gl = str(r.get("Governing Law-Answer", ""))
            if gl and gl != "nan":
                law_n += 1
                ok = bool(m["governing_law"]) and (m["governing_law"].lower() in gl.lower()
                                                   or any(w in gl.lower() for w in m["governing_law"].lower().split()
                                                          if len(w) > 3))
                law_ok += ok
                if not ok:
                    law_err.append({"doc_id": r["doc_id"], "gold": gl[:80], "extracted": m["governing_law"]})
        s["extraction_eval_vs_cuad"] = {
            "party_recall": round(pm / max(pg, 1), 3), "party_precision": round(pe_ok / max(pe, 1), 3),
            "gold_parties": pg, "extracted_parties": pe,
            "governing_law_accuracy": round(law_ok / max(law_n, 1), 3), "governing_law_docs": law_n,
            "governing_law_errors": law_err[:15]}
    if clf_res:
        s["classifier"] = {k: clf_res[k] for k in ("tfidf_lr", "keyword_rule", "majority", "train_docs", "test_docs",
                                                   "classes")}
    return s


def main() -> None:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", help="path of one new document (pdf/txt/html/docx) to add incrementally")
    ap.add_argument("--doc-id", help="id for --add (default: upload-<file name>)")
    ap.add_argument("--rebuild", action="store_true", help="delete the database first")
    ap.add_argument("--retrain-classifier", action="store_true")
    ap.add_argument("--db", help="alternative SQLite path (chunking experiments)")
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--overlap", type=int)
    ap.add_argument("--no-clauses", action="store_true", help="fixed windows instead of clause-aware chunks")
    ap.add_argument("--skip-nlp", action="store_true", help="no classifier/NER/relations (chunking experiments)")
    a = ap.parse_args()

    cfg = load_cfg()
    if a.chunk_size:
        cfg["chunking"]["size_tokens"] = a.chunk_size
    if a.overlap is not None:
        cfg["chunking"]["overlap_tokens"] = a.overlap
    if a.no_clauses:
        cfg["chunking"]["split_on_clauses"] = False
    db = Path(a.db) if a.db else ROOT / cfg["paths"]["db"]
    if a.rebuild and (db if db.is_absolute() else ROOT / db).exists():
        (db if db.is_absolute() else ROOT / db).unlink()
    con = connect(db)
    print(f"database: {db} | chunking: {cfg['chunking']}")

    t0 = time.time()
    if a.add:
        path = Path(a.add).resolve()
        if not path.exists():
            raise SystemExit(f"{path} not found")
        doc_id = a.doc_id or "upload-" + re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")[:40]
        rows = [{"doc_id": doc_id, "source": "upload", "format": path.suffix.lower().lstrip("."), "path": path,
                 "split": "added", "nli_id": None, "contract_type": None}]
        changed = ingest(con, rows, cfg, a.skip_nlp)
        if not a.skip_nlp:
            classify_docs(con, changed, retrain=False)
        pairs = cross_document(con, cfg, changed, full=False)
        d = dict(con.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone())
        nch = con.execute("SELECT COUNT(*) FROM chunks WHERE doc_id=?", (doc_id,)).fetchone()[0]
        print(f"\nadded {doc_id}: {d['n_chars']} chars, {nch} chunks, type {d['predicted_type']} "
              f"({d['type_confidence']}), law {d['governing_law']}, date {d['effective_date']}")
        print("parties:", [p["name"] + (f" ({p['role']})" if p["role"] else "") for p in json.loads(d["parties"] or "[]")])
        print("duplicate check:", [p for p in pairs if doc_id in (p["a"], p["b"])] or "no duplicates")
        print("canonical:", d["canonical_id"], d["dup_kind"])
        return

    changed = ingest(con, subset_rows(), cfg, a.skip_nlp)
    clf_res = None
    if not a.skip_nlp:
        clf_res = classify_docs(con, changed, retrain=a.retrain_classifier or bool(changed and a.rebuild))
        if clf_res is None and (RES / "classifier.json").exists():
            clf_res = json.loads((RES / "classifier.json").read_text(encoding="utf-8"))
    pairs = cross_document(con, cfg, changed, full=True)
    stats = evaluate(con, pairs, clf_res, with_extraction=not a.skip_nlp)
    stats["chunking"] = cfg["chunking"]
    stats["build_seconds"] = round(time.time() - t0, 1)
    if not a.db:
        RES.mkdir(parents=True, exist_ok=True)
        (RES / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n=== Phase 2 summary ===")
    print("documents:", stats["documents"])
    print("chunks:", stats["chunks"], "| redactions:", stats["redactions"])
    print("entities:", stats["entities"])
    print("relations:", stats["relations"])
    de = stats["dedup_eval"]
    print(f"duplicates: {stats['duplicate_pairs']} | planted PDF/TXT pairs found {de['true_positives']}/"
          f"{de['planted_pairs']} (precision {de['precision']}), jaccard {de['planted_pair_jaccard']}")
    for p in de["other_pairs"][:8]:
        print(f"   other pair: {p['a']} ~ {p['b']}  {p['kind']}  J={p['jaccard']} "
              f"C={max(p['containment_a_in_b'], p['containment_b_in_a'])}")
    if "extraction_eval_vs_cuad" in stats:
        e = stats["extraction_eval_vs_cuad"]
        print(f"parties vs CUAD: recall {e['party_recall']} precision {e['party_precision']} | "
              f"governing law accuracy {e['governing_law_accuracy']} ({e['governing_law_docs']} docs)")
    if "classifier" in stats:
        c = stats["classifier"]
        print(f"contract type (acc / macro-F1): tfidf+LR {c['tfidf_lr']['accuracy']} / {c['tfidf_lr']['macro_f1']} | "
              f"keyword rule {c['keyword_rule']['accuracy']} / {c['keyword_rule']['macro_f1']} | "
              f"majority {c['majority']['accuracy']} / {c['majority']['macro_f1']}")
    print(f"done in {stats['build_seconds']}s" + ("" if a.db else f" -> {RES / 'stats.json'}"))


if __name__ == "__main__":
    main()
