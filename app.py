"""Contract Investigator - Streamlit app.

  streamlit run app.py

Three tabs:
  Ask        question -> answer with sources, conflicts, missing information and uncertainty
  Compare    the same question through each retriever side by side
  Documents  add a new contract (incremental indexing) and browse the collection
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from docproc.common import connect, load_cfg  # noqa: E402

st.set_page_config(page_title="Contract Investigator", page_icon="📑", layout="centered")
CFG = load_cfg()
MODEL = CFG["generation"]["model"]

EXAMPLES = [
    "Which law governs the Intellectual Property Agreement between Motorola Solutions, Inc and Zebra Technologies Corporation?",
    "Can a party hand over its rights under the Transportation Agreement between Energy XXI Gulf Coast, Inc "
    "and Energy XXI USA, Inc to another company without consent?",
    "Which contracts in the collection involve NETGEAR?",
    "Was Ingram Micro NETGEAR's exclusive distributor, and did that change over time?",
    "Which law applies to the Cisco-ScanSource relationship: New York or California?",
    "Among the contracts governed by Texas law, which contain a cap on liability clause?",
    "What is the maximum amount of liability under the Outsourcing Agreement between Twin Cities Power Holdings, "
    "LLC and Redwater LLC?",
]
KIND_HELP = {"period": "different points in time (e.g. an amendment)",
             "party": "the clauses bind different parties",
             "scope": "same parties, different document or subject",
             "terminology": "different defined terms for the same idea",
             "genuine": "same parties, time and subject - a real conflict"}


@st.cache_resource(show_spinner="Loading models (first question only) ...")
def investigator(model: str):
    from reasoning.pipeline import Investigator
    return Investigator(llm_model=model)


def _ids(xs) -> list[str]:
    out = []
    for x in xs or []:
        d = x.get("doc_id") if isinstance(x, dict) else (x[0] if isinstance(x, (list, tuple)) else x)
        if isinstance(d, str) and d not in out:
            out.append(d)
    return out


ROUTE_WORDS = {"entity": "using the company names in the question",
               "entity_filter": "only among the contracts linked to the names in the question",
               "exact": "looking for the exact words",
               "temporal": "focusing on dates and durations",
               "semantic": "by meaning, not exact words"}


def step_text(t: dict) -> str:
    """One investigation step in plain words."""
    a = str(t.get("action", "")).lower()
    docs = _ids(t.get("docs"))
    found = f" → found {', '.join(docs[:4])}" + (f" and {len(docs) - 4} more" if len(docs) > 4 else "") if docs else ""
    if a == "retrieve":
        return f"Searched all contracts {ROUTE_WORDS.get(t.get('route'), '')}{found}"
    if "hyde" in a:
        return "Wrote an example of what the clause could look like, and searched for similar text"
    if "target contract" in a:
        n = len(t["chunks"]) if isinstance(t.get("chunks"), list) else 0
        return f"Searched again inside {', '.join(docs) or 'the named contract'}" + (f" → {n} passages" if n else "")
    return (a[:1].upper() + a[1:]) + found


def use_example():
    if st.session_state.get("example"):
        st.session_state["q"] = st.session_state["example"]
        st.session_state["example"] = None      # the dropdown only fills the box, then resets


st.title("📑 Contract Investigator")
st.caption("Ask questions about the contract collection. Every statement is linked to its source, "
           "and the system says when it cannot find an answer. Runs locally; not legal advice.")

tab_ask, tab_cmp, tab_docs = st.tabs(["Ask", "Compare retrieval", "Documents"])

# ------------------------------------------------------------------ ask
with tab_ask:
    st.selectbox("Example questions", EXAMPLES, index=None, key="example", on_change=use_example,
                 placeholder="Pick an example, or type your own question below")
    q = st.text_area("Your question", key="q", height=90)
    with st.expander("Options (for experiments)"):
        multistep = st.checkbox("Multi-step investigation", True)
        conflicts = st.checkbox("Conflict detection", True)
        verify = st.checkbox("Verification and abstention", True)

    if st.button("Ask", type="primary", disabled=not (q or "").strip()):
        inv = investigator(MODEL)
        if not inv.llm_ok:
            st.warning(f"Ollama model {MODEL} is not available. Start Ollama and run `ollama pull {MODEL}`.")
        with st.spinner("Searching, checking and answering (about 20 s) ..."):
            st.session_state["last"] = inv.ask(q.strip(), verify=verify, conflicts=conflicts, multistep=multistep)

    r = st.session_state.get("last")
    if r:
        v = r["verification"]
        st.divider()
        outcome = r.get("outcome", "not_found" if r["abstained"] else "answer")
        if outcome == "answer" and "differ but do not contradict" in r["answer"]:
            short, _, note = r["answer"].partition("The sources differ but do not contradict each other:")
            note = note.strip().replace("effective ? vs", "effective date not found vs").replace("vs ?)", "vs date not found)")
            short = re.sub(r"\[\s*\**\s*\]", "[redacted in the filing]", short.strip())   # [], [*], [*****]
            if " amends " in note:
                # an amendment: the answer changed over time, and the later terms apply from their date
                st.info("**This changed over time.** " + short + "\n\n**Which version applies:**\n" + note)
            else:
                # separate contracts with different terms: each value is valid for its own contract
                st.info("**The answer depends on the contract.** The documents differ, but each is valid for its own "
                        "contract:\n" + note + f"\n\n*The model's short answer ({short}) covers only one of them.*")
        elif outcome == "not_found" and any("NOT FOUND" in c["claim"].upper() for c in (v.get("claims") or [])):
            st.warning("**Not found:** the model did not find the answer in the passages it read. "
                       "Open 'Sources' to see what it read.")
        elif outcome == "not_found" and "claims are supported" in (v.get("reason") or ""):
            # the model did answer, but its sentences could not be confirmed against the cited text
            st.warning(f"**Answer withheld:** the cited text does not confirm it ({v['reason']}). "
                       "Open 'How the answer was checked' to see the withheld sentence.")
        else:
            {"answer": st.success, "conflict": st.error, "not_found": st.warning}[outcome](r["answer"])
        sup = "-" if v.get("support_rate") is None else f"{v['support_rate']:.0%}"
        st.caption(f"Claims supported by sources: {sup} · time {r['timing']['total_s']} s · model {r['generator'].split(' (')[0]}")

        claims = v.get("claims") or []
        facts = [c for c in claims if c["status"] == "supported"]
        infer = [c for c in claims if c["status"] == "unsupported" and "NOT FOUND" not in c["claim"].upper()]
        contra = [c for c in claims if c["status"] == "contradicted"]

        st.markdown("**1 · Supported facts**")
        if facts:
            st.markdown("\n".join(f"- {c['claim']} *({', '.join(c['cited'])})*" for c in facts))
        else:
            st.write("Decided directly from the evidence below." if r["generator"].startswith(("per-document", "fine-tuned"))
                     else "No statement could be confirmed from the sources.")

        st.markdown("**2 · Conflicts and explained differences**")
        st.caption("⚠️ genuine conflict = the documents really disagree · ℹ️ explained difference = they differ for a "
                   "reason (another contract, another date, other parties) and both can be true")
        g, e = r["genuine_conflicts"], r["explained_differences"]
        if not (g or e or contra):
            st.write("None found.")
        for c in contra:
            st.error(f"Contradicted by its source: {c['claim']}")
        for c in g + e:
            icon = "⚠️ genuine conflict" if c in g else f"ℹ️ {c['kind']}: {KIND_HELP.get(c['kind'], '')}"
            with st.expander(f"{icon} · {c['a']['doc_id']} vs {c['b']['doc_id']}"):
                st.write(c["explanation"])
                st.markdown(f"**{c['a']['doc_id']}, p. {c['a']['page']}:** {c['a']['text']}")
                st.markdown(f"**{c['b']['doc_id']}, p. {c['b']['page']}:** {c['b']['text']}")
                if c.get("precedence"):
                    st.caption("Precedence clause: " + c["precedence"])

        st.markdown("**3 · Inferences (not confirmed by the sources)**")
        st.markdown("\n".join(f"- {c['claim']}" for c in infer) if infer else "None.")

        st.markdown("**4 · Missing information**")
        missing = [v.get("reason") or "no answer could be supported"] if r["abstained"] else []
        missing += [f"{c['aspect']} not found in {c['doc_id']}" for c in r.get("coverage", []) if not c.get("present")]
        if "[*" in " ".join(s_["text"] for s_ in r["sources"]):
            missing.append("part of the evidence is redacted in the public filing ([*****])")
        st.markdown("\n".join(f"- {m}" for m in missing) if missing else "Nothing reported missing.")

        st.markdown("**5 · Uncertainty**")
        conf = "-" if v.get("confidence") is None else f"{v['confidence']:.2f}"
        best = max((s_["score"] for s_ in r["sources"]), default=None)
        st.write(f"Confidence {conf} · claims supported {sup} · best evidence score "
                 f"{'-' if best is None else f'{best:.2f}'} (above 0 = relevant)")

        with st.expander(f"Sources ({len(r['sources'])})"):
            for s in r["sources"]:
                st.markdown(f"**[{s['id']}] {s['doc_id']}, page {s['page']}** · {s['section'][:70]}")
                st.caption(s["text"][:800])
        with st.expander("How the answer was checked"):
            if claims:
                st.markdown("**Each sentence of the answer, checked against the contract text**")
                for c in claims:
                    ok = c["status"] == "supported"
                    st.markdown(f"- {'✅' if ok else '❌'} *\"{c['claim']}\"* — "
                                + ("confirmed by " if ok else "not confirmed by ") + ", ".join(c["cited"])
                                + f"  \n  <small>meaning match {c['entail']:.0%} (needs 50 %) · "
                                  f"same words {c['overlap']:.0%} (needs 70 %)</small>", unsafe_allow_html=True)
            st.markdown("**How the system searched**")
            st.markdown("\n".join(f"{i}. {step_text(t)}" for i, t in enumerate(r["trace"], 1)))
            if st.checkbox("Show the raw step data", key="raw_trace"):
                for t in r["trace"]:
                    st.json(t, expanded=False)

# ------------------------------------------------------------------ compare retrieval
MODES = [("BM25", "bm25", False), ("Dense", "dense", False), ("Graph", "graph", False), ("Router + re-rank", "auto", True)]
ROUTE_PLAIN = {"entity_filter": "The question names a company, law or document and asks about a set of contracts, "
                                 "so the system searches only inside the contracts linked to it in the graph.",
               "entity": "The question names a company, so contracts linked to it in the graph count extra.",
               "exact": "The question quotes words or a section number, so exact keyword matches count extra.",
               "temporal": "The question is about dates or durations, so keyword matches on dates count extra.",
               "semantic": "The question has no names, so meaning-based search counts extra."}


def short_title(t: str) -> str:
    """Readable contract name from a filing title like 'NETGEAR,INC_04_21_2003-EX-10.16-AMENDMENT TO ...'."""
    t = re.sub(r"\.(pdf|txt|htm|html)$", "", t or "", flags=re.I)
    m = re.search(r"-EX-[\w.]+-(.+)$", t)
    return (m.group(1) if m else t).replace("_", " ")[:70]


with tab_cmp:
    st.write("Run one question through each search method and see which contracts each one finds. "
             "**Router + re-rank** is the method the system really uses.")
    rq = st.text_input("Question", value=EXAMPLES[5], key="rq")
    if st.button("Compare", disabled=not rq.strip()):
        ret = investigator(MODEL).retriever
        results = {label: ret.search(rq.strip(), k=5, mode=mode, rerank=rerank) for label, mode, rerank in MODES}
        plan = results["Router + re-rank"]["plan"]
        st.info(f"**Route chosen: {plan['route']}.** " + ROUTE_PLAIN.get(plan["route"], plan["reason"]))

        # simple view: which contracts the system uses, and a tick for every method that found each contract
        con = connect()
        def name(d):
            m = con.execute("SELECT title, governing_law FROM documents WHERE doc_id=?", (d,)).fetchone()
            return (short_title(m["title"]) if m else ""), ((m["governing_law"] or "") if m else "")
        chosen = list(dict.fromkeys(h["doc_id"] for h in results["Router + re-rank"]["hits"]))
        st.success("**The system uses these contracts:** " +
                   ", ".join(f"{d} ({name(d)[0]})" if name(d)[0] else d for d in chosen) if chosen else "The system found no contract.")
        found = {label: set(h["doc_id"] for h in res["hits"]) for label, res in results.items()}
        for label, _, _ in MODES[:3]:
            same = len(found[label] & set(chosen))
            st.markdown(f"- **{label}** found {len(found[label])} contract(s); **{same} of them** are among the system's choice")
        rows = []
        for d in list(dict.fromkeys(chosen + [h["doc_id"] for res in results.values() for h in res["hits"]])):
            n, law = name(d)
            rows.append({"Contract": d, "Name": n, "Law": law,
                         **{label: ("✓" if d in found[label] else "") for label, _, _ in MODES}})
        st.markdown("**Who found what** (✓ = this method found the contract)")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("The more methods agree on a contract, the more likely it is relevant. "
                   "Contracts found only by BM25 usually just share words with the question.")

        with st.expander("Show the passages each method found"):
            for label, res in results.items():
                st.markdown(f"**{label}**")
                for i, h in enumerate(res["hits"], 1):
                    st.caption(f"#{i} {h['doc_id']}, page {h['page']}: {h['text'][:300]}")

# ------------------------------------------------------------------ documents
with tab_docs:
    st.subheader("Add a contract")
    st.caption("PDF, TXT, HTML or DOCX. It is checked for duplicates and added to the search indexes. "
               "Do not upload confidential or personal documents.")
    up = st.file_uploader("Contract file", type=["pdf", "txt", "html", "htm", "docx"], label_visibility="collapsed")
    if up and st.button("Add to the collection", type="primary"):
        dest = ROOT / "data/uploads" / up.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(up.getvalue())
        with st.spinner("Reading, checking for duplicates and indexing (20-60 s) ..."):
            t0 = time.time()
            p1 = subprocess.run([sys.executable, "docproc/build_corpus.py", "--add", str(dest)], cwd=ROOT,
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
            p2 = subprocess.run([sys.executable, "retrieval/build_index.py"], cwd=ROOT,
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = (p1.stdout + p1.stderr)[-2500:] + "\n" + (p2.stdout + p2.stderr)[-1000:]
        if p1.returncode == 0 and p2.returncode == 0:
            added = re.search(r"added (\S+?):", log)
            canon = re.search(r"canonical:\s*(\S+)\s+(\w+)", log)
            new_id = added.group(1) if added else None
            # "canonical: <id> unique" (or pointing to itself) means the document is NOT a duplicate
            if canon and canon.group(2) != "unique" and canon.group(1) != new_id:
                st.warning(f"Duplicate of **{canon.group(1)}** ({canon.group(2).replace('_', ' ')}): "
                           f"stored, but not searched twice.")
            else:
                st.success(f"Added as **{added.group(1) if added else up.name}** in {time.time() - t0:.0f} s. "
                           f"You can now ask about it.")
            investigator.clear()
        else:
            st.error("Something went wrong - see the details below.")
        with st.expander("Processing details"):
            st.code(log)

    st.divider()
    st.subheader("Collection")
    con = connect()
    docs = pd.read_sql("""SELECT doc_id, title, predicted_type AS type, governing_law, effective_date
                          FROM documents ORDER BY doc_id""", con)
    st.caption(f"{len(docs)} documents · {con.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]:,} passages")
    find = st.text_input("Search by id, title, type or law", placeholder="e.g. NETGEAR, Delaware, Franchise")
    view = docs
    if find.strip():
        m = docs.astype(str).apply(lambda col: col.str.contains(find.strip(), case=False, regex=False)).any(axis=1)
        view = docs[m]
    st.dataframe(view, width="stretch", hide_index=True, height=280)

    pick = st.selectbox("Open a document", view["doc_id"].tolist(), index=None, placeholder="Choose a document")
    if pick:
        row = con.execute("SELECT parties, text FROM documents WHERE doc_id=?", (pick,)).fetchone()
        st.write("**Parties:**", ", ".join(p["name"] + (f" ({p['role']})" if p["role"] else "")
                                           for p in json.loads(row["parties"] or "[]")) or "-")
        rels = pd.read_sql("SELECT head, rel, tail FROM relations WHERE doc_id=? OR head=? OR tail=?",
                           con, params=(pick, pick, pick))
        if len(rels):
            with st.expander(f"Relations ({len(rels)})"):
                st.dataframe(rels, width="stretch", hide_index=True)
        dups = pd.read_sql("SELECT * FROM duplicates WHERE a=? OR b=?", con, params=(pick, pick))
        if len(dups):
            with st.expander(f"Duplicates and overlapping documents ({len(dups)})"):
                st.dataframe(dups, width="stretch", hide_index=True)
        with st.expander("Text (first 5,000 characters)"):
            st.text(row["text"][:5000])
