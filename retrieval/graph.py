"""Entity-graph retrieval (third retriever).

Graph (networkx, built from the Phase 2 tables):
  doc --PARTY--> org,  doc --GOVERNED_BY--> jurisdiction,  doc --TYPE--> contract type,
  doc --AMENDS / OVERLAPS_WITH / CONTAINS / SAME_CONTRACT_AS--> doc,  org --GRANTS/PAYS/...--> org
Query side: parties, jurisdictions and document ids mentioned in the question are matched against the
graph vocabulary. Candidate documents = documents linked to every matched party (plus one hop over
doc-doc edges, so an amendment comes with its agreement), filtered by the matched jurisdiction.
Inside the candidates, chunks are ranked by BM25, best chunk per document first, so every linked
document is represented (important for multi-document questions).
"""
from __future__ import annotations

import json
import re
from collections import Counter

import networkx as nx

from .text import STOP, norm_text, strip_accents

DOC_LINKS = {"AMENDS", "OVERLAPS_WITH", "CONTAINS"}   # SAME_CONTRACT_AS = duplicates, not followed
LAW_ADJ = {"english": "England", "british": "England", "german": "Germany", "french": "France", "swiss": "Switzerland",
           "dutch": "Netherlands", "chinese": "China", "japanese": "Japan", "israeli": "Israel", "canadian": "Canada",
           "us": "United States", "u s": "United States", "american": "United States", "federal": "United States"}
COMMON = STOP | set("""agreement contract contracts party parties company corporation inc international global group
holdings systems technologies technology services solutions products medical media energy capital partners american
national first general united new pharmaceuticals bank financial data software network networks digital""".split())


class EntityGraph:
    def __init__(self, con):
        self.g = nx.MultiDiGraph()
        self.docs: dict[str, dict] = {}
        self.org_docs: dict[str, set[str]] = {}
        self.law_docs: dict[str, set[str]] = {}
        for r in con.execute("""SELECT doc_id, title, parties, governing_law, predicted_type, contract_type, canonical_id
                                FROM documents"""):
            if r["canonical_id"] and r["canonical_id"] != r["doc_id"]:
                continue                       # duplicates are represented by their canonical document
            d = dict(r)
            # party names with digits are addresses ('california 92121 usa'), not parties
            d["party_norms"] = [p["norm"] for p in json.loads(r["parties"] or "[]")
                                if p["norm"] and not re.search(r"\d", p["norm"])]
            self.docs[r["doc_id"]] = d
            self.g.add_node(f"doc:{r['doc_id']}", kind="doc")
            for n in d["party_norms"]:
                self.g.add_edge(f"doc:{r['doc_id']}", f"org:{n}", rel="PARTY")
                self.org_docs.setdefault(n, set()).add(r["doc_id"])
            if r["governing_law"]:
                self.g.add_edge(f"doc:{r['doc_id']}", f"law:{r['governing_law']}", rel="GOVERNED_BY")
                self.law_docs.setdefault(r["governing_law"], set()).add(r["doc_id"])
            t = r["predicted_type"] or r["contract_type"]
            if t:
                self.g.add_edge(f"doc:{r['doc_id']}", f"type:{t}", rel="TYPE")
        for r in con.execute("SELECT head, head_type, rel, tail, tail_type FROM relations "
                             "WHERE head_type IN ('DOC','ORG') AND tail_type IN ('DOC','ORG')"):
            pre = {"DOC": "doc:", "ORG": "org:"}
            if r["rel"] == "PARTY":
                continue
            self.g.add_edge(pre[r["head_type"]] + r["head"], pre[r["tail_type"]] + r["tail"], rel=r["rel"])
        # distinctive first words of party names ('netgear', 'azul', 'cisco') also count as a match
        first = Counter(n.split()[0] for n in self.org_docs if n)
        self.alias: dict[str, set[str]] = {}
        for n in self.org_docs:
            toks = n.split()
            if not toks:
                continue
            self.alias.setdefault(n, set()).add(n)
            if len(toks) > 1 and len(toks[0]) >= 4 and toks[0] not in COMMON and first[toks[0]] <= 3:
                self.alias.setdefault(toks[0], set()).add(n)

    # ------------------------------------------------------------ query matching
    def match(self, query: str) -> dict:
        q = " " + norm_text(query) + " "
        raw = strip_accents(query)
        orgs = set()
        for alias, norms in self.alias.items():
            if len(alias) >= 3 and f" {alias} " in q and self._capitalised(alias, raw):
                orgs |= norms
        # drop an org whose name is part of a longer matched one ('micro' vs 'ingram micro')
        orgs = {o for o in orgs if not any(o != p and f" {o} " in f" {p} " for p in orgs)}
        laws = {j for j in self.law_docs if f" {norm_text(j)} " in q}
        orgs -= {norm_text(j) for j in self.law_docs}      # 'California' is a jurisdiction, not a party
        for adj, j in LAW_ADJ.items():
            if re.search(rf" {adj} law", q) and j in self.law_docs:
                laws.add(j)
        doc_ids = {d for d in re.findall(r"\b(?:cuad-\d{3}|nli-\d+|upload-[a-z0-9-]+)\b", query.lower())
                   if d in self.docs}
        return {"orgs": sorted(orgs), "laws": sorted(laws), "doc_ids": sorted(doc_ids)}

    @staticmethod
    def _capitalised(alias: str, raw: str) -> bool:
        """Party names are proper nouns: 'NETGEAR', 'Ingram Micro' match, 'over time' does not."""
        pat = r"\b" + r"\W+".join(map(re.escape, alias.split())) + r"\b"
        return any(m.group(0)[0].isupper() or m.group(0)[0].isdigit() for m in re.finditer(pat, raw, re.I))

    def neighbours(self, doc_id: str) -> set[str]:
        n = f"doc:{doc_id}"
        out = set()
        if n in self.g:
            for _, v, d in self.g.out_edges(n, data=True):
                if d["rel"] in DOC_LINKS and v.startswith("doc:") and v[4:] in self.docs:
                    out.add(v[4:])
            for u, _, d in self.g.in_edges(n, data=True):
                if d["rel"] in DOC_LINKS and u.startswith("doc:") and u[4:] in self.docs:
                    out.add(u[4:])
        return out

    def candidates(self, m: dict) -> set[str] | None:
        """Documents that satisfy the matched entities; None if the query names no entity."""
        if not (m["orgs"] or m["laws"] or m["doc_ids"]):
            return None
        cand: set[str] | None = None
        self._any_party = set()
        if m["orgs"]:
            # documents involving ALL named parties; if none, any of them
            # documents involving the most named parties (all of them if possible)
            sets = [self.org_docs.get(o, set()) for o in m["orgs"]]
            count: dict[str, int] = {}
            for st in sets:
                for d in st:
                    count[d] = count.get(d, 0) + 1
            top = max(count.values(), default=0)
            cand = {d for d, c in count.items() if c == top}
            self._any_party = set(count)
            cand |= {n for d in list(cand) for n in self.neighbours(d)}
        if m["doc_ids"]:
            ids = set(m["doc_ids"]) | {n for d in m["doc_ids"] for n in self.neighbours(d)}
            cand = ids if cand is None else (cand | ids)
        if m["laws"]:
            lawdocs = set.union(*(self.law_docs[j] for j in m["laws"]))
            if cand is None:
                cand = lawdocs
            else:
                # keep the parties' documents under a named law, plus any document of ONE of the named parties
                # under a named law (Cisco's own licence under California law belongs to the Cisco-ScanSource question)
                extra = (getattr(self, "_any_party", set()) & lawdocs) if m["orgs"] else set()
                cand = (cand & lawdocs or cand) | extra
        return cand or set()

    def describe(self, doc_id: str) -> dict:
        d = self.docs.get(doc_id, {})
        return {"title": d.get("title"), "type": d.get("predicted_type") or d.get("contract_type"),
                "governing_law": d.get("governing_law"), "parties": d.get("party_norms"),
                "linked": sorted(self.neighbours(doc_id))}
