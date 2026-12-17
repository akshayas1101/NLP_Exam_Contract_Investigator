"""End-to-end investigation: question -> multi-step retrieval -> conflicts -> cited answer -> verification.

  python reasoning/pipeline.py "Was Ingram Micro NETGEAR's exclusive distributor, and did that change?"
  python reasoning/pipeline.py "..." --llm qwen2.5:1.5b --json

Output sections (requirement E: conflicts are reported separately from the answer):
  answer | evidence (cited sources) | genuine conflicts | explained differences (period / party / scope /
  terminology) | verification (claim by claim) | investigation steps (trace)
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docproc.common import load_cfg, utf8_stdout  # noqa: E402
from reasoning import llm  # noqa: E402
from reasoning.contradictions import find_conflicts, structural_differences  # noqa: E402
from reasoning.multistep import investigate  # noqa: E402
from reasoning.nli import NLI, sentences  # noqa: E402
from reasoning.verify import check  # noqa: E402
from retrieval.search import Retriever  # noqa: E402

SYSTEM = ("You are a contract analyst. Use ONLY the numbered sources, never outside knowledge.\n"
          "Give the direct answer in the first sentence, then at most 3 short sentences of support, each ending "
          "with its source like [S2]. Do not describe sources that are irrelevant. Do not repeat yourself. Copy "
          "names, dates, amounts and jurisdictions exactly; [*****] means redacted text - say it is redacted. "
          "If no source answers the question, reply exactly: NOT FOUND.")

YESNO = re.compile(r"^\s*(does|do|is|are|can|could|may|must|shall|will|was|were|has|have|did)\b|"
                   r"\bis (?:this|it) true\b|,\s*(?:does|do|is|are|can|may|must)\b[^?]*\?\s*$", re.I)
CLAIM_Q = re.compile(r"is (?:this|it) true\W+[\"“](.+?)[\"”]", re.I)


def answer_instruction(query: str) -> str:
    """The 3B model follows one concrete instruction better than general rules."""
    if YESNO.search(query):
        return ("This is a yes/no question. Start with 'Yes' or 'No', then quote or paraphrase the clause that "
                "decides it. Answer 'Yes' if any source contains such a clause.")
    if re.search(r"^\s*when\b", query, re.I):
        return "Start with the date (or say that there is no fixed date and what the end depends on)."
    if re.search(r"\b(law|governed|jurisdiction)\b", query, re.I):
        return "Start with the name of the governing law (state or country)."
    if re.search(r"^\s*who\b", query, re.I):
        return "Start with the names of the parties."
    return "Start with the answer itself, not with Yes or No."


def build_prompt(query: str, sources: list[dict], conflicts: list[dict], coverage: list[dict], dates: dict,
                 max_chars: int) -> str:
    parts, used = [], 0
    for i, s in enumerate(sources, 1):
        head = f"[S{i}] document {s['doc_id']}" + (f" (dated {dates[s['doc_id']]})" if dates.get(s["doc_id"]) else "") \
               + f", page {s['page']}" + (f", section '{s['section'][:60]}'" if s["section"] else "")
        body = s["text"][: max(400, (max_chars - used) // max(1, len(sources) - i + 1))]
        used += len(body)
        parts.append(f"{head}\n{body}")
    extra = ""
    if coverage:
        num = {s["chunk_id"]: i for i, s in enumerate(sources, 1)}
        present = [f"{c['aspect']} of {c['doc_id']} -> [S{num[c['chunk_id']]}]" for c in coverage
                   if c["present"] and c["chunk_id"] in num]
        if present:
            extra += "\nClause found per document: " + "; ".join(present) + ".\n"
    if conflicts:
        extra += "\nDifferences detected between sources (explain them, do not merge them):\n" + "\n".join(
            f"- {c['a']['doc_id']} vs {c['b']['doc_id']}: {c['kind']} ({c['explanation']})" for c in conflicts)
    many = len({c["doc_id"] for c in coverage}) > 2
    return (f"Question: {query}\n\nSources:\n" + "\n\n".join(parts) + "\n" + extra +
            ("\nThe question is about several contracts: answer with the ids of the matching documents.\n" if many else "") +
            ("\nIf the differences above matter, say which document applies when or to whom.\n" if conflicts else "") +
            "\n" + answer_instruction(query) + "\nAnswer:")


def cited_docs(text: str, sources: list[dict]) -> set[str]:
    """Documents an answer cites through its [S#] markers."""
    ids = {int(x) for x in re.findall(r"\[S(\d+)", text)}
    return {sources[i - 1]["doc_id"] for i in ids if 0 < i <= len(sources)}


def extractive(query: str, sources: list[dict], retriever) -> str:
    sents = [(s, i) for i, src in enumerate(sources[:5], 1) for s in sentences(src["text"])]
    if not sents:
        return "NOT FOUND"
    sc = retriever.reranker.predict([(query, s) for s, _ in sents], show_progress_bar=False)
    best = sorted(zip(sents, sc), key=lambda x: -x[1])[:2]
    return " ".join(f"{s} [S{i}]" for (s, i), _ in best)


def list_from_coverage(inv: dict, sources: list[dict]) -> str | None:
    """For 'Among X, which contain Y?' the per-document search already decided, per contract, whether the
    clause is there (cross-encoder score > 0 = relevant). The answer lists those contracts with their clause
    as citation - traceable, and not dependent on a small model comparing ten documents at once."""
    cov = inv.get("coverage") or []
    if not cov:
        return None
    best: dict[str, dict] = {}
    for c in cov:
        if c["doc_id"] not in best or c["score"] > best[c["doc_id"]]["score"]:
            best[c["doc_id"]] = c
    hits = sorted((c for c in best.values() if c["score"] > 0), key=lambda c: -c["score"])
    if not hits:
        return f"NOT FOUND: none of the {len(best)} candidate contracts contains such a clause."
    num = {s["chunk_id"]: i for i, s in enumerate(sources, 1)}
    parts = [c["doc_id"] + (f" [S{num[c['chunk_id']]}]" if c["chunk_id"] in num else f" (page {c['page']})")
             for c in hits]
    return (f"{len(hits)} of the {len(best)} candidate contracts contain it: " + ", ".join(parts) + ".")


class Investigator:
    def __init__(self, llm_model: str | None = None, nli_path: str | None = None, **retriever_kw):
        self.cfg = load_cfg()
        self.retriever = Retriever(**retriever_kw)
        self.nli = NLI(nli_path)
        self.llm_model = llm_model or self.cfg["generation"]["model"]
        self.llm_ok = llm.available(self.llm_model)
        self._hyde_cache: dict[str, str] = {}

    def hyde(self, topic: str) -> str | None:
        """One sentence as it would typically appear in a contract (hypothetical document for retrieval)."""
        if topic in self._hyde_cache:
            return self._hyde_cache[topic]
        try:
            g = llm.generate(f"Write one typical sentence of a commercial contract clause about: {topic}\n"
                             f"Write only the clause sentence, no names.", self.llm_model, 1024, max_tokens=80)
            text = g["text"].strip().strip('"')
        except llm.LLMUnavailable:
            text = None
        self._hyde_cache[topic] = text
        return text

    def claim_check(self, claim: str, sources: list[dict]) -> str | None:
        """'Is this true: "<statement>"' - exactly the task the contract NLI model was fine-tuned on."""
        if not sources:
            return None
        p = self.nli.predict([(s["text"][:1500], claim) for s in sources[:6]])
        ie, ic = int(p[:, 0].argmax()), int(p[:, 1].argmax())
        if p[ic, 1] >= 0.5 and p[ic, 1] >= p[ie, 0]:
            return f"No - the contract contradicts this statement [S{ic + 1}] (NLI contradiction {p[ic, 1]:.2f})."
        if p[ie, 0] >= 0.5:
            return f"Yes - the contract supports this statement [S{ie + 1}] (NLI entailment {p[ie, 0]:.2f})."
        return "NOT FOUND: the contract neither states nor contradicts this."

    def ask(self, query: str, verify: bool = True, conflicts: bool = True, multistep: bool = True) -> dict:
        t0 = time.time()
        timing = {}
        if multistep:
            inv = investigate(self.retriever, query, hyde=self.hyde if self.llm_ok else None)
        else:
            r = self.retriever.search(query, k=8)
            inv = {"hits": r["hits"], "trace": [{"step": 1, "action": "retrieve", "route": r["plan"]["route"],
                                                 "reason": r["plan"]["reason"]}], "coverage": [], "dates": {},
                   "best_score": max((h["score"] for h in r["hits"]), default=None)}
        timing["retrieval_s"] = round(time.time() - t0, 2)
        # drop clearly irrelevant chunks (cross-encoder score far below zero) - but never the documents the
        # question names; fewer sources keep a small model focused (more for questions over many contracts)
        named = set(inv.get("named_docs") or [])
        n_cov_docs = len({c["doc_id"] for c in inv.get("coverage", [])})
        limit = 10 if n_cov_docs > 3 else 6
        sources = [h for h in inv["hits"] if h["score"] > -4 or h["doc_id"] in named][:limit] or inv["hits"][:3]
        if inv.get("is_list"):
            have = {h["chunk_id"] for h in sources}
            pos = {c["chunk_id"] for c in inv.get("coverage", []) if c["score"] > 0}
            sources += [h for h in inv["hits"] if h["chunk_id"] in pos and h["chunk_id"] not in have][:15]
        t1 = time.time()
        found = []
        if conflicts:
            found = structural_differences(sources, self.retriever) + find_conflicts(query, sources, self.nli, self.retriever)
            seen, uniq = set(), []
            for c in found:
                key = (c["kind"], *sorted((c["a"]["doc_id"], c["b"]["doc_id"])))
                if key not in seen:
                    seen.add(key); uniq.append(c)
            found = uniq
        timing["conflicts_s"] = round(time.time() - t1, 2)

        t2 = time.time()
        gen = None
        list_answer = list_from_coverage(inv, sources) if inv.get("is_list") else None
        cm = CLAIM_Q.search(query)
        if list_answer is None and cm:
            list_answer = self.claim_check(cm.group(1), sources)     # decided by the fine-tuned NLI model
        if list_answer is not None:
            answer = list_answer          # set questions: answer assembled from the per-document checks
        elif self.llm_ok:
            prompt = build_prompt(query, sources, found, inv.get("coverage", []), inv.get("dates", {}),
                                  max_chars=self.cfg["generation"]["max_context_tokens"] * 3)
            try:
                gen = llm.generate(prompt, self.llm_model, self.cfg["generation"]["max_context_tokens"], system=SYSTEM)
                answer = gen["text"]
            except llm.LLMUnavailable:
                self.llm_ok = False
        if list_answer is None and not self.llm_ok:
            answer = extractive(query, sources, self.retriever)
        timing["generation_s"] = round(time.time() - t2, 2)

        t3 = time.time()
        if list_answer is not None:
            # each listed contract was checked on its own (per-document search + cross-encoder); the
            # citation points to the clause found, so there is no free-text claim to verify
            ver = {"abstain": list_answer.startswith("NOT FOUND"), "reason": list_answer
                   if list_answer.startswith("NOT FOUND") else "", "claims": [], "support_rate": None,
                   "confidence": None}
        elif verify:
            # when the question names its contract(s), the evidence exists - do not abstain on a low retrieval score
            known = bool(inv.get("named_docs") or inv.get("targets"))
            ver = check(answer, sources, self.nli, None if known else inv.get("best_score"),
                        self.cfg.get("verification", {}).get("min_evidence_score", -2.0), skip_score=known)
        else:
            ver = {"abstain": False, "reason": "verification off", "claims": [], "support_rate": None, "confidence": None}
        timing["verification_s"] = round(time.time() - t3, 2)
        final = ("Not found in the collection: " + ver["reason"]) if ver["abstain"] else answer
        if not ver["abstain"] and ver.get("claims"):
            # mark sentences the verifier could not support, instead of silently presenting them
            for c in ver["claims"]:
                if c["status"] != "supported" and c["claim"][:40] in final:
                    i = final.find(c["claim"][:40])
                    end = final.find(".", i + len(c["claim"]) - 5)
                    end = len(final) if end < 0 else end + 1
                    final = final[:end] + f" [{c['status'].upper()} by the cited text]" + final[end:]
        # Final outcome, decided in code rather than left to the LLM (added after the final test run; see report):
        #   not_found  nothing in the evidence supports an answer
        #   conflict   the cited documents genuinely disagree -> say so and do not pick a side
        #   answer     answer with its sources; documented differences (scope / period, from the document graph)
        #              that involve a cited document are listed so the reader sees every applicable value
        outcome = "not_found" if ver["abstain"] else "answer"
        if gen is not None and not ver["abstain"] and found:
            cited = cited_docs(answer, sources) or {sources[0]["doc_id"]}
            rel = [c for c in found if cited & {c["a"]["doc_id"], c["b"]["doc_id"]}]
            hard = [c for c in rel if c["kind"] == "genuine" and (c.get("p_contradiction") or 0) >= 0.8]
            soft = [c for c in rel if c["kind"] in ("scope", "period")
                    and str(c.get("signal", "")).startswith(("graph", "metadata"))]
            if hard:
                outcome = "conflict"
                final = ("CONFLICT: the sources disagree, so the system does not choose one answer.\n" +
                         "\n".join(f"- {c['a']['doc_id']} p. {c['a']['page']}: \"{c['a']['text'][:160]}\"\n"
                                   f"  vs {c['b']['doc_id']} p. {c['b']['page']}: \"{c['b']['text'][:160]}\"\n"
                                   f"  reason: {c['explanation']}" for c in hard[:3]) +
                         f"\n\nModel's reading of the evidence (not confirmed): {final}")
            elif soft:
                final += ("\n\nThe sources differ but do not contradict each other:\n" +
                          "\n".join(f"- {c['explanation']}" for c in soft[:3]))
        return {
            "question": query, "answer": final, "raw_answer": answer, "abstained": ver["abstain"], "outcome": outcome,
            "generator": ("fine-tuned NLI claim check" if cm else "per-document checks (list question)")
                         if list_answer is not None else
                         (self.llm_model if self.llm_ok else "extractive fallback (Ollama not available)"),
            "sources": [{"id": f"S{i}", **{k: s[k] for k in ("doc_id", "chunk_id", "page", "section", "score", "text")}}
                        for i, s in enumerate(sources, 1)],
            "genuine_conflicts": [c for c in found if c["kind"] == "genuine"],
            "explained_differences": [c for c in found if c["kind"] != "genuine"],
            "verification": ver, "trace": inv["trace"], "coverage": inv.get("coverage", []),
            "timing": {**timing, "total_s": round(time.time() - t0, 2)},
            "llm_tokens": {k: gen[k] for k in ("prompt_tokens", "output_tokens")} if gen else None,
        }


def show(r: dict) -> None:
    print(f"\nQ: {r['question']}\n\n== Answer ({r['generator']}) ==\n{r['answer']}")
    v = r["verification"]
    print(f"\n== Verification == support {v['support_rate']} | confidence {v['confidence']} | "
          f"{'ABSTAINED: ' + v['reason'] if r['abstained'] else 'ok'}")
    for c in v["claims"]:
        print(f"  [{c['status']}] {c['claim'][:110]} (entail {c['entail']}, overlap {c['overlap']}, {c['cited']})")
    print("\n== Genuine conflicts ==" + ("" if r["genuine_conflicts"] else "\n  none found"))
    for c in r["genuine_conflicts"]:
        print(f"  {c['a']['doc_id']} p.{c['a']['page']} vs {c['b']['doc_id']} p.{c['b']['page']}: {c['explanation']}"
              f"\n    A: {c['a']['text'][:160]}\n    B: {c['b']['text'][:160]}")
    print("\n== Explained differences (not real conflicts) ==" + ("" if r["explained_differences"] else "\n  none found"))
    for c in r["explained_differences"]:
        print(f"  [{c['kind']}] {c['a']['doc_id']} vs {c['b']['doc_id']}: {c['explanation']} ({c['signal']})"
              + (f"\n    precedence: {c['precedence'][:160]}" if c.get("precedence") else ""))
    print("\n== Sources ==")
    for s in r["sources"]:
        print(f"  {s['id']} {s['doc_id']} p.{s['page']} {s['section'][:50]} (score {s['score']})")
    print("\n== Investigation steps ==")
    for t in r["trace"]:
        print("  " + json.dumps(t)[:300])
    print(f"\ntiming: {r['timing']}")


if __name__ == "__main__":
    import argparse
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--llm")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    inv = Investigator(llm_model=a.llm)
    if not inv.llm_ok:
        print(f"!! Ollama model {inv.llm_model} not available - using the extractive fallback")
    res = inv.ask(a.question)
    print(json.dumps(res, indent=1)[:20000]) if a.json else show(res)
