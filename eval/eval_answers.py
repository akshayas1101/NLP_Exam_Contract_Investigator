"""End-to-end evaluation of answers on the frozen queries (eval/queries.jsonl).

  python eval/eval_answers.py                         # full system (multi-step + conflicts + verification)
  python eval/eval_answers.py --tag no_verify --no-verify            # ablation
  python eval/eval_answers.py --tag single_step --no-multistep       # ablation
  python eval/eval_answers.py --tag llm_1.5b --llm qwen2.5:1.5b      # model size experiment

Automatic scoring (checked by hand on a sample for the report):
  correct      answerable: yes/no agrees with the reference, or the reference's dates / jurisdictions /
               document ids are in the answer, or >= 60 % of the reference's content words are in it;
               unanswerable: the system abstained / said not found
  abstention   precision and recall of abstaining (positive class = unanswerable)
  citations    share of cited sources whose document is a relevant document
  conflicts    contradiction queries with a labelled kind: is that kind among the detected differences?
  support      mean share of supported claims (verification), latency per stage
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docproc.common import ROOT, utf8_stdout  # noqa: E402
from reasoning.pipeline import Investigator  # noqa: E402
from retrieval.text import tokenize  # noqa: E402

MONTHS = "january february march april may june july august september october november december".split()


def norm_dates(text: str) -> str:
    """'the 23rd day of December, 2003' -> 'the 23 december 2003' (ordinals 1st/2nd/3rd/4th..., 'day of', commas)."""
    t = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", text.lower())
    t = re.sub(r"\bday of\b", " ", t).replace(",", " ")
    return " ".join(t.split())


def date_forms(iso: str) -> list[str]:
    y, m, d = iso.split("-")
    mn = MONTHS[int(m) - 1]
    return [iso, f"{mn} {int(d)} {y}", f"{int(d)} {mn} {y}", f"{int(m)}/{int(d)}/{y}", f"{int(d)}/{int(m)}/{y}"]


def yes_no(text: str) -> str | None:
    t = text.strip().lower()
    m = re.match(r"^\W*(yes|no)\b", t)
    if m:
        return m.group(1)
    # otherwise judge the conclusion ('Therefore, ...') or, failing that, the first sentence
    sents = re.split(r"(?<=[.!?])\s+", t)
    concl = next((x for x in reversed(sents) if re.match(r"^(therefore|thus|so|in conclusion|hence)\b", x)), sents[0])
    if re.search(r"\b(not|no|cannot|neither|without any)\b", concl):
        return "no"
    if re.search(r"\b(does|do|is|are|may|can|must|includes?|contains?|provides?|requires?|gives?)\b", concl):
        return "yes"
    if re.search(r"\b(does not|do not|is not|cannot|may not|must not|no,|not limited|isn't|doesn't)\b", t[:200]):
        return "no"
    if re.search(r"\b(yes,|does|is|may|can|must)\b", t[:60]):
        return "yes"
    return None


def correct(q: dict, ans: str, abstained: bool) -> bool:
    ref = q["reference_answer"]
    if not q["answerable"]:
        return abstained or bool(re.search(r"not (found|mentioned|stated|specified)|no (cap|limit|mention)", ans, re.I))
    if abstained:
        return False
    a = ans.lower()
    yn = re.match(r"^\s*(yes|no)\b", ref, re.I)
    if yn:
        return yes_no(ans) == yn.group(1).lower()
    isos = re.findall(r"\d{4}-\d{2}-\d{2}", ref)
    if isos:
        na = norm_dates(ans)
        return all(any(f in na for f in date_forms(i)) for i in isos)
    ids = re.findall(r"(?:cuad|nli)-\d+", ref)
    if ids and len(ids) >= 2 and q["type"] == "multihop" and not re.search(r"[a-z]{5,}", ref.replace("cuad", "")):
        found = set(re.findall(r"(?:cuad|nli)-\d+", a))
        return len(found & set(ids)) / len(set(ids)) >= 0.6 and len(found - set(ids)) <= len(ids)
    rt = [t for t in tokenize(ref) if not t.isdigit() or len(t) == 4][:15]
    at = set(tokenize(ans))
    return bool(rt) and sum(t in at for t in rt) / len(rt) >= 0.6


def main() -> None:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="eval/queries.jsonl", help="eval/dev_queries.jsonl for tuning")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--llm")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--no-multistep", action="store_true")
    ap.add_argument("--no-conflicts", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ctx", type=int, help="LLM context window in tokens (experiment: 2048 vs 4096)")
    a = ap.parse_args()

    qs = [json.loads(l) for l in open(ROOT / a.queries, encoding="utf-8") if l.strip()]
    if a.limit:
        qs = qs[:a.limit]
    inv = Investigator(llm_model=a.llm)
    if a.ctx:
        inv.cfg["generation"]["max_context_tokens"] = a.ctx
    print(f"{len(qs)} queries | generator {inv.llm_model if inv.llm_ok else 'EXTRACTIVE FALLBACK (no Ollama)'}")
    canon = {r["doc_id"]: (r["canonical_id"] or r["doc_id"]) for r in
             inv.retriever.con.execute("SELECT doc_id, canonical_id FROM documents")}

    rows, by_type = [], defaultdict(lambda: [0, 0])
    t_start = time.time()
    for i, q in enumerate(qs, 1):
        r = inv.ask(q["query"], verify=not a.no_verify, conflicts=not a.no_conflicts, multistep=not a.no_multistep)
        ok = correct(q, r["raw_answer"] if not r["abstained"] else r["answer"], r["abstained"])
        rel = {canon.get(d, d) for d in q["relevant_docs"]}
        cited = set(re.findall(r"\[S(\d+)\]", r["raw_answer"]))
        cited_docs = [r["sources"][int(c) - 1]["doc_id"] for c in cited if 0 < int(c) <= len(r["sources"])]
        kinds = {c["kind"] for c in r["genuine_conflicts"] + r["explained_differences"]}
        exp_kind = (q.get("contradiction") or {}).get("kind")
        rows.append({"id": q["id"], "type": q["type"], "query": q["query"], "reference": q["reference_answer"],
                     "answer": r["answer"], "raw_answer": r["raw_answer"], "correct": ok, "abstained": r["abstained"],
                     "answerable": q["answerable"], "cited_docs": cited_docs,
                     "citation_precision": (sum(d in rel for d in cited_docs) / len(cited_docs)) if cited_docs and rel else None,
                     "expected_kind": exp_kind, "detected_kinds": sorted(kinds),
                     "kind_found": (exp_kind in kinds) if exp_kind and exp_kind != "genuine" else None,
                     "support_rate": r["verification"]["support_rate"], "timing": r["timing"],
                     "route": r["trace"][0].get("route"), "generator": r["generator"],
                     "coverage": [(c["doc_id"], round(c["score"], 2)) for c in r.get("coverage", [])][:30]})
        by_type[q["type"]][0] += ok; by_type[q["type"]][1] += 1
        print(f"  [{i:2d}/{len(qs)}] {'OK ' if ok else 'XX '} {q['type']:13s} {q['query'][:70]}")

    n = len(rows)
    unans = [x for x in rows if not x["answerable"]]
    ans = [x for x in rows if x["answerable"]]
    tp = sum(x["abstained"] for x in unans)
    fp = sum(x["abstained"] for x in ans)
    cp = [x["citation_precision"] for x in rows if x["citation_precision"] is not None]
    kf = [x["kind_found"] for x in rows if x["kind_found"] is not None]
    sr = [x["support_rate"] for x in rows if x["support_rate"] is not None]
    summary = {
        "tag": a.tag, "generator": inv.llm_model if inv.llm_ok else "extractive", "n": n,
        "settings": {"verify": not a.no_verify, "multistep": not a.no_multistep, "conflicts": not a.no_conflicts,
                     "ctx": inv.cfg["generation"]["max_context_tokens"]},
        "accuracy": round(sum(x["correct"] for x in rows) / n, 3),
        "accuracy_answerable": round(sum(x["correct"] for x in ans) / max(len(ans), 1), 3),
        "abstention": {"precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(len(unans), 1), 3),
                       "false_abstentions": fp},
        "citation_precision": round(sum(cp) / len(cp), 3) if cp else None,
        "conflict_kind_found": f"{sum(kf)}/{len(kf)}" if kf else None,
        "mean_support_rate": round(sum(sr) / len(sr), 3) if sr else None,
        "by_type": {t: round(c / m, 3) for t, (c, m) in by_type.items()},
        "mean_latency_s": {k: round(sum(x["timing"][k] for x in rows) / n, 2) for k in rows[0]["timing"]},
        "wall_minutes": round((time.time() - t_start) / 60, 1),
    }
    out = ROOT / "results/answers"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out / f"{a.tag}_per_query.jsonl", "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("\n=== Answer evaluation ===")
    print(json.dumps(summary, indent=1))
    print(f"wrote {out / (a.tag + '.json')}")


if __name__ == "__main__":
    main()
