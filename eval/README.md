# Evaluation set

`queries.jsonl` holds the 55-60 frozen evaluation queries, one JSON object per line.
Write them **before** any tuning, only about documents listed in `data/processed/subset.csv`,
commit them, and never edit them afterwards except to fix an error (record the fix in the report).

Fast way to write good queries: start from `data/processed/cuad_labels_subset.csv` (the lawyers'
answers per contract) and the ContractNLI test labels, then **read the clause yourself** and write
the question in your own words. Record how you checked it in `verified_by`.

## Review workflow (about 1-1.5 hours)
1. `python eval/make_candidates.py` -> `eval/candidates.csv` (about 90 candidates; the labels are a
   starting point, not ground truth).
2. Open `candidates.csv` in Excel. For each row you want to keep:
   - open the contract (path in `data/processed/subset.csv`, or the ContractNLI file name) and find the clause;
   - correct `reference_answer` if needed, and **reword `query` in your own words**;
   - fill `verified_by` (e.g. "read clause 14.2, label correct" or "label wrong, corrected date");
   - put `Y` in `keep`.
   Keep 55-60 rows with roughly the target mix below; delete nothing, just leave `keep` empty.
3. Save as CSV (UTF-8), then `python eval/finalize_queries.py` -> `eval/queries.jsonl` (refuses rows
   without `verified_by`, and refuses to overwrite an existing frozen file).
4. Commit `eval/queries.jsonl` before any tuning. From then on it is frozen.

## Fields
| Field | Meaning |
| --- | --- |
| `id` | `q001` ... |
| `query` | The question as an examiner might ask it |
| `type` | `exact` / `semantic` / `temporal` / `relationship` / `multihop` / `contradiction` / `unanswerable` |
| `answerable` | `false` for unanswerable queries (system should say "not mentioned" / abstain) |
| `reference_answer` | Short answer (contract IDs, party names, dates, yes/no/not mentioned) |
| `relevant_docs` | List of `doc_id`s from subset.csv that contain the evidence (for Recall@k / MRR / nDCG) |
| `evidence` | List of `{doc_id, locator, quote}`: section number or ContractNLI span, short quote |
| `contradiction` | For contradiction queries: `{"kind": "genuine|period|party|scope|terminology", "explanation": "..."}` |
| `verified_by` | e.g. "CUAD label + read clause 12.3 myself" |

## Target mix
| Type | Count |
| --- | --- |
| exact | 8 |
| semantic | 8 |
| temporal | 8 |
| relationship | 8 |
| multihop | 10 |
| contradiction | 8 |
| unanswerable | 6 |
