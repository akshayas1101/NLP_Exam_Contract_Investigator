# Data provenance

## 1. CUAD v1 (Contract Understanding Atticus Dataset)
- Source: The Atticus Project, https://zenodo.org/records/4595826 (`CUAD_v1.zip`, ~106 MB).
  Downloaded from the Hugging Face mirror `theatticusproject/cuad` (same files), because the Zenodo record
  returned HTTP 500 on 13 Dec 2026
- Paper: Hendrycks, Burns, Chen, Ball (2021), "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review", arXiv:2103.06268
- Licence: CC BY 4.0 (redistribution allowed with attribution)
- Content: 510 commercial contracts (PDF and TXT), 13,000+ expert labels across 41 clause categories
  (master clauses CSV, SQuAD-style JSON, Excel label reports)
- Original documents: public filings, mainly exhibits to SEC EDGAR filings
- Downloaded: 13 Dec 2026 by `ingest/download_data.py` (see `data/raw/INVENTORY.json`)
- Used here: a subset of 120 contracts stratified over 26 contract types, seed 42
  (`data/processed/subset.csv`): 36 indexed from the PDF and 84 from the TXT, plus 10 contracts added a second
  time in the other format as a duplicate-detection test
- Limitations: contracts are US-centric, mostly 1990s-2010s; some PDFs are scans with imperfect text;
  labels mark clause presence/location, not legal interpretation

## 2. ContractNLI
- Source: Stanford NLP, https://stanfordnlp.github.io/contract-nli (`contract-nli.zip`)
- Paper: Koreeda & Manning (2021), "ContractNLI: A Dataset for Document-level Natural Language Inference
  for Contracts", Findings of EMNLP 2021
- Licence: CC BY 4.0
- Content: 607 contracts (mostly NDAs) x 17 hypotheses, labelled Entailment / Contradiction / NotMentioned,
  with evidence spans
- Used here: train split -> NLI fine-tuning; dev split -> model selection; test split -> indexed corpus and
  contradiction evaluation. Train/dev documents are never indexed or used for evaluation queries.

## 3. Other models' training data
- No other dataset was used for training. The zero-shot NLI baseline (`cross-encoder/nli-deberta-v3-small`)
  was trained by its authors on general NLI data (SNLI/MNLI); it is used only as a comparison.

## Confidentiality and personal data
- No confidential data: all contracts were published in public filings and released under CC BY 4.0.
- Personal data is limited to signatory names/titles, company addresses and notice contacts, all in a
  business role. Measures: agreement types centred on one individual are excluded from the indexed subset;
  e-mail addresses and phone numbers are redacted during preprocessing; person names found by NER are
  counted but not stored (parties are organisations; people appear only through their role).

## Collection totals
- 253 documents: 36 CUAD PDF, 84 CUAD TXT, 10 duplicate-test copies, 123 ContractNLI test NDAs (JSON).
- 4,468 clause-aware chunks stored (the search index reports 4,307; see report section 2).

## Preprocessing (details in report section 4)
1. Parse PDF / TXT / JSON / HTML / DOCX to text, keeping page boundaries (`docproc/parse.py`).
2. Clean whitespace and line breaks; redact e-mail addresses and phone numbers (334 redactions).
3. Split into clause-aware chunks of up to 512 tokens with 64 tokens overlap (`docproc/chunk.py`).
4. Classify contract type (TF-IDF + logistic regression), detect duplicates (MinHash over 4-word shingles),
   extract parties, governing law, dates and relations (spaCy + rules).
5. Store everything in `data/processed/metadata.sqlite`; build BM25, FAISS and graph indexes from it.

## Evaluation set
- `eval/queries.jsonl` (test, 60 questions) and `eval/dev_queries.jsonl` (development), written from documents
  in the collection. The test set was fixed with SHA-256 checksums in `eval/MANIFEST.csv` on 13 Dec 2026;
  tuning and model selection used the development set. Changes made after the final test runs are listed in
  report section 13.
- Human review of the final test answers: `eval/review_final_test.csv`.
