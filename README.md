# Contract Investigator

A multi-document investigation system for commercial contracts (legal intelligence domain).
You ask a question in plain English; the system searches a collection of contracts, follows links
between related agreements, checks the sources for conflicts, writes an answer with citations and
verifies every sentence of it. Each result is one of:

- **an answer** with its supporting sources;
- **a difference**: the answer changed over time (amendments) or depends on the contract;
- **a conflict**: the sources genuinely contradict each other, with the reason; no side is chosen;
- **not found**: the documents do not support an answer.

Data: CUAD v1 and ContractNLI (both CC BY 4.0). Everything runs locally; no API key or account is needed.

## Contents of the submission

| Deliverable | Where |
|---|---|
| Source code | the Python packages below; no notebooks are used, every step is a script |
| Dataset | `data/raw/` (as used), `data/processed/metadata.sqlite`; download links in `docs/Dataset links.md`; sources and preprocessing in `data/PROVENANCE.md` |
| Technical report | `docs/Contract Investigator Technical Report.pdf` |
| Evaluation results | questions and ground truth in `eval/`, all metrics and run outputs in `results/` |
| AI usage documentation | `docs/AI usage declaration.txt` |
| Working application | `app.py` (Streamlit) |

## Repository layout

```
app.py                 Streamlit app: Ask, Compare retrieval, Documents
config.yaml            every setting; all scripts and experiments read from here
check_env.py           checks Python, GPU, packages and Ollama
ingest/                download the data, select the 120-contract subset, checksums
docproc/               parse files, clean and redact, chunk, classify, de-duplicate,
                       extract entities and relations, write the SQLite database
retrieval/             BM25 (from scratch), dense (bge-small + FAISS), entity graph,
                       router, rank fusion and re-ranking
nlu/                   fine-tuning of the NLI model on ContractNLI
reasoning/             multi-step investigation, conflict detection, LLM answer,
                       verification and abstention, the full pipeline
eval/                  test and development questions, human review, scoring scripts
experiments/           run_all.py: all design experiments (requirement G)
results/               outputs of every evaluation and experiment run
data/                  raw data, processed database, PROVENANCE.md
docs/                  report, AI usage declaration, guides and architecture diagram
```

## Installation (Windows, Python 3.12, NVIDIA GPU)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 50-series needs CUDA 12.8+
pip install -r requirements.txt          # exact versions used: requirements.lock.txt
python -m spacy download en_core_web_sm
```

Install Ollama from https://ollama.com, then:

```powershell
ollama pull qwen2.5:7b                   # also qwen2.5:3b and qwen2.5:1.5b for the model-size experiment
python check_env.py
```

On Linux or macOS use `source .venv/bin/activate`, `/` in paths, and the PyTorch build for your system.

## Data

Both datasets are CC BY 4.0, so the files used are included in `data/raw/`:

- **CUAD**: unpacked in `data/raw/cuad/CUAD_v1/` (taken from the Hugging Face mirror `theatticusproject/cuad`,
  because the Zenodo record returned HTTP 500 on 13 Dec 2026).
- **ContractNLI**: `data/raw/contract-nli.zip`. Unpack it once:

```powershell
Expand-Archive data\raw\contract-nli.zip data\raw\contractnli
python ingest/select_subset.py           # the 120 CUAD contracts, seed 42 -> data/processed/subset.csv
python ingest/verify_data.py             # checks the zip against data/raw/MANIFEST.csv
```

`data/processed/metadata.sqlite` (the processed collection) and `data/processed/subset.csv` are also included,
so the results can be inspected without re-running the processing.

To get the data from the original sources instead: CUAD from https://zenodo.org/records/4595826 (`CUAD_v1.zip`)
and ContractNLI from https://stanfordnlp.github.io/contract-nli. `ingest/download_data.py` downloads and
unpacks both into `data/raw/`.

Sources, licences, preprocessing and data protection: `data/PROVENANCE.md` and section 2 of the report.

## Running the pipeline

Run from the repository root, in this order. Seeds are fixed at 42.

```powershell
# 1. processing and indexes
python docproc/build_corpus.py --rebuild
python retrieval/build_index.py --rebuild --check

# 2. NLI model (fine-tuned RoBERTa-base; not in the repository because of its size)
python nlu/train_nli.py --base-model roberta-base --train-premises mixed --out nli-contract-mixed

# 3. evaluation
python eval/eval_retrieval.py --tag main_final
python eval/eval_answers.py --tag final_test --llm qwen2.5:7b
python eval/eval_verifier.py
python experiments/run_all.py            # all experiments; resumable; writes results/experiments/summary.md

# 4. application
streamlit run app.py
```

`build_corpus.py` and `build_index.py` must be re-run after changing chunk size or the BM25 parameters
`k1` and `b` (they are stored inside the index). Other settings in `config.yaml` take effect on restart.

## Using the app

Ollama must be running. Then `streamlit run app.py` opens the app in the browser.

- **Ask**: type a question or pick an example. The answer shows the outcome, the sources and five
  sections (supported facts, conflicts and differences, inferences, missing information, uncertainty),
  plus how the answer was checked and how the system searched. Multi-step search, conflict detection and
  verification can be switched off under Options.
- **Compare retrieval**: the same question through BM25, dense, graph and router + re-rank, side by side.
- **Documents**: browse the collection and upload a new contract (PDF, TXT, JSON, HTML, DOCX). It is
  parsed, checked for duplicates and indexed incrementally. DOCX needs `pip install python-docx`, which is not
  in `requirements.txt`. Do not upload confidential or personal documents.

## Main settings (`config.yaml`)

| Setting | Value |
|---|---|
| Collection | 120 CUAD contracts (30 % as PDF) + 123 ContractNLI test NDAs, seed 42 |
| Chunking | clause-aware, 512 tokens, 64 overlap |
| BM25 | k1 = 1.5, b = 0.75 |
| Dense retrieval | bge-small-en-v1.5, FAISS flat (exact) |
| Fusion and re-ranking | reciprocal rank fusion (k = 60), cross-encoder ms-marco-MiniLM-L-6-v2 on the top 30 |
| NLI | RoBERTa-base fine-tuned on ContractNLI, max length 384 |
| Generation | qwen2.5:7b via Ollama, temperature 0, context 4,096 tokens |

## Results (test set, 60 questions)

| Measure | Result |
|---|---|
| Retrieval, router + re-rank | Recall@5 0.914, MRR 0.852 (BM25 alone 0.719) |
| Answer accuracy | 0.492 (human review), 0.417 (automatic) |
| Unanswerable questions refused | 6 of 7 |
| NLI model, macro-F1 on retrieved evidence | 0.656 (TF-IDF baseline 0.537, zero-shot 0.399) |

Full results, baselines, experiments, ablations and failure analysis: report sections 11 to 14 and `results/`.

## AI usage

Parts of the code and documentation were drafted with AI assistance (Claude). The tools, significant
prompts, what was generated, what was changed and how it was checked are in the AI usage declaration in `docs/`.

## Attribution

- CUAD: Hendrycks, Burns, Chen and Ball (2021), *CUAD: An Expert-Annotated NLP Dataset for Legal Contract
  Review*, arXiv:2103.06268. CC BY 4.0.
- ContractNLI: Koreeda and Manning (2021), *ContractNLI: A Dataset for Document-level Natural Language
  Inference for Contracts*, Findings of EMNLP 2021. CC BY 4.0, Hitachi America, Ltd.
