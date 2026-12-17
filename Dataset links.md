# Dataset links

Contract Investigator uses two public datasets. Both are licensed CC BY 4.0, which allows
sharing with attribution, so the files used are also included in this repository.

## 1. CUAD v1 (Contract Understanding Atticus Dataset)

- Official download (Zenodo, `CUAD_v1.zip`, 105.9 MB): https://zenodo.org/records/4595826
- Hugging Face mirror (used here, because Zenodo returned HTTP 500 on 13 Dec 2026):
  https://huggingface.co/datasets/theatticusproject/cuad
- Project homepage: https://www.atticusprojectai.org/cuad
- Code and data on GitHub: https://github.com/TheAtticusProject/cuad
- Paper: Hendrycks, Burns, Chen and Ball (2021), *CUAD: An Expert-Annotated NLP Dataset for Legal
  Contract Review*. https://arxiv.org/abs/2103.06268
- Licence: CC BY 4.0
- Content: 510 commercial contracts (PDF and TXT) with 13,000+ expert labels in 41 clause categories
- Used here: 120 contracts (36 as PDF, 84 as TXT, seed 42), listed in `data/processed/subset.csv`
- In this repository: `data/raw/cuad/CUAD_v1/`

## 2. ContractNLI

- Homepage: https://stanfordnlp.github.io/contract-nli
- Direct download (`contract-nli.zip`): https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip
- GitHub: https://github.com/stanfordnlp/contract-nli
- Paper: Koreeda and Manning (2021), *ContractNLI: A Dataset for Document-level Natural Language
  Inference for Contracts*, Findings of EMNLP 2021. https://arxiv.org/abs/2110.01799
- Licence: CC BY 4.0 (Hitachi America, Ltd.; terms in the zip's `TERMS` file)
- Content: 607 NDAs (train 423 / dev 61 / test 123), 17 hypotheses each, labelled Entailment /
  Contradiction / NotMentioned, with evidence spans
- Used here: train and dev to fine-tune and select the NLI model; the 123 test NDAs in the collection
- In this repository: `data/raw/contract-nli.zip` (checksum in `data/raw/MANIFEST.csv`)

## Getting the data

Use the files in `data/raw/`, or download them from the links above. `ingest/download_data.py`
downloads both datasets, and `ingest/verify_data.py` checks the ContractNLI zip against the
checksum of the file used for all results. Sources, preprocessing and data protection:
`data/PROVENANCE.md`.
