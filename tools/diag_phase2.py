"""Quick diagnostics after Phase 2: classifier training data, predictions, NETGEAR/Azul pairs, party misses."""
import json, sqlite3, sys
from collections import Counter
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from docproc import classify, dedup

r = json.loads((ROOT / "results/phase2/classifier.json").read_text(encoding="utf-8"))
print("classifier: train_docs", r["train_docs"], "| classes", r["classes"], "| unseen test types", r["test_types_unseen_in_training"])
print("first errors:", r["errors"][:8])
X, y = classify.training_data(set(), [])
print("training label counts (no exclusions):", Counter(y).most_common(30))
js = next((ROOT / "data/raw/cuad").rglob("CUAD_v1.json"))
titles = [d["title"] for d in json.loads(js.read_text(encoding="utf-8"))["data"]]
types = classify.cuad_type_lookup()
miss = [t for t in titles if classify.norm_key(t) not in types]
print(f"CUAD_v1.json titles: {len(titles)}, not matched to a PDF folder: {len(miss)}; examples: {miss[:3]}")
print("pdf keys example:", list(types.items())[:3])

con = sqlite3.connect(ROOT / "data/processed/metadata.sqlite"); con.row_factory = sqlite3.Row
print("predicted types:", Counter(x[0] for x in con.execute("SELECT predicted_type FROM documents WHERE source='cuad'")).most_common(8))
d = {x["doc_id"]: x for x in con.execute("SELECT doc_id, minhash, n_shingles, sha256 FROM documents")}
for a, b in [("cuad-032", "cuad-056"), ("cuad-014", "cuad-039"), ("cuad-097", "cuad-113")]:
    j, cab, cba = dedup.compare(np.frombuffer(d[a]["minhash"], dtype=np.uint64), d[a]["n_shingles"],
                                np.frombuffer(d[b]["minhash"], dtype=np.uint64), d[b]["n_shingles"])
    print(f"{a} vs {b}: jaccard {j:.3f}, containment {a} in {b} {cab:.3f}, {b} in {a} {cba:.3f}, shingles {d[a]['n_shingles']}/{d[b]['n_shingles']}")
print("AMENDS/CONTAINS:", [tuple(x) for x in con.execute("SELECT head, rel, tail, evidence FROM relations WHERE rel IN ('AMENDS','CONTAINS')")][:10])
for x in con.execute("SELECT doc_id, parties FROM documents WHERE doc_id IN ('cuad-056','cuad-097','cuad-025','cuad-057')"):
    print(x["doc_id"], [p["name"] + "|" + p["role"] for p in json.loads(x["parties"] or "[]")])
