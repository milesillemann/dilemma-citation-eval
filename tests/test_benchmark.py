"""Integrity checks for the bundled 120-question benchmark and the bundled public-domain texts."""
import os, json, hashlib, re
from dilemma_citation_eval import verse_index as V
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..", "benchmarks")
ROWS = [json.loads(l) for l in open(os.path.join(B, "openbible_eval_120.jsonl"), encoding="utf-8") if l.strip()]

def test_manifest_hash_and_counts():
    man = json.load(open(os.path.join(B, "openbible_eval_120.manifest.json"), encoding="utf-8"))
    assert hashlib.sha256(open(os.path.join(B, "openbible_eval_120.jsonl"), "rb").read()).hexdigest() == man["sha256"]
    assert len(ROWS) == man["n_questions"] == 120
    assert sum(len(r["gold_refs"]) for r in ROWS) == man["gold_refs_total"]
    assert sum(len(r["gold_keys"]) for r in ROWS) == man["gold_verses_total"]

def test_ids_unique_and_no_gold_reuse():
    assert [r["id"] for r in ROWS] == [f"ob120_{i:03d}" for i in range(1, 121)]
    keys = [k for r in ROWS for k in r["gold_keys"]]
    assert len(keys) == len(set(keys))

def test_gold_verses_exist_and_match_bundled_text():
    for r in ROWS:
        assert r["gold_keys"] and r["question"].strip()
        assert len(r["gold_refs"]) == len(r["gold"])
        for ref in r["gold"]:
            for tr in ("KJV", "BSB", "WEB"):
                if tr in ref["texts"]:
                    joined = " ".join(V.bible(tr)[k] for k in ref["keys"] if k in V.bible(tr))
                    assert joined == ref["texts"][tr], (r["id"], ref["ref"], tr)

def test_licence_files_present_and_texts_bundled():
    root = os.path.join(HERE, "..")
    assert "CC BY 4.0" in open(os.path.join(root, "DATA_LICENSES.md"), encoding="utf-8").read()
    for tr in ("BSB", "KJV", "WEB"): assert len(V.bible(tr)) > 31000
    assert V.lookup("John 3:16", "KJV").startswith("For God so loved the world")

def test_no_absolute_workspace_paths_in_sources():
    root = os.path.join(HERE, "..")
    for base, _, files in os.walk(root):
        if any(p in base for p in (".git", "egg-info", "__pycache__", ".pytest_cache")): continue
        for f in files:
            if f.endswith((".py", ".md", ".toml", ".txt", ".json")):
                assert "/work" + "space" not in open(os.path.join(base, f), encoding="utf-8").read(), os.path.join(base, f)
