import os, json, tempfile
from dilemma_citation_eval import verse_index as V
from dilemma_citation_eval.verifier import Verifier, DEMO
from dilemma_citation_eval import eval_suite as E

V_ = Verifier()
def cite(ref, text, tr="KJV"): return f'- {ref} ({tr}): "{text}"'

def test_parse_and_lookup():
    assert V.parse_ref("John 3:16-18") == ["John.3.16", "John.3.17", "John.3.18"]
    assert V.format_ref(V.parse_ref("1 Cor 13:4-7")) == "1 Corinthians 13:4-7"
    assert V.exists("Ps 23:1") and not V.exists("Romans 99:1") and not V.exists("Hezekiah 3:4")
    assert V.lookup("Gen 1:1", "KJV") == "In the beginning God created the heaven and the earth."
    try: V.bible("NIV"); assert False
    except ValueError: pass

def test_verifier_actions():
    jn = V.verse("John.3.16", "KJV")
    t = "\n".join([cite("John 3:16", jn), cite("John 3:16", jn), cite("Romans 99:1", "Nothing here for you at all really"),
                   cite("Romans 8:1", jn), cite("Psalm 23:1", V.verse("Ps.23.1", "KJV").replace("shepherd", "sheperd"))])
    new, log = V_.correct(t); acts = [r["action"] for r in log]
    assert acts[:3] == ["confirmed", "deduped", "removed"], acts
    assert "Romans 99:1" not in new and jn in new

def test_verifier_demo_removes_fabrication():
    new, log = V_.correct(DEMO)
    assert "cats and hats" not in new and any(r["action"] == "removed" for r in log)
    assert any(r["action"] == "fixed_ref" for r in log)       # Proverbs 31:6 text is really Proverbs 19:5

def test_eval_mocks_rank_as_expected():
    res = {}
    with tempfile.TemporaryDirectory() as d:
        for kind in ("oracle", "noisy", "spam", "empty"):
            p = os.path.join(d, f"{kind}.jsonl")
            with open(p, "w") as f: [f.write(json.dumps(r) + "\n") for r in E.make_mock(kind)]
            res[kind] = E.evaluate(p, kind)
    o = res["oracle"]["sets"]["openbible"]
    assert o["n_scored"] == 120 and o["n_missing"] == 0
    assert o["fabricated_rate"] == 0.0 and o["uncited_rate"] == 0.0 and o["any_gold_hit_rate"] == 1.0
    m = lambda k: res[k]["sets"]["openbible"]["mean_reward"]
    assert m("oracle") > m("noisy") > m("empty") and m("oracle") > m("spam")
    assert res["noisy"]["sets"]["openbible"]["fabricated_rate"] > 0
    assert res["empty"]["sets"]["openbible"]["uncited_rate"] == 1.0

def test_cli_writes_report(tmp_path):
    mock = tmp_path / "m.jsonl"; assert E.main(["--make-mock", "oracle", "--mock-out", str(mock)]) == 0
    assert E.main(["--outputs", str(mock), "--name", "oracle", "--report-dir", str(tmp_path / "r"), "--no-per-item"]) == 0
    rep = json.load(open(tmp_path / "r" / "oracle.json")); assert rep["overall"]["fabricated_rate"] == 0.0
    assert (tmp_path / "r" / "oracle.md").exists()
