"""Citation-grounding evaluation harness.  CPU only; uses the deterministic verifier (`verifier.py`) and the GRPO reward module (`grpo_reward.py`)
so evaluation and RL optimise/measure the same thing.

Scores one model-output file against the 120-question OpenBible-derived grounding benchmark (`benchmarks/openbible_eval_120.jsonl`).
Input: .jsonl (one object per line) or .json (list).  Each row needs an answer text under `output` | `completion` | `answer` | `text` | `response`
and an `id` such as "ob120_007":   {"id": "ob120_007", "output": "..."}
Per set: answers with citation, citation counts, ref-valid / exact-quote / fabricated / duplicate rates, kept citations per answer, gold recall (share of gold
verses cited with a verified quote), any-gold hit rate, gold precision, mean GRPO reward, 95% bootstrap CIs.
  python -m dilemma_citation_eval.eval_suite --outputs gens.jsonl --name my_model            -> reports/my_model.{json,md}
  python -m dilemma_citation_eval.eval_suite --make-mock oracle|noisy|spam|empty --mock-out mock.jsonl     (synthetic outputs for dry-runs)
"""
import os, sys, json, argparse, random, time
from . import verse_index as V
from . import grpo_reward as G

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BENCHMARK = os.environ.get("DCE_BENCHMARK") or os.path.join(HERE, "..", "..", "benchmarks", "openbible_eval_120.jsonl")
TEXT_FIELDS = ("output", "completion", "answer", "text", "response")
SETS = ("openbible",)
def jl(p):
    with open(p, encoding="utf-8") as f: return [json.loads(l) for l in f if l.strip()]

def load_benchmarks(path=None):
    path = path or DEFAULT_BENCHMARK
    if not os.path.exists(path): raise FileNotFoundError(f"benchmark file not found: {path} (pass --benchmark or set DCE_BENCHMARK)")
    return {"openbible": {d["id"]: {"question": d["question"], "gold": d["gold_keys"], "topic": d["topic"], "gold_refs": d["gold_refs"]} for d in jl(path)}}

def read_outputs(path):
    with open(path, encoding="utf-8") as f: raw = f.read()
    rows = json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
    out = {}
    for r in rows:
        text = next((r[k] for k in TEXT_FIELDS if k in r and r[k] is not None), "")
        if isinstance(text, list): text = G._text(text)
        out[("openbible", str(r.get("id", "")))] = str(text)
    return out

def boot_ci(vals, n=1000, seed=7):
    if not vals: return None
    rnd = random.Random(seed); m = len(vals); bs = sorted(sum(vals[rnd.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [round(bs[int(.025 * n)], 4), round(bs[int(.975 * n)], 4)]

def score_set(name, items, outs, rew):
    rows = []; missing = 0
    for id_, it in items.items():
        if (name, id_) not in outs: missing += 1; continue
        d = rew.score_one(outs[(name, id_)]); kept = set(d["kept_keys"]); gold = set(it["gold"])
        # gold recall counts a gold verse only if it was cited with a verified quote (the verifier's kept citations are all verified or ref-only)
        rows.append({"id": id_, "reward": d["reward"], "n_citations": d["n_citations"], "kept": d["kept"], "exact": d["exact"], "near": d["near"], "repaired": d["repaired"],
                     "fabricated": d["fabricated"], "duplicate": d["duplicate"], "ref_only": d["ref_only"], "uncited": d["uncited"], "keys": sorted(kept),
                     "gold_recall": len(kept & gold) / len(gold), "any_gold": float(bool(kept & gold)), "gold_precision": (len(kept & gold) / len(kept)) if kept else None,
                     "group": it.get("group")})
    n = len(rows)
    if not n: return {"n_expected": len(items), "n_scored": 0, "n_missing": missing}, rows
    nc = sum(r["n_citations"] for r in rows); per = lambda k: [r[k] for r in rows]
    prec = [r["gold_precision"] for r in rows if r["gold_precision"] is not None]
    m = {"n_expected": len(items), "n_scored": n, "n_missing": missing, "answers_with_citation_rate": round(1 - sum(per("uncited")) / n, 4), "uncited_rate": round(sum(per("uncited")) / n, 4),
         "citations_total": nc, "citations_kept_per_answer": round(sum(per("kept")) / n, 3),
         "ref_valid_rate": round(1 - sum(r["fabricated"] for r in rows) / max(nc, 1) if nc else 0.0, 4),
         "exact_quote_rate": round(sum(per("exact")) / max(nc, 1), 4), "near_quote_rate": round(sum(per("near")) / max(nc, 1), 4), "repaired_ref_rate": round(sum(per("repaired")) / max(nc, 1), 4),
         "fabricated_rate": round(sum(per("fabricated")) / max(nc, 1), 4), "duplicate_rate": round(sum(per("duplicate")) / max(nc, 1), 4),
         "answers_with_any_fabrication_rate": round(sum(1 for r in rows if r["fabricated"]) / n, 4),
         "gold_recall": round(sum(per("gold_recall")) / n, 4), "gold_recall_ci95": boot_ci(per("gold_recall")), "any_gold_hit_rate": round(sum(per("any_gold")) / n, 4),
         "gold_precision": round(sum(prec) / len(prec), 4) if prec else None, "mean_reward": round(sum(per("reward")) / n, 4), "mean_reward_ci95": boot_ci(per("reward"))}
    return m, rows

def evaluate(path, name=None, benchmark=None, sets=SETS):
    t0 = time.time(); items = load_benchmarks(benchmark); outs = read_outputs(path); rew = G.CitationReward(); res = {"model": name or os.path.basename(path), "input": os.path.basename(path),
          "n_rows_in_file": len(outs), "sets": {}}; rows = {}
    for s in sets: res["sets"][s], rows[s] = score_set(s, items[s], outs, rew)
    known = {(s, k) for s in items for k in items[s]}; res["n_unmatched_rows"] = len([k for k in outs if k not in known])
    allr = [r for s in sets for r in rows[s]]
    if allr:
        nc = sum(r["n_citations"] for r in allr)
        res["overall"] = {"n_scored": len(allr), "fabricated_rate": round(sum(r["fabricated"] for r in allr) / max(nc, 1), 4), "exact_quote_rate": round(sum(r["exact"] for r in allr) / max(nc, 1), 4),
                          "uncited_rate": round(sum(r["uncited"] for r in allr) / len(allr), 4), "gold_recall": round(sum(r["gold_recall"] for r in allr) / len(allr), 4),
                          "mean_reward": round(sum(r["reward"] for r in allr) / len(allr), 4)}
    res["seconds"] = round(time.time() - t0, 2); res["per_item"] = {s: rows[s] for s in sets}
    res["verifier"] = {"module": "dilemma_citation_eval.verifier", "threshold": G.get_verifier().T, "reward_cfg": G.CFG}
    return res

def to_markdown(res):
    L = [f"# Citation-grounding report: {res['model']}", "", f"Input: `{res['input']}` ({res['n_rows_in_file']} rows; {res['n_unmatched_rows']} unmatched). Scored in {res['seconds']}s on CPU with `dilemma_citation_eval.verifier`.", ""]
    cols = ["n_scored", "n_missing", "uncited_rate", "citations_kept_per_answer", "exact_quote_rate", "fabricated_rate", "duplicate_rate", "gold_recall", "any_gold_hit_rate", "gold_precision", "mean_reward"]
    L += ["| set | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for s, m in res["sets"].items(): L.append(f"| {s} | " + " | ".join(str(m.get(c, "-")) for c in cols) + " |")
    if "overall" in res: L += ["", "**Overall** " + ", ".join(f"{k}={v}" for k, v in res["overall"].items())]
    for s, m in res["sets"].items():
        if m.get("n_scored"): L.append(f"- {s}: gold_recall 95% CI {m['gold_recall_ci95']}, mean_reward 95% CI {m['mean_reward_ci95']}, answers with any fabrication {m['answers_with_any_fabrication_rate']}")
    L += ["", "Notes: `exact_quote_rate`/`fabricated_rate` are per citation (verifier actions: confirmed / removed+removed_bad_ref). `gold_recall` = share of gold verses that the answer cited as kept (verified) citations. "
          "The openbible set is derived from OpenBible.info topic votes (CC-BY 4.0), which the authors' own retrieval experiments also use, so it measures citation faithfulness rather than retrieval generalisation. "
          "Reward = dilemma_citation_eval.grpo_reward (diagnostic here, not a training signal)."]
    return "\n".join(L) + "\n"

# ---------------------------------------------------------------- synthetic outputs for dry-runs
def make_mock(kind, seed=1, benchmark=None):
    items = load_benchmarks(benchmark); rnd = random.Random(seed); rows = []
    def line(keys, tr="KJV"): return "\n".join(f'- {V.format_ref([k])} ({tr}): "{V.verse(k, tr)}"' for k in keys)
    for id_, it in items["openbible"].items():
        gold = it["gold"][:]; r = {"set": "openbible", "id": id_, "question": it["question"]}
        if kind == "oracle": out = "Scripture says:\n" + line(gold[:4])
        elif kind == "spam": out = "Scripture says:\n" + line(["John.3.16"] * 5)
        elif kind == "empty": out = "I am not sure."
        else:   # noisy: ~half correct, some perturbed, some fabricated, some repeated, some uncited
            u = rnd.random(); ks = gold[:3]
            if u < .15: out = "Be kind and trust God."
            elif u < .35: out = "Scripture says:\n" + line(ks) + f'\n- Romans {rnd.randint(30, 99)}:{rnd.randint(1, 9)} (KJV): "A verse that does not exist in any Bible at all."'
            elif u < .5: out = "Scripture says:\n" + line(ks[:1]) + "\n" + line(ks[:1])
            elif u < .65: out = "Scripture says:\n" + line(ks[:2]).replace("the", "ye", 1) + "\n" + line(["Prov.3.5"])
            else: out = "Scripture says:\n" + line(ks)
        r["output"] = out; rows.append(r)
    return rows

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--outputs"); ap.add_argument("--name"); ap.add_argument("--benchmark", help="path to openbible_eval_120.jsonl")
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--make-mock", choices=["oracle", "noisy", "spam", "empty"]); ap.add_argument("--mock-out"); ap.add_argument("--no-per-item", action="store_true")
    a = ap.parse_args(argv)
    if a.make_mock:
        rows = make_mock(a.make_mock, benchmark=a.benchmark); p = a.mock_out or os.path.join(a.report_dir, f"mock_{a.make_mock}.jsonl"); os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        with open(p, "w") as f: [f.write(json.dumps(r) + "\n") for r in rows]
        print(f"wrote {len(rows)} mock rows -> {p}"); return 0
    if not a.outputs: ap.error("--outputs or --make-mock required")
    res = evaluate(a.outputs, a.name, a.benchmark); name = a.name or os.path.splitext(os.path.basename(a.outputs))[0]
    os.makedirs(a.report_dir, exist_ok=True)
    if a.no_per_item: res.pop("per_item")
    with open(os.path.join(a.report_dir, f"{name}.json"), "w") as f: json.dump(res, f, indent=1)
    with open(os.path.join(a.report_dir, f"{name}.md"), "w") as f: f.write(to_markdown(res))
    print(to_markdown(res)); print(f"-> {a.report_dir}/{name}.json, .md"); return 0

if __name__ == "__main__":
    sys.exit(main())
