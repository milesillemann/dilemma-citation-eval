# dilemma-citation-eval

Open, CPU-only tools for measuring whether a language model's **Scripture citations are real**:

1. a **deterministic citation verifier** that checks every `Reference (TR): "quote"` in a model answer against the verse text and logs one action per citation;
2. a **120-question grounding benchmark** (OpenBible-derived, CC BY 4.0) with gold verse sets;
3. a **GRPO reward adapter** (TRL `GRPOTrainer` and [`allenai/open-instruct`](https://github.com/allenai/open-instruct) style) built on the same verifier, with anti-reward-hacking shaping;
4. an **evaluation harness** that scores a file of model outputs against the benchmark with bootstrap confidence intervals.

No model calls, no network access, no GPU. Every decision is a pure function of the answer text and the bundled public-domain verse text, so results are exactly reproducible and need no human or model judge.

> Built by [Dilemma Labs](https://dilemmalabs.dev). Full write-up of the pilot that motivated it: <https://dilemmalabs.dev/research.html>.

## Why a deterministic verifier

The Bible is a closed, public-domain corpus in which every citation has an exact address (book, chapter, verse). That makes grounding checkable by string comparison rather than by another model. The verifier is useful as a post-processor (repair or drop bad citations), as an evaluation metric, and as an RL reward.

## Quickstart

```bash
git clone https://github.com/milesillemann/dilemma-citation-eval.git && cd dilemma-citation-eval
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"            # numpy + pytest; Python >= 3.9
pytest -q                          # all tests run offline, ~30 s

# 1. verify and correct a model answer (demo text if no file is given; use - for stdin)
dce-verify                         # corrected text on stdout, per-citation JSON log on stderr
echo 'John 3:16 (KJV): "For God so loved the world"' | dce-verify -

# 2. score a model on the 120-question benchmark
dce-eval --make-mock noisy --mock-out noisy.jsonl                # synthetic outputs, for a dry run
dce-eval --outputs noisy.jsonl --name noisy                      # -> reports/noisy.{json,md}
dce-eval --outputs my_model_outputs.jsonl --name my_model        # your own generations
```

`my_model_outputs.jsonl` is one JSON object per line: `{"id": "ob120_007", "output": "<model answer>"}` (the text field may also be called `completion`, `answer`, `text` or `response`). Answers should cite as `- John 3:16 (KJV): "quote"`.

### Python

```python
from dilemma_citation_eval import Verifier, CitationReward
new_text, log = Verifier().correct(answer)      # log: one dict per citation (action, ref, quote, similarity, ...)
rewards = CitationReward()([answer])            # list[float], TRL reward-function signature
```

## Verifier

For each citation the verifier logs exactly one action:

| action | meaning |
|---|---|
| `confirmed` | reference exists and the quote is (a fragment of) the real verse; quote replaced by the exact text |
| `fixed_quote` | reference exists, quote is a close paraphrase (similarity >= 0.6); replaced by the exact text |
| `fixed_ref` | the quote matches a *different* real verse or 2-3 verse passage better; reference and text corrected |
| `removed` / `removed_bad_ref` | nothing matches, or the reference does not exist |
| `ref_only_kept` | reference without a quote, kept because it exists |
| `deduped` | duplicate of an already-kept citation |

Fuzzy matching is BM25 candidates over the whole Bible, then windows of 1-3 consecutive verses scored with `difflib` on normalised text. After the verifier runs, "0% fabricated, 100% exact quotes" holds by construction, so also report citations *kept* and answers left *uncited*.

## Benchmark: `benchmarks/openbible_eval_120.jsonl`

120 natural-language topic questions ("Where does the Bible address teachers, and what does it say?") with 478 gold references (557 verses), drawn from the OpenBible.info topic votes. Each row has `id`, `question`, `topic`, `gold_keys` (OSIS verse keys) and `gold` (references with BSB/KJV/WEB text). A fixed seed, SHA-256 and gold-verse disjointness checks are in `benchmarks/openbible_eval_120.manifest.json` and enforced by the tests.

Reported per run: answers with citation, citations kept per answer, exact-quote / near-quote / repaired / **fabricated** / duplicate rates, **gold recall** (share of gold verses cited with a verified quote), any-gold hit rate, gold precision, mean GRPO reward, with 95% bootstrap CIs.

Caveat: the gold sets come from topic votes that can also feed a retriever, so this benchmark measures **citation faithfulness and grounding**, not retrieval generalisation.

## GRPO reward adapter

`dilemma_citation_eval.grpo_reward.citation_reward` has the TRL signature `reward_func(completions, prompts=None, **kwargs) -> list[float]` and accepts plain-string or chat-format completions.

```python
from trl import GRPOConfig, GRPOTrainer
from dilemma_citation_eval.grpo_reward import citation_reward

trainer = GRPOTrainer(model=..., reward_funcs=[citation_reward], args=GRPOConfig(...), train_dataset=ds)
# optional dataset columns TRL forwards as kwargs:
#   retrieved_refs : list[str]   refs put in the prompt            -> grounding bonus
#   answerable     : bool        False when the context cannot support a quote -> abstention is rewarded
```

For `open-instruct`, wrap `open_instruct_score(prediction, label, query)` in a `VerifierFunction` subclass whose `__call__` returns `VerificationResult(score=open_instruct_score(prediction, label, query))`; `label` may be a JSON string such as `{"retrieved_refs": ["John 3:16"], "answerable": false}`. TRL and open-instruct are not required to import or test this package.

Scoring (all weights in `grpo_reward.CFG`): exact quote of the cited verse earns the most; close paraphrase and repaired references earn partial credit; fabricated citations are penalised more than an uncited answer, so inventing a citation never beats staying silent. Guards stop the usual hacks: quotes under 5 words or covering under 35% of the verse earn only a small credit, duplicate or overlapping citations are penalised, at most 4 citations earn credit, positive reward is capped, over-long citation lists are penalised, and abstaining is rewarded only when `answerable=False`. Per-batch diagnostics (`last_metrics`, `history`, `summary()`): citations kept per answer, uncited rate, exact-quote rate, fabricated rate, duplicate / repaired / grounded / abstain rate, mean reward.

## Pilot results this tooling supports

These are the headline numbers from the Dilemma Labs 370M controlled pilot, reproduced from <https://dilemmalabs.dev/research.html>. Two Olmo 3-architecture 370M models were trained from scratch with identical architecture, seed and token budget (7.995B tokens each); only the data differed. The **anchored** model had a ~3% public-domain Scripture layer; the **twin** control had none. One seed per arm, so treat differences as indicative, not conclusive; the page also reports results that do not favour the hypothesis.

| Probe | Anchored | Twin |
|---|---|---|
| KJV probe-verse loss (lower is better) | **2.02** | 4.21 |
| Locked-test answer loss (base) | **2.18** | 3.54 |
| Held-out raw web text loss (unseen shard) | 3.13 | **3.08** |
| Fabricated citations, locked test, raw | 73.8% | 68.6% |
| Fabricated citations, locked test, after this verifier | **0%** | 0% |

- **Verifier effect:** fabricated citations on the 15-question locked test go from 73.8% to 0% after verification (anchored model). The verifier repaired 105 references and kept 30 of 42 citations; the twin had 140 citations deleted and kept 10 of 51, which is why "kept" and "uncited" counts matter alongside the 0%.
- **Retrieval v2** (hybrid retriever including the open OpenBible topic index): questions with the target verse in the top 10 rose from 33.3% to 60.0% on the locked test (15 questions) and from 36.7% to 66.7% on the 60 paraphrases.
- General ability (ARC, PIQA, HellaSwag, TruthfulQA) was effectively tied at this scale.

**What is and is not in this repository.** The pilot's 15-question locked test and its 60 paraphrases are internal held-out sets and are **not** released; the bundled 120-question benchmark is a separate, public set. The dense/hybrid retriever (retrieval v2) is also not included: this package ships only the lexical BM25 index the verifier needs. Model weights, training data and training recipes are not included.

## Repository layout

```
src/dilemma_citation_eval/   verifier, verse index, BM25 retriever, GRPO reward, eval harness, bundled public-domain texts
benchmarks/                  openbible_eval_120.jsonl + manifest
tests/                       pytest suite (offline, CPU)
DATA_LICENSES.md             licences and required attribution for every bundled text
```

## Licence and attribution

Code: MIT (`LICENSE`). Bible texts: public domain (BSB, KJV, WEB, ASV, YLT); see `DATA_LICENSES.md` for the KJV UK caveat. Benchmark: CC BY 4.0, derived from topic data from **OpenBible.info**; attribution required.

If you use this, please cite the repository and the pilot write-up above.

## Author and contact

Miles Illemann, founder, [Dilemma Labs](https://dilemmalabs.dev). Contact: [miles@dilemmalabs.dev](mailto:miles@dilemmalabs.dev).
