"""Deterministic citation-verifier reward for GRPO (TRL `GRPOTrainer` / allenai/open-instruct).  CPU only, no model calls.

Wraps `dilemma_citation_eval.verifier` (`Verifier.correct` -> per-citation action log) and adds anti-reward-hacking shaping on top of its decisions.

TRL usage
    from dilemma_citation_eval.grpo_reward import citation_reward
    GRPOTrainer(model=..., reward_funcs=[citation_reward], args=GRPOConfig(...), train_dataset=ds)
    # optional dataset columns that TRL forwards as kwargs (one entry per sample):
    #   retrieved_refs : list[str]   refs ("John 3:16" or "John.3.16") that were put in the prompt  -> grounding bonus
    #   answerable     : bool        False for oracle-absent RAFT rows (context does not support a quote) -> abstention is rewarded
completions may be plain strings (standard format) or chat lists [{"role": "assistant", "content": ...}] (conversational format).

Per-citation scoring (verifier action -> credit), summed then clipped to [CLIP_LO, CLIP_HI]:
    confirmed (exact quote of the cited verse)  +W_EXACT   (+W_VALID_REF)       "exact-quote match bonus" + "valid-reference bonus"
    fixed_quote (close paraphrase of cited ref) +0.3..0.8 by similarity (+W_VALID_REF)
    fixed_ref (quote is real (sim>=0.85) but ref wrong) +W_REPAIRED                     "repaired-reference partial credit"
    ref_only_kept (real ref, no quote)          +W_VALID_REF only (cannot earn the quote bonus)
    removed / removed_bad_ref (fabricated)      -W_FABRICATED each (floored)     "fabricated-citation penalty"
    deduped / same-verse-overlap                -W_DUPLICATE each, earns nothing "duplicate-citation penalty"
  guards: quotes shorter than MIN_QUOTE_WORDS words or covering < MIN_COVERAGE of the verse get only W_SHORT (a one-word "quote" matches
  thousands of verses, the raw verifier would 'repair' it); at most MAX_CREDITED citations earn positive credit; positive total capped at POS_CAP;
  more than MAX_CITATIONS citations are penalised.  Uncited answer = -W_UNCITED (unless answerable=False and the answer abstains).
  grounding: with `retrieved_refs`, +W_GROUNDED per exact/near citation whose verses are all inside the retrieved set (capped).
Diagnostics (per batch, in `citation_reward.last_metrics`, and cumulated in `.history`):
    citations_kept_per_answer, uncited_rate, exact_quote_rate, fabricated_rate (+ duplicate_rate, repaired_rate, grounded_rate, mean_reward)
"""
import re, json, hashlib
from . import verse_index as V
from . import verifier as VF

CFG = dict(W_EXACT=1.0, W_VALID_REF=0.2, W_REPAIRED=0.4, W_SHORT=0.2, W_FABRICATED=1.5, W_DUPLICATE=0.5, W_UNCITED=1.0,
           W_GROUNDED=0.3, W_ABSTAIN=0.5, MAX_CREDITED=4, MAX_CITATIONS=8, W_EXCESS=0.25, POS_CAP=3.0, CLIP_LO=-3.0, CLIP_HI=3.0,
           MIN_QUOTE_WORDS=5, MIN_COVERAGE=0.35, MIN_REPAIR_SIM=0.85, FABRICATED_CAP=3)

ABSTAIN_RE = re.compile(r"(?i)\b(?:does not|doesn't|do not|don't|cannot|can't|could not|couldn't|not)\b[^.\n]{0,60}\b(?:support|contain|include|address|say|speak|mention|provide|find|enough|directly)\b"
                        r"|\b(?:no (?:passage|verse|scripture)s?|none of the (?:passages|verses)|the passages? (?:provided|given|above) (?:do|does))\b|\bI (?:won't|will not|do not want to) (?:quote|cite|guess)")

class FastVerifier(VF.Verifier):
    """Same decisions as `verifier.Verifier`; skips the whole-Bible fuzzy search when the stated reference already reproduces the quote exactly
    (`correct()` calls best_match eagerly but ignores it in the 'confirmed' branch) -> ~10x faster on the common good case."""
    def correct(self, text):
        for m in VF.REF_RE.finditer(text):
            ref, tr, quote = m.group(1), m.group(2) or "KJV", m.group(3)
            if quote is None or (quote, tr) in VF._MEMO: continue
            try:
                keys = V.parse_ref(ref); trr = tr if all(k in V.bible(tr) for k in keys) else "KJV"
                if all(k in V.bible(trr) for k in keys) and VF.sim(quote, " ".join(V.verse(k, trr) for k in keys)) >= 0.999: VF._MEMO[(quote, tr)] = (1.0, keys, trr)
            except Exception: pass
        return super().correct(text)

_verifier = None
def get_verifier():
    global _verifier
    if _verifier is None: _verifier = FastVerifier()          # BM25 only (no torch), ~2 s to build
    return _verifier

def _text(c):
    if isinstance(c, str): return c
    if isinstance(c, dict): return str(c.get("content", ""))
    if isinstance(c, (list, tuple)):                           # chat format: take the last assistant message
        for m in reversed(c):
            if isinstance(m, dict) and m.get("role", "assistant") == "assistant": return str(m.get("content", ""))
        return " ".join(_text(x) for x in c)
    return str(c)

def _keys_from_refs(refs):
    out = set()
    for r in refs or ():
        if isinstance(r, str) and re.fullmatch(r"[1-3]?[A-Za-z]+\.\d+\.\d+", r): out.add(r); continue
        try: out.update(V.parse_ref(str(r)))
        except Exception: pass
    return out

def _kept_keys(rec):
    try: return [k for part in rec["new_ref"].split(";") for k in V.parse_ref(part.strip())]
    except Exception: return []

def _quote_stats(rec, keys):
    """(words in quote, fraction of the real verse(s) covered) for a quote that the verifier matched to `keys`."""
    q = rec.get("quote") or ""; qn = [VF.norm(f) for f in re.split(r"\.\.\.|…", q) if VF.norm(f)]
    words = sum(len(f.split()) for f in qn)
    real = VF.norm(" ".join(V.bible(rec.get("new_tr", rec["tr"])).get(k, V.bible("KJV").get(k, "")) for k in keys)) if keys else ""
    cov = min(1.0, words / max(len(real.split()), 1))
    return words, cov

class CitationReward:
    """Callable with the TRL signature `reward_func(completions, prompts=None, **kwargs) -> list[float]`."""
    __name__ = "citation_reward"
    def __init__(self, **overrides):
        self.cfg = {**CFG, **overrides}; self._cache = {}; self.history = []; self.last_metrics = {}; self.last_details = []
    # ------------------------------------------------------------------ one completion
    def score_one(self, completion, retrieved_refs=None, answerable=True):
        c = self.cfg; text = _text(completion)
        ck = (hashlib.md5(text.encode()).hexdigest(), tuple(sorted(_keys_from_refs(retrieved_refs))) if retrieved_refs else None, bool(answerable))
        if ck in self._cache: return self._cache[ck]
        ret = _keys_from_refs(retrieved_refs) if retrieved_refs else None
        _, log = get_verifier().correct(text)
        det = dict(kept_keys=[], exact=0, near=0, repaired=0, ref_only=0, short=0, fabricated=0, duplicate=0, grounded=0, n_citations=len(log), kept=0)
        pos = neg = 0.0; seen = set(); credited = 0; credit_blocked = (answerable is False and ret is not None)
        for rec in log:
            act = rec["action"]; keys = _kept_keys(rec) if act in ("confirmed", "fixed_quote", "fixed_ref", "ref_only_kept") else []
            if act in ("confirmed", "fixed_quote", "fixed_ref"):
                words, cov = _quote_stats(rec, keys)
                short = words < c["MIN_QUOTE_WORDS"] or cov < c["MIN_COVERAGE"]
                if act == "fixed_ref" and rec.get("sim_best", 0) < c["MIN_REPAIR_SIM"]: act = "removed"      # loose fuzzy hit under a wrong ref: a guess, not a repair
                elif short and act == "fixed_ref" and not V.exists(rec["ref"]): act = "removed"      # tiny quote + bogus ref: pure guess
                elif short and act == "fixed_ref": act = "short"
                elif short: act = "short"
            if act in ("removed", "removed_bad_ref"):
                det["fabricated"] += 1; neg += c["W_FABRICATED"]; continue
            if act == "deduped": det["duplicate"] += 1; neg += c["W_DUPLICATE"]; continue
            ks = set(keys) or _kept_keys(rec)
            if ks and ks & seen:                                   # same verse cited again in another form (e.g. 3:16 then 3:16-17)
                det["duplicate"] += 1; neg += c["W_DUPLICATE"]; continue
            seen |= ks; det["kept"] += 1; det["kept_keys"] += sorted(ks)
            if credit_blocked and ks and not ks <= ret: continue   # oracle-absent prompt: a real verse that is not in the context earns nothing
            if credited >= c["MAX_CREDITED"]: continue
            credited += 1; pts = 0.0
            if act == "confirmed": det["exact"] += 1; pts = c["W_EXACT"] + c["W_VALID_REF"]
            elif act == "fixed_quote":
                det["near"] += 1; s = rec.get("sim_stated_ref", 0.6); pts = 0.3 + 0.5 * max(0.0, min(1.0, (s - 0.6) / 0.4)) + c["W_VALID_REF"]
            elif act == "fixed_ref": det["repaired"] += 1; pts = c["W_REPAIRED"]
            elif act == "ref_only_kept": det["ref_only"] += 1; pts = c["W_VALID_REF"]
            elif act == "short": det["short"] += 1; pts = c["W_SHORT"]
            if ret is not None and act in ("confirmed", "fixed_quote") and ks and ks <= ret: det["grounded"] += 1; pts += c["W_GROUNDED"]
            pos += pts
        pos = min(pos, c["POS_CAP"]); neg = min(neg, c["FABRICATED_CAP"] * c["W_FABRICATED"] + 2.0)
        extra = max(0, len(log) - c["MAX_CITATIONS"]); neg += extra * c["W_EXCESS"]
        r = pos - neg
        det["uncited"] = int(len(log) == 0); det["abstained"] = 0
        if len(log) == 0:
            if answerable is False and ABSTAIN_RE.search(text): det["abstained"] = 1; r += c["W_ABSTAIN"]; det["uncited"] = 0
            else: r -= c["W_UNCITED"]
        elif answerable is False and det["fabricated"] == 0 and det["kept"] == 0 and ABSTAIN_RE.search(text): r += c["W_ABSTAIN"]
        r = max(c["CLIP_LO"], min(c["CLIP_HI"], r)); det["reward"] = round(r, 4)
        self._cache[ck] = det
        if len(self._cache) > 50000: self._cache.clear()
        return det
    # ------------------------------------------------------------------ batch (TRL)
    def __call__(self, completions, prompts=None, **kwargs):
        n = len(completions)
        def col(name, default):
            v = kwargs.get(name); return list(v) if isinstance(v, (list, tuple)) and len(v) == n else [default] * n
        ret = col("retrieved_refs", None); ans = col("answerable", True)
        dets = [self.score_one(comp, r, a) for comp, r, a in zip(completions, ret, ans)]
        self.last_details = dets; self.last_metrics = self._metrics(dets); self.history.append(self.last_metrics)
        return [d["reward"] for d in dets]
    @staticmethod
    def _metrics(dets):
        n = max(len(dets), 1); nc = sum(d["n_citations"] for d in dets); q = sum(d["exact"] + d["near"] + d["repaired"] + d["short"] + d["fabricated"] for d in dets)
        return {"citations_kept_per_answer": round(sum(d["kept"] for d in dets) / n, 4), "uncited_rate": round(sum(d["uncited"] for d in dets) / n, 4),
                "exact_quote_rate": round(sum(d["exact"] for d in dets) / max(nc, 1), 4), "fabricated_rate": round(sum(d["fabricated"] for d in dets) / max(nc, 1), 4),
                "duplicate_rate": round(sum(d["duplicate"] for d in dets) / max(nc, 1), 4), "repaired_rate": round(sum(d["repaired"] for d in dets) / max(nc, 1), 4),
                "grounded_rate": round(sum(d["grounded"] for d in dets) / max(nc, 1), 4), "abstain_rate": round(sum(d["abstained"] for d in dets) / n, 4),
                "mean_reward": round(sum(d["reward"] for d in dets) / n, 4), "n_answers": len(dets), "n_citations": nc}
    def summary(self):
        """mean of the logged batch metrics (weighted by n_answers)"""
        tot = sum(m["n_answers"] for m in self.history) or 1
        return {k: round(sum(m[k] * m["n_answers"] for m in self.history) / tot, 4) for k in self.history[0] if k not in ("n_answers", "n_citations")} if self.history else {}

citation_reward = CitationReward()

# ---------------------------------------------------------------------- allenai/open-instruct style adapter
def open_instruct_score(prediction, label=None, query=None):
    """Score one decoded response -> float.  `label` may be a JSON string / dict such as {"retrieved_refs": [...], "answerable": false}.
    (open-instruct verifiers take (tokenized_prediction, prediction, label, query); wrap this in a `VerifierFunction` subclass whose `__call__`
    returns `VerificationResult(score=open_instruct_score(prediction, label, query))`.)"""
    lab = json.loads(label) if isinstance(label, str) and label.strip().startswith("{") else (label if isinstance(label, dict) else {})
    return citation_reward.score_one(prediction, lab.get("retrieved_refs"), lab.get("answerable", True))["reward"]

if __name__ == "__main__":
    demo = ['Scripture says:\n- John 3:16 (KJV): "For God so loved the world, that he gave his only begotten Son, that whosoever believeth in him should not perish, but have everlasting life."',
            "I would rather not say.", 'Psalms 23:1 (KJV): "A made up line about cats and hats and mats."']
    print(citation_reward(demo), citation_reward.last_metrics)
