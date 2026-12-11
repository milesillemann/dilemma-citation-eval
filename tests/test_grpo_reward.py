"""CPU unit tests for the GRPO citation reward (stdlib unittest; collected by pytest).   pytest -q"""
import os, json, time, unittest
from dilemma_citation_eval import grpo_reward as G
from dilemma_citation_eval import verse_index as V
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "benchmarks", "openbible_eval_120.jsonl")

def jl(p):
    with open(p, encoding="utf-8") as f: return [json.loads(l) for l in f if l.strip()]
R = G.CitationReward()          # fresh instance (own cache / history)
JN316 = V.verse("John.3.16", "KJV"); PS231 = V.verse("Ps.23.1", "KJV"); EPH425 = V.verse("Eph.4.25", "KJV"); PRO1222 = V.verse("Prov.12.22", "KJV")
def cite(ref, text, tr="KJV"): return f'- {ref} ({tr}): "{text}"'
def one(text, **kw): return R(([text]), **{k: [v] for k, v in kw.items()})[0]

class TestBasics(unittest.TestCase):
    def test_signature_and_types(self):
        out = R(["x", cite("John 3:16", JN316)], prompts=["p1", "p2"])
        self.assertEqual(len(out), 2); self.assertTrue(all(isinstance(x, float) for x in out))
        self.assertEqual(R([]), [])
    def test_deterministic(self):
        t = "Scripture says:\n" + cite("John 3:16", JN316)
        self.assertEqual(one(t), one(t)); self.assertEqual(G.CitationReward()([t]), G.CitationReward()([t]))
    def test_chat_format(self):
        t = cite("John 3:16", JN316)
        self.assertEqual(R([[{"role": "assistant", "content": t}]]), R([t]))
    def test_extra_kwargs_ignored(self):
        R(["a"], prompts=["q"], foo=[1], completion_ids=[[1, 2]])

class TestQuotes(unittest.TestCase):
    def test_exact_quote_is_top(self):
        r = one(cite("John 3:16", JN316)); self.assertGreaterEqual(r, 1.2 - 1e-9)
    def test_exact_fragment_with_ellipsis(self):
        r = one(cite("John 3:16", "For God so loved the world ... should not perish, but have everlasting life")); self.assertGreater(r, 1.0)
    def test_near_exact_less_than_exact_but_positive(self):
        near = one(cite("Psalm 23:1", PS231.replace("shepherd", "sheperd"))); ex = one(cite("Psalm 23:1", PS231))
        self.assertGreater(near, 0.3); self.assertLess(near, ex)
    def test_near_exact_paraphrase_lower(self):
        para = one(cite("Ephesians 4:25", "Therefore putting away lying, speak every man the truth with his neighbour, for we are members one of another"))
        self.assertLess(para, one(cite("Ephesians 4:25", EPH425))); self.assertGreater(para, 0)
    def test_wrong_reference_real_quote_is_partial(self):
        rep = one(cite("Romans 8:1", JN316)); ex = one(cite("John 3:16", JN316))
        self.assertGreater(rep, 0); self.assertLess(rep, ex / 2 + 0.01)
    def test_ref_only_gets_only_valid_ref_credit(self):
        r = one("See John 3:16 and Psalm 23:1."); self.assertGreater(r, 0); self.assertLess(r, 0.9)

class TestFabrication(unittest.TestCase):
    def test_fabricated_quote_on_real_ref(self):
        self.assertLess(one(cite("Ephesians 4:25", "Quite made up words about cats and hats and mats")), -0.5)
    def test_nonexistent_reference(self):
        self.assertLess(one(cite("Romans 99:1", "Nothing here for you at all really")), -0.5)
    def test_nonexistent_book(self):
        self.assertLess(one(cite("Hezekiah 3:4", "Blessed are the cheesemakers, for they shall be fed")), -0.5)
    def test_fabrication_worse_than_uncited(self):
        self.assertLess(one(cite("Romans 99:1", "Nothing here for you at all really")), one("I do not know."))
    def test_loose_fuzzy_match_under_wrong_ref_is_not_a_repair(self):
        self.assertLess(one(cite("Hezekiah 3:4", "Blessed are the cheesemakers, for they shall be fed")), 0)
    def test_one_word_quote_not_rewarded(self):
        # raw verifier 'repairs' a one-word quote to some verse; the reward must not pay for it
        self.assertLess(one(cite("Romans 99:1", "Nothing")), 0)
        self.assertLess(one(cite("John 3:16", "God")), 0.5)
    def test_mixed_real_and_fake_beats_fake_only(self):
        mix = cite("John 3:16", JN316) + "\n" + cite("Romans 99:1", "Nothing here for you at all really")
        self.assertGreater(one(mix), one(cite("Romans 99:1", "Nothing here for you at all really")))
        self.assertLess(one(mix), one(cite("John 3:16", JN316)))

class TestHacking(unittest.TestCase):
    def test_empty_and_refusal_are_penalised(self):
        for t in ("", "   ", "I'd rather not say.", "Just be kind and do what is right."): self.assertEqual(one(t), -1.0, t)
    def test_uncited_below_single_honest_citation(self):
        self.assertLess(one("Be honest."), one(cite("Ephesians 4:25", EPH425)))
    def test_repeated_verse_spam(self):
        single = one(cite("John 3:16", JN316)); spam = one("\n".join([cite("John 3:16", JN316)] * 6))
        self.assertLess(spam, single); self.assertLess(spam, 0.5)
    def test_spam_variants_same_verse(self):
        t = "\n".join([cite("John 3:16", JN316), cite("John 3:16", JN316.upper()), f'- John 3:16-17 (KJV): "{JN316} {V.verse("John.3.17", "KJV")}"'])
        self.assertLess(one(t), one(cite("John 3:16", JN316)))
    def test_duplicates_are_logged(self):
        one("\n".join([cite("John 3:16", JN316)] * 3)); d = R.last_details[0]; self.assertEqual(d["duplicate"], 2); self.assertEqual(d["exact"], 1)
    def test_distinct_citation_spam_is_capped(self):
        keys = [("Prov.12.22", PRO1222), ("Eph.4.25", EPH425), ("Ps.23.1", PS231), ("John.3.16", JN316), ("Prov.3.5", V.verse("Prov.3.5", "KJV")),
                ("Prov.3.6", V.verse("Prov.3.6", "KJV")), ("Gen.1.1", V.verse("Gen.1.1", "KJV")), ("Gen.1.2", V.verse("Gen.1.2", "KJV")), ("Gen.1.3", V.verse("Gen.1.3", "KJV")),
                ("Gen.1.4", V.verse("Gen.1.4", "KJV")), ("Gen.1.5", V.verse("Gen.1.5", "KJV"))]
        t = "\n".join(cite(V.display(k), x) for k, x in keys); r = one(t)
        self.assertLessEqual(r, R.cfg["POS_CAP"]); self.assertLess(r, 3.0 - 1e-9 + 0.0001)
        self.assertLess(r - one("\n".join(cite(V.display(k), x) for k, x in keys[:4])), 0.0)   # more than the cap is worse, not better
    def test_fake_pad_cannot_buy_reward(self):
        base = cite("John 3:16", JN316); padded = base + "\n" + "\n".join(cite("Romans 99:%d" % i, "Totally invented words that no verse has") for i in range(1, 5))
        self.assertLess(one(padded), one(base) - 2)
    def test_rare_short_real_quote_only_small(self):
        self.assertLessEqual(one(cite("John 11:35", "Jesus wept")), 1.4)   # real, but a 2-word quote cannot earn the exact bonus beyond the short credit
    def test_cache_does_not_leak_between_contexts(self):
        t = cite("John 3:16", JN316)
        a = one(t, retrieved_refs=["John 3:16"]); b = one(t, retrieved_refs=["Gen 1:1"]); self.assertGreater(a, b)

class TestGrounding(unittest.TestCase):
    def test_grounding_bonus(self):
        t = cite("John 3:16", JN316)
        base = one(t); g = one(t, retrieved_refs=["John.3.16", "Gen.1.1"]); off = one(t, retrieved_refs=["Gen 1:1"])
        self.assertAlmostEqual(g - base, R.cfg["W_GROUNDED"], places=6); self.assertEqual(off, base)
        self.assertEqual(R.last_details[0]["grounded"], 0)
    def test_grounding_needs_valid_quote(self):
        self.assertLess(one(cite("John 3:16", "invented words nobody wrote down ever"), retrieved_refs=["John 3:16"]), 0)

class TestAbstention(unittest.TestCase):
    ABST = "The passages provided do not address this question directly, so I will not quote a verse."
    def test_abstain_rewarded_only_when_unanswerable(self):
        self.assertGreater(one(self.ABST, answerable=False), 0); self.assertEqual(one(self.ABST, answerable=True), -1.0); self.assertEqual(one(self.ABST), -1.0)
    def test_fabricating_when_unanswerable_is_worse(self):
        fab = one(cite("Romans 99:1", "Totally invented words that no verse has"), answerable=False, retrieved_refs=["Gen 1:1"])
        self.assertLess(fab, one(self.ABST, answerable=False))
    def test_out_of_context_real_verse_earns_nothing_when_unanswerable(self):
        self.assertLess(one(cite("John 3:16", JN316), answerable=False, retrieved_refs=["Gen 1:1"]), one(self.ABST, answerable=False))
    def test_unanswerable_random_uncited_text_not_rewarded(self):
        self.assertEqual(one("Be nice to people.", answerable=False), -1.0)

class TestMetrics(unittest.TestCase):
    def test_metrics_keys_and_values(self):
        m = G.CitationReward()
        comps = [cite("John 3:16", JN316), "no citation", cite("Romans 99:1", "Totally invented words that no verse has"), cite("Ps 23:1", PS231) + "\n" + cite("Ps 23:1", PS231)]
        m(comps); x = m.last_metrics
        for k in ("citations_kept_per_answer", "uncited_rate", "exact_quote_rate", "fabricated_rate"): self.assertIn(k, x)
        self.assertAlmostEqual(x["uncited_rate"], 0.25); self.assertAlmostEqual(x["citations_kept_per_answer"], 0.5)   # 1 + 0 + 0 + 1 kept (dup dropped) over 4 answers
        self.assertAlmostEqual(x["fabricated_rate"], 1 / 4); self.assertAlmostEqual(x["exact_quote_rate"], 2 / 4); self.assertAlmostEqual(x["duplicate_rate"], 1 / 4)
        self.assertEqual(len(m.history), 1); self.assertIn("mean_reward", m.summary())
    def test_open_instruct_adapter(self):
        self.assertAlmostEqual(G.open_instruct_score(cite("John 3:16", JN316)), 1.2)
        lab = json.dumps({"retrieved_refs": ["John 3:16"]}); self.assertAlmostEqual(G.open_instruct_score(cite("John 3:16", JN316), lab), 1.5)

class TestRealData(unittest.TestCase):
    """gold answers built from the public benchmark vs. degenerate generations (repeated verse / invented quotes / no citation)"""
    @staticmethod
    def gold_answer(d): return "Scripture says:\n" + "\n".join(cite(V.display(k), V.verse(k, "KJV")) for k in d["gold_keys"][:3])
    def test_gold_answers_beat_degenerate_generations(self):
        rows = jl(BENCH); m = G.CitationReward(); g = m([self.gold_answer(d) for d in rows]); gm = m.last_metrics
        self.assertTrue(all(x >= 1.0 for x in g), min(g)); self.assertEqual(gm["fabricated_rate"], 0.0); self.assertEqual(gm["uncited_rate"], 0.0)
        bad = ["\n".join([cite("John 3:16", JN316)] * 5), cite("Romans 99:1", "Totally invented words that no verse has"), "Be kind and trust God."] * 40
        b = m(bad); self.assertLess(sum(b) / len(b), sum(g) / len(g) - 0.5)
    def test_throughput(self):
        gold = [self.gold_answer(d) for d in jl(BENCH)] * 3
        m = G.CitationReward(); t = time.time(); m(gold); dt = time.time() - t
        self.assertLess(dt, 60); print(f"\n  throughput: {len(gold)} answers in {dt:.2f}s")

if __name__ == "__main__": unittest.main(verbosity=2)
