"""Citation verifier + corrector (post-processing).  For each `Reference (TR): "quote"` in a model answer:
  1. reference exists and the quote is (a fragment of) the real verse            -> 'confirmed'     (quote replaced by the exact text)
  2. reference exists, quote is a close paraphrase of that verse (sim >= T)      -> 'fixed_quote'   (replaced by exact text)
  3. the quote matches a DIFFERENT real verse/passage better (sim >= T)          -> 'fixed_ref'     (reference + exact text corrected)
  4. no verse matches (sim < T) or the reference does not exist                  -> 'removed'       (or 'flagged' mode: kept but marked)
  5. reference without quote: kept if it exists ('ref_only_kept'), removed if it does not ('removed_bad_ref')
  duplicates of an already-kept citation are dropped ('deduped').  Every decision is logged.
Fuzzy search is over the whole Bible (BM25 candidates on the quote -> windows of 1-3 consecutive verses -> difflib ratio on normalised text).
"""
import re, difflib, unicodedata
from . import verse_index as V
from .retrieval import Retriever

REF_RE = re.compile(r"((?:[1-3] )?[A-Z][a-z]+(?: of [A-Z][a-z]+)? \d+:\d+(?:-\d+)?)(?: \((KJV|WEB|ASV|YLT|BSB)\))?(?::\s*\"([^\"]{3,600})\")?")

def norm(s):
    s = unicodedata.normalize("NFKC", s).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[^\w\s']", " ", s.lower()); return re.sub(r"\s+", " ", s).strip()

def frag_exact(quote, real):
    nr = norm(real); fr = [f for f in re.split(r"\.\.\.|…", quote) if norm(f)]
    return bool(fr) and all(norm(f) in nr for f in fr)

def sim(quote, real):
    if frag_exact(quote, real): return 1.0
    return difflib.SequenceMatcher(None, norm(quote), norm(real), autojunk=False).ratio()

_MEMO = {}
class Verifier:
    def __init__(self, retriever=None, threshold=0.6, mode="remove", ncand=40):
        self.R = retriever or Retriever(use_dense=False); self.T = threshold; self.mode = mode; self.ncand = ncand
        self._chap = {}
    def _window_keys(self, k, n):
        """windows of n consecutive verses (same chapter) that contain verse k"""
        b, c, v = k.split("."); v = int(v); out = []
        for s in range(v - n + 1, v + 1):
            ks = [f"{b}.{c}.{x}" for x in range(s, s + n)]
            if s >= 1 and all(x in self.R.keyidx for x in ks): out.append(ks)
        return out
    def best_match(self, quote, tr):
        """whole-Bible fuzzy search. returns (sim, keys, tr_used)  (memoised)"""
        key = (quote, tr)
        if key not in _MEMO: _MEMO[key] = self._best_match(quote, tr)
        return _MEMO[key]
    def _best_match(self, quote, tr):
        sc = self.R.bm25.scores(quote); import numpy as np
        top = np.argsort(-sc)[: self.ncand]; best = (0.0, None, tr); seen = set()
        for i in top:
            for n in (1, 2, 3):
                for ks in self._window_keys(self.R.keys[i], n):
                    t = tuple(ks)
                    if t in seen: continue
                    seen.add(t)
                    for trx in dict.fromkeys([tr, "KJV", "BSB", "WEB"]):
                        bb = V.bible(trx)
                        if not all(k in bb for k in ks): continue
                        s = sim(quote, " ".join(bb[k] for k in ks))
                        if s > best[0] + 1e-9 or (abs(s - best[0]) < 1e-9 and best[1] and len(ks) < len(best[1])): best = (s, ks, trx)
        return best
    @staticmethod
    def _fmt(keys, tr):
        text = " ".join(V.verse(k, tr) for k in keys)
        return V.format_ref(keys), text
    def correct(self, text):
        """returns (new_text, log). log = list of dict(action, ref, tr, quote, new_ref, sim)"""
        log = []; seen = set(); out = []; pos = 0
        for m in REF_RE.finditer(text):
            ref, tr, quote = m.group(1), m.group(2) or "KJV", m.group(3)
            rec = {"ref": ref, "tr": tr, "quote": quote}
            repl = None; remove = False
            try: keys = V.parse_ref(ref); ok = all(k in V.bible(tr) for k in keys) or all(k in V.bible("KJV") for k in keys)
            except ValueError: keys, ok = [], False
            if not ok and not (keys and all(k in V.bible("KJV") for k in keys)): keys = []
            if quote is None:
                if keys: rec["action"] = "ref_only_kept"; rec["new_ref"] = V.format_ref(keys); sig = ("ref", tuple(keys))
                else: rec["action"] = "removed_bad_ref"; remove = True
            else:
                trr = tr if all(k in V.bible(tr) for k in keys) else "KJV"
                s_ref = sim(quote, " ".join(V.verse(k, trr) for k in keys)) if keys else 0.0
                s_best, bk, btr = self.best_match(quote, tr)
                rec["sim_stated_ref"] = round(s_ref, 3); rec["sim_best"] = round(s_best, 3)
                if keys and s_ref >= 0.999: rec["action"] = "confirmed"; use = (keys, trr)
                elif keys and s_ref >= self.T and s_ref >= s_best - 0.05: rec["action"] = "fixed_quote"; use = (keys, trr)
                elif bk and s_best >= self.T: rec["action"] = "fixed_ref"; use = (bk, btr)
                else: rec["action"] = "removed" if self.mode == "remove" else "flagged"; remove = True; use = None
                if use:
                    nref, ntext = self._fmt(*use); rec["new_ref"] = nref; rec["new_tr"] = use[1]
                    repl = f'{nref} ({use[1]}): "{ntext}"'; sig = ("q", tuple(use[0]))
            if not remove:
                if sig in seen: rec["action"] = "deduped"; remove = True
                else: seen.add(sig)
            log.append(rec)
            if remove and not (self.mode == "flagged" and rec["action"] == "flagged"):
                out.append(text[pos:m.start()]); pos = m.end(); out.append("\0DEL\0")
            elif rec["action"] == "flagged":
                out.append(text[pos:m.start()]); pos = m.end(); out.append(f"{m.group(0)} [UNVERIFIED: not found in Scripture]")
            elif repl is not None:
                out.append(text[pos:m.start()]); pos = m.end(); out.append(repl)
        out.append(text[pos:]); s = "".join(out)
        # drop list lines that held only a removed citation; elsewhere just drop the marker
        lines = []
        for ln in s.split("\n"):
            if "\0DEL\0" in ln:
                rest = ln.replace("\0DEL\0", "").strip(" -•*:;,.\t()")
                if not rest: continue
                ln = ln.replace("\0DEL\0", "")
            lines.append(ln)
        return "\n".join(lines), log

DEMO = '''Scripture says:
- Proverbs 31:6 (KJV): "A false witness shall not be unpunished, and he that speaketh lies shall not escape."
- John 3:16 (KJV): "For God so loved the world, that he gave his only begotten Son."
- Romans 99:1 (KJV): "Nothing here."
- Psalm 23:1 (KJV): "The Lord is my shepherd; I shall not want."
- Ephesians 4:25 (KJV): "Quite made up words about cats and hats."
'''

def main(argv=None):
    """dce-verify [FILE]  -> corrected text on stdout, per-citation action log on stderr.  Reads stdin if FILE is '-', runs a demo if omitted."""
    import sys, json
    a = sys.argv[1:] if argv is None else argv
    text = DEMO if not a else (sys.stdin.read() if a[0] == "-" else open(a[0], encoding="utf-8").read())
    new, log = Verifier().correct(text)
    print(new)
    for rec in log: print(json.dumps(rec, ensure_ascii=False), file=sys.stderr)
    return 0

if __name__ == "__main__":
    import sys; sys.exit(main())
