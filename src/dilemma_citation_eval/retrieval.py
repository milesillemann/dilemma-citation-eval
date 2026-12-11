"""BM25 verse index (own implementation, numpy only).  Index unit = one verse.  BM25 indexes KJV+BSB+WEB text together (wider vocabulary: 'lying' / 'falsehood' / 'deceit').
The verifier only needs this lexical index to find candidate verses for fuzzy quote matching; no dense model or network access is used."""
import re, math
import numpy as np
from . import verse_index as V
STOP = set("a an the and or but of to in on at for with by from as is are was were be been being it its this that these those he she they them his her their you your we our i me my not no nor so if then than which who whom whose what when where why how do does did done have has had will shall would should can could may might must unto upon into also thee thou thy thine ye hath doth shalt".split())

def _stem(w):
    for suf in ("ing", "edly", "ed", "es", "s", "eth", "est", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 3: return w[: -len(suf)]
    return w
def tok(s):
    return [_stem(w) for w in re.findall(r"[a-z']+", s.lower().replace("’", "'")) if w not in STOP and len(w) > 1]

class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b; self.N = len(docs); self.post = {}; self.dl = np.zeros(self.N)
        for i, d in enumerate(docs):
            t = tok(d); self.dl[i] = len(t)
            tf = {}
            for w in t: tf[w] = tf.get(w, 0) + 1
            for w, c in tf.items(): self.post.setdefault(w, []).append((i, c))
        self.avg = self.dl.mean()
        self.post = {w: (np.array([p[0] for p in l]), np.array([p[1] for p in l], float)) for w, l in self.post.items()}
    def scores(self, q):
        s = np.zeros(self.N)
        for w in set(tok(q)):
            if w not in self.post: continue
            ids, tf = self.post[w]; df = len(ids)
            idf = math.log(1 + (self.N - df + .5) / (df + .5))
            s[ids] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.dl[ids] / self.avg))
        return s


class Retriever:
    """Lexical (BM25) verse retriever. `use_dense` is accepted for API compatibility and must be False."""
    def __init__(self, use_dense=False):
        if use_dense: raise NotImplementedError("dense retrieval is not part of this release")
        kj, bs, wb = V.bible("KJV"), V.bible("BSB"), V.bible("WEB")
        self.keys = list(kj.keys())
        self.keys += [k for k in bs if k not in kj]
        self.keyidx = {k: i for i, k in enumerate(self.keys)}
        self.text = {tr: [V.bible(tr).get(k, kj.get(k, "")) for k in self.keys] for tr in ("KJV", "BSB", "WEB")}
        self.bm25 = BM25([" ".join(self.text[t][i] for t in ("KJV", "BSB", "WEB")) for i in range(len(self.keys))])
    def search(self, q, k=10):
        """Returns [(key, score)] of the top-k BM25 verses."""
        s = self.bm25.scores(q); idx = np.argsort(-s)[:k]; return [(self.keys[i], float(s[i])) for i in idx]
