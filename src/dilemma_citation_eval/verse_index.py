"""Verse index: parse references (books, abbreviations, ranges, comma lists) and return exact text in a chosen translation.
Allowed translations: BSB (primary), KJV, WEB, ASV, YLT.  Only public-domain translations are bundled.
  python -m dilemma_citation_eval.verse_index "John 3:16-18" "1 Cor 13:4,7" "Ps 23"      (default BSB; prefix a translation name to change)
"""
import os, re, sys, gzip
from .books import BOOKS, NAME, ORDER   # (osis, display, scrollmapper, vpl)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")   # <TR>.tsv.gz, one 'OSIS.key<TAB>verse text' line per verse
TRANSLATIONS = ("BSB", "KJV", "WEB", "ASV", "YLT")
PRIMARY = "BSB"

_bibles = {}
def bible(tr=PRIMARY):
    tr = tr.upper()
    if tr not in TRANSLATIONS: raise ValueError(f"translation {tr} not supported (allowed: {TRANSLATIONS})")
    if tr not in _bibles:
        d = {}
        with gzip.open(os.path.join(DATA, f"{tr}.tsv.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                k, t = line.rstrip("\n").split("\t", 1); d[k] = t
        _bibles[tr] = d
    return _bibles[tr]

# ---- book-name table: full names, common abbreviations, spoken variants
_ALIAS = {
 "Gen": "gen ge gn genesis", "Exod": "exod exo ex exodus", "Lev": "lev le lv leviticus", "Num": "num nu nm nb numbers",
 "Deut": "deut deu dt de deuteronomy", "Josh": "josh jos jsh joshua", "Judg": "judg jdg jg jdgs judges", "Ruth": "ruth rth ru",
 "1Sam": "1 samuel|1 sam|1sam|1sa|1 sm|i samuel|i sam|first samuel", "2Sam": "2 samuel|2 sam|2sam|2sa|2 sm|ii samuel|ii sam|second samuel",
 "1Kgs": "1 kings|1 kgs|1kgs|1 ki|1ki|i kings|first kings", "2Kgs": "2 kings|2 kgs|2kgs|2 ki|2ki|ii kings|second kings",
 "1Chr": "1 chronicles|1 chron|1 chr|1chr|1 ch|i chronicles|first chronicles", "2Chr": "2 chronicles|2 chron|2 chr|2chr|2 ch|ii chronicles|second chronicles",
 "Ezra": "ezra ezr", "Neh": "neh ne nehemiah", "Esth": "esth est es esther", "Job": "job jb",
 "Ps": "ps psa psalm psalms pslm pss", "Prov": "prov pro prv pr proverbs", "Eccl": "eccl ecc ec qoh ecclesiastes",
 "Song": "song song of solomon|song of songs|sos|so|canticles|sg", "Isa": "isa is isaiah", "Jer": "jer je jr jeremiah",
 "Lam": "lam la lamentations", "Ezek": "ezek eze ezk ezekiel", "Dan": "dan da dn daniel", "Hos": "hos ho hosea",
 "Joel": "joel jl", "Amos": "amos am", "Obad": "obad ob obadiah", "Jonah": "jonah jon jnh", "Mic": "mic mi micah",
 "Nah": "nah na nahum", "Hab": "hab hb habakkuk", "Zeph": "zeph zep zp zephaniah", "Hag": "hag hg haggai",
 "Zech": "zech zec zc zechariah", "Mal": "mal ml malachi", "Matt": "matt mat mt matthew", "Mark": "mark mrk mar mk mr",
 "Luke": "luke luk lk", "John": "john joh jhn jn", "Acts": "acts act ac", "Rom": "rom ro rm romans",
 "1Cor": "1 corinthians|1 cor|1cor|1 co|1co|i corinthians|i cor|first corinthians", "2Cor": "2 corinthians|2 cor|2cor|2 co|2co|ii corinthians|ii cor|second corinthians",
 "Gal": "gal ga galatians", "Eph": "eph ephes ephesians", "Phil": "phil php pp philippians", "Col": "col co colossians",
 "1Thess": "1 thessalonians|1 thess|1thess|1 th|1th|i thessalonians|first thessalonians", "2Thess": "2 thessalonians|2 thess|2thess|2 th|2th|ii thessalonians|second thessalonians",
 "1Tim": "1 timothy|1 tim|1tim|1 ti|1ti|i timothy|first timothy", "2Tim": "2 timothy|2 tim|2tim|2 ti|2ti|ii timothy|second timothy",
 "Titus": "titus tit ti", "Phlm": "philemon phlm phm", "Heb": "heb hebrews", "Jas": "james jas jm",
 "1Pet": "1 peter|1 pet|1pet|1 pe|1pe|1 pt|i peter|first peter", "2Pet": "2 peter|2 pet|2pet|2 pe|2pe|2 pt|ii peter|second peter",
 "1John": "1 john|1john|1 jn|1jn|1 jo|i john|first john", "2John": "2 john|2john|2 jn|2jn|ii john|second john", "3John": "3 john|3john|3 jn|3jn|iii john|third john",
 "Jude": "jude jud", "Rev": "rev re revelation revelations rv apocalypse",
}
NAMES = {}
for osis, disp, sm, vpl in BOOKS:
    for n in (osis, disp, sm, disp.replace(" ", ""), vpl):
        NAMES[n.lower()] = osis
for osis, spec in _ALIAS.items():
    parts = spec.split("|") if "|" in spec else spec.split()
    for p in parts:
        NAMES[p.strip().lower()] = osis
# ambiguity: bare "co", "ti", "th", "so" etc. only resolve via the table above (unnumbered: Col/..., fine)
NAMES.pop("co", None); NAMES["col"] = "Col"

_CH_SIZE = {}   # (osis,ch) -> max verse (from KJV)
_BOOK_CH = {}
def _build_sizes():
    for k in bible("KJV"):
        b, c, v = k.split("."); c = int(c); v = int(v)
        _CH_SIZE[(b, c)] = max(_CH_SIZE.get((b, c), 0), v); _BOOK_CH[b] = max(_BOOK_CH.get(b, 0), c)
_build_sizes()

BOOK_PAT = r"(?:[1-3]|I{1,3}|First|Second|Third)?\s?\.?\s?[A-Za-z]+(?:\s+of\s+[A-Za-z]+)?\.?"
REF_PAT = re.compile(rf"(?P<book>(?:(?:[1-3]|I{{1,3}})\s*\.?\s*)?[A-Za-z][A-Za-z]+(?:\s+of\s+(?:Solomon|Songs|John))?)\.?\s*(?P<ch>\d{{1,3}})(?:\s*[:.]\s*(?P<v1>\d{{1,3}})(?:\s*[-–—]\s*(?:(?P<c2>\d{{1,3}})\s*[:.]\s*)?(?P<v2>\d{{1,3}}))?(?P<more>(?:\s*,\s*\d{{1,3}}(?:\s*[-–—]\s*\d{{1,3}})?)*))?")

def resolve_book(name):
    n = re.sub(r"\s+", " ", name.strip().lower().replace(".", ""))
    n = re.sub(r"^([1-3])(?=[a-z])", r"\1 ", n) if n[:2] not in NAMES and n not in NAMES else n
    if n in NAMES: return NAMES[n]
    n2 = n.replace(" ", "")
    if n2 in NAMES: return NAMES[n2]
    return None

def parse_ref(ref):
    """Return list of verse keys (OSIS 'John.3.16'). Handles 'John 3:16-18', 'Matt 5:3,5,7-9', 'John 3:16-4:2', whole chapter 'Ps 23'.
    Raises ValueError if the book is unknown or chapter/verse is outside the canon (so callers can detect fabricated references)."""
    ref = ref.strip().rstrip(".,;")
    ms = re.fullmatch(r"(.+?)\s+(\d{1,3})(?:\s*[-–—]\s*(\d{1,3}))?", ref)      # single-chapter books: 'Jude 3', 'Jude 3-5'
    if ms and resolve_book(ms.group(1)) in ("Obad", "Phlm", "2John", "3John", "Jude"):
        ref = f"{ms.group(1)} 1:{ms.group(2)}" + (f"-{ms.group(3)}" if ms.group(3) else "")
    m = REF_PAT.fullmatch(ref)
    if not m: raise ValueError(f"unparseable reference: {ref!r}")
    b = resolve_book(m["book"])
    if not b: raise ValueError(f"unknown book: {m['book']!r}")
    c = int(m["ch"])
    if not (1 <= c <= _BOOK_CH[b]): raise ValueError(f"{NAME[b]} has no chapter {c}")
    if m["v1"] is None:
        return [f"{b}.{c}.{v}" for v in range(1, _CH_SIZE[(b, c)] + 1)]
    v1 = int(m["v1"]); keys = []
    if m["v2"] is not None:
        c2 = int(m["c2"] or c); v2 = int(m["v2"])
        if c2 == c:
            if v2 < v1: raise ValueError("backwards range")
            keys = [f"{b}.{c}.{v}" for v in range(v1, v2 + 1)]
        else:
            if c2 < c or c2 > _BOOK_CH[b]: raise ValueError("bad chapter range")
            keys = [f"{b}.{c}.{v}" for v in range(v1, _CH_SIZE[(b, c)] + 1)]
            for cc in range(c + 1, c2): keys += [f"{b}.{cc}.{v}" for v in range(1, _CH_SIZE[(b, cc)] + 1)]
            keys += [f"{b}.{c2}.{v}" for v in range(1, v2 + 1)]
    else:
        keys = [f"{b}.{c}.{v1}"]
    for extra in re.findall(r"(\d{1,3})(?:\s*[-–—]\s*(\d{1,3}))?", m["more"] or ""):
        a = int(extra[0]); z = int(extra[1] or extra[0]); keys += [f"{b}.{c}.{v}" for v in range(a, z + 1)]
    kj = bible("KJV")
    bad = [k for k in keys if k not in kj and not (k.split(".")[1:] and False)]
    # verse must exist in at least one supported translation
    allk = set().union(*(bible(t).keys() for t in ("KJV", "BSB", "WEB")))
    bad = [k for k in keys if k not in allk]
    if bad: raise ValueError(f"no such verse: {bad[0]}")
    return keys

def display(key):
    b, c, v = key.split("."); return f"{NAME[b]} {c}:{v}"

def format_ref(keys):
    """['John.3.16','John.3.17','John.3.18'] -> 'John 3:16-18' (same chapter, contiguous) else joined."""
    if not keys: return ""
    groups = []; cur = [keys[0]]
    for k in keys[1:]:
        pb, pc, pv = cur[-1].split("."); b, c, v = k.split(".")
        if (b, c) == (pb, pc) and int(v) == int(pv) + 1: cur.append(k)
        else: groups.append(cur); cur = [k]
    groups.append(cur)
    out = []
    for g in groups:
        a = display(g[0]);
        out.append(a if len(g) == 1 else f"{a}-{g[-1].split('.')[2]}" if g[0].split(".")[:2] == g[-1].split(".")[:2] else f"{a}-{display(g[-1])}")
    return "; ".join(out)

def verse(key, tr=PRIMARY):
    bb = bible(tr)
    if key not in bb: raise KeyError(f"{key} not in {tr}")
    return bb[key]

def lookup(ref, tr=PRIMARY):
    """Exact text for a reference string in translation tr. Missing verses in a given translation raise KeyError."""
    keys = parse_ref(ref)
    return " ".join(verse(k, tr) for k in keys)

def exists(ref, tr="KJV"):
    try:
        bb = bible(tr); return all(k in bb for k in parse_ref(ref))
    except (ValueError, KeyError):
        return False

if __name__ == "__main__":
    a = sys.argv[1:]; tr = PRIMARY
    if a and a[0].upper() in TRANSLATIONS: tr = a.pop(0).upper()
    for r in a:
        try: print(f"{format_ref(parse_ref(r))} ({tr}): {lookup(r, tr)}")
        except Exception as e: print(f"{r}: ERROR {e}")
