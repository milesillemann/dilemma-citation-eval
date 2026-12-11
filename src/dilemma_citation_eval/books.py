"""Canonical 66-book list: (OSIS code, display name, scrollmapper name, eBible VPL code, aliases)."""
BOOKS = [
("Gen","Genesis","Genesis","GEN"),("Exod","Exodus","Exodus","EXO"),("Lev","Leviticus","Leviticus","LEV"),
("Num","Numbers","Numbers","NUM"),("Deut","Deuteronomy","Deuteronomy","DEU"),("Josh","Joshua","Joshua","JOS"),
("Judg","Judges","Judges","JDG"),("Ruth","Ruth","Ruth","RUT"),("1Sam","1 Samuel","I Samuel","1SA"),
("2Sam","2 Samuel","II Samuel","2SA"),("1Kgs","1 Kings","I Kings","1KI"),("2Kgs","2 Kings","II Kings","2KI"),
("1Chr","1 Chronicles","I Chronicles","1CH"),("2Chr","2 Chronicles","II Chronicles","2CH"),("Ezra","Ezra","Ezra","EZR"),
("Neh","Nehemiah","Nehemiah","NEH"),("Esth","Esther","Esther","EST"),("Job","Job","Job","JOB"),
("Ps","Psalms","Psalms","PSA"),("Prov","Proverbs","Proverbs","PRO"),("Eccl","Ecclesiastes","Ecclesiastes","ECC"),
("Song","Song of Solomon","Song of Solomon","SOL"),("Isa","Isaiah","Isaiah","ISA"),("Jer","Jeremiah","Jeremiah","JER"),
("Lam","Lamentations","Lamentations","LAM"),("Ezek","Ezekiel","Ezekiel","EZE"),("Dan","Daniel","Daniel","DAN"),
("Hos","Hosea","Hosea","HOS"),("Joel","Joel","Joel","JOE"),("Amos","Amos","Amos","AMO"),("Obad","Obadiah","Obadiah","OBA"),
("Jonah","Jonah","Jonah","JON"),("Mic","Micah","Micah","MIC"),("Nah","Nahum","Nahum","NAH"),("Hab","Habakkuk","Habakkuk","HAB"),
("Zeph","Zephaniah","Zephaniah","ZEP"),("Hag","Haggai","Haggai","HAG"),("Zech","Zechariah","Zechariah","ZEC"),
("Mal","Malachi","Malachi","MAL"),("Matt","Matthew","Matthew","MAT"),("Mark","Mark","Mark","MAR"),("Luke","Luke","Luke","LUK"),
("John","John","John","JOH"),("Acts","Acts","Acts","ACT"),("Rom","Romans","Romans","ROM"),("1Cor","1 Corinthians","I Corinthians","1CO"),
("2Cor","2 Corinthians","II Corinthians","2CO"),("Gal","Galatians","Galatians","GAL"),("Eph","Ephesians","Ephesians","EPH"),
("Phil","Philippians","Philippians","PHI"),("Col","Colossians","Colossians","COL"),("1Thess","1 Thessalonians","I Thessalonians","1TH"),
("2Thess","2 Thessalonians","II Thessalonians","2TH"),("1Tim","1 Timothy","I Timothy","1TI"),("2Tim","2 Timothy","II Timothy","2TI"),
("Titus","Titus","Titus","TIT"),("Phlm","Philemon","Philemon","PHM"),("Heb","Hebrews","Hebrews","HEB"),("Jas","James","James","JAM"),
("1Pet","1 Peter","I Peter","1PE"),("2Pet","2 Peter","II Peter","2PE"),("1John","1 John","I John","1JO"),("2John","2 John","II John","2JO"),
("3John","3 John","III John","3JO"),("Jude","Jude","Jude","JUD"),("Rev","Revelation","Revelation of John","REV"),
]
OSIS = [b[0] for b in BOOKS]
NAME = {b[0]: b[1] for b in BOOKS}
FROM_SM = {b[2]: b[0] for b in BOOKS}
FROM_VPL = {b[3]: b[0] for b in BOOKS}
ORDER = {b[0]: i for i, b in enumerate(BOOKS)}

def parse_ref(ref):
    """'Matt.5.44' or 'Matt.5.44-Matt.5.46' -> list of (book,ch,vs) keys (single-chapter ranges only)."""
    if "-" in ref:
        a, b = ref.split("-", 1)
        ab, ac, av = a.split(".")
        bb, bc, bv = b.split(".")
        if ab == bb and ac == bc:
            return [f"{ab}.{ac}.{v}" for v in range(int(av), int(bv) + 1)]
        return [a]  # cross-chapter range: keep first verse only
    return [ref]

def display(key):
    b, c, v = key.split(".")
    return f"{NAME[b]} {c}:{v}"
