"""Player-name normalisation for entity resolution.

Deliberately transparent. Every transformation is a rule an analyst can read,
predict and argue with -- there is no learned matcher here. Aggressive
normalisation would raise the raw match count while quietly merging distinct
people, which the brief forbids ("Never silently merge uncertain identities").

The rules handle the variation actually observed between American Soccer
Analysis and the Transfermarkt redistribution: accents, punctuation, generational
suffixes, and short-form given names.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

# Generational and honorific suffixes carry no identifying information and are
# recorded inconsistently across sources.
_SUFFIXES = {"jr", "junior", "sr", "senior", "ii", "iii", "iv", "v"}

# Particles that are legitimate parts of a surname but too common to serve as
# matching evidence on their own.
_PARTICLES = {
    "de", "del", "della", "di", "da", "das", "dos", "do", "la", "le", "el",
    "van", "von", "der", "den", "ten", "ter", "af", "al", "bin", "ibn", "mac",
    "mc", "st", "santa", "santos", "y", "e",
}


def strip_accents(text: str) -> str:
    """Remove diacritics, preserving the base letters.

    ``"Nélson"`` -> ``"Nelson"``, ``"Sjöberg"`` -> ``"Sjoberg"``.

    Nordic and German letters that decompose to nothing under NFKD are mapped
    explicitly first, otherwise ``"Nøss"`` would lose its vowel entirely.
    """
    if not text:
        return ""
    explicit = {
        "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "å": "a", "Å": "A",
        "ß": "ss", "đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ð": "d", "Ð": "D",
        "þ": "th", "Þ": "TH", "ı": "i",
    }
    text = "".join(explicit.get(c, c) for c in text)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def normalize_name(name: str | None) -> str:
    """Canonical comparison form: accent-free, lowercase, punctuation-free.

    Hyphens and apostrophes become spaces so ``"O'Neill"`` and ``"Jean-Pierre"``
    tokenise sensibly. Generational suffixes are dropped.

    >>> normalize_name("Nélson Haedo Valdez")
    'nelson haedo valdez'
    >>> normalize_name("Josh  O'Neill Jr.")
    'josh o neill'
    """
    if not name:
        return ""
    s = strip_accents(name).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    tokens = [t for t in s.split() if t and t not in _SUFFIXES]
    return " ".join(tokens)


def significant_tokens(normalized: str, min_len: int = 4) -> set[str]:
    """Tokens long enough and distinctive enough to count as matching evidence.

    Particles ("de", "van") and short tokens are excluded: they appear in
    thousands of names and would produce false positives when used as the sole
    link between two records.

    >>> sorted(significant_tokens("nelson haedo valdez"))
    ['haedo', 'nelson', 'valdez']
    >>> sorted(significant_tokens("van der beek"))
    ['beek']
    """
    return {
        t for t in normalized.split()
        if len(t) >= min_len and t not in _PARTICLES
    }


def name_similarity(a: str, b: str) -> float:
    """Similarity of two normalised names in ``[0, 1]``.

    Uses the maximum of whole-string ratio and best token-subset ratio, so a
    short form scores well against its long form: ``"maxi urruti"`` against
    ``"maximiliano urruti"`` is 0.72 whole-string but 1.00 on the shared
    surname token, and the pair should be surfaced for review.

    >>> round(name_similarity("josh yaro", "joshua yaro"), 2)
    1.0
    >>> name_similarity("kevin smith", "brian jones") < 0.5
    True
    """
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    whole = difflib.SequenceMatcher(None, a, b).ratio()

    # Token-level: how well does each token of the shorter name find a partner
    # in the longer one? Prefix matches ("josh" in "joshua") count fully.
    ta, tb = a.split(), b.split()
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if not short:
        return whole
    scores = []
    for t in short:
        best = 0.0
        for u in long_:
            if t == u or u.startswith(t) or t.startswith(u):
                best = 1.0
                break
            best = max(best, difflib.SequenceMatcher(None, t, u).ratio())
        scores.append(best)
    token = sum(scores) / len(scores)
    return max(whole, token)
