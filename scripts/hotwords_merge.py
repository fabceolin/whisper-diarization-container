"""Merge a plain Whisper pass with a hotwords pass.

Whisper with a hotwords prompt spells the names in the prompt better. In batched mode it can
also replace a whole 30-second window with a hallucination ("Thank you for watching",
"Subtitles by the Amara.org community"), and the words of that window are lost. The plain
pass does not have this loss.

merge() keeps the plain text. From the hotwords text it takes only short spans that put a
name from the hotwords list where the plain text has no name. A lost window in the hotwords
text is a deletion in the alignment, so it never replaces plain text.
"""

import difflib
import re

# A span longer than this on either side is not a misheard name.
MAX_SPAN_WORDS = 3
# A fix may add at most this many words. A misheard name has about the same length; a longer
# span adds words that nobody said ("right?" -> "Tiberius as well.", seen 2026-12-08).
MAX_ADDED_WORDS = 1


def _norm(word: str) -> str:
    return re.sub(r"\W", "", word).lower()


def term_tokens(hotwords: str) -> set[str]:
    """Normalized words of the hotwords terms that look like names.

    A word looks like a name when it has an uppercase letter or a digit ("Odalys", "QuorvaTech",
    "L0"). Lowercase words of a term ("to" in "T1 to T9") are common words: a substitution
    that only adds them is not a name fix.
    """
    tokens = set()
    for term in re.split(r"[,;\n]", hotwords):
        for word in term.split():
            if any(c.isupper() or c.isdigit() for c in word):
                norm = _norm(word)
                if norm:
                    tokens.add(norm)
    return tokens


def merge(plain: str, boosted: str, hotwords: str) -> tuple[str, list[tuple[str, str]]]:
    """Return the plain text with the name fixes of the boosted text, and the list of fixes.

    The plain text is returned unchanged when there is no fix.
    """
    names = term_tokens(hotwords)
    if not names or not boosted.strip():
        return plain, []

    plain_words = plain.split()
    boosted_words = boosted.split()
    matcher = difflib.SequenceMatcher(
        None,
        [_norm(w) for w in plain_words],
        [_norm(w) for w in boosted_words],
        autojunk=False,
    )

    out: list[str] = []
    fixes: list[tuple[str, str]] = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        old = plain_words[i1:i2]
        new = boosted_words[j1:j2]
        if (
            op == "replace"
            and len(old) <= MAX_SPAN_WORDS
            and len(new) <= MAX_SPAN_WORDS
            and len(new) - len(old) <= MAX_ADDED_WORDS
            and any(_norm(w) in names for w in new)
            and not any(_norm(w) in names for w in old)
        ):
            out.extend(new)
            fixes.append((" ".join(old), " ".join(new)))
        else:
            out.extend(old)

    if not fixes:
        return plain, []
    return " ".join(out), fixes
