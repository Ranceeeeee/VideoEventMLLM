"""Frozen answer normalization. No parser reads a question's answer key."""

import re
import unicodedata


_NUMBER = r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])"
_ATOM = r"[-+]?\d+(?:\.\d+)?"
_SEQUENCE = rf"(?<![\w.]){_ATOM}(?:\s*[,;|/]\s*{_ATOM})+(?![\w.])"
_LABELS = (
    r"motor[ _-]*vehicles?",
    r"(?:people|persons?|pedestrians?)",
    r"(?:bicycles?|bikes?)",
)


def _triple(tokens):
    if len(tokens) != 3:
        return None
    values = [float(token) for token in tokens]
    if any(value < 0 or not value.is_integer() for value in values):
        return None
    return tuple(int(value) for value in values)


def parse_counts(text):
    """Return motor vehicle, people and bicycle counts or None when ambiguous."""
    text = unicodedata.normalize("NFKC", text).replace("、", ",").replace("；", ";")
    text = re.sub(r"(?<=\d)\.(?!\d)", "", text.strip())
    keyed = []
    for label in _LABELS:
        matches = re.findall(rf"""\b{label}\b[\s"']*[:=]\s*({_ATOM})""", text, re.I)
        if len(matches) != 1:
            break
        keyed.append(matches[0])
    if len(keyed) == 3:
        return _triple(keyed)

    tokens = re.findall(_NUMBER, text)
    if len(tokens) == 3:
        return None if re.search(r"\d:\d", text) else _triple(tokens)

    # Explanatory text can introduce extra numbers before a single count list.
    candidates = {_triple(re.findall(_NUMBER, seq)) for seq in re.findall(_SEQUENCE, text)}
    candidates.discard(None)
    return candidates.pop() if len(candidates) == 1 else None


def parse_options(text, *, mvbench=False):
    """Extract compact lists or isolated option letters using the dataset alphabet."""
    letters = "A-E" if mvbench else "A-D"
    text = text.upper().strip()
    if re.fullmatch(rf"[{letters}\s,;/]+", text):
        return set(re.findall(rf"[{letters}]", text))
    return set(re.findall(rf"\b([{letters}])\b", text))
