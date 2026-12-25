"""Require evidence for numbers filling blank initial-output cells before review."""

import re
from collections import defaultdict

# This is a necessary evidence check, not a general natural-language parser.
# Reject dates, clock fields, percentages, negative values and numbers inside IDs.
NUMBER = re.compile(
    r"(?<![\w:.,%/−-])(?:\d+(?:[.,]\d+)?|sıfır|zero)(?!\w|[.,]\d|\s*[:%/])",
    re.I,
)
INITIAL = re.compile(r"başlang[ıi]ç|başlang[ıi]c|ilk üretim|initial|starting|at start", re.I)
OTHER = re.compile(
    r"(?:saat|hour|yüzde|%|en az|en fazla|minimum|maximum|at least|at most)\s*$", re.I
)
OTHER_UNIT = re.compile(r"\s*(?:mwh|mw\s*/|try|tl\b|hours?\b|saat|percent)", re.I)


def unsupported_initials(history, proposed, missing, plant_ids):
    """Check explicit numeric mentions, not the semantic intent of every sentence."""
    if not missing:
        return []
    known = {pid.upper(): pid for pid in plant_ids}
    mentions = defaultdict(list)
    for turn in history:
        if turn.role != "user":
            continue
        line = turn.content
        ids = [
            (m.start(), known[m.group().upper()])
            for m in re.finditer(r"[\w-]+(?:\.[\w-]+)*", line)
            if m.group().upper() in known
        ]
        ordered = bool(re.search(r"sırasıyla|respectively", line, re.I))
        for token in NUMBER.finditer(line):
            left, right = line[: token.start()], line[token.end() :]
            if OTHER.search(left) or OTHER_UNIT.match(right):
                continue
            bare = not left.strip() and right.strip() in ("", ".")
            if not (bare or re.match(r"\s*MW\b", right, re.I) or INITIAL.search(line)):
                continue
            raw = token.group()
            mw = float(raw.replace(",", ".")) if raw[0].isdigit() else 0.0
            before = [(pos, pid) for pos, pid in ids if pos < token.start()]
            if before and not ordered:
                # Explicit ordinal corrections can refer to an earlier plant.
                pos, last = before[-1]
                if re.search(r"\b(ilkini|first|ikinci\w*|second)\b", left[pos:], re.I):
                    mentions[mw].append(None)
                else:
                    mentions[mw].append(last)
            else:
                mentions[mw].append(None)

    supplied = {o.plant_id: o.mw for o in proposed}
    absent = []
    for pid in missing:
        sources = mentions[supplied.get(pid)]
        if pid in sources:
            sources.remove(pid)
        elif None in sources:
            sources.remove(None)
        else:
            absent.append(pid)
    return absent
