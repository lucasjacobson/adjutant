"""Minimal MCNP data-card reader: enough to pull si/sp/ds cards out of a source file."""

import re
from pathlib import Path


def read_cards(path: Path) -> dict[str, list[str]]:
    """Return {card_name: [tokens...]} with continuation lines joined.

    Comment lines (``c`` in column 1-5 followed by space) and ``$`` comments
    are dropped. A line starting with 5+ blanks continues the previous card.
    """
    cards: dict[str, list[str]] = {}
    current = None
    for raw in Path(path).read_text().splitlines():
        line = raw.split("$", 1)[0].rstrip()
        if not line.strip():
            current = None
            continue
        if re.match(r"^\s{0,4}c(\s|$)", line, re.IGNORECASE):
            continue
        if line.startswith("     ") and current is not None:
            cards[current].extend(line.split())
            continue
        tokens = line.split()
        current = tokens[0].lower()
        cards[current] = tokens[1:]
    return cards


def expand(tokens: list[str]) -> list[float]:
    """Expand MCNP ``ni`` (linear interpolate) and ``nr`` (repeat) shorthand."""
    out: list[float] = []
    i = 0
    while i < len(tokens):
        t = tokens[i].lower()
        m = re.fullmatch(r"(\d*)i", t)
        r = re.fullmatch(r"(\d*)r", t)
        if m:
            n = int(m.group(1) or 1)
            a, b = out[-1], float(tokens[i + 1])
            out.extend(a + (b - a) * k / (n + 1) for k in range(1, n + 1))
        elif r:
            n = int(r.group(1) or 1)
            out.extend([out[-1]] * n)
        else:
            out.append(float(t))
        i += 1
    return out


def dist(cards, n: int):
    """Return (option, values, probabilities) for distribution ``n``."""
    si = cards[f"si{n}"]
    sp = cards[f"sp{n}"]
    opt = None
    if si and si[0].isalpha():
        opt, si = si[0].upper(), si[1:]
    return opt, expand(si), expand(sp)
