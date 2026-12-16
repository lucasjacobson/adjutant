"""Small MCNP input helpers: inline ``read file =`` cards and read data cards (si/sp/ds).

Command line:  python -m adjutant.mcnp flatten <deck> [-o OUT]
"""

import argparse
import re
from pathlib import Path


def flatten(deck: Path) -> str:
    """Return the text of ``deck`` with every ``read file = X`` card replaced by X's contents.

    Included files are resolved relative to the deck's directory.
    """
    deck = Path(deck)
    out = []
    for line in deck.read_text().splitlines(keepends=True):
        tokens = line.split()
        if tokens and tokens[0].lower() == "read":
            # e.g. "read file = mcnp_tallies.txt"
            name = line.split("=", 1)[1].split()[0]
            out.append((deck.parent / name).read_text())
        else:
            out.append(line)
    return "".join(out)


def read_cards(path: Path) -> dict[str, list[str]]:
    """Return {card_name: [tokens...]} with continuation lines joined.

    Comment lines (``c`` in columns 1-5 followed by a space) and ``$`` comments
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


def dist(cards: dict[str, list[str]], n: int) -> tuple[str | None, list[float], list[float]]:
    """Return (option, values, probabilities) for source distribution ``n`` (si/sp cards)."""
    si = cards[f"si{n}"]
    sp = cards[f"sp{n}"]
    opt = None
    if si and si[0].isalpha():
        opt, si = si[0].upper(), si[1:]
    return opt, expand(si), expand(sp)


def _main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adjutant.mcnp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("flatten", help="inline `read file =` cards")
    f.add_argument("deck", type=Path)
    f.add_argument("-o", "--output", type=Path, help="default: <deck dir>/mcnp_full.i")
    args = ap.parse_args()
    if args.cmd == "flatten":
        out = args.output or args.deck.parent / "mcnp_full.i"
        out.write_text(flatten(args.deck))
        print(f"wrote {out}")


if __name__ == "__main__":
    _main()
