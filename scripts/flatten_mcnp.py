"""Inline MCNP `read file = X` cards, as PADVANTG's run_advantg_all.py did.

Usage: python flatten_mcnp.py <problem_dir> [output_name]
Writes <problem_dir>/<output_name> (default mcnp_full.i).
"""

import sys
from pathlib import Path


def flatten(problem_dir: Path) -> str:
    out = []
    for line in (problem_dir / "mcnp.i").read_text().splitlines(keepends=True):
        tokens = line.split()
        if tokens and tokens[0].lower() == "read":
            # e.g. "read file = mcnp_tallies.txt"
            name = line.split("=", 1)[1].split()[0]
            out.append((problem_dir / name).read_text())
        else:
            out.append(line)
    return "".join(out)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else "mcnp_full.i"
    (d / name).write_text(flatten(d))
    print(f"wrote {d / name}")
