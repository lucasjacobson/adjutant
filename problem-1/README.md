# Problem 1

PADVANTG's first test problem: a D-D beam into a water moderator, an iron wall, and a U-235
fission-rate tally (F204) in a void cell behind it.

The MCNP inputs are **not** committed: they carry a third-party copyright line, and their reuse
rights haven't been checked yet. To run, copy them from a PADVANTG checkout:

```bash
mkdir -p problem-1/mcnp
cp /path/to/PADVANTG/problem-1/* problem-1/mcnp/
source env.sh
python scripts/flatten_mcnp.py problem-1/mcnp            # -> problem-1/mcnp/mcnp_full.i
mkdir -p problem-1/openmc/converted && cd problem-1/openmc/converted
mcnp_to_openmc ../../mcnp/mcnp_full.i && cd -          # -> model.xml
bash scripts/run_problem1.sh 1000000 10                 # build, run, report
```

Everything under `problem-1/mcnp/` and `problem-1/openmc/` is derived from those inputs, so
`.gitignore` excludes it.
