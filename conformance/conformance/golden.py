"""Golden outputs: fixed scenes whose exact results are recorded as SHA-256
hashes in golden.json. A speed change must leave every hash unchanged, so no
cell can change without the tests failing.

    python -m conformance.golden            # check (also run by tests/test_golden.py)
    python -m conformance.golden --update   # record, only after a change is verified
                                            # cell for cell against the oracles

The input DEM's hash is recorded too, so a change in how a scene is generated
(for example a new NumPy random stream) shows up as "input changed", not as a
wrong result.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .adapters import Job, Rust
from .bench import surface

GOLDEN = Path(__file__).resolve().parents[1] / "golden.json"


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def cases():
    """(name, input array, function computing the output)."""
    rust = Rust("rviewshed")
    rust.available()
    z = surface(2001, seed=41)   # seed 41 puts the observer on a rise: ~1.5-4% visible
    gt = (0.0, 1.0, 0.0, 2001.0, 0.0, -1.0)
    yield ("viewshed r1000 flat", z,
           lambda: rust.run(Job(z, gt, (1000.5, 1000.5), 1.6, 0.0, 1000.0)))
    yield ("viewshed r1000 target 1.5 curved", z,
           lambda: rust.run(Job(z, gt, (1000.5, 1000.5), 1.6, 1.5, 1000.0, True, 0.13, 6371008.8)))
    yield ("viewshed full raster curved", z,
           lambda: rust.run(Job(z, gt, (300.5, 1700.5), 10.0, 0.0, None, True, 1 / 7, 6377563.396)))


def compute():
    return {name: {"input": _sha(inp), "output": _sha(fn())} for name, inp, fn in cases()}


def check():
    want = json.loads(GOLDEN.read_text())
    got = compute()
    problems = []
    for name, rec in want.items():
        if name not in got:
            problems.append(f"{name}: case missing")
        elif got[name]["input"] != rec["input"]:
            problems.append(f"{name}: input changed (scene generation differs; not a result change)")
        elif got[name]["output"] != rec["output"]:
            problems.append(f"{name}: OUTPUT CHANGED")
    return problems, sorted(set(got) - set(want))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    a = ap.parse_args(argv)
    if a.update:
        GOLDEN.write_text(json.dumps(compute(), indent=2) + "\n")
        print(f"wrote {GOLDEN}")
        return
    problems, new = check()
    for p in problems:
        print(p)
    for n in new:
        print(f"{n}: not recorded yet (run --update once verified)")
    print("all golden outputs identical" if not problems else f"{len(problems)} problem(s)")


if __name__ == "__main__":
    main()
