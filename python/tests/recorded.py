"""Answers of the 0.5 functions, recorded before they were removed (recorded.npz): `f.shadow(z, gt, ...)`
looks up what viewshed.shadow(z, gt, ...) gave. Rasters keep every 7th cell."""
import hashlib
import os
from pathlib import Path

import numpy as np

FILE = Path(__file__).with_name("recorded.npz")
RECORD = os.environ.get("RECORD") == "1"          # with a build that still has the functions
answers = dict(np.load(FILE)) if FILE.exists() else {}


def thin(a):
    a = np.asarray(a)
    return a.ravel()[::7] if a.ndim == 2 else a


def _key(name, args, kw):
    def plain(v):
        if isinstance(v, np.ndarray):
            return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:16]
        return repr(v)
    text = repr([name, [plain(a) for a in args], sorted((k, plain(v)) for k, v in kw.items())])
    return name + "_" + hashlib.sha256(text.encode()).hexdigest()[:20]


class Functions:
    def __getattr__(self, name):
        def call(*args, **kw):
            key = _key(name, args, kw)
            if RECORD:
                import viewshed
                out = getattr(viewshed, name)(*args, **kw)
                parts = out if isinstance(out, tuple) else (out,)
                for i, p in enumerate(parts):
                    answers[f"{key}_{i}"] = thin(p)
                np.savez_compressed(FILE, **answers)
            parts = []
            while f"{key}_{len(parts)}" in answers:
                parts.append(answers[f"{key}_{len(parts)}"])
            assert parts, f"no recorded answer for {name}"
            return tuple(parts) if len(parts) > 1 else parts[0]
        return call


f = Functions()
