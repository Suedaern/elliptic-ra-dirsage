# ruff: noqa: E501  -- docstring line
"""Colour-vision and grayscale check of the publication palette (paper/tools/render_figures.py STYLE).

Simulates protanopia, deuteranopia (Vienot et al. 1999 matrices, linear RGB) and tritanopia (Brettel-type
single-plane approximation) and reports the minimum pairwise OKLab distance (x100) of the series colours, plus
the grayscale lightness spread. Colour is never the only encoding: every series also has its own marker and line
style. Writes paper/figures/palette_check.json.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_figures import OUT, STYLE

SIM = {
    "protan": np.array([[0.11238, 0.88762, 0.0], [0.11238, 0.88762, 0.0], [0.00401, -0.00401, 1.0]]),
    "deutan": np.array([[0.29275, 0.70725, 0.0], [0.29275, 0.70725, 0.0], [-0.02234, 0.02234, 1.0]]),
    "tritan": np.array([[1.0, 0.14461, -0.14461], [0.0, 0.85924, 0.14076], [0.0, 0.85924, 0.14076]]),
}


def to_lin(hex_: str) -> np.ndarray:
    c = np.array([int(hex_[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(lin: np.ndarray) -> np.ndarray:
    m1 = np.array(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    )
    m2 = np.array(
        [
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ]
    )
    return m2 @ np.cbrt(m1 @ np.clip(lin, 0, 1))


def main() -> int:
    cols = {m: s[0] for m, s in STYLE.items()}
    out: dict[str, object] = {"colours": cols}
    for mode in ("normal", *SIM):
        labs = {m: oklab(to_lin(c) if mode == "normal" else SIM[mode] @ to_lin(c)) for m, c in cols.items()}
        pairs = sorted(
            (
                (float(np.linalg.norm(labs[a] - labs[b]) * 100), a, b)
                for a, b in itertools.combinations(labs, 2)
            )
        )
        out[mode] = {
            "min_delta_e": round(pairs[0][0], 1),
            "closest_pair": pairs[0][1:],
            "pairs_below_8": [[round(d, 1), a, b] for d, a, b in pairs if d < 8],
        }
    lum = {m: round(float(oklab(to_lin(c))[0]), 3) for m, c in cols.items()}
    out["grayscale_lightness"] = lum
    out["secondary_encoding"] = {m: {"marker": s[1], "linestyle": str(s[2])} for m, s in STYLE.items()}
    out["note"] = (
        "pairs below 8 are separated by marker and line style (unique per model); colour is never the "
        "only encoding"
    )
    (OUT / "palette_check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("colours", "secondary_encoding")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
