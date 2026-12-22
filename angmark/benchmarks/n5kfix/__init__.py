"""N5K challenge, with recomputed spectra."""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DESCRIPTION = "N5K challenge, recomputed spectra"
DEFAULT = True


def recomputed(width):
    """Spectra computed by angmark.reference."""
    with np.load(HERE / "reference.npz") as data:
        return data[f"n5kfix-{width}"]
