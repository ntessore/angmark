"""N5K challenge, with recomputed spectra."""

from pathlib import Path

import numpy as np

from .. import n5k

HERE = Path(__file__).resolve().parent


class _Recomputed:
    """Replaces the original spectra by those of angmark.reference."""

    default = True

    def reference(self):
        with np.load(HERE / "reference.npz") as data:
            return data[f"n5kfix-{self.name}"]


class Full(_Recomputed, n5k.Full):
    """N5K, full-width bins, recomputed spectra."""


class Half(_Recomputed, n5k.Half):
    """N5K, half-width bins, recomputed spectra."""


class Quarter(_Recomputed, n5k.Quarter):
    """N5K, quarter-width bins, recomputed spectra."""
