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
            return data[f"n5kfix-{self.width}"]


class Full(_Recomputed, n5k.Full):
    """N5K, full-width bins, recomputed spectra."""


class Half(_Recomputed, n5k.Half):
    """N5K, half-width bins, recomputed spectra."""


class Quarter(_Recomputed, n5k.Quarter):
    """N5K, quarter-width bins, recomputed spectra."""


class Full200(n5k._Below200, Full, name="full-200"):
    """N5K, full-width bins, recomputed spectra, ℓ < 200."""


class Half200(n5k._Below200, Half, name="half-200"):
    """N5K, half-width bins, recomputed spectra, ℓ < 200."""


class Quarter200(n5k._Below200, Quarter, name="quarter-200"):
    """N5K, quarter-width bins, recomputed spectra, ℓ < 200."""
