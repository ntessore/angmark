"""DES Y6 analyses of cosmic shear, 2x2pt and 3x2pt, with six lens bins and four source bins."""

from functools import cached_property
from pathlib import Path

import numpy as np

from ...benchmark import Benchmark
from ...problem import Problem, Tracer

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ELLS = np.unique(np.geomspace(2, 2000, 128).astype(int))
NLENS = 6  # number of lens bins, which come before the source bins


class _DESY6(Benchmark):
    """Tables created by _make_data.py, and the covariance of DES.

    The likelihood is that of the correlation functions within the scale cuts.
    """

    kinds = ("clustering", "shear")     # kinds of tracers

    def problem(self):
        data = np.load(DATA / "input.npz")
        tracers = [Tracer(kind, data["z_kernel"], data["chi_kernel"], kernel)
                   for kind in self.kinds for kernel in data[kind]]
        return Problem(
            ells=ELLS,
            k=data["k"],
            z=data["z"],
            pk=data["pk"],
            background={"z": data["z_background"], "chi": data["chi_background"], "E": data["E_background"]},
            cosmology={"Omega_m": .31, "Omega_b": .051, "h": .69, "w0": -1.,
                       "A_s": 1.831e-9, "n_s": .965, "m_nu": .0773062},
            tracers=tracers,
        )

    def reference(self):
        with np.load(HERE / "reference.npz") as data:
            return data["desy6-3x2pt"]  # contains the spectra of all benchmarks

    def loglike(self, cl):
        reference, a, b, transform, cholesky = self._likelihood
        xi = np.einsum("il,li->i", transform, (cl - reference)[:, a, b])
        return -.5 * np.sum(np.linalg.solve(cholesky, xi)**2)

    def _select(self, shear):
        """Correlation functions of the benchmark, given which ones are cosmic shear."""
        return np.full(len(shear), True)

    @cached_property
    def _likelihood(self):
        """Reference, tracers and transform of every data point, and Cholesky factor."""
        with np.load(DATA / "covariance.npz") as data:
            lower, transform = data["covariance"], data["transform"]
            a, b, function, angle = data["index"].T
        n = len(a)
        covariance = np.zeros((n, n))
        covariance[np.tril_indices(n)] = lower
        covariance += np.tril(covariance, -1).T
        keep = self._select(a >= NLENS)
        first = 0 if "clustering" in self.kinds else NLENS  # there may be no lens bins among the tracers
        return (self.reference(), a[keep] - first, b[keep] - first, transform[function[keep], angle[keep]],
                np.linalg.cholesky(covariance[np.ix_(keep, keep)]))


class OneTimesTwoPoint(_DESY6, name="1x2pt"):
    """DES Y6, cosmic shear."""

    kinds = ("shear",)

    def reference(self):
        return super().reference()[:, NLENS:, NLENS:]

    def _select(self, shear):
        return shear


class TwoTimesTwoPoint(_DESY6, name="2x2pt"):
    """DES Y6, galaxy clustering and galaxy-galaxy lensing."""

    def _select(self, shear):
        return ~shear


class ThreeTimesTwoPoint(_DESY6, name="3x2pt"):
    """DES Y6, cosmic shear, galaxy clustering and galaxy-galaxy lensing."""
