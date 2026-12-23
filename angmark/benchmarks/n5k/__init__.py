"""N5K challenge, with the original spectra."""

from pathlib import Path

import numpy as np

from ...benchmark import Benchmark, GaussianLikelihood
from ...problem import Problem, Tracer

DATA = Path(__file__).resolve().parent / "data"
ELLS = np.unique(np.geomspace(2, 2000, 128).astype(int))
NG, NS = 10, 5  # numbers of clustering and shear bins


class _N5K(GaussianLikelihood, Benchmark):
    """Tables of the N5K repository.

    The likelihood and the noise are those of the challenge. For the noise, the
    integrals of the redshift distributions divide 40 lenses and 27 sources per
    square arcmin among the bins, and the ellipticity scatter is 0.28.
    """

    default = False  # n5kfix has the same inputs and more accurate spectra
    fsky = .4
    ell_max = 2111   # the challenge continues the logarithmic spacing after 2000
    width: str       # width of the redshift bins, as in the names of the files

    def problem(self):
        pk = np.load(DATA / "input/pk.npz")
        background = np.load(DATA / "input/background.npz")
        kernels = np.load(DATA / f"input/kernels_{self.width}width.npz")
        tracers = [Tracer(kind, kernels[f"z_{key}"], kernels[f"chi_{key}"], kernel)
                   for kind, key in (("clustering", "cl"), ("shear", "sh"))
                   for kernel in kernels[f"kernels_{key}"]]
        return Problem(
            ells=ELLS,
            k=pk["k"],
            z=pk["z"],
            pk=pk["pk_nl"],
            background={"z": background["z"], "chi": background["chi"], "E": background["Ez"]},
            cosmology={"Omega_m": .3156, "Omega_b": .0492, "h": .6727, "w0": -1.,
                       "A_s": 2.12107e-9, "n_s": .9645},
            tracers=tracers,
        )

    def reference(self):
        n = NG + NS
        pairs = {
            "gg": [(i, j) for i in range(NG) for j in range(i, NG)],
            "gs": [(i, j) for i in range(NG) for j in range(NG, n)],
            "ss": [(i, j) for i in range(NG, n) for j in range(i, n)],
        }
        cl = np.empty((len(ELLS), n, n))
        for tag, indices in pairs.items():
            file = np.load(DATA / f"tests/benchmarks_nl_{self.width}_cl{tag}.npz")
            for (i, j), values in zip(indices, file["cls"]):
                cl[:, i, j] = cl[:, j, i] = values
        return cl


class _Below200:
    """Only the multipoles below 200, as in the final accuracy target of N5K.

    The remaining multipoles have the same weights as in the full range.
    """

    ell_max = ELLS[ELLS >= 200][0] - 1

    def problem(self):
        return super().problem()._replace(ells=ELLS[ELLS < 200])

    def reference(self):
        return super().reference()[ELLS < 200]


class Full(_N5K):
    """N5K, full-width bins, original spectra."""

    width = "full"
    noise = [
        3.5191471802e-8, 2.4852514523e-8, 2.0515620634e-8, 1.8605860095e-8, 1.7952932763e-8,
        1.8084478676e-8, 1.8809931811e-8, 2.0039365164e-8, 2.1777561090e-8, 2.4038659746e-8,
        1.2720181572e-9, 7.7091554149e-10, 9.1169359047e-10, 1.3949118357e-9, 5.7820940025e-9,
    ]


class Half(_N5K):
    """N5K, half-width bins, original spectra."""

    width = "half"
    noise = [
        3.8321367433e-8, 3.0296934405e-8, 2.5436707927e-8, 2.2401079453e-8, 2.0393973301e-8,
        1.9028018463e-8, 1.8141758842e-8, 1.7585981053e-8, 1.7277694875e-8, 1.7177049528e-8,
        2.3433630850e-9, 1.1252591115e-9, 1.0431388668e-9, 1.0686780802e-9, 1.1625095665e-9,
    ]


class Quarter(_N5K):
    """N5K, quarter-width bins, original spectra."""

    width = "quarter"
    noise = [
        3.3411704022e-8, 2.9175507257e-8, 2.5898438051e-8, 2.3397161546e-8, 2.1509175966e-8,
        1.9955843767e-8, 1.8709983855e-8, 1.7734407047e-8, 1.6909747779e-8, 1.6235956244e-8,
        3.0430290026e-9, 1.2810046940e-9, 1.0796864559e-9, 9.9973913315e-10, 9.6684031687e-10,
    ]


class Below200Full(_Below200, Full, name="200-full"):
    """N5K, full-width bins, original spectra, ℓ < 200."""


class Below200Half(_Below200, Half, name="200-half"):
    """N5K, half-width bins, original spectra, ℓ < 200."""


class Below200Quarter(_Below200, Quarter, name="200-quarter"):
    """N5K, quarter-width bins, original spectra, ℓ < 200."""
