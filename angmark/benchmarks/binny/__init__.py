"""Survey presets of binny."""

from pathlib import Path

import numpy as np

from ...benchmark import Benchmark, GaussianLikelihood
from ...problem import Problem, Tracer

HERE = Path(__file__).resolve().parent
ELLS = np.unique(np.geomspace(2, 2000, 128).astype(int))


class _Binny(GaussianLikelihood, Benchmark):
    """Tables made by make.py from a survey preset of binny.

    The noise is that of the number densities and ellipticity scatter of the
    preset, and the sky fraction is that of its area.
    """

    default = False
    smooth = True    # whether the kernels are smooth
    ell_max = 2111   # the multipoles are those of N5K, with the same spacing after 2000

    def problem(self):
        with np.load(HERE / "cosmology.npz") as data:
            cosmology = dict(data)
        with np.load(HERE / f"{self.name}.npz") as data:
            tracers = [Tracer(kind, data["z"], data["chi"], kernel, self.smooth)
                       for kind in ("clustering", "shear") for kernel in data[kind]]
        k, z, pk = (cosmology.pop(key) for key in ("k", "z", "pk"))
        background = {key: cosmology.pop(name) for key, name in
                      (("z", "z_background"), ("chi", "chi"), ("E", "E"))}
        return Problem(
            ells=ELLS, k=k, z=z, pk=pk, background=background,
            cosmology={key: float(value) for key, value in cosmology.items()},
            tracers=tracers,
        )

    def reference(self):
        with np.load(HERE / "reference.npz") as data:
            return data[f"binny-{self.name}"]

    @property
    def noise(self):
        with np.load(HERE / f"{self.name}.npz") as data:
            return data["noise"]

    @property
    def fsky(self):
        with np.load(HERE / f"{self.name}.npz") as data:
            return float(data["fsky"])


class DESY1(_Binny, name="des-y1"):
    """DES Year 1, 5 clustering and 4 shear bins."""


class LSSTY1(_Binny, name="lsst-y1"):
    """LSST Year 1, 5 clustering and 5 shear bins."""


class LSSTY10(_Binny, name="lsst-y10"):
    """LSST Year 10, 10 clustering and 5 shear bins."""


class RomanOptimistic(_Binny, name="roman-optimistic"):
    """Roman HLS, optimistic, 10 clustering and 10 shear bins."""


class RomanConservative(_Binny, name="roman-conservative"):
    """Roman HLS, conservative, 10 clustering and 10 shear bins."""


class RomanWide(_Binny, name="roman-wide"):
    """Roman wide, 10 clustering and 10 shear bins."""


class EuclidWL(_Binny, name="euclid-wl"):
    """Euclid weak lensing, 10 shear bins."""


class EuclidSpec(_Binny, name="euclid-spec"):
    """Euclid spectroscopic sample, 4 clustering bins."""

    smooth = False   # the bins have hard edges
