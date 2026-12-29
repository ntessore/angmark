"""Redshift distributions of surveys from binny, with one analysis for all."""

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
    ell_max = 2111   # the multipoles are those of N5K, with the same spacing after 2000

    def problem(self):
        with np.load(HERE / "cosmology.npz") as data:
            cosmology = dict(data)
        with np.load(HERE / f"{self.name}.npz") as data:
            # bins that are tables or have hard edges are not smooth, but the shear kernels are
            smooth = {"clustering": not data["table"], "shear": True}
            tracers = [Tracer(kind, data["z"], data["chi"], kernel, smooth[kind])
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


class LSSTY1(_Binny, name="lsst-y1"):
    """LSST Year 1 forecast, 5 clustering and 5 shear bins."""


class LSSTY10(_Binny, name="lsst-y10"):
    """LSST Year 10 forecast, 10 clustering and 5 shear bins."""


class RomanOptimistic(_Binny, name="roman-optimistic"):
    """Roman HLS forecast, optimistic, 10 clustering and 10 shear bins."""


class RomanConservative(_Binny, name="roman-conservative"):
    """Roman HLS forecast, conservative, 10 clustering and 10 shear bins."""


class RomanWide(_Binny, name="roman-wide"):
    """Roman wide survey forecast, 10 clustering and 10 shear bins."""


class EuclidWL(_Binny, name="euclid-wl"):
    """Euclid weak lensing forecast, 10 shear bins."""


class EuclidSpec(_Binny, name="euclid-spec"):
    """Euclid spectroscopic forecast, 4 clustering bins."""


class EuclidDR3(_Binny, name="euclid-dr3"):
    """Euclid DR3-like simulation, 13 clustering and 13 shear bins."""


class DESY6(_Binny, name="des-y6"):
    """DES Year 6, 6 clustering and 4 shear bins."""


class KiDS450(_Binny, name="kids-450"):
    """KiDS-450, 4 shear bins."""


class KV450(_Binny, name="kids-kv450"):
    """KiDS+VIKING-450, 5 shear bins."""


class KiDS1000(_Binny, name="kids-1000"):
    """KiDS-1000, 5 shear bins."""


class KiDS1000vdB22(_Binny, name="kids-1000-vdb22"):
    """KiDS-1000 with the calibration of van den Busch et al. (2022), 5 shear bins."""


class KiDSLegacy(_Binny, name="kids-legacy"):
    """KiDS-Legacy, 6 shear bins."""


class DESINGC(_Binny, name="desi-ngc"):
    """DESI DR1, North Galactic Cap, 6 clustering samples."""


class DESISGC(_Binny, name="desi-sgc"):
    """DESI DR1, South Galactic Cap, 6 clustering samples."""
