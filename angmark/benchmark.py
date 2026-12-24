"""Base class of the benchmarks."""

from functools import cached_property

import numpy as np


class Benchmark:
    """A calculation, its reference spectra, and the likelihood for the score.

    Every subclass is a benchmark of the suite in which it is defined, unless
    its name has a leading underscore. The name of the benchmark is that of the
    class in lower case, or is given explicitly:

        class ThreeTimesTwoPoint(Benchmark, name="3x2pt"):

    The first line of the docstring is shown by angmark list.

    Subclasses define problem(), reference() and loglike(). The latter can also
    come from GaussianLikelihood. Data and slow imports belong in the methods,
    since the classes are also imported when the benchmarks do not run.
    """

    default = True      # whether the benchmark runs if no names are given

    def __init_subclass__(cls, name=None, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.name = name or cls.__name__.lower()

    def problem(self):
        """Inputs of the calculation, as a Problem."""
        raise NotImplementedError

    def reference(self):
        """Reference spectra, shape (ells, tracers, tracers)."""
        raise NotImplementedError

    def loglike(self, cl):
        """Logarithm of the likelihood of the spectra, up to a constant.

        The maximum must be at the reference spectra.
        """
        raise NotImplementedError


class GaussianLikelihood:
    """Gaussian likelihood, with the reference spectra as the data.

    The covariance is that of Gaussian fields with the reference and noise
    spectra. Each multipole stands for all multipoles up to the next one, and
    the last one for those up to ell_max.
    """

    noise: list         # noise spectrum of every tracer
    fsky: float         # observed fraction of the sky
    ell_max: int        # largest multipole for which the last one stands

    def loglike(self, cl):
        reference, inverse, nmodes = self._gaussian
        product = (cl - reference) @ inverse
        return -.5 * np.einsum("l,lij,lji->", nmodes, product, product)

    @cached_property
    def _gaussian(self):
        """Reference, inverse of the total spectra, and number of modes."""
        reference = self.reference()
        ells = self.problem().ells.astype(float)
        edges = np.r_[ells, self.ell_max + 1]
        nmodes = self.fsky / 2 * np.diff(edges**2)
        return reference, np.linalg.inv(reference + np.diag(self.noise)), nmodes
