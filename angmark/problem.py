"""What a benchmark passes to a wrapper, and what the result is compared with."""

from typing import Callable, NamedTuple

import numpy as np


class Tracer(NamedTuple):
    """Tabulated kernel W(chi) of one tracer."""
    type: str           # "clustering" or "shear"
    z: np.ndarray       # redshifts of the samples
    chi: np.ndarray     # comoving distances of the samples, in Mpc
    kernel: np.ndarray  # samples of the kernel, in 1/Mpc


class Problem(NamedTuple):
    """Inputs of a calculation, as tabulated by the benchmark."""
    name: str           # name of the benchmark
    ells: np.ndarray    # multipoles
    k: np.ndarray       # wavenumbers of the power spectrum, in 1/Mpc
    z: np.ndarray       # redshifts of the power spectrum
    pk: np.ndarray      # power spectrum in Mpc^3, shape (z, k)
    background: dict    # arrays "z", "chi" in Mpc, "E" = H(z)/H(0)
    cosmology: dict     # cosmological parameters
    tracers: list       # Tracer for every row and column of the spectra


class Target(NamedTuple):
    """Spectra for the comparison, and the score of a difference."""
    cl: np.ndarray      # reference spectra, shape (ells, tracers, tracers)
    chi2: Callable[[np.ndarray], float]  # delta chi^2 of a difference in the spectra


def gaussian_chi2(cl, noise, nmodes):
    """Function for the delta chi^2 with a Gaussian covariance.

    The covariance contains the spectra cl and the noise spectra, with the
    given number of modes for every multipole.
    """
    inverse = np.linalg.inv(cl + noise)

    def chi2(diff):
        product = np.einsum("lik,lkj->lij", diff, inverse)
        return np.einsum("l,lij,lji->", nmodes, product, product)

    return chi2
