"""What a benchmark passes to a wrapper."""

from typing import NamedTuple

import numpy as np


class Tracer(NamedTuple):
    """Tabulated kernel W(chi) of one tracer."""
    type: str           # "clustering" or "shear"
    z: np.ndarray       # redshifts of the samples
    chi: np.ndarray     # comoving distances of the samples, in Mpc
    kernel: np.ndarray  # samples of the kernel, in 1/Mpc
    smooth: bool = True  # False if the kernel has jumps, and is linear between the samples


class Problem(NamedTuple):
    """Inputs of a calculation, as tabulated by the benchmark."""
    ells: np.ndarray    # multipoles
    k: np.ndarray       # wavenumbers of the power spectrum, in 1/Mpc
    z: np.ndarray       # redshifts of the power spectrum
    pk: np.ndarray      # power spectrum in Mpc^3, shape (z, k)
    background: dict    # arrays "z", "chi" in Mpc, "E" = H(z)/H(0)
    cosmology: dict     # cosmological parameters
    tracers: list       # Tracer for every row and column of the spectra
    name: str = ""      # name of the benchmark, filled in by angmark
