"""Wrapper of a code for the angular power spectrum benchmark Angmark.

The functions below are called by

    angmark run <this file>

for each benchmark. The function setup() is called once, and run() and
finalize() are called repeatedly. The time of each function is reported.

The spectra of the tracers a and b are

    C_l^ab = 2/pi int_0^inf D_l^a(k) D_l^b(k) k^2 dk

where the tracers with kernel W(chi) have

    clustering: D_l(k) = int_0^inf W(chi) P(k, z(chi))^(1/2) j_l(k chi) dchi
    shear:      D_l(k) = [(l+2)! / (l-2)!]^(1/2)
                         int_0^inf W(chi) P(k, z(chi))^(1/2) j_l(k chi) / (k chi)^2 dchi

The inputs are tables, without any processing. A code is free to choose how it
interpolates and extrapolates them. The argument problem has the attributes

    name        name of the benchmark
    ells        multipoles
    k           wavenumbers of the power spectrum, in 1/Mpc
    z           redshifts of the power spectrum
    pk          power spectrum in Mpc^3, shape (z, k)
    background  dictionary with arrays "z", "chi" (comoving distance in Mpc),
                and "E" (Hubble function H(z)/H(0))
    cosmology   dictionary of cosmological parameters, e.g. "Omega_m" and "h"
    tracers     list of tracers, in the order of the rows of the spectra

and each tracer has the attributes

    type        "clustering" or "shear"
    z           redshifts of the kernel
    chi         comoving distances of the kernel, in Mpc
    kernel      kernel W(chi), in 1/Mpc
    smooth      False if the kernel has jumps. The kernel is then linear between
                its samples.
"""

import numpy as np


def setup(problem):
    """Prepare everything that does not depend on cosmology or tracers.

    The state can be anything, and is passed to run() and finalize(). It should
    remain valid for another cosmology and other tracers.

    The metadata is a dictionary with information about the code, which is copied
    to the output of angmark json. The contents are not prescribed, and can be
    empty. It can record settings that are chosen for each benchmark, e.g.

        ell_limber = 200 if problem.ells[-1] > 200 else None
        metadata = {"name": "my code", "ell_limber": ell_limber}
    """
    state = None
    metadata = {"name": "my code", "version": "1.0"}
    return state, metadata


def run(state, problem):
    """Compute the spectra.

    The computation must be finished when this function returns. Libraries with
    asynchronous execution must wait here, e.g. with block_until_ready() in JAX.
    """
    # Replace this with a call to the code.
    n = len(problem.tracers)
    return np.zeros((len(problem.ells), n, n))


def finalize(state, result):
    """Return the spectra as a NumPy array of shape (ells, tracers, tracers).

    This is for work that is not part of the computation, e.g. copying the
    result from a GPU. The function can be removed if it is not needed.
    """
    return result
