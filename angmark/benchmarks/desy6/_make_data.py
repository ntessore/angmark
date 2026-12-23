"""Create the tables of this benchmark from the public DES Y6 3x2pt data file.

Requires Astropy, CAMB and SciPy. The fiducial values are from Sanchez-Cid et al. (2026).
"""

import argparse
from pathlib import Path

import camb
import numpy as np
from astropy.io import fits
from scipy.interpolate import CubicSpline

from . import DATA, ELLS

# Fiducial values of the DES Y6 analysis
OMEGA_M, OMEGA_B, H, N_S, A_S, MNU = .31, .051, .69, .965, 1.831e-9, .0773062
LOG_T_AGN = 7.7
BIAS = (1.54, 1.81, 1.85, 1.76, 1.93, 1.90)

# Smallest angle in arcmin for every spectrum, and largest angle for all of them
MIN_ANGLE = {
    "xip": {(1, 1): 2.9697, (1, 2): 2.9697, (1, 3): 2.9697, (1, 4): 2.9697, (2, 2): 2.9697,
            (2, 3): 3.7386, (2, 4): 3.7386, (3, 3): 3.7386, (3, 4): 5.9253, (4, 4): 3.7386},
    "xim": {(1, 1): 2.9697, (1, 2): 14.8837, (1, 3): 23.5890, (1, 4): 18.7374, (2, 2): 14.8837,
            (2, 3): 37.3861, (2, 4): 37.3861, (3, 3): 47.0663, (3, 4): 74.5950, (4, 4): 47.0663},
    "gammat": {(i + 1, j): angle for j in (1, 2, 3, 4)
               for i, angle in enumerate((24.2680, 17.6000, 12.9900, 10.8580, 9.6770, 8.7000))},
    "wtheta": {(i + 1, i + 1): angle
               for i, angle in enumerate((36.4020, 26.5960, 19.4850, 16.2870, 14.5150, 13.3220))},
}
MAX_ANGLE = 250.


def cosmology():
    """Background and nonlinear matter power spectrum from CAMB."""
    params = camb.CAMBparams()
    params.set_cosmology(H0=100 * H, ombh2=OMEGA_B * H**2, omch2=.1, mnu=MNU, nnu=3.044,
                         num_massive_neutrinos=3, standard_neutrino_neff=3.044, YHe=.245341, tau=.054)
    params.omch2 = OMEGA_M * H**2 - params.ombh2 - params.omnuh2
    params.InitPower.set_params(As=A_S, ns=N_S)
    params.set_accuracy(AccuracyBoost=1.1)
    params.NonLinear = camb.model.NonLinear_pk
    params.NonLinearModel = camb.nonlinear.Halofit(halofit_version="mead2020_feedback",
                                                   HMCode_logT_AGN=LOG_T_AGN)
    z = np.linspace(0, 3.01, 150)
    params.set_matter_power(redshifts=z[::-1], kmax=100 * H, nonlinear=True)
    results = camb.get_results(params)
    print("Omega_m =", results.get_Omega("cdm") + results.get_Omega("baryon") + results.get_Omega("nu"),
          "sigma_8 =", results.get_sigma8_0())
    pk = results.get_matter_power_interpolator(nonlinear=True, hubble_units=False, k_hunit=False)
    k = np.geomspace(pk.kmin, 100 * H, 400)
    return results, k, z, pk.P(z, k)


def kernels(table, results):
    """Kernels of all bins at the redshifts of the table of n(z)."""
    z = table["Z_MID"].astype(float)
    chi = results.comoving_radial_distance(z)
    hubble = results.h_of_z(z)
    t, w = np.polynomial.legendre.leggauss(8)
    step = np.diff(z)
    nodes = z[:-1, None] + step[:, None] * (t + 1) / 2
    weights = step[:, None] * w / 2
    chi_nodes = results.comoving_radial_distance(nodes.ravel()).reshape(nodes.shape)
    density, shear = [], []
    for name in table.columns.names:
        if name.startswith("BIN"):
            n = CubicSpline(z, table[name])
            norm = n.integrate(z[0], z[-1])
            nw = n(nodes) * weights / norm
            # efficiency q(z) = int n(z') [1 - chi(z)/chi(z')] dz' over z' > z
            q = [np.sum(nw[i:] * (1 - chi[i] / chi_nodes[i:])) for i in range(len(z))]
            density.append(table[name] / norm * hubble)
            shear.append(1.5 * OMEGA_M * (100 * H / 299792.458)**2 * (1 + z) * chi * np.array(q))
    return z, chi, np.array(density), np.array(shear)


def legendre(ells, x):
    """Functions d_00, d_20, d_22 and d_2-2 for all multipoles up to ells[-1]."""
    result = np.zeros((4, len(ells), len(x)))
    for i, (m, n) in enumerate(((0, 0), (2, 0), (2, 2), (2, -2))):
        start = max(abs(m), abs(n))
        previous = np.zeros_like(x)
        current = {(0, 0): np.ones_like(x), (2, 0): np.sqrt(6) / 4 * (1 - x**2),
                   (2, 2): ((1 + x) / 2)**2, (2, -2): ((1 - x) / 2)**2}[m, n]
        for l in range(start, ells[-1] + 1):
            if l >= ells[0]:
                result[i, l - ells[0]] = current
            a = (l + 1) * np.sqrt((l**2 - m**2) * (l**2 - n**2))
            b = l * np.sqrt(((l + 1)**2 - m**2) * ((l + 1)**2 - n**2))
            c = (2 * l + 1) * (l * (l + 1) * x - m * n)
            following = (c * current - a * previous) / b if l > 0 else x
            previous, current = current, following
    return result


def transform(edges):
    """Matrices from spectra at ELLS to bin-averaged correlation functions.

    The spectra are interpolated linearly, and are zero above ELLS[-1].
    """
    ells = np.arange(ELLS[0], ELLS[-1] + 1)
    interpolation = np.array([np.interp(ells, ELLS, row) for row in np.eye(len(ELLS))]).T
    t, w = np.polynomial.legendre.leggauss(40)
    result = np.empty((4, len(edges) - 1, len(ELLS)))
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        cos_lo, cos_hi = np.cos(np.radians([lo / 60, hi / 60]))
        x = (cos_lo + cos_hi) / 2 + (cos_lo - cos_hi) / 2 * t
        mean = legendre(ells, x) @ (w / 2)
        result[:, i] = (mean * (2 * ells + 1) / (4 * np.pi)) @ interpolation
    return result


def covariance(file):
    """Covariance after scale cuts, and the index of its rows in the transform."""
    index, keep, start = [], [], 0
    for name, function in (("xip", 2), ("xim", 3), ("gammat", 1), ("wtheta", 0)):
        table = file[name].data
        assert file["COVMAT"].header[f"STRT_{len(keep)}"] == start
        mask = np.zeros(len(table), bool)
        for i, row in enumerate(table):
            pair = int(row["BIN1"]), int(row["BIN2"])
            if MIN_ANGLE[name].get(pair, np.inf) <= row["ANG"] <= MAX_ANGLE:
                mask[i] = True
                # tracers are six lens bins followed by four source bins
                a = pair[0] - 1 + (6 if name in ("xip", "xim") else 0)
                b = pair[1] - 1 + (0 if name == "wtheta" else 6)
                index.append((a, b, function, int(row["ANGBIN"])))
        print(name, mask.sum(), "of", len(mask))
        keep.append(mask)
        start += len(table)
    keep = np.concatenate(keep)
    return file["COVMAT"].data[np.ix_(keep, keep)].astype(float), np.array(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits")
    args = parser.parse_args()

    results, k, z, pk = cosmology()
    z_background = np.linspace(0, 4, 401)
    with fits.open(args.file) as file:
        z_lens, chi, density, _ = kernels(file["nz_lens"].data, results)
        z_source, chi_source, _, shear = kernels(file["nz_source"].data, results)
        assert np.array_equal(z_lens, z_source) and np.array_equal(chi, chi_source)
        cov, index = covariance(file)
        first = file["wtheta"].data[:26]
        edges = np.r_[first["ANGLEMIN"], first["ANGLEMAX"][-1]]
        for name in ("xip", "xim", "gammat", "wtheta"):
            assert np.array_equal(file[name].data["ANGLEMIN"][:26], first["ANGLEMIN"])
    np.savez_compressed(
        DATA / "input.npz", k=k, z=z, pk=pk, z_background=z_background,
        chi_background=results.comoving_radial_distance(z_background),
        E_background=results.h_of_z(z_background) / results.h_of_z(0),
        z_kernel=z_lens, chi_kernel=chi,
        clustering=density * np.array(BIAS)[:, None], shear=shear)
    assert np.allclose(cov, cov.T, rtol=1e-10)
    np.savez_compressed(
        DATA / "covariance.npz", covariance=cov[np.tril_indices(len(cov))], index=index,
        transform=transform(edges))


if __name__ == "__main__":
    main()
