"""Make the tables of the binny suite.

Requires pybinny 2.4.0 and CAMB:

    python make.py

The redshift distributions are the survey presets of binny, evaluated on our
own redshift grids. The power spectrum and the background are computed by CAMB
for the Planck 2018 cosmology (TT,TE,EE+lowE+lensing).
"""

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent

# Planck 2018, Table 2 of arXiv:1807.06209, TT,TE,EE+lowE+lensing
H0, OMBH2, OMCH2, MNU, TAU, AS, NS = 67.36, .02237, .1200, .06, .0544, 2.0989e-9, .9649

ARCMIN2 = (np.pi / 180 / 60)**2  # square arcmin in steradian
FULL_SKY = 4 * np.pi * (180 / np.pi)**2  # area of the sky in square degrees


def log_grid(zmax, step=.001):
    """Redshifts from 0 to zmax with the given step in ln(1+z)."""
    return np.expm1(np.linspace(0, np.log1p(zmax), round(np.log1p(zmax) / step) + 1))


def step_grid(zmax, step=.002):
    """Redshifts with the given step, and multiples of 0.1 between samples."""
    return np.r_[0., np.arange(step / 2, zmax, step)]


# name: (survey, selection, roles, redshifts, area in deg2, ellipticity scatter per component)
# The grids end where less than 1 in 10^4 galaxies of the Smail distributions remain.
BOTH = ("lens", "source")
BENCHMARKS = {
    # binny has no ellipticity scatter for DES: Table 1 of arXiv:1708.01538
    "des-y1": ("des", {"year": "y1"}, BOTH, log_grid(2.5), 5000., .27),
    "lsst-y1": ("lsst", {"year": "1"}, BOTH, log_grid(4.5), 14000., .26),
    "lsst-y10": ("lsst", {"year": "10"}, BOTH, log_grid(7.), 18000., .26),
    # binny has a scatter of 0.37 for both components together
    "roman-optimistic": ("roman", {"scenario": "hls_optimistic"}, BOTH, log_grid(12.), 2000., .37 / 2**.5),
    "roman-conservative": ("roman", {"scenario": "hls_conservative"}, BOTH, log_grid(12.), 2000., .37 / 2**.5),
    "roman-wide": ("roman", {"scenario": "wide"}, BOTH, log_grid(12.), 18000., .37 / 2**.5),
    # binny has a scatter of 0.3 for both components together
    "euclid-wl": ("euclid", {"year": "nominal"}, ("source",), log_grid(3.5), 15000., .30 / 2**.5),
    # the bins have edges at multiples of 0.1
    "euclid-spec": ("euclid", {"year": "nominal"}, ("lens",), step_grid(3.5), 15000., None),
}


def cosmology():
    """CAMB results, and the tables of the power spectrum and the background."""
    import camb

    pars = camb.set_params(H0=H0, ombh2=OMBH2, omch2=OMCH2, mnu=MNU, tau=TAU, As=AS, ns=NS)
    k = np.geomspace(1e-4, 100., 200)
    z = log_grid(12.5, np.log(13.5) / 80)
    pars.set_matter_power(redshifts=z[::-1], kmax=1.1 * k[-1], nonlinear=True)
    results = camb.get_results(pars)
    power = results.get_matter_power_interpolator(nonlinear=True, hubble_units=False, k_hunit=False)
    zb = log_grid(100., np.log(101.) / 1023)
    tables = {
        "k": k, "z": z, "pk": power.P(z, k),
        "z_background": zb,
        "chi": results.comoving_radial_distance(zb),
        "E": results.hubble_parameter(zb) / H0,
        "Omega_m": pars.omegam, "Omega_b": pars.omegab, "h": H0 / 100, "w0": -1.,
        "A_s": AS, "n_s": NS, "m_nu": MNU,
    }
    return results, tables


def bins(survey, selection, role, z):
    """Normalised bins of a binny preset, and their densities per steradian."""
    from binny.surveys import build_survey_tomography, survey_population_stats

    tomography = build_survey_tomography(survey, role=role, **selection, z=z, include_tomo_metadata=True)
    nz = np.array([tomography.bins[i] for i in sorted(tomography.bins)])
    nz /= np.trapezoid(nz, z)[:, None]
    properties = tomography.spec["sample_properties"]["number_density"]
    if "dndz_deg2" in properties:
        # densities per unit redshift and square degree
        density = np.array(properties["dndz_deg2"]) * np.diff(properties["bin_edges"]) / 3600
    else:
        stats = survey_population_stats(tomography, fraction_mode="parent")
        density = np.array([stats["angular_density_per_bin"][i] for i in sorted(tomography.bins)])
    return nz, density / ARCMIN2


def kernels(results, z, lenses, sources):
    """Distances, and kernels of clustering and shear per unit distance."""
    chi = results.comoving_radial_distance(z)
    hubble = results.hubble_parameter(z) / 299792.458  # in 1/Mpc
    clustering = lenses * hubble
    # efficiency q = int_z^inf n(z') (1 - chi/chi') dz' from splines of n and n/chi
    inverse = np.divide(1, chi, out=np.zeros_like(chi), where=chi > 0)
    total = CubicSpline(z, sources, axis=1).antiderivative()(z)
    weighted = CubicSpline(z, sources * inverse, axis=1).antiderivative()(z)
    efficiency = (total[:, -1:] - total) - chi * (weighted[:, -1:] - weighted)
    amplitude = 1.5 * results.Params.omegam * (H0 / 299792.458)**2
    shear = amplitude * (1 + z) * chi * efficiency
    return chi, clustering, shear


def main():
    results, tables = cosmology()
    np.savez_compressed(HERE / "cosmology.npz", **tables)
    for name, (survey, selection, roles, z, area, sigma) in BENCHMARKS.items():
        nz = {"lens": np.empty((0, len(z))), "source": np.empty((0, len(z)))}
        density = {"lens": np.empty(0), "source": np.empty(0)}
        for role in roles:
            nz[role], density[role] = bins(survey, selection, role, z)
        chi, clustering, shear = kernels(results, z, nz["lens"], nz["source"])
        noise = np.r_[1 / density["lens"], (sigma or 0.)**2 / density["source"]]
        np.savez_compressed(HERE / f"{name}.npz", z=z, chi=chi, clustering=clustering, shear=shear,
                            noise=noise, fsky=area / FULL_SKY)
        print(name, len(z), "redshifts,", len(clustering), "clustering,", len(shear), "shear")


if __name__ == "__main__":
    main()
