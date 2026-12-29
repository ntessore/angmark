"""Make the tables of the binny suite.

Requires pybinny and CAMB, in the versions recorded in requirements.txt:

    python make.py

The redshift distributions are the survey presets of binny. The power spectrum
and the background are computed by CAMB for the Planck 2018 cosmology
(TT,TE,EE+lowE+lensing).
"""

from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline

HERE = Path(__file__).resolve().parent

# Planck 2018, Table 2 of arXiv:1807.06209, TT,TE,EE+lowE+lensing
H0, OMBH2, OMCH2, MNU, TAU, AS, NS = 67.36, .02237, .1200, .06, .0544, 2.0989e-9, .9649

ARCMIN2 = (np.pi / 180 / 60)**2  # square arcmin in steradian
FULL_SKY = 4 * np.pi * (180 / np.pi)**2  # area of the sky in square degrees
TAIL = 1e-4  # fraction of the galaxies that binny may leave beyond the end of a grid


def log_grid(zmax, step=.001):
    """Redshifts from 0 to zmax with the given step in ln(1+z)."""
    return np.expm1(np.linspace(0, np.log1p(zmax), round(np.log1p(zmax) / step) + 1))


def step_grid(zmax, step=.002):
    """Redshifts with the given step, and multiples of 0.01 between samples."""
    return np.r_[0., np.arange(step / 2, zmax, step)]


def preset(survey, role, **selection):
    """Entry of a preset in the survey file of binny."""
    from binny.surveys import load_survey_config

    selection = {"role": role, **selection}
    found = [entry for entry in load_survey_config(survey)["tomography"]
             if all(str(entry.get(key)) == str(value) for key, value in selection.items())]
    entry, = found
    return entry


def tomography(survey, role, selection, **kwargs):
    """Redshifts and bins of a binny preset."""
    from binny.surveys import build_survey_tomography

    result = build_survey_tomography(survey, role=role, **selection, **kwargs)
    return np.asarray(result.z), np.array([result.bins[i] for i in sorted(result.bins)]), result


def analytic(survey, role, selection):
    """Bins of a preset with a fitted form, on a fine grid that ends where binny ends it."""
    from binny.surveys import survey_population_stats

    zmax = tomography(survey, role, selection, tail_tolerance=TAIL)[0][-1]
    z, nz, result = tomography(survey, role, selection, z=log_grid(zmax), include_tomo_metadata=True)
    stats = survey_population_stats(result, fraction_mode="parent")
    density = np.array([stats["angular_density_per_bin"][i] for i in sorted(result.bins)])
    return z, nz, density


def tabulated(survey, role, selection):
    """Bins of a preset with a table, as released, starting from zero at redshift zero."""
    z, nz, _ = tomography(survey, role, selection)
    if z[0] > 0:
        z, nz = np.r_[0., z], np.c_[np.zeros(len(nz)), nz]
    return z, nz


def hard_edges(survey, role, selection, zmax):
    """Bins with hard edges at multiples of 0.01, which lie midway between samples."""
    z, nz, _ = tomography(survey, role, selection, z=step_grid(zmax))
    return z, nz


def refine(z, nz):
    """Read a table linearly on a fine grid that contains its own redshifts."""
    fine = np.union1d(log_grid(z[-1], .002), z)
    return fine, np.array([np.interp(fine, z, values) for values in nz])


def lsst(year, area):
    def make():
        selection = {"year": year}
        z, lenses, lens_density = analytic("lsst", "lens", selection)
        z_sources, sources, source_density = analytic("lsst", "source", selection)
        sigma = preset("lsst", "source", **selection)["sample_properties"]["ellipticity_dispersion"]["sigma_e"]
        assert np.array_equal(z, z_sources)
        return z, lenses, sources, lens_density, source_density, sigma, area, False
    return make


def roman(scenario, area):
    def make():
        selection = {"scenario": scenario}
        z, lenses, lens_density = analytic("roman", "lens", selection)
        z_sources, sources, source_density = analytic("roman", "source", selection)
        # binny has the scatter of both components together
        sigma = preset("roman", "source", **selection)["sample_properties"]["ellipticity_dispersion"]["sigma_e"]
        assert np.array_equal(z, z_sources)
        return z, lenses, sources, lens_density, source_density, sigma / 2**.5, area, False
    return make


def euclid_wl():
    selection = {"year": "nominal"}
    z, sources, density = analytic("euclid", "source", selection)
    # binny has the scatter of both components together
    sigma = preset("euclid", "source", **selection)["sample_properties"]["ellipticity_dispersion"]["sigma_e"]
    return z, None, sources, None, density, sigma / 2**.5, 15000., False


def euclid_spec():
    selection = {"year": "nominal"}
    z, lenses = hard_edges("euclid", "lens", selection, 3.5)
    # densities per unit redshift and square degree
    properties = preset("euclid", "lens", **selection)["sample_properties"]["number_density"]
    density = np.array(properties["dndz_deg2"]) * np.diff(properties["bin_edges"]) / 3600
    return z, lenses, None, density, None, None, 15000., True


def euclid_dr3():
    selection = {"year": "dr3_like"}
    z, bins = refine(*tabulated("euclid", "source", selection))
    density = np.array(preset("euclid", "source", **selection)["sample_properties"]["number_density"]["per_bin"])
    # binny has no scatter and no area for this preset: those of the nominal one
    sigma = preset("euclid", "source", year="nominal")["sample_properties"]["ellipticity_dispersion"]["sigma_e"]
    return z, bins, bins, density, density, sigma / 2**.5, 15000., True


def des_y6():
    selection = {"year": "y6"}
    z, lenses = refine(*tabulated("des", "lens", selection))
    z_sources, sources = refine(*tabulated("des", "source", selection))
    assert np.array_equal(z, z_sources)
    lens = preset("des", "lens", **selection)["sample_properties"]
    source = preset("des", "source", **selection)["sample_properties"]
    statistics = source["published_tomographic_statistics"]
    assert statistics["ellipticity_dispersion"]["convention"] == "per_component"
    return (z, lenses, sources, np.array(lens["angular_density_per_bin_arcmin2"]),
            np.array(statistics["number_density"]["per_bin"]),
            np.array(statistics["ellipticity_dispersion"]["per_bin"]), lens["survey_area_deg2"], True)


def kids(year, statistics=None):
    def make():
        selection = {"year": year}
        z, sources = refine(*tabulated("kids", "source", selection))
        # effective densities and scatter per component, as published
        properties = preset("kids", "source", year=statistics or year)["sample_properties"]
        published = properties["published_shape_statistics"]
        assert published["ellipticity_dispersion"]["convention"] == "per_component"
        density = published["number_density"]
        density = density.get("heymans2012", density)["per_bin"]
        return (z, None, sources, None, np.array(density),
                np.array(published["ellipticity_dispersion"]["per_bin"]), properties["survey_area_deg2"], True)
    return make


def desi(region):
    def make():
        samples = [f"{sample}_{region}" for sample in
                   ("bgs_any", "bgs_bright", "bgs_bright_21p5", "lrg", "elg", "qso")]
        lenses, density, areas = [], [], []
        for sample in samples:
            z, nz = hard_edges("desi", "lens", {"sample": sample}, 3.6)
            properties = preset("desi", "lens", sample=sample)["sample_properties"]
            lenses.extend(nz)
            density.append(properties["weighted_angular_density_arcmin2"])
            areas.append(properties["survey_area_deg2"])
        # the samples cover different areas: the smallest one
        return z, np.array(lenses), None, np.array(density), None, None, min(areas), True
    return make


# name: function that returns the redshifts, the bins of lenses and sources, their densities per
# square arcmin, the ellipticity scatter per component, the area in square degrees, and whether
# the bins are tables that are read linearly.
# binny has no areas for LSST, Roman and Euclid: those of arXiv:1809.01669, arXiv:2112.07681
# and arXiv:1910.09273.
BENCHMARKS = {
    "lsst-y1": lsst("1", 14000.),
    "lsst-y10": lsst("10", 18000.),
    "roman-optimistic": roman("hls_optimistic", 2000.),
    "roman-conservative": roman("hls_conservative", 2000.),
    "roman-wide": roman("wide", 18000.),
    "euclid-wl": euclid_wl,
    "euclid-spec": euclid_spec,
    "euclid-dr3": euclid_dr3,
    "des-y6": des_y6,
    "kids-450": kids("450"),
    "kids-kv450": kids("kv450"),
    "kids-1000": kids("1000"),
    # binny has no published statistics and no area for this calibration: those of KiDS-1000
    "kids-1000-vdb22": kids("1000_vdb22", "1000"),
    "kids-legacy": kids("legacy"),
    "desi-ngc": desi("ngc"),
    "desi-sgc": desi("sgc"),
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


def kernels(results, z, lenses, sources, order):
    """Distances, and kernels of clustering and shear per unit distance."""
    chi = results.comoving_radial_distance(z)
    hubble = results.hubble_parameter(z) / 299792.458  # in 1/Mpc
    clustering = lenses * hubble
    # efficiency q = int_z^inf n(z') (1 - chi/chi') dz' from splines of n and n/chi
    inverse = np.divide(1, chi, out=np.zeros_like(chi), where=chi > 0)
    total = make_interp_spline(z, sources, k=order, axis=1).antiderivative()(z)
    weighted = make_interp_spline(z, sources * inverse, k=order, axis=1).antiderivative()(z)
    efficiency = (total[:, -1:] - total) - chi * (weighted[:, -1:] - weighted)
    amplitude = 1.5 * results.Params.omegam * (H0 / 299792.458)**2
    shear = amplitude * (1 + z) * chi * efficiency
    return chi, clustering, shear


def main():
    results, tables = cosmology()
    np.savez_compressed(HERE / "cosmology.npz", **tables)
    for name, make in BENCHMARKS.items():
        z, lenses, sources, lens_density, source_density, sigma, area, table = make()
        noise = []
        if lenses is None:
            lenses = np.empty((0, len(z)))
        else:
            noise.extend(ARCMIN2 / np.asarray(lens_density))
        if sources is None:
            sources = np.empty((0, len(z)))
        else:
            noise.extend(ARCMIN2 * np.asarray(sigma)**2 / np.asarray(source_density))
        lenses, sources = (nz / np.trapezoid(nz, z)[:, None] for nz in (lenses, sources))
        # tables are linear between their redshifts, other bins are smooth
        chi, clustering, shear = kernels(results, z, lenses, sources, 1 if table else 3)
        np.savez_compressed(HERE / f"{name}.npz", z=z, chi=chi, clustering=clustering, shear=shear,
                            noise=noise, fsky=area / FULL_SKY, table=table)
        print(name, len(z), "redshifts to", round(z[-1], 3), len(clustering), "clustering,", len(shear), "shear,",
              "noise", min(noise), max(noise), "fsky", area / FULL_SKY)


if __name__ == "__main__":
    main()
