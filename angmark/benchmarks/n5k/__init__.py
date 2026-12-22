"""N5K challenge, with the original spectra."""

from pathlib import Path

import numpy as np

from ...problem import Problem, Target, Tracer, gaussian_chi2

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DESCRIPTION = "N5K challenge, original spectra"
DEFAULT = False  # n5kfix has the same inputs and more accurate spectra
NG, NS = 10, 5  # numbers of clustering and shear bins
ELLS = np.unique(np.geomspace(2, 2000, 128).astype(int))


def problem(name, width):
    """Tables of the N5K repository."""
    pk = np.load(DATA / "input/pk.npz")
    background = np.load(DATA / "input/background.npz")
    kernels = np.load(DATA / f"input/kernels_{width}width.npz")
    tracers = [Tracer(kind, kernels[f"z_{key}"], kernels[f"chi_{key}"], kernel)
               for kind, key in (("clustering", "cl"), ("shear", "sh"))
               for kernel in kernels[f"kernels_{key}"]]
    return Problem(
        name=name,
        ells=ELLS,
        k=pk["k"],
        z=pk["z"],
        pk=pk["pk_nl"],
        background={"z": background["z"], "chi": background["chi"], "E": background["Ez"]},
        cosmology={"Omega_m": .3156, "Omega_b": .0492, "h": .6727, "w0": -1.,
                   "A_s": 2.12107e-9, "n_s": .9645},
        tracers=tracers,
    )


def original(width):
    """Spectra released by the N5K challenge."""
    n = NG + NS
    pairs = {
        "gg": [(i, j) for i in range(NG) for j in range(i, NG)],
        "gs": [(i, j) for i in range(NG) for j in range(NG, n)],
        "ss": [(i, j) for i in range(NG, n) for j in range(i, n)],
    }
    files = {tag: np.load(DATA / f"tests/benchmarks_nl_{width}_cl{tag}.npz") for tag in pairs}
    cl = np.empty((len(files["gg"]["ls"]), n, n))
    for tag, indices in pairs.items():
        for (i, j), values in zip(indices, files[tag]["cls"]):
            cl[:, i, j] = cl[:, j, i] = values
    return cl


def integrate(y, x):
    """Trapezoidal rule for every column of y."""
    return np.diff(x) @ (y[1:] + y[:-1]) / 2


def target(cl, width):
    """The given reference spectra, with the N5K covariance."""
    # 40 lenses and 27 sources per square arcmin, ellipticity scatter 0.28
    dndz = np.load(DATA / f"input/dNdzs_{width}width.npz")
    density_cl = integrate(dndz["dNdz_cl"], dndz["z_cl"])
    density_sh = integrate(dndz["dNdz_sh"], dndz["z_sh"])
    density_cl *= 40 / density_cl.sum()
    density_sh *= 27 / density_sh.sum()
    noise = np.diag(np.r_[1 / density_cl, .28**2 / density_sh] / (180 * 60 / np.pi)**2)

    # half the difference of squared bin edges, for 40% of the sky
    ells = ELLS.astype(float)
    edges = np.r_[ells, ells[-1]**2 / ells[-2]]
    nmodes = .4 / 2 * np.diff(edges**2)
    return Target(cl, gaussian_chi2(cl, noise, nmodes))
