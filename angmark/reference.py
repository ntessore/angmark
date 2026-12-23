"""Compute reference spectra for benchmarks by direct quadrature.

Every integral is computed with Gauss-Legendre rules between the knots of the
splines which represent the inputs. Requires Numba and SciPy.

The tables of a benchmark do not specify the inputs between and beyond their
samples. The calculation makes the following choices:

- The power spectrum is interpolated to 1500 wavenumbers with a cubic spline of
  its logarithm in ln k. The square root of the result is a cubic spline in
  ln k and in redshift. The power is zero outside the table.
- Distances are a cubic spline in redshift through the samples of the kernels
  and the origin, continued with the background table above the last sample.
- Clustering kernels per unit redshift are cubic splines in redshift. They are
  zero at the origin if it is not in the table.
- Shear kernels are divided by their prefactor. The resulting lensing efficiency
  is a cubic spline in redshift, with a value of one at the origin.
- For tracers that are not smooth, the kernel per unit redshift or the lensing
  efficiency is linear between the samples instead of a cubic spline.
- All kernels are zero above the last sample.

Benchmarks that only differ in the values of the kernels can be computed
together, which takes about the same time as a single one.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numba as nb
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import jv

from .benchmarks import load, select


def radial_inputs(problem, x):
    """Redshifts and kernels per unit distance at the distances x > 0.

    The kernels of shear are divided by x^2.
    """
    z, chi = problem.tracers[0].z, problem.tracers[0].chi
    background = problem.background
    origin = z[0] > 0  # the origin is missing from the tables
    later = background["z"] > z[-1]
    zs = np.r_[0., z] if origin else z
    redshifts = np.r_[zs, background["z"][later]]
    distances = np.r_[np.r_[0., chi] if origin else chi, background["chi"][later]]
    distance = CubicSpline(redshifts, distances)
    zx = CubicSpline(distances, redshifts)(np.minimum(x, chi[-1]))
    dzdx = CubicSpline(redshifts, 1 / distance(redshifts, 1))(zx)

    h = problem.cosmology["h"] * 100 / 299792.458
    amplitude = 1.5 * problem.cosmology["Omega_m"] * h**2
    radial = []
    for tracer in problem.tracers:
        if tracer.type == "clustering":
            # spline of the kernel per unit redshift, zero at a missing origin
            values = tracer.kernel * distance(z, 1)
            if origin:
                values = np.r_[0., values]
            factor = dzdx
        else:
            # spline of the efficiency q, one at the origin, where W = 0
            i = 0 if origin else 1
            values = np.r_[1., tracer.kernel[i:] / (amplitude * chi[i:] * (1 + z[i:]))]
            factor = amplitude * (1 + zx) / x
        if not tracer.smooth:
            values = np.interp(zx, zs, values)
        else:
            values = CubicSpline(zs, values, extrapolate=False)(zx)
        radial.append(factor * np.nan_to_num(values))
    radial = np.array(radial)
    radial[:, x > chi[-1]] = 0.
    return zx, radial


def redshift_distances(problem, z):
    """Distances of the redshifts z, by bisection of the spline of z(x)."""
    lo = np.zeros(len(z))
    hi = np.full(len(z), problem.tracers[0].chi[-1])
    for _ in range(60):
        mid = (lo + hi) / 2
        below = radial_inputs(problem, np.maximum(mid, 1e-9))[0] < z
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return lo


def num_points(phase, factor):
    """Number of Gauss-Legendre points for half the change in phase."""
    return np.ceil(factor * (phase / 2 + 1.5 * phase**(1/3) + 5)).astype(int)


def composite_rule(edges, n):
    """Gauss-Legendre rule with n[i] points between edges[i] and edges[i+1]."""
    x, w = [], []
    for m in np.unique(n):
        t, v = np.polynomial.legendre.leggauss(m)
        i = np.flatnonzero(n == m)
        centre = (edges[i] + edges[i+1]) / 2
        radius = (edges[i+1] - edges[i]) / 2
        x.append((centre[:, None] + radius[:, None] * t).ravel())
        w.append((radius[:, None] * v).ravel())
    x, w = np.concatenate(x), np.concatenate(w)
    order = np.argsort(x)
    return x[order], w[order]


class Inputs:
    """Splines of the tables, and quadrature rules between their knots.

    The problems must only differ in the values of the kernels.
    """

    def __init__(self, problems, factor_x, factor_k, k_dense):
        self.factor_x = factor_x
        self.problems = problems
        first = problems[0]
        chi = first.tracers[0].chi
        for problem in problems:
            assert np.array_equal(problem.pk, first.pk)
            for tracer in problem.tracers:
                assert np.array_equal(tracer.chi, chi)
        self.xmax = chi[-1]

        # T = sqrt(P) as a cubic spline in ln k and redshift
        self.zt = first.z
        lnk = np.linspace(np.log(first.k[0]), np.log(first.k[-1]), 1500)
        lnp = CubicSpline(np.log(first.k), np.log(first.pk), axis=1)(lnk)
        T = CubicSpline(lnk, np.exp(.5 * lnp), axis=1)

        # knots in distance, without intervals of rounding error
        inside = (self.zt > 0) & (self.zt < first.tracers[0].z[-1])
        knots = redshift_distances(first, self.zt)[inside]
        knots = np.unique(np.r_[0., chi, knots])
        keep = np.diff(knots) > 1e-9
        self.knots = np.r_[knots[:-1][keep], knots[-1]]

        # rule in ln k, resolving the phase 2 k xmax up to k_dense
        step = np.diff(lnk)
        upper = np.exp(lnk[1:])
        n = np.where(upper < k_dense,
                     num_points(step * upper * self.xmax, factor_k),
                     int(np.ceil(4 * factor_k)))
        lnk, weight = composite_rule(lnk, n)
        self.k = np.exp(lnk)
        self.weight = weight * self.k**3 * 2 / np.pi

        # coefficients of the spline in redshift for every k
        self.coef = CubicSpline(self.zt, T(lnk), axis=0).c

    def distance_rule(self, kmax):
        """Kernels times weights, and redshift intervals, for all k <= kmax."""
        n = num_points(kmax * np.diff(self.knots) / 2, self.factor_x)
        x, w = composite_rule(self.knots, n)
        radial = []
        for problem in self.problems:
            z, values = radial_inputs(problem, x)
            radial.append(values)
        radial = np.concatenate(radial)
        support = []
        for values in radial:
            i = np.flatnonzero(np.abs(values) > 1e-22 * np.abs(values).max())
            support.append((i[0], i[-1] + 1))
        seg = np.clip(np.searchsorted(self.zt, z, "right") - 1, 0, len(self.zt) - 2)
        return x, radial * w, seg, z - self.zt[seg], np.array(support)


@nb.njit(parallel=True)
def taylor_steps(u, d, dy, l, block):
    """Fill u and u' by Taylor steps of u'' = (l(l+1)/y^2 - 1) u.

    The values at every block-th point are given.
    """
    L = l * (l + 1.)
    N = len(u)
    for b in nb.prange((N - 1) // block + 1):
        a = np.empty(26)
        for m in range(max(b * block, 1), min((b + 1) * block, N) - 1):
            y = m * dy
            a[0] = u[m]
            a[1] = d[m]
            for n in range(24):
                q = (L - y*y) * a[n] - n * (n - 1) * a[n]
                if n > 0:
                    q -= 2 * y * a[n-1] + 2 * y * (n + 1) * n * a[n+1]
                if n > 1:
                    q -= a[n-2]
                a[n+2] = q / (y*y * (n + 2) * (n + 1))
            value = 0.
            slope = 0.
            for n in range(25, -1, -1):
                value = value * dy + a[n]
            for n in range(25, 0, -1):
                slope = slope * dy + n * a[n]
            u[m+1] = value
            d[m+1] = slope


def bessel_table(l, ymax, dy, pool, block=400):
    """Table of u = y j_l(y) and u' with step dy, and the start of its support."""
    y = np.arange(int(ymax / dy) + 3) * dy
    y[0] = 1e-300
    u, d = np.zeros(len(y)), np.zeros(len(y))
    # Bessel routine below and around the turning point, and at every block
    start = np.arange(1, min(int((l + 50.5) / dy) + block, len(y)))
    i = np.unique(np.r_[start, np.arange(0, len(y), block)[1:]])

    def bessel(order):
        return np.concatenate(list(pool.map(
            lambda part: jv(order, part), np.array_split(y[i], 64))))

    norm = np.sqrt(np.pi * y[i] / 2)
    ui = norm * bessel(l + .5)
    di = (l + 1) / y[i] * ui - norm * bessel(l + 1.5)
    u[i], d[i] = ui, di
    taylor_steps(u, d, dy, l, block)
    u[i], d[i] = ui, di
    ymin = y[np.argmax(np.abs(u) > 1e-40)] if l > 20 else 0.
    return np.stack((u, d), axis=1), ymin


@nb.njit(parallel=True, fastmath=True)
def transfer(k, coef, x, radial, seg, dz, support, table, dy, ymin, L):
    """Integrals over x of kernel, T and j_l, for every k and kernel.

    The Bessel function is a quintic Hermite interpolation of the table.
    """
    out = np.zeros((len(k), len(radial)))
    for i in nb.prange(len(k)):
        g = np.empty(len(x))
        first = np.searchsorted(x, ymin / k[i])
        for j in range(first, len(x)):
            y = k[i] * x[j]
            m = int(y / dy)
            t = y / dy - m
            y0 = m * dy
            y1 = y0 + dy
            f0, d0 = table[m, 0], table[m, 1] * dy
            f1, d1 = table[m+1, 0], table[m+1, 1] * dy
            s0 = (L / (y0*y0) - 1) * f0 * dy*dy if m > 0 else 0.
            s1 = (L / (y1*y1) - 1) * f1 * dy*dy
            A = f1 - f0 - d0 - s0/2
            B = d1 - d0 - s0
            C = s1 - s0
            u = t * (6*A - 3*B + C/2)
            u = t * (-15*A + 7*B - C + u)
            u = t * (10*A - 4*B + C/2 + u)
            u = f0 + t * (d0 + t * (s0/2 + u))
            s, e = seg[j], dz[j]
            T = ((coef[0, s, i]*e + coef[1, s, i])*e + coef[2, s, i])*e + coef[3, s, i]
            g[j] = u / y * T
        for b in range(len(radial)):
            total = 0.
            for j in range(max(first, support[b, 0]), support[b, 1]):
                total += g[j] * radial[b, j]
            out[i, b] = total
    return out


def spectra(problems, ells, factor_x=1., factor_k=1., k_dense=2., dy=.05):
    """Spectra of shape (problem, multipole, tracer, tracer)."""
    inputs = Inputs(problems, factor_x, factor_k, k_dense)
    k = inputs.k
    # the rule in distance depends on the largest k, so split the range
    edges = np.r_[0, .3, 1, 2, 4, 8, 16, 32, 64, np.inf]
    groups = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        i = np.flatnonzero((k > lo) & (k <= hi))
        if len(i):
            coef = np.ascontiguousarray(inputs.coef[:, :, i])
            groups.append((i, coef, inputs.distance_rule(min(hi, k[-1]))))

    shear = np.array([tracer.type == "shear" for tracer in problems[0].tracers])
    n = len(shear)
    result = np.empty((len(problems), len(ells), n, n))
    with ThreadPoolExecutor() as pool:
        for il, l in enumerate(ells):
            start = perf_counter()
            table, ymin = bessel_table(l, k[-1] * inputs.xmax, dy, pool)
            D = np.zeros((len(k), len(problems) * n))
            for i, coef, rule in groups:
                D[i] = transfer(k[i], coef, *rule, table, dy, ymin, l * (l + 1.))
            D = D.reshape(len(k), len(problems), n)
            D[:, :, shear] *= np.sqrt((l + 2.) * (l + 1) * l * (l - 1)) / k[:, None, None]**2
            result[:, il] = np.einsum("k,kpa,kpb->pab", inputs.weight, D, D, optimize=True)
            print(f"l = {l}: {perf_counter() - start:.1f} s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(prog="python -m angmark.reference", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, metavar="spectra.npz", help="output file for the spectra")
    parser.add_argument("benchmark", nargs="+", help="names of the benchmarks or suites")
    parser.add_argument("--save-ells", type=Path, metavar="ells.npz", help="output file for the multipoles")
    parser.add_argument("--ells", type=int, nargs="+", help="multipoles (default: all of the benchmark)")
    parser.add_argument("--factor-x", type=float, default=1., help="factor for the number of points in distance")
    parser.add_argument("--factor-k", type=float, default=1., help="factor for the number of points in ln k")
    parser.add_argument("--k-dense", type=float, default=2., help="resolve oscillations up to this k in 1/Mpc")
    parser.add_argument("--dy", type=float, default=.05, help="step of the Bessel function table")
    args = parser.parse_args()
    if any(path.suffix != ".npz" for path in (args.output, args.save_ells) if path):
        parser.error("the names of the output files must end in .npz")
    names = select(args.benchmark)
    problems = [load(name).problem() for name in names]
    ells = args.ells or problems[0].ells.tolist()
    result = spectra(problems, ells, args.factor_x, args.factor_k, args.k_dense, args.dy)
    np.savez_compressed(args.output, **dict(zip(names, result)))
    if args.save_ells:
        np.savez_compressed(args.save_ells, **{name: np.array(ells) for name in names})


if __name__ == "__main__":
    main()
