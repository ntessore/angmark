"""Tests of the DES Y6 benchmark."""

import numpy as np
import pytest

from angmark.benchmarks import desy6, load


def score(benchmark, diff):
    """Difference in chi-squared for a difference from the reference."""
    return -2 * benchmark.loglike(benchmark.reference() + diff)


@pytest.mark.parametrize("analysis, functions, size", [("1x2pt", (2, 3), 282), ("2x2pt", (0, 1), 378)])
def test_desy6_analyses(analysis, functions, size):
    """Compare the analyses of some of the probes with 3x2pt."""
    with np.load(desy6.DATA / "covariance.npz") as data:
        assert np.isin(data["index"][:, 2], functions).sum() == size  # Sanchez-Cid et al. (2026)
    benchmark, full = load(f"desy6-{analysis}"), load("desy6-3x2pt")
    reference = full.reference()
    n = len(benchmark.problem().tracers)
    np.testing.assert_array_equal(benchmark.reference(), reference[:, -n:, -n:])
    assert benchmark.loglike(benchmark.reference()) == 0

    # adding data can only increase the score
    rng = np.random.default_rng(1)
    diff = 1e-3 * reference * rng.normal(size=reference.shape)
    assert 0 < score(benchmark, diff[:, -n:, -n:]) < score(full, diff)

    # the other probes do not enter
    other = np.zeros((10, 10), bool)
    other[6:, 6:] = True
    if analysis == "1x2pt":
        other = ~other
    assert score(benchmark, (diff * other)[:, -n:, -n:]) == 0


@pytest.mark.parametrize("analysis", ["2x2pt", "3x2pt"])
def test_desy6_score(analysis):
    """Compare the score with a direct sum over the multipoles, for w(theta)."""
    benchmark = load(f"desy6-{analysis}")
    with np.load(desy6.DATA / "covariance.npz") as data:
        transform, index = data["transform"], data["index"]
        lower = data["covariance"]
    n = len(index)
    covariance = np.zeros((n, n))
    covariance[np.tril_indices(n)] = lower
    covariance = np.where(np.tri(n, dtype=bool), covariance, covariance.T)
    if analysis == "2x2pt":
        keep = index[:, 2] < 2
        index, covariance = index[keep], covariance[np.ix_(keep, keep)]

    # difference proportional to 1/l in the first lens bin, linear between desy6.ELLS
    diff = np.zeros_like(benchmark.reference())
    diff[:, 0, 0] = 1e-7 / desy6.ELLS
    ells = np.arange(2, 2001)
    values = np.interp(ells, desy6.ELLS, diff[:, 0, 0])
    edges = np.radians(np.geomspace(2.5, 2.5 * 100**1.3, 27) / 60)
    x = np.cos(edges)
    pl = np.polynomial.legendre.legvander(x, 2001).T
    mean = np.diff(pl[3:] - pl[1:-2], axis=1) / np.diff(x)  # average of (2 l + 1) P_l
    w = values @ mean / (4 * np.pi)
    np.testing.assert_allclose(transform[0] @ diff[:, 0, 0], w, rtol=1e-5)

    xi = np.where((index[:, 0] == 0) & (index[:, 1] == 0) & (index[:, 2] == 0), w[index[:, 3]], 0)
    assert score(benchmark, diff) == pytest.approx(xi @ np.linalg.solve(covariance, xi), rel=1e-4)
