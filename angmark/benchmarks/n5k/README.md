# N5K challenge, original spectra

These benchmarks have the inputs, covariance and spectra of the N5K challenge, for the nonlinear power spectrum.
The benchmarks `n5k-full`, `n5k-half` and `n5k-quarter` are for the three widths of the redshift bins.
They contain all multipoles from 2 to 2000.

The benchmarks `n5k-full-200`, `n5k-half-200` and `n5k-quarter-200` only contain the multipoles below 200, with the same weights.
The final accuracy target of the challenge is Δχ² ≤ 0.2 for these multipoles.
The published times of the challenge also include the higher multipoles.

The original spectra have two known errors:

- They are too large by about 0.03% at most multipoles between 200 and 2000, and by up to 0.02% between 7 and 200. This is due to an approximation of the spherical Bessel functions in the [version of CCL](https://github.com/LSSTDESC/CCL/blob/1439609369d37e532bfc77c39fac772b7e83b644/src/ccl_utils.c#L143) that computed them.
- They use the Limber approximation at the last multipole, 2000. The [threshold](https://github.com/LSSTDESC/N5K/blob/b857473/tests/config_nl.yml) was set to 2000, and the full calculation is only done [below the threshold](https://github.com/LSSTDESC/CCL/blob/1439609369d37e532bfc77c39fac772b7e83b644/pyccl/ccl_cls.i#L29).

The spectra also depend on how the shear kernels are continued below their first sample, at 26 Mpc.
The original calculation sets them to zero there, which changes the shear spectra by several per cent at the lowest multipoles.

An accurate code that continues the kernels to the origin, as in `n5kfix`, is therefore expected to have the following scores:

| Benchmark | Δχ² |
| --- | --- |
| `n5k-full` | 0.58 |
| `n5k-half` | 0.714 |
| `n5k-quarter` | 0.868 |
| `n5k-full-200` | 0.00715 |
| `n5k-half-200` | 0.00781 |
| `n5k-quarter-200` | 0.0113 |

The `n5kfix` suite has the same inputs, and recomputed spectra without these errors.

## Data

The files in `data/` are unchanged copies from https://github.com/LSSTDESC/N5K at commit `7fbb6e7`.
They are distributed under the BSD 3-clause licence in `data/LICENSE`.

## Citation

Leonard et al. (2023), https://arxiv.org/abs/2212.04291
