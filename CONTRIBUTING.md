# Contributing

## Adding a benchmark

A benchmark is a subclass of `Benchmark`:

```python
class Half(Benchmark):
    """N5K, half-width bins, original spectra."""
    ...
```

The first line of the docstring is the description in `angmark list`.
A class with a leading underscore is not a benchmark, and can be used for what several benchmarks have in common.

Benchmarks are grouped into suites, which are the packages in `angmark/benchmarks`.
The class above is defined in `n5k/__init__.py`, and is therefore the benchmark `n5k-half`.
A name that is not possible for a class is given explicitly: `class ThreeTimesTwoPoint(Benchmark, name="3x2pt")`.
New classes and packages are found without further changes.
A package can be divided into modules, as long as its `__init__.py` imports all benchmarks.

The class defines the following:

- `problem()` returns a `Problem` with the inputs.
- `reference()` returns the reference spectra.
- `loglike(cl)` returns the logarithm of the likelihood of the given spectra.
- `default = False` is set if the benchmark should only run when it is selected by name.

The score is the $\Delta\chi^2$ between the given and the reference spectra, which is computed from `loglike()`.
Any likelihood can be used, as long as its maximum is at the reference spectra.
The class `GaussianLikelihood` provides `loglike()` for the covariance of Gaussian fields: `class Half(GaussianLikelihood, Benchmark)`.
It uses the reference spectra, the attribute `noise` with the noise spectrum of every tracer, and the attribute `fsky`.
Each multipole stands for all multipoles up to the next one, and the optional attribute `ell_end` is the end of the range of the last one.

The classes are also imported when the benchmarks do not run.
Data should therefore be loaded in the methods, and so should packages that take long to import.

Every suite contains a `README.md`, which explains what is specific to it: the benchmarks, the reference spectra, the origin of the data, and what to cite.
It is shown by `angmark info`, and should therefore be short and without formulas.

The reference spectra can be computed from the inputs by direct quadrature, which requires Numba and SciPy (`pip install -e '.[reference]'`):

```sh
python -m angmark.reference spectra.npz name
```

The choices that this calculation makes about the inputs are listed in `angmark/reference.py`.
