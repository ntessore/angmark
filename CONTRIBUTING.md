# Contributing

## Adding a benchmark

Every package in `angmark/benchmarks` is a benchmark, and every module in the package is a case of the benchmark.
For example, `n5k/half.py` is the case `n5k-half` of the benchmark `n5k`.
There is no list of benchmarks that has to be updated.

The package contains the following:

- `__init__.py` defines `DESCRIPTION`, which is one line for `angmark list`, and `DEFAULT`, which is whether the benchmark runs if no names are given. Functions that are shared by the cases can be defined here as well.
- `README.md` explains what is specific to the benchmark: the cases, the reference spectra, the origin of the data, and what to cite. It is also shown by `angmark info`, and should therefore be short and without formulas.

Each case defines two functions:

- `problem()` returns a `Problem` with the inputs.
- `target()` returns a `Target` with the reference spectra, and a function for the $\Delta\chi^2$ of a difference.

Every benchmark has at least one case.

Other modules in the package, such as a script that creates the data, need a name with a leading underscore.

The reference spectra can be computed from the inputs by direct quadrature, which requires Numba and SciPy (`pip install -e '.[reference]'`):

```sh
python -m angmark.reference output.npz name-of-benchmark
```

The choices that this calculation makes about the inputs are listed in `angmark/reference.py`.
