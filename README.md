# Angmark

![The command angmark run fills in a table with the score and the times of each benchmark](https://raw.githubusercontent.com/ntessore/angmark/main/docs/run.gif)

This repository contains benchmarks for codes that compute angular power spectra.
The benchmarks measure whether a code is accurate enough for a given survey, and how fast it is.
They are intended in particular for calculations without the Limber approximation.
Each benchmark consists of tabulated inputs, reference spectra, and a description of how the reference was computed.
The repository does not contain the codes themselves.

The available benchmarks are shown by `angmark list`, and explained by `angmark info`.

## Usage

Install the package in the environment of the code to be tested:

```sh
pip install angmark
```

The code is called through a wrapper, which is a Python file with a few functions.
The following command creates a wrapper that can be filled in:

```sh
angmark create my_wrapper.py
```

The benchmarks are then run with

```sh
angmark run my_wrapper.py
```

This runs all benchmarks that are marked with a star by `angmark list`.
The original N5K spectra are not among them, since the recomputed spectra have the same inputs and are more accurate.
Related benchmarks form a suite, such as `n5k-full`, `n5k-half` and `n5k-quarter` in the suite `n5k`.
Other benchmarks are selected by giving one or more names of benchmarks or suites after the wrapper:

```sh
angmark run my_wrapper.py n5k n5kfix-full
```

For each benchmark, the code is set up once and run several times, as set by `--repeat`.
The command prints one line for each benchmark, with the following quantities:

- The $\Delta\chi^2$ between the computed spectra and the reference, for the covariance described by each benchmark. This is the mean over the runs. The minimum and maximum are given in parentheses if they differ.
- The wall-clock time of each function of the wrapper. This is the shortest time of all runs, which generally excludes compilation in the first run.

The number of threads is not controlled by the benchmark, and should be stated with the timings.

## Using the results elsewhere

Two more commands run the benchmarks for further analysis, and select them in the same way.
The first one prints the results in JSON format, with one line for each benchmark:

```sh
angmark json my_wrapper.py > results.jsonl
```

The line contains the values of every run, with times in seconds, together with the software versions, the processor, and the environment variables for the number of threads.
Anything that the code itself prints goes to the standard error.

The second one runs the code once for each benchmark, and saves the spectra:

```sh
angmark spectra my_wrapper.py spectra.npz
```

The file contains an array of shape `(ells, tracers, tracers)` for each benchmark, under the name of the benchmark.
With `--save-ells=ells.npz`, the multipoles are saved in a second file under the same names.

## Information about the benchmarks

The following command explains the benchmarks of a suite and their reference spectra:

```sh
angmark info n5kfix
```

It also shows the origin of the data, and the publications behind the benchmarks.
Please cite these publications if you use the benchmarks.
Without a name, the command explains the benchmarks that are run by default.

## Wrapping a code

The wrapper defines the following functions:

```python
def setup(problem):
    """Prepare everything that does not depend on cosmology or tracers."""
    return state, metadata

def run(state, problem):
    """Compute the spectra."""
    return result

def finalize(state, result):
    """Return the spectra as a NumPy array of shape (ells, tracers, tracers)."""
    return cl
```

The file created by `angmark create` describes these functions and the contents of `problem`.
The settings of the code can be chosen for each benchmark in `setup()`, for example from the multipoles in `problem.ells`.
They can be recorded in the dictionary `metadata`, which is copied to the output of `angmark json`.

The inputs are the tables of the benchmark, without any processing.
They consist of the power spectrum $P(k, z)$, the background, and the kernels $W(\chi)$ of the tracers.
The spectra are

$$C_\ell^{ab} = \frac{2}{\pi} \int_0^\infty \Delta_\ell^a(k) \, \Delta_\ell^b(k) \, k^2 \, dk \;,$$

where the clustering and shear tracers have

$$\Delta_\ell^{\rm clustering}(k) = \int_0^\infty W(\chi) \, \sqrt{P(k, z(\chi))} \, j_\ell(k\chi) \, d\chi \;,$$

$$\Delta_\ell^{\rm shear}(k) = \sqrt{\frac{(\ell+2)!}{(\ell-2)!}} \int_0^\infty W(\chi) \, \sqrt{P(k, z(\chi))} \, \frac{j_\ell(k\chi)}{(k\chi)^2} \, d\chi \;.$$

A code is free to choose how it interpolates and extrapolates the tables.
These choices affect the score. Those made for our own reference spectra are listed in [`angmark/reference.py`](https://github.com/ntessore/angmark/blob/main/angmark/reference.py).
Every tracer states whether its kernel is smooth. A kernel that is not smooth has jumps, and its table is meant to be read linearly between the samples.

## Including a wrapper in your package

A code can come with its own wrapper, for example as the module `mycode/angmark.py` in the package `mycode`.
With the option `-m`, the wrapper is given by the name of the module, as in `python -m`:

```sh
angmark run -m mycode.angmark
```

The option is also available for `angmark json` and `angmark spectra`.
The wrapper does not need to import Angmark, which can therefore remain an optional installation for the users of the code.
Both packages must be installed in the same environment.

## Contributing

New benchmarks are welcome.
The steps are described in [CONTRIBUTING.md](https://github.com/ntessore/angmark/blob/main/CONTRIBUTING.md).

## Licence

The code and the recomputed spectra are distributed under the MIT licence in `LICENSE`.
The licence of the data is given in the description of each suite.
