"""The benchmarks.

Every package in this folder is a benchmark, and every module in the package is
a case of the benchmark. The case "half" of the benchmark "n5k" has the name
"n5k-half". Names with a leading underscore are left out.
"""

import sys
from importlib import import_module
from pathlib import Path
from pkgutil import iter_modules

HERE = Path(__file__).resolve().parent


def list_modules(path):
    """Names of the modules and packages in a folder, without a leading underscore."""
    return [module.name for module in iter_modules([str(path)]) if not module.name.startswith("_")]


def list_benchmarks():
    """Names of all benchmarks."""
    return list_modules(HERE)


def list_cases(benchmark):
    """Names of all cases of a benchmark."""
    return [f"{benchmark}-{case}" for case in list_modules(HERE / benchmark)]


def load(name):
    """Import a benchmark or a case by name."""
    return import_module(f"{__name__}.{name.replace('-', '.')}")


def select_cases(names):
    """Names of the given cases and of all cases of the given benchmarks.

    Without names, these are the cases of the benchmarks that run by default.
    """
    cases = []
    for name in names or [name for name in list_benchmarks() if load(name).DEFAULT]:
        benchmark = name.partition("-")[0]
        known = list_cases(benchmark) if benchmark in list_benchmarks() else []
        if name != benchmark:
            known = [case for case in known if case == name]
        if not known:
            sys.exit(f"angmark: error: unknown benchmark {name}, see angmark list")
        cases += known
    return list(dict.fromkeys(cases))
