"""The benchmarks.

Every module in this folder is a suite of benchmarks. The benchmarks are the
subclasses of Benchmark in the module. The class Half in the module n5k is the
benchmark "n5k-half". Modules and classes with a leading underscore are left
out.
"""

import sys
from importlib import import_module
from pkgutil import iter_modules

from ..benchmark import Benchmark


def list_suites():
    """Names of all suites."""
    return [module.name for module in iter_modules(__path__) if not module.name.startswith("_")]


def list_benchmarks(suite):
    """Benchmarks of a suite, as {name: class}."""
    module = import_module(f"{__name__}.{suite}")
    benchmarks = {}
    for cls in vars(module).values():
        if not isinstance(cls, type) or not issubclass(cls, Benchmark) or cls.__name__.startswith("_"):
            continue
        if not f"{cls.__module__}.".startswith(f"{module.__name__}."):
            continue  # imported from another suite
        name = f"{suite}-{cls.name}"
        if name in benchmarks:
            raise ValueError(f"there are two benchmarks with the name {name}")
        benchmarks[name] = cls
    return benchmarks


def load(name):
    """Create a benchmark by name."""
    return list_benchmarks(name.partition("-")[0])[name]()


def select(names):
    """Names of the benchmarks for a list of suites and benchmarks.

    Without names, these are the benchmarks that run by default.
    """
    suites = list_suites()
    if not names:
        return [name for suite in suites for name, cls in list_benchmarks(suite).items() if cls.default]
    selected = []
    for name in names:
        suite = name.partition("-")[0]
        benchmarks = list_benchmarks(suite) if suite in suites else {}
        if name != suite and name not in benchmarks or not benchmarks:
            sys.exit(f"angmark: error: unknown benchmark {name}, see angmark list")
        selected += benchmarks if name == suite else [name]
    return list(dict.fromkeys(selected))
