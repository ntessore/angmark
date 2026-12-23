"""Benchmark codes for angular power spectra."""

from importlib.metadata import version

from .benchmark import Benchmark, GaussianLikelihood
from .problem import Problem, Tracer

__version__ = version("angmark")
__all__ = ["Benchmark", "GaussianLikelihood", "Problem", "Tracer"]
