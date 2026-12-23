"""Benchmark codes for angular power spectra."""

import argparse
import importlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from rich import box
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.table import Table

from . import __version__, benchmarks
from .benchmarks import list_benchmarks, list_suites, load, select

USAGE = f"""usage: angmark [-h] [--version] command ...

{__doc__}

common commands:
    create   create a wrapper
    run      run benchmarks
    list     list benchmarks
    info     explain benchmarks
"""
INTRO = f"""{USAGE}
To get started:

    angmark create my_wrapper.py
    angmark run my_wrapper.py

Use angmark --help for all commands.
"""
HELP = f"""{USAGE}
analysis commands:
    json     print results as JSON
    spectra  save benchmark spectra

options:
    -h, --help  show this help
    --version   show the version

Use angmark command --help for the options of a command.
"""
HEADERS = {"chi2": "Δχ²", "setup": "setup", "run": "run", "finalize": "finalize"}
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMBA_NUM_THREADS")


def import_file(path):
    """Import a wrapper from a Python file."""
    path = Path(path).resolve()
    if not path.is_file():
        raise SystemExit(f"{path.name} does not exist, use angmark create to make it")
    sys.path.append(str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    wrapper = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(path.stem, wrapper)
    spec.loader.exec_module(wrapper)
    return wrapper


def import_module(name):
    """Import a wrapper by its module name, also from the current directory like python -m."""
    sys.path.append(os.getcwd())
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        # other modules can be missing if the wrapper exists but fails to import
        if error.name and f"{name}.".startswith(f"{error.name}."):
            raise SystemExit(f"module {name} not found, is it installed in the environment of angmark?") from None
        raise


def load_wrapper(name, module=False):
    """Import a wrapper, which defines setup() and run(), from a file or as a module."""
    wrapper = import_module(name) if module else import_file(name)
    for function in ("setup", "run"):
        if not callable(getattr(wrapper, function, None)):
            raise SystemExit(f"{Path(name).name} does not define {function}()")
    if not hasattr(wrapper, "finalize"):
        wrapper.finalize = lambda state, result: np.asarray(result)
    return wrapper


def measure(wrapper, name, repeat):
    """Run a wrapped code repeatedly for the benchmark with the given name.

    Returns the times, scores and metadata as {quantity: values}, the multipoles,
    and the last spectra.
    """
    benchmark = load(name)
    problem, reference = benchmark.problem()._replace(name=name), benchmark.reference()
    best = benchmark.loglike(reference)
    start = perf_counter()
    returned = wrapper.setup(problem)
    results = {"chi2": [], "setup": [perf_counter() - start], "run": [], "finalize": []}
    if not isinstance(returned, tuple) or len(returned) != 2 or not isinstance(returned[1], dict):
        raise SystemExit("setup() must return the state and a dictionary with metadata")
    state, metadata = returned
    results["metadata"] = json.loads(json.dumps(metadata))  # copy, which fails before the runs

    for _ in range(repeat):
        start = perf_counter()
        result = wrapper.run(state, problem)
        stop = perf_counter()
        cl = wrapper.finalize(state, result)
        results["finalize"].append(perf_counter() - stop)
        results["run"].append(stop - start)

        cl = np.asarray(cl)
        if cl.shape != reference.shape:
            raise SystemExit(f"wrapper returned shape {cl.shape}, expected {reference.shape}")
        results["chi2"].append(float(2 * (best - benchmark.loglike(cl))))
    return results, problem.ells, cl


def best_time(values):
    """Shortest time with its unit."""
    best = min(values)
    units = ((1, "s"), (1e-3, "ms"), (1e-6, "µs"), (1e-9, "ns"))
    scale, unit = next((u for u in units if best >= .9995 * u[0]), units[-1])
    return f"{best / scale:.3g}\N{NO-BREAK SPACE}{unit}"


def mean_score(values):
    """Mean, followed by minimum and maximum if they differ from it."""
    lo, mid, hi = (f"{value:.3g}" for value in (min(values), np.mean(values), max(values)))
    return mid + (f" ({lo}–{hi})" if lo != hi else "")


def cpu():
    """Name of the processor, as far as it can be found."""
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine()


def environment():
    """Software and hardware, without anything that identifies the user."""
    return {
        "angmark": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "system": f"{platform.system()} {platform.machine()}",
        "cpu": cpu(),
        "threads": {name: os.environ[name] for name in THREADS if name in os.environ},
    }


def create(args):
    """Create a wrapper from the template."""
    if args.wrapper.suffix != ".py":
        raise SystemExit("the name of the wrapper must end in .py")
    template = (Path(__file__).parent / "template.py").read_text(encoding="utf-8")
    try:
        with args.wrapper.open("x", encoding="utf-8") as file:
            file.write(template)
    except FileExistsError:
        raise SystemExit(f"{args.wrapper} already exists") from None
    print(f"Created {args.wrapper}, which describes how to call your code. To run the benchmarks:\n\n"
          f"    angmark run {args.wrapper}\n")


def show(args):
    """List the benchmarks."""
    table = Table("  benchmark", "description", box=box.HORIZONTALS, caption_justify="left",
                  caption="* runs by default")
    for suite in list_suites():
        for name, cls in list_benchmarks(suite).items():
            description = (cls.__doc__ or "").partition("\n")[0].rstrip(".")
            table.add_row(("* " if cls.default else "  ") + name, description)
    print("Use angmark info with the name of a benchmark for details.\n")
    Console().print(table)


def info(args):
    """Print the READMEs of the benchmarks."""
    suites = dict.fromkeys(name.partition("-")[0] for name in select(args.benchmark))
    console = Console()
    for suite in suites:
        readme = Path(benchmarks.__file__).parent / suite / "README.md"
        console.print(Markdown(readme.read_text(encoding="utf-8")))


def results_table(rows, repeat):
    """Table of the results, with rows given as {name: cells}."""
    runs = "1 run" if repeat == 1 else f"{repeat} runs"
    table = Table("benchmark", *HEADERS.values(), box=box.HORIZONTALS, caption_justify="left",
                  caption=f"Best time of {runs}, after a single setup.")
    table.columns[0].no_wrap = True
    for column in table.columns[1:]:
        column.overflow = "fold"
    for name, cells in rows.items():
        table.add_row(name, *cells)
    return table


def run(args):
    """Run the benchmarks and print the results as a table."""
    names = select(args.benchmark)
    wrapper = load_wrapper(args.wrapper, args.module)
    rows = {name: [] for name in names}  # filled in as the benchmarks finish
    console = Console()
    with Live(results_table(rows, args.repeat), console=console, vertical_overflow="visible") as live:
        for name in names:
            rows[name] = ["[dim]running[/dim]"]
            live.update(results_table(rows, args.repeat), refresh=True)
            results, _, _ = measure(wrapper, name, args.repeat)
            rows[name] = [(mean_score if quantity == "chi2" else best_time)(results[quantity])
                          for quantity in HEADERS]
            live.update(results_table(rows, args.repeat), refresh=True)
    if not console.is_terminal:
        console.print()  # final line break, which Live leaves out


def run_json(args):
    """Run the benchmarks and print the results in JSON format."""
    # anything else that is printed, also by compiled code, goes to stderr
    sys.stdout.flush()
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as output:
        os.dup2(2, 1)
        names = select(args.benchmark)
        wrapper = load_wrapper(args.wrapper, args.module)
        system = environment()
        for name in names:
            values, _, _ = measure(wrapper, name, args.repeat)
            date = datetime.now(timezone.utc).isoformat(timespec="seconds")
            line = {"wrapper": Path(args.wrapper).name, "benchmark": name, "date": date, **values,
                    "environment": system}
            print(json.dumps(line), file=output, flush=True)


def run_spectra(args):
    """Run the benchmarks once and save the spectra."""
    if any(path.suffix != ".npz" for path in (args.output, args.save_ells) if path):
        raise SystemExit("the names of the output files must end in .npz")
    names = select(args.benchmark)
    wrapper = load_wrapper(args.wrapper, args.module)
    cls, ells = {}, {}
    for name in names:
        _, ells[name], cls[name] = measure(wrapper, name, 1)
    np.savez_compressed(args.output, **cls)
    if args.save_ells:
        np.savez_compressed(args.save_ells, **ells)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(HELP if argv else INTRO, end="")
        return
    parser = argparse.ArgumentParser(prog="angmark", usage="angmark [-h] [--version] command ...")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(metavar="command", prog="angmark")

    create_parser = commands.add_parser("create", description="Create a wrapper.")
    create_parser.add_argument("wrapper", type=Path, help="name of the new file, e.g. my_wrapper.py")
    create_parser.set_defaults(command=create)

    selection = "names of the benchmarks or suites to run (default: those with a star in angmark list)"

    # arguments of all commands that run benchmarks
    runner = argparse.ArgumentParser(add_help=False)
    runner.add_argument("-m", dest="module", action="store_true",
                        help="the wrapper is a module, e.g. mycode.angmark")
    runner.add_argument("wrapper", help="Python file made with angmark create, or name of a module with -m")

    # arguments of the commands that report scores and times
    scorer = argparse.ArgumentParser(add_help=False, parents=[runner])
    scorer.add_argument("benchmark", nargs="*", help=selection)
    scorer.add_argument("--repeat", type=int, default=5, help="number of runs (default: %(default)s)")

    run_parser = commands.add_parser("run", parents=[scorer],
                                     description="Run the benchmarks and print a table of the results.")
    run_parser.set_defaults(command=run)

    json_parser = commands.add_parser("json", parents=[scorer],
                                      description="Run the benchmarks and print the results of every run "
                                      "in JSON format, with one line for each benchmark.")
    json_parser.set_defaults(command=run_json)

    spectra_parser = commands.add_parser("spectra", parents=[runner],
                                         description="Run the benchmarks once and save the spectra.")
    spectra_parser.add_argument("output", type=Path, metavar="spectra.npz", help="output file for the spectra")
    spectra_parser.add_argument("benchmark", nargs="*", help=selection)
    spectra_parser.add_argument("--save-ells", type=Path, metavar="ells.npz", help="output file for the multipoles")
    spectra_parser.set_defaults(command=run_spectra)

    list_parser = commands.add_parser("list", description="List the benchmarks.")
    list_parser.set_defaults(command=show)

    info_parser = commands.add_parser("info", description="Explain the benchmarks, and what to cite.")
    info_parser.add_argument("benchmark", nargs="*",
                             help="names of the benchmarks or suites (default: those with a star in angmark list)")
    info_parser.set_defaults(command=info)

    runners = {"run": run_parser, "json": json_parser, "spectra": spectra_parser}
    if argv[0] in runners:
        # allow options between the names, which subparsers do not support
        args = runners[argv[0]].parse_intermixed_args(argv[1:])
        if getattr(args, "repeat", 1) < 1:
            runners[argv[0]].error("--repeat must be at least 1")
    else:
        args = parser.parse_args(argv)
    args.command(args)


if __name__ == "__main__":
    main()
