"""Tests of the command, with wrappers that return the reference spectra."""

import json
import re
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest

from angmark import __version__
from angmark.__main__ import best_time, load_wrapper, main, mean_score, measure
from angmark.benchmarks import list_benchmarks, list_suites, load, n5k, select

NAMES = [name for suite in list_suites() for name in list_benchmarks(suite)]

WRAPPER = """
from angmark.benchmarks import load

def setup(problem):
    metadata = {{"name": "test", "ells": len(problem.ells)}}
    return load(problem.name.replace("n5k-", "n5kfix-")).reference(), metadata

def run(state, problem):
    return {result}
"""


@pytest.fixture
def wrapper(tmp_path):
    def write(result="state"):
        path = tmp_path / "my_wrapper.py"
        path.write_text(WRAPPER.format(result=result))
        return str(path)
    return write


@pytest.mark.parametrize("name", NAMES)
def test_benchmark(name):
    benchmark = load(name)
    problem, reference = benchmark.problem(), benchmark.reference()
    n = len(problem.tracers)
    assert problem.pk.shape == (len(problem.z), len(problem.k))
    tables = name in ("binny-euclid-spec", "binny-euclid-dr3", "binny-des-y6", "binny-desi-ngc", "binny-desi-sgc")
    assert all(tracer.smooth == (not tables or tracer.type == "shear") for tracer in problem.tracers)
    assert benchmark.loglike(reference) > benchmark.loglike(1.001 * reference)
    assert reference.shape == (len(problem.ells), n, n)
    np.testing.assert_allclose(reference, reference.transpose(0, 2, 1), rtol=0, atol=1e-16)


def test_list_benchmarks(monkeypatch):
    suite = ModuleType("angmark.benchmarks.suite")
    monkeypatch.setitem(sys.modules, suite.__name__, suite)
    exec("""
from angmark import Benchmark
from angmark.benchmarks.n5k import Half

class _Base(Benchmark):
    default = False

class ThreeTimesTwoPoint(_Base, name="3x2pt"):
    pass

class Shear(ThreeTimesTwoPoint):
    pass
""", vars(suite))
    assert list_benchmarks("suite") == {"suite-3x2pt": suite.ThreeTimesTwoPoint, "suite-shear": suite.Shear}
    with pytest.raises(NotImplementedError):
        load("suite-3x2pt").problem()
    exec("class SHEAR(_Base): pass", vars(suite))
    with pytest.raises(ValueError, match="suite-shear"):
        list_benchmarks("suite")


@pytest.mark.parametrize("width", ["full", "half", "quarter"])
def test_n5k_multipoles(width):
    for tag in "gg", "gs", "ss":
        original = np.load(n5k.DATA / f"tests/benchmarks_nl_{width}_cl{tag}.npz")
        np.testing.assert_array_equal(original["ls"], n5k.ELLS)


@pytest.mark.parametrize("width, chi2", [("full", .5797), ("half", .7144), ("quarter", .8677)])
def test_n5k_scores(wrapper, width, chi2):
    loaded = load_wrapper(wrapper())
    results, _, _ = measure(loaded, f"n5kfix-{width}", 1)
    assert results["chi2"] == [0]
    results, _, _ = measure(loaded, f"n5k-{width}", 1)
    assert results["chi2"] == pytest.approx([chi2], abs=1e-4)


@pytest.mark.parametrize("width, chi2", [("full", .00715), ("half", .00781), ("quarter", .01127)])
def test_n5k_below_200(wrapper, width, chi2):
    full, cut = load(f"n5k-{width}"), load(f"n5k-{width}-200")
    low = n5k.ELLS < 200
    np.testing.assert_array_equal(cut.problem().ells, n5k.ELLS[low])
    np.testing.assert_array_equal(cut.reference(), full.reference()[low])

    # the score is the part of the full score from these multipoles
    cl = full.reference()
    cl[low] = load(f"n5kfix-{width}").reference()[low]
    expected = 2 * (full.loglike(full.reference()) - full.loglike(cl))
    results, _, _ = measure(load_wrapper(wrapper()), f"n5k-{width}-200", 1)
    assert results["chi2"] == pytest.approx([expected], rel=1e-12)
    assert expected == pytest.approx(chi2, abs=1e-5)


WIDTHS = ["full", "half", "quarter", "full-200", "half-200", "quarter-200"]
N5K, N5KFIX = ([f"{suite}-{width}" for width in WIDTHS] for suite in ("n5k", "n5kfix"))

COMMON = ["create", "run", "list", "info"]


@pytest.mark.parametrize("args, commands", [([], COMMON), (["-h"], [*COMMON, "json", "spectra"]),
                                            (["--help"], [*COMMON, "json", "spectra"])])
def test_help(capsys, args, commands):
    main(args)
    out = capsys.readouterr().out
    assert re.findall(r"^    ([a-z]+)  ", out, re.MULTILINE) == commands
    for command in commands:
        with pytest.raises(SystemExit) as error:
            main([command, "-h"])
        assert error.value.code == 0


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out == f"angmark {__version__}\n"


def test_list(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "100")
    assert list_suites() == ["binny", "desy6", "n5k", "n5kfix"]
    assert list(list_benchmarks("n5k")) == N5K
    main(["list"])
    out = capsys.readouterr().out
    lines = [line.split() for line in out.splitlines()]
    assert "angmark info" in out.splitlines()[0]
    assert [line[1] for line in lines if line[:1] == ["*"]] == [*select([]), "runs"]  # and the caption
    assert [line[0] for line in lines if line and line[0] in NAMES][-len(N5K):] == N5K
    assert "N5K, half-width bins, recomputed spectra" in next(line for line in out.splitlines() if "fix-half" in line)


def test_info(capsys):
    texts = {}
    for name in list_suites():
        main(["info", name])
        texts[name] = capsys.readouterr().out
        assert "Citation" in texts[name]
        assert "$" not in texts[name]  # no LaTeX in the terminal
    main(["info", "n5kfix-full", "n5kfix-half"])
    assert capsys.readouterr().out == texts["n5kfix"]
    main(["info"])
    out = capsys.readouterr().out
    assert [name for name in texts if texts[name] in out] == ["desy6", "n5kfix"]


@pytest.mark.parametrize("names, selected", [
    ([], ["desy6-1x2pt", "desy6-2x2pt", "desy6-3x2pt", *N5KFIX]),
    (["n5k"], N5K),
    (["n5kfix-half", "n5k-full"], ["n5kfix-half", "n5k-full"]),
    (["n5k-half", "n5k"], ["n5k-half", *(name for name in N5K if name != "n5k-half")])])
def test_select(names, selected):
    assert select(names) == selected


@pytest.mark.parametrize("name", ["n5", "n5k-", "n5k-ful", "n5k-data", "-full", ""])
def test_unknown_benchmark(name):
    with pytest.raises(SystemExit, match=f"unknown benchmark {name}, "):
        select([name])


def test_repeat(tmp_path):
    path = tmp_path / "my_wrapper.py"
    path.write_text("""
import time
from angmark.benchmarks import load

def setup(problem):
    return {"runs": 0, "cl": load("n5kfix-half").reference()}, {}

def run(state, problem):
    state["runs"] += 1
    time.sleep(.05 * state["runs"])
    return [state["cl"] * (1 + 1e-3 * state["runs"])]

def finalize(state, result):
    assert state["runs"] > 0
    return result[0]
""")
    results, _, _ = measure(load_wrapper(path), "n5kfix-half", 3)
    chi2 = np.array(results["chi2"])  # grows as the square of the difference
    assert chi2 / chi2[0] == pytest.approx([1, 4, 9])
    assert results["run"] == pytest.approx([.05, .1, .15], abs=.03)
    assert len(results["setup"]) == 1
    assert max(results["finalize"]) < .01


def test_run(wrapper, capsys):
    main(["run", wrapper(), "--repeat", "2"])
    out = capsys.readouterr().out
    assert [name for name in NAMES if name in out] == select([])


def test_spectra(wrapper, tmp_path):
    output, ells = tmp_path / "out.npz", tmp_path / "ells.npz"
    main(["spectra", wrapper(), str(output), "n5k-half"])
    assert not ells.exists()
    main(["spectra", wrapper(), str(output), "n5k-half", "--save-ells", str(ells), "n5kfix-half"])
    with np.load(output) as data:
        assert list(data) == ["n5k-half", "n5kfix-half"]
        np.testing.assert_array_equal(data["n5kfix-half"], load("n5kfix-half").reference())
    with np.load(ells) as data:
        assert list(data) == ["n5k-half", "n5kfix-half"]
        np.testing.assert_array_equal(data["n5kfix-half"], n5k.ELLS)
    with pytest.raises(SystemExit, match="npz"):  # the name of the file is missing
        main(["spectra", wrapper(), "n5k"])


@pytest.mark.parametrize("args", [["n5k-full", "n5k-half", "--repeat", "1"],
                                  ["--repeat", "1", "n5k-full", "n5k-half"]])
def test_subset(wrapper, capsys, args):
    main(["run", wrapper(), *args])
    out = capsys.readouterr().out
    assert [name for name in NAMES if name in out] == ["n5k-full", "n5k-half"]
    assert "running" not in out  # only the final table is written to a file


def test_progress(wrapper, capsys, monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")  # draw the table as in a terminal
    monkeypatch.setenv("TERM", "xterm")
    main(["run", wrapper(), "--repeat", "1", "n5k-full", "n5k-half"])
    out = capsys.readouterr().out
    assert out.index("n5k-half") < out.index("running")  # all names are shown from the start
    assert "running" not in out[out.rindex("n5k-full"):]


def test_json(wrapper, tmp_path):
    path = wrapper()
    with open(path, "a") as f:
        f.write("""
import os
print("message")
os.system("echo message")  # like a compiled code
""")
    command = [sys.executable, "-m", "angmark", "json", path, "n5k-half", "--repeat", "3", "n5kfix-half-200"]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    assert done.stderr.split() == ["message", "message"]
    lines = [json.loads(line) for line in done.stdout.splitlines()]
    assert [line["benchmark"] for line in lines] == ["n5k-half", "n5kfix-half-200"]
    assert [line["metadata"] for line in lines] == [{"name": "test", "ells": 103}, {"name": "test", "ells": 60}]
    for line in lines:
        assert line["wrapper"] == "my_wrapper.py"
        assert [len(line[key]) for key in ("chi2", "setup", "run", "finalize")] == [3, 1, 3, 3]
        assert {"angmark", "python", "numpy", "cpu"} <= set(line["environment"])
        assert str(tmp_path) not in json.dumps(line)


@pytest.mark.parametrize("values, text", [
    ([.713, .707, .71], "707\xa0ms"), ([1.2, .9996], "1\xa0s"), ([12.345], "12.3\xa0s"), ([0.], "0\xa0ns")])
def test_best_time(values, text):
    assert best_time(values) == text


@pytest.mark.parametrize("values, text", [([.0144, .0144], "0.0144"), ([1e-3, 3e-3], "0.002 (0.001–0.003)")])
def test_mean_score(values, text):
    assert mean_score(values) == text


def test_create(tmp_path, capsys):
    path = tmp_path / "new.py"
    main(["create", str(path)])
    assert f"angmark run {path}" in capsys.readouterr().out
    main(["run", str(path), "n5k-half", "--repeat", "1"])  # the template runs as it is
    assert "n5k-half" in capsys.readouterr().out

    path.write_text("changed")
    with pytest.raises(SystemExit, match="already exists"):
        main(["create", str(path)])
    assert path.read_text() == "changed"
    with pytest.raises(SystemExit, match="end in .py"):
        main(["create", str(tmp_path / "new")])


def test_missing_wrapper(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        main(["run", str(tmp_path / "missing.py")])


@pytest.fixture
def package(tmp_path, monkeypatch):
    """Package with a wrapper, a wrapper with a missing dependency, and no wrapper in __init__.py."""
    path = tmp_path / "mycode"
    path.mkdir()
    (path / "__init__.py").write_text("scale = 1")
    (path / "angmark.py").write_text("from . import scale\n" + WRAPPER.format(result="scale * state"))
    (path / "broken.py").write_text("import missing_dependency")
    monkeypatch.setattr(sys, "path", [*sys.path])
    yield tmp_path
    for name in [name for name in sys.modules if name.partition(".")[0] == "mycode"]:
        del sys.modules[name]


@pytest.mark.parametrize("installed", [True, False])
def test_module(package, monkeypatch, capsys, installed):
    if installed:
        monkeypatch.syspath_prepend(package)
    else:
        monkeypatch.chdir(package)
    main(["run", "-m", "mycode.angmark", "n5k-half", "--repeat", "1"])
    out = capsys.readouterr().out
    assert [name for name in NAMES if name in out] == ["n5k-half"]
    output = package / "out.npz"
    main(["spectra", "-m", "mycode.angmark", str(output), "n5kfix-half"])
    with np.load(output) as data:
        assert list(data) == ["n5kfix-half"]


def test_module_json(package):
    command = [sys.executable, "-m", "angmark", "json", "-m", "mycode.angmark", "n5k-half", "--repeat", "1"]
    done = subprocess.run(command, cwd=package, capture_output=True, text=True, check=True)
    assert json.loads(done.stdout)["wrapper"] == "mycode.angmark"


@pytest.mark.parametrize("name", ["missing", "missing.angmark", "mycode.missing", "mycode.angmark.py"])
def test_missing_module(package, monkeypatch, name):
    monkeypatch.syspath_prepend(package)
    with pytest.raises(SystemExit, match=f"module {name} not found"):
        main(["run", "-m", name])


def test_broken_module(package, monkeypatch):
    monkeypatch.syspath_prepend(package)
    with pytest.raises(ModuleNotFoundError, match="missing_dependency"):  # not reported as a missing wrapper
        main(["run", "-m", "mycode.broken"])
    with pytest.raises(SystemExit, match=r"mycode does not define setup\(\)"):
        main(["run", "-m", "mycode"])


@pytest.mark.parametrize("returned", ["None", "{}", "(1, 2)", "(1, 2, {})"])
def test_missing_metadata(tmp_path, returned):
    path = tmp_path / "my_wrapper.py"
    path.write_text(f"def setup(problem):\n    return {returned}\n\ndef run(state, problem):\n    pass\n")
    with pytest.raises(SystemExit, match="metadata"):
        main(["run", str(path), "n5k-half"])


def test_wrong_shape(wrapper):
    with pytest.raises(SystemExit, match="shape"):
        main(["run", wrapper("state[:, :3]")])
